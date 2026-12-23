// mb_win3.cu: the time of a whole window on two and on three cards, before the engine can be split in three (22 Dec 2026). A window's
// 40 layers with the engine's kernels, weights of the model's sizes (random values, every layer its own memory) and the real
// exchanges between the cards, one CUDA graph a card. The answers mean nothing, the times do. Two cards: every expert 256 / 256
// rows, 16 / 16 value heads. Three: 192 / 160 / 160 rows, 12 / 10 / 10 heads, a third of the head; the mixers and the router whole
// on every card, as today. Left out: the attention layers' own kernel (their products are in), PLE, the draft layer, the host's work.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_win3 mb_win3.cu
// Usage: mb_win3 check | mb_win3 CARDS(e.g. 0,1,2) [p2p|host] [PICKS.i32 [MASK ...]]   (PICKS: 64 windows x 40 layers x 5 tokens x 8 experts)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "q4e_small.cuh"

using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int LAYERS = 40, EXPERTS = 256, PW = 64, PT = 5;   // PW windows of PT tokens in the picks
constexpr float EPSN = 1e-6f;

// n superblocks of sb bytes: 8 f16 scales, then random int8 values
__global__ void k_fill(uint8_t* p, size_t n, int sb, float scale) {
    uint32_t r = 2463534242u ^ (blockIdx.x * blockDim.x + threadIdx.x) * 2654435761u;
    const __half h = __float2half_rn(scale);
    for (size_t s = (size_t) blockIdx.x * blockDim.x + threadIdx.x; s < n; s += (size_t) gridDim.x * blockDim.x) {
        uint8_t* b = p + s * sb;
        for (int i = 0; i < 8; ++i) ((__half*) b)[i] = h;
        for (int i = 16; i < sb; i += 4) { r ^= r << 13, r ^= r >> 17, r ^= r << 5; *(uint32_t*) (b + i) = r; }
    }
}
// k_w_moe_down3 for rows of NB blocks of 32 Q8_0 values (6: 192 columns, 5: 160), 16 bytes of scales before them: a lane takes 8 NB
// values of an expert (4 lanes each), RPW rows a warp
template <int NB, int RPW>
__global__ void __launch_bounds__(256) k_down_cut(const uint8_t* __restrict__ Dw, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                  const float* __restrict__ h, float* __restrict__ y) {
    constexpr int CO = 32 * NB, LV = 8 * NB, ST = LV + 4, RB = 16 + CO;   // ST: 4 pad floats a lane, reads without bank conflicts
    const int t = blockIdx.x;
    __shared__ __align__(16) float hs[32 * ST];
    for (int i = threadIdx.x; i < 8 * CO / 4; i += 256) {
        const int v = 4 * i, l = v / LV;
        *(float4*) (hs + l * ST + v % LV) = *(const float4*) (h + (size_t) t * 8 * CO + v);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = lane >> 2, q = lane & 3;
    const float* x = hs + lane * ST;
    const float wk = wsel[t * 8 + k];
    const uint8_t* E = Dw + (size_t) sel[t * 8 + k] * ebytes;
    for (int yb = blockIdx.y; yb < N / (8 * RPW); yb += gridDim.y) {
        int2 w[RPW][NB]; float sc[RPW][2];
        const int b0 = q * LV / 32;
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const uint8_t* R = E + (size_t) ((yb * RPW + i) * 8 + warp) * RB;
#pragma unroll
            for (int u = 0; u < NB; ++u) w[i][u] = __ldg((const int2*) (R + 16 + q * LV + 8 * u));
            sc[i][0] = __half2float(__ldg((const __half*) R + b0)), sc[i][1] = __half2float(__ldg((const __half*) R + min(b0 + 1, NB - 1)));
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            float a[2] = {0.f, 0.f};
#pragma unroll
            for (int u = 0; u < NB; ++u) {
                const float4 f0 = s8x4((uint32_t) w[i][u].x), f1 = s8x4((uint32_t) w[i][u].y), x0 = *(const float4*) (x + 8 * u), x1 = *(const float4*) (x + 8 * u + 4);
                const float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
                const int s = (q * LV + 8 * u) / 32 - b0;   // a lane's values lie in at most two blocks
                a[0] += s ? 0.f : d, a[1] += s ? d : 0.f;
            }
            const float v = warp_sum(wk * (sc[i][0] * a[0] + sc[i][1] * a[1]));
            if (lane == 0) y[t * N + (yb * RPW + i) * 8 + warp] = v;
        }
    }
}
// k_w_xchg8 between NC cards: the partials to every slot of `to` (one in host memory, or one in each other card's), then those of the
// NC - 1 others, summed in the cards' order: the same bits everywhere
template <int NC>
__global__ void __launch_bounds__(1024) k_xchg_n(const float* __restrict__ part, unsigned long long* to0, unsigned long long* to1, const unsigned long long* f0,
                                                 const unsigned long long* f1, unsigned* cnt, float* __restrict__ full, int c, int T) {
    const unsigned k = cnt[0];
    const int n = T * N;
    const size_t at = (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long v = ((unsigned long long) (k + 1) << 32) | __float_as_uint(part[i]);
        to0[at + i] = v;
        if (to1) to1[at + i] = v;
    }
    const volatile unsigned long long* f[2] = {f0 + at, NC > 2 ? f1 + at : nullptr};
    for (int base = threadIdx.x; base < n; base += blockDim.x * 4) {
        unsigned long long w[NC - 1][4];
#pragma unroll
        for (int o = 0; o < NC - 1; ++o)
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int i = base + j * blockDim.x; w[o][j] = i < n ? f[o][i] : 0ull; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j * blockDim.x;
            if (i >= n) break;
            const long long t0 = clock64();
#pragma unroll
            for (int o = 0; o < NC - 1; ++o)
                while ((unsigned) (w[o][j] >> 32) != k + 1) {
                    w[o][j] = f[o][i];
                    if (clock64() - t0 > 6000000000LL) __trap();   // ~4 s: another card is gone
                }
            const float m = part[i], a = __uint_as_float((unsigned) w[0][j]);
            if (NC == 2) full[i] = c == 0 ? m + a : a + m;
            else { const float b = __uint_as_float((unsigned) w[NC - 2][j]); full[i] = c == 0 ? (m + a) + b : c == 1 ? (a + m) + b : (a + b) + m; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}

struct Card {
    int dev = 0, c = 0, nc = 0, rows = 256, heads = 16, headrows = 124160, nsm = 30;
    size_t sbd = 272;
    cudaStream_t st{};
    uint8_t *G = nullptr, *U = nullptr, *Dn = nullptr;   // the layers' experts, one after another
    int8_t* q = nullptr; __half* d = nullptr; size_t qn = 0;   // the dense products' values and scales, taken in turn
    float *router = nullptr, *one, *x0, *res, *sqp, *lip, *li, *mixed, *qkvz, *go, *part, *full, *gu, *shh, *h, *rlog, *wsel, *rw, *logits, *am, *S, *cst, *snap, *csnap, *zero;
    int *sel, *rsel, *pT, *sn; unsigned *cnt, *rcnt;
    unsigned long long *in[2] = {}, *to[2] = {}, *from[2] = {};
    float* to4 = nullptr; volatile unsigned* from4 = nullptr; unsigned *in4 = nullptr, *xdone = nullptr;   // k_xchgc_s: two cards
    cudaGraph_t g{}; cudaGraphExec_t ge{};
    template <class T> T* a(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
};
enum { S_DENSE = 1, S_HCA = 2, S_HCB = 4, S_ROUTE = 8, S_GU = 16, S_X = 32, S_DOWN = 64, S_GDN64 = 128, S_GDN = 256, S_GDN80 = 512, S_XC = 1024, S_GRID = 2048, S_GUSH = 4096, S_ONCE = 8192, S_DONCE = 16384 };   // SMALL=mask: the kernels with less code (q4e_small.cuh)
static int g_small = 0;
constexpr size_t MIXN = (size_t) (LR + HC) * D + (size_t) D * LR;   // a mixer's dense values
constexpr size_t QPOOL = (size_t) 1400 << 20;

template <int KK, int T> static void dense(Card& k, size_t& at, int rows, const float* X, int ldx, float* Y, int ldy) {
    constexpr int RPW = T == 5 ? 2 : 1;
    const size_t sm = (size_t) T * (KK + KK / 8) * 4;
    int b = 1; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_gq8<RPW, KK, T>, 256, sm));
    if (g_small & S_DENSE) {
        constexpr int RW = T >= 4 ? 2 : 1;   // rows a warp, as the engine
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_gq8_s<KK, T, RW>, 256, sm));
        k_gq8_s<KK, T, RW><<<std::min((rows + 8 * RW - 1) / (8 * RW), k.nsm * std::max(b, 1)), 256, sm, k.st>>>(k.q + at, k.d + at / 32, X, ldx, Y, ldy, rows);
    } else
    k_gq8<RPW, KK, T><<<std::min((rows + 8 * RPW - 1) / (8 * RPW), k.nsm * std::max(b, 1)), 256, sm, k.st>>>(k.q + at, k.d + at / 32, X, ldx, Y, ldy, rows, 1.f, 0, nullptr, 0);
    at += (size_t) rows * KK;
}
template <int T> static void mixer(Card& k, size_t& at) {
    const size_t sm = (size_t) T * (N + N / 8) * 4; const int M = LR + HC;
    if (g_small & S_HCA) {
        if (g_small & S_GRID) {   // the grids for 30 SMs (bench/mb_tune.cu)
            if constexpr (T == 1) k_hcA_s<T, 16><<<dim3(17, HC), 512, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
            else if constexpr (T == 2) k_hcA_s<T, 32><<<dim3(5, HC), 1024, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
            else k_hcA_s<T, 16, T >= 4 ? 2 : 1><<<dim3(7, HC), 512, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
        } else if constexpr (T == 1) k_hcA_s<T, 8><<<dim3((M + 7) / 8, HC), 256, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
        else k_hcA_s<T, 32><<<dim3(14, HC), 1024, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
    } else if constexpr (T == 1) k_hcA<1, T, false, 8><<<dim3((M + 7) / 8, HC), 256, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
    else k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, k.st>>>(k.res, k.one, k.sqp, EPSN, k.q + at, k.d + at / 32, M, k.lip);
    at += (size_t) M * D;
    if ((g_small & S_HCB) && (g_small & S_GRID)) k_hcB_s<T, 32><<<N / 32, 256, 0, k.st>>>(k.res, k.one, k.sqp, EPSN, k.lip, k.li, k.q + at, k.d + at / 32, k.mixed);
    else if (g_small & S_HCB) k_hcB_s<T, 16><<<N / 16, 128, 0, k.st>>>(k.res, k.one, k.sqp, EPSN, k.lip, k.li, k.q + at, k.d + at / 32, k.mixed);
    else k_hcB<T, 16><<<N / 16, 128, 0, k.st>>>(k.res, k.one, k.sqp, EPSN, k.lip, k.li, k.q + at, k.d + at / 32, k.mixed);
    at += (size_t) D * LR;
}
enum { MIX = 1, DENSE = 2, CORE = 4, ROUTE = 8, SHARED = 16, MOE = 32, XCHG = 64, COMB = 128, HEADP = 256, ALL = 511 };   // a window's parts
template <int T> static void exchange(Card& k, int what) {
    const bool wait = what & XCHG;
    if (k.nc == 2 && wait && (what & COMB) && (g_small & S_XC)) {
        k_xchgc_s<<<dim3(XCB, T), N / XCB, 0, k.st>>>(k.part, k.to4, k.from4, k.cnt, k.xdone, k.c, k.res, k.li, k.sqp);
        return;
    }
    if (k.nc == 2 && wait && (g_small & S_X)) k_xchg8_s<T><<<1, 1024, 0, k.st>>>(k.part, k.to[0], k.from[0], k.cnt, k.full, k.c);
    else if (k.nc == 2 && wait) k_w_xchg8<<<1, 1024, 0, k.st>>>(k.part, k.to[0], k.from[0], k.cnt, k.full, k.c, k.pT, nullptr);
    else if (wait) k_xchg_n<3><<<1, 1024, 0, k.st>>>(k.part, k.to[0], k.to[1], k.from[0], k.from[1], k.cnt, k.full, k.c, T);
    if (what & COMB) k_w_combine<<<dim3(D / 256, T), 256, 0, k.st>>>(k.res, k.full, k.li, k.sqp, k.pT);
}
// what: the parts to launch (ALL: the whole window)
template <int T> static void window(Card& k, int what) {
    size_t at = 0;
    for (int il = 0; il < LAYERS; ++il) {
        const bool attn = (il + 1) % 4 == 0;
        if (what & MIX) mixer<T>(k, at); else at += MIXN;
        const int ri = attn ? 288 * k.heads : 386 * k.heads;   // attention: q and its share of k, v
        if (what & DENSE) dense<2048, T>(k, at, ri, k.mixed, N, k.qkvz, 6176); else at += (size_t) ri * N;
        if ((what & CORE) && !attn && (g_small & S_GDN)) k_gdn_s<T, 96><<<k.heads, 128, 0, k.st>>>(k.qkvz, 6176, k.zero, k.cst, k.csnap, k.S, k.zero, k.zero, k.one, k.go, 16, EPSN, k.snap, k.sn);
        else if ((what & CORE) && !attn && (g_small & S_GDN80)) k_gdn_s<T, 80><<<k.heads, 128, 0, k.st>>>(k.qkvz, 6176, k.zero, k.cst, k.csnap, k.S, k.zero, k.zero, k.one, k.go, 16, EPSN, k.snap, k.sn);
        else if ((what & CORE) && !attn && (g_small & S_GDN64)) k_w_gdn<T, 64><<<k.heads, 128, 0, k.st>>>(k.qkvz, 6176, k.zero, k.cst, k.csnap, k.S, k.zero, k.zero, k.one, k.go, 16, EPSN, k.snap, k.sn);
        else if ((what & CORE) && !attn) k_w_gdn<T, 96><<<k.heads, 128, 0, k.st>>>(k.qkvz, 6176, k.zero, k.cst, k.csnap, k.S, k.zero, k.zero, k.one, k.go, 16, EPSN, k.snap, k.sn);
        if (!(what & DENSE)) at += (size_t) N * (k.heads == 16 ? 2048 : 1536);
        else if (k.heads == 16) dense<2048, T>(k, at, N, k.go, 2048, k.part, N);
        else dense<1536, T>(k, at, N, k.go, 2048, k.part, N);
        exchange<T>(k, what);
        if (what & MIX) mixer<T>(k, at); else at += MIXN;
        const size_t sg = at, sd = at + (size_t) 2 * k.rows * N; at = sd + (size_t) N * 256;   // the shared expert's gate|up, down
        const int rb = (EXPERTS + 1 + 7) / 8;
        const bool rsh = T <= 3 && k.rows == 256 && !(g_small & S_ROUTE) && (what & ROUTE) && (what & SHARED);   // as the engine: router and shared gate|up in one kernel
        if (rsh) k_router_sh<T, 8><<<rb + k.rows / 8, 256, (size_t) T * 2304 * 4, k.st>>>(k.router, k.mixed, N, k.rlog, EXPERTS + 1, EXPERTS + 1, k.rcnt, k.rsel, k.rw, rb, k.q + sg, k.d + sg / 32, k.rows, k.shh);
        else {
            if ((what & ROUTE) && (g_small & S_ROUTE)) k_router_s<T><<<rb, 256, 0, k.st>>>(k.router, k.mixed, N, k.rlog, EXPERTS + 1, EXPERTS + 1, k.rcnt, k.rsel, k.rw);
            else if (what & ROUTE) k_router<T, 8><<<rb, 256, 0, k.st>>>(k.router, k.mixed, N, k.rlog, EXPERTS + 1, EXPERTS + 1, k.rcnt, k.rsel, k.rw);
            if ((what & SHARED) && !((g_small & S_GUSH) && (what & MOE))) { size_t s0 = sg; dense<2048, T>(k, s0, 2 * k.rows, k.mixed, N, k.gu, 512); if (!(g_small & S_DOWN) || k.rows != 256) k_w_swiglu<<<dim3(1, T), 256, 0, k.st>>>(k.gu, k.shh, 256, 512, k.pT); }
        }
        if (what & MOE) {
            const size_t eb = (size_t) k.rows * 8 * Q8X_SB, db = (size_t) N * k.sbd;
            const int* s = k.sel + il * PT * 8;
            static const int og = std::getenv("ONCE") ? std::atoi(std::getenv("ONCE")) : 60, dg = std::getenv("DONCE") ? std::atoi(std::getenv("DONCE")) : 60;   // blocks
            if constexpr (T > 1) if ((g_small & S_ONCE) && k.rows == 256 && (what & SHARED)) k_moe_guu_s<T, true><<<og, 256, 0, k.st>>>(k.G + il * eb * EXPERTS, k.U + il * eb * EXPERTS, eb, s, k.mixed, k.h, k.q + sg, k.d + sg / 32, k.gu);
            if (T > 1 && (g_small & S_ONCE) && k.rows == 256 && (what & SHARED)) ;
            else if ((g_small & S_GUSH) && k.rows == 256 && (what & SHARED)) k_moe_gu_s<1, true><<<dim3(T, k.rows / 2 + 64), 256, 0, k.st>>>(k.G + il * eb * EXPERTS, k.U + il * eb * EXPERTS, eb, s, k.mixed, k.h, k.rows, k.q + sg, k.d + sg / 32, k.gu);
            else if (g_small & S_GU) k_moe_gu_s<1><<<dim3(T, k.rows / 2), 256, 0, k.st>>>(k.G + il * eb * EXPERTS, k.U + il * eb * EXPERTS, eb, s, k.mixed, k.h, k.rows);
            else k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, k.rows / 2), 256, 0, k.st>>>(k.G + il * eb * EXPERTS, k.U + il * eb * EXPERTS, (size_t) 8 * Q8X_SB, eb, s, k.mixed, k.h, k.rows);
            const uint8_t* W = k.Dn + il * db * EXPERTS;
            if constexpr (T > 1) if ((g_small & S_DONCE) && k.rows == 256 && (g_small & S_DOWN) && !rsh) k_moe_downu_s<T, true><<<dg, 256, 0, k.st>>>(W, db, s, k.wsel, k.h, k.part, k.q + sd, k.d + sd / 32, k.gu, k.rlog + EXPERTS, EXPERTS + 1);
            if (T > 1 && (g_small & S_DONCE) && k.rows == 256 && (g_small & S_DOWN) && !rsh) ;
            else if (k.rows == 256 && (g_small & S_DOWN) && !rsh) k_moe_down_s<true><<<dim3(T, N / 16), 256, 0, k.st>>>(W, db, s, k.wsel, k.h, k.part, k.q + sd, k.d + sd / 32, k.gu, k.rlog + EXPERTS, EXPERTS + 1);
            else if (k.rows == 256) k_w_moe_down3<T_Q8_X, 2, true><<<dim3(T, N / 16), 256, 0, k.st>>>(W, (size_t) Q8X_SB, db, s, k.wsel, k.h, k.part, k.q + sd, k.d + sd / 32, k.shh, k.rlog + EXPERTS, EXPERTS + 1);
            else if (k.rows == 192) k_down_cut<6, 2><<<dim3(T, N / 16), 256, 0, k.st>>>(W, db, s, k.wsel, k.h, k.part);
            else k_down_cut<5, 2><<<dim3(T, N / 16), 256, 0, k.st>>>(W, db, s, k.wsel, k.h, k.part);
        }
        exchange<T>(k, what);
    }
    if (what & HEADP) { size_t h0 = 0; dense<2048, T>(k, h0, k.headrows, k.mixed, N, k.logits, k.headrows); k_w_argmax<<<T, 1024, 0, k.st>>>(k.logits, k.headrows, k.headrows, 0, k.am, k.pT); }
    if (at > QPOOL) { std::fprintf(stderr, "dense pool too small: %zu\n", at); std::exit(1); }
}
template <int KK, int T> static void allow() { if constexpr (T <= 3) CK(cudaFuncSetAttribute(k_router_sh<T, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, T * 2304 * 4)); CK(cudaFuncSetAttribute(k_gq8_s<KK, T, T >= 4 ? 2 : 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, T * (KK + KK / 8) * 4)); CK(cudaFuncSetAttribute(k_gq8<T == 5 ? 2 : 1, KK, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, T * (KK + KK / 8) * 4)); }

static void setup(Card& k) {
    CK(cudaSetDevice(k.dev)); CK(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking));
    CK(cudaDeviceGetAttribute(&k.nsm, cudaDevAttrMultiProcessorCount, k.dev));
    k.sbd = 16 + k.rows;
    const size_t ng = (size_t) LAYERS * EXPERTS * k.rows * 8, nd = (size_t) LAYERS * EXPERTS * N;
    CK(cudaMalloc(&k.G, ng * Q8X_SB)); CK(cudaMalloc(&k.U, ng * Q8X_SB)); CK(cudaMalloc(&k.Dn, nd * k.sbd));
    for (uint8_t* p : {k.G, k.U}) k_fill<<<120, 256, 0, k.st>>>(p, ng, Q8X_SB, 1e-3f);
    k_fill<<<120, 256, 0, k.st>>>(k.Dn, nd, (int) k.sbd, 1e-3f);
    CK(cudaMalloc(&k.q, QPOOL)); k_fill<<<120, 256, 0, k.st>>>((uint8_t*) k.q, QPOOL / 272, 272, 0.f);
    CK(cudaMalloc(&k.d, QPOOL / 16));
    k_fill<<<120, 256, 0, k.st>>>((uint8_t*) k.d, QPOOL / 16 / 16, 16, 1e-4f);   // 16 bytes: the scales alone
    k.router = k.a<float>((size_t) (EXPERTS + 1) * N); k.zero = k.a<float>(1 << 16);
    std::vector<float> o(D, 1.f), r((size_t) TMAX * D); std::mt19937 g(5);
    for (auto& v : r) v = (float) ((int) (g() % 2001) - 1000) / 1000.f;
    k.one = k.a<float>(D); CK(cudaMemcpy(k.one, o.data(), D * 4, cudaMemcpyHostToDevice));
    k.x0 = k.a<float>(r.size()); CK(cudaMemcpy(k.x0, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
    k.res = k.a<float>(r.size()); k.sqp = k.a<float>(TMAX * 32); k.lip = k.a<float>((size_t) TMAX * HC * (LR + HC)); k.li = k.a<float>((size_t) TMAX * (LR + HC));
    k.mixed = k.a<float>(TMAX * N); k.qkvz = k.a<float>((size_t) TMAX * 6176); k.go = k.a<float>(TMAX * 2048); k.part = k.a<float>(TMAX * N); k.full = k.a<float>(TMAX * N);
    k.gu = k.a<float>(TMAX * 512); k.shh = k.a<float>(TMAX * 256); k.h = k.a<float>((size_t) TMAX * 8 * 256); k.rlog = k.a<float>(TMAX * (EXPERTS + 1)); k.rw = k.a<float>(TMAX * 8);
    std::vector<float> w(TMAX * 8, 0.125f); k.wsel = k.a<float>(w.size()); CK(cudaMemcpy(k.wsel, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    k.logits = k.a<float>((size_t) TMAX * k.headrows); k.am = k.a<float>(TMAX * 2);
    k.S = k.a<float>(16 * 128 * 128); k.cst = k.a<float>(3 * 4096); k.snap = k.a<float>((size_t) TMAX * 16 * 128 * 128); k.csnap = k.a<float>((size_t) TMAX * 3 * 4096);
    k.sel = k.a<int>(LAYERS * PT * 8); k.rsel = k.a<int>(TMAX * 8); k.pT = k.a<int>(1); k.sn = k.a<int>(4); const int one = 1; CK(cudaMemcpy(k.sn, &one, 4, cudaMemcpyHostToDevice));
    k.cnt = k.a<unsigned>(1); k.rcnt = k.a<unsigned>(TMAX);
    allow<2048, 1>(); allow<2048, 2>(); allow<2048, 3>(); allow<2048, 5>(); allow<1536, 1>(); allow<1536, 2>(); allow<1536, 3>(); allow<1536, 5>();
    CK(cudaFuncSetAttribute(k_hcA<1, 1, false, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1 * 2304 * 4)); CK(cudaFuncSetAttribute(k_hcA<1, 2, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 2304 * 4));
    CK(cudaFuncSetAttribute(k_hcA<1, 3, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 2304 * 4)); CK(cudaFuncSetAttribute(k_hcA<1, 5, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 2304 * 4));
    CK(cudaFuncSetAttribute(k_hcA_s<1, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1 * 2304 * 4)); CK(cudaFuncSetAttribute(k_hcA_s<2, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 2304 * 4));
    CK(cudaFuncSetAttribute(k_hcA_s<3, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 2304 * 4)); CK(cudaFuncSetAttribute(k_hcA_s<5, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * 2304 * 4));
    CK(cudaDeviceSynchronize());
}
// ms a window, the median of 60: all the cards' graphs launched, until the last one ends
template <int T> static double run(std::vector<Card>& C, const std::vector<int>& picks, int what) {
    for (auto& k : C) {
        CK(cudaSetDevice(k.dev)); const int t = T; CK(cudaMemcpy(k.pT, &t, 4, cudaMemcpyHostToDevice));
        CK(cudaStreamBeginCapture(k.st, cudaStreamCaptureModeThreadLocal)); window<T>(k, what); CK(cudaStreamEndCapture(k.st, &k.g)); CK(cudaGraphInstantiate(&k.ge, k.g, 0));
    }
    std::vector<double> v;
    for (int w = 0; w < 65; ++w) {
        for (auto& k : C) {
            CK(cudaSetDevice(k.dev)); CK(cudaMemcpy(k.sel, &picks[(size_t) (w % PW) * LAYERS * PT * 8], LAYERS * PT * 8 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(k.res, k.x0, (size_t) TMAX * D * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemset(k.S, 0, 16 * 128 * 128 * 4));
            std::vector<float> s(TMAX * 32, 85.f); CK(cudaMemcpy(k.sqp, s.data(), s.size() * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (auto& k : C) { CK(cudaSetDevice(k.dev)); CK(cudaGraphLaunch(k.ge, k.st)); }
        for (auto& k : C) CK(cudaStreamSynchronize(k.st));
        if (w >= 5) v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (auto& k : C) { CK(cudaSetDevice(k.dev)); CK(cudaGraphExecDestroy(k.ge)); CK(cudaGraphDestroy(k.g)); }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
template <int NB> static int check() {   // k_down_cut against sums on the host
    constexpr int T = 3, NE = 16; const int CO = 32 * NB, RB = 16 + CO;
    std::mt19937 g(3); std::vector<uint8_t> w((size_t) NE * N * RB); std::vector<int> sel(T * 8); std::vector<float> ws(T * 8), h((size_t) T * 8 * CO), y(T * N);
    for (size_t r = 0; r < (size_t) NE * N; ++r) {
        for (int i = 0; i < 8; ++i) { const __half s = __float2half_rn(1e-4f * (1 + g() % 99)); std::memcpy(&w[r * RB + 2 * i], &s, 2); }
        for (int i = 16; i < RB; ++i) w[r * RB + i] = (uint8_t) g();
    }
    for (int i = 0; i < T * 8; ++i) sel[i] = g() % NE, ws[i] = 0.01f * (1 + g() % 50);
    for (auto& v : h) v = (float) ((int) (g() % 2001) - 1000) / 1000.f;
    void *dw, *ds, *dws, *dh; float* dy;
    auto up = [](void** p, const void* s, size_t n) { CK(cudaMalloc(p, n)); CK(cudaMemcpy(*p, s, n, cudaMemcpyHostToDevice)); };
    up(&dw, w.data(), w.size()); up(&ds, sel.data(), sel.size() * 4); up(&dws, ws.data(), ws.size() * 4); up(&dh, h.data(), h.size() * 4); CK(cudaMalloc(&dy, y.size() * 4));
    k_down_cut<NB, 2><<<dim3(T, N / 16), 256>>>((uint8_t*) dw, (size_t) N * RB, (int*) ds, (float*) dws, (float*) dh, dy);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    double er = 0, mx = 0;
    for (int t = 0; t < T; ++t) for (int r = 0; r < N; ++r) {
        double s = 0;
        for (int k = 0; k < 8; ++k) { const uint8_t* R = &w[((size_t) sel[t * 8 + k] * N + r) * RB];
            for (int c = 0; c < CO; ++c) { __half_raw a; std::memcpy(&a.x, R + 2 * (c / 32), 2); s += (double) ws[t * 8 + k] * __half2float(__half(a)) * (int8_t) R[16 + c] * h[(size_t) (t * 8 + k) * CO + c]; } }
        er = std::max(er, std::fabs(s - y[t * N + r])), mx = std::max(mx, std::fabs(s));
    }
    std::printf("%s down, %d columns a card: worst error %.2e of the largest\n", er < 2e-6 * mx ? "ok  " : "BAD ", CO, er / mx);
    return er < 2e-6 * mx ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string a1 = argc > 1 ? argv[1] : "check", way = argc > 2 ? argv[2] : "p2p";
    if (a1 == "check") return check<6>() + check<5>();
    std::vector<Card> C;
    for (size_t i = 0; i < a1.size(); i += 2) { C.emplace_back(); C.back().dev = a1[i] - '0', C.back().c = (int) C.size() - 1; }
    const int nc = (int) C.size(); const bool third = nc == 3 || (nc == 1 && way == "third");
    for (auto& k : C) { k.nc = nc; if (third) k.rows = k.c ? 160 : 192, k.heads = k.c ? 10 : 12, k.headrows = 82784; setup(k); }
    const size_t sb = (size_t) XR * TMAX * N * 8;
    if (nc > 1 && way == "p2p") {
        for (auto& k : C) for (auto& o : C) if (&k != &o) { CK(cudaSetDevice(k.dev)); CK(cudaDeviceEnablePeerAccess(o.dev, 0)); }
        for (auto& k : C) { CK(cudaSetDevice(k.dev)); for (int o = 0; o < nc - 1; ++o) k.from[o] = k.in[o] = k.a<unsigned long long>(sb / 8); }
        for (auto& k : C) for (int o = 0, n = 0; o < nc; ++o) if (o != k.c) k.to[n++] = C[o].in[k.c > o ? k.c - 1 : k.c];   // k's place among o's others
    } else {
        std::vector<unsigned long long*> h(nc);
        for (auto& p : h) { CK(cudaHostAlloc(&p, sb, cudaHostAllocMapped | cudaHostAllocPortable)); std::memset(p, 0, sb); }
        for (auto& k : C) { CK(cudaSetDevice(k.dev)); void* d; CK(cudaHostGetDevicePointer(&d, h[k.c], 0)); k.to[0] = (unsigned long long*) d; int n = 0;
            for (int o = 0; o < nc; ++o) if (o != k.c || nc == 1) { CK(cudaHostGetDevicePointer(&d, h[o], 0)); k.from[n++] = (unsigned long long*) d; }
            if (nc == 1) k.from[1] = k.from[0], k.nc = third ? 3 : 2; }
    }
    if (nc <= 2 && !third) {   // k_xchgc_s's slots, empty: in the other card's memory or in the host's
        if (nc == 2 && way == "p2p") {
            for (auto& k : C) { CK(cudaSetDevice(k.dev)); k.in4 = k.a<unsigned>(sb / 8); CK(cudaMemset(k.in4, 0xFF, sb / 2)); k.from4 = k.in4; }
            for (auto& k : C) k.to4 = (float*) C[1 - k.c].in4;
        } else {
            unsigned* h[2];
            for (auto& p : h) { CK(cudaHostAlloc(&p, sb / 2, cudaHostAllocMapped | cudaHostAllocPortable)); std::memset(p, 0xFF, sb / 2); }
            for (auto& k : C) { CK(cudaSetDevice(k.dev)); void* d; CK(cudaHostGetDevicePointer(&d, h[k.c], 0)); k.to4 = (float*) d; CK(cudaHostGetDevicePointer(&d, h[nc == 1 ? 0 : 1 - k.c], 0)); k.from4 = (volatile unsigned*) d; }
        }
        for (auto& k : C) { CK(cudaSetDevice(k.dev)); k.xdone = k.a<unsigned>(1); }
    }
    std::vector<int> picks((size_t) PW * LAYERS * PT * 8); std::mt19937 g(9);
    for (size_t i = 0; i < picks.size(); i += 8) for (int j = 0; j < 8; ++j) { bool dup; do { picks[i + j] = g() % EXPERTS; dup = false; for (int l = 0; l < j; ++l) dup |= picks[i + l] == picks[i + j]; } while (dup); }
    if (argc > 3) { FILE* f = std::fopen(argv[3], "rb"); if (!f || std::fread(picks.data(), 4, picks.size(), f) != picks.size()) { std::fprintf(stderr, "picks: cannot read\n"); return 1; } std::fclose(f); }
    std::printf("cards %s, exchange %s, picks %s | ms a window, median of 60, each part alone in its own graph\n"
                "   T    whole | no xchg  mixers  dense   core  router  shared  experts   xchg  combine   head\n", a1.c_str(), way.c_str(), argc > 3 ? "recorded" : "random");
    if (const char* e = std::getenv("SMALL"); e && argc > 4) g_small = std::atoi(e);   // with masks: one set, the masks' windows
    else if (e) {   // SMALL=0,1,2,...: whole windows with each set of small kernels
        for (const char* q = e; *q;) {
            char* z; g_small = (int) std::strtol(q, &z, 10); q = *z ? z + 1 : z;
            std::printf("  small %2d: T1 %6.2f  T2 %6.2f  T3 %6.2f  T5 %6.2f\n", g_small, run<1>(C, picks, ALL), run<2>(C, picks, ALL), run<3>(C, picks, ALL), run<5>(C, picks, ALL)); std::fflush(stdout);
        }
        return 0;
    }
    if (argc > 4) {   // masks of parts at 3 tokens: the sum of the parts alone against the parts together
        for (int i = 4; i < argc; ++i) {
            const int m = std::atoi(argv[i]); double sum = 0;
            for (int b = 1; b <= HEADP; b <<= 1) if (m & b) sum += run<3>(C, picks, b);
            const double one = run<3>(C, picks, m);
            std::printf("  parts %3d: alone %6.2f, together %6.2f, more %5.2f\n", m, sum, one, one - sum);
        }
        return 0;
    }
    auto line = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        std::printf("  %2d  %7.2f |", T, run<T>(C, picks, ALL));
        for (int w : {ALL & ~XCHG, (int) MIX, (int) DENSE, (int) CORE, (int) ROUTE, (int) SHARED, (int) MOE, (int) XCHG, (int) COMB, (int) HEADP}) std::printf(" %7.2f", run<T>(C, picks, w));
        std::printf("\n"); std::fflush(stdout);
    };
    line(std::integral_constant<int, 1>{}); line(std::integral_constant<int, 2>{}); line(std::integral_constant<int, 3>{}); line(std::integral_constant<int, 5>{});
    return 0;
}

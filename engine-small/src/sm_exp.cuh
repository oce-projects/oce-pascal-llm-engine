// sm_exp.cuh: the experts of engine-small's two models that have them (Ling-3.0-tiny, MiniCPM5-15B-A2.5B): who takes a token, and the products with a matrix an
// expert. The model's file gives, in namespace sm: NE experts, in NG groups of which TG are used (1, 1: no groups), TK a token, FE their hidden units, ESC the
// factor on their shares. Included after sm_kern.cuh.
#pragma once
#include "sm_kern.cuh"

namespace sm {
static_assert(NE % 32 == 0 && NE <= 256, "small: experts");
// ------------------------------------------------------------------ the experts
// who takes the token: of the NG groups the TG with the best two experts, of theirs the TK best (sigmoid + bias); their share: sigmoid / its sum x ESC.
// For threads 0 .. NE - 1 of a block; lg in shared memory. own [T][TK]: (expert, its number among the expert's tokens if cnt)
__device__ __forceinline__ void pick(const float* lg, float* sel, float* gs, const float* __restrict__ bias, int t, int* cnt, int2* __restrict__ own, float* __restrict__ share, int K = TK) {
    const int e = threadIdx.x;
    const bool in = e < NE;
    const float p = in ? sigm(lg[e]) : 0.f;
    if (in) sel[e] = p + bias[e];
    __syncthreads();
    float mine = in ? sel[e] : -INFINITY;
    if (NG > 1) {
        if (e < NG) {
            float a = -INFINITY, b = -INFINITY;
            for (int j = 0; j < NE / NG; ++j) { const float v = sel[e * (NE / NG) + j]; if (v > a) b = a, a = v; else if (v > b) b = v; }
            gs[e] = a + b;
        }
        __syncthreads();
        mine = -INFINITY;
        if (in) {
            const int g = e / (NE / NG);
            int r = 0;
#pragma unroll
            for (int j = 0; j < NG; ++j) r += gs[j] > gs[g] || (gs[j] == gs[g] && j < g);
            if (r < TG) mine = sel[e];
        }
        __syncthreads();
        if (in) sel[e] = mine;
        __syncthreads();
    }
    int r = 0;
    if (in && mine > -INFINITY) for (int j = 0; j < NE; ++j) r += sel[j] > mine || (sel[j] == mine && j < e);
    const bool got = in && mine > -INFINITY && r < TK;
    const float z = block_sum(got ? p : 0.f, gs, NE / 32);   // 32 floats of room
    if (got) own[t * K + r] = make_int2(e, cnt ? atomicAdd(cnt + e, 1) : 0), share[t * K + r] = p / z * ESC;
    if (K > TK && e == 0) own[t * K + TK] = make_int2(NE, 0), share[t * K + TK] = 1.f;
}
// writing: the router's product and the choice in one block a token. R [NE][N] as bfloat16. Grid T
template <int K>
__global__ void __launch_bounds__(1024, 1) k_route_few(const uint16_t* __restrict__ R, const float* __restrict__ bias, const float* __restrict__ y, int2* __restrict__ own, float* __restrict__ share) {
    constexpr int RR = NE / 32;   // rows a warp
    __shared__ float4 X[N / 4];
    __shared__ float lg[NE], sel[NE], gs[32];
    const int tid = threadIdx.x, lane = tid & 31, r0 = (tid >> 5) * RR;
    if (tid < N / 4) X[tid] = __ldg((const float4*) (y + (size_t) blockIdx.x * N) + tid);
    const uint4* w = (const uint4*) (R + (size_t) r0 * N) + lane;
    float s[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) s[r] = 0.f;
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < N / 256; ++c) {
        const float4 a = X[c * 64 + 2 * lane], b = X[c * 64 + 2 * lane + 1];
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            const uint4 q = __ldg(w + r * (N / 8) + c * 32);
            s[r] = fmaf(a.x, ocr::b16lo(q.x), fmaf(a.y, ocr::b16hi(q.x), fmaf(a.z, ocr::b16lo(q.y), fmaf(a.w, ocr::b16hi(q.y), s[r]))));
            s[r] = fmaf(b.x, ocr::b16lo(q.z), fmaf(b.y, ocr::b16hi(q.z), fmaf(b.z, ocr::b16lo(q.w), fmaf(b.w, ocr::b16hi(q.w), s[r]))));
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) { const float v = wsum(s[r]); if (lane == 0) lg[r0 + r] = v; }
    __syncthreads();
    pick(lg, sel, gs, bias, blockIdx.x, nullptr, own, share, K);
}
// reading: the router's product, tiles of 32 rows by 32 tokens. Grid (NE / 32, T / 32 up), 64 threads
__global__ void __launch_bounds__(64) k_route_many(const uint16_t* __restrict__ R, const float* __restrict__ y, int T, float* __restrict__ lg) {
    __shared__ float sw[32][32], sx[32][32];
    const int tid = threadIdx.x, r0 = blockIdx.x * 32, t0 = blockIdx.y * 32, rg = tid & 7, tg = tid >> 3;
    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < N; k0 += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + 64 * j, r = u >> 3, c = (u & 7) * 4;
            const uint2 q = __ldg((const uint2*) (R + (size_t) (r0 + r) * N + k0 + c));
            *(float4*) &sw[r][c] = make_float4(ocr::b16lo(q.x), ocr::b16hi(q.x), ocr::b16lo(q.y), ocr::b16hi(q.y));
            *(float4*) &sx[r][c] = t0 + r < T ? __ldg((const float4*) (y + (size_t) (t0 + r) * N + k0 + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
#pragma unroll 1
        for (int c = 0; c < 32; c += 4) {
            float4 w[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = *(const float4*) &sw[rg * 4 + i][c], v[i] = *(const float4*) &sx[tg * 4 + i][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = fmaf(v[i].w, w[j].w, fmaf(v[i].z, w[j].z, fmaf(v[i].y, w[j].y, fmaf(v[i].x, w[j].x, s[i][j]))));
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (t0 + tg * 4 + i < T) lg[(size_t) (t0 + tg * 4 + i) * NE + r0 + rg * 4 + j] = s[i][j];
}
__global__ void __launch_bounds__(NE) k_choose(const float* __restrict__ L, const float* __restrict__ bias, int* __restrict__ cnt, int2* __restrict__ own, float* __restrict__ share) {
    __shared__ float lg[NE], sel[NE], gs[32];
    lg[threadIdx.x] = L[(size_t) blockIdx.x * NE + threadIdx.x];
    __syncthreads();
    pick(lg, sel, gs, bias, blockIdx.x, cnt, own, share);
}
struct Tiles { int n; oss::ETile t[1]; };   // up to 64 tokens of one expert each
__global__ void __launch_bounds__(NE) k_offsets(int* __restrict__ cnt, int* __restrict__ off, Tiles* __restrict__ J) {   // one block
    if (threadIdx.x) return;
    int a = 0, j = 0;
    for (int e = 0; e < NE; ++e) {
        const int n = cnt[e];
        off[e] = a;
        for (int k = 0; k < n; k += 64) J->t[j++] = oss::ETile{e, a + k, min(64, n - k)};
        a += n, cnt[e] = 0;
    }
    J->n = j;
}
__global__ void __launch_bounds__(192) k_place(int pairs, const int2* __restrict__ own, const int* __restrict__ off, int* __restrict__ tok, int* __restrict__ where) {
    const int i = blockIdx.x * 192 + threadIdx.x;
    if (i >= pairs) return;
    const int w = off[own[i].x] + own[i].y;
    tok[w] = i / TK, where[i] = w;
}
// the experts' products for oss::k_gemm8 (whole numbers): MANY: the tiles with more than 32 tokens, else the others
template <bool UP>
struct Exp8 {
    static constexpr bool MX = false;
    const int8_t* Q; const uint16_t* S;
    int K, rows;                 // columns; an expert's rows
    const Tiles* J;
    const int* tok;
    const int8_t* xq; const float* xd;
    float* y;                    // UP: [slot][FE], silu(gate) up; else [slot][N]
    bool many;
    struct Tile { size_t r; int r0, s0, n; };
    __device__ bool setup(Tile& c) const {
        if ((int) blockIdx.y >= J->n) return false;
        const oss::ETile t = J->t[blockIdx.y];
        if ((t.n > 32) != many) return false;
        c.r0 = blockIdx.x * 64, c.r = (size_t) t.e * rows + c.r0, c.s0 = t.s0, c.n = t.n;
        return true;
    }
    __device__ const uint8_t* wq(const Tile& c, int r) const { return (const uint8_t*) (Q + (c.r + r) * K); }
    __device__ const uint8_t* ws(const Tile& c, int r) const { return (const uint8_t*) (S + (c.r + r) * (K / 32)); }
    __device__ size_t xrow(const Tile& c, int t) const { return UP ? tok[c.s0 + t] : c.s0 + t; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int t, int r, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i)
            if (t + i < c.n)
#pragma unroll
                for (int j = 0; j < RL; j += UP ? 2 : 1) {
                    if (UP) y[(size_t) (c.s0 + t + i) * FE + (c.r0 + r + j) / 2] = silu(s[i][j]) * s[i][j + 1];
                    else y[(size_t) (c.s0 + t + i) * N + c.r0 + r + j] = s[i][j];
                }
    }
};

// ------------------------------------------------------------------ the experts in Q4_K, the file's own numbers in another order. A block of 32 weights is 16
// bytes: the first 16 weights are the low halves; w = d sc q - dmin m, sc and m (6 bits) two bytes a block, d and dmin (f16) a word for 8 blocks
struct Q4 {
    uint8_t* q = nullptr;      // [row][cols / 2]
    uint16_t* sm = nullptr;    // [row][cols / 32]
    uint32_t* dd = nullptr;    // [row][cols / 256]
    int rows = 0, cols = 0;
};
__device__ __forceinline__ float u2f(uint32_t v) { return __uint_as_float(0x4B000000u | v) - 8388608.f; }   // a whole number below 2^23
// four weights at once: a half byte in bits 16 to 19 of 2^23 is the number 2^16 (128 + q), so a multiply-add gives the weight itself, whole number, scale and least value
__device__ __forceinline__ float q4f(uint32_t v, int k, float e, float f) { return fmaf(__uint_as_float(__byte_perm(v, 0x4B000000u, 0x7044u | ((unsigned) k << 8))), e, f); }
__device__ __forceinline__ void q4_scale(uint32_t sm, uint32_t dd, float& d, float& m) {
    const float2 h = __half22float2(*(const __half2*) &dd);
    d = h.x * u2f(sm & 255u), m = h.y * u2f(sm >> 8);
}
// writing, several tokens: an expert that more than one of them takes is read once for up to four. Who shares: J [..], the pairs (token, pick) own [pairs]
struct EJob { int e, n, slot[4]; };
struct EJobs { int n; EJob j[MAXB * TK]; };
__global__ void __launch_bounds__(NE) k_share(const int2* __restrict__ own, int pairs, EJobs* __restrict__ J) {   // one block, a thread an expert
    __shared__ int who[MAXB * TK], cnt[NE];
    const int e = threadIdx.x;
    if (e < pairs) who[e] = own[e].x;
    __syncthreads();
    int c = 0, at = 0;
    for (int i = 0; i < pairs; ++i) c += who[i] == e;
    cnt[e] = (c + 3) >> 2;
    __syncthreads();
    for (int i = 0; i < e; ++i) at += cnt[i];
    EJob o;
    int k = 0;
    for (int i = 0; i < pairs; ++i)
        if (who[i] == e) {
            o.slot[k & 3] = i, ++k;
            if ((k & 3) == 0 || k == c) o.e = e, o.n = ((k - 1) & 3) + 1, J->j[at++] = o;
        }
    if (e == NE - 1) J->n = at;
}
// an expert's matrix of writing: FOUR: Q4_K, else Q8_0
struct EMat { Q4 f; const int8_t* q; const uint16_t* s; };
static_assert(MAXB * TK <= NE, "small: k_share has a thread an expert");
// writing: R rows a warp of an expert by the vectors of the 1 to 4 pairs that take it: their tokens' (EPI 2: rows in pairs, silu(gate) up) or their own. A lane has a
// block of 32 columns: 2,048 columns are two steps; with 512 (one step) and 1,536 (three) half a warp has a set of rows, and a warp does two. A block goes on to G sets of rows: the next piece of weights is
// asked for before this one is summed. per: experts a token. Grid (rows / (8 R G 32 / LW), pairs): past the last job nothing is done
template <bool FOUR, int COLS, int R, int EPI, int G>
struct ExpProd {
    static constexpr int LW = COLS % 1024 ? 16 : 32, ST = COLS / 32 / LW, NS = 32 / LW, W = FOUR ? 1 : 2;
    template <int M>
    static __device__ __forceinline__ void run(const EMat& w, const EJob& j, int rows, int per, const float* __restrict__ x, float* __restrict__ y, int ys, float4 (*sx)[COLS / 4]) {
        constexpr int SET = 8 * NS * R;   // rows a set
        const int tid = threadIdx.x, lane = tid & 31, l = lane & (LW - 1), r1 = blockIdx.x * (SET * G) + ((tid >> 5) * NS + lane / LW) * R;
        const size_t row1 = (size_t) j.e * rows + r1;
#pragma unroll
        for (int i = 0; i < (M * COLS / 4 + 255) / 256; ++i) {   // sx [vector][step][4 numbers][block]
            const int v = (tid + 256 * i) / (COLS / 4), u = (tid + 256 * i) % (COLS / 4), b = u >> 3;
            if (v < M) sx[v][((b / LW) * 8 + (u & 7)) * LW + (b & (LW - 1))] = __ldg((const float4*) (x + (size_t) (EPI == 2 ? j.slot[v] / per : j.slot[v]) * COLS) + u);
        }
        uint4 q[R][W];
        uint32_t sc[R], dd[R];
        auto fetch = [&](int n) {
            const int b = (n % ST) * LW + l;
            const size_t row = row1 + n / ST * SET;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (FOUR) {
                    q[r][0] = __ldg((const uint4*) (w.f.q + (row + r) * (COLS / 2)) + b);
                    sc[r] = __ldg((const unsigned short*) w.f.sm + (row + r) * (COLS / 32) + b), dd[r] = __ldg(w.f.dd + (row + r) * (COLS / 256) + (b >> 3));
                } else {
                    const uint4* p = (const uint4*) (w.q + (row + r) * COLS) + 2 * b;
#pragma unroll
                    for (int i = 0; i < W; ++i) q[r][i] = __ldg(p + i);
                    sc[r] = __ldg((const unsigned short*) w.s + (row + r) * (COLS / 32) + b);
                }
            }
        };
        fetch(0);
        __syncthreads();
#pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int r0 = r1 + g * SET;
            float s[M][R];
#pragma unroll
            for (int t = 0; t < M; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r) s[t][r] = 0.f;
#pragma unroll
            for (int st = 0; st < ST; ++st) {
                uint4 a[R][W];
                float e[R], f[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int i = 0; i < W; ++i) a[r][i] = q[r][i];
                    if (FOUR) {
                        float d, m;
                        q4_scale(sc[r], dd[r], d, m);
                        e[r] = d * 1.52587890625e-5f, f[r] = -fmaf(128.f, d, m);
                    } else {
                        const float d = __half2float(__ushort_as_half((unsigned short) sc[r]));
                        e[r] = d * 0.00390625f, f[r] = d * -32896.f;
                    }
                }
                if (g * ST + st + 1 < G * ST) fetch(g * ST + st + 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {   // four weights of every row, then a vector at a time
                    float k[R][4];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint4 g = a[r][FOUR ? 0 : i >> 2];
                        const uint32_t u = (i & 3) == 0 ? g.x : (i & 3) == 1 ? g.y : (i & 3) == 2 ? g.z : g.w, v = FOUR ? u >> (i & 4) & 0x0F0F0F0Fu : u ^ 0x80808080u;
#pragma unroll
                        for (int c = 0; c < 4; ++c) k[r][c] = FOUR ? q4f(v, c, e[r], f[r]) : q8f(v, c, e[r], f[r]);
                    }
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const float4 xx = sx[t][(st * 8 + i) * LW + l];
#pragma unroll
                        for (int r = 0; r < R; ++r) s[t][r] = fmaf(k[r][3], xx.w, fmaf(k[r][2], xx.z, fmaf(k[r][1], xx.y, fmaf(k[r][0], xx.x, s[t][r]))));
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                float* o = y + (size_t) j.slot[t] * ys;
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int k = LW / 2; k; k >>= 1) s[t][r] += __shfl_xor_sync(0xffffffffu, s[t][r], k);
                    if (EPI == 2) {
                        if (r & 1 && l == 0) o[(r0 + r) >> 1] = silu(s[t][r - 1]) * s[t][r];
                    } else if (l == 0) o[r0 + r] = s[t][r];
                }
            }
        }
    }
};
template <bool FOUR, int COLS, int R, int EPI, int G, int MOST>
__global__ void __launch_bounds__(256, MOST == 1 ? 2 : 3) k_exp(const EMat w, const int2* __restrict__ own, const EJobs* __restrict__ J, int rows, int per, const float* __restrict__ x, float* __restrict__ y, int ys) {
    __shared__ float4 sx[MOST][COLS / 4];
    using P = ExpProd<FOUR, COLS, R, EPI, G>;
    EJob j;
    if (MOST == 1) j.e = own[blockIdx.y].x, j.n = 1, j.slot[0] = blockIdx.y;
    else {
        if ((int) blockIdx.y >= J->n) return;
        j = J->j[blockIdx.y];
    }
    if (MOST == 1 || j.n == 1) P::template run<1>(w, j, rows, per, x, y, ys, sx);
    else if (j.n == 2) P::template run<2>(w, j, rows, per, x, y, ys, sx);
    else if (j.n == 3) P::template run<3>(w, j, rows, per, x, y, ys, sx);
    else P::template run<4>(w, j, rows, per, x, y, ys, sx);
}
}  // namespace sm

// mc_kern.cuh: the kernels of engine-small for MiniCPM5-15B-A2.5B (GGUF architecture minicpm5_moe) on one Pascal card, several chats at a time. 28 layers of
// attention over all positions, 32 heads that share keys and values in two groups of 16, and a gate for every number that comes out; a dense layer, then 27
// with 160 experts, 16 of them a token, and a shared one. Most of the experts are in the file's Q4_K format: 4 bits a weight, a scale and a least value for
// every 32. The math is llama.cpp's (src/models/minicpm5-moe.cpp, ggml-quants.c, MIT), written anew.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sm {
constexpr int N = 2048, NL = 28, FD = 8192, QH = 32, KVG = 2, HPG = QH / KVG, VD = 128, ROT = 128, DQ = QH * VD;   // attention: 16 heads a group, 128 numbers each
constexpr int RATT = 2 * DQ + 2 * KVG * VD;                                                         // rows of the joined matrix: q, gate, k, v
constexpr int NE = 160, NG = 1, TG = 1, TK = 16, FE = 512, VOCAB = 130560;                          // experts: 16 of 160 a token
constexpr int PG = 2048;                                                                            // positions a page of keys
constexpr size_t OKS = (size_t) PG * VD, OV = OKS + (size_t) PG * (VD / 16), OVS = OV + (size_t) PG * VD, GBY = OVS + (size_t) PG * 2;   // in a group's page (sm_att.cuh): 266 bytes a key
constexpr size_t PAGE = KVG * GBY / 2;                                                              // a page of a layer, in numbers of 16 bits
__host__ __device__ constexpr int gate_row(int h) { return DQ + h * VD; }                           // a head's gates in a row of the joined matrix
constexpr int SS = 0, LS = 0;                                                                       // no recurrent layer
constexpr float KSC = 0.08838834764831845f, ESC = 3.66f;                                            // 1 / sqrt(128); the factor on the experts' shares
}  // namespace sm
#include "sm_att.cuh"
#include "sm_exp.cuh"

namespace sm {
static_assert(HPG == 16 && VD == 128 && ROT == VD && AKEYS == 256, "small: attention's shape");
// ------------------------------------------------------------------ attention
// after the joined product p [T][RATT]: queries and keys turned to the position, all to whole numbers: the queries q [T][QH][128] with a scale every 32 (times
// 1 / sqrt(128)), keys and values in their page. Grid (QH + 2 KVG, T): a row of 128
__global__ void __launch_bounds__(VD) k_mq_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float2* __restrict__ cs, int8_t* __restrict__ q, float* __restrict__ qd,
                                              __half* __restrict__ pool) {
    __shared__ float red[VD / 32];
    const int r = blockIdx.x, t = blockIdx.y, i = threadIdx.x, lane = i & 31, g = r - QH;
    const Tok T = tk[t];
    const float* v = p + (size_t) t * RATT + (r < QH ? r * VD : 2 * DQ + g * VD);
    float x = v[i];
    if (r < QH + KVG) {
        const int j = i & (ROT / 2 - 1);
        const float2 c = cs[(size_t) T.pos * (ROT / 2) + j];
        x = i < ROT / 2 ? fmaf(x, c.x, -v[j + ROT / 2] * c.y) : fmaf(v[j], c.y, x * c.x);
    }
    float m = most(fabsf(x));
    if (r < QH) {
        const float sc = scale8(m);
        q[((size_t) t * QH + r) * VD + i] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
        if (lane == 0) qd[((size_t) t * QH + r) * (VD / 32) + (i >> 5)] = __uint_as_float((__float_as_uint(sc * KSC) + 2u) & ~3u);
        return;
    }
    int8_t* P = (int8_t*) (pool + (size_t) T.page * PAGE) + (size_t) (g % KVG) * GBY;
    const int key = T.pos & (PG - 1);
    __half h;
    if (g < KVG) {
        const float sc = half8(m, h);
        P[(size_t) (key >> 5) * 32 * VD + (i >> 4) * 512 + (key & 31) * 16 + (i & 15)] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
        if (lane == 0) ((__half*) (P + OKS))[key * (VD / 32) + (i >> 5)] = h;
        return;
    }
    if (lane == 0) red[i >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < VD / 32; ++j) m = fmaxf(m, red[j]);
    const float sc = half8(m, h);
    P[OV + ((size_t) (key >> 5) * VD + i) * 32 + (key & 31)] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
    if (i == 0) ((__half*) (P + OVS))[key] = h;
}
// the greatest of 16 numbers a lane over a warp, 16 exchanges instead of 80: lane l has the one of m[l / 2]
template <int W, int O>
struct Most {
    static __device__ __forceinline__ void run(float* v, int lane) {
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < W / 2; ++i) {
            const float a = v[i], b = v[i + W / 2];
            v[i] = fmaxf(up ? b : a, __shfl_xor_sync(0xffffffffu, up ? a : b, O));
        }
        Most<W / 2, O / 2>::run(v, lane);
    }
};
template <int O>
struct Most<1, O> {
    static __device__ __forceinline__ void run(float* v, int) { v[0] = fmaxf(v[0], __shfl_xor_sync(0xffffffffu, v[0], O)); }
};
// writing: 256 keys for the 16 heads of a group: the values' sum by the weights e^(score - the best here) a [job][head][128], the weights' sum su and the best score mx
// [job][head]. Scores: a thread has a key whole. Weights: whole numbers up to 127 a tile of 32 keys, the scale of the key's value in them; what they round to is what
// is added up in su. Sums: a thread has a number of all the values, for 8 of the heads. Grid (KVG, jobs)
__global__ void __launch_bounds__(256, 2) k_mq_att(const AJob* __restrict__ J, const int8_t* __restrict__ q, const float* __restrict__ qd, const __half* __restrict__ pool, float* __restrict__ a,
                                                   float* __restrict__ su, float* __restrict__ mx) {
    constexpr int HT = HPG / 2;
    __shared__ uint4 Q[HPG][VD / 16], E[HPG][AKEYS / 16];
    __shared__ float Qd[HPG][VD / 32], Ed[HPG][8], red[8][HPG], rez[8][HPG], best[HPG];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const int8_t* P = (const int8_t*) (pool + (size_t) j.page * PAGE) + (size_t) g * GBY;
    const size_t h0 = (size_t) j.t * QH + g * HPG;
    if (tid < HPG * VD / 16) Q[tid / (VD / 16)][tid % (VD / 16)] = __ldg((const uint4*) (q + h0 * VD) + tid);
    if (tid < HPG * VD / 32) Qd[tid / (VD / 32)][tid % (VD / 32)] = __ldg(qd + h0 * (VD / 32) + tid);
    const bool in = tid < j.n;
    const int key = j.k0 + tid;
    const uint4* kp = (const uint4*) (P + (size_t) ((j.k0 >> 5) + wp) * 32 * VD) + lane;
    const uint2 kh = __ldg((const uint2*) (P + OKS) + key);
    const float2 k01 = __half22float2(*(const __half2*) &kh.x), k23 = __half22float2(*(const __half2*) &kh.y);
    const float kd[4] = {k01.x, k01.y, k23.x, k23.y};
    const float sv = in ? h16((const uint16_t*) (P + OVS) + key) : 0.f, vm = most(sv), part = vm > 0.f ? sv / vm : 0.f;
    float s[HPG], m[HPG];
#pragma unroll
    for (int i = 0; i < HPG; ++i) s[i] = 0.f;
    uint4 w = __ldg(kp), w2 = __ldg(kp + 32);
    __syncthreads();
#pragma unroll 1
    for (int b = 0; b < VD / 32; ++b) {
        const uint4 x = w, y = w2;
        if (b + 1 < VD / 32) w = __ldg(kp + (2 * b + 2) * 32), w2 = __ldg(kp + (2 * b + 3) * 32);
        const float kb = kd[b];
#pragma unroll
        for (int i = 0; i < HPG; ++i) s[i] = fmaf((__int_as_float(dot16(y, Q[i][2 * b + 1], dot16(x, Q[i][2 * b], ZERO8))) - 12582912.f) * Qd[i][b], kb, s[i]);
    }
#pragma unroll
    for (int i = 0; i < HPG; ++i) m[i] = s[i] = in ? s[i] : -1e30f;
    Most<HPG, 16>::run(m, lane);
    if (!(lane & 1)) red[wp][lane >> 1] = m[0];   // the best of a tile
    __syncthreads();
    if (tid < HPG) {
        float b = red[0][tid];
#pragma unroll
        for (int i = 1; i < 8; ++i) b = fmaxf(b, red[i][tid]);
        best[tid] = b, mx[(size_t) jb * QH + g * HPG + tid] = b;
    }
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        const float e = in ? __expf(s[i] - red[wp][i]) : 0.f;
        const int v = __float2int_rn(e * part * 127.f);
        ((uint8_t*) E[i])[tid] = (uint8_t) v;
        s[i] = part > 0.f ? v / (127.f * part) : e;
    }
    ocr::Butterfly<HPG, 16>::run(s, lane);
    __syncthreads();
    if (!(lane & 1)) {
        const int h = lane >> 1;
        const float c = __expf(red[wp][h] - best[h]);
        Ed[h][wp] = c * vm * (1.f / 127.f), rez[wp][h] = s[0] * c;
    }
    __syncthreads();
    if (tid < HPG) {
        float z = 0.f;
#pragma unroll
        for (int o = 0; o < 8; ++o) z += rez[o][tid];
        su[(size_t) jb * QH + g * HPG + tid] = z;
    }
    const int d = tid & (VD - 1), h1 = (tid >> 7) * HT, tiles = (j.n + 31) >> 5;
    const uint4* vp = (const uint4*) (P + OV + ((size_t) (j.k0 >> 5) * VD + d) * 32);
    float o[HT];
#pragma unroll
    for (int i = 0; i < HT; ++i) o[i] = 0.f;
#pragma unroll 1
    for (int t0 = 0; t0 < tiles; t0 += 4) {
        uint4 b[4][2];
#pragma unroll
        for (int k = 0; k < 4; ++k) b[k][0] = __ldg(vp + (size_t) (t0 + k) * VD * 2), b[k][1] = __ldg(vp + (size_t) (t0 + k) * VD * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < HT; ++i)
                o[i] = fmaf(__int_as_float(dot16(b[k][1], E[h1 + i][2 * (t0 + k) + 1], dot16(b[k][0], E[h1 + i][2 * (t0 + k)], ZERO8))) - 12582912.f, Ed[h1 + i][t0 + k], o[i]);
    }
#pragma unroll
    for (int i = 0; i < HT; ++i) a[((size_t) jb * QH + g * HPG + h1 + i) * VD + d] = o[i];
}
// the jobs of a token put together, times the sigmoid of its gates: o [T][QH][128]. rg [T]: its jobs (first, past the last). Grid (QH, T)
__global__ void __launch_bounds__(VD) k_mq_out(const int2* __restrict__ rg, const float* __restrict__ a, const float* __restrict__ su, const float* __restrict__ mx, const float* __restrict__ p, float* __restrict__ o) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int2 r = rg[t];
    float m = -INFINITY, v = 0.f, s = 0.f;
#pragma unroll 8
    for (int j = r.x; j < r.y; ++j) m = fmaxf(m, __ldg(mx + (size_t) j * QH + h));
#pragma unroll 8
    for (int j = r.x; j < r.y; ++j) {   // eight at a time: their numbers are asked for together
        const float f = __expf(__ldg(mx + (size_t) j * QH + h) - m);
        v = fmaf(__ldg(a + ((size_t) j * QH + h) * VD + i), f, v), s = fmaf(__ldg(su + (size_t) j * QH + h), f, s);
    }
    o[((size_t) t * QH + h) * VD + i] = v / s * sigm(p[(size_t) t * RATT + DQ + h * VD + i]);
}
// ------------------------------------------------------------------ reading with the experts in Q4_K
// reading: dn::k_i8 and, for every 32 numbers, their sum (the whole numbers' sum times the scale): what the least values are multiplied by. Grid (K / 256 up, T)
__global__ void __launch_bounds__(256) k_i8s(const float* __restrict__ x, int K, int8_t* __restrict__ q, float* __restrict__ d, float* __restrict__ z) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t t = blockIdx.y;
    if (b * 32 >= K) return;
    const float v = x[t * K + b * 32 + lane];
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    const float sc = __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 2u) & ~3u);   // as in dn::k_i8
    const float w = sc > 0.f ? (float) max(-127, min(127, __float2int_rn(v / sc))) : 0.f, sum = wsum(w);
    q[t * K + b * 32 + lane] = (int8_t) (int) w;
    if (lane == 0) d[t * (K / 32) + b] = sc, z[t * (K / 32) + b] = sum * sc;
}
// reading: 64 rows of an expert by up to 64 of its tokens (NT 128) or 32 (NT 64), whole numbers: oss::k_gemm8 with Q4_K's half bytes, its scales and the least values'
// share. UP: silu(gate) up of the slots' tokens' vectors, [slot][FE]; else [slot][N], a slot's own vector. Grid (rows / 64, tiles). MANY: the tiles of more than 32 tokens
struct Four8 {
    Q4 w;
    int rows;
    const Tiles* J;
    const int* tok;
    const int8_t* xq; const float *xd, *xz;
    float* y;
};
template <bool UP, int NT, int BPS>
__global__ void __launch_bounds__(NT, BPS) k_four8(const Four8 p) {
    constexpr int K = UP ? N : FE, RG = 16, RL = 4, TL = 8, KB = 4, BM = RG * RL, BT = NT / RG * TL, WPT = BM * KB * 2 / NT, XPT = BT * KB * 2 / NT, NB = K / 32;
    __shared__ uint4 sw[BM][2 * KB], sx[BT][2 * KB];
    __shared__ float4 swd[BM], swm[BM], sxd[BT], sxz[BT];
    if ((int) blockIdx.y >= p.J->n) return;
    const oss::ETile c = p.J->t[blockIdx.y];
    if ((c.n > 32) != (NT == 128)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG, r0 = blockIdx.x * 64;
    const size_t R0 = (size_t) c.e * p.rows + r0;
    const bool idle = ti * TL >= c.n;
    auto xrow = [&](int t) -> size_t { t = c.s0 + min(t, c.n - 1); return UP ? p.tok[t] : t; };
    const uint4* pw = (const uint4*) (p.w.q + (R0 + tid / (2 * KB)) * (K / 2)) + (tid % (2 * KB) >> 1);   // the block of this thread's piece; its rows lie jw apart
    const size_t jw = (size_t) (NT / (2 * KB)) * NB;
    const uint4* px[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) px[j] = (const uint4*) (p.xq + xrow((tid + j * NT) / (2 * KB)) * K) + tid % (2 * KB);
    const size_t rs = R0 + tid % BM, xs = xrow(tid % BT) * NB;
    uint4 wv[WPT], xv[XPT];
    uint2 sc = make_uint2(0u, 0u);
    uint32_t dd = 0u;
    float4 xd = make_float4(0.f, 0.f, 0.f, 0.f), xz = xd;
    auto fetch = [&](int b) {
#pragma unroll
        for (int j = 0; j < WPT; ++j) wv[j] = __ldg(pw + j * jw + b);
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = __ldg(px[j] + 2 * b);
        if (tid < BM) sc = __ldg((const uint2*) (p.w.sm + rs * NB + b)), dd = __ldg(p.w.dd + rs * (NB / 8) + (b >> 3));
        if (tid < BT) xd = __ldg((const float4*) (p.xd + xs + b)), xz = __ldg((const float4*) (p.xz + xs + b));
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch(0);
#pragma unroll 1
    for (int b0 = 0; b0 < NB; b0 += KB) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + j * NT, h = 4 * (u & 1);
            const uint4 v = wv[j];
            sw[u / (2 * KB)][u % (2 * KB)] = make_uint4(v.x >> h & 0x0F0F0F0Fu, v.y >> h & 0x0F0F0F0Fu, v.z >> h & 0x0F0F0F0Fu, v.w >> h & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) sx[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = xv[j];
        if (tid < BM) {
            float d[4], m[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q4_scale((i < 2 ? sc.x : sc.y) >> 16 * (i & 1) & 0xffffu, dd, d[i], m[i]);
            swd[tid] = make_float4(d[0], d[1], d[2], d[3]), swm[tid] = make_float4(m[0], m[1], m[2], m[3]);
        }
        if (tid < BT) sxd[tid] = xd, sxz[tid] = xz;
        if (b0 + KB < NB) fetch(b0 + KB);
        __syncthreads();
        if (idle) continue;
#pragma unroll 1
        for (int st = 0; st < KB; ++st) {
            const int b = ((tid >> 1) + st) & (KB - 1);
            int a[TL][RL];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cu = 2 * b + ((tid ^ j) & 1);
                uint4 w[RL], x[TL];
#pragma unroll
                for (int r = 0; r < RL; ++r) w[r] = sw[ni * RL + r][cu];
#pragma unroll
                for (int i = 0; i < TL; ++i) x[i] = sx[ti * TL + i][cu];
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r)
                        a[i][r] = __dp4a((int) w[r].w, (int) x[i].w, __dp4a((int) w[r].z, (int) x[i].z,
                                  __dp4a((int) w[r].y, (int) x[i].y, __dp4a((int) w[r].x, (int) x[i].x, j ? a[i][r] : 0x4B400000))));
            }
            float dw[RL], mw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b], mw[r] = -((const float*) &swm[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b], off = dx * -12582912.f, z = ((const float*) &sxz[ti * TL + i])[b];   // off is exact
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], fmaf(z, mw[r], s[i][r]));
            }
        }
    }
    if (idle) return;
#pragma unroll
    for (int i = 0; i < TL; ++i)
        if (ti * TL + i < c.n)
#pragma unroll
            for (int j = 0; j < RL; j += UP ? 2 : 1) {
                const size_t t = c.s0 + ti * TL + i;
                if (UP) p.y[t * FE + (r0 + ni * RL + j) / 2] = silu(s[i][j]) * s[i][j + 1];
                else p.y[t * N + r0 + ni * RL + j] = s[i][j];
            }
}
}  // namespace sm

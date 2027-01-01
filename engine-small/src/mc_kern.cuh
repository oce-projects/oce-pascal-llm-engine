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
constexpr size_t PAGE = (size_t) PG * KVG * 2 * VD;                                                 // numbers a page, a layer
constexpr int SS = 0, LS = 0;                                                                       // no recurrent layer
constexpr float KSC = 0.08838834764831845f, ESC = 3.66f;                                            // 1 / sqrt(128); the factor on the experts' shares
}  // namespace sm
#include "sm_exp.cuh"

namespace sm {
static_assert(HPG == 16 && VD == 128 && ROT == VD, "small: attention's shape");
// ------------------------------------------------------------------ attention. Where a page has number d of key k (w 0) or of its value (w 1), group g: tiles of
// 32 keys, pieces of 8 numbers
__host__ __device__ __forceinline__ size_t at_kv(int g, int w, int k, int d) {
    return ((size_t) (g * 2 + w) * PG + (k >> 5) * 32) * VD + (d >> 3) * 256 + (k & 31) * 8 + (d & 7);
}
// after the joined product p [T][RATT]: queries and keys turned to the position; keys and values kept as f16. Grid (QH + 2 KVG, T): a row of 128
__global__ void __launch_bounds__(VD) k_mq_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float2* __restrict__ cs, float* __restrict__ q, __half* __restrict__ pool) {
    const int r = blockIdx.x, t = blockIdx.y, i = threadIdx.x, g = r - QH;
    const Tok T = tk[t];
    const float* v = p + (size_t) t * RATT + (r < QH ? r * VD : 2 * DQ + g * VD);
    float x = v[i];
    if (r < QH + KVG) {
        const int j = i & (ROT / 2 - 1);
        const float2 c = cs[(size_t) T.pos * (ROT / 2) + j];
        x = i < ROT / 2 ? fmaf(x, c.x, -v[j + ROT / 2] * c.y) : fmaf(v[j], c.y, x * c.x);
    }
    if (r < QH) q[((size_t) t * QH + r) * VD + i] = x;
    else pool[(size_t) T.page * PAGE + at_kv(g % KVG, g / KVG, T.pos & (PG - 1), i)] = __float2half(x);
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
// writing: 256 keys for the 16 heads of a group, read once for all: their weights e^(score - the best here), the values' sum by these weights a [job][head][128],
// the weights' sum su and the best score mx [job][head]. Scores: a lane has a key whole. Sums: the values of 32 keys at a time in shared memory, a thread has 8
// numbers of a head. Grid (KVG, jobs)
__global__ void __launch_bounds__(256, 2) k_mq_att(const AJob* __restrict__ J, const float* __restrict__ q, const __half* __restrict__ pool, float* __restrict__ a, float* __restrict__ su, float* __restrict__ mx) {
    __shared__ float4 M[1024];                  // first the queries [32 pieces of 4][head], then the values [key of 32][half of 8][16 pieces]
    __shared__ float4 E[HPG / 4][AKEYS];
    __shared__ float red[8][HPG], best[HPG];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const __half* P = pool + (size_t) j.page * PAGE;
    const float4* qp = (const float4*) (q + ((size_t) j.t * QH + g * HPG) * VD);   // [head][32 pieces]
#pragma unroll
    for (int i = 0; i < 2; ++i) { const int u = tid + 256 * i; M[u] = __ldg(qp + (u & 15) * 32 + (u >> 4)); }
    const bool in = tid < j.n;
    const uint4* kp = (const uint4*) (P + at_kv(g, 0, j.k0 + wp * 32, 0)) + lane;
    float s[HPG];
#pragma unroll
    for (int i = 0; i < HPG; ++i) s[i] = 0.f;
    uint4 w = __ldg(kp), w2 = __ldg(kp + 32);
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < VD / 8; c += 2) {
        float f[8], e[8];
        h8(w, f), h8(w2, e);
        if (c + 2 < VD / 8) w = __ldg(kp + (c + 2) * 32), w2 = __ldg(kp + (c + 3) * 32);
#pragma unroll
        for (int i = 0; i < HPG; ++i) {
            const float4 x = M[(2 * c) * 16 + i], y = M[(2 * c + 1) * 16 + i], z = M[(2 * c + 2) * 16 + i], u = M[(2 * c + 3) * 16 + i];
            s[i] = fmaf(x.w, f[3], fmaf(x.z, f[2], fmaf(x.y, f[1], fmaf(x.x, f[0], s[i]))));
            s[i] = fmaf(y.w, f[7], fmaf(y.z, f[6], fmaf(y.y, f[5], fmaf(y.x, f[4], s[i]))));
            s[i] = fmaf(z.w, e[3], fmaf(z.z, e[2], fmaf(z.y, e[1], fmaf(z.x, e[0], s[i]))));
            s[i] = fmaf(u.w, e[7], fmaf(u.z, e[6], fmaf(u.y, e[5], fmaf(u.x, e[4], s[i]))));
        }
    }
    float m[HPG];
#pragma unroll
    for (int i = 0; i < HPG; ++i) m[i] = s[i] = in ? s[i] * KSC : -INFINITY;
    Most<HPG, 16>::run(m, lane);
    if (!(lane & 1)) red[wp][lane >> 1] = m[0];
    __syncthreads();
    if (tid < HPG) {
        float b = red[0][tid];
#pragma unroll
        for (int i = 1; i < 8; ++i) b = fmaxf(b, red[i][tid]);
        best[tid] = b, mx[(size_t) jb * QH + g * HPG + tid] = b;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < HPG; ++i) s[i] = in ? expf(s[i] - best[i]) : 0.f;
#pragma unroll
    for (int i = 0; i < HPG; i += 4) E[i >> 2][tid] = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
    ocr::Butterfly<HPG, 16>::run(s, lane);
    __syncthreads();
    if (!(lane & 1)) red[wp][lane >> 1] = s[0];
    // the values: thread (head 2 wp + lane / 16, piece lane % 16); it stages 2 keys by 16 pieces a warp
    const uint4* vp = (const uint4*) (P + at_kv(g, 1, j.k0, 0));
    const int tiles = (j.n + 31) >> 5, pc = lane & 15, hd = 2 * wp + (lane >> 4);
    uint4 b[2];
    auto fetch = [&](int t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) b[i] = __ldg(vp + (size_t) t * 4 * VD + pc * 32 + 16 * i + hd);
    };
    fetch(0);
    __syncthreads();
    if (tid < HPG) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += red[i][tid];
        su[(size_t) jb * QH + g * HPG + tid] = z;
    }
    float v[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) v[d] = 0.f;
#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float f[8];
            h8(b[i], f);
            const int k = 16 * i + hd;
            M[k * 32 + pc] = make_float4(f[0], f[1], f[2], f[3]), M[k * 32 + 16 + pc] = make_float4(f[4], f[5], f[6], f[7]);
        }
        if (t + 1 < tiles) fetch(t + 1);
        __syncthreads();
        const float* e = (const float*) &E[hd >> 2][t * 32] + (hd & 3);
#pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            const float c = e[k * 4];
            const float4 x = M[k * 32 + pc], y = M[k * 32 + 16 + pc];
            v[0] = fmaf(c, x.x, v[0]), v[1] = fmaf(c, x.y, v[1]), v[2] = fmaf(c, x.z, v[2]), v[3] = fmaf(c, x.w, v[3]);
            v[4] = fmaf(c, y.x, v[4]), v[5] = fmaf(c, y.y, v[5]), v[6] = fmaf(c, y.z, v[6]), v[7] = fmaf(c, y.w, v[7]);
        }
        __syncthreads();
    }
    float4* o = (float4*) (a + ((size_t) jb * QH + g * HPG + hd) * VD + pc * 8);
    o[0] = make_float4(v[0], v[1], v[2], v[3]), o[1] = make_float4(v[4], v[5], v[6], v[7]);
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
// ---- reading: with 28 layers of this attention the sums over the keys are most of a long prompt's time, so they are made with whole numbers of 8 bits (dp4a), and
// the scores never leave the block that makes them. First a chat's keys and values are written out as such: K [g][key][128], a scale Kd every 32 numbers of a key;
// V [g][tile of 32 keys][number][key], a scale Vd every 32 keys of a number: the sums run over those. Grid (tiles of 32 keys, KVG); pg: the chat's pages; room: keys
// a group has place for. Keys past the last become 0
__device__ __forceinline__ float scale8(float m) { return __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 2u) & ~3u); }   // 22 bits: times 1.5 x 2^23 it stays exact
__global__ void __launch_bounds__(256) k_mq_open(const __half* __restrict__ pool, const int* __restrict__ pg, int end, size_t room, int8_t* __restrict__ K, float* __restrict__ Kd,
                                                 int8_t* __restrict__ V, float* __restrict__ Vd) {
    const int t = blockIdx.x, g = blockIdx.y, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, k0 = t * 32, key = k0 + lane, w = wp >> 2, q = wp & 3;
    const uint4* u = (const uint4*) (pool + (size_t) pg[k0 / PG] * PAGE + at_kv(g, w, k0 % PG, q * 32)) + lane;
    const bool in = key < end;
    float f[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        h8(__ldg(u + c * 32), f[c]);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[c][i] = in ? f[c][i] : 0.f;
    }
    if (!w) {   // 32 numbers of a key
        float m = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(f[c][i]));
        const float sc = scale8(m), r = sc > 0.f ? 1.f / sc : 0.f;
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i] |= (uint32_t) (max(-127, min(127, __float2int_rn(f[i >> 1][(i & 1) * 4 + j] * r))) & 255) << 8 * j;
        }
        uint4* d = (uint4*) (K + (g * room + key) * VD + q * 32);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]), d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        Kd[(g * room + key) * (VD / 32) + q] = sc;
        return;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) {   // a number of 32 keys
            float m = fabsf(f[c][i]);
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float sc = scale8(m);
            const int d = q * 32 + c * 8 + i;
            V[(g * room + k0) * VD + d * 32 + lane] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(f[c][i] / sc))) : 0);
            if (lane == 0) Vd[(g * room + k0) / 32 * VD + d] = sc;
        }
}
// Then a block has 8 TL queries (the 16 heads of a group, of TL / 2 tokens) and goes over the keys 64 at a time: scores; their weights e^(s - the best of 32 keys) in
// whole numbers up to 127, with a scale e^(that best - the best so far) / 127; the values' sum by these weights, kept in the threads, made smaller when a better key comes.
// Q [n][QH][128] and its scales; p the joined product: the sums go out times its gates, o [n][QH][128]. Grid (n / (TL / 2) up, KVG)
template <int TL>
__global__ void __launch_bounds__(128, 3) k_mq_read(const int8_t* __restrict__ Q, const float* __restrict__ Qd, const int8_t* __restrict__ K, const float* __restrict__ Kd, const int8_t* __restrict__ V,
                                                    const float* __restrict__ Vd, size_t room, int n, int pos, const float* __restrict__ p, float* __restrict__ o) {
    constexpr int TQ = 8 * TL, TOK = TQ / HPG, RL = 4, DL = VD / 16, XQ = TQ * 8 / 128;
    constexpr float NO = -1e30f;
    __shared__ uint4 qs[TQ][8], ks[64][8], vs[VD][4], es[TQ][4];
    __shared__ float4 qd[TQ], kd[64];
    __shared__ float2 vd[VD], ed[TQ];
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4, g = blockIdx.y, t0 = blockIdx.x * TOK, last = pos + min(t0 + TOK, n) - 1;
    auto at_q = [&](int r) { return ((size_t) min(t0 + (r >> 4), n - 1) * QH + g * HPG + (r & 15)); };
#pragma unroll
    for (int j = 0; j < XQ; ++j) { const int u = tid + 128 * j; qs[u >> 3][u & 7] = __ldg((const uint4*) (Q + at_q(u >> 3) * VD) + (u & 7)); }
    if (tid < TQ) {
        const float4 a = __ldg((const float4*) (Qd + at_q(tid) * (VD / 32)));
        auto f = [](float v) { return __uint_as_float((__float_as_uint(v * KSC) + 2u) & ~3u); };
        qd[tid] = make_float4(f(a.x), f(a.y), f(a.z), f(a.w));
    }
    const uint4 *pk = (const uint4*) (K + g * room * VD), *pv = (const uint4*) (V + g * room * VD);
    const float4* pkd = (const float4*) (Kd + g * room * (VD / 32)) + tid;
    const float* pvd = Vd + g * room / 32 * VD + tid;
    uint4 kn[4], vn[4];
    float4 kdn = make_float4(0.f, 0.f, 0.f, 0.f);
    float2 vdn;
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) kn[j] = __ldg(pk + k0 * 8 + tid + 128 * j), vn[j] = __ldg(pv + k0 * 8 + tid + 128 * j);
        if (tid < 64) kdn = __ldg(pkd + k0);
        vdn = make_float2(__ldg(pvd + k0 / 32 * VD), __ldg(pvd + (k0 / 32 + 1) * VD));
    };
    float O[TL][DL], M[TL], Z[TL];
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        M[i] = NO, Z[i] = 0.f;
#pragma unroll
        for (int d = 0; d < DL; ++d) O[i][d] = 0.f;
    }
    fetch(0);
#pragma unroll 1
    for (int k0 = 0; k0 <= last; k0 += 64) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + 128 * j;
            ks[u >> 3][u & 7] = kn[j], vs[(u & 255) >> 1][(u >> 8) * 2 + (u & 1)] = vn[j];
        }
        if (tid < 64) kd[tid] = kdn;
        vd[tid] = vdn;
        if (k0 + 64 <= last) fetch(k0 + 64);
        __syncthreads();
        float s[TL][RL];
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {   // as in oss::k_gemm8
            const int b = ((tid >> 1) + st) & 3;
            int a[TL][RL];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cu = 2 * b + ((tid ^ j) & 1);
                uint4 w[RL], x[TL];
#pragma unroll
                for (int r = 0; r < RL; ++r) w[r] = ks[ni * RL + r][cu];
#pragma unroll
                for (int i = 0; i < TL; ++i) x[i] = qs[ti * TL + i][cu];
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r)
                        a[i][r] = __dp4a((int) w[r].w, (int) x[i].w, __dp4a((int) w[r].z, (int) x[i].z,
                                  __dp4a((int) w[r].y, (int) x[i].y, __dp4a((int) w[r].x, (int) x[i].x, j ? a[i][r] : 0x4B400000))));
            }
            float dw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &kd[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &qd[ti * TL + i])[b], off = dx * -12582912.f;
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], s[i][r]);
            }
        }
        if (k0 + 63 > pos + t0)   // the keys a token does not see: those after its own
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = k0 + ni * RL + r > pos + t0 + ((ti * TL + i) >> 4) ? NO : s[i][r];
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            float mb = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
            for (int k = 4; k; k >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, k));
            const float m = fmaxf(M[i], fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8))), c = __uint_as_float((__float_as_uint(__expf(mb - m) * (1.f / 127.f)) + 2u) & ~3u);
            if (m != M[i]) {
                const float f = __expf(M[i] - m);
                Z[i] *= f, M[i] = m;
#pragma unroll
                for (int d = 0; d < DL; ++d) O[i][d] *= f;
            }
            uint32_t e = 0u;
            int sum = 0;
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const int v = __float_as_int(fmaf(__expf(s[i][r] - mb), 127.f, 12582912.f)) - 0x4B400000;
                e |= (uint32_t) v << 8 * r, sum += v;
            }
#pragma unroll
            for (int k = 4; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            const float z = c * (float) sum;
            Z[i] += z + __shfl_xor_sync(0xffffffffu, z, 8);
            ((uint32_t*) &es[ti * TL + i][ni >> 2])[ni & 3] = e;
            if ((ni & 7) == 0) ((float*) &ed[ti * TL + i])[ni >> 3] = c;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < DL; h += RL)
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                const int b = ((tid >> 1) + st) & 1;
                int a[TL][RL];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int cu = 2 * b + ((tid ^ j) & 1);
                    uint4 w[RL], x[TL];
#pragma unroll
                    for (int r = 0; r < RL; ++r) w[r] = vs[ni + 16 * (h + r)][cu];
#pragma unroll
                    for (int i = 0; i < TL; ++i) x[i] = es[ti * TL + i][cu];
#pragma unroll
                    for (int i = 0; i < TL; ++i)
#pragma unroll
                        for (int r = 0; r < RL; ++r)
                            a[i][r] = __dp4a((int) w[r].w, (int) x[i].w, __dp4a((int) w[r].z, (int) x[i].z,
                                      __dp4a((int) w[r].y, (int) x[i].y, __dp4a((int) w[r].x, (int) x[i].x, j ? a[i][r] : 0x4B400000))));
                }
                float dw[RL];
#pragma unroll
                for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &vd[ni + 16 * (h + r)])[b];
#pragma unroll
                for (int i = 0; i < TL; ++i) {
                    const float dx = ((const float*) &ed[ti * TL + i])[b], off = dx * -12582912.f;
#pragma unroll
                    for (int r = 0; r < RL; ++r) O[i][h + r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], O[i][h + r]);
                }
            }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int r = ti * TL + i, t = t0 + (r >> 4), hd = g * HPG + (r & 15);
        if (t >= n) continue;
        const float z = 1.f / Z[i];
#pragma unroll
        for (int d = 0; d < DL; ++d) {
            const int c = ni + 16 * d;
            o[((size_t) t * QH + hd) * VD + c] = O[i][d] * z * sigm(p[(size_t) t * RATT + DQ + hd * VD + c]);
        }
    }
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

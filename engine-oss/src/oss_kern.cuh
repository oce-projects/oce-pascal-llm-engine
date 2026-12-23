// oss_kern.cuh: the writing path's kernels of engine-oss, an engine for GPT-OSS (20B and 120B, GGUF architecture gpt-oss) on one, two or three
// Pascal cards. A window of T = 1 .. 4 tokens (the last token and up to 3 drafts from the text). Sums are f32 in a fixed order (a warp a matrix
// row, lanes in order, then a shuffle tree), so a run gives the same bits whatever else runs, and every card holds the same bits after an
// exchange. The model's math is llama.cpp's src/models/openai-moe.cpp (MIT), written from its description. The MXFP4 and Q8_0 arithmetic and
// the exchange in 8-byte words come from engine-m5n and engine-q4e of Megla123/scream-p100 (MIT).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "../../engine-common/src/att.cuh"
#include "../../engine-common/src/dflash.cuh"
#include "../../engine-common/src/prod.cuh"

namespace oss {
using pas::ASeg;
using pas::ATILE;
using pas::BestP;
using pas::k_dfl_best;
using pas::k_dfl_best_all;
using pas::k_dfl_heads;
using pas::k_att;
using pas::k_att_out;
using pas::k_prod;
// ------------------------------------------------------------------ the model's shapes (checked against the GGUF at load)
constexpr int N = 2880, NB = N / 32;            // the residual; its blocks of 32
constexpr int KVG = 8, HPG = 8, HD = 64;        // 8 K/V groups of 8 query heads of 64
constexpr int GQ = HPG * HD, GROWS = GQ + 2 * HD;   // a group's rows of the q | k | v matrix (640)
constexpr int FF = 2880, TOPK = 4, VOCAB = 201088, SWA = 128;
using Seg = pas::ASeg<HD>;
constexpr int TW = 8;                           // the most tokens of a window
constexpr int XR = 4;                           // exchange slots in turn
constexpr float MX100 = 1.2676506002282294e30f;     // 2^100

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// the sum of a block's threads (W warps, at most 32), the same on all of them
__device__ __forceinline__ float block_sum(float v, float* red, int W) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = warp_sum(lane < W ? red[lane] : 0.f);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

// ------------------------------------------------------------------ MXFP4: a nibble straight to f32 bits (magnitude at the exponent and the first
// mantissa bit: e2m1 * 2^-126, the sign at 31) against x scaled by 2^100; the block's scale 2^(e + 26 - 127) puts it right: exact products
__device__ __forceinline__ uint32_t bsel(uint32_t m, uint32_t a, uint32_t b) { return (a & m) | (b & ~m); }
__device__ __forceinline__ void nib8_f32(uint32_t w, float (&v)[8]) {
    constexpr uint32_t KM = 0x81C00000u;
    const uint32_t t = w << 6, a = bsel(0x22002200u, t, w), b = bsel(0x00220000u, t, w);
    v[0] = __uint_as_float((a << 22) & KM), v[1] = __uint_as_float((a << 18) & KM);
    v[2] = __uint_as_float((b << 14) & KM), v[3] = __uint_as_float((b << 10) & KM);
    v[4] = __uint_as_float((a << 6) & KM), v[5] = __uint_as_float((a << 2) & KM);
    v[6] = __uint_as_float((uint32_t) ((int) (w << 4) >> 6) & KM), v[7] = __uint_as_float((uint32_t) ((int) w >> 6) & KM);
}
__device__ __forceinline__ float mx_dot(const uint4 q, uint32_t e, const float (&x)[32]) {
    const uint32_t wv[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float v[8];
        nib8_f32(wv[b], v);
#pragma unroll
        for (int i = 0; i < 4; ++i) s = fmaf(v[2 * i], x[4 * b + i], s), s = fmaf(v[2 * i + 1], x[4 * b + i + 16], s);
    }
    return s * __uint_as_float((e + 26u) << 23);
}
// the picks of a window by expert: an expert's weights are read once for up to 4 tokens. kk = 4 t + the pick's place; n = 0: the list's end
struct Grp {
    int e, n, kk[4];
};
__device__ __forceinline__ void load_x32(float (&x)[32], const float* __restrict__ p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = __ldg((const float4*) p + i);
        x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
    }
}
// gpt-oss's SwiGLU: the gate clamped from above, sigmoid(1.702 g) g (1 + the other clamped to +-7)
__device__ __forceinline__ float swiglu(float g, float u) {
    g = fminf(g, 7.f);
    u = fmaxf(fminf(u, 7.f), -7.f);
    return g / (1.f + expf(-g * 1.702f)) * (1.f + u);
}

// ------------------------------------------------------------------ Q8_0 as q[rows][cols] int8 and s[rows][cols / 32] f16
__device__ __forceinline__ float q8w(uint32_t v, int k, float e, float f) {
    return fmaf(__int_as_float((int) __byte_perm(v, 0x4B000000u, 0x7504u | ((unsigned) k << 4))), e, f);
}
__device__ __forceinline__ float h16f(const uint16_t* p) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) p))); }
// ------------------------------------------------------------------ the exchange between the cards, in 8-byte words: (count + 1) << 32 | the
// float's bits, so a word carries its own "ready". A card writes its part into every other card's inbox and waits for theirs
struct Xch {
    int c = 0, nc = 1;
    unsigned long long* send[3] = {};         // card j's inbox for this card's parts
    const unsigned long long* recv[3] = {};   // this card's inbox for card j's parts
};
__device__ __forceinline__ float x_wait(const volatile unsigned long long* o, unsigned k) {
    unsigned long long w = *o;
    if ((unsigned) (w >> 32) != k + 1) {
        const long long t0 = clock64();
        do {
            w = *o;
            if (clock64() - t0 > 30000000000LL) {
                printf("oss: exchange %u waits too long\n", k);
                __trap();
            }
        } while ((unsigned) (w >> 32) != k + 1);
    }
    return __uint_as_float((unsigned) w);
}
// the cards' parts added in the order of the cards; what: the sum's addend after it (a bias, or the picks' weighted biases); x += it; y = rms(x) nw
// block t: a token of the window. nk 0: bias[N]; else the picks' biases bias[sel[t][k]][N] times wsel
__global__ void __launch_bounds__(960) k_join(const float* __restrict__ part, const Xch X, unsigned k, const float* __restrict__ bias, int nk,
                                              const int* __restrict__ sel, const float* __restrict__ wsel, float* __restrict__ x,
                                              const float* __restrict__ nw, float* __restrict__ y, float eps, float* __restrict__ ys) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const size_t o = (size_t) (k % XR) * TW * N + (size_t) t * N;
    float mine[3], v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        mine[j] = part[(size_t) t * N + i];
        const unsigned long long w = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine[j]);
        for (int c = 0; c < X.nc; ++c)
            if (c != X.c) X.send[c][o + i] = w;
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        float full = 0.f;
        for (int c = 0; c < X.nc; ++c) {
            const float p = c == X.c ? mine[j] : x_wait(X.recv[c] + o + i, k);
            full = c ? full + p : p;
        }
        if (nk == 0) full += bias[i];
        else
#pragma unroll
            for (int p = 0; p < TOPK; ++p) full = fmaf(wsel[t * TOPK + p], bias[(size_t) sel[t * TOPK + p] * N + i], full);
        v[j] = x[(size_t) t * N + i] + full;
        x[(size_t) t * N + i] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, 30) / N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        const float o = v[j] * sc * nw[i];
        y[(size_t) t * N + i] = o;
        if (ys) ys[(size_t) t * N + i] = o * MX100;   // for the experts: load_x32
    }
}
// the window's start: x = the embeddings, y = rms(x) nw
__global__ void __launch_bounds__(960) k_start(const float* __restrict__ emb, float* __restrict__ x, const float* __restrict__ nw,
                                               float* __restrict__ y, float eps) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    float v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        v[j] = emb[t * N + i];
        x[t * N + i] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, 30) / N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        y[t * N + i] = v[j] * sc * nw[i];
    }
}

// ------------------------------------------------------------------ the attention. qkv[t]: this card's rows q [g][8][64] | k [g][64] | v [g][64]
// (gc groups); positions turned (rotary, x_i with x_{i + 32}), V kept as f16 at [g][pos][64], K in the tiles of att.cuh
__device__ __forceinline__ float rot(const float* v, int i, const float2* cs) {   // v: a head's 64 values; cs: its position's 32 (cos, sin)
    const int j = i & 31;
    return i < 32 ? fmaf(v[j], cs[j].x, -v[j + 32] * cs[j].y) : fmaf(v[j], cs[j].y, v[j + 32] * cs[j].x);
}
__global__ void k_rope(const float* __restrict__ qkv, int T, int gc, int pos, const float2* __restrict__ cs, float* __restrict__ q,
                       __half* __restrict__ K, __half* __restrict__ V, int cap, int mask) {   // a warp a row pair of 64: blocks of 256: 4 rows of 64
    const int r = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6), i = threadIdx.x & 63, R = gc * (HPG + 2);
    const int t = r / R, h = r % R;
    if (t >= T) return;
    const float* in = qkv + (size_t) t * gc * GROWS + (size_t) h * HD;
    const float2* c = cs + (size_t) (pos + t) * 32;
    if (h < gc * HPG) q[(size_t) t * gc * GQ + (size_t) h * HD + i] = rot(in, i, c);
    else if (!K) return;   // (a second reading: these layers hold the positions already)
    else if (h < gc * (HPG + 1)) K[(size_t) (h - gc * HPG) * cap * HD + pas::kat<HD>((pos + t) & mask, i)] = __float2half(rot(in, i, c));
    else V[((size_t) (h - gc * (HPG + 1)) * cap + ((pos + t) & mask)) * HD + i] = __float2half(in[i]);
}
// ------------------------------------------------------------------ the router: NE rows of N (BF16 when the file's values are that, else f32),
// blocks of 8 rows; the last block to end picks the 4 best of each token (ties: the lower index) and their softmax
template <int T, class W>
__global__ void __launch_bounds__(256) k_router(const W* __restrict__ R, const float* __restrict__ b, int ne, const float* __restrict__ x,
                                                float* __restrict__ lg, unsigned* __restrict__ cnt, int* __restrict__ sel, float* __restrict__ wsel,
                                                Grp* __restrict__ grp, int n) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r < ne) {
        float s[T];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] = 0.f;
        for (int c = lane * 4; c < N; c += 128) {   // 4 columns a step
            float w[4];
            if (sizeof(W) == 2) {
                const uint2 q = __ldg((const uint2*) (R + (size_t) r * N + c));
                w[0] = __uint_as_float(q.x << 16), w[1] = __uint_as_float(q.x & 0xffff0000u);
                w[2] = __uint_as_float(q.y << 16), w[3] = __uint_as_float(q.y & 0xffff0000u);
            } else {
                const float4 q = __ldg((const float4*) (R + (size_t) r * N + c));
                w[0] = q.x, w[1] = q.y, w[2] = q.z, w[3] = q.w;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 v = __ldg((const float4*) (x + (size_t) t * N + c));
                s[t] = fmaf(w[3], v.w, fmaf(w[2], v.z, fmaf(w[1], v.y, fmaf(w[0], v.x, s[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_sum(s[t]);
            if (lane == 0) lg[t * ne + r] = v + b[r];
        }
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __shared__ float bv[8];
    __shared__ int bi[8];
    for (int t = 0; t < T; ++t) {
        const volatile float* l = lg + t * ne;
        float mine = threadIdx.x < ne ? l[threadIdx.x] : -INFINITY;
        const int id = threadIdx.x;
        float w[TOPK];
        int p[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            float v = mine;
            int i = id;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
                if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
            }
            if (lane == 0) bv[id >> 5] = v, bi[id >> 5] = i;
            __syncthreads();
            v = bv[0], i = bi[0];
#pragma unroll
            for (int j = 1; j < 8; ++j)
                if (bv[j] > v) v = bv[j], i = bi[j];
            w[k] = v, p[k] = i;
            if (id == i) mine = -INFINITY;
            __syncthreads();
        }
        if (id == 0) {
            float s = 0.f, e[TOPK];
            for (int k = 0; k < TOPK; ++k) e[k] = expf(w[k] - w[0]), s += e[k];
            for (int k = 0; k < TOPK; ++k) sel[t * TOPK + k] = p[k], wsel[t * TOPK + k] = e[k] / s;
        }
    }
    if (threadIdx.x == 0 && T > 1) {
        int m = 0;
        for (int kk = 0; kk < n * TOPK; ++kk) {
            const int e = sel[kk];
            int j = 0;
            while (j < m && (grp[j].e != e || grp[j].n == 4)) ++j;
            if (j == m) grp[j].e = e, grp[j].n = 0, ++m;
            grp[j].kk[grp[j].n++] = kk;
        }
        if (m < T * TOPK) grp[m].n = 0, grp[m].e = -1;
        for (int j = m + 1; j < T * TOPK; ++j) grp[j].n = 0;
    }
    if (threadIdx.x == 0) *cnt = 0u;
}

// ------------------------------------------------------------------ the experts: a card's fc hidden units (a multiple of 32) of every expert.
// An expert at E + e EB: [2 fc rows: gate u, up u, ..][NB] blocks of 16 nibble bytes, [2 fc][NB] scale bytes, then down [N rows][fc / 32]
// blocks and its scale bytes (ggml's order in a block: byte j = values j (low) and j + 16 (high))
struct Exp {
    const uint8_t* E;
    int fc, fb;                        // units, their blocks of 32
    size_t eb, gs, dq, ds;             // an expert's bytes; where its gate / up scales, its down rows and their scales start
    const float* gb;                   // [ne][2 fc] the biases, as the rows lie
};
inline Exp exp_shape(int fc) {
    Exp x{};
    x.fc = fc, x.fb = fc / 32;
    x.gs = (size_t) 2 * fc * NB * 16;
    x.dq = x.gs + (size_t) 2 * fc * NB;
    x.ds = x.dq + (size_t) N * x.fb * 16;
    x.eb = x.ds + (size_t) N * x.fb;
    return x;
}
// h[kk][u] = swiglu(gate_u . x, up_u . x) for pick kk = 4 t + k: grid (fc / (8 RP), 4 T); a warp RP units, lane b the blocks b, b + 32, b + 64
template <int RP>
__global__ void __launch_bounds__(256) k_gu(const Exp X, const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h) {
    const int kk = blockIdx.y, lane = threadIdx.x & 31, u0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RP;
    if (u0 >= X.fc) return;
    const int e = sel[kk];
    const uint8_t* base = X.E + (size_t) e * X.eb;
    const uint4* qs = (const uint4*) base + (size_t) (2 * u0) * NB;
    const uint8_t* sc = base + X.gs + (size_t) (2 * u0) * NB;
    const float* xt = x + (size_t) (kk / TOPK) * N;
    float s[2 * RP];
#pragma unroll
    for (int r = 0; r < 2 * RP; ++r) s[r] = 0.f;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int b = lane + 32 * g;
        if (b >= NB) break;
        uint4 q[2 * RP];
        uint32_t ex[2 * RP];
#pragma unroll
        for (int r = 0; r < 2 * RP; ++r) q[r] = __ldg(qs + (size_t) r * NB + b), ex[r] = __ldg(sc + (size_t) r * NB + b);
        float xv[32];
        load_x32(xv, xt + 32 * b);
#pragma unroll
        for (int r = 0; r < 2 * RP; ++r) s[r] += mx_dot(q[r], ex[r], xv);
    }
#pragma unroll
    for (int r = 0; r < 2 * RP; ++r) s[r] = warp_sum(s[r]);
    if (lane == 0) {
        const float* gb = X.gb + ((size_t) e * X.fc + u0) * 2;
#pragma unroll
        for (int r = 0; r < RP; ++r) h[(size_t) kk * X.fc + u0 + r] = swiglu(s[2 * r] + gb[2 * r], s[2 * r + 1] + gb[2 * r + 1]) * MX100;
    }
}
// y[t][r] = sum over the picks of w (down_r . h): grid (N / (8 RP), T); a lane chains its blocks of the four picks
template <int RP>
__global__ void __launch_bounds__(256) k_dn(const Exp X, const int* __restrict__ sel, const float* __restrict__ wsel, const float* __restrict__ h,
                                            float* __restrict__ y) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RP;
    if (r0 >= N) return;
    float s[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = 0.f;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        const int kk = t * TOPK + k;
        const uint8_t* base = X.E + (size_t) sel[kk] * X.eb;
        const uint4* qs = (const uint4*) (base + X.dq) + (size_t) r0 * X.fb;
        const uint8_t* sc = base + X.ds + (size_t) r0 * X.fb;
        const float w = wsel[kk];
        for (int b = lane; b < X.fb; b += 32) {
            uint4 q[RP];
            uint32_t ex[RP];
#pragma unroll
            for (int r = 0; r < RP; ++r) q[r] = __ldg(qs + (size_t) r * X.fb + b), ex[r] = __ldg(sc + (size_t) r * X.fb + b);
            float xv[32];
            load_x32(xv, h + (size_t) kk * X.fc + 32 * b);
#pragma unroll
            for (int r = 0; r < RP; ++r) s[r] = fmaf(w, mx_dot(q[r], ex[r], xv), s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
        const float v = warp_sum(s[r]);
        if (lane == 0) y[(size_t) t * N + r0 + r] = v;
    }
}

// ------------------------------------------------------------------ the logits' largest: blocks of 1024 values, then the last block joins them
struct Best {
    float v;
    int i;
};
__global__ void __launch_bounds__(256) k_argmax(const float* __restrict__ l, int n, int base, Best* __restrict__ tmp, unsigned* __restrict__ cnt,
                                                Best* __restrict__ out) {   // grid (blocks, T)
    const int t = blockIdx.y, lane = threadIdx.x & 31, tid = threadIdx.x;
    __shared__ float bv[8];
    __shared__ int bi[8], last;
    auto reduce = [&](float& v, int& i) {
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
        if (lane == 0) bv[tid >> 5] = v, bi[tid >> 5] = i;
        __syncthreads();
        v = bv[0], i = bi[0];
#pragma unroll
        for (int j = 1; j < 8; ++j)
            if (bv[j] > v || (bv[j] == v && bi[j] < i)) v = bv[j], i = bi[j];
    };
    const int per = (n + gridDim.x - 1) / gridDim.x, a = blockIdx.x * per, e = min(n, a + per);
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int j = a + tid; j < e; j += 256) {
        const float q = l[(size_t) t * n + j];
        if (q > v) v = q, i = j;
    }
    reduce(v, i);
    Best* tt = tmp + (size_t) t * gridDim.x;
    if (tid == 0) tt[blockIdx.x].v = v, tt[blockIdx.x].i = i;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt + t, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    v = -INFINITY, i = 0x7fffffff;
    for (int j = tid; j < (int) gridDim.x; j += 256) {
        const volatile Best* q = tt + j;
        const float qv = q->v;
        const int qi = q->i;
        if (qv > v || (qv == v && qi < i)) v = qv, i = qi;
    }
    reduce(v, i);
    if (tid == 0) out[t].v = v, out[t].i = base + i, cnt[t] = 0u;
}
__device__ __forceinline__ uint32_t word(const uint4& q, int b) { return b == 0 ? q.x : b == 1 ? q.y : b == 2 ? q.z : q.w; }
// R rows of four-bit weights (nb blocks of 32 a row, stride apart) times the vectors of M picks: s[m][r]. The 8 warps of a block have other rows
// of the same matrix: the vectors go once through shared memory, 32 blocks of 32 values a step, sh [m][word b][half] x 132 [lane x 4]
constexpr int GSH = 32 * 132;
template <int M, int R>
__device__ __forceinline__ void rows_x(const uint4* qs, const uint8_t* sc, int stride, int nb, const float* const (&p)[M], int lane, int wid, float (&s)[M][R], float* sh) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) s[m][r] = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        const bool in = b < nb;
        uint4 q[R];
        float e[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = in ? __ldg(qs + (size_t) r * stride + b) : make_uint4(0u, 0u, 0u, 0u);
            e[r] = in ? __uint_as_float(((uint32_t) __ldg(sc + (size_t) r * stride + b) + 26u) << 23) : 0.f;
        }
        __syncthreads();
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int m = 0; m < M; ++m)
            if ((m & 1) == wid >> 2) {   // warp w: word w & 3 of the picks w >> 2, + 2
                const float4 u = in ? __ldg((const float4*) p[m] + 8 * b + (wid & 3)) : z, v = in ? __ldg((const float4*) p[m] + 8 * b + (wid & 3) + 4) : z;
                float* o = sh + (m * 8 + (wid & 3) * 2) * 132 + 4 * lane;
                *(float4*) o = make_float4(u.x, v.x, u.y, v.y), *(float4*) (o + 132) = make_float4(u.z, v.z, u.w, v.w);
            }
        __syncthreads();
        if (!in) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 u[M], w[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* o = sh + (m * 8 + i * 2) * 132 + 4 * lane;
                u[m] = *(const float4*) o, w[m] = *(const float4*) (o + 132);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float v[8];
                nib8_f32(word(q[r], i), v);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float a = fmaf(v[3], u[m].w, fmaf(v[2], u[m].z, fmaf(v[1], u[m].y, v[0] * u[m].x)));
                    s[m][r] = fmaf(fmaf(v[7], w[m].w, fmaf(v[6], w[m].z, fmaf(v[5], w[m].y, fmaf(v[4], w[m].x, a)))), e[r], s[m][r]);
                }
            }
        }
    }
}
// k_gu over groups: grid (fc / (8 RP), Y), a block of column y takes the groups y, y + Y, ... of the at most `most` (Y = 4 T left half the blocks
// without work: their launch alone was a fifth of the time)
template <int M, int RP>
__device__ __forceinline__ void gu_group(const Exp& X, const Grp& G, int u0, int lane, int wid, const float* __restrict__ x, float* __restrict__ h, float* sh) {
    const uint8_t* base = X.E + (size_t) G.e * X.eb;
    int kk[M];
    const float* p[M];
    float s[M][2 * RP];
#pragma unroll
    for (int m = 0; m < M; ++m) kk[m] = G.kk[m], p[m] = x + (size_t) (kk[m] / TOPK) * N;
    rows_x<M, 2 * RP>((const uint4*) base + (size_t) (2 * u0) * NB, base + X.gs + (size_t) (2 * u0) * NB, NB, NB, p, lane, wid, s, sh);
    const float* gb = X.gb + ((size_t) G.e * X.fc + u0) * 2;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const float a = warp_sum(s[m][2 * r]), b = warp_sum(s[m][2 * r + 1]);
            if (lane == 0 && u0 + r < X.fc) h[(size_t) kk[m] * X.fc + u0 + r] = swiglu(a + gb[2 * r], b + gb[2 * r + 1]) * MX100;
        }
}
template <int RP>
__global__ void __launch_bounds__(256, 2) k_gu_g(const Exp X, const Grp* __restrict__ grp, int most, const float* __restrict__ x, float* __restrict__ h) {
    __shared__ __align__(16) float sh[GSH];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, u0 = (blockIdx.x * 8 + wid) * RP;
#pragma unroll 1
    for (int j = blockIdx.y; j < most; j += gridDim.y) {   // (fc is a multiple of 32: with RP <= 4 no warp is past the end)
        const Grp& G = grp[j];
        const int n = G.n;
        if (n == 0) return;
        if (n == 1) gu_group<1, RP>(X, G, u0, lane, wid, x, h, sh);
        else if (n == 2) gu_group<2, RP>(X, G, u0, lane, wid, x, h, sh);
        else if (n == 3) gu_group<3, RP>(X, G, u0, lane, wid, x, h, sh);
        else gu_group<4, RP>(X, G, u0, lane, wid, x, h, sh);
    }
}
// k_dn over groups: grid N / (8 RP), a block makes its rows for all the window's tokens
template <int M, int T, int RP>
__device__ __forceinline__ void dn_group(const Exp& X, const Grp& G, int r0, int lane, int wid, const float* __restrict__ wsel, const float* __restrict__ h, float (&y)[T][RP], float* sh) {
    const uint8_t* base = X.E + (size_t) G.e * X.eb;
    int kk[M];
    const float* p[M];
    float s[M][RP];
#pragma unroll
    for (int m = 0; m < M; ++m) kk[m] = G.kk[m], p[m] = h + (size_t) kk[m] * X.fc;
    rows_x<M, RP>((const uint4*) (base + X.dq) + (size_t) r0 * X.fb, base + X.ds + (size_t) r0 * X.fb, X.fb, X.fb, p, lane, wid, s, sh);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float w = wsel[kk[m]];
        const int tk = kk[m] / TOPK;
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t == tk)
#pragma unroll
                for (int r = 0; r < RP; ++r) y[t][r] = fmaf(w, s[m][r], y[t][r]);
    }
}
template <int T, int RP>
__global__ void __launch_bounds__(256, 2) k_dn_g(const Exp X, const Grp* __restrict__ grp, const float* __restrict__ wsel, const float* __restrict__ h,
                                                 float* __restrict__ y) {
    __shared__ __align__(16) float sh[GSH];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, r0 = (blockIdx.x * 8 + wid) * RP;
    float s[T][RP];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < RP; ++r) s[t][r] = 0.f;
#pragma unroll 1
    for (int j = 0; j < T * TOPK; ++j) {
        const Grp& G = grp[j];
        const int n = G.n;
        if (n == 0) break;
        if (n == 1) dn_group<1, T, RP>(X, G, r0, lane, wid, wsel, h, s, sh);
        else if (n == 2) dn_group<2, T, RP>(X, G, r0, lane, wid, wsel, h, s, sh);
        else if (n == 3) dn_group<3, T, RP>(X, G, r0, lane, wid, wsel, h, s, sh);
        else dn_group<4, T, RP>(X, G, r0, lane, wid, wsel, h, s, sh);
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const float v = warp_sum(s[t][r]);
            if (lane == 0 && r0 + r < N) y[(size_t) t * N + r0 + r] = v;
        }
}
}  // namespace oss

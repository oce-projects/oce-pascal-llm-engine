// sm_kern.cuh: the kernels all models of engine-small share. A model's own file (lg_kern.cuh, qw_kern.cuh) gives the shape first, in namespace sm, and
// includes this one. Two ways through a model. Writing: 1 to 8 tokens, one a chat or a chat's drafts; the weights are the limit, they pass once for all
// (k_few). Reading: a chunk of up to 2,048 tokens; the arithmetic is the limit, the vectors are whole numbers of 8 bits (dn_pf.cuh, oss_pf.cuh).
#pragma once
#include "../../engine-dense/src/dn_pf.cuh"
#include "../../engine-ocr/src/ocr_prod.cuh"

namespace sm {
using dn::silu;
using pas::h16;
using pas::h8;
using pas::q8f;
using pas::wsum;
constexpr int MAXB = 8, AKEYS = 256;                                                 // tokens of a step of writing; keys a block of attention
constexpr int JT = N % 768 == 0 ? 768 : N % 1024 == 0 ? 1024 : 640, JP = N / JT;       // threads and passes over a token's state
#ifndef SM_EPS
#define SM_EPS 1e-6f
#endif
constexpr float EPS = SM_EPS;   // the norms' least
static_assert(JT * JP == N && N % 128 == 0, "small: shape");

struct Tok { int chat, pos, j, page, rt, rh, rw; };   // a token of the step: its chat's place, its position, its number in its segment, the page of its key; where it turns to: time, row, column (a picture's token; the three are one for a word)
struct Seg { int chat, t0, n, pos; };     // tokens t0 .. t0 + n - 1 of the step are one chat's, from position pos
// the sum over a block's W warps, the same on all threads. The first barrier: some warps may still be reading the sum before from red
__device__ __forceinline__ float block_sum(float v, float* red, int W) { __syncthreads(); return dn::block_sum(v, red, W); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + expf(-v)); }
// four sums over a warp at once, with 6 exchanges between lanes instead of 20 (an exchange costs four sums here): lane l has the sum of r[l / 8]; all: every lane has all
// four, 4 exchanges more. The sums go in wsum's order: the same bits
__device__ __forceinline__ void sum4(float* r, int lane, bool all) {
    ocr::Butterfly<4, 16>::run(r, lane);
    if (!all) return;
    const float v = r[0];
#pragma unroll
    for (int c = 0; c < 4; ++c) r[c] = __shfl_sync(0xffffffffu, v, c * 8);
}
__device__ __forceinline__ float scale8(float m) { return __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 2u) & ~3u); }   // 22 bits: times 1.5 x 2^23 it stays exact
struct AJob { int t, page, k0, n; };   // writing, attention: the token that asks; the page and its first key here (a multiple of 256); the keys it sees of these

// ------------------------------------------------------------------ a Q8_0 matrix by T = 1 .. 8 vectors: pas::k_prod where the block's rows, vector and place
// of the result come from SRC, so the same kernel serves plain matrices, a matrix a head and the experts
struct Part { const int8_t* q; const uint16_t* s; const float* x; float* y; int n; };
struct Plain {   // grid: rows / block
    const int8_t* Q; const uint16_t* S; const float* x; float* y; int rows, epi2;
    __device__ __forceinline__ bool at(int br, int cols, Part& p) const {
        const int r0 = blockIdx.x * br;
        p = Part{Q + (size_t) r0 * cols, S + (size_t) r0 * (cols / 32), x, y + (epi2 ? r0 / 2 : r0), min(br, rows - r0)};
        return p.n > 0;
    }
};
struct ByHead {   // heads' matrices one after the other, rph rows each; a head's vector xs further, its result ys
    const int8_t* Q; const uint16_t* S; const float* x; float* y; int rph, xs, ys;
    __device__ __forceinline__ bool at(int br, int cols, Part& p) const {
        const int r0 = blockIdx.x * br, h = r0 / rph;
        p = Part{Q + (size_t) r0 * cols, S + (size_t) r0 * (cols / 32), x + h * xs, y + h * ys + r0 % rph, br};
        return true;
    }
};
template <int T, int R, int EPI, class SRC>
__global__ void __launch_bounds__(256, 2) k_few(const SRC z, int cols, int ldx, int ldy) {
    __shared__ float4 sx[T][4 * 32];
    Part b;
    if (!z.at(8 * R, cols, b)) return;
    const int tid = threadIdx.x, lane = tid & 31, r0 = (tid >> 5) * R, nc = cols >> 4, nb = cols >> 5;
    const uint4* w = (const uint4*) (b.q + (size_t) r0 * cols);
    const uint16_t* sc = b.s + (size_t) r0 * nb;
    float s[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) s[t][r] = 0.f;
    constexpr int XP = (T * 128 + 255) / 256;
    uint4 q[R];
    float d[R];
    float4 xv[XP];
    constexpr bool LATE = T == 7;   // 7 vectors, 4 rows: asked for when they are used, not one piece ahead, for the registers
    auto vectors = [&](int c0) {
#pragma unroll
        for (int j = 0; j < XP; ++j) {
            const int u = tid + 256 * j, t = u >> 7, f = u & 127;
            if (t < T) xv[j] = (c0 * 4 + f) * 4 < cols ? __ldg((const float4*) (b.x + (size_t) t * ldx) + c0 * 4 + f) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto fetch = [&](int c0) {
        const int c = c0 + lane;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const bool in = r0 + r < b.n && c < nc;
            q[r] = in ? __ldg(w + (size_t) r * nc + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            d[r] = in ? h16(sc + (size_t) r * nb + (c >> 1)) : 0.f;
        }
        if (!LATE) vectors(c0);
    };
    fetch(0);
    for (int c0 = 0; c0 < nc; c0 += 32) {
        if (LATE) vectors(c0);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < XP; ++j) {
            const int u = tid + 256 * j, t = u >> 7, f = u & 127;
            if (t < T) sx[t][(f & 3) * 32 + (f >> 2)] = xv[j];
        }
        uint4 a[R];
        float e[R], f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] = q[r], e[r] = d[r] * 0.00390625f, f[r] = d[r] * -32896.f;
        if (c0 + 32 < nc) fetch(c0 + 32);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float k[R][4];   // the rows' weights first, then a vector at a time: fewer registers than all the vectors at once, which spill with 6 and 7
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t v = (i == 0 ? a[r].x : i == 1 ? a[r].y : i == 2 ? a[r].z : a[r].w) ^ 0x80808080u;
                k[r][0] = q8f(v, 0, e[r], f[r]), k[r][1] = q8f(v, 1, e[r], f[r]), k[r][2] = q8f(v, 2, e[r], f[r]), k[r][3] = q8f(v, 3, e[r], f[r]);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xx = sx[t][i * 32 + lane];
#pragma unroll
                for (int r = 0; r < R; ++r) s[t][r] = fmaf(k[r][3], xx.w, fmaf(k[r][2], xx.z, fmaf(k[r][1], xx.y, fmaf(k[r][0], xx.x, s[t][r]))));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float* o = b.y + (size_t) t * ldy;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = wsum(s[t][r]);
            if (EPI == 2) {   // rows in pairs, gate and up
                s[t][r] = v;
                if (r & 1 && lane == 0) o[(r0 + r) >> 1] = silu(s[t][r - 1]) * v;
            } else if (lane == 0 && r0 + r < b.n) o[r0 + r] = EPI == 3 ? fmaxf(v, 0.f) * fmaxf(v, 0.f) : v;   // 3: the square of what is above 0
        }
    }
}

// x += part, and the experts' share of it; y = rms(x) nw. Grid T. MOE: d [pair][N], share [T][8], where: a pair's place (null: its own number)
// K: picks a token (9: the shared expert is one of them)
template <bool MOE, int K = 8>
__global__ void __launch_bounds__(JT) k_join(const float* __restrict__ part, const float* __restrict__ d, const float* __restrict__ share, const int* __restrict__ where,
                                              float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ y) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    float v[JP], ss = 0.f;
#pragma unroll
    for (int j = 0; j < JP; ++j) {
        const int i = threadIdx.x + JT * j;
        float a = x[t * N + i];
        if (part) a += part[t * N + i];
        if (MOE) {
            float e = 0.f;
#pragma unroll
            for (int k = 0; k < K; ++k) { const size_t p = t * K + k; e = fmaf(share[p], __ldg(d + (size_t) (where ? where[p] : (int) p) * N + i), e); }
            a += e;
        }
        x[t * N + i] = v[j] = a, ss = fmaf(a, a, ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, JT / 32) / N + EPS);
#pragma unroll
    for (int j = 0; j < JP; ++j) y[t * N + threadIdx.x + JT * j] = v[j] * sc * nw[threadIdx.x + JT * j];
}

// scores [NH n][nk] of keys k0 .. for queries at pos + row % n -> e^(s - m); m and the sum a row. Grid NH n
__global__ void __launch_bounds__(256) k_soft(float* __restrict__ S, int n, int nk, int k0, int pos, float* __restrict__ mm, float* __restrict__ ss) {
    __shared__ float red[8];
    const int row = blockIdx.x, vis = min(nk, pos + row % n + 1 - k0), i = threadIdx.x;
    float* s = S + (size_t) row * nk;
    float m = -INFINITY;
    for (int k = i; k < vis; k += 256) m = fmaxf(m, s[k]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((i & 31) == 0) red[i >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) m = fmaxf(m, red[j]);
    __syncthreads();
    float z = 0.f;
    for (int k = i; k < nk; k += 256) { const float e = k < vis ? expf(s[k] - m) : 0.f; s[k] = e, z += e; }
    z = block_sum(z, red, 8);
    if (i == 0) mm[row] = m, ss[row] = z;
}
// a page's sums O [NH][n][VD] joined to those before (first: none). Grid NH n
__global__ void __launch_bounds__(VD) k_acc(const float* __restrict__ O, const float* __restrict__ mm, const float* __restrict__ ss, bool first, float* __restrict__ A, float* __restrict__ MM,
                                            float* __restrict__ SS) {
    const size_t r = blockIdx.x;
    const float m = mm[r], M = first ? -INFINITY : MM[r], b = fmaxf(m, M), f = expf(m - b), F = first ? 0.f : expf(M - b), S = first ? 0.f : SS[r];
    const float v = O[r * VD + threadIdx.x] * f + (first ? 0.f : A[r * VD + threadIdx.x] * F);
    __syncthreads();
    A[r * VD + threadIdx.x] = v;
    if (threadIdx.x == 0) MM[r] = b, SS[r] = S * F + ss[r] * f;
}

// the embedding of a token: its Q8_0 row as floats. Grid T
__global__ void __launch_bounds__(JT) k_embed(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, const int* __restrict__ id, float* __restrict__ x) {
    const size_t t = blockIdx.x, r = id[t];
    for (int i = threadIdx.x; i < N; i += JT) x[t * N + i] = Q[r * N + i] * pas::h16(S + r * (N / 32) + i / 32);
}
__global__ void k_rope(float2* __restrict__ cs, int ctx, double base) {   // grid (ctx / 8 up), 256 threads
    const int i = blockIdx.x * 256 + threadIdx.x, p = i / (ROT / 2), d = i % (ROT / 2);
    if (p >= ctx) return;
    double s, c;
    sincos(p * pow(base, -2. * d / ROT), &s, &c);
    cs[i] = make_float2((float) c, (float) s);
}

// -log of the chance of a word: lg [rows][VOCAB], want [rows]. Grid rows
__global__ void __launch_bounds__(256) k_nll(const float* __restrict__ lg, const int* __restrict__ want, float* __restrict__ out) {
    __shared__ float red[8];
    const float* l = lg + (size_t) blockIdx.x * VOCAB;
    float m = -INFINITY, z = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += 256) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) m = fmaxf(m, red[j]);
    for (int i = threadIdx.x; i < VOCAB; i += 256) z += expf(l[i] - m);
    z = block_sum(z, red, 8);
    if (threadIdx.x == 0) out[blockIdx.x] = m + logf(z) - l[want[blockIdx.x]];
}
}  // namespace sm

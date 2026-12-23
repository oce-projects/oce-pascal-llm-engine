// dflash.cuh 0.1.0: DFlash draft models (https://github.com/z-lab/dflash, MIT; the method: arXiv 2602.06036) for the engines of this project.
// A DFlash model is a small dense transformer that proposes a block of tokens in one pass. It never reads the conversation's words: the big
// model's states after a few chosen layers, five as a rule, become its keys and values (the "context"), one row a token of the conversation.
// The block is [last token, mask, mask, ...]: every place sees the context and the whole block; place i's output is the guess for place i.
// The big model checks the guesses in one window, so a draft model changes the speed of a reply, never its text.
//
// Kernels, and the host's side as a class over an engine's cards (Eng: embed(), join<T>(), head(), put(); a card: st, get<T>(), mark()).
// Heads, hidden units and output words are divided between the cards as in the big model; the small matrices of the context are on every card.
#pragma once
#include "att.cuh"
#include "prod.cuh"

namespace pas {
// the head rows of a product made ready: [t][layer][gc Q queries | gc keys | gc values][HD]. Queries and keys normalised (RMS) and turned (rotary,
// x_i with x_{i + HD / 2}), values as they are; keys and values stored at pos + t of layer's caches [layer][g][cap] (att.cuh). Grid (L gc (Q + 2), T)
template <int HD>
__global__ void __launch_bounds__(HD) k_dfl_heads(const float* __restrict__ in, int L, int gc, int Q, int pos, const float2* __restrict__ cs, const float* __restrict__ qn,
                                                  const float* __restrict__ kn, float eps, float* __restrict__ q, __half* __restrict__ K, __half* __restrict__ V, int cap) {
    __shared__ float v[HD], red[HD / 32];
    const int t = blockIdx.y, i = threadIdx.x, lane = i & 31, per = gc * (Q + 2), l = blockIdx.x / per, r = blockIdx.x % per, p = pos + t;
    const float a = in[((size_t) t * L * per + blockIdx.x) * HD + i];
    if (r >= gc * (Q + 1)) {
        V[((size_t) (l * gc + r - gc * (Q + 1)) * cap + p % cap) * HD + i] = __float2half(a);
        return;
    }
    float s = wsum(a * a);
    if (lane == 0) red[i >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int j = 0; j < HD / 32; ++j) s += red[j];
    v[i] = a * rsqrtf(s / HD + eps) * (r < gc * Q ? qn[i] : kn[l * HD + i]);
    __syncthreads();
    const int j = i % (HD / 2);
    const float2 c = cs[(size_t) p * (HD / 2) + j];
    const float o = i < HD / 2 ? fmaf(v[j], c.x, -v[j + HD / 2] * c.y) : fmaf(v[j], c.y, v[j + HD / 2] * c.x);
    if (r < gc * Q) q[((size_t) t * gc * Q + r) * HD + i] = o;
    else K[(size_t) (l * gc + r - gc * Q) * cap * HD + kat<HD>(p % cap, i)] = __float2half(o);
}
// the likeliest of n words in each of T rows, and the sum of e^(v - best): what its probability is over. Blocks of 1,024 words, then one a row
struct BestP {
    float v, s;
    int i;
};
__global__ void __launch_bounds__(256) k_dfl_best(const float* __restrict__ l, int n, BestP* __restrict__ o) {   // grid (ceil(n / 1024), T)
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, a = blockIdx.x * 1024 + threadIdx.x * 4;
    const float* x = l + (size_t) blockIdx.y * n + a;
    float f[4], v = -INFINITY;
    int i = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = a + j < n ? x[j] : -INFINITY;
        if (f[j] > v) v = f[j], i = a + j;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, s);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, s);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    if (lane == 0) bv[w] = v, bi[w] = i;
    __syncthreads();
    v = bv[0], i = bi[0];
#pragma unroll
    for (int j = 1; j < 8; ++j)
        if (bv[j] > v) v = bv[j], i = bi[j];
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) s += expf(f[j] - v);
    s = wsum(s);
    if (lane == 0) bv[w] = s;
    __syncthreads();
    if (threadIdx.x) return;
    s = 0.f;
    for (int j = 0; j < 8; ++j) s += bv[j];
    BestP& y = o[(size_t) blockIdx.y * gridDim.x + blockIdx.x];
    y.v = v, y.s = s, y.i = i;
}
__global__ void __launch_bounds__(32) k_dfl_best_all(const BestP* __restrict__ b, int nb, int base, BestP* __restrict__ o) {   // grid (T)
    const BestP* x = b + (size_t) blockIdx.x * nb;
    float v = -INFINITY, s = 0.f;
    int i = 0;
    for (int j = threadIdx.x; j < nb; j += 32)
        if (x[j].v > v) v = x[j].v, i = x[j].i;
#pragma unroll
    for (int k = 16; k; k >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, k);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, k);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    for (int j = threadIdx.x; j < nb; j += 32) s = fmaf(x[j].s, expf(x[j].v - v), s);
    s = wsum(s);
    if (threadIdx.x == 0) o[blockIdx.x].v = v, o[blockIdx.x].s = s, o[blockIdx.x].i = base + i;
}
}  // namespace pas

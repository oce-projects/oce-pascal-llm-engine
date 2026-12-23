// q4e_top.cuh (21 Dec 2026): a sampled pick's candidates from the cards, after engine-m5n's k_top_keys (21 Dec): the serving loop's
// Picker read a whole row of logits (2 x 0.5 MB) a pick, added the request's logit_bias on the host (Klepet's holds 65,929 ids) and
// kept the best 64 of 248,320 with a heap: ~0.8 ms a pick, a pick a token. Here one launch a window sorts every row's blocks of 2048
// logits (with the request's bias added on the card, the same f32 sum) and copies each block's best k; the host merges the lists.
// Keys: (the value's bits made ordered) << 32 | ~id, so descending keys are the picker's order: value descending, lower id first.
#pragma once
#include <cstdint>

namespace q4e {

__device__ __forceinline__ uint32_t top_ord(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float top_value(unsigned long long key) {
    const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
inline int top_id(unsigned long long key) { return (int) ~(uint32_t) key; }
constexpr int TOP_BLOCK = 2048;
// grid (ceil(M / 2048), rows): block b of row r sorts x[r][2048 b ..] + bias (ids base + ..) and writes its best k (descending, k <=
// 2048) to out[r][b][0 .. k); places past the row: key 0, below every value's
__global__ void __launch_bounds__(1024) k_top_rows(const float* __restrict__ x, int M, int base, const float* __restrict__ bias, int k,
                                                   unsigned long long* __restrict__ out) {
    __shared__ unsigned long long s[TOP_BLOCK];
    const int b0 = blockIdx.x * TOP_BLOCK;
    const float* xr = x + (size_t) blockIdx.y * M;
    for (int j = threadIdx.x; j < TOP_BLOCK; j += 1024) {
        const int i = b0 + j;
        s[j] = i < M ? ((unsigned long long) top_ord(xr[i] + (bias ? bias[i] : 0.f)) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : 0ull;
    }
    __syncthreads();
    for (int size = 2; size <= TOP_BLOCK; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    unsigned long long* o = out + ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * k;
    for (int j = threadIdx.x; j < k; j += 1024) o[j] = s[j];
}
// the same lists without sorting the row (23 Dec 2026): grid (NB, rows), block b of row r has the values b, b + NB, .. of a card's half.
// The best of each thread's values first; the k-th of those 1024 is a bound the k best values are not below, so only the values from the
// bound on (some more than k) are collected and sorted. out[r][b][0 .. k) as above, k <= TOP_FEW; over[0] = 1 when a block found more
// values than its list holds (a row of equal values): k_top_rows then
constexpr int TOP_FEW = 256, TOP_LIST = 1024;
__device__ __forceinline__ void top_sort(unsigned long long* s, int n) {   // descending; n a power of two, 1024 threads
    for (int size = 2; size <= n; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x;
            if (t < n / 2) {
                const int i = 2 * t - (t & (stride - 1)), j = i + stride;
                const bool desc = (i & size) == 0 || size == n;
                const unsigned long long a = s[i], b = s[j];
                if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            }
            __syncthreads();
        }
}
__global__ void __launch_bounds__(1024) k_top_few(const float* __restrict__ x, int M, int base, const float* __restrict__ bias, int k,
                                                  unsigned long long* __restrict__ out, int* __restrict__ over) {
    __shared__ unsigned long long s[TOP_LIST];
    __shared__ int n;
    const int NB = gridDim.x, step = NB * 1024;
    const float* xr = x + (size_t) blockIdx.y * M;
    auto key = [&](int i) { return ((unsigned long long) top_ord(__ldg(xr + i) + (bias ? __ldg(bias + i) : 0.f)) << 32) | (unsigned long long) (~(uint32_t) (base + i)); };
    const int i0 = blockIdx.x + threadIdx.x * NB;
    unsigned long long best = 0;
    for (int i = i0; i < M; i += step) {
        const unsigned long long v = key(i);
        best = v > best ? v : best;
    }
    s[threadIdx.x] = best;
    if (threadIdx.x == 0) n = 0;
    __syncthreads();
    top_sort(s, 1024);
    const unsigned long long bound = s[k - 1];
    __syncthreads();
    for (int i = i0; i < M; i += step) {
        const unsigned long long v = key(i);
        if (v >= bound && v) {
            const int j = atomicAdd(&n, 1);
            if (j < TOP_LIST) s[j] = v;
        }
    }
    __syncthreads();
    const int have = n;
    if (have > TOP_LIST) {
        if (threadIdx.x == 0) *over = 1;
        return;
    }
    const int m = have <= 128 ? 128 : have <= 256 ? 256 : have <= 512 ? 512 : 1024;
    if (threadIdx.x >= have && threadIdx.x < max(m, k)) s[threadIdx.x] = 0ull;
    __syncthreads();
    top_sort(s, m);
    if (threadIdx.x < k) out[((size_t) blockIdx.y * NB + blockIdx.x) * k + threadIdx.x] = s[threadIdx.x];
}
// grid (ceil(n / 256), rows): out[r][j] = x[r][ids[j] - base] + bias for the ids of this card's half
__global__ void k_top_at(const float* __restrict__ x, int M, int base, const float* __restrict__ bias, const int* __restrict__ ids, int n,
                         float* __restrict__ out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= n) return;
    const int i = ids[j] - base;
    if (i >= 0 && i < M) out[(size_t) r * n + j] = x[(size_t) r * M + i] + (bias ? bias[i] : 0.f);
}

}  // namespace q4e

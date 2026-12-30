// ocr_prod.cuh: products of 16-bit weights (bfloat16) by many 32-bit vectors, for Pascal cards.
//
// A warp has R rows and all the columns; a lane takes 8 columns of every 256, in one load of 16 bytes a row, straight from the card's memory to
// registers. The vectors stand in shared memory. So the weights pass once for up to 16 vectors, and every read of 16 bytes from shared memory
// feeds 4 R multiply-adds. At the end the T R sums of a lane are not added across all lanes one by one: lanes halve them in pairs (a butterfly).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ocr {
__device__ __forceinline__ float b16lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float b16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

// n values a lane, sums over the 32 lanes wanted. After it value v[j] of lane l is the sum of value l * (n / 32) + j (n >= 32), or, when n < 32,
// v[0] is the sum of value l / (32 / n).
template <int N, int O>
struct Butterfly {
    static __device__ __forceinline__ void run(float* v, int lane) {
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float a = v[i], b = v[i + N / 2];
            v[i] = (up ? b : a) + __shfl_xor_sync(0xffffffffu, up ? a : b, O);
        }
        Butterfly<N / 2, O / 2>::run(v, lane);
    }
};
template <int O>
struct Butterfly<1, O> {
    static __device__ __forceinline__ void run(float* v, int lane) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        Butterfly<1, O / 2>::run(v, lane);
    }
};
template <int N>
struct Butterfly<N, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};
template <>
struct Butterfly<1, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

constexpr int PC = 256;   // columns a piece

// y(t, r) = sum over c of W[r][c] x(t, c), for T vectors and the R rows of each of the block's 8 warps. x(t) = X + idx(t) * ldx.
// WR(v): called by each lane with its share of the finished sums, laid out [t][r].
template <int T, int R, class IDX, class OUT>
__device__ __forceinline__ void product(const uint16_t* __restrict__ W, int cols, const float* __restrict__ X, int ldx, float4 (*sx)[64], IDX idx, OUT out) {
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const uint4* w = (const uint4*) (W + (size_t) wp * R * cols) + lane;
    const int rs = cols / 8;   // uint4 a row
    float s[T * R];
#pragma unroll
    for (int i = 0; i < T * R; ++i) s[i] = 0.f;
    uint4 q[R];
    const int np = cols / PC, half = cols % PC;
#pragma unroll
    for (int r = 0; r < R; ++r) q[r] = __ldg(w + r * rs);
#pragma unroll 1
    for (int p = 0; p < np; ++p) {
        // staging: T vectors of 64 float4; loads first, so that none waits for the one before
        {
            constexpr int L = (T * 64 + 255) / 256;
            float4 u[L];
#pragma unroll
            for (int j = 0; j < L; ++j) {
                const int i = tid + j * 256, t = i >> 6, c = i & 63, k = idx(t);
                u[j] = k < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : __ldg((const float4*) (X + (size_t) k * ldx + p * PC) + c);
            }
#pragma unroll
            for (int j = 0; j < L; ++j) sx[(tid + j * 256) >> 6][((tid & 63) >> 1) + (tid & 1) * 32] = u[j];   // even fours first: 32 lanes read 32 banks
        }
        __syncthreads();
        float d[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r][0] = b16lo(q[r].x), d[r][1] = b16hi(q[r].x), d[r][2] = b16lo(q[r].y), d[r][3] = b16hi(q[r].y);
            d[r][4] = b16lo(q[r].z), d[r][5] = b16hi(q[r].z), d[r][6] = b16lo(q[r].w), d[r][7] = b16hi(q[r].w);
        }
        if (p + 1 < np)
#pragma unroll
            for (int r = 0; r < R; ++r) q[r] = __ldg(w + r * rs + (p + 1) * 32);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = sx[t][lane], b = sx[t][32 + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float z = s[t * R + r];
                z = fmaf(a.x, d[r][0], z), z = fmaf(a.y, d[r][1], z), z = fmaf(a.z, d[r][2], z), z = fmaf(a.w, d[r][3], z);
                z = fmaf(b.x, d[r][4], z), z = fmaf(b.y, d[r][5], z), z = fmaf(b.z, d[r][6], z), z = fmaf(b.w, d[r][7], z);
                s[t * R + r] = z;
            }
        }
        __syncthreads();
    }
    if (half) {   // 128 columns more: 4 a lane
        for (int i = tid; i < T * 32; i += 256) {
            const int t = i >> 5, c = i & 31, k = idx(t);
            sx[t][c] = k < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : __ldg((const float4*) (X + (size_t) k * ldx + np * PC) + c);
        }
        const uint2* wh = (const uint2*) (W + (size_t) wp * R * cols + np * PC) + lane;
        float d[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 v = __ldg(wh + r * (cols / 4));
            d[r][0] = b16lo(v.x), d[r][1] = b16hi(v.x), d[r][2] = b16lo(v.y), d[r][3] = b16hi(v.y);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = sx[t][lane];
#pragma unroll
            for (int r = 0; r < R; ++r) s[t * R + r] = fmaf(a.x, d[r][0], fmaf(a.y, d[r][1], fmaf(a.z, d[r][2], fmaf(a.w, d[r][3], s[t * R + r]))));
        }
        __syncthreads();
    }
    Butterfly<T * R, 16>::run(s, lane);
    out(s, wp, lane);
}
}  // namespace ocr

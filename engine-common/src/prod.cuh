// prod.cuh: the product of the writing path: a Q8_0 matrix by the T = 1 .. 8 vectors of a window, y[t][r] = W[r] . x[t].
// The weights are the only thing read from the card's memory: the vectors' present 512 columns stand in shared memory, laid out so that the 32
// lanes read 32 different banks. So a window of several tokens takes little more than one token: the weights pass once.
// Sums are f32 in a fixed order (a lane its chunks of 16 columns in order, then a shuffle tree): the same bits in every run.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace pas {
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float q8f(uint32_t v, int k, float e, float f) {   // byte k of v (as unsigned, + 128) times the scale
    return fmaf(__int_as_float((int) __byte_perm(v, 0x4B000000u, 0x7504u | ((unsigned) k << 4))), e, f);
}
__device__ __forceinline__ float h16(const uint16_t* p) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) p))); }

// Q [rows][cols] int8, S [rows][cols / 32] f16 scales, cols a multiple of 32; a warp R rows; blocks of 8 warps.
// EPI 0: y [t][ldy] = the product (+ b); 1: added to y; 2: rows in pairs (gate, up): y [t][row / 2] = silu(gate) up
template <int T, int R, int EPI = 0>
__global__ void __launch_bounds__(256, 2) k_prod(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int cols, int rows,
                                                 const float* __restrict__ x, int ldx, const float* __restrict__ b, float* __restrict__ y, int ldy) {
    __shared__ float4 sx[T][4 * 32];   // [token][float4 i of a lane's 16 columns][lane]
    const int tid = threadIdx.x, lane = tid & 31, r0 = (blockIdx.x * 8 + (tid >> 5)) * R, nc = cols >> 4, nb = cols >> 5;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * cols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    float s[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) s[t][r] = 0.f;
    constexpr int XP = (T * 128 + 255) / 256;   // float4 of x a thread stages
    uint4 q[R];
    float d[R];
    float4 xv[XP];
    auto fetch = [&](int c0) {
        const int c = c0 + lane;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const bool in = r0 + r < rows && c < nc;
            q[r] = in ? __ldg(w + (size_t) r * nc + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            d[r] = in ? h16(sc + (size_t) r * nb + (c >> 1)) : 0.f;
        }
#pragma unroll
        for (int j = 0; j < XP; ++j) {   // unit u: token u / 128, float4 u % 128 of the 512 columns
            const int u = tid + 256 * j, t = u >> 7, f = u & 127;
            if (t < T) xv[j] = (c0 * 4 + f) * 4 < cols ? __ldg((const float4*) (x + (size_t) t * ldx) + c0 * 4 + f) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch(0);
    for (int c0 = 0; c0 < nc; c0 += 32) {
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
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = sx[t][i * 32 + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t v = (i == 0 ? a[r].x : i == 1 ? a[r].y : i == 2 ? a[r].z : a[r].w) ^ 0x80808080u;
                const float w0 = q8f(v, 0, e[r], f[r]), w1 = q8f(v, 1, e[r], f[r]), w2 = q8f(v, 2, e[r], f[r]), w3 = q8f(v, 3, e[r], f[r]);
#pragma unroll
                for (int t = 0; t < T; ++t) s[t][r] = fmaf(w3, xx[t].w, fmaf(w2, xx[t].z, fmaf(w1, xx[t].y, fmaf(w0, xx[t].x, s[t][r]))));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float* o = y + (size_t) t * ldy;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = wsum(s[t][r]);
            if (EPI == 2) {
                s[t][r] = v;
                if (r & 1 && lane == 0 && r0 + r < rows) o[(r0 + r) >> 1] = s[t][r - 1] / (1.f + expf(-s[t][r - 1])) * v;
            } else if (lane == 0 && r0 + r < rows) o[r0 + r] = EPI == 1 ? o[r0 + r] + v : b ? v + b[r0 + r] : v;
        }
    }
}
}  // namespace pas

// dn_pf.cuh: the prompt reader's kernels of engine-dense that the windows do not share: chunks of up to 2,048 tokens, the products with the
// activations as whole numbers of 8 bits.
#pragma once
#include "../../engine-oss/src/oss_pf.cuh"
#include "dn_kern.cuh"

namespace dn {
using oss::k_half;

// a chunk's k_join: the cards' parts are there. One card: own, in f32; more: every card adds the same rounded parts, its own too
__global__ void __launch_bounds__(1024) k_pf_join(const float* __restrict__ own, const __half* __restrict__ p0, const __half* __restrict__ p1, const __half* __restrict__ p2,
                                                  float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ y, float eps) {
    constexpr int P = (N + 1023) / 1024;
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    float v[P], ss = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        if constexpr (N % 1024 != 0) { v[j] = 0.f; if ((int) threadIdx.x + 1024 * j >= N) continue; }
        const size_t i = t * N + threadIdx.x + 1024 * j;
        float full = p1 ? __half2float(p0[i]) + __half2float(p1[i]) : own[i];
        if (p2) full += __half2float(p2[i]);
        v[j] = x[i] + full;
        x[i] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, 32) / N + eps);
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if constexpr (N % 1024 != 0) { if (i >= N) continue; }
        y[t * N + i] = v[j] * sc * nw[i];
    }
}
// f32 rows x [T][ldx], K of their values (a multiple of 128), to whole numbers q [T][K] and a scale a block of 32: engine-oss's k_pf_i8 with the
// scale kept to 22 bits, so that k_g8 can take it times 1.5 x 2^23 without rounding. Grid (K / 256 up, T)
__global__ void __launch_bounds__(256) k_i8(const float* __restrict__ x, int ldx, int K, int8_t* __restrict__ q, float* __restrict__ d) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t t = blockIdx.y;
    if (b * 32 >= K) return;
    const float v = x[t * ldx + b * 32 + lane];
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    const float sc = __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 2u) & ~3u);
    q[t * K + b * 32 + lane] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(v / sc))) : 0);
    if (lane == 0) d[t * (K / 32) + b] = sc;
}
// y [t][r] = W[r] . x[t], Q8_0 rows (stored up to a multiple of 64) by whole-number activations (rows there up to a multiple of 64); K a multiple of 128.
// EPI 1: added to y; 2: the rows in pairs, y [t][r / 2] = silu(gate) up; 3: the square of what is above 0. Grid (4, rows / 64, T / 256), all rounded up: four tiles of tokens share a
// tile of weights in the second-level cache. A tile is 64 rows by 64 tokens; a thread sums 4 rows by 8 tokens; 128 columns a step, brought
// while the step before is summed. A block of 32 products is an exact whole number, made in the bits of 1.5 x 2^23
template <int EPI>
__global__ void __launch_bounds__(128, 3) k_g8(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int K, int rows, int T, const int8_t* __restrict__ xq,
                                               const float* __restrict__ xd, float* __restrict__ y) {
    constexpr int RL = 4, TL = 8;
    __shared__ uint4 sw[64][8], sx[64][8];
    __shared__ float4 swd[64], sxd[64];
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4, r0 = blockIdx.y * 64, t0 = (blockIdx.z * 4 + blockIdx.x) * 64;
    if (t0 >= T || r0 >= rows) return;
    const bool idle = t0 + ti * TL >= T;
    const int jw = 16 * (K / 16);   // 16 rows on, in uint4
    const uint4* pw = (const uint4*) (Q + (size_t) (r0 + (tid >> 3)) * K) + (tid & 7);
    const uint4* px = (const uint4*) (xq + (size_t) (t0 + (tid >> 3)) * K) + (tid & 7);
    const uint2* ps = (const uint2*) (S + (size_t) (r0 + (tid & 63)) * (K / 32));
    const float4* pd = (const float4*) (xd + (size_t) (t0 + (tid & 63)) * (K / 32));
    uint4 w4[4], x4[4];
    uint2 cw = make_uint2(0u, 0u);
    float4 cx = make_float4(0.f, 0.f, 0.f, 0.f);
    auto fetch = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) w4[j] = __ldg(pw + j * jw), x4[j] = __ldg(px + j * jw);
        if (tid < 64) cw = __ldg(ps); else cx = __ldg(pd);
        pw += 8, px += 8, ps += 1, pd += 1;
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch();
#pragma unroll 1
    for (int k = K / 128; k > 0; --k) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) sw[(tid >> 3) + 16 * j][tid & 7] = w4[j], sx[(tid >> 3) + 16 * j][tid & 7] = x4[j];
        if (tid < 64) {
            const float2 a = __half22float2(*(const __half2*) &cw.x), b = __half22float2(*(const __half2*) &cw.y);
            swd[tid] = make_float4(a.x, a.y, b.x, b.y);
        } else sxd[tid & 63] = cx;
        if (k > 1) fetch();
        __syncthreads();
        if (idle) continue;
#pragma unroll 1
        for (int st = 0; st < 4; ++st) {
            const int b = ((tid >> 1) + st) & 3;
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
            float dw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b], off = dx * -12582912.f;   // exact
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], s[i][r]);
            }
        }
    }
    if (idle) return;
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + ti * TL + i;
        if (t < T)
#pragma unroll
            for (int j = 0; j < RL; j += EPI == 2 ? 2 : 1) {
                const int r = r0 + ni * RL + j;
                if (r >= rows) continue;
                if (EPI == 2) y[(size_t) t * (rows / 2) + r / 2] = silu(s[i][j]) * s[i][j + 1];
                else if (EPI == 1) y[(size_t) t * rows + r] += s[i][j];
                else if (EPI == 3) y[(size_t) t * rows + r] = fmaxf(s[i][j], 0.f) * fmaxf(s[i][j], 0.f);
                else y[(size_t) t * rows + r] = s[i][j];
            }
    }
}
}  // namespace dn

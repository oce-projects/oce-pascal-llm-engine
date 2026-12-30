// ocr_moe8.cuh: the experts with weights of 8 bits and vectors of 16, in whole numbers (dp2a, sm_61 and later).
//
// About half the bytes to read, and a dp2a makes two products where a multiply-add makes one. The vectors keep 16 bits, so the only thing lost is
// what the weights lose. And that is little: a row has 32 scales, one for the columns of each lane (40 of 1280, 28 of 896). A lane adds up its own
// columns in whole numbers, exactly, and only then turns the sums into floats with its scale. With one scale a row the noise was about twice as large,
// and the hard pages of real catalogues had more wrong numbers.
// A block stages the whole vectors of up to 16 tokens once (40 KB of shared memory) and makes 64 rows with them.
#pragma once
#include "ocr_moe.cuh"

namespace ocr {
constexpr int Q16 = 32767;

// the lane that has column c
__device__ __forceinline__ int lane_of(int c, int cols) {
    const int w = cols / 512 * 512, h = cols & 256;
    return c < w ? c >> 4 & 31 : c < w + h ? (c - w) >> 3 : (c - w - h) >> 2;
}
// 16 bits -> 8 bits, 32 scales a row (themselves in 16 bits). Grid rows, 32 threads
__global__ void __launch_bounds__(32) k_to8(const uint16_t* __restrict__ W, int cols, int8_t* __restrict__ Q, uint16_t* __restrict__ sc) {
    const uint16_t* w = W + (size_t) blockIdx.x * cols;
    const int lane = threadIdx.x;
    float m = 0.f;
    for (int c = 0; c < cols; ++c)
        if (lane_of(c, cols) == lane) m = fmaxf(m, fabsf(__uint_as_float((uint32_t) w[c] << 16)));
    const uint32_t u = (__float_as_uint(m / 127.f) + 0xffffu) >> 16;   // up, so that nothing is cut
    const float s = __uint_as_float(u << 16), g = m > 0.f ? 1.f / s : 0.f;
    sc[(size_t) blockIdx.x * 32 + lane] = (uint16_t) u;
    for (int c = 0; c < cols; ++c)
        if (lane_of(c, cols) == lane) Q[(size_t) blockIdx.x * cols + c] = (int8_t) rintf(__uint_as_float((uint32_t) w[c] << 16) * g);
}
// where column c of a vector stands among its 16-bit numbers: in whole pieces of 512 columns a lane has 16 in two loads, and the loads of the 32 lanes
// must stand one after the other
__device__ __forceinline__ int place(int c, int cols) { return c >= cols / 512 * 512 ? c : (c & ~511) + (c >> 3 & 1) * 256 + (c >> 4 & 31) * 8 + (c & 7); }
// vectors [n][cols] -> 16 bits and a scale. Grid n, 128 threads
__global__ void __launch_bounds__(128) k_to16(const float* __restrict__ X, int cols, int n, short* __restrict__ Q, float* __restrict__ sc) {
    __shared__ float part[4];
    if (blockIdx.x >= n) return;
    const float4* x = (const float4*) (X + (size_t) blockIdx.x * cols);
    float m = 0.f;
    for (int c = threadIdx.x; c < cols / 4; c += 128) { const float4 a = x[c]; m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)))); }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    part[threadIdx.x >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3])) / Q16;
    if (threadIdx.x == 0) sc[blockIdx.x] = m;
    const float g = m > 0.f ? 1.f / m : 0.f;
    for (int c = threadIdx.x; c < cols / 4; c += 128) {
        const float4 a = x[c];
        *(short4*) (Q + (size_t) blockIdx.x * cols + place(4 * c, cols)) = make_short4((short) rintf(a.x * g), (short) rintf(a.y * g), (short) rintf(a.z * g), (short) rintf(a.w * g));
    }
}
__device__ __forceinline__ int dot4(uint32_t w, uint32_t xa, uint32_t xb, int s) { return __dp2a_hi((int) xb, (int) w, __dp2a_lo((int) xa, (int) w, s)); }
// the sums of R rows by T vectors staged in sx [T][cols / 8]; ws [R][32] their scales. f: laid out as Butterfly leaves them
template <int T, int R>
__device__ __forceinline__ void product8(const int8_t* __restrict__ W, const uint16_t* __restrict__ ws, int cols, const uint4* __restrict__ sx, int lane, float* f) {
    const int rs = cols / 16, xs = cols / 8, np = cols / 512, half = cols & 256, quarter = cols & 128;
    const uint4* w = (const uint4*) W + lane;
    int s[T * R];
#pragma unroll
    for (int i = 0; i < T * R; ++i) s[i] = 0;
    uint4 q[R], nx[R];
#pragma unroll
    for (int r = 0; r < R; ++r) nx[r] = __ldg(w + r * rs);
#pragma unroll 1
    for (int p = 0; p < np; ++p) {
#pragma unroll
        for (int r = 0; r < R; ++r) q[r] = nx[r];
        if (p + 1 < np)
#pragma unroll
            for (int r = 0; r < R; ++r) nx[r] = __ldg(w + r * rs + (p + 1) * 32);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 a = sx[t * xs + p * 64 + lane], b = sx[t * xs + p * 64 + 32 + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) s[t * R + r] = dot4(q[r].w, b.z, b.w, dot4(q[r].z, b.x, b.y, dot4(q[r].y, a.z, a.w, dot4(q[r].x, a.x, a.y, s[t * R + r]))));
        }
    }
    if (half) {
        const uint2* v = (const uint2*) (W + np * 512) + lane;
        uint2 z[R];
#pragma unroll
        for (int r = 0; r < R; ++r) z[r] = __ldg(v + r * (cols / 8));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 a = sx[t * xs + np * 64 + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) s[t * R + r] = dot4(z[r].y, a.z, a.w, dot4(z[r].x, a.x, a.y, s[t * R + r]));
        }
    }
    if (quarter) {
        const uint32_t* v = (const uint32_t*) (W + np * 512 + half) + lane;
        uint32_t z[R];
#pragma unroll
        for (int r = 0; r < R; ++r) z[r] = __ldg(v + r * (cols / 4));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint2 a = ((const uint2*) (sx + t * xs + np * 64 + half / 8))[lane];
#pragma unroll
            for (int r = 0; r < R; ++r) s[t * R + r] = dot4(z[r], a.x, a.y, s[t * R + r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float k = __uint_as_float((uint32_t) __ldg(ws + r * 32 + lane) << 16);
#pragma unroll
        for (int t = 0; t < T; ++t) f[t * R + r] = (float) s[t * R + r] * k;
    }
    Butterfly<T * R, 16>::run(f, lane);
}
template <class IDX>
__device__ __forceinline__ void stage(const short* __restrict__ X, int cols, int n, uint4* sx, IDX idx) {
    const int xs = cols / 8;
#pragma unroll 1
    for (int i = threadIdx.x; i < n * xs; i += 1024) {
        uint4 u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int k = i + j * 256; if (k < n * xs) u[j] = __ldg((const uint4*) X + (size_t) idx(k / xs) * xs + k % xs); }
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int k = i + j * 256; if (k < n * xs) sx[k] = u[j]; }
    }
    __syncthreads();
}
// T vectors, R rows a warp, G times: 64 rows. T R is a multiple of 32, so a lane ends with whole sums, laid out [t][r]
template <int T, int R>
__device__ __forceinline__ void gate_up8(const int8_t* W, const uint16_t* ws, int F, int H, const uint4* sx, const float* xs, const int* tok, int o, int n, int row, const float* wt, float* h) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    constexpr int M = T * R, G = 8 / R;
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int r0 = (g * 8 + wp) * R;   // rows gate and up in turn
        float s[M];
        product8<T, R>(W + (size_t) r0 * H, ws + r0 * 32, H, sx, lane, s);
        if (M >= 64) {
#pragma unroll
            for (int j = 0; j < M / 64; ++j) {
                const int i = lane * (M / 64) + j, t = i / (R / 2), k = i % (R / 2);
                if (t < n) {
                    const float a = xs[t];
                    h[(size_t) (o + t) * F + row + r0 / 2 + k] = silu(s[2 * j] * a) * (s[2 * j + 1] * a) * wt[o + t];
                }
            }
        } else {   // 32 sums: a gate on even lanes, its up on the next
            const int t = lane / R, r = lane % R;
            const float v = s[0] * (t < n ? xs[t] : 0.f), u = __shfl_xor_sync(0xffffffffu, v, 1);
            if (!(lane & 1) && t < n) h[(size_t) (o + t) * F + row + (r0 + r) / 2] = silu(v) * u * wt[o + t];
        }
    }
}
// W [E][2 F][H] and its scales. Grid F / 32 a job. x [n][H] in 16 bits with their scales xsc. h [pairs][F]
__global__ void __launch_bounds__(256, 2) k_moe_up8(const int8_t* __restrict__ W, const uint16_t* __restrict__ ws, int H, int F, const short* __restrict__ x, const float* __restrict__ xsc,
                                                    const Jobs* __restrict__ J, const int* __restrict__ off, const int* __restrict__ tok, const float* __restrict__ wt, float* __restrict__ h) {
    __shared__ uint4 sx[16 * 160];
    __shared__ float xs[16];
    int e, k, o, n;
    if (!job(J, off, blockIdx.x, F / 32, e, k, o, n)) return;
    if (threadIdx.x < n) xs[threadIdx.x] = xsc[tok[o + threadIdx.x]];
    stage(x, H, n, sx, [&](int t) { return tok[o + t]; });
    const size_t r = (size_t) e * 2 * F + k * 64;
    if (n > 8) gate_up8<16, 4>(W + r * H, ws + r * 32, F, H, sx, xs, tok, o, n, k * 32, wt, h);
    else if (n > 4) gate_up8<8, 4>(W + r * H, ws + r * 32, F, H, sx, xs, tok, o, n, k * 32, wt, h);
    else gate_up8<4, 8>(W + r * H, ws + r * 32, F, H, sx, xs, tok, o, n, k * 32, wt, h);
}
template <int T, int R>
__device__ __forceinline__ void down8(const int8_t* W, const uint16_t* ws, int F, int H, const uint4* sx, const float* xs, int o, int n, int row, float* y) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    constexpr int M = T * R, G = 8 / R;
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int r0 = (g * 8 + wp) * R;
        float s[M];
        product8<T, R>(W + (size_t) r0 * F, ws + r0 * 32, F, sx, lane, s);
#pragma unroll
        for (int j = 0; j < M / 32; ++j) {
            const int i = lane * (M / 32) + j, t = i / R, k = i % R;
            if (t < n) y[(size_t) (o + t) * H + row + r0 + k] = s[j] * xs[t];
        }
    }
}
// W [E][H][F]. Grid H / 64 a job. h [pairs][F] in 16 bits. y [pairs][H]
__global__ void __launch_bounds__(256, 2) k_moe_down8(const int8_t* __restrict__ W, const uint16_t* __restrict__ ws, int F, int H, const short* __restrict__ h, const float* __restrict__ hsc,
                                                      const Jobs* __restrict__ J, const int* __restrict__ off, float* __restrict__ y) {
    __shared__ uint4 sx[16 * 112];
    __shared__ float xs[16];
    int e, k, o, n;
    if (!job(J, off, blockIdx.x, H / 64, e, k, o, n)) return;
    if (threadIdx.x < n) xs[threadIdx.x] = hsc[o + threadIdx.x];
    stage(h, F, n, sx, [&](int t) { return o + t; });
    const size_t r = (size_t) e * H + k * 64;
    if (n > 8) down8<16, 4>(W + r * F, ws + r * 32, F, H, sx, xs, o, n, k * 64, y);
    else if (n > 4) down8<8, 4>(W + r * F, ws + r * 32, F, H, sx, xs, o, n, k * 64, y);
    else down8<4, 8>(W + r * F, ws + r * 32, F, H, sx, xs, o, n, k * 64, y);
}
}  // namespace ocr

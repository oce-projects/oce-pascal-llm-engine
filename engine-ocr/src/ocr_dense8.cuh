// ocr_dense8.cuh: a matrix of 8 bits by hundreds or thousands of vectors of 16, in whole numbers (dp2a, sm_61 and later): Y[t] = W X[t].
//
// For the eyes, where a layer's product has 1,600 to 4,900 vectors, the card's arithmetic is the limit, not its memory. So everything serves to keep a
// dp2a in every slot: a lane has DR rows of its own and all lanes of a warp the same DT vectors, so no sums cross the lanes, a read of 16 bytes of
// weights feeds 8 DT dp2a and one of vectors, the same for the whole warp, 4 DR. A block stages weights and vectors, 32 columns at a time, in two buffers.
// A row has a scale for every 128 columns; a vector has one.
#pragma once
#include "ocr_moe8.cuh"

namespace ocr {
constexpr int DRUN = 128;   // columns a scale
#ifndef DR
#define DR 4
#define DT 8
#define DNW 8
#endif
constexpr int DB = 32 * DR, DX = DT * DNW;   // rows and vectors a block

// 16-bit floats [rows][cols] -> 8 bits [DB rows][16 columns][row % DR][row / DR][16], scales [DB rows][run][row % DR][row / DR].
// rows a multiple of DB, cols of 128. Grid (rows, runs), 128 threads
__global__ void __launch_bounds__(128) k_dense_to8(const uint16_t* __restrict__ W, int cols, int8_t* __restrict__ Q, float* __restrict__ sc) {
    __shared__ float part[4];
    const int r = blockIdx.x, run = blockIdx.y, c = run * DRUN + threadIdx.x, k = r % DB, at = k % DR * 32 + k / DR;
    const float w = __uint_as_float((uint32_t) W[(size_t) r * cols + c] << 16);
    float m = fabsf(w);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    part[threadIdx.x >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3])) / 127.f;
    if (threadIdx.x == 0) sc[((size_t) (r / DB) * (cols / DRUN) + run) * DB + at] = m;
    Q[((size_t) (r / DB) * cols + (c & ~15)) * DB + at * 16 + (c & 15)] = (int8_t) (m > 0.f ? rintf(w / m) : 0.f);
}
// vectors [n][cols] -> 16 bits [DX vectors][16 columns][vector][16] and a scale each. ACT 0: as they are; 1: GELU(x + b); 2: x sigmoid(1.702 x), x + b.
// cols a multiple of 128, 4608 at most. Grid n, 128 threads
template <int ACT>
__global__ void __launch_bounds__(128) k_dense_to16(const float* __restrict__ X, const float* __restrict__ b, int cols, short* __restrict__ Q, float* __restrict__ sc) {
    __shared__ float part[4];
    const int v = blockIdx.x, n = cols / 512;
    const float4* x = (const float4*) (X + (size_t) v * cols) + threadIdx.x;
    auto act = [&](float a, float c) { a += c; return ACT == 1 ? 0.5f * a * (1.f + erff(a * 0.70710678118654752f)) : a / (1.f + expf(-1.702f * a)); };
    float4 y[9];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        if (i < n || (i == n && threadIdx.x * 4 + i * 512 < cols)) {
            float4 a = __ldg(x + i * 128);
            if (ACT) { const float4 c = __ldg((const float4*) b + threadIdx.x + i * 128); a = make_float4(act(a.x, c.x), act(a.y, c.y), act(a.z, c.z), act(a.w, c.w)); }
            y[i] = a, m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    part[threadIdx.x >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3])) / Q16;
    if (threadIdx.x == 0) sc[v] = m;
    const float g = m > 0.f ? 1.f / m : 0.f;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        if (i < n || (i == n && threadIdx.x * 4 + i * 512 < cols)) {
            const int c = threadIdx.x + i * 128;
            const float4 a = y[i];
            ((short4*) (Q + ((size_t) (v / DX) * cols + (c >> 2) * 16) * DX + v % DX * 16))[c & 3] =
                make_short4((short) rintf(a.x * g), (short) rintf(a.y * g), (short) rintf(a.z * g), (short) rintf(a.w * g));
        }
}
// Grid (rows / DB, ceil(n / DX)), 32 DNW threads
__global__ void __launch_bounds__(32 * DNW) k_dense8(const int8_t* __restrict__ W, const float* __restrict__ ws, const short* __restrict__ X, const float* __restrict__ xs, int cols, int n, float* __restrict__ Y) {
    constexpr int NT = 32 * DNW, WQ = 64 * DR, XQ = 4 * DX, WL = (WQ + NT - 1) / NT, XL = (XQ + NT - 1) / NT;   // 16-byte pieces of 32 columns; a thread's loads
    __shared__ uint4 WS[2][WQ], XS[2][XQ];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, nc = cols / 32, t0 = blockIdx.y * DX + wp * DT;
    const uint4 *w = (const uint4*) (W + (size_t) blockIdx.x * cols * DB) + tid, *x = (const uint4*) (X + (size_t) blockIdx.y * cols * DX) + tid;
    const float* sc = ws + (size_t) blockIdx.x * (cols / DRUN) * DB + lane;
    int s[DT][DR];
    float f[DT][DR];
#pragma unroll
    for (int t = 0; t < DT; ++t)
#pragma unroll
        for (int r = 0; r < DR; ++r) s[t][r] = 0, f[t][r] = 0.f;
    uint4 a[WL], b[XL];
    auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < WL; ++i) if (tid + i * NT < WQ) a[i] = __ldg(w + c * WQ + i * NT);
#pragma unroll
        for (int i = 0; i < XL; ++i) if (tid + i * NT < XQ) b[i] = __ldg(x + c * XQ + i * NT);
    };
    auto store = [&](int o) {
#pragma unroll
        for (int i = 0; i < WL; ++i) if (tid + i * NT < WQ) WS[o][tid + i * NT] = a[i];
#pragma unroll
        for (int i = 0; i < XL; ++i) if (tid + i * NT < XQ) XS[o][tid + i * NT] = b[i];
    };
    load(0), store(0), load(1);
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const int o = c & 1;
        if (c + 1 < nc) {
            store(!o);
            if (c + 2 < nc) load(c + 2);
        }
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint4 q[DR];
#pragma unroll
            for (int r = 0; r < DR; ++r) q[r] = WS[o][(st * DR + r) * 32 + lane];
#pragma unroll
            for (int t = 0; t < DT; ++t) {
                const int at = (st * DX + wp * DT + t) * 2;
                const uint4 e = XS[o][at];
#pragma unroll
                for (int r = 0; r < DR; ++r) s[t][r] = dot4(q[r].y, e.z, e.w, dot4(q[r].x, e.x, e.y, s[t][r]));
                const uint4 g = XS[o][at + 1];
#pragma unroll
                for (int r = 0; r < DR; ++r) s[t][r] = dot4(q[r].w, g.z, g.w, dot4(q[r].z, g.x, g.y, s[t][r]));
            }
        }
        if ((c & 3) == 3) {   // a run is over: its sums into floats
#pragma unroll
            for (int r = 0; r < DR; ++r) {
                const float k = __ldg(sc + (c >> 2) * DB + r * 32);
#pragma unroll
                for (int t = 0; t < DT; ++t) f[t][r] = fmaf((float) s[t][r], k, f[t][r]), s[t][r] = 0;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < DT; ++t)
        if (t0 + t < n) {
            const float k = __ldg(xs + t0 + t);
            float4* y = (float4*) (Y + ((size_t) (t0 + t) * gridDim.x + blockIdx.x) * DB) + lane * (DR / 4);
#pragma unroll
            for (int r = 0; r < DR; r += 4) y[r / 4] = make_float4(f[t][r] * k, f[t][r + 1] * k, f[t][r + 2] * k, f[t][r + 3] * k);
        }
}
}  // namespace ocr

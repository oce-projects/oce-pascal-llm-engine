// mb_warps.cu: the window kernels with 8 or 16 warps a block. At 5 tokens a block's staged input leaves room for two blocks an SM: 512
// threads with 8 warps. The same sums: the same bits. The least of many graphs (another program may use the card). One card.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../src -o mb_warps mb_warps.cu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "q4e_small.cuh"
using namespace q4e;
namespace q4e {
// k_gq8 without the options no window product of TT tokens uses (one row a warp, no gate, y written)
template <int KK, int TT, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_gq8_w(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X, int ldx,
                                               float* __restrict__ Y, int ldy, int M) {
    constexpr int KP = KK + KK / 8;
    extern __shared__ float xs[];
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * KK / 4; e += WPB * 32) {
        const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
        *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = *(const float4*) (X + (size_t) t * ldx + c);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = blockIdx.x * WPB + (threadIdx.x >> 5); r < M; r += gridDim.x * WPB) {
        float a[TT];
        rows_dot<KK / 512, TT>(q + (size_t) r * KK, d + (size_t) r * (KK >> 5), xs, lane, a);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(a[t]);
            if (lane == 0) Y[(size_t) t * ldy + r] = 0.f + 1.f * s;
        }
    }
}
template <int TT>
__device__ __forceinline__ int uniq_make_w(const int* __restrict__ sel, Uniq<TT>& q) {   // 256 threads; returns how many are different
    const int tid = threadIdx.x, i = tid / TT, t = tid % TT;
    if (i < TT * 8) {
        const int e = sel[i];
        int k = 8;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (sel[t * 8 + j] == e) k = j;
        q.m[i][t] = (uint8_t) k;
    }
    if (tid == 0) q.n1 = 0;
    __syncthreads();
    bool lead = tid < TT * 8;
    if (lead)
#pragma unroll 1
        for (int u = 0; u < tid / 8; ++u) lead &= q.m[tid][u] == 8;
    const unsigned b = __ballot_sync(0xffffffffu, lead);
    if (tid == 0) q.n0 = __popc(b);
    if (TT > 4 && tid == 32) q.n1 = __popc(b);
    __syncthreads();
    if (lead) q.ul[(tid >= 32 ? q.n0 : 0) + __popc(b & ((1u << (tid & 31)) - 1u))] = (uint8_t) tid;
    __syncthreads();
    return q.n0 + q.n1;
}
// gate and up of the experts, then (SH) the shared expert's 512 gate|up rows for every token: blocks (any number)
template <int TT, bool SH, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_moe_guu_w(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t ebytes, const int* __restrict__ sel,
                                                   const float* __restrict__ x, float* __restrict__ h, const int8_t* __restrict__ shq,
                                                   const __half* __restrict__ shd, float* __restrict__ shgu) {
    constexpr int R = 256, LP = (N / 64) * 68;
    __shared__ __align__(16) float xs[TT * LP];
    __shared__ float ga[WPB][TT];
    __shared__ Uniq<TT> q;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * N / 4; j += WPB * 32) {
        const int c = j & (N / 4 - 1);
        *(float4*) (xs + (j / (N / 4)) * LP + 68 * (c >> 4) + 4 * (c & 15)) = *(const float4*) (x + 4 * j);
    }
    const int nu = uniq_make_w<TT>(sel, q), ne = nu * (R / WPB), ni = ne + (SH ? 2 * R / WPB : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
    int it = blockIdx.x;
    KQ<T_Q8_X> nx;
    auto load = [&](int i, int up) {
        const int r = (i & (R / WPB - 1)) * WPB + warp;
        kq_load<T_Q8_X>((up ? U : G) + (size_t) sel[q.ul[i / (R / WPB)]] * ebytes + (size_t) (8 * r + (lane >> 2)) * Q8X_SB, qq, nx);
    };
    if (it < ne) load(it, 0);
#pragma unroll 1
    for (; it < ne; it += gridDim.x) {
        const int s = q.ul[it / (R / WPB)], r = (it & (R / WPB - 1)) * WPB + warp;
#pragma unroll 1
        for (int up = 0; up < 2; ++up) {
            const KQ<T_Q8_X> c = nx;
            if (!up) load(it, 1);
            else if (it + (int) gridDim.x < ne) load(it + gridDim.x, 0);
#pragma unroll 1
            for (int t = s >> 3; t < TT; ++t) {
                const int k = q.m[s][t];
                if (k == 8) continue;
                const float v = warp_sum(kq_dot<T_Q8_X>(c, qq, xs + t * LP + 68 * lane, 0.f, 0.f));
                if (lane) continue;
                if (!up) ga[warp][t] = v;
                else h[(t * 8 + k) * R + r] = silu(ga[warp][t]) * v;
            }
        }
    }
    if constexpr (SH) {
#pragma unroll 1
        for (; it < ni; it += gridDim.x) {
            const int r = (it - ne) * WPB + warp;
            const int8_t* qr = shq + (size_t) r * N;
            const __half* dr = shd + (size_t) r * (N >> 5);
            int4 n4 = __ldg((const int4*) (qr + 16 * lane));
            float nsc = __half2float(dr[lane >> 1]), a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
            for (int j = 0; j < N / 512; ++j) {
                float wf[16];
                s8x16(n4, wf);
                const float sc = nsc;
                if (j < N / 512 - 1) {
                    n4 = __ldg((const int4*) (qr + 512 * (j + 1) + 16 * lane));
                    nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
                }
                const float* xb = xs + 68 * (8 * j + (lane >> 2)) + 16 * (lane & 3);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; v += 4) {
                        const float4 x4 = *(const float4*) (xb + t * LP + v);
                        s += wf[v] * x4.x;
                        s += wf[v + 1] * x4.y;
                        s += wf[v + 2] * x4.z;
                        s += wf[v + 3] * x4.w;
                    }
                    a[t] += sc * s;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[t]);
                if (lane == 0) shgu[t * 2 * R + r] = 0.f + 1.f * v;
            }
        }
    }
}
// kq_dot of two quarters with the same input, read once
__device__ __forceinline__ void kq_dot2(const KQ<T_Q8_X>& p, const KQ<T_Q8_X>& r, const float* xq, float& op, float& orr) {
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const float4 xa = *(const float4*) (xq + 4 * wi), xb = *(const float4*) (xq + 32 + 4 * wi);
        float4 f0 = u8x4(p.w[wi] ^ 0x80808080u, 128.f), f1 = u8x4(p.w[8 + wi] ^ 0x80808080u, 128.f);
        a0 += f0.x * xa.x, a1 += f1.x * xb.x;
        a0 += f0.y * xa.y, a1 += f1.y * xb.y;
        a0 += f0.z * xa.z, a1 += f1.z * xb.z;
        a0 += f0.w * xa.w, a1 += f1.w * xb.w;
        f0 = u8x4(r.w[wi] ^ 0x80808080u, 128.f), f1 = u8x4(r.w[8 + wi] ^ 0x80808080u, 128.f);
        b0 += f0.x * xa.x, b1 += f1.x * xb.x;
        b0 += f0.y * xa.y, b1 += f1.y * xb.y;
        b0 += f0.z * xa.z, b1 += f1.z * xb.z;
        b0 += f0.w * xa.w, b1 += f1.w * xb.w;
    }
    auto h = [](uint32_t v) { __half_raw w; w.x = (unsigned short) v; return __half2float(__half(w)); };
    op = h(p.dd & 0xFFFF) * a0 + h(p.dd >> 16) * a1, orr = h(r.dd & 0xFFFF) * b0 + h(r.dd >> 16) * b1;
}
// gate and up of the experts, then (SH) the shared expert's 512 gate|up rows for every token: blocks (any number)
template <int TT, bool SH>
__global__ void __launch_bounds__(256) k_moe_guu_r(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t ebytes, const int* __restrict__ sel,
                                                   const float* __restrict__ x, float* __restrict__ h, const int8_t* __restrict__ shq,
                                                   const __half* __restrict__ shd, float* __restrict__ shgu) {
    constexpr int R = 256, LP = (N / 64) * 68;
    __shared__ __align__(16) float xs[TT * LP];
    __shared__ Uniq<TT> q;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * N / 4; j += 256) {
        const int c = j & (N / 4 - 1);
        *(float4*) (xs + (j / (N / 4)) * LP + 68 * (c >> 4) + 4 * (c & 15)) = *(const float4*) (x + 4 * j);
    }
    const int nu = uniq_make<TT>(sel, q), ne = nu * (R / 8), ni = ne + (SH ? 2 * R / 8 : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
    int it = blockIdx.x;
    KQ<T_Q8_X> ng, nu2;
    auto load = [&](int i) {
        const size_t o = (size_t) sel[q.ul[i / (R / 8)]] * ebytes + (size_t) (8 * ((i & (R / 8 - 1)) * 8 + warp) + (lane >> 2)) * Q8X_SB;
        kq_load<T_Q8_X>(G + o, qq, ng), kq_load<T_Q8_X>(U + o, qq, nu2);
    };
    if (it < ne) load(it);
#pragma unroll 1
    for (; it < ne; it += gridDim.x) {
        const int s = q.ul[it / (R / 8)], r = (it & (R / 8 - 1)) * 8 + warp;
        const KQ<T_Q8_X> c = ng, cu = nu2;
        if (it + (int) gridDim.x < ne) load(it + gridDim.x);
#pragma unroll 1
        for (int t = s >> 3; t < TT; ++t) {
            const int k = q.m[s][t];
            if (k == 8) continue;
            float g, u;
            kq_dot2(c, cu, xs + t * LP + 68 * lane, g, u);
            g = warp_sum(g), u = warp_sum(u);
            if (lane == 0) h[(t * 8 + k) * R + r] = silu(g) * u;
        }
    }
    if constexpr (SH) {
#pragma unroll 1
        for (; it < ni; it += gridDim.x) {
            const int r = (it - ne) * 8 + warp;
            const int8_t* qr = shq + (size_t) r * N;
            const __half* dr = shd + (size_t) r * (N >> 5);
            int4 n4 = __ldg((const int4*) (qr + 16 * lane));
            float nsc = __half2float(dr[lane >> 1]), a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
            for (int j = 0; j < N / 512; ++j) {
                float wf[16];
                s8x16(n4, wf);
                const float sc = nsc;
                if (j < N / 512 - 1) {
                    n4 = __ldg((const int4*) (qr + 512 * (j + 1) + 16 * lane));
                    nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
                }
                const float* xb = xs + 68 * (8 * j + (lane >> 2)) + 16 * (lane & 3);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; v += 4) {
                        const float4 x4 = *(const float4*) (xb + t * LP + v);
                        s += wf[v] * x4.x;
                        s += wf[v + 1] * x4.y;
                        s += wf[v + 2] * x4.z;
                        s += wf[v + 3] * x4.w;
                    }
                    a[t] += sc * s;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[t]);
                if (lane == 0) shgu[t * 2 * R + r] = 0.f + 1.f * v;
            }
        }
    }
}
// k_w_moe_down3<T_Q8_X, 2, SH> with its two rows in a loop. SH: the shared expert's gate|up rows come as they are (shgu: gate, then up,
// 256 each) and get k_w_swiglu's product while they are staged: no launch for it
template <bool SH>
__global__ void __launch_bounds__(256) k_moe_down_r(const uint8_t* __restrict__ Dw, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                    const float* __restrict__ h, float* __restrict__ y, const int8_t* __restrict__ shq,
                                                    const __half* __restrict__ shd, const float* __restrict__ shgu, const float* __restrict__ gs, int gstride) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float hs[32 * 68];
    __shared__ __align__(16) float sh[SH ? 256 : 4];
#pragma unroll 1
    for (int j = threadIdx.x; j < 512; j += 256) *(float4*) (hs + 68 * (j >> 4) + 4 * (j & 15)) = *(const float4*) (h + (size_t) t * 8 * 256 + 4 * j);
    if (SH) sh[threadIdx.x] = silu(shgu[t * 512 + threadIdx.x]) * shgu[t * 512 + 256 + threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = lane >> 2, qq = lane & 3;
    const float* xq = hs + 68 * lane;
    const float wk = wsel[t * 8 + k], g = SH ? sigm(gs[t * gstride]) : 0.f;
    const uint8_t* E = Dw + (size_t) sel[t * 8 + k] * ebytes;
#pragma unroll 1
    for (int yb = blockIdx.y; yb < N / 16; yb += gridDim.y) {
        const int r = (yb * 8 + warp) * 2;
        KQ<T_Q8_X> c[2];
        kq_load<T_Q8_X>(E + (size_t) r * Q8X_SB, qq, c[0]), kq_load<T_Q8_X>(E + (size_t) (r + 1) * Q8X_SB, qq, c[1]);
        int2 w2[2];
        float sc[2] = {0.f, 0.f}, v[2];
        if (SH)
#pragma unroll
            for (int i = 0; i < 2; ++i) w2[i] = __ldg((const int2*) (shq + (size_t) (r + i) * 256 + 8 * lane)), sc[i] = __half2float(shd[(size_t) (r + i) * 8 + (lane >> 2)]);
        kq_dot2(c[0], c[1], xq, v[0], v[1]);
        float4 x0, x1;
        if (SH) x0 = *(const float4*) (sh + 8 * lane), x1 = *(const float4*) (sh + 8 * lane + 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float vv = warp_sum(wk * v[i]);
            if constexpr (SH) {
                const float4 f0 = s8x4((uint32_t) w2[i].x), f1 = s8x4((uint32_t) w2[i].y);
                float sv = 0.f;
                sv += f0.x * x0.x, sv += f0.y * x0.y, sv += f0.z * x0.z, sv += f0.w * x0.w;
                sv += f1.x * x1.x, sv += f1.y * x1.y, sv += f1.z * x1.z, sv += f1.w * x1.w;
                float a = 0.f;
                a += sc[i] * sv;
                a = warp_sum(a);
                if (lane == 0) y[t * N + r + i] = (0.f + vv) + g * 1.f * a;
            } else if (lane == 0) {
                y[t * N + r + i] = 0.f + vv;
            }
        }
    }
}
// k_hcB<TT, CPB>: the four streams in a loop
template <int TT, int CPB>
__global__ void __launch_bounds__(CPB * 8) k_hcB_r(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                   const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                                   const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8;
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int part = threadIdx.x & 7, i = blockIdx.x * CPB + (threadIdx.x >> 3);
    int4 m0[2], m1[2];
    float ms[2], mw[2] = {0.f, 0.f}, mr[2][TT];
    auto load = [&](int s4, int4& n0, int4& n1, float& nsc, float& nw, float (&nr)[TT]) {   // stream s4's weights and, on part 0, its res and w
        const size_t row = (size_t) (s4 * N + i);
        const int8_t* wr = q + row * LR + 32 * part;
        n0 = __ldg((const int4*) wr), n1 = __ldg((const int4*) (wr + 16));
        nsc = __half2float(d[row * (LR >> 5) + part]);
        if (part == 0) {
            nw = w[row];
#pragma unroll
            for (int t = 0; t < TT; ++t) nr[t] = res[t * D + row];
        }
    };
    load(0, m0[0], m1[0], ms[0], mw[0], mr[0]), load(1, m0[1], m1[1], ms[1], mw[1], mr[1]);
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * LR; e += CPB * 8) {
        const int t = e / LR, k = e % LR;
        const float* p = lip + (size_t) t * (LR + HC) + k;
        lo[t * LP + k + 4 * (k >> 5)] = silu(((p[0] + p[PS]) + p[2 * PS]) + p[3 * PS]);
    }
    if (threadIdx.x < TT * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0) {
            const float* p = lip + (size_t) t * (LR + HC) + LR + s;
            li[(size_t) t * (LR + HC) + LR + s] = ((p[0] + p[PS]) + p[2 * PS]) + p[3 * PS];
        }
    }
    __syncthreads();
    float m[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = 0.f;
#pragma unroll 1
    for (int s4 = 0; s4 < HC; s4 += 2) {
        float wf[2][32], rv[2][TT], sc[2], wc[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            s8x16(m0[i], wf[i]), s8x16(m1[i], wf[i] + 16), sc[i] = ms[i], wc[i] = mw[i];
#pragma unroll
            for (int t = 0; t < TT; ++t) rv[i][t] = mr[i][t];
            if (s4 < HC - 2) load(s4 + 2 + i, m0[i], m1[i], ms[i], mw[i], mr[i]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* lv = lo + t * LP + 36 * part;
            float a[2] = {0.f, 0.f};
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 x4 = *(const float4*) (lv + l);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    a[i] += wf[i][l] * x4.x;
                    a[i] += wf[i][l + 1] * x4.y;
                    a[i] += wf[i][l + 2] * x4.z;
                    a[i] += wf[i][l + 3] * x4.w;
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float v = sc[i] * a[i];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (part == 0) m[t] += rv[i][t] * rsq[t * HC + s4 + i] * wc[i] * sigm(v);
            }
        }
    }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) mixed[t * N + i] = m[t] * (1.f / HC);
}

}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
template <class F> static float us(F f) {   // f(i): launch i of 24, with weights of its own
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 24; ++i) f(i);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int i = 0; i < 60; ++i) {
        float ms;
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms * 1e3f / 24);
    }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return best;
}
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class F, class G> static void pair(const std::string& nm, int t, float* y, size_t n, F f, G g) {
    std::vector<float> a(n), b(n);
    // (cudaMemset runs in the null stream, that a non-blocking one does not wait for: without the wait it can clear a kernel's results)
    auto once = [&](auto k, std::vector<float>& to) {
        CK(cudaMemset(y, 0, n * 4)); CK(cudaDeviceSynchronize()); k(0); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(to.data(), y, n * 4, cudaMemcpyDeviceToHost));
    };
    once(f, a), once(g, b);
    static const int again = std::getenv("AGAIN") ? std::atoi(std::getenv("AGAIN")) : 0;   // the same check so many times more
    int off = 0;
    std::vector<float> c(n);
    for (int i = 0; i < again; ++i) once(g, c), off += std::memcmp(a.data(), c.data(), n * 4) != 0;
    if (again) std::printf("     %d of %d more runs differ\n", off, again);
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) e += (double) (a[i] - b[i]) * (a[i] - b[i]), s += (double) a[i] * a[i];
    std::printf("%-4s T %d %-22s %7.2f -> %7.2f us, off by %.1e\n", s > 0 && std::memcmp(a.data(), b.data(), n * 4) == 0 ? "same" : "DIFF", t, nm.c_str(), us(f), us(g), std::sqrt(e / s));
}
int main(int argc, char** argv) {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 g(7);
    auto rf = [&](float a) { return a * ((int) (g() % 20001) - 10000) / 1e4f; };
    constexpr size_t W1 = (size_t) 6176 * 2048;   // 24 matrices one after the other: nothing stays in L2
    std::vector<int8_t> hq(24 * W1);
    { uint32_t r = 1; for (auto& v : hq) r = r * 1664525u + 1013904223u, v = (int8_t) ((int) (r >> 24) % 127); }
    std::vector<__half> hd(hq.size() / 32);
    for (auto& v : hd) v = __float2half(1e-3f + rf(5e-4f));
    std::vector<float> hx((size_t) TMAX * D);
    for (auto& v : hx) v = rf(2.f);
    std::vector<float> hw(D), hs(TMAX * 32), hl((size_t) TMAX * HC * (LR + HC)), hws(TMAX * 8, .125f), hh((size_t) TMAX * 8 * 256);
    for (auto& v : hw) v = 1.f + rf(.3f);
    for (auto& v : hl) v = rf(2.f);
    for (auto& v : hh) v = rf(1.f) * rf(1.f);
    for (int t = 0; t < TMAX; ++t) for (int b = 0; b < 32; ++b) { float s = 0; for (int i = 0; i < 256; ++i) { const float v = hx[(size_t) t * D + b * 256 + i]; s += v * v; } hs[t * 32 + b] = s; }
    // experts: 6 layers of 256, gate, up [256 rows][8 superblocks], down [2048 rows][1]
    constexpr size_t EB = (size_t) 256 * 8 * Q8X_SB, LB = 256 * EB;
    std::vector<uint8_t> he(6 * 3 * LB);
    { uint32_t r = 9; for (size_t i = 0; i + 4 <= he.size(); i += 4) { r = r * 1664525u + 1013904223u; const uint32_t v = (r >> 7) ^ (r << 11); std::memcpy(&he[i], &v, 4); } }
    for (size_t s = 0; s < he.size(); s += Q8X_SB) for (int i = 0; i < 8; ++i) { const __half h = __float2half(1e-3f + 1e-6f * (float) (g() % 500)); std::memcpy(&he[s + 2 * i], &h, 2); }
    const uint8_t* E = up(he); const float *w = up(hw), *sq = up(hs), *lip = up(hl), *wsel = up(hws), *h8 = up(hh); float* li = up(std::vector<float>((size_t) TMAX * (LR + HC)));
    std::vector<int> picks(64 * 40 * 5 * 8);   // tre_schede/picks5.i32: 64 windows x 40 layers x 5 tokens x 8 choices
    { FILE* f = argc > 1 ? std::fopen(argv[1], "rb") : nullptr; if (!f || std::fread(picks.data(), 4, picks.size(), f) != picks.size()) return std::fprintf(stderr, "mb_warps PICKS5.i32\n"), 2; std::fclose(f); }
    const int8_t* q = up(hq); const __half* d = up(hd); const float* x = up(hx);
    float* y = up(std::vector<float>((size_t) TMAX * D));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const size_t sm = (size_t) T * (N + N / 8) * 4;
        CK(cudaFuncSetAttribute(k_gq8_s<2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        auto dense = [&](auto wp) {
            constexpr int W = decltype(wp)::value;
            CK(cudaFuncSetAttribute(k_gq8_w<2048, T, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
            for (int rows : {6176, 2048, 512}) {
                int b0, b1;
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_gq8_s<2048, T>, 256, sm));
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_gq8_w<2048, T, W>, W * 32, sm));
                pair("dense " + std::to_string(rows) + " w" + std::to_string(W) + " (" + std::to_string(b0) + "/" + std::to_string(b1) + ")", T, y, (size_t) T * rows,
                     [&](int i) { k_gq8_s<2048, T><<<std::min(rows / 8, 30 * b0), 256, sm, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); },
                     [&](int i) { k_gq8_w<2048, T, W><<<std::min((rows + W - 1) / W, 30 * b1), W * 32, sm, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); });
            }
        };
        auto denser = [&](auto wp) {
            constexpr int R = decltype(wp)::value;
            CK(cudaFuncSetAttribute(k_gq8_s<2048, T, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
            for (int rows : {6176, 2048, 512}) {
                int b0, b1;
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_gq8_s<2048, T>, 256, sm));
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_gq8_s<2048, T, R>, 256, sm));
                pair("dense " + std::to_string(rows) + " r" + std::to_string(R) + " (" + std::to_string(b0) + "/" + std::to_string(b1) + ")", T, y, (size_t) T * rows,
                     [&](int i) { k_gq8_s<2048, T><<<std::min(rows / 8, 30 * b0), 256, sm, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); },
                     [&](int i) { k_gq8_s<2048, T, R><<<std::min((rows + 8 * R - 1) / (8 * R), 30 * b1), 256, sm, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); });
            }
        };
        denser(std::integral_constant<int, 2>{});
        const int M = LR + HC;
        CK(cudaFuncSetAttribute(k_hcA_s<T, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        CK(cudaFuncSetAttribute(k_hcA_s<T, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        CK(cudaFuncSetAttribute(k_hcA_s<T, 16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        auto a0 = [&](int i) { k_hcA_s<T, 16><<<dim3(7, HC), 512, sm, st>>>(x, w, sq, 1e-6f, q + i * W1, d + i * (W1 / 32), M, y); };
        pair("mixer A r2 w32", T, y, (size_t) TMAX * HC * M, a0, [&](int i) { k_hcA_s<T, 32, 2><<<dim3(5, HC), 1024, sm, st>>>(x, w, sq, 1e-6f, q + i * W1, d + i * (W1 / 32), M, y); });
        pair("mixer A r2 w16", T, y, (size_t) TMAX * HC * M, a0, [&](int i) { k_hcA_s<T, 16, 2><<<dim3(7, HC), 512, sm, st>>>(x, w, sq, 1e-6f, q + i * W1, d + i * (W1 / 32), M, y); });
        pair("mixer B r2", T, y, (size_t) T * N, [&](int i) { k_hcB_s<T, 32><<<N / 32, 256, 0, st>>>(x, w, sq, 1e-6f, lip, li, q + i * W1, d + i * (W1 / 32), y); },
             [&](int i) { k_hcB_r<T, 32><<<N / 32, 256, 0, st>>>(x, w, sq, 1e-6f, lip, li, q + i * W1, d + i * (W1 / 32), y); });
        if constexpr (T > 1) {
            std::vector<int> ps((size_t) 24 * T * 8);
            for (int i = 0; i < 24; ++i) std::copy_n(picks.begin() + ((size_t) (i % 64) * 40 + i) * 40, T * 8, ps.begin() + (size_t) i * T * 8);
            const int* sel = up(ps);
            auto G = [&](int i) { return E + (size_t) (i % 6) * 3 * LB; };
            auto ex = [&](auto wp, int gr) {
                constexpr int W = decltype(wp)::value;
                int b1;
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_moe_guu_w<T, true, W>, W * 32, 0));
                pair("experts w" + std::to_string(W) + " grid " + std::to_string(gr) + " (" + std::to_string(b1) + ")", T, y, (size_t) T * (2048 + 512),
                     [&](int i) { k_moe_guu_s<T, true><<<60, 256, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); },
                     [&](int i) { k_moe_guu_w<T, true, W><<<gr, W * 32, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); });
            };
            (void) ex;
            for (int gr : {30, 60, 90})
                pair("experts r2 grid " + std::to_string(gr), T, y, (size_t) T * (2048 + 512),
                     [&](int i) { k_moe_guu_s<T, true><<<60, 256, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); },
                     [&](int i) { k_moe_guu_r<T, true><<<gr, 256, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); });
            pair("down r2", T, y, (size_t) T * N, [&](int i) { k_moe_down_s<true><<<dim3(T, N / 16), 256, 0, st>>>(G(i) + 2 * LB, (size_t) N * Q8X_SB, sel + i * T * 8, wsel, h8, y, q + i * W1, d + i * (W1 / 32), x + 777, x + 5, 257); },
                 [&](int i) { k_moe_down_r<true><<<dim3(T, N / 16), 256, 0, st>>>(G(i) + 2 * LB, (size_t) N * Q8X_SB, sel + i * T * 8, wsel, h8, y, q + i * W1, d + i * (W1 / 32), x + 777, x + 5, 257); });
        }
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 4>{}); run(std::integral_constant<int, 5>{});
}

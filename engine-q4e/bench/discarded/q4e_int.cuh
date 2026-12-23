// q4e_int.cuh: the exact-T windows' products with 16-bit activations (dp2a: sm_61 and later). 23 Dec 2026.
// q4e_small.cuh's kernels make every 8-bit weight a float and multiply-add it once a token. Here the activations are whole numbers with a
// scale a block of 32 values (its largest / 32767, as the prompt reader's, q4e_pf8.cuh): a dp2a takes two weights as they are, so a token
// costs half the instructions, the weights' conversion goes, the staged rows are half as large, and so is the code an SM has to fetch at
// every launch. A block's products are summed exactly. Not the f32 kernels' bits: about 4e-5 of a sum's size away
#pragma once
#include "q4e_small.cuh"
#include "q4e_pf8.cuh"

#if defined(Q4E_TITAN) && !Q4E_F32
namespace q4e {

// 8 lanes' float4 (a block of 32 values; every lane of the warp comes) as 16 bits, its scale at sc[blk] (blk: the lane's block). Where the
// block's 4 uint4 go, so that the lanes' reads fall in different banks: PAD false: uint4 v of a chunk of 64 at (v & 1) 32 + v / 2 (a lane
// reads 16 values of every 512); PAD true: a uint4 left free after every 8 (a lane reads 64 values in a row)
template <bool PAD>
__device__ __forceinline__ void x16_stage(float4 v, int blk, uint4* xs, float* sc) {
    const int l = threadIdx.x & 7;
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    const float k = m > 1e-30f ? 32767.f * __frcp_rn(m) : 0.f;   // (|v| k rounds to 32767 at most)
    const int u4 = blk * 4 + (l >> 1), at = PAD ? u4 + (u4 >> 3) : (u4 & ~63) + (u4 & 1) * 32 + ((u4 & 63) >> 1);
    const unsigned a = ((unsigned) __float2int_rn(v.x * k) & 0xFFFFu) | ((unsigned) __float2int_rn(v.y * k) << 16);
    const unsigned b = ((unsigned) __float2int_rn(v.z * k) & 0xFFFFu) | ((unsigned) __float2int_rn(v.w * k) << 16);
    ((uint2*) (xs + at))[l & 1] = make_uint2(a, b);
    if (l == 0) sc[blk] = m * (1.f / 32767.f);
}
// 16 weights . 16 activations
__device__ __forceinline__ int dot16(uint4 w, uint4 x0, uint4 x1) {
    return pf::dp2hi(x1.w, w.w, pf::dp2lo(x1.z, w.w, pf::dp2hi(x1.y, w.z, pf::dp2lo(x1.x, w.z,
           pf::dp2hi(x0.w, w.y, pf::dp2lo(x0.z, w.y, pf::dp2hi(x0.y, w.x, pf::dp2lo(x0.x, w.x, 0))))))));
}
// rows_dot: a row's NC chunks of 512 columns, a lane has 16 of each; a[t] the lane's sums
template <int NC, int TT>
__device__ __forceinline__ void rows_dot16(const int8_t* qr, const __half* dr, const uint4* xs, const float* sx, int lane, float* a) {
    uint4 nx = __ldg((const uint4*) (qr + 16 * lane));
    float nsc = __half2float(dr[lane >> 1]);
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NC; ++j) {
        const uint4 w = nx;
        const float sc = nsc;
        if (j < NC - 1) {
            nx = __ldg((const uint4*) (qr + 512 * (j + 1) + 16 * lane));
            nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const uint4* xb = xs + (t * NC + j) * 64 + lane;
            a[t] += sc * sx[(t * NC + j) * 16 + (lane >> 1)] * (float) dot16(w, xb[0], xb[32]);
        }
    }
}
template <int KK, int TT>
__global__ void __launch_bounds__(256) k_gq16_s(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X, int ldx,
                                                float* __restrict__ Y, int ldy, int M) {
    __shared__ uint4 xs[TT * KK / 8];
    __shared__ float sx[TT * KK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * KK / 4; e += 256)
        x16_stage<false>(*(const float4*) (X + (size_t) (e / (KK / 4)) * ldx + e % (KK / 4) * 4), e >> 3, xs, sx);
    __syncthreads();
#pragma unroll 1
    for (int r = blockIdx.x * 8 + warp; r < M; r += gridDim.x * 8) {
        float a[TT];
        rows_dot16<KK / 512, TT>(q + (size_t) r * KK, d + (size_t) r * (KK >> 5), xs, sx, lane, a);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(a[t]);
            if (lane == 0) Y[(size_t) t * ldy + r] = s;
        }
    }
}

// k_hcA_s
template <int TT, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_hcA16_s(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                    const int8_t* __restrict__ q, const __half* __restrict__ d, int M, float* __restrict__ lip) {
    constexpr int NT = WPB * 32, NE = TT * N / 4;
    __shared__ uint4 xs[TT * N / 8];
    __shared__ float sx[TT * N / 32];
    __shared__ float rsq[TT];
    const int s = blockIdx.y;
    if (threadIdx.x < TT) {
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[threadIdx.x * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
    }
    __syncthreads();
#pragma unroll 1
    for (int e = threadIdx.x; e < NE; e += NT) {
        const int t = e / (N / 4), c = 4 * (e % (N / 4));
        const float4 r = *(const float4*) (res + (size_t) t * D + s * N + c), ww = *(const float4*) (w + s * N + c);
        const float rq = rsq[t];
        x16_stage<false>(make_float4(r.x * rq * ww.x, r.y * rq * ww.y, r.z * rq * ww.z, r.w * rq * ww.w), e >> 3, xs, sx);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = blockIdx.x * WPB + (threadIdx.x >> 5); r < M; r += gridDim.x * WPB) {
        float a[TT];
        rows_dot16<N / 512, TT>(q + (size_t) s * N + (size_t) r * D, d + (size_t) s * (N >> 5) + (size_t) r * (D >> 5), xs, sx, lane, a);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float v = warp_sum(a[t]);
            if (lane == 0) lip[((size_t) s * TMAX + t) * (LR + HC) + r] = (1.f / HC) * v;
        }
    }
}

// k_hcB_s: lo in 16 bits, a lane reads a block of 32
template <int TT, int CPB>
__global__ void __launch_bounds__(CPB * 8) k_hcB16_s(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                   const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                                   const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ uint4 lo[TT * LR / 8];   // uint4 u of block b at 8 u + b: 8 lanes read 8 banks
    __shared__ float sl[TT * 8];
    __shared__ float rsq[TT * HC];
    const int part = threadIdx.x & 7, i = blockIdx.x * CPB + (threadIdx.x >> 3);
    uint4 n0, n1;
    float nsc, nw = 0.f, nr[TT];
    auto load = [&](int s4) {   // stream s4's weights and, on part 0, its res and w
        const size_t row = (size_t) (s4 * N + i);
        const int8_t* wr = q + row * LR + 32 * part;
        n0 = __ldg((const uint4*) wr), n1 = __ldg((const uint4*) (wr + 16));
        nsc = __half2float(d[row * (LR >> 5) + part]);
        if (part == 0) {
            nw = w[row];
#pragma unroll
            for (int t = 0; t < TT; ++t) nr[t] = res[t * D + row];
        }
    };
    load(0);
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * LR / 4; e += CPB * 8) {   // four a lane, 8 lanes a block of 32
        const int t = e / (LR / 4), k = 4 * (e % (LR / 4)), l = e & 7;
        const float* p = lip + (size_t) t * (LR + HC) + k;
        float v[4], m = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] = silu(((p[c] + p[PS + c]) + p[2 * PS + c]) + p[3 * PS + c]), m = fmaxf(m, fabsf(v[c]));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        const float q = m > 1e-30f ? 32767.f * __frcp_rn(m) : 0.f;
        ((uint2*) (lo + t * (LR / 8) + 8 * (l >> 1) + (k >> 5)))[l & 1] =
            make_uint2(((unsigned) __float2int_rn(v[0] * q) & 0xFFFFu) | ((unsigned) __float2int_rn(v[1] * q) << 16),
                       ((unsigned) __float2int_rn(v[2] * q) & 0xFFFFu) | ((unsigned) __float2int_rn(v[3] * q) << 16));
        if (l == 0) sl[t * 8 + (k >> 5)] = m * (1.f / 32767.f);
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
    for (int s4 = 0; s4 < HC; ++s4) {
        const uint4 w0 = n0, w1 = n1;
        float rv[TT];
        const float sc = nsc, wc = nw;
#pragma unroll
        for (int t = 0; t < TT; ++t) rv[t] = nr[t];
        if (s4 < HC - 1) load(s4 + 1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const uint4* lv = lo + t * (LR / 8) + part;
            float v = sc * sl[t * 8 + part] * (float) (dot16(w0, lv[0], lv[8]) + dot16(w1, lv[16], lv[24]));
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            if (part == 0) m[t] += rv[t] * rsq[t * HC + s4] * wc * sigm(v);
        }
    }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) mixed[t * N + i] = m[t] * (1.f / HC);
}

// a quarter of a superblock (64 weights, two scales) . the 64 activations at x (8 uint4), their two scales at s
__device__ __forceinline__ float dot64(const KQ<T_Q8_X>& c, const uint4* x, const float* s) {
    const uint4* w = (const uint4*) c.w;
    const float2 d = __half22float2(pf::u2h(c.dd));
    return (float) (dot16(w[0], x[0], x[1]) + dot16(w[1], x[2], x[3])) * (d.x * s[0]) + (float) (dot16(w[2], x[4], x[5]) + dot16(w[3], x[6], x[7])) * (d.y * s[1]);
}
// gate and up of the experts, then (SH) the shared expert's 512 gate|up rows for every token: blocks (any number)
template <int TT, bool SH>
__global__ void __launch_bounds__(256) k_moe_guu16_s(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t ebytes, const int* __restrict__ sel,
                                                   const float* __restrict__ x, float* __restrict__ h, const int8_t* __restrict__ shq,
                                                   const __half* __restrict__ shd, float* __restrict__ shgu) {
    constexpr int R = 256, LP = (N / 64) * 9;
    __shared__ uint4 xs[TT * LP];
    __shared__ float sx[TT * N / 32];
    __shared__ float ga[8][TT];
    __shared__ Uniq<TT> q;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * N / 4; j += 256) x16_stage<true>(*(const float4*) (x + 4 * j), j >> 3, xs, sx);
    const int nu = uniq_make<TT>(sel, q), ne = nu * (R / 8), ni = ne + (SH ? 2 * R / 8 : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
    int it = blockIdx.x;
    KQ<T_Q8_X> nx;
    auto load = [&](int i, int up) {
        const int r = (i & (R / 8 - 1)) * 8 + warp;
        kq_load<T_Q8_X>((up ? U : G) + (size_t) sel[q.ul[i / (R / 8)]] * ebytes + (size_t) (8 * r + (lane >> 2)) * Q8X_SB, qq, nx);
    };
    if (it < ne) load(it, 0);
#pragma unroll 1
    for (; it < ne; it += gridDim.x) {
        const int s = q.ul[it / (R / 8)], r = (it & (R / 8 - 1)) * 8 + warp;
#pragma unroll 1
        for (int up = 0; up < 2; ++up) {
            const KQ<T_Q8_X> c = nx;
            if (!up) load(it, 1);
            else if (it + (int) gridDim.x < ne) load(it + gridDim.x, 0);
#pragma unroll 1
            for (int t = s >> 3; t < TT; ++t) {
                const int k = q.m[s][t];
                if (k == 8) continue;
                const float v = warp_sum(dot64(c, xs + t * LP + 9 * lane, sx + t * (N / 32) + 2 * lane));
                if (lane) continue;
                if (!up) ga[warp][t] = v;
                else h[(t * 8 + k) * R + r] = silu(ga[warp][t]) * v;
            }
        }
    }
    if constexpr (SH) {
#pragma unroll 1
        for (; it < ni; it += gridDim.x) {
            const int r = (it - ne) * 8 + warp;
            const int8_t* qr = shq + (size_t) r * N;
            const __half* dr = shd + (size_t) r * (N >> 5);
            uint4 n4 = __ldg((const uint4*) (qr + 16 * lane));
            float nsc = __half2float(dr[lane >> 1]), a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
            for (int j = 0; j < N / 512; ++j) {
                const uint4 w = n4;
                const float sc = nsc;
                if (j < N / 512 - 1) {
                    n4 = __ldg((const uint4*) (qr + 512 * (j + 1) + 16 * lane));
                    nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
                }
                const int at = 9 * (8 * j + (lane >> 2)) + 2 * (lane & 3), sb = 16 * j + (lane >> 1);
#pragma unroll
                for (int t = 0; t < TT; ++t) a[t] += sc * sx[t * (N / 32) + sb] * (float) dot16(w, xs[t * LP + at], xs[t * LP + at + 1]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[t]);
                if (lane == 0) shgu[t * 2 * R + r] = v;
            }
        }
    }
}
// down: a warp has a row; eight different experts at a time, a quarter of a row of one a lane; each quarter's sum waits in shared memory
// for the token's other experts, then the sum over the lanes as k_moe_down_s makes it
template <int TT, bool SH>
__global__ void __launch_bounds__(256) k_moe_downu16_s(const uint8_t* __restrict__ Dw, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                     const float* __restrict__ h, float* __restrict__ y, const int8_t* __restrict__ shq,
                                                     const __half* __restrict__ shd, const float* __restrict__ shgu, const float* __restrict__ gs, int gstride) {
    __shared__ uint4 hs[TT * 32 * 9];
    __shared__ float sh[TT * 64];
    __shared__ __align__(16) float p[TT * 256];   // the shared expert's input at first, then [warp][slot][quarter]
    __shared__ Uniq<TT> q;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * 512; j += 256) x16_stage<true>(*(const float4*) (h + 4 * j), j >> 3, hs, sh);
    if (SH)
#pragma unroll 1
        for (int t = 0; t < TT; ++t) p[t * 256 + threadIdx.x] = silu(shgu[t * 512 + threadIdx.x]) * shgu[t * 512 + 256 + threadIdx.x];
    const int nu = uniq_make<TT>(sel, q), ns = (nu + 7) / 8;
    float4 x0[SH ? TT : 1], x1[SH ? TT : 1];
    float g[SH ? TT : 1], wk[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wk[t] = wsel[t * 8 + (lane >> 2)];
        if (SH) x0[t] = *(const float4*) (p + t * 256 + 8 * lane), x1[t] = *(const float4*) (p + t * 256 + 8 * lane + 4), g[t] = sigm(gs[t * gstride]);
    }
    __syncthreads();
    float* const pw = p + warp * TT * 32;
    KQ<T_Q8_X> nx;
    auto load = [&](int rg, int s) {
        const int u = s * 8 + (lane >> 2);
        if (u < nu) kq_load<T_Q8_X>(Dw + (size_t) sel[q.ul[u]] * ebytes + (size_t) (rg * 8 + warp) * Q8X_SB, qq, nx);
    };
    int rg = blockIdx.x;
    if (rg < N / 8) load(rg, 0);
#pragma unroll 1
    for (; rg < N / 8; rg += gridDim.x) {
        const int r = rg * 8 + warp;
#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            const KQ<T_Q8_X> c = nx;
            if (s + 1 < ns) load(rg, s + 1);
            else if (rg + (int) gridDim.x < N / 8) load(rg + gridDim.x, 0);
            const int u = s * 8 + (lane >> 2), i = u < nu ? q.ul[u] : 0;
            int t = u < nu ? i >> 3 : TT;
            while (t < TT) {
                const int sl = t * 8 + q.m[i][t];
                pw[sl * 4 + qq] = dot64(c, hs + 9 * (sl * 4 + qq), sh + 2 * (sl * 4 + qq));
                do ++t;
                while (t < TT && q.m[i][t] == 8);
            }
        }
        __syncwarp();
        int2 w2;
        float sc = 0.f;
        if (SH) w2 = __ldg((const int2*) (shq + (size_t) r * 256 + 8 * lane)), sc = __half2float(shd[(size_t) r * 8 + (lane >> 2)]);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float v = warp_sum(wk[t] * pw[t * 32 + lane]);
            if constexpr (SH) {
                const float4 f0 = s8x4((uint32_t) w2.x), f1 = s8x4((uint32_t) w2.y);
                float sv = 0.f;
                sv += f0.x * x0[t].x, sv += f0.y * x0[t].y, sv += f0.z * x0[t].z, sv += f0.w * x0[t].w;
                sv += f1.x * x1[t].x, sv += f1.y * x1[t].y, sv += f1.z * x1[t].z, sv += f1.w * x1[t].w;
                float a = 0.f;
                a += sc * sv;
                a = warp_sum(a);
                if (lane == 0) y[t * N + r] = (0.f + v) + g[t] * 1.f * a;
            } else if (lane == 0) {
                y[t * N + r] = 0.f + v;
            }
        }
    }
}

}  // namespace q4e
#endif

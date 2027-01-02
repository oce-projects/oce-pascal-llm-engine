// q4e_pf8.cuh: the prompt reader's Q8_0 products with activations of 8 or 16 bits (dp4a, dp2a: sm_61 and later, the P40 / GP104, not the
// P100). 23 Dec 2026. A P40 makes as many of either a second as f32 multiply-adds; a dp4a is four products, a dp2a two; the rows staged in
// shared memory are smaller than the f32 ones too. A dense product of 6176 x 2048 over 3,072 tokens on a P40 (bench/mb_pf16.cu):
//   f32 13.0 ms | 16 bits 6.88 ms, off the exact sums by 4e-5 of their size | 8 bits 4.23 ms, off by 1e-2
// The activations become whole numbers with a scale a block of 32 values (its largest / 127 or / 32767), like the weights' own Q8_0; a
// block's 32 products are summed exactly, the blocks in f32. With 16 bits the rounding is finer than that of the f16 rows it starts from
// (3e-4), with 8 bits it is not. Neither gives the f32 path's bits
#pragma once
#include "q4e_pf.cuh"

#if defined(Q4E_TITAN) && !Q4E_F32
namespace q4e {
namespace pf {

template <class I>
struct XI {   // I int8_t or int16_t: [t][K] values, [t][K / 32] scales
    I* q = nullptr;
    float* d = nullptr;
};

// a warp's 32 values v (a lane each) as whole numbers at q (32 of them), their scale at *d
template <class I>
__device__ __forceinline__ void xi_put(float v, int lane, I* q, float* d) {
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    const float sc = m * (sizeof(I) == 1 ? 1.f / 127.f : 1.f / 32767.f);
    q[lane] = (I) (sc > 0.f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) *d = sc;
}
// f16 rows x [T][ldx], K of their values, to whole numbers [T][K]: blocks (K / 256, T)
template <class I>
__global__ void __launch_bounds__(256) k_pf_xi(const __half* __restrict__ x, int ldx, int K, I* __restrict__ q, float* __restrict__ d) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t t = blockIdx.y;
    xi_put(__half2float(x[t * ldx + b * 32 + lane]), lane, q + t * K + b * 32, d + t * (K / 32) + b);
}
// k_pf_xn with the first product's input in whole numbers
template <class I>
__global__ void __launch_bounds__(256) k_pf_xni(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp,
                                                I* __restrict__ q, float* __restrict__ d, float* __restrict__ rs, float eps) {
    const size_t t = blockIdx.y;
    __shared__ float rsq;
    const int s = blockIdx.x / 8;
    if (threadIdx.x == 0) {
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq = rsqrtf(a / N + eps);
        if (blockIdx.x % 8 == 0) rs[t * HC + s] = rsq;
    }
    __syncthreads();
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, i = b * 32 + lane;
    xi_put(res[t * D + i] * rsq * w[i], lane, q + t * D + b * 32, d + t * (D / 32) + b);
}

// k_pf_cxn with the first product's input in whole numbers
template <class I>
__global__ void __launch_bounds__(256) k_pf_cxni(float* __restrict__ res, const float* __restrict__ full, const float* __restrict__ li,
                                                 float* __restrict__ sqp, const float* __restrict__ w, I* __restrict__ xq, float* __restrict__ xd,
                                                 float* __restrict__ rs, float eps) {
    const int s = blockIdx.x, t = blockIdx.y;
    __shared__ float cs[8];
    float r[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int i = s * N + c * 256 + threadIdx.x;
        r[c] = res[(size_t) t * D + i] + full[(size_t) t * N + i % N] * 2.f * sigm(li[t * (LR + HC) + LR + i / N]);
        res[(size_t) t * D + i] = r[c];
        const float q = block_sum(r[c] * r[c]);
        if (threadIdx.x == 0) cs[c] = q, sqp[t * 32 + 8 * s + c] = q;
    }
    __syncthreads();
    float a = 0.f;
    for (int b = 0; b < 8; ++b) a += cs[b];
    const float rsq = rsqrtf(a / N + eps);
    if (threadIdx.x == 0) rs[t * HC + s] = rsq;
#pragma unroll 1
    for (int c = 0; c < 8; ++c) {
        const int b = (s * N + c * 256) / 32 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
        xi_put(r[c] * rsq * w[b * 32 + lane], lane, xq + (size_t) t * D + b * 32, xd + (size_t) t * (D / 32) + b);
    }
}

// ---------------------------------------------------------------- the experts' weights of 3 and 4 bits as whole numbers (23 Dec)
// IQ3_S and IQ4_XS are whole numbers of a byte times a scale a block of 32, as Q8_0 is. Q4_K is d sc q - dmin m: q goes the same way, the
// second part is the block's sum of activations times a second scale. No rounding of the weights
// Q5_K (27 Dec) is Q4_K with a fifth bit. Q6_K, padded or not: d sc (q - 32), a scale every 16 values, so a block has two sums (i8_half)
__host__ __device__ constexpr bool i8_mins(int ty) { return ty == T_Q4_K || ty == T_Q5_K; }   // a second scale, for the sums of the activations
__host__ __device__ constexpr bool i8_half(int ty) { return q6t(ty); }
// 16 values from column k (a multiple of 16) of the superblock at b
template <int TY>
__device__ __forceinline__ uint4 i8_16(const uint8_t* __restrict__ b, int k) {
    const int j = k >> 6, i = (k >> 5) & 1, h = (k >> 4) & 1;
    if constexpr (TY == T_Q4_K) {
        uint4 v = __ldg((const uint4*) (b + 16 + 32 * j + 16 * h));
        const int sh = 4 * i;
        return make_uint4((v.x >> sh) & 0x0F0F0F0Fu, (v.y >> sh) & 0x0F0F0F0Fu, (v.z >> sh) & 0x0F0F0F0Fu, (v.w >> sh) & 0x0F0F0F0Fu);
    } else if constexpr (TY == T_Q5_K) {
        const uint4 v = __ldg((const uint4*) (b + 48 + 32 * j + 16 * h)), t = __ldg((const uint4*) (b + 16 + 16 * h));   // t: the fifth bits
        const int sh = 4 * i, sb = 2 * j + i;
        auto f = [&](uint32_t lo, uint32_t hi) { return ((lo >> sh) & 0x0F0F0F0Fu) | (((hi >> sb) & 0x01010101u) << 4); };
        return make_uint4(f(v.x, t.x), f(v.y, t.y), f(v.z, t.z), f(v.w, t.w));
    } else if constexpr (q6t(TY)) {
        const int n = j >> 1, sh = 4 * (j & 1), sb = sh + 2 * i;
        const uint4 v = __ldg((const uint4*) (b + 64 * n + 32 * i + 16 * h)), t = __ldg((const uint4*) (b + 128 + 32 * n + 16 * h));   // t: the two high bits
        auto f = [&](uint32_t lo, uint32_t hi) {   // q - 32 in every byte: 0x80 keeps the borrow inside it
            const uint32_t q = ((lo >> sh) & 0x0F0F0F0Fu) | (((hi >> sb) & 0x03030303u) << 4);
            return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        };
        return make_uint4(f(v.x, t.x), f(v.y, t.y), f(v.z, t.z), f(v.w, t.w));
    } else if constexpr (TY == T_IQ4_XS) {
        const uint2 a = __ldg((const uint2*) (b + 8 + 32 * j + 16 * i)), c = __ldg((const uint2*) (b + 16 + 32 * j + 16 * i));
        uint32_t lo[4], hi[4];
        iq4_lut8(a.x, lo[0], hi[0]), iq4_lut8(a.y, lo[1], hi[1]), iq4_lut8(c.x, lo[2], hi[2]), iq4_lut8(c.y, lo[3], hi[3]);
        return h ? make_uint4(hi[0], hi[1], hi[2], hi[3]) : make_uint4(lo[0], lo[1], lo[2], lo[3]);
    } else {
        static_assert(TY == T_IQ3_S, "i8_16: a type of experts");
        const uint32_t w = __ldg((const uint32_t*) (b + IQ3S_QS + 16 * j) + 2 * i + h);
        const uint32_t sg = __ldg((const unsigned short*) (b + IQ3S_SG + 8 * j + 4 * i) + h);
        const uint32_t qh = (uint32_t) __ldg(b + IQ3S_QH + 2 * j + i) >> (4 * h);   // bit n: the ninth bit of the grid's row n here
        const uint32_t g0 = iq3_grid((w & 0xFFu) | ((qh << 8) & 256u)), g1 = iq3_grid(((w >> 8) & 0xFFu) | ((qh << 7) & 256u));
        const uint32_t g2 = iq3_grid(((w >> 16) & 0xFFu) | ((qh << 6) & 256u)), g3 = iq3_grid((w >> 24) | ((qh << 5) & 256u));
        return make_uint4(iq3_signed(g0, sg), iq3_signed(g1, sg >> 4), iq3_signed(g2, sg >> 8), iq3_signed(g3, sg >> 12));
    }
}
// the 16 bytes that hold a superblock's scales, and the scales of its blocks jj .. jj + 3 (jj 0 or 4): value = a q + o
template <int TY>
__device__ __forceinline__ uint4 i8_head(const uint8_t* __restrict__ b) {
    if constexpr (i8_mins(TY)) return __ldg((const uint4*) b);
    else if constexpr (q6t(TY)) return __ldg((const uint4*) (b + 192));   // the 16 scales; d is elsewhere (P::dq)
    else if constexpr (TY == T_IQ4_XS) {
        const uint2 c = __ldg((const uint2*) b);
        return make_uint4(c.x, c.y, 0u, 0u);
    } else return __ldg((const uint4*) (b + IQ3S_QH));
}
template <int TY>
__device__ __forceinline__ void i8_scales(const uint4& r, int jj, float4& a, float4& o) {
    __half_raw dr;
    dr.x = (unsigned short) ((TY == T_IQ3_S ? r.w : r.x) & 0xFFFFu);
    const float d = __half2float(__half(dr));
    float v[4];
    if constexpr (i8_mins(TY)) {
        __half_raw mr;
        mr.x = (unsigned short) (r.x >> 16);
        const float dm = __half2float(__half(mr));
        float u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int sc, m;
            kq_scale_min(r, jj + i, sc, m);
            v[i] = d * (float) sc, u[i] = -dm * (float) m;
        }
        o = make_float4(u[0], u[1], u[2], u[3]);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = jj + i;
            if constexpr (TY == T_IQ4_XS) v[i] = d * (float) ((int) (((r.y >> (4 * b)) & 0xFu) | (((r.x >> (16 + 2 * b)) & 3u) << 4)) - 32);
            else v[i] = d * (float) (1 + 2 * (int) ((r.z >> (4 * b)) & 0xFu));
        }
    }
    a = make_float4(v[0], v[1], v[2], v[3]);
}

// Q6_K's scales of the 8 half blocks from jj on (jj 0 or 4): value = a q
__device__ __forceinline__ void i8_scales16(const uint4& r, float d, int jj, float4& a0, float4& a1) {
    const uint32_t lo = jj ? r.z : r.x, hi = jj ? r.w : r.y;
    auto f = [&](uint32_t w) {
        return make_float4(d * (float) (int8_t) (w & 0xFFu), d * (float) (int8_t) ((w >> 8) & 0xFFu), d * (float) (int8_t) ((w >> 16) & 0xFFu), d * (float) (int8_t) (w >> 24));
    };
    a0 = f(lo), a1 = f(hi);
}

// ---------------------------------------------------------------- the products
// NT threads: RG row groups of RL rows (BM = RG RL weight rows) x NT / RG token groups of TL tokens. A step stages 128 columns as
// bytes and their scales. A lane sums a block's 32 products exactly, 8 dp4a from the bits of 1.5 x 2^23: read as a float the sum
// needs one subtraction instead of a conversion (a quarter-rate instruction), then the two scales. The lanes of a quarter warp
// read 8 different columns of a row group, so different banks
template <class P, int NT, int RG, int RL, int TL, int BPS>
__global__ void __launch_bounds__(NT, BPS) k_gemm8(const P p) {
    constexpr int KB = 4, BM = RG * RL, BT = NT / RG * TL, WPT = BM * KB * 2 / NT, XPT = BT * KB * 2 / NT;
    static_assert(NT % RG == 0 && BM * KB * 2 % NT == 0 && BT * KB * 2 % NT == 0 && NT >= BM && NT >= BT && RG >= 8, "k_gemm8: tile shape");
    constexpr int TY = P::TY;                                          // 0: the weights are bytes already
    constexpr bool OFF = i8_mins(TY), HALF = i8_half(TY);              // HALF: a scale every 16 values, two sums a block
    __shared__ uint4 sw[BM][2 * KB], sx[BT][2 * KB];
    __shared__ float4 swd[HALF ? 2 * BM : BM], sxd[BT], swo[OFF ? BM : 1], sxo[OFF ? BT : 1];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    const bool idle = ti * TL >= c.nt;   // no token in this group: whole warps leave the products out
    uint4 wv[WPT], xv[XPT];
    uint2 wd = make_uint2(0u, 0u);
    uint4 wh = make_uint4(0u, 0u, 0u, 0u);
    unsigned short wq6 = 0;   // Q6_K's d
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + j * NT;
            if constexpr (TY == 0) wv[j] = __ldg(p.template wq<RL>(c, u / (2 * KB), k0) + u % (2 * KB));
            else wv[j] = i8_16<TY>(p.template row<RL>(c, u / (2 * KB), k0), (k0 & 255) + 16 * (u % (2 * KB)));
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int u = tid + j * NT, tl = u / (2 * KB);
            if (tl < c.nt) xv[j] = __ldg((const uint4*) (p.x.q + p.xrow(c, tl) * p.ldx() + p.x0(c) + k0) + u % (2 * KB));
        }
        if (tid < BM) {
            if constexpr (TY == 0) wd = __ldg(p.template wd<RL>(c, tid, k0));
            else wh = i8_head<TY>(p.template row<RL>(c, tid, k0));
            if constexpr (HALF) wq6 = __ldg((const unsigned short*) p.template dq<RL>(c, tid, k0));
        }
        if (tid < BT && tid < c.nt) xs = __ldg((const float4*) (p.x.d + p.xrow(c, tid) * (p.ldx() / 32) + (p.x0(c) + k0) / 32));
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
#pragma unroll
    for (int j = 0; j < XPT; ++j) xv[j] = make_uint4(0u, 0u, 0u, 0u);
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += 32 * KB) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) sw[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = wv[j];
#pragma unroll
        for (int j = 0; j < XPT; ++j) sx[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = xv[j];
        if (tid < BM) {
            if constexpr (TY == 0) {
                const float2 a = __half22float2(u2h(wd.x)), b = __half22float2(u2h(wd.y));
                swd[tid] = make_float4(a.x, a.y, b.x, b.y);
            } else if constexpr (HALF) {
                __half_raw dr;
                dr.x = wq6;
                i8_scales16(wh, __half2float(__half(dr)), (k0 >> 5) & 7, swd[2 * tid], swd[2 * tid + 1]);
            } else {
                float4 a, o;
                i8_scales<TY>(wh, (k0 >> 5) & 7, a, o);
                swd[tid] = a;
                if constexpr (OFF) swo[tid] = o;
            }
        }
        if (tid < BT) sxd[tid] = xs;
        if constexpr (OFF) {   // a block's sum: its two halves are a lane's and its neighbour's
#pragma unroll
            for (int j = 0; j < XPT; ++j) {
                const int u = tid + j * NT, one = 0x01010101;
                const int h = __dp4a((int) xv[j].w, one, __dp4a((int) xv[j].z, one, __dp4a((int) xv[j].y, one, __dp4a((int) xv[j].x, one, 0))));
                const int q = h + __shfl_xor_sync(0xFFFFFFFFu, h, 1);
                if (!(tid & 1)) ((float*) &sxo[u / (2 * KB)])[(u % (2 * KB)) >> 1] = (float) q;
            }
        }
        if (k0 + 32 * KB < p.K) fetch(k0 + 32 * KB);
        __syncthreads();
        if (idle) continue;
#pragma unroll 1
        for (int st = 0; st < KB; ++st) {
            const int b = ((tid >> 1) + st) & (KB - 1);
            int a[TL][RL];
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) a[i][r] = 0x4B400000;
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
                                  __dp4a((int) w[r].y, (int) x[i].y, __dp4a((int) w[r].x, (int) x[i].x, a[i][r]))));
                if constexpr (HALF) {   // this half's sum with its own scale
                    float dh[RL];
#pragma unroll
                    for (int r = 0; r < RL; ++r) dh[r] = ((const float*) &swd[2 * (ni * RL + r)])[cu];
#pragma unroll
                    for (int i = 0; i < TL; ++i) {
                        const float dx = ((const float*) &sxd[ti * TL + i])[b];
#pragma unroll
                        for (int r = 0; r < RL; ++r) s[i][r] = fmaf((__int_as_float(a[i][r]) - 12582912.f) * dx, dh[r], s[i][r]), a[i][r] = 0x4B400000;
                    }
                }
            }
            if constexpr (!HALF) {
            float dw[RL], ow[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b];
            if constexpr (OFF)
#pragma unroll
                for (int r = 0; r < RL; ++r) ow[r] = ((const float*) &swo[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b];
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf((__int_as_float(a[i][r]) - 12582912.f) * dx, dw[r], s[i][r]);
                if constexpr (OFF) {
                    const float xo = ((const float*) &sxo[ti * TL + i])[b] * dx;
#pragma unroll
                    for (int r = 0; r < RL; ++r) s[i][r] = fmaf(xo, ow[r], s[i][r]);
                }
            }
            }
        }
    }
    if (!idle || P::WHOLE) p.epi(c, ti * TL, ni * RL, s);
}

// d = c + a.h[0] b.b[s] + a.h[1] b.b[s + 1], s = 0 (lo) or 2 (hi)
__device__ __forceinline__ int dp2lo(uint32_t x, uint32_t w, int c) {
    int r;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(w), "r"(c));
    return r;
}
__device__ __forceinline__ int dp2hi(uint32_t x, uint32_t w, int c) {
    int r;
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(w), "r"(c));
    return r;
}
// k_gemm8 with 16-bit rows, two blocks an SM (three do not leave the registers: it spills). A staged row holds its
// even uint4 first, then the odd ones: the 8 lanes of a token group, which read 8 columns 32 bytes apart, find them in 8 different banks
template <class P, int NT, int RG, int RL, int TL, int BPS>
__global__ void __launch_bounds__(NT, BPS) k_gemm16(const P p) {
    constexpr int KB = 4, BM = RG * RL, BT = NT / RG * TL, WPT = BM * KB * 2 / NT, XPT = BT * KB * 4 / NT;
    static_assert(NT % RG == 0 && BM * KB * 2 % NT == 0 && BT * KB * 4 % NT == 0 && NT >= BM && NT >= BT && RG >= 8, "k_gemm16: tile shape");
    __shared__ uint4 sw[BM][2 * KB], sx[BT][4 * KB];
    __shared__ float4 swd[BM], sxd[BT];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    const bool idle = ti * TL >= c.nt;
    uint4 wv[WPT], xv[XPT];
    uint2 wd = make_uint2(0u, 0u);
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + j * NT;
            wv[j] = __ldg(p.template wq<RL>(c, u / (2 * KB), k0) + u % (2 * KB));
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int u = tid + j * NT, tl = u / (4 * KB);
            if (tl < c.nt) xv[j] = __ldg((const uint4*) (p.x.q + p.xrow(c, tl) * p.ldx() + p.x0(c) + k0) + u % (4 * KB));
        }
        if (tid < BM) wd = __ldg(p.template wd<RL>(c, tid, k0));
        if (tid < BT && tid < c.nt) xs = __ldg((const float4*) (p.x.d + p.xrow(c, tid) * (p.ldx() / 32) + (p.x0(c) + k0) / 32));
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
#pragma unroll
    for (int j = 0; j < XPT; ++j) xv[j] = make_uint4(0u, 0u, 0u, 0u);
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += 32 * KB) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) sw[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = wv[j];
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int u = tid + j * NT, v = u % (4 * KB);
            sx[u / (4 * KB)][(v & 1) * 2 * KB + (v >> 1)] = xv[j];
        }
        if (tid < BM) {
            const float2 a = __half22float2(u2h(wd.x)), b = __half22float2(u2h(wd.y));
            swd[tid] = make_float4(a.x, a.y, b.x, b.y);
        }
        if (tid < BT) sxd[tid] = xs;
        if (k0 + 32 * KB < p.K) fetch(k0 + 32 * KB);
        __syncthreads();
        if (idle) continue;
#pragma unroll 1
        for (int st = 0; st < KB; ++st) {
            const int b = ((tid >> 1) + st) & (KB - 1);
            int a[TL][RL];
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) a[i][r] = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cu = 2 * b + ((tid ^ j) & 1);
                uint4 w[RL];
#pragma unroll
                for (int r = 0; r < RL; ++r) w[r] = sw[ni * RL + r][cu];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < TL; ++i) {
                        const uint4 x = sx[ti * TL + i][h * 2 * KB + cu];
#pragma unroll
                        for (int r = 0; r < RL; ++r) a[i][r] = dp2lo(x.x, h ? w[r].z : w[r].x, a[i][r]);
#pragma unroll
                        for (int r = 0; r < RL; ++r) a[i][r] = dp2hi(x.y, h ? w[r].z : w[r].x, a[i][r]);
#pragma unroll
                        for (int r = 0; r < RL; ++r) a[i][r] = dp2lo(x.z, h ? w[r].w : w[r].y, a[i][r]);
#pragma unroll
                        for (int r = 0; r < RL; ++r) a[i][r] = dp2hi(x.w, h ? w[r].w : w[r].y, a[i][r]);
                    }
            }
            float dw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b];
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf((float) a[i][r] * dx, dw[r], s[i][r]);
            }
        }
    }
    if (!idle || P::WHOLE) p.epi(c, ti * TL, ni * RL, s);
}
// the experts' products in tiles of 64 rows x mb slots (64, or 32: where an expert gets few tokens of a chunk)
template <class P>
void run_moe8(const P& p, int mb, dim3 g, cudaStream_t st) {
    if (mb == 32) k_gemm8<P, 64, 16, 4, 8, 6><<<g, 64, 0, st>>>(p);
    else k_gemm8<P, 128, 16, 4, 8, 3><<<g, 128, 0, st>>>(p);
}
// f(the type of the K-quants' or 3- and 4-bit weights as a constant); false: a type that has no product here
template <class F>
bool kq8_dispatch(int ty, F&& f) {
    if (ty == T_IQ3_S) f(std::integral_constant<int, T_IQ3_S>{});
    else if (ty == T_IQ4_XS) f(std::integral_constant<int, T_IQ4_XS>{});
    else if (ty == T_Q4_K) f(std::integral_constant<int, T_Q4_K>{});
    else if (ty == T_Q5_K) f(std::integral_constant<int, T_Q5_K>{});
    else if (ty == T_Q6_K) f(std::integral_constant<int, T_Q6_K>{});
    else if (ty == T_Q6_KX) f(std::integral_constant<int, T_Q6_KX>{});
    else return false;
    return true;
}
// p's product in tiles of 64 rows x 64 tokens: grid (rows / 64, tokens / 64, ...) of blocks
template <class P>
void run_int(const P& p, dim3 g, cudaStream_t st) {
    if constexpr (sizeof(*p.x.q) == 1) k_gemm8<P, 128, 16, 4, 8, 3><<<g, 128, 0, st>>>(p);
    else k_gemm16<P, 128, 16, 4, 8, 2><<<g, 128, 0, st>>>(p);
}

// Dense8's product; X: this call's K splits rows in whole numbers
template <class I>
struct Dense8I {
    static constexpr bool WHOLE = false;
    static constexpr int TY = 0;
    const int8_t* q;
    const __half* d;
    int M, K, ldw, splits;
    XI<I> x;
    int T;
    float* Y;
    int ldy;
    size_t ysplit;
    float scale;
    int acc;
    const float* gs;
    int gstride;
    struct Tile {
        int r0, t0, nt, z;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * BM, c.t0 = blockIdx.y * BT, c.nt = min(BT, T - c.t0), c.z = blockIdx.z;
        return c.nt > 0;
    }
    __device__ int ldx() const { return K * splits; }
    __device__ int x0(const Tile& c) const { return c.z * K; }
    __device__ size_t xrow(const Tile& c, int tl) const { return c.t0 + tl; }
    template <int RL>
    __device__ const uint4* wq(const Tile& c, int lr, int k0) const { return (const uint4*) (q + (size_t) min(c.r0 + lr, M - 1) * ldw + c.z * K + k0); }
    template <int RL>
    __device__ const uint2* wd(const Tile& c, int lr, int k0) const { return (const uint2*) (d + (size_t) min(c.r0 + lr, M - 1) * (ldw / 32) + (c.z * K + k0) / 32); }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int t = c.t0 + tl0 + i;
            const float g = (gs ? sigm(gs[(size_t) t * gstride]) : 1.f) * scale;
            float* y = Y + (size_t) c.z * ysplit + (size_t) t * ldy + c.r0 + lr0;
#pragma unroll
            for (int r = 0; r < RL; ++r)
                if (c.r0 + lr0 + r < M) y[r] = (acc ? y[r] : 0.f) + g * s[i][r];
        }
    }
};
// HcUp's product and mix (4 rows of a lane: one column's 4 streams)
template <class I>
struct HcUpI {
    static constexpr bool WHOLE = false;
    static constexpr int TY = 0;
    const int8_t* q;
    const __half* d;
    XI<I> x;
    int T, K;
    const float *res, *rs, *w;
    float* mixed;
    __half* mixed_h;
    struct Tile {
        int r0, t0, nt;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * BM, c.t0 = blockIdx.y * BT, c.nt = min(BT, T - c.t0);
        return c.nt > 0;
    }
    __device__ int ldx() const { return LR; }
    __device__ int x0(const Tile&) const { return 0; }
    __device__ size_t xrow(const Tile& c, int tl) const { return c.t0 + tl; }
    template <int RL>
    __device__ const uint4* wq(const Tile& c, int lr, int k0) const { return (const uint4*) (q + (size_t) ((lr & 3) * N + ((c.r0 + lr) >> 2)) * LR + k0); }
    template <int RL>
    __device__ const uint2* wd(const Tile& c, int lr, int k0) const { return (const uint2*) (d + (size_t) ((lr & 3) * N + ((c.r0 + lr) >> 2)) * (LR / 32) + k0 / 32); }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
        static_assert(RL % 4 == 0, "HcUpI: whole columns a lane");
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int t = c.t0 + tl0 + i;
#pragma unroll
            for (int j = 0; j < RL / 4; ++j) {
                const int col = (c.r0 + lr0) / 4 + j;
                float m = 0.f;
#pragma unroll
                for (int s4 = 0; s4 < HC; ++s4) {
                    const int r = s4 * N + col;
                    m += res[(size_t) t * D + r] * rs[t * HC + s4] * w[r] * sigm(s[i][4 * j + s4]);
                }
                m *= 1.f / HC;
                mixed[(size_t) t * N + col] = m;
                mixed_h[(size_t) t * N + col] = __float2half_rn(m);
            }
        }
    }
};
// the experts' gate and up (a lane: RL / 2 rows of each) and down. TW: T_Q8_X (superblocks of 8 scales and 256 values), or with 8-bit
// activations T_IQ3_S, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K, T_Q6_KX
template <class I, int TW = T_Q8_X>
struct MoeGUI {
    static constexpr int TY = TW == T_Q8_X ? 0 : TW;
    static constexpr bool WHOLE = true;   // epi has shuffles: the idle lanes come too
    const uint8_t *G, *U;
    size_t rb, eb;
    MoeTiles mt;
    XI<I> x;   // [t][N]
    int K;
    XI<I> h;   // [slot][FFH]: down's activations at once, a tile's 32 rows of h being a block of them
    float hscale;
    struct Tile {
        int r0, t0, nt, e;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        if ((int) blockIdx.x >= *mt.ntiles) return false;
        const int4 tl = mt.tiles[blockIdx.x];
        c.e = tl.x, c.t0 = tl.y, c.nt = tl.z, c.r0 = blockIdx.y * (BM / 2);
        return true;
    }
    __device__ int ldx() const { return N; }
    __device__ int x0(const Tile&) const { return 0; }
    __device__ size_t xrow(const Tile& c, int tl) const { return mt.list[c.t0 + tl] / TOPK; }
    template <int RL>
    __device__ const uint8_t* row(const Tile& c, int lr, int k0) const {
        constexpr int H = RL / 2;
        return (lr % RL >= H ? U : G) + (size_t) c.e * eb + (size_t) (c.r0 + lr / RL * H + lr % H) * rb + (size_t) (k0 >> 8) * KSB<TW>::B;
    }
    template <int RL>
    __device__ const uint8_t* dq(const Tile& c, int lr, int k0) const {   // Q6_K's d
        const uint8_t* b = row<RL>(c, lr, k0);
        return TW == T_Q6_KX ? q6x_dgu(b, k0 >> 8) : b + 208;
    }
    template <int RL>
    __device__ const uint4* wq(const Tile& c, int lr, int k0) const { return (const uint4*) (row<RL>(c, lr, k0) + Q8X_Q + (k0 & 255)); }
    template <int RL>
    __device__ const uint2* wd(const Tile& c, int lr, int k0) const { return (const uint2*) (row<RL>(c, lr, k0) + (k0 & 255) / 16); }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
        constexpr int H = RL / 2, LN = 32 / H;   // LN lanes hold a token's 32 rows
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            float v[H], m = 0.f;
#pragma unroll
            for (int r = 0; r < H; ++r) v[r] = silu(s[i][r]) * s[i][H + r] * hscale, m = fmaxf(m, fabsf(v[r]));
#pragma unroll
            for (int x = LN / 2; x; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
            if (tl0 + i < c.nt) {
                const size_t slot = mt.list[c.t0 + tl0 + i];
                const float sc = m * (sizeof(I) == 1 ? 1.f / 127.f : 1.f / 32767.f);
                I* hr = h.q + slot * FFH + c.r0 + lr0 / 2;
#pragma unroll
                for (int r = 0; r < H; ++r) hr[r] = (I) (sc > 0.f ? __float2int_rn(v[r] / sc) : 0);
                if (threadIdx.x % LN == 0) h.d[slot * (FFH / 32) + c.r0 / 32] = sc;
            }
        }
    }
};
template <class I, int TW = T_Q8_X>
struct MoeDownI {
    static constexpr bool WHOLE = false;
    static constexpr int TY = TW == T_Q8_X ? 0 : TW;
    const uint8_t* W;
    size_t rb, eb;
    MoeTiles mt;
    XI<I> x;   // [slot][FFH]
    const float* wsel;
    __half* y;   // [slot][N]: f16, half the bytes to write here and to read in k_pf_moe_sum
    float inv;
    int K;
    struct Tile {
        int r0, t0, nt, e;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        if ((int) blockIdx.x >= *mt.ntiles) return false;
        const int4 tl = mt.tiles[blockIdx.x];
        c.e = tl.x, c.t0 = tl.y, c.nt = tl.z, c.r0 = blockIdx.y * BM;
        return true;
    }
    __device__ int ldx() const { return FFH; }
    __device__ int x0(const Tile&) const { return 0; }
    __device__ size_t xrow(const Tile& c, int tl) const { return mt.list[c.t0 + tl]; }
    template <int RL>
    __device__ const uint8_t* row(const Tile& c, int lr, int) const { return W + (size_t) c.e * eb + (size_t) (c.r0 + lr) * rb; }   // (FFH: one superblock)
    template <int RL>
    __device__ const uint8_t* dq(const Tile& c, int lr, int) const {   // Q6_K's d
        return TW == T_Q6_KX ? q6x_ddn(W + (size_t) c.e * eb, c.r0 + lr) : row<RL>(c, lr, 0) + 208;
    }
    template <int RL>
    __device__ const uint4* wq(const Tile& c, int lr, int k0) const { return (const uint4*) (W + (size_t) c.e * eb + (size_t) (c.r0 + lr) * rb + Q8X_Q + k0); }
    template <int RL>
    __device__ const uint2* wd(const Tile& c, int lr, int k0) const { return (const uint2*) (W + (size_t) c.e * eb + (size_t) (c.r0 + lr) * rb + k0 / 16); }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            const int slot = mt.list[c.t0 + tl0 + i];
            const float g = wsel[slot] * inv;
            __half* yr = y + (size_t) slot * N + c.r0 + lr0;
#pragma unroll
            for (int r = 0; r < RL; ++r) yr[r] = __float2half_rn(g * s[i][r]);
        }
    }
};

}  // namespace pf
}  // namespace q4e
#endif

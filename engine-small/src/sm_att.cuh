// sm_att.cuh: attention over keys and values kept in whole numbers of 8 bits: what the Qwen3.5 family (qw_kern.cuh), MiniCPM5 (mc_kern.cuh) and Nanbeige4.3 (nb_kern.cuh) share. The model's file
// gives the shape (QH heads in KVG groups of HPG, VD numbers each), and gate_row(h): where the gates of a head are in a row of the joined product (below 0: it has none)
#pragma once
#include "sm_kern.cuh"

namespace sm {
// a page of keys and values, for each group of heads: K [tile of 32 keys][piece of 16 numbers][key][16], with a scale every 32 numbers of a key [key][VD / 32]; V [tile of
// 32 keys][number][key], with a scale a key: as the sums over the keys want them. A little more than half of what 16-bit floats take
__device__ __forceinline__ float half8(float m, __half& h) { return h = __float2half_ru(m * (1.f / 127.f)), __half2float(h); }   // a scale of 16 bits, never too small
__device__ __forceinline__ float most(float v) {   // the greatest over a warp
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// the greatest of W numbers a lane over a warp, for 16 of them 16 exchanges instead of 80: lane l has the one of m[l / (32 / W)]
template <int W, int O>
struct Most {
    static __device__ __forceinline__ void run(float* v, int lane) {
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < W / 2; ++i) {
            const float a = v[i], b = v[i + W / 2];
            v[i] = fmaxf(up ? b : a, __shfl_xor_sync(0xffffffffu, up ? a : b, O));
        }
        Most<W / 2, O / 2>::run(v, lane);
    }
};
template <int O>
struct Most<1, O> {
    static __device__ __forceinline__ void run(float* v, int) {   // one number left: the exchanges that are still to do (for 16 numbers one, for 8 two)
#pragma unroll
        for (int o = O; o; o >>= 1) v[0] = fmaxf(v[0], __shfl_xor_sync(0xffffffffu, v[0], o));
    }
};
// Sixteen products of bytes added to a, whose bits are those of 1.5 x 2^23 plus a whole number: up to 32 of them stay exact
__device__ __forceinline__ int dot16(const uint4 w, const uint4 x, int a) {
    return __dp4a((int) w.w, (int) x.w, __dp4a((int) w.z, (int) x.z, __dp4a((int) w.y, (int) x.y, __dp4a((int) w.x, (int) x.x, a))));
}
constexpr int ZERO8 = 0x4B400000;   // 1.5 x 2^23 = 12582912
// reading: a block has 8 TL queries (the heads of a group, of 8 TL / HPG tokens) and goes over a chat's keys 64 at a time, 128 of their numbers and
// then the next: scores; weights in whole numbers up to 127, a tile of 32 keys a scale; the values' sum, kept in the threads, made smaller when a better key comes. The scores never leave the
// block. pg: the chat's pages; n tokens from position pos; p the joined product: the sums go out times its gates, o [n][QH][VD]. Grid (n HPG / (8 TL) up, KVG)
template <int TL>
__global__ void __launch_bounds__(128, 3) k_gq_read(const int8_t* __restrict__ Q, const float* __restrict__ Qd, const __half* __restrict__ pool, const int* __restrict__ pg, int n, int pos,
                                                    const float* __restrict__ p, float* __restrict__ o) {
    constexpr int TQ = 8 * TL, TOK = TQ / HPG, RL = 4, HV = VD / 128, DH = 128 / 16, XQ = (TQ * (VD / 16) + 127) / 128;   // HV: halves; DH: numbers a thread adds up, a half
    constexpr float NO = -1e30f;
    __shared__ uint4 qs[TQ][VD / 16], ws[512], es[TQ][4];
    __shared__ float4 qd[TQ][HV], kd[64];
    __shared__ float2 ed[TQ];
    __shared__ float sv[64];
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4, g = blockIdx.y, t0 = blockIdx.x * TOK, last = pos + min(t0 + TOK, n) - 1;
    auto at_q = [&](int r) { return (size_t) min(t0 + r / HPG, n - 1) * QH + g * HPG + r % HPG; };
#pragma unroll
    for (int j = 0; j < XQ; ++j) { const int u = tid + 128 * j, r = u / (VD / 16), c = u % (VD / 16); if (TQ * (VD / 16) % 128 == 0 || r < TQ) qs[r][c] = __ldg((const uint4*) (Q + at_q(r) * VD) + c); }
    if (tid < TQ * HV) qd[tid / HV][tid % HV] = __ldg((const float4*) (Qd + at_q(tid / HV) * (VD / 32)) + tid % HV);
    uint4 b4[4];
    float4 kdn = make_float4(0.f, 0.f, 0.f, 0.f);
    auto place = [&](int k0) { return (const int8_t*) (pool + (size_t) __ldg(pg + k0 / PG) * PAGE) + (size_t) g * GBY; };
    auto keys = [&](int k0, int half) {   // half of 64 keys' numbers
        const int8_t* P = place(k0);
        const int kk = k0 % PG;
        const uint4* u = (const uint4*) P + ((size_t) (kk / 32) * (VD / 16) + half * 8) * 32 + tid;
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = __ldg(u + (j & 1) * 128 + (j >> 1) * (VD / 16) * 32);
        if (tid < 64) {
            const uint2 h = __ldg((const uint2*) (P + OKS) + (size_t) (kk + tid) * HV + half);
            const float2 c = __half22float2(*(const __half2*) &h.x), d = __half22float2(*(const __half2*) &h.y);
            kdn = make_float4(c.x, c.y, d.x, d.y);
        } else if (half == 0) kdn.x = k0 + tid - 64 <= last ? h16((const uint16_t*) (P + OVS) + kk + tid - 64) : 0.f;   // a page may hold another chat's old keys
    };
    auto values = [&](int k0, int half) {
        const uint4* u = (const uint4*) (place(k0) + OV) + ((size_t) (k0 % PG / 32) * VD + half * 128) * 2 + tid;
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = __ldg(u + (j & 1) * 128 + (j >> 1) * VD * 2);
    };
    float O[TL][HV * DH], M[TL], Z[TL];
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        M[i] = NO, Z[i] = 0.f;
#pragma unroll
        for (int d = 0; d < HV * DH; ++d) O[i][d] = 0.f;
    }
    keys(0, 0);
#pragma unroll 1
    for (int k0 = 0; k0 <= last; k0 += 64) {
        float s[TL][RL];
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
#pragma unroll
        for (int half = 0; half < HV; ++half) {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int c = (tid >> 5) + (j & 1) * 4, k = (tid & 31) + (j >> 1) * 32; ws[k * 8 + c] = b4[j]; }   // [key][8]
            if (tid < 64) kd[tid] = kdn; else if (half == 0) sv[tid - 64] = kdn.x;
            if (half + 1 < HV) keys(k0, half + 1); else values(k0, 0);
            __syncthreads();
#pragma unroll
            for (int st = 0; st < 4; ++st) {   // as in oss::k_gemm8
                const int b = ((tid >> 1) + st) & 3;
                int a[TL][RL];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int cu = 2 * b + ((tid ^ j) & 1);
                    uint4 w[RL], x[TL];
#pragma unroll
                    for (int r = 0; r < RL; ++r) w[r] = ws[(ni * RL + r) * 8 + cu];
#pragma unroll
                    for (int i = 0; i < TL; ++i) x[i] = qs[ti * TL + i][half * 8 + cu];
#pragma unroll
                    for (int i = 0; i < TL; ++i)
#pragma unroll
                        for (int r = 0; r < RL; ++r) a[i][r] = dot16(w[r], x[i], j ? a[i][r] : ZERO8);
                }
                float dw[RL];
#pragma unroll
                for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &kd[ni * RL + r])[b];
#pragma unroll
                for (int i = 0; i < TL; ++i) {
                    const float dx = ((const float*) &qd[ti * TL + i][half])[b], off = dx * -12582912.f;
#pragma unroll
                    for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], s[i][r]);
                }
            }
        }
        if (k0 + 63 > pos + t0)   // the keys a token does not see: those after its own
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = k0 + ni * RL + r > pos + t0 + (ti * TL + i) / HPG ? NO : s[i][r];
        float vm = 0.f, up[RL], dn_[RL];   // the scales of the values against the greatest of a tile of 32 keys
#pragma unroll
        for (int r = 0; r < RL; ++r) up[r] = sv[ni * RL + r], vm = fmaxf(vm, up[r]);
#pragma unroll
        for (int k = 4; k; k >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, k));
#pragma unroll
        for (int r = 0; r < RL; ++r) dn_[r] = up[r] > 0.f ? vm / up[r] : 0.f, up[r] = vm > 0.f ? up[r] / vm * 127.f : 0.f;
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            float mb = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
            for (int k = 4; k; k >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, k));
            const float m = fmaxf(M[i], fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8))), c = __expf(mb - m) * (1.f / 127.f);
            if (m != M[i]) {
                const float f = __expf(M[i] - m);
                Z[i] *= f, M[i] = m;
#pragma unroll
                for (int d = 0; d < HV * DH; ++d) O[i][d] *= f;
            }
            uint32_t e = 0u;
            float z = 0.f;
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const float f = fmaf(__expf(s[i][r] - mb), up[r], 12582912.f);
                e |= (uint32_t) (__float_as_int(f) - ZERO8) << 8 * r, z = fmaf(f - 12582912.f, dn_[r], z);
            }
#pragma unroll
            for (int k = 4; k; k >>= 1) z += __shfl_xor_sync(0xffffffffu, z, k);
            z *= c;
            Z[i] += z + __shfl_xor_sync(0xffffffffu, z, 8);
            ((uint32_t*) &es[ti * TL + i][ni >> 2])[ni & 3] = e;
            if ((ni & 7) == 0) ((float*) &ed[ti * TL + i])[ni >> 3] = __uint_as_float((__float_as_uint(c * vm) + 2u) & ~3u);
        }
#pragma unroll
        for (int half = 0; half < HV; ++half) {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) ws[((tid >> 1) + (j & 1) * 64) * 4 + (j >> 1) * 2 + (tid & 1)] = b4[j];   // [number][4]
            if (half + 1 < HV) values(k0, half + 1); else if (k0 + 64 <= last) keys(k0 + 64, 0);
            __syncthreads();
#pragma unroll
            for (int d = 0; d < DH; d += RL)
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    const int b = ((tid >> 1) + st) & 1;
                    int a[TL][RL];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int cu = 2 * b + ((tid ^ j) & 1);
                        uint4 w[RL], x[TL];
#pragma unroll
                        for (int r = 0; r < RL; ++r) w[r] = ws[(ni + 16 * (d + r)) * 4 + cu];
#pragma unroll
                        for (int i = 0; i < TL; ++i) x[i] = es[ti * TL + i][cu];
#pragma unroll
                        for (int i = 0; i < TL; ++i)
#pragma unroll
                            for (int r = 0; r < RL; ++r) a[i][r] = dot16(w[r], x[i], j ? a[i][r] : ZERO8);
                    }
#pragma unroll
                    for (int i = 0; i < TL; ++i) {
                        const float dx = ((const float*) &ed[ti * TL + i])[b], off = dx * -12582912.f;
#pragma unroll
                        for (int r = 0; r < RL; ++r) O[i][half * DH + d + r] += fmaf(__int_as_float(a[i][r]), dx, off);
                    }
                }
        }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int r = ti * TL + i, t = t0 + r / HPG, hd = g * HPG + r % HPG;
        if (t >= n) continue;
        const float z = 1.f / Z[i];
#pragma unroll
        for (int d = 0; d < HV * DH; ++d) {
            const int c = ni + 16 * d;
            if constexpr (gate_row(0) < 0) o[((size_t) t * QH + hd) * VD + c] = O[i][d] * z;
            else o[((size_t) t * QH + hd) * VD + c] = O[i][d] * z * sigm(p[(size_t) t * RATT + gate_row(hd) + c]);
        }
    }
}
}  // namespace sm

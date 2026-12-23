// q4e_gdn.cuh: the recurrence of a GDN layer over a chunk for the P40's 30 SMs (23 Dec 2026), beside k_pf_gdn_core4 (made for 56 SMs).
// There a lane holds 32 rows of one column of the state, so every token's k and q are loaded from shared memory once a column: that
// traffic is what the kernel waits for. Here a lane holds 8 rows of CL = 4 columns: a quarter of the loads, and the sums over the 16 lanes
// of a column group go through shuffles that halve the columns while they add (5 for 4 columns). The decay g multiplies one number, not
// the state: S = c S', brought back when c gets small. The sums are the same numbers added in another order: not the same bits
#pragma once
#include "q4e_pf.cuh"
namespace q4e {
namespace pf {

// the sums of p[0..3] over the 16 lanes of a group: lane l gets column 2 (l & 1) + (l >> 1 & 1)
__device__ __forceinline__ float gdn_sum4(const float* p, int l) {
    const unsigned all = 0xffffffffu;
    const bool o = l & 1, u = l & 2;
    float a = (o ? p[2] : p[0]) + __shfl_xor_sync(all, o ? p[0] : p[2], 1);
    float b = (o ? p[3] : p[1]) + __shfl_xor_sync(all, o ? p[1] : p[3], 1);
    float c = (u ? b : a) + __shfl_xor_sync(all, u ? a : b, 2);
    c += __shfl_xor_sync(all, c, 4);
    c += __shfl_xor_sync(all, c, 8);
    return c;
}
// NT threads: NT / 4 columns of a head's 128, all 128 rows; blocks: 16 heads x 512 / NT
template <int NT, int TB>
__global__ void __launch_bounds__(NT) k_pf_gdn_core30(float* __restrict__ S, const float* __restrict__ cy, const float2* __restrict__ gb,
                                                      float* __restrict__ o, int T) {
    constexpr int NC = NT / 4, PB = 128 / NC;   // columns a block, blocks a head
    __shared__ __align__(16) float ks[TB][128], qs[TB][128];   // row i at 64 (i >> 2 & 1) + 4 (i >> 3) + (i & 3): a lane's two float4
    __shared__ float vs[TB][NC];
    __shared__ float2 gs[TB];
    const int h = blockIdx.x / PB, j0 = (blockIdx.x % PB) * NC, kh = h & 7;
    const int tid = threadIdx.x, l = tid & 15, cg = tid >> 4, mine = 2 * (l & 1) + (l >> 1 & 1);
    float st[4][8];
    float* Sh = S + (size_t) h * 128 * 128 + (size_t) 8 * l * 128 + j0 + 4 * cg;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float4 v = *(const float4*) (Sh + m * 128);
        st[0][m] = v.x, st[1][m] = v.y, st[2][m] = v.z, st[3][m] = v.w;
    }
    float c = 1.f;
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int nt = min(TB, T - t0);
        __syncthreads();
        for (int e = tid; e < nt * 64; e += NT) {
            const int tt = e >> 6, x = e & 63, i4 = x & 31;
            const float* src = cy + (size_t) (t0 + tt) * 4096 + (x < 32 ? 1024 : 0) + kh * 128 + 4 * i4;
            *(float4*) ((x < 32 ? ks[tt] : qs[tt]) + 64 * (i4 & 1) + 4 * (i4 >> 1)) = __ldg((const float4*) src);
        }
        for (int e = tid; e < nt * NC; e += NT) vs[e / NC][e % NC] = __ldg(cy + (size_t) (t0 + e / NC) * 4096 + 2048 + h * 128 + j0 + e % NC);
        if (tid < nt) gs[tid] = gb[(t0 + tid) * 16 + h];
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            const float2 g = gs[tt];
            const float4 k0 = *(const float4*) (ks[tt] + 4 * l), k1 = *(const float4*) (ks[tt] + 64 + 4 * l);
            const float4 q0 = *(const float4*) (qs[tt] + 4 * l), q1 = *(const float4*) (qs[tt] + 64 + 4 * l);
            const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w}, qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            c *= g.x;
            if (c < 1e-4f) {
#pragma unroll
                for (int a = 0; a < 4; ++a)
#pragma unroll
                    for (int m = 0; m < 8; ++m) st[a][m] *= c;
                c = 1.f;
            }
            float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int a = 0; a < 4; ++a) p[a] += st[a][m] * kk[m];
            const float d = (vs[tt][4 * cg + mine] - c * gdn_sum4(p, l)) * g.y / c;
            // the four columns' deltas to every lane
            const float e = __shfl_xor_sync(0xffffffffu, d, 2), lo = l & 2 ? e : d, hi = l & 2 ? d : e;
            const float lo2 = __shfl_xor_sync(0xffffffffu, lo, 1), hi2 = __shfl_xor_sync(0xffffffffu, hi, 1);
            const float dd[4] = {l & 1 ? lo2 : lo, l & 1 ? hi2 : hi, l & 1 ? lo : lo2, l & 1 ? hi : hi2};
            p[0] = p[1] = p[2] = p[3] = 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    st[a][m] += kk[m] * dd[a];
                    p[a] += st[a][m] * qq[m];
                }
            const float y = c * gdn_sum4(p, l) * 0.08838834764831845f;
            if (l < 4) o[(size_t) (t0 + tt) * 2048 + h * 128 + j0 + 4 * cg + mine] = y;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) *(float4*) (Sh + m * 128) = make_float4(c * st[0][m], c * st[1][m], c * st[2][m], c * st[3][m]);
}

}  // namespace pf
}  // namespace q4e

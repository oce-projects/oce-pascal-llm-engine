// att.cuh 1.0.0: attention over a long text for Pascal cards, for the writing windows and for the prompt reader alike: heads of AD = 64, 128 or 256
// dimensions, HP query heads a key/value group, all keys or a sliding window of them. 1.7 to 9 times as fast as the kernels it replaces.
//
// Warps work in pairs. The first of a pair scores QW query rows against 128 keys (a lane its own 4 keys, whole: no sums across lanes) and leaves
// the softmax's terms in shared memory; the second adds up the values with the terms of the tile before (a lane its own 8 dimensions). A barrier
// a tile. So a read of 16 bytes from shared memory feeds 16 multiply-adds in the first and 32 in the second, and the sums of neither hold up the
// other's. Keys stand in tiles of 32: [tile][piece of 8 dimensions][key of the tile][8]: a warp's load is one run of 512 bytes. Values stand
// row by row. Few query rows a warp (6 to 8): less than 130 registers, so more warps stand ready.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace pas {
constexpr int ATILE = 128;   // keys a step
template <int AD>
__host__ __device__ __forceinline__ size_t kat(int pos, int i) {   // where key pos has dimension i
    return (size_t) (pos >> 5) * 32 * AD + (i >> 3) * 256 + (pos & 31) * 8 + (i & 7);
}
template <int AD>
struct ASeg {   // a query row over some keys: its best score, the sum of e^(score - best), the values so weighted
    float m, s, a[AD];
};
__device__ __forceinline__ void h8(const uint4& w, float (&f)[8]) {
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 h = __half22float2(*(const __half2*) &v[i]);
        f[2 * i] = h.x, f[2 * i + 1] = h.y;
    }
}
// Rows [QW NQ blockIdx.y, + QW NQ) of the query rows [token][group][head][AD] (T tokens from position pos; rows past the last as its), group
// blockIdx.z. Keys below k1, up to each token's own; swa > 0: only the swa last of those. They are cut in nseg ranges of L tiles (sliding: from
// each block's first key on); a block has NR ranges. K, V: [g][cap][AD], cap a multiple of 128: position p stands at p % cap.
// out [group][range][row]
template <int AD, int HP, int QW, int NQ, int NR>
__global__ void __launch_bounds__(64 * NQ * NR) k_att(const float* __restrict__ q, int gc, const __half* __restrict__ K, const __half* __restrict__ V, int cap, int k1, int swa,
                                                      int L, int pos, int T, int nseg, ASeg<AD>* __restrict__ out) {
    constexpr int NP = NQ * NR, SQ = AD / 4 < 32 ? AD / 4 : 32, PI = AD / 8, SB = 256 / AD;   // quads of a row staged at once; pieces of a key; keys a warp's load of values
    __shared__ float4 QS[NP][QW][SQ];
    __shared__ float4 ES[2][NP][QW][32];   // the terms of keys j, j + 32, j + 64, j + 96
    __shared__ float FS[2][NP][QW];        // what the sums before a tile are multiplied by
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, pr = wp >> 1, g = blockIdx.z, rg = blockIdx.x * NR + pr / NQ;
    const int rb = blockIdx.y * NQ * QW, r0 = rb + pr % NQ * QW, te = min((rb + NQ * QW - 1) / HP, T - 1);
    const int kf = swa ? max(0, pos + rb / HP - swa + 1) & ~(ATILE - 1) : 0, kl = min(k1, pos + te + 1);   // the block's keys
    auto tiles = [&](int r) { return min(L, (max(kl - kf - r * L * ATILE, 0) + ATILE - 1) / ATILE); };
    const int kb = kf + rg * L * ATILE, nt = rg < nseg ? tiles(rg) : 0;
    int nb = 0;   // the block's longest range: the barriers are for all
#pragma unroll
    for (int i = 0; i < NR; ++i) nb = max(nb, (int) blockIdx.x * NR + i < nseg ? tiles(blockIdx.x * NR + i) : 0);
    auto at = [&](const __half* M, int it) { return (const uint4*) (M + ((size_t) g * cap + (size_t) ((kb / ATILE + it) % (cap / ATILE)) * ATILE) * AD); };
    uint4 w[4];
    if ((wp & 1) == 0) {
        const float4* qp[QW];
        int hi[QW];
        float m[QW], sum[QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const int t = min((r0 + i) / HP, T - 1);
            qp[i] = (const float4*) (q + (((size_t) t * gc + g) * HP + (r0 + i) % HP) * AD) + lane;
            hi[i] = min(pos + t + 1, k1) - kb, m[i] = -1e30f, sum[i] = 0.f;
        }
        for (int it = 0; it <= nb; ++it) {
            if (it < nt) {
                const uint4* kp = at(K, it) + lane;
                float s[QW][4];
#pragma unroll
                for (int i = 0; i < QW; ++i)
#pragma unroll
                    for (int r = 0; r < 4; ++r) s[i][r] = 0.f;
#pragma unroll
                for (int r = 0; r < 4; ++r) w[r] = __ldg(kp + r * 4 * AD);
#pragma unroll 1
                for (int c = 0; c < PI; ++c) {
                    if ((c & (SQ / 2 - 1)) == 0) {
                        if (lane < SQ)
#pragma unroll
                            for (int i = 0; i < QW; ++i) QS[pr][i][lane] = __ldg(qp[i] + 2 * c);
                        __syncwarp();
                    }
                    float k[4][8];
#pragma unroll
                    for (int r = 0; r < 4; ++r) h8(w[r], k[r]);
                    if (c < PI - 1)
#pragma unroll
                        for (int r = 0; r < 4; ++r) w[r] = __ldg(kp + r * 4 * AD + (c + 1) * 32);
#pragma unroll
                    for (int i = 0; i < QW; ++i) {
                        const float4 a = QS[pr][i][2 * (c & (SQ / 2 - 1))], b = QS[pr][i][2 * (c & (SQ / 2 - 1)) + 1];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            s[i][r] = fmaf(a.x, k[r][0], s[i][r]), s[i][r] = fmaf(a.y, k[r][1], s[i][r]), s[i][r] = fmaf(a.z, k[r][2], s[i][r]), s[i][r] = fmaf(a.w, k[r][3], s[i][r]);
                            s[i][r] = fmaf(b.x, k[r][4], s[i][r]), s[i][r] = fmaf(b.y, k[r][5], s[i][r]), s[i][r] = fmaf(b.z, k[r][6], s[i][r]), s[i][r] = fmaf(b.w, k[r][7], s[i][r]);
                        }
                    }
                    if ((c & (SQ / 2 - 1)) == SQ / 2 - 1) __syncwarp();   // the rows' next part goes over this one
                }
#pragma unroll
                for (int i = 0; i < QW; ++i) {
                    float t = -INFINITY;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int key = it * ATILE + 32 * r + lane;
                        const bool see = key < hi[i] && (!swa || key >= hi[i] - swa);
                        s[i][r] = see ? s[i][r] * (AD == 64 ? 0.125f : AD == 128 ? 0.08838834764831845f : 0.0625f) : -INFINITY;   // 1 / sqrt(AD)
                        t = fmaxf(t, s[i][r]);
                    }
#pragma unroll
                    for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
                    const float n = fmaxf(m[i], t), f = n > m[i] ? expf(m[i] - n) : 1.f;
                    m[i] = n, sum[i] *= f;
                    float e[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) e[r] = expf(s[i][r] - n), sum[i] += e[r];
                    ES[it & 1][pr][i][lane] = make_float4(e[0], e[1], e[2], e[3]);
                    if (lane == 0) FS[it & 1][pr][i] = f;
                }
            }
            __syncthreads();
        }
        if (rg < nseg)
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                float s = sum[i];
#pragma unroll
                for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                ASeg<AD>* o = out + ((size_t) g * nseg + rg) * gridDim.y * NQ * QW + r0 + i;
                if (lane == 0) o->m = m[i], o->s = s;
            }
    } else {
        const int sub = lane / PI, ld = lane % PI;   // key of the load; its piece of 8 dimensions
        float a[QW][8];
#pragma unroll
        for (int i = 0; i < QW; ++i)
#pragma unroll
            for (int d = 0; d < 8; ++d) a[i][d] = 0.f;
        const uint4* vp = at(V, 0) + lane;
#pragma unroll
        for (int r = 0; r < 4; ++r) w[r] = __ldg(vp + r * 4 * AD);
        for (int it = 0; it <= nb; ++it) {
            if (it > 0 && it <= nt) {
                const int b = (it - 1) & 1;
                const uint4* vn = at(V, it) + lane;   // the next tile
#pragma unroll
                for (int i = 0; i < QW; ++i) {
                    const float f = FS[b][pr][i];
#pragma unroll
                    for (int d = 0; d < 8; ++d) a[i][d] *= f;
                }
#pragma unroll 1
                for (int j = 0; j < 32 / SB; ++j) {
                    float v[4][8];
#pragma unroll
                    for (int r = 0; r < 4; ++r) h8(w[r], v[r]);
                    const bool last = j == 32 / SB - 1;
                    if (!last || it < nt) {   // the next rows; after the tile's last the next tile's first
                        const uint4* p = last ? vn : vp + (j + 1) * 32;
#pragma unroll
                        for (int r = 0; r < 4; ++r) w[r] = __ldg(p + r * 4 * AD);
                    }
#pragma unroll
                    for (int i = 0; i < QW; ++i) {
                        const float4 e = ES[b][pr][i][j * SB + sub];
#pragma unroll
                        for (int d = 0; d < 8; ++d) a[i][d] = fmaf(e.w, v[3][d], fmaf(e.z, v[2][d], fmaf(e.y, v[1][d], fmaf(e.x, v[0][d], a[i][d]))));
                    }
                }
                vp = vn;
            }
            __syncthreads();
        }
        if (rg < nseg)
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                ASeg<AD>* o = out + ((size_t) g * nseg + rg) * gridDim.y * NQ * QW + r0 + i;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x = a[i][d];
#pragma unroll
                    for (int y = PI; y < 32; y <<= 1) x += __shfl_xor_sync(0xffffffffu, x, y);
                    if (sub == 0) o->a[ld * 8 + d] = x;
                }
            }
    }
}
// the ranges of a row put together: o [t][g][h][AD]. Grid (gc HP, T), AD threads; QR: the rows a range has. sink [g HP + h] (null: none): a score of
// each head whose value is 0. gate (null: none): [t][GR floats a group][h][AD values, AD gates]: o times the sigmoid of its gate
template <int AD, int HP>
__global__ void __launch_bounds__(AD) k_att_out(const ASeg<AD>* __restrict__ sg, int nseg, int QR, int gc, const float* __restrict__ sink, const float* __restrict__ gate, int GR,
                                                float* __restrict__ o) {
    const int g = blockIdx.x / HP, h = blockIdx.x % HP, t = blockIdx.y, i = threadIdx.x;
    const ASeg<AD>* a = sg + (size_t) g * nseg * QR + t * HP + h;
    float m = sink ? sink[blockIdx.x] : -INFINITY, s = 0.f, v = 0.f;
    for (int j = 0; j < nseg; ++j) m = fmaxf(m, a[(size_t) j * QR].m);
    if (sink) s = expf(sink[blockIdx.x] - m);
    for (int j = 0; j < nseg; ++j) {
        const ASeg<AD>& x = a[(size_t) j * QR];
        const float f = expf(x.m - m);
        s = fmaf(x.s, f, s), v = fmaf(x.a[i], f, v);
    }
    v /= s;
    if (gate) v /= 1.f + expf(-gate[((size_t) t * gc + g) * GR + h * 2 * AD + AD + i]);
    o[(((size_t) t * gc + g) * HP + h) * AD + i] = v;
}
}  // namespace pas

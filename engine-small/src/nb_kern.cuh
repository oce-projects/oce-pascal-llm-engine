// nb_kern.cuh: the kernels of engine-small for Nanbeige4.3-3B (GGUF architecture nanbeige) on one Pascal card, several chats at a time. 22 layers that are all gone
// through twice, with keys and values of their own each time: 48 heads that share keys and values in 8 groups of 6, and a dense layer. The math is llama.cpp's
// (src/models/nanbeige.cpp, MIT), written anew.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sm {
constexpr int N = 3072, NL = 22, TURNS = 2, FD = 10752, VOCAB = 166144;                             // TURNS: how often the layers are gone through
constexpr int QH = 48, KVG = 8, HPG = QH / KVG, VD = 128, ROT = 128, DQ = QH * VD;                  // attention: 6 heads a group, 128 numbers each
constexpr int RATT = DQ + 2 * KVG * VD;                                                             // rows of the joined matrix: q, k, v
constexpr int PG = 2048;                                                                            // positions a page of keys
constexpr size_t OKS = (size_t) PG * VD, OV = OKS + (size_t) PG * (VD / 16), OVS = OV + (size_t) PG * VD, GBY = OVS + (size_t) PG * 2;   // in a group's page (sm_att.cuh): 266 bytes a key
constexpr size_t PAGE = KVG * GBY / 2;                                                              // a page of a layer, in numbers of 16 bits
__host__ __device__ constexpr int gate_row(int) { return -1; }                                      // no gates on what attention gives
constexpr int SS = 0, LS = 0;                                                                       // no recurrent layer
constexpr float KSC = 0.08838834764831845f;                                                         // 1 / sqrt(128)
}  // namespace sm
#define SM_EPS 1e-5f
#include "sm_att.cuh"

namespace sm {
static_assert(HPG == 6 && VD == 128 && ROT == VD && AKEYS == 256, "small: attention's shape");
// after the joined product p [T][RATT]: queries and keys turned to the position, a number and its neighbour together; all to whole numbers: the queries q [T][QH][128]
// with a scale every 32 (times 1 / sqrt(128)), keys and values in their page. Grid (QH + 2 KVG, T): a row of 128
__global__ void __launch_bounds__(VD) k_nq_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float2* __restrict__ cs, int8_t* __restrict__ q, float* __restrict__ qd,
                                              __half* __restrict__ pool) {
    __shared__ float red[VD / 32];
    const int r = blockIdx.x, t = blockIdx.y, i = threadIdx.x, lane = i & 31, g = r - QH;
    const Tok T = tk[t];
    const float* v = p + (size_t) t * RATT + r * VD;
    float x = v[i];
    if (r < QH + KVG) {
        const float2 c = cs[(size_t) T.pos * (ROT / 2) + (i >> 1)];
        x = i & 1 ? fmaf(v[i - 1], c.y, x * c.x) : fmaf(x, c.x, -v[i + 1] * c.y);
    }
    float m = most(fabsf(x));
    if (r < QH) {
        const float sc = scale8(m);
        q[((size_t) t * QH + r) * VD + i] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
        if (lane == 0) qd[((size_t) t * QH + r) * (VD / 32) + (i >> 5)] = __uint_as_float((__float_as_uint(sc * KSC) + 2u) & ~3u);
        return;
    }
    int8_t* P = (int8_t*) (pool + (size_t) T.page * PAGE) + (size_t) (g % KVG) * GBY;
    const int key = T.pos & (PG - 1);
    __half h;
    if (g < KVG) {
        const float sc = half8(m, h);
        P[(size_t) (key >> 5) * 32 * VD + (i >> 4) * 512 + (key & 31) * 16 + (i & 15)] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
        if (lane == 0) ((__half*) (P + OKS))[key * (VD / 32) + (i >> 5)] = h;
        return;
    }
    if (lane == 0) red[i >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < VD / 32; ++j) m = fmaxf(m, red[j]);
    const float sc = half8(m, h);
    P[OV + ((size_t) (key >> 5) * VD + i) * 32 + (key & 31)] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
    if (i == 0) ((__half*) (P + OVS))[key] = h;
}
// writing: 256 keys for the 6 heads of a group: the values' sum by the weights e^(score - the best here) a [job][head][128], the weights' sum su and the best score mx
// [job][head]: mc_kern.cuh's k_mq_att for 6 heads. The sums over a warp are done for 8 at once, two of them empty. Grid (KVG, jobs)
__global__ void __launch_bounds__(256, 2) k_nq_att(const AJob* __restrict__ J, const int8_t* __restrict__ q, const float* __restrict__ qd, const __half* __restrict__ pool, float* __restrict__ a,
                                                   float* __restrict__ su, float* __restrict__ mx) {
    constexpr int HT = HPG / 2, W = 8;
    __shared__ uint4 Q[HPG][VD / 16], E[HPG][AKEYS / 16];
    __shared__ float Qd[HPG][VD / 32], Ed[HPG][8], red[8][W], rez[8][W], best[HPG];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const int8_t* P = (const int8_t*) (pool + (size_t) j.page * PAGE) + (size_t) g * GBY;
    const size_t h0 = (size_t) j.t * QH + g * HPG;
    if (tid < HPG * VD / 16) Q[tid / (VD / 16)][tid % (VD / 16)] = __ldg((const uint4*) (q + h0 * VD) + tid);
    if (tid < HPG * VD / 32) Qd[tid / (VD / 32)][tid % (VD / 32)] = __ldg(qd + h0 * (VD / 32) + tid);
    const bool in = tid < j.n;
    const int key = j.k0 + tid;
    const uint4* kp = (const uint4*) (P + (size_t) ((j.k0 >> 5) + wp) * 32 * VD) + lane;
    const uint2 kh = __ldg((const uint2*) (P + OKS) + key);
    const float2 k01 = __half22float2(*(const __half2*) &kh.x), k23 = __half22float2(*(const __half2*) &kh.y);
    const float kd[4] = {k01.x, k01.y, k23.x, k23.y};
    const float sv = in ? h16((const uint16_t*) (P + OVS) + key) : 0.f, vm = most(sv), part = vm > 0.f ? sv / vm : 0.f;
    float s[W], m[W];
#pragma unroll
    for (int i = 0; i < W; ++i) s[i] = 0.f, m[i] = -1e30f;
    uint4 w = __ldg(kp), w2 = __ldg(kp + 32);
    __syncthreads();
#pragma unroll 1
    for (int b = 0; b < VD / 32; ++b) {
        const uint4 x = w, y = w2;
        if (b + 1 < VD / 32) w = __ldg(kp + (2 * b + 2) * 32), w2 = __ldg(kp + (2 * b + 3) * 32);
        const float kb = kd[b];
#pragma unroll
        for (int i = 0; i < HPG; ++i) s[i] = fmaf((__int_as_float(dot16(y, Q[i][2 * b + 1], dot16(x, Q[i][2 * b], ZERO8))) - 12582912.f) * Qd[i][b], kb, s[i]);
    }
#pragma unroll
    for (int i = 0; i < HPG; ++i) m[i] = s[i] = in ? s[i] : -1e30f;
    Most<W, 16>::run(m, lane);
    if (!(lane & 3)) red[wp][lane >> 2] = m[0];   // the best of a tile
    __syncthreads();
    if (tid < HPG) {
        float b = red[0][tid];
#pragma unroll
        for (int i = 1; i < 8; ++i) b = fmaxf(b, red[i][tid]);
        best[tid] = b, mx[(size_t) jb * QH + g * HPG + tid] = b;
    }
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        const float e = in ? __expf(s[i] - red[wp][i]) : 0.f;
        const int v = __float2int_rn(e * part * 127.f);
        ((uint8_t*) E[i])[tid] = (uint8_t) v;
        s[i] = part > 0.f ? v / (127.f * part) : e;
    }
    ocr::Butterfly<W, 16>::run(s, lane);
    __syncthreads();
    if (!(lane & 3) && (lane >> 2) < HPG) {
        const int h = lane >> 2;
        const float c = __expf(red[wp][h] - best[h]);
        Ed[h][wp] = c * vm * (1.f / 127.f), rez[wp][h] = s[0] * c;
    }
    __syncthreads();
    if (tid < HPG) {
        float z = 0.f;
#pragma unroll
        for (int o = 0; o < 8; ++o) z += rez[o][tid];
        su[(size_t) jb * QH + g * HPG + tid] = z;
    }
    const int d = tid & (VD - 1), h1 = (tid >> 7) * HT, tiles = (j.n + 31) >> 5;
    const uint4* vp = (const uint4*) (P + OV + ((size_t) (j.k0 >> 5) * VD + d) * 32);
    float o[HT];
#pragma unroll
    for (int i = 0; i < HT; ++i) o[i] = 0.f;
#pragma unroll 1
    for (int t0 = 0; t0 < tiles; t0 += 4) {
        uint4 b[4][2];
#pragma unroll
        for (int k = 0; k < 4; ++k) b[k][0] = __ldg(vp + (size_t) (t0 + k) * VD * 2), b[k][1] = __ldg(vp + (size_t) (t0 + k) * VD * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < HT; ++i)
                o[i] = fmaf(__int_as_float(dot16(b[k][1], E[h1 + i][2 * (t0 + k) + 1], dot16(b[k][0], E[h1 + i][2 * (t0 + k)], ZERO8))) - 12582912.f, Ed[h1 + i][t0 + k], o[i]);
    }
#pragma unroll
    for (int i = 0; i < HT; ++i) a[((size_t) jb * QH + g * HPG + h1 + i) * VD + d] = o[i];
}
// the jobs of a token put together: o [T][QH][128]. rg [T]: its jobs (first, past the last). Grid (QH, T)
__global__ void __launch_bounds__(VD) k_nq_out(const int2* __restrict__ rg, const float* __restrict__ a, const float* __restrict__ su, const float* __restrict__ mx, float* __restrict__ o) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int2 r = rg[t];
    float m = -INFINITY, v = 0.f, s = 0.f;
#pragma unroll 8
    for (int j = r.x; j < r.y; ++j) m = fmaxf(m, __ldg(mx + (size_t) j * QH + h));
#pragma unroll 8
    for (int j = r.x; j < r.y; ++j) {
        const float f = __expf(__ldg(mx + (size_t) j * QH + h) - m);
        v = fmaf(__ldg(a + ((size_t) j * QH + h) * VD + i), f, v), s = fmaf(__ldg(su + (size_t) j * QH + h), f, s);
    }
    o[((size_t) t * QH + h) * VD + i] = v / s;
}
}  // namespace sm

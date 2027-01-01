// qw_kern.cuh: the kernels of engine-small for the small models of the Qwen3.5 family (GGUF architecture qwen35): Qwen3.5-4B and FrogNano-4B (SM_QWEN 4),
// Qwen3.5-2B (SM_QWEN 2), Qwen3.5-9B and Holo-3.1-9B (SM_QWEN 9). 3 layers of 4 are recurrent (a gated delta net: a state of 128 x 128 a head), 1 of 4 is attention over all positions with keys
// shared by groups of 4 heads; all have a dense SwiGLU. One more layer writes drafts. The math is llama.cpp's (src/models/qwen35.cpp, delta-net-base.cpp, MIT),
// written anew; engine-dense has the same model for one chat on one to three cards.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sm {
#if SM_QWEN == 4
constexpr int N = 2560, NL = 32, FD = 9216, NVH = 32, QH = 16, KVG = 4;
#elif SM_QWEN == 9
constexpr int N = 4096, NL = 32, FD = 12288, NVH = 32, QH = 16, KVG = 4;
#elif SM_QWEN == 2
constexpr int N = 2048, NL = 24, FD = 6144, NVH = 16, QH = 8, KVG = 2;
#else
#error "SM_QWEN: 9, 4 or 2"
#endif
constexpr int VOCAB = 248320, NKH = 16, VPK = NVH / NKH, HS = 128, DK = NKH * HS, DV = NVH * HS;   // the recurrent layers: 16 key heads, VPK value heads each
constexpr int CH = 2 * DK + DV;                                                                     // channels with a convolution (q k v)
constexpr int RIN = CH + DV + 2 * NVH;                                                              // rows of the joined matrix: q k v, gate, beta, alpha
constexpr int HPG = QH / KVG, VD = 256, ROT = 64, DQ = QH * VD;                                      // attention: 4 heads a group, 256 numbers each
constexpr int RATT = 2 * DQ + 2 * KVG * VD;                                                         // rows: a head's 256 of q and 256 of its gate, k, v
constexpr int PG = 2048;                                                                            // positions a page of keys
// a page of keys and values (sm_att.cuh): where a group's key scales, values and their scales begin; 530 bytes a key instead of the 1,024 of 16-bit floats
constexpr size_t OKS = (size_t) PG * VD, OV = OKS + (size_t) PG * (VD / 16), OVS = OV + (size_t) PG * VD, GBY = OVS + (size_t) PG * 2;
constexpr size_t PAGE = KVG * GBY / 2;                                                              // a page of a layer, in numbers of 16 bits
__host__ __device__ constexpr int gate_row(int h) { return h * 2 * VD + VD; }                         // a head's gates in a row of the joined matrix
constexpr int RW = 12, SS = NVH * HS * HS, LS = SS + RW * CH;                                        // floats a recurrent layer keeps for a chat: the state, the last 12 inputs
constexpr int RH = 16;                                                                              // positions whose last states a chat keeps, for the draft layer
constexpr float KSC = 0.0625f, SSC = 0.08838834764831845f;                                          // 1 / sqrt(256), 1 / sqrt(128)
}  // namespace sm
#include "sm_att.cuh"

namespace sm {
static_assert(HPG == 4, "small: four heads a group");
// ------------------------------------------------------------------ the recurrent layers. Value head u = m NKH + h belongs to key head h
struct Gdn {
    const float *conv, *a, *dt, *nrm;   // conv [channel][4], the oldest first; a, dt [NVH]; nrm [128]
    float* st;                          // chat 0's numbers of this layer: [value head][column][row] of the state, then the inputs [pos % 12][CH]
    size_t cs;                          // floats from a chat to the next
};
// convolution, activation and norms of a token: q, k [T][NKH][128], v [T][NVH][128], gb [T][NVH] the state's gate and beta. Grid (NKH, T). keep: its inputs go to the chat's (writing)
__global__ void __launch_bounds__(128) k_gdn_in(const Gdn G, const Tok* __restrict__ tk, const float* __restrict__ p, bool keep, float* __restrict__ q, float* __restrict__ k,
                                                float* __restrict__ v, float2* __restrict__ gb) {
    __shared__ float red[4];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const Tok T = tk[t];
    const float* row = p + (size_t) t * RIN;
    float* raw = G.st + (size_t) T.chat * G.cs + SS;
#pragma unroll
    for (int m = 0; m < 2 + VPK; ++m) {
        const int ch = (m * NKH + h) * HS + i;
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int back = 3 - d;
            s = fmaf(T.j >= back ? *(row - (size_t) back * RIN + ch) : raw[((T.pos - back + RW) % RW) * CH + ch], G.conv[ch * 4 + d], s);
        }
        s = silu(s);
        if (m < 2) s *= rsqrtf(block_sum(s * s, red, 4) + EPS);   // a unit vector
        if (m < 2) (m ? k : q)[((size_t) t * NKH + h) * HS + i] = s;
        else v[((size_t) t * NVH + (m - 2) * NKH + h) * HS + i] = s;
    }
    if (i < VPK) {
        const int u = i * NKH + h;
        const float al = row[CH + DV + NVH + u] + G.dt[u];
        gb[(size_t) t * NVH + u] = make_float2(expf((al > 20.f ? al : log1pf(expf(al))) * G.a[u]), sigm(row[CH + DV + u]));
    }
    if (keep)
#pragma unroll
        for (int m = 0; m < 2 + VPK; ++m) raw[(T.pos % RW) * CH + (m * NKH + h) * HS + i] = row[(m * NKH + h) * HS + i];
}
// reading: the inputs of a segment's last 4 tokens go to its chat, after k_gdn_in. Grid (CH / 256, 4, segments)
__global__ void k_gdn_keep(const Gdn G, const Seg* __restrict__ sg, const float* __restrict__ p) {
    const Seg s = sg[blockIdx.z];
    const int j = s.n - 1 - blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (j >= 0 && c < CH) G.st[(size_t) s.chat * G.cs + SS + ((s.pos + j) % RW) * CH + c] = p[(size_t) (s.t0 + j) * RIN + c];
}
// The state's walk over a segment: S = g S + k (beta (v - g S'k))', out = S'q / sqrt(128). Grid (4 NVH, segments): a block has 32 columns of a head's state,
// a warp 4 of them, a lane 4 rows of each: the state stays in registers. hist: the state after every token of a segment of more than one goes there too,
// [token], hs floats apart, so that a step can be given back in part
__global__ void __launch_bounds__(256) k_gdn_run(const Gdn G, const Seg* __restrict__ sg, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                 const float2* __restrict__ gb, float* __restrict__ out, float* __restrict__ hist, size_t hs) {
    constexpr int C = 4;
    const Seg z = sg[blockIdx.y];
    const int u = blockIdx.x >> 2, h = u % NKH, lane = threadIdx.x & 31, c0 = (blockIdx.x & 3) * 32 + (threadIdx.x >> 5) * C;
    float* S = G.st + (size_t) z.chat * G.cs + ((size_t) u * HS + c0) * HS;
    float4 s[C];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = ((const float4*) (S + c * HS))[lane];
    for (int t = z.t0; t < z.t0 + z.n; ++t) {
        const float4 kk = __ldg((const float4*) (k + ((size_t) t * NKH + h) * HS) + lane), qq = __ldg((const float4*) (q + ((size_t) t * NKH + h) * HS) + lane);
        const float2 g = __ldg(gb + (size_t) t * NVH + u);
        const float4 vv = __ldg((const float4*) (v + ((size_t) t * NVH + u) * HS + c0));
        float r[C];
#pragma unroll
        for (int c = 0; c < C; ++c) r[c] = fmaf(s[c].w, kk.w, fmaf(s[c].z, kk.z, fmaf(s[c].y, kk.y, s[c].x * kk.x)));
        sum4(r, lane, true);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float d = ((&vv.x)[c] - g.x * r[c]) * g.y;
            s[c].x = fmaf(g.x, s[c].x, kk.x * d), s[c].y = fmaf(g.x, s[c].y, kk.y * d), s[c].z = fmaf(g.x, s[c].z, kk.z * d), s[c].w = fmaf(g.x, s[c].w, kk.w * d);
            r[c] = fmaf(s[c].w, qq.w, fmaf(s[c].z, qq.z, fmaf(s[c].y, qq.y, s[c].x * qq.x)));
        }
        sum4(r, lane, false);
        if (!(lane & 7)) out[((size_t) t * NVH + u) * HS + c0 + (lane >> 3)] = r[0] * SSC;
        if (hist && z.n > 1)
#pragma unroll
            for (int c = 0; c < C; ++c) ((float4*) (hist + (size_t) t * hs + ((size_t) u * HS + c0 + c) * HS))[lane] = s[c];
    }
#pragma unroll
    for (int c = 0; c < C; ++c) ((float4*) (S + c * HS))[lane] = s[c];
}
// out = rms(out) norm silu(its gate). Grid (NVH, T)
__global__ void __launch_bounds__(128) k_gdn_out(const Gdn G, const float* __restrict__ p, float* __restrict__ o) {
    __shared__ float red[4];
    const int i = threadIdx.x, c = blockIdx.x * HS + i;
    float& a = o[(size_t) blockIdx.y * DV + c];
    const float v = a;
    a = v * rsqrtf(block_sum(v * v, red, 4) / HS + EPS) * G.nrm[i] * silu(p[(size_t) blockIdx.y * RIN + CH + c]);
}

// ------------------------------------------------------------------ attention
// after the joined product p [T][RATT]: queries and keys to unit mean square times their norm's weights, their first 64 numbers turned to the position (time, row and
// column take turns, as in Qwen's interleaved M-RoPE); all to whole numbers: the queries q [T][QH][256] with a scale every 32 (times 1 / sqrt(256)), keys and values in
// their page. Grid (QH + 2 KVG, T): a row of 256. kv: p has keys and values only ([T][2 KVG 256], the draft layer's reading)
__global__ void __launch_bounds__(VD) k_gq_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float* __restrict__ qn, const float* __restrict__ kn, const float2* __restrict__ cs,
                                              bool kv, int8_t* __restrict__ q, float* __restrict__ qd, __half* __restrict__ pool) {
    __shared__ float v[VD], red[8];
    const int r = blockIdx.x + (kv ? QH : 0), t = blockIdx.y, i = threadIdx.x, lane = i & 31, g = r - QH;
    const Tok T = tk[t];
    float x = p[(size_t) t * (kv ? 2 * KVG * VD : RATT) + (r < QH ? r * 2 * VD : (kv ? 0 : 2 * DQ) + g * VD) + i];
    if (r < QH + KVG) {
        x *= rsqrtf(block_sum(x * x, red, 8) / VD + EPS) * (r < QH ? qn : kn)[i];
        v[i] = x;
        __syncthreads();
        if (i < ROT) {
            const int j = i & (ROT / 2 - 1), w = j % 3;
            const float2 c = cs[(size_t) (w == 1 ? T.rh : w == 2 ? T.rw : T.rt) * (ROT / 2) + j];   // 11, 11 and 10 of the 32
            x = i < ROT / 2 ? fmaf(v[j], c.x, -v[j + ROT / 2] * c.y) : fmaf(v[j], c.y, v[j + ROT / 2] * c.x);
        }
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
    for (int j = 0; j < 8; ++j) m = fmaxf(m, red[j]);
    const float sc = half8(m, h);
    P[OV + ((size_t) (key >> 5) * VD + i) * 32 + (key & 31)] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
    if (i == 0) ((__half*) (P + OVS))[key] = h;
}
// writing: 256 keys for the 4 heads of a group: the values' sum by the weights e^(score - the best here) a [job][head][256], the weights' sum su and the best score mx
// [job][head]. Scores: a thread has a key whole. Weights: whole numbers up to 127 a tile of 32 keys, the scale of the key's value in them; what they round to is what
// is added up in su. Sums: a thread has a number of all the values. Grid (KVG, jobs)
__global__ void __launch_bounds__(256) k_gq_att(const AJob* __restrict__ J, const int8_t* __restrict__ q, const float* __restrict__ qd, const __half* __restrict__ pool, float* __restrict__ a,
                                                float* __restrict__ su, float* __restrict__ mx) {
    __shared__ uint4 Q[HPG][VD / 16], E[HPG][AKEYS / 16];
    __shared__ float Qd[HPG][VD / 32], Ed[HPG][8], red[HPG][8], rez[HPG][8];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const int8_t* P = (const int8_t*) (pool + (size_t) j.page * PAGE) + (size_t) g * GBY;
    const size_t h0 = (size_t) j.t * QH + g * HPG;
    if (tid < HPG * VD / 16) Q[tid / (VD / 16)][tid % (VD / 16)] = __ldg((const uint4*) (q + h0 * VD) + tid);
    if (tid < HPG * VD / 32) Qd[tid / (VD / 32)][tid % (VD / 32)] = __ldg(qd + h0 * (VD / 32) + tid);
    const bool in = tid < j.n;
    const int key = j.k0 + tid;
    const uint4* kp = (const uint4*) (P + (size_t) ((j.k0 >> 5) + wp) * 32 * VD) + lane;
    float kd[8], s[HPG] = {0.f, 0.f, 0.f, 0.f};
    h8(__ldg((const uint4*) (P + OKS) + key), kd);
    const float sv = in ? h16((const uint16_t*) (P + OVS) + key) : 0.f, vm = most(sv), part = vm > 0.f ? sv / vm : 0.f;
    uint4 w = __ldg(kp), w2 = __ldg(kp + 32);
    __syncthreads();
#pragma unroll 1
    for (int b = 0; b < VD / 32; ++b) {
        const uint4 x = w, y = w2;
        if (b + 1 < VD / 32) w = __ldg(kp + (2 * b + 2) * 32), w2 = __ldg(kp + (2 * b + 3) * 32);
#pragma unroll
        for (int i = 0; i < HPG; ++i) s[i] = fmaf((__int_as_float(dot16(y, Q[i][2 * b + 1], dot16(x, Q[i][2 * b], ZERO8))) - 12582912.f) * Qd[i][b], kd[b], s[i]);
    }
    float t[HPG];
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        s[i] = in ? s[i] : -1e30f, t[i] = most(s[i]);
        if (lane == 0) red[i][wp] = t[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        float m = -1e30f;
#pragma unroll
        for (int o = 0; o < 8; ++o) m = fmaxf(m, red[i][o]);
        const float c = expf(t[i] - m), e = in ? expf(s[i] - t[i]) : 0.f;
        const int v = __float2int_rn(e * part * 127.f);
        ((uint8_t*) E[i])[tid] = (uint8_t) v;
        const float z = wsum(part > 0.f ? v / (127.f * part) : e) * c;
        if (lane == 0) Ed[i][wp] = c * vm * (1.f / 127.f), rez[i][wp] = z;
        if (tid == i) mx[(size_t) jb * QH + g * HPG + i] = m;
    }
    __syncthreads();
    if (tid < HPG) {
        float z = 0.f;
#pragma unroll
        for (int o = 0; o < 8; ++o) z += rez[tid][o];
        su[(size_t) jb * QH + g * HPG + tid] = z;
    }
    const uint4* vp = (const uint4*) (P + OV + ((size_t) (j.k0 >> 5) * VD + tid) * 32);
    const int tiles = (j.n + 31) >> 5;
    float o[HPG] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int t0 = 0; t0 < tiles; t0 += 4) {
        uint4 b[4][2];
#pragma unroll
        for (int k = 0; k < 4; ++k) b[k][0] = __ldg(vp + (size_t) (t0 + k) * VD * 2), b[k][1] = __ldg(vp + (size_t) (t0 + k) * VD * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < HPG; ++i)
                o[i] = fmaf(__int_as_float(dot16(b[k][1], E[i][2 * (t0 + k) + 1], dot16(b[k][0], E[i][2 * (t0 + k)], ZERO8))) - 12582912.f, Ed[i][t0 + k], o[i]);
    }
#pragma unroll
    for (int i = 0; i < HPG; ++i) a[((size_t) jb * QH + g * HPG + i) * VD + tid] = o[i];
}
// the jobs of a token put together, times the sigmoid of the head's gates: o [w][QH][256]. rg [w]: its jobs (first, past the last); row [w] its row of p (null: w). Grid (QH, tokens)
__global__ void __launch_bounds__(VD) k_gq_out(const int2* __restrict__ rg, const int* __restrict__ row, const float* __restrict__ a, const float* __restrict__ su, const float* __restrict__ mx,
                                               const float* __restrict__ p, float* __restrict__ o) {
    const int h = blockIdx.x, w = blockIdx.y, i = threadIdx.x;
    const int2 r = rg[w];
    float m = -INFINITY, v = 0.f, s = 0.f;
    for (int j = r.x; j < r.y; ++j) m = fmaxf(m, __ldg(mx + (size_t) j * QH + h));
    for (int j = r.x; j < r.y; ++j) {
        const float f = expf(__ldg(mx + (size_t) j * QH + h) - m);
        v = fmaf(__ldg(a + ((size_t) j * QH + h) * VD + i), f, v), s = fmaf(__ldg(su + (size_t) j * QH + h), f, s);
    }
    o[((size_t) w * QH + h) * VD + i] = v / s * sigm(p[(size_t) (row ? row[w] : w) * RATT + h * 2 * VD + VD + i]);
}

// ------------------------------------------------------------------ the draft layer. A pair: a token's embedding e [T][N] and the last state of the token before it, at
// from [T]; both to unit mean square times their norm's weights, side by side: o [T][2 N]. Grid (T, 2)
__global__ void __launch_bounds__(JT) k_pair(const float* __restrict__ e, const float* const* __restrict__ from, const float* __restrict__ ne, const float* __restrict__ nh, float* __restrict__ o) {
    __shared__ float red[32];
    const int t = blockIdx.x, w = blockIdx.y;
    const float *x = w ? from[t] : e + (size_t) t * N, *nw = w ? nh : ne;
    float v[JP], ss = 0.f;
#pragma unroll
    for (int j = 0; j < JP; ++j) v[j] = x[threadIdx.x + JT * j], ss = fmaf(v[j], v[j], ss);
    const float sc = rsqrtf(block_sum(ss, red, JT / 32) / N + EPS);
#pragma unroll
    for (int j = 0; j < JP; ++j) o[((size_t) t * 2 + w) * N + threadIdx.x + JT * j] = v[j] * sc * nw[threadIdx.x + JT * j];
}
}  // namespace sm

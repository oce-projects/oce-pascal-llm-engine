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
constexpr size_t PAGE = (size_t) PG * KVG * 2 * VD;                                                 // numbers a page, a layer
constexpr int RW = 12, SS = NVH * HS * HS, LS = SS + RW * CH;                                        // floats a recurrent layer keeps for a chat: the state, the last 12 inputs
constexpr int RH = 16;                                                                              // positions whose last states a chat keeps, for the draft layer
constexpr float KSC = 0.0625f, SSC = 0.08838834764831845f;                                          // 1 / sqrt(256), 1 / sqrt(128)
}  // namespace sm
#include "sm_kern.cuh"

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

// ------------------------------------------------------------------ attention. Where a page has number d of key k (w 0) or of its value (w 1), group g: tiles of
// 32 keys, pieces of 8 numbers
__host__ __device__ __forceinline__ size_t at_kv(int g, int w, int k, int d) {
    return ((size_t) (g * 2 + w) * PG + (k >> 5) * 32) * VD + (d >> 3) * 256 + (k & 31) * 8 + (d & 7);
}
// after the joined product p [T][RATT]: queries and keys to unit mean square times their norm's weights, their first 64 numbers turned to the position; keys and values
// kept as f16. Grid (QH + 2 KVG, T): a row of 256. kv: p has keys and values only ([T][2 KVG 256], the draft layer's reading)
__global__ void __launch_bounds__(VD) k_gq_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float* __restrict__ qn, const float* __restrict__ kn, const float2* __restrict__ cs,
                                              bool kv, float* __restrict__ q, __half* __restrict__ pool) {
    __shared__ float v[VD], red[8];
    const int r = blockIdx.x + (kv ? QH : 0), t = blockIdx.y, i = threadIdx.x, g = r - QH;
    const Tok T = tk[t];
    float x = p[(size_t) t * (kv ? 2 * KVG * VD : RATT) + (r < QH ? r * 2 * VD : (kv ? 0 : 2 * DQ) + g * VD) + i];
    if (r < QH + KVG) {
        x *= rsqrtf(block_sum(x * x, red, 8) / VD + EPS) * (r < QH ? qn : kn)[i];
        v[i] = x;
        __syncthreads();
        if (i < ROT) {
            const int j = i & (ROT / 2 - 1);
            const float2 c = cs[(size_t) T.pos * (ROT / 2) + j];
            x = i < ROT / 2 ? fmaf(v[j], c.x, -v[j + ROT / 2] * c.y) : fmaf(v[j], c.y, v[j + ROT / 2] * c.x);
        }
    }
    if (r < QH) q[((size_t) t * QH + r) * VD + i] = x;
    else pool[(size_t) T.page * PAGE + at_kv(g % KVG, g / KVG, T.pos & (PG - 1), i)] = __float2half(x);
}
// writing: 256 keys for the 4 heads of a group: their weights e^(score - the best here), the values' sum by these weights a [job][head][256], the weights' sum su and
// the best score mx [job][head]. A lane has a key whole. Grid (KVG, jobs)
__global__ void __launch_bounds__(256) k_gq_att(const AJob* __restrict__ J, const float* __restrict__ q, const __half* __restrict__ pool, float* __restrict__ a, float* __restrict__ su, float* __restrict__ mx) {
    __shared__ float4 Q[HPG][VD / 4], E[AKEYS];
    __shared__ float red[HPG][8];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const __half* P = pool + (size_t) j.page * PAGE;
    Q[tid >> 6][tid & 63] = __ldg((const float4*) (q + ((size_t) j.t * QH + g * HPG) * VD) + tid);
    const bool in = tid < j.n;
    const uint4* kp = (const uint4*) (P + at_kv(g, 0, j.k0 + wp * 32, 0)) + lane;
    float s[HPG] = {0.f, 0.f, 0.f, 0.f};
    uint4 w = __ldg(kp), w2 = __ldg(kp + 32);
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < VD / 8; c += 2) {
        float f[8], e[8];
        h8(w, f), h8(w2, e);
        if (c + 2 < VD / 8) w = __ldg(kp + (c + 2) * 32), w2 = __ldg(kp + (c + 3) * 32);
#pragma unroll
        for (int i = 0; i < HPG; ++i) {
            const float4 x = Q[i][2 * c], y = Q[i][2 * c + 1], z = Q[i][2 * c + 2], u = Q[i][2 * c + 3];
            s[i] = fmaf(x.w, f[3], fmaf(x.z, f[2], fmaf(x.y, f[1], fmaf(x.x, f[0], s[i]))));
            s[i] = fmaf(y.w, f[7], fmaf(y.z, f[6], fmaf(y.y, f[5], fmaf(y.x, f[4], s[i]))));
            s[i] = fmaf(z.w, e[3], fmaf(z.z, e[2], fmaf(z.y, e[1], fmaf(z.x, e[0], s[i]))));
            s[i] = fmaf(u.w, e[7], fmaf(u.z, e[6], fmaf(u.y, e[5], fmaf(u.x, e[4], s[i]))));
        }
    }
    float m[HPG];
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        s[i] = in ? s[i] * KSC : -INFINITY, m[i] = s[i];
#pragma unroll
        for (int o = 16; o; o >>= 1) m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], o));
        if (lane == 0) red[i][wp] = m[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
#pragma unroll
        for (int o = 0; o < 8; ++o) m[i] = fmaxf(m[i], red[i][o]);
        s[i] = in ? expf(s[i] - m[i]) : 0.f;
    }
    E[tid] = make_float4(s[0], s[1], s[2], s[3]);
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        const float z = block_sum(s[i], red[i], 8);
        if (tid == i) su[((size_t) jb * QH) + g * HPG + i] = z, mx[((size_t) jb * QH) + g * HPG + i] = m[i];
    }
    __syncthreads();
    const uint4* vp = (const uint4*) (P + at_kv(g, 1, j.k0, 0)) + lane;
    const int tiles = (j.n + 31) >> 5;
#pragma unroll 1
    for (int pc = wp; pc < VD / 8; pc += 8) {   // a piece of 8 numbers for the 4 heads; a lane a key of each tile
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.f;
#pragma unroll 1
        for (int t0 = 0; t0 < tiles; t0 += 4) {
            uint4 b[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) b[t] = __ldg(vp + pc * 32 + (size_t) (t0 + t) * 4 * VD);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float f[8];
                h8(b[t], f);
                const float4 e = E[(t0 + t) * 32 + lane];
#pragma unroll
                for (int i = 0; i < HPG; ++i)
#pragma unroll
                    for (int d = 0; d < 8; ++d) v[i * 8 + d] = fmaf((&e.x)[i], f[d], v[i * 8 + d]);
            }
        }
        ocr::Butterfly<32, 16>::run(v, lane);
        a[((size_t) jb * QH + g * HPG + (lane >> 3)) * VD + pc * 8 + (lane & 7)] = v[0];
    }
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
// ---- reading: n queries at once over the keys piece by piece; the products are cuBLAS's
// keys and values of a page as floats: [group][key][256]. Grid (keys / 32, 2 KVG), 256 threads
__global__ void __launch_bounds__(256) k_gq_open(const __half* __restrict__ P, int k0, int nk, float* __restrict__ K, float* __restrict__ V) {
    const int t = blockIdx.x, g = blockIdx.y >> 1, w = blockIdx.y & 1, lane = threadIdx.x & 31, key = t * 32 + lane;
    const uint4* u = (const uint4*) (P + at_kv(g, w, k0 + t * 32, 0)) + lane;
    float* o = (w ? V : K) + ((size_t) g * nk + key) * VD;
    for (int c = threadIdx.x >> 5; c < VD / 8; c += 8) {
        float f[8];
        h8(__ldg(u + c * 32), f);
        if (key >= nk) continue;
        ((float4*) (o + c * 8))[0] = make_float4(f[0], f[1], f[2], f[3]), ((float4*) (o + c * 8))[1] = make_float4(f[4], f[5], f[6], f[7]);
    }
}
// q [n][QH][256] -> [QH][n][256]. Grid (QH, n)
__global__ void __launch_bounds__(VD) k_gq_turn(const float* __restrict__ q, int n, float* __restrict__ o) {
    o[((size_t) blockIdx.x * n + blockIdx.y) * VD + threadIdx.x] = q[((size_t) blockIdx.y * QH + blockIdx.x) * VD + threadIdx.x];
}
// -> o [n][QH][256], divided and times the gate. Grid (QH, n)
__global__ void __launch_bounds__(VD) k_gq_done(const float* __restrict__ A, const float* __restrict__ SU, int n, const float* __restrict__ p, float* __restrict__ o) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t r = (size_t) h * n + t;
    o[((size_t) t * QH + h) * VD + i] = A[r * VD + i] / SU[r] * sigm(p[(size_t) t * RATT + h * 2 * VD + VD + i]);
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

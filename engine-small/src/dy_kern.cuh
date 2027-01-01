// dy_kern.cuh: the kernels of engine-small for NVIDIA's Nemotron-Labs-Dory2.0-4B (GGUF architecture dory2) on one Pascal card, several chats at a time. 52
// sub-layers, each with a norm of its own: 14 at the start, 24 that are gone through 1 to 4 times (the loops), 14 at the end. They are of three kinds: a gated
// delta product (a state of 64 x 32 a head, changed by 3 pairs of key and value a token), attention over all positions, and a dense layer with the square of
// what is above 0. In and after the loops every sub-layer is steered by where the token is: loop k of K. A chat chooses its own K, so the numbers that steer
// are looked up a token at a time: ci [T], the token's place among the 10 pairs (K, k). The math is llama.cpp's (src/models/dory2.cpp, delta-net-base.cpp,
// MIT; the revision NVIDIA's model card names), written anew.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sm {
constexpr int N = 3072, VOCAB = 131072, FD = 12288;
constexpr int NIN = 14, NRE = 24, NOU = 14, NPH = NIN + NRE + NOU;                 // sub-layers before the loops, in them, after them
constexpr int MAXL = 4, NC = MAXL * (MAXL + 1) / 2, AD = 256;                      // loops at most; pairs (K, k); the adapters' width
constexpr int HK = 8, SK = 64, HV = 96, SV = 32, MH = 3, VPK = HV / HK;            // recurrent: 8 key heads of 64 numbers, 96 value heads of 32, 3 pairs a token
constexpr int KD = HK * SK, VT = HV * SV, CH = MH * VT + (MH + 1) * KD;            // channels with a convolution: 3 values, 3 keys, the query
constexpr int RIN = CH + VT + MH * HV + HV;                                        // rows of the joined matrix: v k q, gate, beta, alpha
constexpr int QH = 24, KVG = 8, HPG = QH / KVG, VD = 128, DQ = QH * VD;            // attention: 3 heads a group, 128 numbers each, no positions
constexpr int RATT = DQ + 2 * KVG * VD;                                            // rows: q, k, v
constexpr int PG = 2048;                                                           // positions a page of keys
constexpr size_t PAGE = (size_t) PG * KVG * 2 * VD;                                // numbers a page, a layer
constexpr int RW = 12, SS = HV * SV * SK, LS = SS + RW * CH;                       // floats a recurrent layer keeps for a chat: the state, the last 12 inputs
constexpr int ROT = 64;                                                            // (not used: k_rope)
constexpr float KSC = 0.08838834764831845f, SSC = 0.125f, REPS = 1e-5f;            // 1 / sqrt(128), 1 / sqrt(64), the norms' least
}  // namespace sm
#include "sm_kern.cuh"

namespace sm {
__device__ __forceinline__ float rms1(float ss, float* red) { return rsqrtf(block_sum(ss, red, JT / 32) / N + REPS); }
// ------------------------------------------------------------------ between two sub-layers: x += part, times the gate of the sub-layer that made it (ga [c][N]);
// y = rms(x) sc + be of the one that comes (sc: its norm's weights times its scale). ci: a token's c (null: 0). Grid T
__global__ void __launch_bounds__(JT) k_dj(const float* __restrict__ part, const float* __restrict__ ga, const int* __restrict__ ci, float* __restrict__ x, const float* __restrict__ sc,
                                           const float* __restrict__ be, float* __restrict__ y) {
    __shared__ float red[32];
    const size_t t = blockIdx.x, c = ci ? ci[t] : 0;
    float v[JP], ss = 0.f;
#pragma unroll
    for (int j = 0; j < JP; ++j) {
        const int i = threadIdx.x + JT * j;
        float a = x[t * N + i];
        if (part) a += part[t * N + i] * (ga ? __ldg(ga + c * N + i) : 1.f), x[t * N + i] = a;
        v[j] = a, ss = fmaf(a, a, ss);
    }
    if (!sc) return;
    const float s = rms1(ss, red);
#pragma unroll
    for (int j = 0; j < JP; ++j) {
        const int i = threadIdx.x + JT * j;
        y[t * N + i] = fmaf(v[j] * s, __ldg(sc + c * N + i), be ? __ldg(be + c * N + i) : 0.f);
    }
}
// a loop begins: li = state + h (h: what came into the first loop); x = li, or in the later loops rms(li) es + eb + h im; y as in k_dj. Grid T
struct Enter { const float *es, *eb, *im, *sc, *be; };
__global__ void __launch_bounds__(JT) k_enter(bool first, const Enter E, const float* __restrict__ st, const float* __restrict__ h, const int* __restrict__ ci, float* __restrict__ li,
                                              float* __restrict__ x, float* __restrict__ y) {
    __shared__ float red[32];
    const size_t t = blockIdx.x, c = ci[t];
    float v[JP], ss = 0.f;
#pragma unroll
    for (int j = 0; j < JP; ++j) {
        const size_t i = t * N + threadIdx.x + JT * j;
        v[j] = st[i] + h[i], li[i] = v[j], ss = fmaf(v[j], v[j], ss);
    }
    float s = rms1(ss, red);
    if (!first) {
        ss = 0.f;
#pragma unroll
        for (int j = 0; j < JP; ++j) {
            const int i = threadIdx.x + JT * j;
            v[j] = fmaf(v[j] * s, E.es[c * N + i], E.eb[c * N + i]) + h[t * N + i] * E.im[c * N + i], ss = fmaf(v[j], v[j], ss);
        }
        s = rms1(ss, red);
    }
#pragma unroll
    for (int j = 0; j < JP; ++j) {
        const int i = threadIdx.x + JT * j;
        x[t * N + i] = v[j], y[t * N + i] = fmaf(v[j] * s, E.sc[c * N + i], E.be[c * N + i]);
    }
}
// a loop ends: x += part ga, then state += (x - state) sigmoid(su + sb) alpha xg; su: the update's product with li. Grid T
__global__ void __launch_bounds__(JT) k_leave(const float* __restrict__ part, const float* __restrict__ ga, const float* __restrict__ su, const float* __restrict__ sb, const float* __restrict__ alpha,
                                              const float* __restrict__ xg, const int* __restrict__ ci, const float* __restrict__ x, float* __restrict__ st) {
    const size_t t = blockIdx.x, c = ci[t];
    for (int i = threadIdx.x; i < N; i += JT) {
        const float a = fmaf(part[t * N + i], ga[c * N + i], x[t * N + i]), b = sigm(su[t * N + i] + sb[i]) * alpha[i];
        st[t * N + i] = fmaf((a - st[t * N + i]) * b, xg[c * N + i], st[t * N + i]);
    }
}
// writing, an adapter's second half: y [T][N] += U (a g), U [N][256] in Q8_0, a [T][256], g [c][256]. A warp has 4 rows, a lane 8 columns of each. Grid N / 32
template <int T>
__global__ void __launch_bounds__(256) k_lift(const int8_t* __restrict__ U, const uint16_t* __restrict__ S, const float* __restrict__ a, const float* __restrict__ g, const int* __restrict__ ci,
                                              float* __restrict__ y) {
    __shared__ float X[T][AD];
    const int tid = threadIdx.x, lane = tid & 31, r0 = blockIdx.x * 32 + (tid >> 5) * 4;
#pragma unroll
    for (int t = 0; t < T; ++t) X[t][tid] = a[t * AD + tid] * g[ci[t] * AD + tid];
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint2 w = __ldg((const uint2*) (U + (size_t) (r0 + r) * AD) + lane);
        const float d = h16(S + (size_t) (r0 + r) * (AD / 32) + (lane >> 2));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = 0.f;
#pragma unroll
            for (int b = 0; b < 8; ++b) s = fmaf((float) ((int) ((b < 4 ? w.x : w.y) << (24 - 8 * (b & 3))) >> 24), X[t][lane * 8 + b], s);
            s = wsum(s * d);
            if (lane == 0) y[(size_t) t * N + r0 + r] += s;
        }
    }
}
// reading: a [T][256] times g [c][256]. Grid T, 256 threads
__global__ void k_dim(float* __restrict__ a, const float* __restrict__ g, const int* __restrict__ ci) { a[blockIdx.x * AD + threadIdx.x] *= g[ci[blockIdx.x] * AD + threadIdx.x]; }

// ------------------------------------------------------------------ the recurrent layers. Value head u belongs to key head u / 12
struct Gdp {
    const float *conv, *a, *dt, *nrm;   // conv [channel][4], the oldest first; a, dt [HV]; nrm [VT]
    float* st;                          // chat 0's numbers of this layer: [value head][column][row] of the state, then the inputs [pos % 12][CH]
    size_t cs;                          // floats from a chat to the next
};
// convolution and activation of a token's channels c [T][CH], keys and queries to unit length; gb [T][HV]: the state's gate and the three betas.
// Grid (CH / 256 + 1, T). keep: its inputs go to the chat's (writing)
__global__ void __launch_bounds__(256) k_dp_in(const Gdp G, const Tok* __restrict__ tk, const float* __restrict__ p, bool keep, float* __restrict__ c, float4* __restrict__ gb) {
    __shared__ float red[8];
    const int t = blockIdx.y, i = threadIdx.x, ch = blockIdx.x * 256 + i, wp = i >> 5;
    const Tok T = tk[t];
    const float* row = p + (size_t) t * RIN;
    if (ch >= CH) {
        if (i >= HV) return;
        const float al = row[CH + VT + MH * HV + i] + G.dt[i], *b = row + CH + VT + i;
        gb[(size_t) t * HV + i] = make_float4(expf((al > 20.f ? al : log1pf(expf(al))) * G.a[i]), sigm(b[0]), sigm(b[HV]), sigm(b[2 * HV]));
        return;
    }
    float* raw = G.st + (size_t) T.chat * G.cs + SS;
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int back = 3 - d;
        s = fmaf(T.j >= back ? *(row - (size_t) back * RIN + ch) : raw[((T.pos - back + RW) % RW) * CH + ch], G.conv[ch * 4 + d], s);
    }
    s = silu(s);
    if (ch >= MH * VT) {   // a head's 64 numbers are two warps'
        const float z = wsum(s * s);
        if ((i & 31) == 0) red[wp] = z;
        __syncthreads();
        s *= rsqrtf(red[wp & ~1] + red[wp | 1] + EPS);
    }
    c[(size_t) t * CH + ch] = s;
    if (keep) raw[(T.pos % RW) * CH + ch] = row[ch];
}
// reading: the inputs of a segment's last 4 tokens go to its chat, after k_dp_in. Grid (CH / 256, 4, segments)
__global__ void k_dp_keep(const Gdp G, const Seg* __restrict__ sg, const float* __restrict__ p) {
    const Seg s = sg[blockIdx.z];
    const int j = s.n - 1 - blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (j >= 0 && c < CH) G.st[(size_t) s.chat * G.cs + SS + ((s.pos + j) % RW) * CH + c] = p[(size_t) (s.t0 + j) * RIN + c];
}
// The state's walk over a segment: for every token S = g S, then three times S += k (beta (v - S'k))', and out = S'q / 8. Grid (HV, segments): a block has a head's
// state, a warp 4 of its 32 columns, a lane 2 of the 64 rows of each: the state stays in registers. hist: as in k_gdn_run
__global__ void __launch_bounds__(256) k_dp_run(const Gdp G, const Seg* __restrict__ sg, const float* __restrict__ c, const float4* __restrict__ gb, float* __restrict__ out, float* __restrict__ hist,
                                                size_t hs) {
    constexpr int C = 4;
    const Seg z = sg[blockIdx.y];
    const int u = blockIdx.x, h = u / VPK, lane = threadIdx.x & 31, c0 = (threadIdx.x >> 5) * C;
    float* S = G.st + (size_t) z.chat * G.cs + ((size_t) u * SV + c0) * SK;
    float2 s[C];
#pragma unroll
    for (int i = 0; i < C; ++i) s[i] = ((const float2*) (S + i * SK))[lane];
    for (int t = z.t0; t < z.t0 + z.n; ++t) {
        const float* r0 = c + (size_t) t * CH;
        const float4 g = __ldg(gb + (size_t) t * HV + u);
        const float2 q = __ldg((const float2*) (r0 + MH * VT + (MH * HK + h) * SK) + lane);
        float r[C];
#pragma unroll
        for (int j = 0; j < MH; ++j) {
            const float2 k = __ldg((const float2*) (r0 + MH * VT + (j * HK + h) * SK) + lane);
            const float4 v = __ldg((const float4*) (r0 + j * VT + u * SV + c0));
            const float b = j == 0 ? g.y : j == 1 ? g.z : g.w;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                if (j == 0) s[i].x *= g.x, s[i].y *= g.x;
                r[i] = fmaf(s[i].y, k.y, s[i].x * k.x);
            }
            sum4(r, lane, true);
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const float d = ((&v.x)[i] - r[i]) * b;
                s[i].x = fmaf(k.x, d, s[i].x), s[i].y = fmaf(k.y, d, s[i].y);
            }
        }
#pragma unroll
        for (int i = 0; i < C; ++i) r[i] = fmaf(s[i].y, q.y, s[i].x * q.x);
        sum4(r, lane, false);
        if (!(lane & 7)) out[(size_t) t * VT + u * SV + c0 + (lane >> 3)] = r[0] * SSC;
        if (hist && z.n > 1)
#pragma unroll
            for (int i = 0; i < C; ++i) ((float2*) (hist + (size_t) t * hs + ((size_t) u * SV + c0 + i) * SK))[lane] = s[i];
    }
#pragma unroll
    for (int i = 0; i < C; ++i) ((float2*) (S + i * SK))[lane] = s[i];
}
// out = rms(out silu(its gate)) norm, the mean square of each eighth. Grid (HK, T)
__global__ void __launch_bounds__(VT / HK) k_dp_out(const Gdp G, const float* __restrict__ p, float* __restrict__ o) {
    __shared__ float red[12];
    const int c = blockIdx.x * (VT / HK) + threadIdx.x;
    float& a = o[(size_t) blockIdx.y * VT + c];
    const float v = a * silu(p[(size_t) blockIdx.y * RIN + CH + c]);
    a = v * rsqrtf(block_sum(v * v, red, VT / HK / 32) / (VT / HK) + REPS) * G.nrm[c];
}

// ------------------------------------------------------------------ attention. Where a page has number d of key k (w 0) or of its value (w 1), group g: tiles of
// 32 keys, pieces of 8 numbers
__host__ __device__ __forceinline__ size_t at_kv(int g, int w, int k, int d) {
    return ((size_t) (g * 2 + w) * PG + (k >> 5) * 32) * VD + (d >> 3) * 256 + (k & 31) * 8 + (d & 7);
}
// keys and values of the joined product p [T][RATT], kept as f16. Grid (2 KVG, T)
__global__ void __launch_bounds__(VD) k_da_in(const float* __restrict__ p, const Tok* __restrict__ tk, __half* __restrict__ pool) {
    const int r = blockIdx.x, i = threadIdx.x;
    const Tok T = tk[blockIdx.y];
    pool[(size_t) T.page * PAGE + at_kv(r % KVG, r / KVG, T.pos & (PG - 1), i)] = __float2half(p[(size_t) blockIdx.y * RATT + DQ + r * VD + i]);
}
// writing: 256 keys for the 3 heads of a group: their weights e^(score - the best here), the values' sum by these weights a [job][head][128], the weights' sum su
// and the best score mx [job][head]. A lane has a key whole. Grid (KVG, jobs)
__global__ void __launch_bounds__(256) k_da_att(const AJob* __restrict__ J, const float* __restrict__ p, const __half* __restrict__ pool, float* __restrict__ a, float* __restrict__ su,
                                                float* __restrict__ mx) {
    __shared__ float4 Q[HPG][VD / 4], E[AKEYS];
    __shared__ float red[HPG][8];
    const int g = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const AJob j = J[jb];
    const __half* P = pool + (size_t) j.page * PAGE;
    if (wp < HPG) Q[wp][lane] = __ldg((const float4*) (p + (size_t) j.t * RATT + (g * HPG + wp) * VD) + lane);
    const bool in = tid < j.n;
    const uint4* kp = (const uint4*) (P + at_kv(g, 0, j.k0 + wp * 32, 0)) + lane;
    float s[HPG] = {0.f, 0.f, 0.f};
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
    E[tid] = make_float4(s[0], s[1], s[2], 0.f);
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
        const float z = block_sum(s[i], red[i], 8);
        if (tid == i) su[(size_t) jb * QH + g * HPG + i] = z, mx[(size_t) jb * QH + g * HPG + i] = m[i];
    }
    __syncthreads();
    const uint4* vp = (const uint4*) (P + at_kv(g, 1, j.k0, 0)) + lane;
    const int tiles = (j.n + 31) >> 5;
#pragma unroll 1
    for (int pc = wp; pc < VD / 8; pc += 8) {   // a piece of 8 numbers for the 3 heads; a lane a key of each tile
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
        if (lane < HPG * 8) a[((size_t) jb * QH + g * HPG + (lane >> 3)) * VD + pc * 8 + (lane & 7)] = v[0];
    }
}
// the jobs of a token put together: o [T][QH][128]. rg [T]: its jobs (first, past the last). Grid (QH, T)
__global__ void __launch_bounds__(VD) k_da_out(const int2* __restrict__ rg, const float* __restrict__ a, const float* __restrict__ su, const float* __restrict__ mx, float* __restrict__ o) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int2 r = rg[t];
    float m = -INFINITY, v = 0.f, s = 0.f;
    for (int j = r.x; j < r.y; ++j) m = fmaxf(m, __ldg(mx + (size_t) j * QH + h));
    for (int j = r.x; j < r.y; ++j) {
        const float f = expf(__ldg(mx + (size_t) j * QH + h) - m);
        v = fmaf(__ldg(a + ((size_t) j * QH + h) * VD + i), f, v), s = fmaf(__ldg(su + (size_t) j * QH + h), f, s);
    }
    o[((size_t) t * QH + h) * VD + i] = v / s;
}
// ---- reading: n queries at once over the keys piece by piece; the products are cuBLAS's
// keys and values of a page as floats: [group][key][128]. Grid (keys / 32, 2 KVG)
__global__ void __launch_bounds__(128) k_da_open(const __half* __restrict__ P, int k0, int nk, float* __restrict__ K, float* __restrict__ V) {
    const int t = blockIdx.x, g = blockIdx.y >> 1, w = blockIdx.y & 1, lane = threadIdx.x & 31, key = t * 32 + lane;
    const uint4* u = (const uint4*) (P + at_kv(g, w, k0 + t * 32, 0)) + lane;
    float* o = (w ? V : K) + ((size_t) g * nk + key) * VD;
    for (int c = threadIdx.x >> 5; c < VD / 8; c += 4) {
        float f[8];
        h8(__ldg(u + c * 32), f);
        if (key >= nk) continue;
        ((float4*) (o + c * 8))[0] = make_float4(f[0], f[1], f[2], f[3]), ((float4*) (o + c * 8))[1] = make_float4(f[4], f[5], f[6], f[7]);
    }
}
// the queries of p [n][RATT] -> [QH][n][128]. Grid (QH, n)
__global__ void __launch_bounds__(VD) k_da_turn(const float* __restrict__ p, int n, float* __restrict__ o) {
    o[((size_t) blockIdx.x * n + blockIdx.y) * VD + threadIdx.x] = p[(size_t) blockIdx.y * RATT + blockIdx.x * VD + threadIdx.x];
}
// -> o [n][QH][128], divided by the weights' sums. Grid (QH, n)
__global__ void __launch_bounds__(VD) k_da_done(const float* __restrict__ A, const float* __restrict__ SU, int n, float* __restrict__ o) {
    const size_t r = (size_t) blockIdx.x * n + blockIdx.y;
    o[((size_t) blockIdx.y * QH + blockIdx.x) * VD + threadIdx.x] = A[r * VD + threadIdx.x] / SU[r];
}
}  // namespace sm

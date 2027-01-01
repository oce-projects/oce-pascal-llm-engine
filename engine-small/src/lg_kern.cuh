// lg_kern.cuh: the kernels of engine-small, for Ling-3.0-tiny (GGUF architecture bailingmoe3) on one Pascal card, several chats at a time.
// 18 layers of 24 are recurrent (Kimi Delta Attention: a state of 128 x 128 a head, a gate for each of its rows), 6 are attention over all
// positions with compressed keys (MLA: 512 numbers and 64 of position, the same for the 16 heads); 23 have experts, 8 of 128 a token, and a shared one.
// The math is that of the model's own code and of llama.cpp (src/models/bailingmoe3.cpp, MIT), written anew.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sm {
constexpr int N = 1536, NL = 24, NH = 16, HS = 128, DI = NH * HS, CH = 3 * DI;                       // CH: channels with a convolution (q k v)
constexpr int KVL = 512, ROT = 64, KD = KVL + ROT, QL = 256, QN = 128, QK = QN + ROT, VD = 128;       // the compressed attention
constexpr int NE = 128, NG = 8, TG = 4, TK = 8, FE = 512, FD = 4608, VOCAB = 157184;                   // experts: 8 groups, 4 used, 8 experts a token
constexpr float ESC = 2.5f;                                                                            // the factor on the experts' shares
constexpr int RIN = 5 * DI, RMLA = QL + KD + NH;                                                       // rows of the joined matrices: q k v f g; q_a, kv_a, gate
constexpr int PG = 4096;                                                                               // positions a page of keys
constexpr size_t PAGE = (size_t) PG * KD;                                                              // numbers a page, a layer
constexpr int RW = 12, SS = NH * HS * HS, LS = SS + RW * CH;                                           // floats a recurrent layer keeps for a chat: the state, the last 12 inputs
constexpr float KSC = 0.07216878364870322f, SSC = 0.08838834764831845f;                                 // 1 / sqrt(192), 1 / sqrt(128)
}  // namespace sm
#include "sm_exp.cuh"

namespace sm {
// where a page has number d of key k: tiles of 32 keys, pieces of 8 numbers
__host__ __device__ __forceinline__ size_t at_key(int k, int d) { return (size_t) (k >> 5) * 32 * KD + (d >> 3) * 256 + (k & 31) * 8 + (d & 7); }

// ------------------------------------------------------------------ the recurrent layers
struct Kda {
    const float *conv, *a, *dt, *nrm, *beta;   // conv [channel][4], the oldest first; a [16]; dt [2048]; nrm [128]; beta [16][N]
    float* st;                                 // chat 0's numbers of this layer: [head][column][row] of the state, then the inputs [pos % 12][CH]
    size_t cs;                                 // floats from a chat to the next
};
// convolution, activation and norms of a token: q, k, v, g [T][head][128], b [T][head]. Grid (NH, T). keep: its inputs go to the chat's (writing)
__global__ void __launch_bounds__(128) k_kda_in(const Kda K, const Tok* __restrict__ tk, const float* __restrict__ y, const float* __restrict__ p, bool keep, float* __restrict__ q,
                                                float* __restrict__ k, float* __restrict__ v, float* __restrict__ g, float* __restrict__ b) {
    __shared__ float red[4];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const Tok T = tk[t];
    const float* row = p + (size_t) t * RIN;
    float* raw = K.st + (size_t) T.chat * K.cs + SS;
    const size_t o = ((size_t) t * NH + h) * HS + i;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int ch = m * DI + h * HS + i;
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int back = 3 - d;
            s = fmaf(T.j >= back ? *(row - (size_t) back * RIN + ch) : raw[((T.pos - back + RW) % RW) * CH + ch], K.conv[ch * 4 + d], s);
        }
        s = silu(s);
        if (m < 2) s *= rsqrtf(block_sum(s * s, red, 4) + EPS);   // a unit vector
        (m == 0 ? q : m == 1 ? k : v)[o] = s;
    }
    g[o] = expf(-5.f * sigm((row[3 * DI + h * HS + i] + K.dt[h * HS + i]) * K.a[h]));
    float z = 0.f;
    const float4 *w = (const float4*) (K.beta + (size_t) h * N), *u = (const float4*) (y + (size_t) t * N);
#pragma unroll
    for (int c = 0; c < N / 4; c += 128) { const float4 a = __ldg(w + c + i), e = __ldg(u + c + i); z = fmaf(a.x, e.x, fmaf(a.y, e.y, fmaf(a.z, e.z, fmaf(a.w, e.w, z)))); }
    z = block_sum(z, red, 4);
    if (i == 0) b[(size_t) t * NH + h] = sigm(z);
    if (keep)
#pragma unroll
        for (int m = 0; m < 3; ++m) raw[(T.pos % RW) * CH + m * DI + h * HS + i] = row[m * DI + h * HS + i];
}
// reading: the inputs of a segment's last 4 tokens go to its chat, after k_kda_in. Grid (CH / 256, 4, segments)
__global__ void k_kda_keep(const Kda K, const Seg* __restrict__ sg, const float* __restrict__ p) {
    const Seg s = sg[blockIdx.z];
    const int j = s.n - 1 - blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (j >= 0 && c < CH) K.st[(size_t) s.chat * K.cs + SS + ((s.pos + j) % RW) * CH + c] = p[(size_t) (s.t0 + j) * RIN + c];
}
// The state's walk over a segment: S = g S + k (beta (v - S' (g k)))', out = S'q / sqrt(128). Grid (4 NH, segments): a block has 32 columns of a head's
// state, a warp 4 of them, a lane 4 rows of each: the state stays in registers. hist: the state after every token of a segment of more than one goes
// there too, [token], hs floats apart, so that a window can be given back in part
__global__ void __launch_bounds__(256) k_kda_run(const Kda K, const Seg* __restrict__ sg, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                 const float* __restrict__ g, const float* __restrict__ b, float* __restrict__ out, float* __restrict__ hist, size_t hs) {
    constexpr int C = 4;
    const Seg sgm = sg[blockIdx.y];
    const int h = blockIdx.x >> 2, lane = threadIdx.x & 31, c0 = (blockIdx.x & 3) * 32 + (threadIdx.x >> 5) * C;
    float* S = K.st + (size_t) sgm.chat * K.cs + ((size_t) h * HS + c0) * HS;
    float4 s[C];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = ((const float4*) (S + c * HS))[lane];
    for (int t = sgm.t0; t < sgm.t0 + sgm.n; ++t) {
        const size_t o = ((size_t) t * NH + h) * HS;
        const float4 kk = __ldg((const float4*) (k + o) + lane), qq = __ldg((const float4*) (q + o) + lane), gg = __ldg((const float4*) (g + o) + lane), vv = __ldg((const float4*) (v + o + c0));
        const float be = __ldg(b + (size_t) t * NH + h);
        const float4 kg = make_float4(kk.x * gg.x, kk.y * gg.y, kk.z * gg.z, kk.w * gg.w);
        float r[C];
#pragma unroll
        for (int c = 0; c < C; ++c) r[c] = fmaf(s[c].w, kg.w, fmaf(s[c].z, kg.z, fmaf(s[c].y, kg.y, s[c].x * kg.x)));
        sum4(r, lane, true);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float d = ((&vv.x)[c] - r[c]) * be;
            s[c].x = fmaf(gg.x, s[c].x, kk.x * d), s[c].y = fmaf(gg.y, s[c].y, kk.y * d), s[c].z = fmaf(gg.z, s[c].z, kk.z * d), s[c].w = fmaf(gg.w, s[c].w, kk.w * d);
            r[c] = fmaf(s[c].w, qq.w, fmaf(s[c].z, qq.z, fmaf(s[c].y, qq.y, s[c].x * qq.x)));
        }
        sum4(r, lane, false);
        if (!(lane & 7)) out[o + c0 + (lane >> 3)] = r[0] * SSC;
        if (hist && sgm.n > 1)
#pragma unroll
            for (int c = 0; c < C; ++c) ((float4*) (hist + (size_t) t * hs + ((size_t) h * HS + c0 + c) * HS))[lane] = s[c];
    }
#pragma unroll
    for (int c = 0; c < C; ++c) ((float4*) (S + c * HS))[lane] = s[c];
}
// out = rms(out) norm sigmoid(its gate). Grid (NH, T)
__global__ void __launch_bounds__(128) k_kda_out(const Kda K, const float* __restrict__ p, float* __restrict__ o) {
    __shared__ float red[4];
    const int i = threadIdx.x, c = blockIdx.x * HS + i;
    float& a = o[(size_t) blockIdx.y * DI + c];
    const float v = a;
    a = v * rsqrtf(block_sum(v * v, red, 4) / HS + EPS) * K.nrm[i] * sigm(p[(size_t) blockIdx.y * RIN + 4 * DI + c]);
}

// ------------------------------------------------------------------ the layers with compressed attention
// after the joined product p [T][RMLA]: the query's 256 numbers normed (qa), the key's 512 normed and its 64 turned to the position, kept as f16. Grid T
__global__ void __launch_bounds__(256) k_mla_in(const float* __restrict__ p, const Tok* __restrict__ tk, const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float2* __restrict__ cs, float* __restrict__ qa, __half* __restrict__ pool) {
    __shared__ float red[8];
    const int t = blockIdx.x, i = threadIdx.x;
    const Tok T = tk[t];
    const float* r = p + (size_t) t * RMLA;
    __half* K = pool + (size_t) T.page * PAGE;
    const int key = T.pos & (PG - 1);
    const float a = r[i], u = r[QL + i], v = r[QL + 256 + i];
    qa[(size_t) t * QL + i] = a * rsqrtf(block_sum(a * a, red, 8) / QL + EPS) * qn[i];
    const float s = rsqrtf(block_sum(u * u + v * v, red, 8) / KVL + EPS);
    K[at_key(key, i)] = __float2half(u * s * kn[i]), K[at_key(key, 256 + i)] = __float2half(v * s * kn[256 + i]);
    if (i < ROT / 2) {
        const float x = r[QL + KVL + 2 * i], y = r[QL + KVL + 2 * i + 1];
        const float2 c = cs[(size_t) T.pos * (ROT / 2) + i];
        K[at_key(key, KVL + 2 * i)] = __float2half(x * c.x - y * c.y), K[at_key(key, KVL + 2 * i + 1)] = __float2half(x * c.y + y * c.x);
    }
}
// writing: the queries' 64 numbers of position, turned: q [T][NH][QK] -> qk [T][NH][KVL ..]. Grid T
__global__ void __launch_bounds__(512) k_q_turn(const float* __restrict__ q, const Tok* __restrict__ tk, const float2* __restrict__ cs, float* __restrict__ qk) {
    const int t = blockIdx.x, h = threadIdx.x >> 5, i = threadIdx.x & 31;
    const float* r = q + ((size_t) t * NH + h) * QK + QN;
    const float2 c = cs[(size_t) tk[t].pos * (ROT / 2) + i];
    float* o = qk + ((size_t) t * NH + h) * KD + KVL;
    o[2 * i] = r[2 * i] * c.x - r[2 * i + 1] * c.y, o[2 * i + 1] = r[2 * i] * c.y + r[2 * i + 1] * c.x;
}
// writing: attention in two launches over blocks of 256 keys; the keys of all chats are one list of jobs
// scores of 256 keys for 16 heads: sc [job][head][256], mx [job][head]. A warp has 8 heads and 128 keys; a lane 4 keys, whole. Grid jobs
__global__ void __launch_bounds__(128) k_lat_score(const AJob* __restrict__ J, const float* __restrict__ qk, const __half* __restrict__ pool, float* __restrict__ sc, float* __restrict__ mx) {
    constexpr int QW = 8, PS = 8, PI = KD / 8;   // heads a warp; pieces of a query staged at once; pieces of a key
    __shared__ float4 QS[4][QW][2 * PS];
    const AJob j = J[blockIdx.x];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, h0 = (wp & 1) * QW, k0 = (wp >> 1) * 128;
    const float4* qp = (const float4*) (qk + ((size_t) j.t * NH + h0) * KD);
    const uint4* kp = (const uint4*) (pool + (size_t) j.page * PAGE + at_key(j.k0 + k0, 0)) + lane;
    float s[QW][4];
#pragma unroll
    for (int i = 0; i < QW; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) s[i][r] = 0.f;
    uint4 w[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) w[r] = __ldg(kp + r * 4 * KD);
#pragma unroll 1
    for (int c = 0; c < PI; ++c) {
        if ((c & (PS - 1)) == 0) {
            float4 u[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = __ldg(qp + ((lane + 32 * i) >> 4) * (KD / 4) + 2 * c + (lane & 15));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) QS[wp][(lane + 32 * i) >> 4][lane & 15] = u[i];
            __syncwarp();
        }
        float k[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r) h8(w[r], k[r]);
        if (c < PI - 1)
#pragma unroll
            for (int r = 0; r < 4; ++r) w[r] = __ldg(kp + r * 4 * KD + (c + 1) * 32);
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const float4 a = QS[wp][i][2 * (c & (PS - 1))], b = QS[wp][i][2 * (c & (PS - 1)) + 1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[i][r] = fmaf(a.w, k[r][3], fmaf(a.z, k[r][2], fmaf(a.y, k[r][1], fmaf(a.x, k[r][0], s[i][r]))));
                s[i][r] = fmaf(b.w, k[r][7], fmaf(b.z, k[r][6], fmaf(b.y, k[r][5], fmaf(b.x, k[r][4], s[i][r]))));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < QW; ++i) {
        float m = -INFINITY;
        float* o = sc + ((size_t) blockIdx.x * NH + h0 + i) * AKEYS + k0 + lane;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v = k0 + 32 * r + lane < j.n ? s[i][r] * KSC : -INFINITY;
            o[32 * r] = v, m = fmaxf(m, v);
        }
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o2));
        QS[wp][i][0].x = m;
    }
    __syncthreads();
    if (tid < NH) mx[(size_t) blockIdx.x * NH + tid] = fmaxf(QS[tid >> 3][tid & 7][0].x, QS[2 + (tid >> 3)][tid & 7][0].x);
}
// the values of those keys, weighted: a [job][head][KVL] and the weights' sum su [job][head]. rg [token]: its jobs (first, past the last). Grid jobs
__global__ void __launch_bounds__(256) k_lat_sum(const AJob* __restrict__ J, const int2* __restrict__ rg, const float* __restrict__ sc, const float* __restrict__ mx,
                                                 const __half* __restrict__ pool, float* __restrict__ a, float* __restrict__ su) {
    constexpr int TL = AKEYS / 32;
    __shared__ float4 E[TL][NH / 4][32];
    __shared__ float M[16][NH];
    const int jb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hd = tid & 15, sub = tid >> 4;
    const AJob j = J[jb];
    const int2 r = rg[j.t];
    float m = -INFINITY;
    for (int i = r.x + sub; i < r.y; i += 16) m = fmaxf(m, __ldg(mx + (size_t) i * NH + hd));
    M[sub][hd] = m;
    __syncthreads();
    if (sub == 0) {
        for (int i = 1; i < 16; ++i) m = fmaxf(m, M[i][hd]);
        __syncwarp();
    }
    __syncthreads();
    if (sub == 0) M[0][hd] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // 1,024 fours of heads
        const int u = tid + 256 * i, key = u & 255, hq = u >> 8;
        const float* s = sc + ((size_t) jb * NH + 4 * hq) * AKEYS + key;
        E[key >> 5][hq][key & 31] = make_float4(expf(__ldg(s) - M[0][4 * hq]), expf(__ldg(s + AKEYS) - M[0][4 * hq + 1]), expf(__ldg(s + 2 * AKEYS) - M[0][4 * hq + 2]),
                                                expf(__ldg(s + 3 * AKEYS) - M[0][4 * hq + 3]));
    }
    __syncthreads();
    {   // the sums of the weights
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const int key = sub * 16 + i; z += ((const float*) &E[key >> 5][hd >> 2][key & 31])[hd & 3]; }
        M[sub][hd] = z;
        __syncthreads();
        if (sub == 0) {
            for (int i = 1; i < 16; ++i) z += M[i][hd];
            su[(size_t) jb * NH + hd] = z;
        }
    }
    const uint4* vp = (const uint4*) (pool + (size_t) j.page * PAGE + at_key(j.k0, 0)) + lane;
#pragma unroll 1
    for (int task = wp; task < KVL / 8 * 2; task += 8) {   // a piece of 8 numbers for 8 heads; a lane a key of each tile
        const int pc = task >> 1, hf = task & 1;
        float v[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) v[i] = 0.f;
        uint4 w[4];
#pragma unroll 1
        for (int t0 = 0; t0 < TL; t0 += 4) {
#pragma unroll
            for (int t = 0; t < 4; ++t) w[t] = __ldg(vp + pc * 32 + (size_t) (t0 + t) * 4 * KD);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float f[8];
                h8(w[t], f);
                const float4 e[2] = {E[t0 + t][2 * hf][lane], E[t0 + t][2 * hf + 1][lane]};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float g = (&e[i >> 2].x)[i & 3];
#pragma unroll
                    for (int d = 0; d < 8; ++d) v[i * 8 + d] = fmaf(g, f[d], v[i * 8 + d]);
                }
            }
        }
        ocr::Butterfly<64, 16>::run(v, lane);
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int u = lane * 2 + i; a[((size_t) jb * NH + hf * 8 + (u >> 3)) * KVL + pc * 8 + (u & 7)] = v[i]; }
    }
}
// the jobs of a token put together, times the head's gate: lat [T][NH][KVL]. Grid (NH, T)
__global__ void __launch_bounds__(128) k_lat_out(const int2* __restrict__ rg, const float* __restrict__ a, const float* __restrict__ su, const float* __restrict__ p, float* __restrict__ lat) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int2 r = rg[t];
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    float s = 0.f;
    for (int j = r.x; j < r.y; ++j) {
        const float4 u = __ldg((const float4*) (a + ((size_t) j * NH + h) * KVL) + i);
        v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w, s += __ldg(su + (size_t) j * NH + h);
    }
    const float g = sigm(p[(size_t) t * RMLA + QL + KD + h]) / s;
    ((float4*) (lat + ((size_t) t * NH + h) * KVL))[i] = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
}

// ---- reading: n queries at once over the keys page by page; keys and values of each head are made from the compressed ones, the products are cuBLAS's
// a page's keys as floats: C [key][KVL], R [key][ROT]. Grid (keys / 32), 256 threads
__global__ void __launch_bounds__(256) k_lat_open(const __half* __restrict__ K, int nk, float* __restrict__ C, float* __restrict__ R) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, key = t * 32 + lane;
    const uint4* w = (const uint4*) (K + (size_t) t * 32 * KD) + lane;
    for (int c = threadIdx.x >> 5; c < KD / 8; c += 8) {
        float f[8];
        h8(__ldg(w + c * 32), f);
        if (key >= nk) continue;
        float4* o = (float4*) (c < KVL / 8 ? C + (size_t) key * KVL + c * 8 : R + (size_t) key * ROT + (c - KVL / 8) * 8);
        o[0] = make_float4(f[0], f[1], f[2], f[3]), o[1] = make_float4(f[4], f[5], f[6], f[7]);
    }
}
// q [n][NH][QK] -> qn [NH][n][QN], qr [NH][n][ROT] turned. Grid (NH, n)
__global__ void __launch_bounds__(QK) k_q_split(const float* __restrict__ q, int n, int pos, const float2* __restrict__ cs, float* __restrict__ qn, float* __restrict__ qr) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float* r = q + ((size_t) t * NH + h) * QK;
    if (i < QN) { qn[((size_t) h * n + t) * QN + i] = r[i]; return; }
    const int d = i - QN;
    const float2 c = cs[(size_t) (pos + t) * (ROT / 2) + (d >> 1)];
    const float x = r[QN + (d & ~1)], y = r[QN + (d | 1)];
    qr[((size_t) h * n + t) * ROT + d] = d & 1 ? x * c.y + y * c.x : x * c.x - y * c.y;
}
// -> o [n][NH][VD], divided and times the gate. Grid (NH, n)
__global__ void __launch_bounds__(VD) k_acc_out(const float* __restrict__ A, const float* __restrict__ SS, int n, const float* __restrict__ p, float* __restrict__ o) {
    const int h = blockIdx.x, t = blockIdx.y;
    const size_t r = (size_t) h * n + t;
    o[((size_t) t * NH + h) * VD + threadIdx.x] = A[r * VD + threadIdx.x] / SS[r] * sigm(p[(size_t) t * RMLA + QL + KD + h]);
}

}  // namespace sm


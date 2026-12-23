// oss_pf.cuh: the prompt reader's kernels of engine-oss: chunks of up to 2,048 tokens, layer by layer, the activations as whole numbers of 8 bits
// with a scale a block of 32 (dp4a: sm_61 and later). A block's 32 products are summed exactly, the blocks in f32. MXFP4's values are whole
// numbers too: twice e2m1 is 0 1 2 3 4 6 8 12. The tile kernel is engine-q4e's k_gemm8 (q4e_pf8.cuh, MIT).
#pragma once
#include "oss_kern.cuh"

namespace oss {
__host__ __device__ constexpr int pad128(int k) { return (k + 127) / 128 * 128; }

// f32 rows x [T][ldx], K of their values, to whole numbers q [T][pad128(K)] (zeros past K) and their scales: grid (ceil(K / 256), T)
__global__ void __launch_bounds__(256) k_pf_i8(const float* __restrict__ x, int ldx, int K, int8_t* __restrict__ q, float* __restrict__ d) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, KP = pad128(K);
    const size_t t = blockIdx.y;
    if (b * 32 >= KP) return;
    const float v = b * 32 + lane < K ? x[t * ldx + b * 32 + lane] : 0.f;
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    const float sc = __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 2u) & ~3u);   // 22 bits: times 1.5 x 2^23 it stays exact
    q[t * KP + b * 32 + lane] = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(v / sc))) : 0);
    if (lane == 0) d[t * (KP / 32) + b] = sc;
}

// 4 nibbles (a byte each) of MXFP4 as signed bytes, twice their value; -0 stays 0
__device__ __forceinline__ uint32_t mx_i8(uint32_t n) {
    const uint32_t L = n & 0x03030303u, H = (n >> 2) & 0x01010101u, S = (n >> 3) & 0x01010101u;
    const uint32_t v = L + (H << 2) + (L & (H * 3u)) + ((L & (L >> 1) & H) << 1);   // no byte passes 12
    const uint32_t f = v ^ (S * 255u);
    return ((f & 0x7F7F7F7Fu) + S) ^ (f & 0x80808080u);
}
__device__ __forceinline__ float mx_scale8(uint32_t e) { return e < 2 ? 0.f : __uint_as_float((e - 1u) << 23); }   // of the doubled values
__device__ __forceinline__ __half2 u2h2(uint32_t u) { return *(__half2*) &u; }

struct ETile {   // slots [s0, s0 + n) of expert e, n <= 64
    int e, s0, n;
};
// the products' shapes. MX: the weights are MXFP4 blocks; rows(c, r): row r's blocks and scales; xrow: the activations' row of a tile's token
struct Dense8 {   // y[t][r] = W[r] . x[t] + b[r]; grid (rows / 64, T / 64)
    static constexpr bool MX = false;
    const int8_t* Q;
    const uint16_t* S;
    int K, rows, T;
    const int8_t* xq;
    const float* xd;
    const float* b;
    float* y;
    bool add;   // onto what y holds
    struct Tile { int r0, t0, n; };
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * 64, c.t0 = blockIdx.y * 64, c.n = min(64, T - c.t0);
        return c.r0 < rows;
    }
    __device__ const uint8_t* wq(const Tile& c, int r) const { return (const uint8_t*) (Q + (size_t) (c.r0 + r) * K); }
    __device__ const uint8_t* ws(const Tile& c, int r) const { return (const uint8_t*) (S + (size_t) (c.r0 + r) * (K / 32)); }
    __device__ size_t xrow(const Tile& c, int t) const { return c.t0 + t; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int t, int r, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i)
            if (t + i < c.n)
#pragma unroll
                for (int j = 0; j < RL; ++j)
                    if (c.r0 + r + j < rows) {
                        float& o = y[(size_t) (c.t0 + t + i) * rows + c.r0 + r + j];
                        o = (add ? o : 0.f) + s[i][j] + (b ? b[c.r0 + r + j] : 0.f);
                    }
    }
};
struct Gu8 {   // h[slot][u] = swiglu(gate_u . x, up_u . x), x the slot's token's row; grid (2 fc / 64, tiles)
    static constexpr bool MX = true;
    Exp X;
    int K;                    // N
    const ETile* tiles;
    const int* tok;           // a slot's token
    const int8_t* xq;
    const float* xd;
    float* h;
    struct Tile { const uint8_t* q; const uint8_t* s; const float* gb; int u0, s0, n; };
    __device__ bool setup(Tile& c) const {
        const ETile t = tiles[blockIdx.y];
        const uint8_t* b = X.E + (size_t) t.e * X.eb;
        c.u0 = blockIdx.x * 32, c.s0 = t.s0, c.n = t.n;
        c.q = b + (size_t) 2 * c.u0 * NB * 16, c.s = b + X.gs + (size_t) 2 * c.u0 * NB, c.gb = X.gb + ((size_t) t.e * X.fc + c.u0) * 2;
        return true;
    }
    __device__ const uint8_t* wq(const Tile& c, int r) const { return c.q + (size_t) r * NB * 16; }
    __device__ const uint8_t* ws(const Tile& c, int r) const { return c.s + (size_t) r * NB; }
    __device__ size_t xrow(const Tile& c, int t) const { return tok[c.s0 + t]; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int t, int r, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i)
            if (t + i < c.n)
#pragma unroll
                for (int j = 0; j < RL; j += 2) h[(size_t) (c.s0 + t + i) * X.fc + c.u0 + (r + j) / 2] = swiglu(s[i][j] + c.gb[r + j], s[i][j + 1] + c.gb[r + j + 1]);
    }
};
struct Dn8 {   // y[slot][r] = down_r . h[slot]; grid (N / 64, tiles)
    static constexpr bool MX = true;
    Exp X;
    int K;                    // fc
    const ETile* tiles;
    const int8_t* xq;         // the hidden units, [slot][pad128(fc)]
    const float* xd;
    float* y;
    struct Tile { const uint8_t* q; const uint8_t* s; int r0, s0, n; };
    __device__ bool setup(Tile& c) const {
        const ETile t = tiles[blockIdx.y];
        const uint8_t* b = X.E + (size_t) t.e * X.eb;
        c.r0 = blockIdx.x * 64, c.s0 = t.s0, c.n = t.n;
        c.q = b + X.dq + (size_t) c.r0 * X.fb * 16, c.s = b + X.ds + (size_t) c.r0 * X.fb;
        return true;
    }
    __device__ const uint8_t* wq(const Tile& c, int r) const { return c.q + (size_t) r * X.fb * 16; }
    __device__ const uint8_t* ws(const Tile& c, int r) const { return c.s + (size_t) r * X.fb; }
    __device__ size_t xrow(const Tile& c, int t) const { return c.s0 + t; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int t, int r, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i)
            if (t + i < c.n)
#pragma unroll
                for (int j = 0; j < RL; ++j) y[(size_t) (c.s0 + t + i) * N + c.r0 + r + j] = s[i][j];
    }
};
// a tile of 64 rows x 64 tokens (NT 128) or x 32 (NT 64: an expert with few tokens): a step stages 128 columns as bytes and their scales. A lane
// sums a block's 32 products exactly, 8 dp4a from the bits of 1.5 x 2^23 (read as a float, one multiply-add takes the scale in and the offset out)
template <class P, int NT, int BPS>
__global__ void __launch_bounds__(NT, BPS) k_gemm8(const P p) {
    constexpr int RG = 16, RL = 4, TL = 8, KB = 4, BM = RG * RL, BT = NT / RG * TL, WPT = BM * KB * 2 / NT, XPT = BT * KB * 2 / NT;
    __shared__ uint4 sw[BM][2 * KB], sx[BT][2 * KB];
    __shared__ float4 swd[BM], sxd[BT];
    typename P::Tile c;
    if (!p.setup(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG, KP = pad128(p.K), nb = p.K / 32;
    const bool idle = ti * TL >= c.n;
    uint4 wv[WPT], xv[XPT];
    uint32_t w4[4] = {0u, 0u, 0u, 0u};
    float4 xs;
    // a thread's piece of a step (16 bytes of the 128) is the same in all its rows: the weights' rows lie jw apart, the tokens' anywhere
    const uint8_t* pw = p.wq(c, tid / (2 * KB)) + (P::MX ? (tid % (2 * KB) >> 1) * 16 : tid % (2 * KB) * 16);
    const size_t jw = (size_t) (NT / (2 * KB)) * (P::MX ? nb * 16 : nb * 32);
    const uint4* px[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) px[j] = (const uint4*) (p.xq + p.xrow(c, min((tid + j * NT) / (2 * KB), c.n - 1)) * KP) + tid % (2 * KB);
    const uint8_t* ps = p.ws(c, tid % BM);
    const float4* pd = (const float4*) (p.xd + p.xrow(c, min(tid % BT, c.n - 1)) * (KP / 32));
    auto fetch = [&](int left) {   // left: blocks of the rows not yet read
        const bool in = (tid % (2 * KB) >> 1) < left;
#pragma unroll
        for (int j = 0; j < WPT; ++j) wv[j] = in ? __ldg((const uint4*) (pw + j * jw)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = __ldg(px[j]), px[j] += 2 * KB;
        if (tid < BM)
#pragma unroll
            for (int i = 0; i < 4; ++i) w4[i] = i >= left ? 0u : P::MX ? (uint32_t) __ldg(ps + i) : (uint32_t) __ldg((const unsigned short*) ps + i);
        if (tid < BT) xs = __ldg(pd);
        pw += P::MX ? 16 * KB : 32 * KB, ps += P::MX ? 4 : 8, ++pd;
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch(nb);
#pragma unroll 1
    for (int left = nb; left > 0; left -= KB) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + j * NT;
            uint4 v = wv[j];
            if (P::MX) {
                const int sh = 4 * (u & 1);
                v = make_uint4(mx_i8((v.x >> sh) & 0x0F0F0F0Fu), mx_i8((v.y >> sh) & 0x0F0F0F0Fu), mx_i8((v.z >> sh) & 0x0F0F0F0Fu), mx_i8((v.w >> sh) & 0x0F0F0F0Fu));
            }
            sw[u / (2 * KB)][u % (2 * KB)] = v;
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) sx[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = xv[j];
        if (tid < BM) {
            float a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = P::MX ? mx_scale8(w4[i]) : __half2float(__ushort_as_half((unsigned short) w4[i]));
            swd[tid] = make_float4(a[0], a[1], a[2], a[3]);
        }
        if (tid < BT) sxd[tid] = xs;
        if (left > KB) fetch(left - KB);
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
            }
            float dw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b], off = dx * -12582912.f;   // exact
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], s[i][r]);
            }
        }
    }
    if (!idle) p.template epi<TL, RL>(c, ti * TL, ni * RL, s);
}

// a (token, pick)'s down rows gathered: part[t] = sum over k of w y[slot(t, k)]; grid (N / 960, T)
__global__ void __launch_bounds__(320) k_pf_gather(const float* __restrict__ y, const int* __restrict__ slot, const float* __restrict__ w,
                                                   float* __restrict__ part) {
    const size_t t = blockIdx.y;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = blockIdx.x * 960 + threadIdx.x + 320 * j;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s = fmaf(w[t * TOPK + k], y[(size_t) slot[t * TOPK + k] * N + i], s);
        part[t * N + i] = s;
    }
}
// k_join of a chunk: the other cards' parts lie in this card's memory already (p[c] [T][N])
__global__ void __launch_bounds__(960) k_pf_join(const float* __restrict__ own, const __half* __restrict__ p0, const __half* __restrict__ p1, const __half* __restrict__ p2,
                                                 const float* __restrict__ bias, int nk, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                 float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ y, float eps) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    float v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        float full;
        if (!p1) full = own[t * N + i];
        else full = __half2float(p0[t * N + i]) + __half2float(p1[t * N + i]);
        if (p2) full += __half2float(p2[t * N + i]);
        if (nk == 0) full += bias[i];
        else
#pragma unroll
            for (int p = 0; p < TOPK; ++p) full = fmaf(wsel[t * TOPK + p], bias[(size_t) sel[t * TOPK + p] * N + i], full);
        v[j] = x[t * N + i] + full;
        x[t * N + i] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, 30) / N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 960 * j;
        y[t * N + i] = v[j] * sc * nw[i];
    }
}

// the router's logits of a chunk in f32: tiles of 32 rows x 32 tokens, a step 32 columns; grid (ne / 32, ceil(T / 32)) x 64
template <class W>
__global__ void __launch_bounds__(64) k_pf_router(const W* __restrict__ R, const float* __restrict__ b, int ne, const float* __restrict__ x, int T,
                                                  float* __restrict__ lg) {
    __shared__ float sw[32][32], sx[32][32];
    const int tid = threadIdx.x, r0 = blockIdx.x * 32, t0 = blockIdx.y * 32, rg = tid & 7, tg = tid >> 3;
    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
    for (int k0 = 0; k0 < N; k0 += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // 256 pieces of 4
            const int u = tid + 64 * j, r = u >> 3, c = (u & 7) * 4;
            float4 w, v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (sizeof(W) == 2) {
                const uint2 q = __ldg((const uint2*) (R + (size_t) (r0 + r) * N + k0 + c));
                w = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u), __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
            } else w = __ldg((const float4*) (R + (size_t) (r0 + r) * N + k0 + c));
            if (t0 + r < T) v = __ldg((const float4*) (x + (size_t) (t0 + r) * N + k0 + c));
            *(float4*) &sw[r][c] = w, *(float4*) &sx[r][c] = v;
        }
        __syncthreads();
#pragma unroll 1
        for (int c = 0; c < 32; c += 4) {
            float4 w[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = *(const float4*) &sw[rg * 4 + i][c], v[i] = *(const float4*) &sx[tg * 4 + i][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = fmaf(v[i].w, w[j].w, fmaf(v[i].z, w[j].z, fmaf(v[i].y, w[j].y, fmaf(v[i].x, w[j].x, s[i][j]))));
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (t0 + tg * 4 + i < T) lg[(size_t) (t0 + tg * 4 + i) * ne + r0 + rg * 4 + j] = s[i][j] + b[r0 + rg * 4 + j];
}
// the 4 best of a token and their softmax: a warp a token
__global__ void k_pf_pick(const float* __restrict__ lg, int ne, int T, int* __restrict__ sel, float* __restrict__ wsel) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    float l[4], w[TOPK];   // up to 128 experts: 4 a lane
    const int n4 = ne >> 5;
#pragma unroll
    for (int j = 0; j < 4; ++j) l[j] = j < n4 ? lg[(size_t) t * ne + lane + 32 * j] : -INFINITY;
    int p[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float v = l[0];
        int i = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j)
            if (l[j] > v) v = l[j], i = lane + 32 * j;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
        w[k] = v, p[k] = i;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i == lane + 32 * j) l[j] = -INFINITY;
    }
    if (lane == 0) {
        float s = 0.f, e[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) e[k] = expf(w[k] - w[0]), s += e[k];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) sel[(size_t) t * TOPK + k] = p[k], wsel[(size_t) t * TOPK + k] = e[k] / s;
    }
}

// ---------------------------------------------------------------- a chunk's attention. The 8 query heads of a K/V group share its keys, so the
// scores of a block's tokens are a matrix product: rows (token, head), columns keys, 64 terms. As engine-q4e's k_dn_attn, a thread keeps an 8 x 8
// piece of a result in registers: 4 loads of 16 bytes from shared memory for 64 multiply-adds.
//   warp a: one token, its 8 heads (rows 8 a .. 8 a + 7)     lane l: 8 keys of a tile of 256 (4 l + x + 128 y; x < 4, y < 2)
//   scores: S[head][key slot], 32 dimensions a step, q and K staged [dimension][row]; then an online softmax over the tile
//   sums:   O[head][8 (l & 7) + d] over a quarter (l >> 3) of the tile's keys, 16 keys a quarter a step; the quarters are added at the end
__device__ __forceinline__ void h8f(const uint4& v, float (&o)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(u2h2(u[i]));
        o[2 * i] = f.x, o[2 * i + 1] = f.y;
    }
}
// the N values turned by k places (o[j] = v[(j + k) mod N]) with selects
template <int M>
__device__ __forceinline__ void turn(float (&v)[M], int k) {
#pragma unroll
    for (int p = 1; p < M; p <<= 1) {
        float o[M];
#pragma unroll
        for (int j = 0; j < M; ++j) o[j] = k & p ? v[(j + p) & (M - 1)] : v[j];
#pragma unroll
        for (int j = 0; j < M; ++j) v[j] = o[j];
    }
}
// a (ST x [8 rows]) times b (ST x [8 columns: 4 at b, 4 at b + B2]) added to s; a's steps lie AS words apart, b's BS
template <int ST, int AS, int BS, int B2>
__device__ __forceinline__ void mac8(const float* __restrict__ a, const float* __restrict__ b, float (&s)[8][8]) {
#pragma unroll 8
    for (int i = 0; i < ST; ++i) {
        const float4 a0 = *(const float4*) (a + i * AS), a1 = *(const float4*) (a + i * AS + 4);
        const float4 b0 = *(const float4*) (b + i * BS), b1 = *(const float4*) (b + i * BS + B2);
        const float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, c[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < 8; ++n) s[h][n] = fmaf(r[h], c[n], s[h][n]);
    }
}
// a card's part of a chunk for the others, in 16 bits (all cards add the same three rounded parts: their sums stay equal to the last bit)
__global__ void k_half(const float* __restrict__ x, __half* __restrict__ y, size_t n) {   // blocks of 65,536 values
    const size_t b = (size_t) blockIdx.x << 16;
    for (int i = threadIdx.x * 4; i < 65536; i += 1024) {
        if (b + i >= n) return;
        const float4 v = *(const float4*) (x + b + i);
        const __half2 p = __float22half2_rn(make_float2(v.x, v.y)), q = __float22half2_rn(make_float2(v.z, v.w));
        *(uint2*) (y + b + i) = make_uint2(*(const uint32_t*) &p, *(const uint32_t*) &q);
    }
}
// tokens pos .. pos + T - 1 (their K, V rows are in the cache), 8 a block, group blockIdx.y; win: the keys a token sees (its own the last).
// o [t][g][h][64]
__global__ void __launch_bounds__(256, 1) k_pf_attn(const float* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V, int cap,
                                                    int gc, int pos, int T, int win, const float* __restrict__ sink, float* __restrict__ o, int mask) {
    __shared__ __align__(16) float sh[32 * 68 + 32 * 260];   // scores: q [32][68], K [32][260]; sums: the terms [16][276], V [16][276]
    float *ab = sh, *kb = sh + 32 * 68, *tb = sh, *vb = sh + 16 * 276;
    const int tid = threadIdx.x, a = tid >> 5, l = tid & 31, t0 = blockIdx.x * 8, g = blockIdx.y, tok = min(t0 + a, T - 1);
    const int nk = pos + min(t0 + 8, T), hi = pos + tok, lo = max(0, hi - win + 1), ks = max(0, pos + t0 - win + 1);
    const float* qt = q + ((size_t) tok * gc + g) * GQ;
    const __half* Kg = K + (size_t) g * cap * HD;
    const __half* Vg = V + (size_t) g * cap * HD;
    float O[8][8], m[8], ls[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f, ls[h] = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) O[h][n] = 0.f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k0 = ks; k0 < nk; k0 += 256) {
        float S[8][8];
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < 8; ++n) S[h][n] = 0.f;
        uint4 kr[4];
        float4 qr[2];
        // lane l: keys (l >> 2) + 8 (a + 8 i), 8 dimensions from 8 (l & 3); q rows (l >> 3) + 4 i of its token, 4 dimensions from 4 (l & 7)
        auto fetch = [&](int dc) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = k0 + (l >> 2) + 8 * (a + 8 * i);
                kr[i] = k < nk ? __ldg((const uint4*) (Kg + pas::kat<HD>(k & mask, dc + 8 * (l & 3)))) : z4;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) qr[i] = __ldg((const float4*) (qt + ((l >> 3) + 4 * i) * HD + dc + 4 * (l & 7)));
        };
        fetch(0);
        for (int dc = 0; dc < HD; dc += 32) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f[8];
                h8f(kr[i], f);
                const int gg = l & 3, sl = (l >> 2) + 8 * (a + 8 * i);
                turn(f, 2 * gg);
#pragma unroll
                for (int j = 0; j < 8; ++j) kb[(8 * gg + ((j + 2 * gg) & 7)) * 260 + sl] = f[j];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float f[4] = {qr[i].x, qr[i].y, qr[i].z, qr[i].w};
                const int c4 = l & 7, r = 8 * a + (l >> 3) + 4 * i;
                turn(f, c4 >> 1);
#pragma unroll
                for (int j = 0; j < 4; ++j) ab[(4 * c4 + ((j + (c4 >> 1)) & 3)) * 68 + r] = f[j];
            }
            if (dc + 32 < HD) fetch(dc + 32);
            __syncthreads();
            mac8<32, 68, 260, 128>(ab + 8 * a, kb + 4 * l, S);
        }
        // V: step s has the keys k0 + 64 kq + 4 i + s (quarter kq, i < 16); a thread 2 pieces of 8 values
        uint4 vr[2];
        auto fetchv = [&](int s) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u = tid + 256 * j, key = u >> 3, k = k0 + 4 * key + s;   // key = 16 kq + i
                vr[j] = k < nk ? __ldg((const uint4*) (Vg + (size_t) (k & mask) * HD + 8 * (u & 7))) : z4;
            }
        };
        fetchv(0);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float mt = -1e30f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int k = k0 + 4 * l + (n & 3) + 128 * (n >> 2);
                S[h][n] = k <= hi && k >= lo ? S[h][n] * 0.125f : -INFINITY;   // 1 / sqrt(64)
                mt = fmaxf(mt, S[h][n]);
            }
#pragma unroll
            for (int x = 1; x < 32; x <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, x));
            const float mn = fmaxf(m[h], mt), corr = __expf(m[h] - mn);
            m[h] = mn;
            float s = ls[h] * corr;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                O[h][n] *= corr;
                S[h][n] = __expf(S[h][n] - mn);
                s += S[h][n];
            }
            ls[h] = s;
        }
        for (int s = 0; s < 4; ++s) {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u = tid + 256 * j, key = u >> 3;
                float f[8];
                h8f(vr[j], f);
                float4* d = (float4*) (vb + (key & 15) * 276 + 68 * (key >> 4) + 8 * (u & 7));
                d[0] = make_float4(f[0], f[1], f[2], f[3]), d[1] = make_float4(f[4], f[5], f[6], f[7]);
            }
            // this step's terms (keys 4 l + s and + 128), and the next ones in their place
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                float4* d = (float4*) (tb + (l & 15) * 276 + 68 * ((l >> 4) + 2 * y) + 8 * a);
                d[0] = make_float4(S[0][4 * y], S[1][4 * y], S[2][4 * y], S[3][4 * y]), d[1] = make_float4(S[4][4 * y], S[5][4 * y], S[6][4 * y], S[7][4 * y]);
            }
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int x = 0; x < 3; ++x) S[h][x] = S[h][x + 1], S[h][4 + x] = S[h][5 + x];
            if (s < 3) fetchv(s + 1);
            __syncthreads();
            mac8<16, 276, 276, 4>(tb + 68 * (l >> 3) + 8 * a, vb + 68 * (l >> 3) + 8 * (l & 7), O);
        }
    }
    const bool on = t0 + a < T;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float s = ls[h];
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) s += __shfl_xor_sync(0xffffffffu, s, x);
        const float sk = sink[g * HPG + h], M = fmaxf(m[h], sk), f = __expf(m[h] - M), c = f / (s * f + __expf(sk - M));
        float* y = o + ((size_t) tok * gc + g) * GQ + h * HD + 8 * (l & 7);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            float v = O[h][d];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            if (on && l < 8) y[d] = v * c;
        }
    }
}
}  // namespace oss

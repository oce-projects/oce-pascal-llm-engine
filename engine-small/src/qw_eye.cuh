// qw_eye.cuh: the kernels of the part that looks at pictures in the Qwen3.5 family: a transformer over pieces of 16 x 16 points, all seeing all, and a layer that
// makes one token of every 2 x 2 pieces. Products in whole numbers of 8 bits (dn::k_g8), attention too. The math is llama.cpp's (tools/mtmd/models/qwen3vl.cpp, MIT)
// and the model's own code (transformers, Apache 2.0), written anew. A piece's number n: the pieces go by squares of 2 x 2, left to right, then down
#pragma once
#include "qw_kern.cuh"

namespace sm {
constexpr int ED = 1024, EL = 24, EF = 4096, EH = 16, EV = ED / EH, EPOS = 48;   // width, layers, the dense layer's width, heads, numbers a head, side of the table of places
constexpr int ECH = 16, EIN = 3 * ECH * ECH;                                      // points a side of a piece; numbers of one
constexpr float ESCALE = 0.125f;                                                  // 1 / sqrt(64)
static_assert(EV == 64, "small: eyes of 64 numbers a head");
struct Spot { int r, c; };
__host__ __device__ __forceinline__ Spot spot(int n, int pw) { const int b = n >> 2; return Spot{b / (pw >> 1) * 2 + (n >> 1 & 1), b % (pw >> 1) * 2 + (n & 1)}; }

// points of pieces n0 .. as numbers from -1 to 1: [piece][colour][row][column]. im [height][width][3]. Grid pieces
__global__ void __launch_bounds__(256) k_eye_cut(const uint8_t* __restrict__ im, int pw, int n0, float* __restrict__ o) {
    const Spot a = spot(n0 + blockIdx.x, pw);
    const int i = threadIdx.x;
    const uint8_t* p = im + ((size_t) (a.r * ECH + (i >> 4)) * pw * ECH + a.c * ECH + (i & 15)) * 3;
#pragma unroll
    for (int k = 0; k < 3; ++k) o[(size_t) blockIdx.x * EIN + k * 256 + i] = p[k] * (1.f / 127.5f) - 1.f;
}
// x += bias + the table of places, drawn over the picture's ph x pw pieces. Grid pieces
__global__ void __launch_bounds__(256) k_eye_place(const float* __restrict__ tab, const float* __restrict__ bias, int ph, int pw, int n0, float* __restrict__ x) {
    const Spot a = spot(n0 + blockIdx.x, pw);
    const float y = ph > 1 ? a.r * (float) (EPOS - 1) / (ph - 1) : 0.f, z = pw > 1 ? a.c * (float) (EPOS - 1) / (pw - 1) : 0.f;
    const int y0 = min((int) y, EPOS - 1), z0 = min((int) z, EPOS - 1), y1 = min(y0 + 1, EPOS - 1), z1 = min(z0 + 1, EPOS - 1);
    const float v = y - y0, w = z - z0;
    for (int i = threadIdx.x; i < ED; i += 256)
        x[(size_t) blockIdx.x * ED + i] += bias[i] + (1 - v) * ((1 - w) * tab[(size_t) (y0 * EPOS + z0) * ED + i] + w * tab[(size_t) (y0 * EPOS + z1) * ED + i]) +
                                           v * ((1 - w) * tab[(size_t) (y1 * EPOS + z0) * ED + i] + w * tab[(size_t) (y1 * EPOS + z1) * ED + i]);
}
// y = (x - mean) / spread w + b. Grid rows
__global__ void __launch_bounds__(256) k_eye_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y) {
    __shared__ float red[2][8];   // a sum each: the first one's is still read when the second begins
    constexpr int J = ED / 256;
    const size_t t = (size_t) blockIdx.x * ED + threadIdx.x;
    float v[J], m = 0.f, q = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) v[j] = x[t + 256 * j], m += v[j];
    m = block_sum(m, red[0], 8) / ED;
#pragma unroll
    for (int j = 0; j < J; ++j) v[j] -= m, q = fmaf(v[j], v[j], q);
    const float r = rsqrtf(block_sum(q, red[1], 8) / ED + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) y[t + 256 * j] = fmaf(v[j] * r, w[threadIdx.x + 256 * j], b[threadIdx.x + 256 * j]);
}
// the joined product p [piece][3 ED] plus its bias: queries and keys turned by row (their first and third quarter) and column, all to whole numbers.
// Q, K [head][piece][64], a scale every 32 (the queries' times 1 / 8); V [head][32 pieces][number][piece], a scale a piece. cap: pieces a head has place for.
// cs [place][16]: cosine and sine. Grid (3 EH, pieces)
__global__ void __launch_bounds__(EV) k_eye_in(const float* __restrict__ p, const float* __restrict__ bias, const float2* __restrict__ cs, int pw, int n0, int cap, int8_t* __restrict__ Q,
                                               float* __restrict__ Qd, int8_t* __restrict__ K, float* __restrict__ Kd, int8_t* __restrict__ V, float* __restrict__ Vd) {
    __shared__ float v[EV], red[2];
    const int w = blockIdx.x / EH, h = blockIdx.x % EH, n = n0 + blockIdx.y, i = threadIdx.x, lane = i & 31;
    const int c = (w * EH + h) * EV + i;
    float x = p[(size_t) blockIdx.y * 3 * ED + c] + bias[c];
    const size_t at = (size_t) h * cap + n;
    if (w < 2) {
        v[i] = x;
        __syncthreads();
        const Spot a = spot(n, pw);
        const int j = i & 31;
        const float2 t = cs[(j < 16 ? a.r : a.c) * 16 + (j & 15)];
        x = i < 32 ? fmaf(v[j], t.x, -v[j + 32] * t.y) : fmaf(v[j], t.y, v[j + 32] * t.x);
    }
    float m = most(fabsf(x));
    if (w == 2) {
        if (lane == 0) red[i >> 5] = m;
        __syncthreads();
        m = fmaxf(red[0], red[1]);
    }
    const float sc = scale8(m);
    const int8_t e = (int8_t) (sc > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0);
    if (w == 2) {
        V[((size_t) h * cap + (n & ~31)) * EV + i * 32 + (n & 31)] = e;
        if (i == 0) Vd[at] = sc;
        return;
    }
    (w ? K : Q)[at * EV + i] = e;
    if (lane == 0) (w ? Kd : Qd)[at * (EV / 32) + (i >> 5)] = w ? sc : __uint_as_float((__float_as_uint(sc * ESCALE) + 2u) & ~3u);
}
// A block has 4 TL queries of a head and goes over all the pieces, 128 at a time: k_gq_read for one key a head, and nothing hidden. o [query][ED]: queries q0 .. q0 + n - 1.
// Grid (n / (4 TL) up, EH)
template <int TL>
__global__ void __launch_bounds__(128, 3) k_eye_att(const int8_t* __restrict__ Q, const float* __restrict__ Qd, const int8_t* __restrict__ K, const float* __restrict__ Kd, const int8_t* __restrict__ V,
                                                    const float* __restrict__ Vd, int P, int cap, int q0, int n, float* __restrict__ o) {
    constexpr int TQ = 4 * TL, RL = 4, NB = EV / 16, XQ = (TQ * NB + 127) / 128;
    constexpr float NO = -1e30f;
    __shared__ uint4 qs[TQ][NB], ws[512], es[TQ][8];
    __shared__ float2 qd[TQ], kd[128];
    __shared__ float sv[128];
    __shared__ float4 ed[TQ];
    const int tid = threadIdx.x, ni = tid & 31, ti = tid >> 5, h = blockIdx.y, t0 = blockIdx.x * TQ;
    const size_t H = (size_t) h * cap;
    auto at_q = [&](int r) { return H + q0 + min(t0 + r, n - 1); };
#pragma unroll
    for (int j = 0; j < XQ; ++j) { const int u = tid + 128 * j; if (u < TQ * NB) qs[u / NB][u % NB] = __ldg((const uint4*) (Q + at_q(u / NB) * EV) + u % NB); }
    if (tid < TQ) qd[tid] = __ldg((const float2*) Qd + at_q(tid));
    uint4 b4[4];
    float2 kdn;
    float svn;
    auto keys = [&](int k0) {
        const uint4* u = (const uint4*) (K + (H + k0) * EV) + tid;
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = __ldg(u + 128 * j);
        kdn = __ldg((const float2*) Kd + H + k0 + tid), svn = k0 + tid < P ? __ldg(Vd + H + k0 + tid) : 0.f;   // after the last piece: whatever the memory held
    };
    float O[TL][2], M[TL], Z[TL];
#pragma unroll
    for (int i = 0; i < TL; ++i) M[i] = NO, Z[i] = O[i][0] = O[i][1] = 0.f;
    keys(0);
#pragma unroll 1
    for (int k0 = 0; k0 < P; k0 += 128) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) ws[tid + 128 * j] = b4[j];   // [key][4]
        kd[tid] = kdn, sv[tid] = svn;
        {
            const uint4* u = (const uint4*) (V + (H + k0) * EV) + tid;   // [32 pieces][number][2]
#pragma unroll
            for (int j = 0; j < 4; ++j) b4[j] = __ldg(u + 128 * j);
        }
        __syncthreads();
        float s[TL][RL];
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            const int b = ((tid >> 1) + st) & 1;
            int a[TL][RL];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cu = 2 * b + ((tid ^ j) & 1);
                uint4 w[RL], x[TL];
#pragma unroll
                for (int r = 0; r < RL; ++r) w[r] = ws[(ni * RL + r) * 4 + cu];
#pragma unroll
                for (int i = 0; i < TL; ++i) x[i] = qs[ti * TL + i][cu];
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
                const float dx = ((const float*) &qd[ti * TL + i])[b], off = dx * -12582912.f;
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf(fmaf(__int_as_float(a[i][r]), dx, off), dw[r], s[i][r]);
            }
        }
        if (k0 + 128 > P)
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = k0 + ni * RL + r >= P ? NO : s[i][r];
        float vm = 0.f, up[RL], dn_[RL];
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
            float m = mb;
#pragma unroll
            for (int k = 16; k > 4; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
            m = fmaxf(m, M[i]);
            const float c = __expf(mb - m) * (1.f / 127.f);
            if (m != M[i]) { const float f = __expf(M[i] - m); Z[i] *= f, O[i][0] *= f, O[i][1] *= f, M[i] = m; }
            uint32_t e = 0u;
            float z = 0.f;
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const float f = fmaf(__expf(s[i][r] - mb), up[r], 12582912.f);
                e |= (uint32_t) (__float_as_int(f) - ZERO8) << 8 * r, z = fmaf(f - 12582912.f, dn_[r], z);
            }
            z *= c;
#pragma unroll
            for (int k = 16; k; k >>= 1) z += __shfl_xor_sync(0xffffffffu, z, k);
            Z[i] += z;
            ((uint32_t*) &es[ti * TL + i][ni >> 2])[ni & 3] = e;
            if ((ni & 7) == 0) ((float*) &ed[ti * TL + i])[ni >> 3] = __uint_as_float((__float_as_uint(c * vm) + 2u) & ~3u);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int u = tid + 128 * j; ws[((u & 127) >> 1) * 8 + (u >> 7) * 2 + (u & 1)] = b4[j]; }   // [number][8]
        if (k0 + 128 < P) keys(k0 + 128);
        __syncthreads();
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int b = ((tid >> 1) + st) & 3;
            int a[TL][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cu = 2 * b + ((tid ^ j) & 1);
                const uint4 w0 = ws[ni * 8 + cu], w1 = ws[(ni + 32) * 8 + cu];
#pragma unroll
                for (int i = 0; i < TL; ++i) {
                    const uint4 x = es[ti * TL + i][cu];
                    a[i][0] = dot16(w0, x, j ? a[i][0] : ZERO8), a[i][1] = dot16(w1, x, j ? a[i][1] : ZERO8);
                }
            }
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &ed[ti * TL + i])[b], off = dx * -12582912.f;
                O[i][0] += fmaf(__int_as_float(a[i][0]), dx, off), O[i][1] += fmaf(__int_as_float(a[i][1]), dx, off);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + ti * TL + i;
        if (t >= n) continue;
        const float z = 1.f / Z[i];
        o[(size_t) t * ED + h * EV + ni] = O[i][0] * z, o[(size_t) t * ED + h * EV + ni + 32] = O[i][1] * z;
    }
}
// x += part + bias. Grid rows
__global__ void __launch_bounds__(256) k_eye_add(const float* __restrict__ part, const float* __restrict__ bias, int D, float* __restrict__ x) {
    for (int i = threadIdx.x; i < D; i += 256) x[(size_t) blockIdx.x * D + i] += part[(size_t) blockIdx.x * D + i] + bias[i];
}
// x = gelu(x + bias), by the hyperbolic tangent in the layers, exact in the last one; WHAT 2: x + bias alone. Grid rows
template <int WHAT>
__global__ void __launch_bounds__(256) k_eye_gelu(float* __restrict__ x, const float* __restrict__ bias, int D) {
    for (int i = threadIdx.x; i < D; i += 256) {
        float& a = x[(size_t) blockIdx.x * D + i];
        const float v = a + bias[i];
        a = WHAT == 2 ? v : 0.5f * v * (1.f + (WHAT ? erff(v * 0.70710678f) : tanhf(0.79788456f * (v + 0.044715f * v * v * v))));
    }
}
}  // namespace sm

// q4e_dense.cuh: attention over the whole context for models without a sparse index (Qwen3.6: every 4th layer), 23 Dec 2026.
//
// The 8 query heads of a card share one key/value head, so the scores of a block's tokens are a matrix product: rows (token, head),
// columns keys, 256 terms. k_pf_attn loads 20 words from shared memory for every 16 products and waits for them. Here a thread
// keeps an 8 x 8 piece of the result in registers: 16 words for 64 products.
//
//   warp a: one token, its 8 heads (rows 8 a .. 8 a + 7)     lane b: 8 keys of a tile of 256 (4 b + x + 128 y; x < 4, y < 2)
//   scores: S[head][key slot], 32 dimensions a step, q and K staged [dimension][row]
//   then an online softmax over the tile, and the output O[head][column slot] from V, 32 keys a step, staged [key][column]
//
// The staging patterns keep the 32 lanes of a warp on different banks (strides of 4 mod 32 words, the component turned by the lane).
#pragma once
#include "q4e_win.cuh"

namespace q4e {
namespace dn {

constexpr int TK = 256;   // keys a tile

__device__ __forceinline__ void h8f(const uint4& v, float (&o)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2 h;
        memcpy(&h, &u[i], 4);
        const float2 f = __half22float2(h);
        o[2 * i] = f.x, o[2 * i + 1] = f.y;
    }
}

// the N values turned by k places (o[j] = v[(j + k) mod N]) with selects: a run-time index would put them in local memory
template <int N>
__device__ __forceinline__ void turn(float (&v)[N], int k) {
#pragma unroll
    for (int p = 1; p < N; p <<= 1) {
        float o[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o[j] = k & p ? v[(j + p) & (N - 1)] : v[j];
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] = o[j];
    }
}

// a (32 x [8 rows]) times b (32 x [8 slots of this lane]) added to s: both staged [step][...], the rows' words the same for a warp
template <int UN>
__device__ __forceinline__ void mac8(const float* __restrict__ a, const float* __restrict__ b, float (&s)[8][8]) {
#pragma unroll UN
    for (int i = 0; i < 32; ++i) {
        const float4 a0 = *(const float4*) (a + i * 68), a1 = *(const float4*) (a + i * 68 + 4);
        const float4 b0 = *(const float4*) (b + i * 260), b1 = *(const float4*) (b + i * 260 + 128);
        const float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, c[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < 8; ++n) s[h][n] = fmaf(r[h], c[n], s[h][n]);
    }
}

// Tokens pos0 .. pos0 + T - 1 (their K, V rows are in the cache), 8 a block, each over the keys up to its own. out: f16 [t][2048], times
// sigmoid(gate), as k_pf_attn (the sums in another order: not the same last bits).
template <int UN = 8>
__global__ void __launch_bounds__(256, 1) k_dn_attn(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V, int pos0,
                                                    int T, float scale, __half* __restrict__ out) {
    __shared__ __align__(16) float ab[32 * 68];    // q [dimension][row], then the softmax's terms [key][row]
    __shared__ __align__(16) float kb[32 * 260];   // K [dimension][key slot], then V [key][column]
    const int tid = threadIdx.x, a = tid >> 5, l = tid & 31, tq0 = blockIdx.x * 8, tok = tq0 + a;
    const int nk = pos0 + min(tq0 + 8, T), last = pos0 + min(tok, T - 1);
    const float* q = qkv + (size_t) min(tok, T - 1) * 4608;
    float O[8][8], m[8], ls[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f, ls[h] = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) O[h][n] = 0.f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k0 = 0; k0 < nk; k0 += TK) {
        float S[8][8];
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < 8; ++n) S[h][n] = 0.f;
        // ---- the scores
        uint4 kr[4];
        float4 qr[2];
        // lane l: keys (l >> 2) + 8 (a + 8 i), 8 dimensions from 8 (l & 3); q rows (l >> 3) + 4 i of its token, 4 dimensions from 4 (l & 7)
        auto fetch = [&](int dc) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = k0 + (l >> 2) + 8 * (a + 8 * i);
                kr[i] = k < nk ? __ldg((const uint4*) (K + (size_t) k * 256 + dc + 8 * (l & 3))) : z4;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) qr[i] = __ldg((const float4*) (q + ((l >> 3) + 4 * i) * 512 + dc + 4 * (l & 7)));
        };
        fetch(0);
        for (int dc = 0; dc < 256; dc += 32) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f[8];
                h8f(kr[i], f);
                const int g = l & 3, sl = (l >> 2) + 8 * (a + 8 * i);
                turn(f, 2 * g);
#pragma unroll
                for (int j = 0; j < 8; ++j) kb[(8 * g + ((j + 2 * g) & 7)) * 260 + sl] = f[j];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float f[4] = {qr[i].x, qr[i].y, qr[i].z, qr[i].w};
                const int c4 = l & 7, r = 8 * a + (l >> 3) + 4 * i;
                turn(f, c4 >> 1);
#pragma unroll
                for (int j = 0; j < 4; ++j) ab[(4 * c4 + ((j + (c4 >> 1)) & 3)) * 68 + r] = f[j];
            }
            if (dc + 32 < 256) fetch(dc + 32);
            __syncthreads();
            mac8<UN>(ab + 8 * a, kb + 4 * l, S);
        }
        // ---- the tile's softmax, online
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float mt = -1e30f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                S[h][n] = k0 + 4 * l + (n & 3) + 128 * (n >> 2) <= last ? S[h][n] * scale : -INFINITY;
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
        // ---- the output: 32 keys a step, key i of step n: k0 + 4 i + (n & 3) + 128 (n >> 2). Lane l loads columns 8 l .. 8 l + 7 of 4 keys
        uint4 vr[4];
        auto fetchv = [&](int n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = k0 + 4 * (a + 8 * i) + (n & 3) + 128 * (n >> 2);
                vr[i] = k < nk ? __ldg((const uint4*) (V + (size_t) k * 256 + 8 * l)) : z4;
            }
        };
        fetchv(0);
        for (int n = 0; n < 8; ++n) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f[8];
                h8f(vr[i], f);
                const int u = (l >> 2) & 1;
                float* d = kb + (a + 8 * i) * 260 + 8 * l;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 4 * (j ^ u);
                    *(float4*) (d + c) = u ^ j ? make_float4(f[4], f[5], f[6], f[7]) : make_float4(f[0], f[1], f[2], f[3]);
                }
            }
            // this step's terms, and the next ones in their place
            *(float4*) (ab + l * 68 + 8 * a) = make_float4(S[0][0], S[1][0], S[2][0], S[3][0]);
            *(float4*) (ab + l * 68 + 8 * a + 4) = make_float4(S[4][0], S[5][0], S[6][0], S[7][0]);
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int x = 0; x < 7; ++x) S[h][x] = S[h][x + 1];
            if (n < 7) fetchv(n + 1);
            __syncthreads();
            mac8<UN>(ab + 8 * a, kb + 4 * l, O);
        }
    }
    if (tok >= T) return;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float s = ls[h];
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) s += __shfl_xor_sync(0xffffffffu, s, x);
        const float il = 1.f / s;
        const float* gate = q + h * 512 + 256 + 4 * l;
        __half* o = out + (size_t) tok * 2048 + h * 256 + 4 * l;
#pragma unroll
        for (int y = 0; y < 2; ++y)
#pragma unroll
            for (int x = 0; x < 4; ++x) o[128 * y + x] = __float2half_rn(O[h][4 * y + x] * il * sigm(gate[128 * y + x]));
    }
}

// ---------------------------------------------------------------- a window's attention at depth
// The NT tokens of a window over the same K and V rows, read once for all of them (k_w_attn3 reads them once a token: with 5 tokens at
// 30,000 positions 5 times 30 MB a layer). Blocks g of G: tiles g, g + G, ... of 256 keys; WPT warps a token, each with C = 8 / WPT key
// slots a lane (fewer tokens leave threads for more warps). Writes the parts k_w_attn3c adds: part[t][g][head][m, l, o[256]].
template <int C>
__device__ __forceinline__ int slot(int wp, int l, int x) {
    if constexpr (C == 8) return 4 * l + (x & 3) + 128 * (x >> 2);
    else return 32 * C * wp + C * l + x;
}
template <int C, int AS, int UN>
__device__ __forceinline__ void macc(const float* __restrict__ a, const float* __restrict__ b, float (&s)[8][C]) {
#pragma unroll UN
    for (int i = 0; i < 32; ++i) {
        const float4 a0 = *(const float4*) (a + i * AS), a1 = *(const float4*) (a + i * AS + 4);
        const float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float c[C];
        if constexpr (C >= 4) {
#pragma unroll
            for (int y = 0; y < C / 4; ++y) {
                const float4 v = *(const float4*) (b + i * 260 + 128 * y);
                c[4 * y] = v.x, c[4 * y + 1] = v.y, c[4 * y + 2] = v.z, c[4 * y + 3] = v.w;
            }
        } else if constexpr (C == 2) {
            const float2 v = *(const float2*) (b + i * 260);
            c[0] = v.x, c[1] = v.y;
        } else c[0] = b[i * 260];
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < C; ++n) s[h][n] = fmaf(r[h], c[n], s[h][n]);
    }
}
template <int NT, int WPT, int BPS, int UN = 4>
__global__ void __launch_bounds__(32 * NT * WPT, BPS) k_dn_win(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                               const int* __restrict__ ppos, float scale, float* __restrict__ part) {
    constexpr int C = 8 / WPT, NW = NT * WPT, NL = (32 + NW - 1) / NW, AS = NT <= 4 ? 36 : 68, QL = WPT == 1 ? 2 : 1;
    __shared__ __align__(16) float ab[32 * AS];
    __shared__ __align__(16) float kb[32 * 260];
    __shared__ float mx[NW][8];
    const int tid = threadIdx.x, a = tid >> 5, l = tid & 31, t = a / WPT, wp = a % WPT, G = gridDim.x, g0 = blockIdx.x;
    const int last = ppos[0] + t, nk = ppos[0] + NT;
    const float* q = qkv + (size_t) t * 4608;
    float O[8][C], m[8], ls[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -1e30f, ls[h] = 0.f;
#pragma unroll
        for (int n = 0; n < C; ++n) O[h][n] = 0.f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k0 = g0 * TK; k0 < nk; k0 += G * TK) {
        float S[8][C];
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int n = 0; n < C; ++n) S[h][n] = 0.f;
        uint4 kr[NL];
        float4 qr[QL];
        auto fetch = [&](int dc) {
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                const int e = (l >> 2) + 8 * (a + NW * i);
                kr[i] = e < TK && k0 + e < nk ? __ldg((const uint4*) (K + (size_t) (k0 + e) * 256 + dc + 8 * (l & 3))) : z4;
            }
#pragma unroll
            for (int i = 0; i < QL; ++i) {
                const int r = (l >> 3) + 4 * (wp + i);
                if (r < 8) qr[i] = __ldg((const float4*) (q + r * 512 + dc + 4 * (l & 7)));
            }
        };
        fetch(0);
        for (int dc = 0; dc < 256; dc += 32) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                float f[8];
                h8f(kr[i], f);
                const int g = l & 3, e = (l >> 2) + 8 * (a + NW * i);
                turn(f, 2 * g);
                if (e < TK)
#pragma unroll
                    for (int j = 0; j < 8; ++j) kb[(8 * g + ((j + 2 * g) & 7)) * 260 + e] = f[j];
            }
#pragma unroll
            for (int i = 0; i < QL; ++i) {
                float f[4] = {qr[i].x, qr[i].y, qr[i].z, qr[i].w};
                const int c4 = l & 7, r = (l >> 3) + 4 * (wp + i);
                turn(f, c4 >> 1);
                if (r < 8)
#pragma unroll
                    for (int j = 0; j < 4; ++j) ab[(4 * c4 + ((j + (c4 >> 1)) & 3)) * AS + 8 * t + r] = f[j];
            }
            if (dc + 32 < 256) fetch(dc + 32);
            __syncthreads();
            macc<C, AS, UN>(ab + 8 * t, kb + slot<C>(wp, l, 0), S);
        }
        float mt[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float v = -1e30f;
#pragma unroll
            for (int n = 0; n < C; ++n) {
                S[h][n] = k0 + slot<C>(wp, l, n) <= last ? S[h][n] * scale : -INFINITY;
                v = fmaxf(v, S[h][n]);
            }
#pragma unroll
            for (int x = 1; x < 32; x <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, x));
            mt[h] = v;
        }
        if (WPT > 1) {   // the tile's largest score over the token's warps
#pragma unroll
            for (int h = 0; h < 8; ++h)
                if (l == h) mx[a][h] = mt[h];
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int w = 0; w < WPT; ++w) mt[h] = fmaxf(mt[h], mx[t * WPT + w][h]);
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float mn = fmaxf(m[h], mt[h]), corr = __expf(m[h] - mn);
            m[h] = mn;
            float s = ls[h] * corr;
#pragma unroll
            for (int n = 0; n < C; ++n) {
                O[h][n] *= corr;
                S[h][n] = __expf(S[h][n] - mn);
                s += S[h][n];
            }
            ls[h] = s;
        }
        // the output: step n: the 32 keys of slot n % C of the lanes of warp n / C
        uint4 vr[NL];
        auto fetchv = [&](int n) {
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                const int e = a + NW * i, k = k0 + slot<C>(n / C, e, n % C);
                vr[i] = e < 32 && k < nk ? __ldg((const uint4*) (V + (size_t) k * 256 + 8 * l)) : z4;
            }
        };
        fetchv(0);
        for (int n = 0; n < 8; ++n) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                float f[8];
                h8f(vr[i], f);
                const int e = a + NW * i, u = (l >> 2) & 1;
                float* d = kb + e * 260 + 8 * l;
                if (e < 32)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        *(float4*) (d + 4 * (j ^ u)) = u ^ j ? make_float4(f[4], f[5], f[6], f[7]) : make_float4(f[0], f[1], f[2], f[3]);
            }
            if (n / C == wp) {
                *(float4*) (ab + l * AS + 8 * t) = make_float4(S[0][0], S[1][0], S[2][0], S[3][0]);
                *(float4*) (ab + l * AS + 8 * t + 4) = make_float4(S[4][0], S[5][0], S[6][0], S[7][0]);
#pragma unroll
                for (int h = 0; h < 8; ++h)
#pragma unroll
                    for (int x = 0; x + 1 < C; ++x) S[h][x] = S[h][x + 1];
            }
            if (n < 7) fetchv(n + 1);
            __syncthreads();
            macc<C, AS, UN>(ab + 8 * t, kb + slot<C>(wp, l, 0), O);
        }
    }
    float* pp = part + ((size_t) t * G + g0) * 8 * 258;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float s = ls[h];
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) s += __shfl_xor_sync(0xffffffffu, s, x);
        if (l == h) mx[a][h] = s;
#pragma unroll
        for (int n = 0; n < C; ++n) pp[h * 258 + 2 + slot<C>(wp, l, n)] = O[h][n];
    }
    __syncthreads();
    if (wp == 0 && l < 8) {
        float s = 0.f, mh = 0.f;
        for (int w = 0; w < WPT; ++w) s += mx[a + w][l];
#pragma unroll
        for (int h = 0; h < 8; ++h)
            if (l == h) mh = m[h];
        pp[l * 258] = mh, pp[l * 258 + 1] = s;
    }
}

// Positions from which a window takes k_dn_win: below, k_w_attn3's tiles of 32 keys spread better over the blocks (measured: even at
// 2,000 to 3,000 positions, whatever the tokens)
constexpr int DEEP = 2560;

// the shapes measured fastest at 10,000 to 40,000 positions (bench/mb_dense.cu, 23 Dec 2026; us at 40,000, k_w_attn3 in brackets):
// 1 token 144 (289), 2: 162 (542), 3: 189 (799), 4: 227 (1053), 5: 337 (1308)
inline void win(int T, cudaStream_t st, const float* qkv, const __half* K, const __half* V, const int* pos, float scale, float* part) {
    if (T == 1) k_dn_win<1, 4, 2><<<ATT_G, 128, 0, st>>>(qkv, K, V, pos, scale, part);
    else if (T == 2) k_dn_win<2, 2, 2><<<ATT_G, 128, 0, st>>>(qkv, K, V, pos, scale, part);
    else if (T == 3) k_dn_win<3, 2, 2><<<ATT_G, 192, 0, st>>>(qkv, K, V, pos, scale, part);
    else if (T == 4) k_dn_win<4, 1, 2><<<ATT_G, 128, 0, st>>>(qkv, K, V, pos, scale, part);
    else k_dn_win<5, 2, 1><<<ATT_G, 320, 0, st>>>(qkv, K, V, pos, scale, part);
}

}  // namespace dn
}  // namespace q4e

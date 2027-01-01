// dn_kern.cuh: the kernels of engine-dense, an engine for the dense models of the Qwen3.5 family (GGUF architecture qwen35: Qwen3.8-27B) on one,
// two or three Pascal cards: 3 layers of 4 are recurrent (a gated delta net: a state of 128 x 128 a head), 1 of 4 is attention over all
// positions, all have a dense SwiGLU. Every card has a share of the heads, of the hidden units and of the output's words; the partial sums are
// added card to card after each half layer. The model's math is llama.cpp's (src/models/qwen35.cpp, delta-net-base.cpp, MIT), written anew.
// One set of recurrent kernels serves windows of a few tokens and chunks of 2,048: they walk the tokens in order in both.
#pragma once
#include "../../engine-common/src/att.cuh"
#include "../../engine-common/src/prod.cuh"

#include <cstdio>

namespace dn {
using pas::ATILE;
using pas::k_att;
using pas::k_att_out;
using pas::wsum;
// ------------------------------------------------------------------ the model's shape (checked against the GGUF at load)
#ifndef DN_N   // Qwen3.8-27B
#define DN_N 5120
#define DN_FF 17408
#define DN_NVH 48
#define DN_QH 24
#define DN_KVG 4
#define DN_NL 64
#define DN_VOCAB 248320
#endif
constexpr int N = DN_N, NB = N / 32, FF = DN_FF, NL = DN_NL, VOCAB = DN_VOCAB;
constexpr int NKH = 16, NVH = DN_NVH, VPK = NVH / NKH, HS = 128;                      // the recurrent layers: 16 key heads, VPK value heads each, of 128
constexpr int KVG = DN_KVG, HPG = DN_QH / KVG, HD = 256, ROT = 64;                            // attention: KVG key/value groups of HPG query heads of 256
constexpr int RROWS = (2 + 2 * VPK) * HS + 2 * VPK;                                   // a key head's rows of the joined matrix: q k v z, beta, alpha
constexpr int GROWS = HPG * 2 * HD + 2 * HD;                                          // a group's rows: q and its gate, k, v
constexpr int TW = 8, XR = 4, RING = 16;                                              // tokens of a window; exchange slots; positions kept of the recurrent inputs
static_assert(N % 128 == 0 && NVH % NKH == 0 && RING >= 2 * TW, "dn: shape");
using Seg = pas::ASeg<HD>;

__device__ __forceinline__ float block_sum(float v, float* red, int W) {   // the sum over a block's W warps (at most 32), the same on all threads
    v = wsum(v);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = wsum(lane < W ? red[lane] : 0.f);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

// ------------------------------------------------------------------ the exchange: 8-byte words of three sums, each a float of 21 bits (12 of them
// mantissa), and one bit that says "ready": it changes every time a word's place is used again (the host keeps count for each token of each slot).
// All cards add the same rounded parts, a card its own too: the residual stays the same on all, bit by bit
constexpr int XW = (N + 2) / 3, XP = (XW + 1023) / 1024;   // words a token; words a thread
struct Xch {
    int c = 0, nc = 1;
    unsigned long long* send[3] = {};
    const unsigned long long* recv[3] = {};
};
__device__ __forceinline__ uint32_t f21(float v) { return (__float_as_uint(v) + 0x400u) >> 11; }   // to the nearest; half: away from 0
__device__ __forceinline__ float u21(uint32_t u) { return __uint_as_float(u << 11); }
__device__ __forceinline__ unsigned long long x_wait(const volatile unsigned long long* o, unsigned bit) {
    unsigned long long w = *o;
    if ((unsigned) (w >> 63) != bit) {
        const long long t0 = clock64();
        do {
            w = *o;
            if (clock64() - t0 > 30000000000LL) {
                printf("dn: the exchange waits too long\n");
                __trap();
            }
        } while ((unsigned) (w >> 63) != bit);
    }
    return w;
}
// the cards' parts added in the cards' order; x += it (x null: it alone); y = rms(x) nw. Block t: a token of the window; bits: its words' ready bit
__global__ void __launch_bounds__(1024) k_join(const float* __restrict__ part, const Xch X, int slot, unsigned bits, float* __restrict__ x, const float* __restrict__ nw,
                                               float* __restrict__ y, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const unsigned bit = (bits >> t) & 1u;
    const size_t o = (size_t) slot * TW * XW + (size_t) t * XW;
    uint32_t mine[XP][3];
    float v[XP][3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < XP; ++j) {
        const int u = threadIdx.x + 1024 * j;
#pragma unroll
        for (int i = 0; i < 3; ++i) mine[j][i] = 3 * u + i < N ? f21(part[(size_t) t * N + 3 * u + i]) : 0u;
        const unsigned long long w = (unsigned long long) bit << 63 | (unsigned long long) mine[j][2] << 42 | (unsigned long long) mine[j][1] << 21 | mine[j][0];
        for (int c = 0; c < X.nc; ++c)
            if (c != X.c && u < XW) X.send[c][o + u] = w;
    }
#pragma unroll
    for (int j = 0; j < XP; ++j) {
        const int u = threadIdx.x + 1024 * j;
        float full[3] = {0.f, 0.f, 0.f};
        for (int c = 0; c < X.nc && u < XW; ++c) {
            uint32_t p[3] = {mine[j][0], mine[j][1], mine[j][2]};
            if (c != X.c) {
                const unsigned long long w = x_wait(X.recv[c] + o + u, bit);
                p[0] = (uint32_t) w & 0x1FFFFFu, p[1] = (uint32_t) (w >> 21) & 0x1FFFFFu, p[2] = (uint32_t) (w >> 42) & 0x1FFFFFu;
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) full[i] = c ? full[i] + u21(p[i]) : u21(p[i]);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int n = 3 * u + i;
            v[j][i] = 0.f;
            if (n >= N) continue;
            v[j][i] = x ? x[(size_t) t * N + n] + full[i] : full[i];
            if (x) x[(size_t) t * N + n] = v[j][i];
            ss = fmaf(v[j][i], v[j][i], ss);
        }
    }
    const float sc = rsqrtf(block_sum(ss, red, 32) / N + eps);
#pragma unroll
    for (int j = 0; j < XP; ++j)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int n = 3 * (threadIdx.x + 1024 * j) + i;
            if (n < N) y[(size_t) t * N + n] = v[j][i] * sc * nw[n];
        }
}
// y = rms(x) nw, T rows; x copied to x2 when given
__global__ void __launch_bounds__(1024) k_norm(const float* __restrict__ x, float* __restrict__ x2, const float* __restrict__ nw, float* __restrict__ y, int ldy, float eps) {
    constexpr int P = (N + 1023) / 1024;   // the last pass is a short one when N is not a multiple of 1024
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    float v[P], ss = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if constexpr (N % 1024 != 0) { v[j] = 0.f; if (i >= N) continue; }
        v[j] = x[t * N + i];
        if (x2) x2[t * N + i] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red, 32) / N + eps);
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if constexpr (N % 1024 != 0) { if (i >= N) continue; }
        y[t * ldy + i] = v[j] * sc * nw[i];
    }
}

// ------------------------------------------------------------------ the recurrent layers. A card has kc key heads and their VPK value heads each;
// value head u = j kc + h belongs to key head h. The joined product's row of a token: [q: kc x 128][k][v: VPK kc x 128][z: as v][beta: VPK kc][alpha]
struct Gdn {
    int kc;                       // key heads here
    const float *conv, *a, *dt;   // conv [channel][4] (channels in the row's order, q k v); a, dt [VPK kc]
    const float* nrm;             // the output norm's 128
    float* S;                     // the state: [value head][column][row], up to the position the host knows
    float* raw;                   // the convolution's inputs of the last RING positions: [pos % RING][(2 + VPK) kc 128]
    float *pk, *pd, *pg;          // the updates of the last RING positions: k [pos % RING][kc][128], delta [][VPK kc][128], g [][VPK kc]
};
// a token's convolution, activation and norms: q, k [T][kc][128], v [T][VPK kc][128], g and beta [T][VPK kc]. Grid (kc, T), 128 threads.
// keep: the inputs of the chunk's last RING tokens go to raw, k to pk (windows: of all)
__global__ void __launch_bounds__(128) k_gdn_in(const Gdn G, const float* __restrict__ p, int T, int pos, float eps, float* __restrict__ q, float* __restrict__ k,
                                                float* __restrict__ v, float* __restrict__ gb) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, kc = G.kc, vc = VPK * kc, RW = kc * RROWS, CH = (2 + VPK) * kc * HS;
    __shared__ float red[4];
    const float* row = p + (size_t) t * RW;
#pragma unroll
    for (int m = 0; m < 2 + VPK; ++m) {
        const int ch = (m < 2 ? m * kc + h : 2 * kc + (m - 2) * kc + h) * HS + i;
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {   // the oldest first: conv[0] with t - 3
            const int tt = t - 3 + d;
            const float x = tt >= 0 ? p[(size_t) tt * RW + ch] : G.raw[(size_t) ((pos + tt) & (RING - 1)) * CH + ch];
            s = fmaf(x, G.conv[ch * 4 + d], s);
        }
        s = silu(s);
        if (m < 2) {
            const float n = block_sum(s * s, red, 4);
            s *= rsqrtf(n + eps);   // a unit vector
            (m ? k : q)[((size_t) t * kc + h) * HS + i] = s;
        } else v[((size_t) t * vc + (m - 2) * kc + h) * HS + i] = s;
    }
    if (i < VPK) {
        const int u = i * kc + h;
        const float b = row[CH + vc * HS + u], al = row[CH + vc * HS + vc + u] + G.dt[u];
        gb[((size_t) t * vc + u) * 2] = expf((al > 20.f ? al : log1pf(expf(al))) * G.a[u]);
        gb[((size_t) t * vc + u) * 2 + 1] = 1.f / (1.f + expf(-b));
    }
}
// the raw inputs of tokens t0 .. T - 1 kept for the next window's convolution: after k_gdn_in (which reads the older ones)
__global__ void k_gdn_keep(const Gdn G, const float* __restrict__ p, int t0, int T, int pos) {   // grid (channels / 256, T - t0), 256 threads
    const int t = t0 + blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, CH = (2 + VPK) * G.kc * HS;
    if (c < CH) G.raw[(size_t) ((pos + t) & (RING - 1)) * CH + c] = p[(size_t) t * G.kc * RROWS + c];
}
// The state's walk. Grid (value heads, 4): a block has 32 columns of a head's state, a warp 4 of them, a lane 4 rows of each. First the updates
// kept from the last window that became part of the text (positions sp .. pos - 1), then S is stored (it stands at pos), then the T tokens:
// S = g S + k (beta (v - g S'k))', out = S'q / sqrt(128). Their updates are kept (win), or S is stored at the end (a chunk; snap: a copy of S
// as it is before token `at`, for coming back there)
template <bool WIN>
__global__ void __launch_bounds__(256) k_gdn_run(const Gdn G, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                 const float* __restrict__ gb, int sp, int pos, int T, float* __restrict__ out, float* __restrict__ snap, int at) {
    constexpr int C = 4;
    const int u = blockIdx.x, h = u % G.kc, vc = VPK * G.kc, lane = threadIdx.x & 31, c0 = blockIdx.y * 32 + (threadIdx.x >> 5) * C;
    float* Su = G.S + ((size_t) u * HS + c0) * HS;
    float4 s[C];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = ((const float4*) (Su + c * HS))[lane];
    auto up = [&](float4& a, float g, const float4& kk, float d) {
        a.x = fmaf(g, a.x, kk.x * d), a.y = fmaf(g, a.y, kk.y * d), a.z = fmaf(g, a.z, kk.z * d), a.w = fmaf(g, a.w, kk.w * d);
    };
    auto save = [&](float* S0) {
#pragma unroll
        for (int c = 0; c < C; ++c) ((float4*) (S0 + c * HS))[lane] = s[c];
    };
    if (sp < pos) {
        for (int p = sp; p < pos; ++p) {
            const int r = p & (RING - 1);
            const float4 kk = ((const float4*) (G.pk + ((size_t) r * G.kc + h) * HS))[lane];
            const float g = G.pg[(size_t) r * vc + u];
#pragma unroll
            for (int c = 0; c < C; ++c) up(s[c], g, kk, G.pd[((size_t) r * vc + u) * HS + c0 + c]);
        }
        save(Su);
    }
    for (int t = 0; t < T; ++t) {
        if (!WIN && t == at) save(snap + ((size_t) u * HS + c0) * HS);
        const float4 kk = __ldg((const float4*) (k + ((size_t) t * G.kc + h) * HS) + lane), qq = __ldg((const float4*) (q + ((size_t) t * G.kc + h) * HS) + lane);
        const float2 z = __ldg((const float2*) gb + (size_t) t * vc + u);
        const float4 vv = __ldg((const float4*) (v + ((size_t) t * vc + u) * HS + c0));
        float o[C], d[C];
#pragma unroll
        for (int c = 0; c < C; ++c) d[c] = wsum(fmaf(s[c].w, kk.w, fmaf(s[c].z, kk.z, fmaf(s[c].y, kk.y, s[c].x * kk.x))));
#pragma unroll
        for (int c = 0; c < C; ++c) {
            d[c] = ((&vv.x)[c] - z.x * d[c]) * z.y;
            up(s[c], z.x, kk, d[c]);
            o[c] = wsum(fmaf(s[c].w, qq.w, fmaf(s[c].z, qq.z, fmaf(s[c].y, qq.y, s[c].x * qq.x)))) * 0.08838834764831845f;
        }
        if (lane == 0) {
            *(float4*) (out + ((size_t) t * vc + u) * HS + c0) = make_float4(o[0], o[1], o[2], o[3]);
            if (WIN) *(float4*) (G.pd + ((size_t) ((pos + t) & (RING - 1)) * vc + u) * HS + c0) = make_float4(d[0], d[1], d[2], d[3]);
        }
        if (WIN) {
            if (c0 == 0 && u < G.kc) ((float4*) (G.pk + ((size_t) ((pos + t) & (RING - 1)) * G.kc + h) * HS))[lane] = kk;
            if (c0 == 0 && lane == 0) G.pg[(size_t) ((pos + t) & (RING - 1)) * vc + u] = z.x;
        }
    }
    if (!WIN) save(Su);
}
// out = rms(out) norm silu(z): grid (value heads, T), 128 threads
__global__ void __launch_bounds__(128) k_gdn_out(const Gdn G, const float* __restrict__ p, float* __restrict__ o, float eps) {
    __shared__ float red[4];
    const int vc = VPK * G.kc, i = threadIdx.x;
    const size_t at = ((size_t) blockIdx.y * vc + blockIdx.x) * HS + i;
    const float z = p[(size_t) blockIdx.y * G.kc * RROWS + (2 + VPK) * G.kc * HS + blockIdx.x * HS + i], v = o[at];
    o[at] = v * rsqrtf(block_sum(v * v, red, 4) / HS + eps) * G.nrm[i] * silu(z);
}

// ------------------------------------------------------------------ attention over all positions, for a window. A token's row of the joined product:
// [group][q: HPG x (256 q, 256 gate)][k 256][v 256]
__device__ __forceinline__ float rot(const float* v, int i, const float2* cs) {   // the first ROT values turned, i < ROT / 2 with i + ROT / 2; the others stay
    if (i >= ROT) return v[i];
    const int j = i & (ROT / 2 - 1);
    return i < ROT / 2 ? fmaf(v[j], cs[j].x, -v[j + ROT / 2] * cs[j].y) : fmaf(v[j], cs[j].y, v[j + ROT / 2] * cs[j].x);
}
// q, k to unit root mean square times their norm's weights, turned to their positions; k and v kept as f16 (att.cuh says where).
// Blocks (T gc (HPG + 2)): one row of 256
struct Att {
    int gc;                       // groups here
    const float *qn, *kn;         // norms, 256
    __half *K, *V;                // [g][cap][256], the keys in tiles
    int cap;
};
__global__ void __launch_bounds__(256) k_att_in(const Att A, const float* __restrict__ p, int T, int pos, const float2* __restrict__ cs, float eps,
                                                float* __restrict__ q, bool kv_only) {
    __shared__ float v[256], red[8];
    const int R = A.gc * (HPG + 2), t = blockIdx.x / R, r = blockIdx.x % R, g = r / (HPG + 2), h = r % (HPG + 2), i = threadIdx.x;
    if (kv_only && h < HPG) return;
    const float* in = p + ((size_t) t * A.gc + g) * (kv_only ? 2 * HD : GROWS) + (kv_only ? (h - HPG) * HD : h < HPG ? h * 2 * HD : HPG * 2 * HD + (h - HPG) * HD);
    float x = in[i];
    if (h <= HPG) {
        x *= rsqrtf(block_sum(x * x, red, 8) / HD + eps) * (h < HPG ? A.qn : A.kn)[i];
        v[i] = x;
        __syncthreads();
        x = rot(v, i, cs + (size_t) (pos + t) * (ROT / 2));
    }
    if (h < HPG) q[(((size_t) t * A.gc + g) * HPG + h) * HD + i] = x;
    else if (h == HPG) A.K[(size_t) g * A.cap * HD + pas::kat<HD>(pos + t, i)] = __float2half(x);
    else A.V[((size_t) g * A.cap + pos + t) * HD + i] = __float2half(x);
}
// rows of N by position: a window's states kept for the draft layer, and taken back. Grid (N / 256, T), 256 threads
__global__ void k_ring(const float* __restrict__ x, float* __restrict__ ring, int pos, bool in) {   // in: ring[(pos + t) % RING] = x[t], else the way back
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const size_t r = (size_t) ((pos + t) & (RING - 1)) * N + i, o = (size_t) t * N + i;
    if (in) ring[r] = x[o];
    else ((float*) x)[o] = ring[r];
}

// ------------------------------------------------------------------ the words: a row's best of each 1,024 and the sum of e^(l - best) there. The host
// puts the pieces of all cards together: the best word (the lowest id of equals) and its probability
struct Piece {
    float v, s;
    int i;
};
__global__ void __launch_bounds__(256) k_best(const float* __restrict__ lg, int vc, int v0, int np, Piece* __restrict__ out) {   // grid (np, rows)
    const int w0 = blockIdx.x * 1024, id = threadIdx.x, lane = id & 31;
    const float* l = lg + (size_t) blockIdx.y * vc + w0;
    __shared__ float sv[8], ss[8];
    __shared__ int si[8];
    float x[4], v = -INFINITY;
    int i = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int w = id + 256 * k;
        x[k] = w0 + w < vc ? l[w] : -INFINITY;
        if (x[k] > v) v = x[k], i = w;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    if (lane == 0) sv[id >> 5] = v, si[id >> 5] = i;
    __syncthreads();
    v = sv[0], i = si[0];
#pragma unroll
    for (int k = 1; k < 8; ++k)
        if (sv[k] > v || (sv[k] == v && si[k] < i)) v = sv[k], i = si[k];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) s += expf(x[k] - v);
    s = wsum(s);
    if (lane == 0) ss[id >> 5] = s;
    __syncthreads();
    if (id == 0) {
        for (int k = 1; k < 8; ++k) s += ss[k];
        out[(size_t) blockIdx.y * np + blockIdx.x] = Piece{v, s, v0 + w0 + i};
    }
}
}  // namespace dn

// ocr_kern.cuh: the kernels of Unlimited-OCR-2's text model that are not plain products.
//
// Words used here. A page being read has a slot. Its keys and values stand in tiles of 32 positions: the tiles of the picture (up to 60) and a
// ring of 4 with the last 128 tokens. A token reads the ring and at most 12 tiles of the picture, chosen by a small network in each layer (the
// router); with one view of a page (9 tiles) all are read, each with its own bias.
#pragma once
#include "ocr_moe.cuh"

namespace ocr {
constexpr int H = 1280, NH = 10, HD = 128, NL = 12, NE = 64, NPICK = 6, FE = 896, FS = 1792, FD = 6848, NV = 129280;
constexpr int BL = 32, WIN = 128, RING = 4, MAXB = 60, TILES = MAXB + RING, TOPM = 16, TOPK = 12;
constexpr size_t KT = (size_t) NH * BL * HD;   // numbers of a tile in K or in V
constexpr float EPS = 1e-6f, CLAMP = 1e4f;

struct Tok { int slot, id, pos, tok, page, nb; };   // a token of the step: its page's slot, its place in the text, its coordinates, the picture's tiles
struct Pick { int n, tile[TOPK], blk[TOPK]; float bias[TOPK]; };

__device__ __forceinline__ uint16_t to_b16(float f) { const uint32_t u = __float_as_uint(f); return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// rows of the embedding. Grid n, 160 threads
__global__ void __launch_bounds__(160) k_embed(const uint16_t* __restrict__ E, const Tok* __restrict__ t, float* __restrict__ x) {
    const uint4 w = __ldg((const uint4*) (E + (size_t) t[blockIdx.x].id * H) + threadIdx.x);
    float4* o = (float4*) (x + (size_t) blockIdx.x * H) + 2 * threadIdx.x;
    o[0] = make_float4(b16lo(w.x), b16hi(w.x), b16lo(w.y), b16hi(w.y));
    o[1] = make_float4(b16lo(w.z), b16hi(w.z), b16lo(w.w), b16hi(w.w));
}
// x += a (if any); y = x / rms(x) * w. Grid n, 160 threads
__global__ void __launch_bounds__(160) k_add_norm(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ w, float* __restrict__ y) {
    __shared__ float part[5];
    const int d = threadIdx.x;
    float4* px = (float4*) (x + (size_t) blockIdx.x * H) + 2 * d;
    float4 u = px[0], v = px[1];
    if (a) {
        const float4* pa = (const float4*) (a + (size_t) blockIdx.x * H) + 2 * d;
        const float4 p = __ldg(pa), q = __ldg(pa + 1);
        u.x += p.x, u.y += p.y, u.z += p.z, u.w += p.w, v.x += q.x, v.y += q.y, v.z += q.z, v.w += q.w;
        px[0] = u, px[1] = v;
    }
    const float s = warp_sum(u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w + v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if ((d & 31) == 0) part[d >> 5] = s;
    __syncthreads();
    const float r = rsqrtf((part[0] + part[1] + part[2] + part[3] + part[4]) / H + EPS);
    const float4 g = __ldg((const float4*) w + 2 * d), h = __ldg((const float4*) w + 2 * d + 1);
    float4* o = (float4*) (y + (size_t) blockIdx.x * H) + 2 * d;
    o[0] = make_float4(u.x * r * g.x, u.y * r * g.y, u.z * r * g.z, u.w * r * g.w);
    o[1] = make_float4(v.x * r * h.x, v.y * r * h.y, v.z * r * h.z, v.w * r * h.w);
}
// ---- positions: 63 pairs turn with the place in the page, one with the parity of the page
__device__ __forceinline__ void turn(int pair, const float* itok, int tok, int page, float& c, float& s) {
    const float a = pair < 63 ? (float) tok * itok[pair] : (float) (page & 1);
    sincosf(a, &s, &c);
}
__device__ __forceinline__ float turned(const float* v, int d, float c, float s) { return d < 64 ? v[d] * c - v[d + 64] * s : v[d] * c + v[d - 64] * s; }

// scores of a query against the picture's tiles -> the tiles to read and their bias. z [n] scores already times the scale; sorted here
__device__ inline void route(const float* z, int n, int nblk, float floor_, int* pick, float* bias, int& np) {
    int id[TOPM];
    float v[TOPM];
    const int M = min(TOPM, nblk);   // the window of the entmax; places without a candidate count as -1e4
    int m = 0;
    for (int b = 0; b < n; ++b) {
        int j = m < TOPM ? m++ : TOPM - 1;
        if (j == TOPM - 1 && m == TOPM && b >= TOPM && !(z[b] > v[j])) continue;
        while (j > 0 && z[b] > v[j - 1]) v[j] = v[j - 1], id[j] = id[j - 1], --j;
        v[j] = z[b], id[j] = b;
    }
    np = min(m, TOPK);
    if (!m) return;
    // entmax 1.5 over the sorted window
    const float top = v[0];
    float cs = 0.f, cq = 0.f, tau = 0.f;
    int sup = 0;
    float tau1 = 0.f;
    for (int i = 0; i < M; ++i) {
        const float x = ((i < m ? v[i] : -1e4f) - top) * 0.5f, r = (float) (i + 1);
        cs += x, cq += x * x;
        const float mean = cs / r, ss = r * (cq / r - mean * mean), t = mean - sqrtf(fmaxf((1.f - ss) / r, 0.f));
        if (i == 0) tau1 = t;
        if (t <= x) ++sup;
        if (i < sup) tau = t;   // the threshold of the last place inside the support
    }
    if (!sup) tau = tau1;
    float mu = 0.f;
    for (int i = 0; i < np; ++i) {
        const float x = fmaxf((v[i] - top) * 0.5f - tau, 0.f);
        bias[i] = logf(fmaxf(x * x, floor_)), pick[i] = id[i], mu += bias[i];
    }
    mu /= np;
    for (int i = 0; i < np; ++i) bias[i] -= mu;
}
// A writing step, after the product [n][q k v iq ik]: positions, the token's key and value put away, tiles chosen. Grid n, 128 threads
__global__ void __launch_bounds__(HD) k_pos(const float* __restrict__ r, const Tok* __restrict__ tk, const int* __restrict__ tiles, const float* __restrict__ itok, const float* __restrict__ nq,
                                            const float* __restrict__ nk, const float* __restrict__ hc, float scale, float floor_, uint16_t* __restrict__ K, uint16_t* __restrict__ V,
                                            float* __restrict__ kbar, float* __restrict__ ikb, float* __restrict__ qr, Pick* __restrict__ pk) {
    __shared__ float a[HD], z[HD];
    __shared__ float part[4];
    const int i = blockIdx.x, d = threadIdx.x;
    const Tok t = tk[i];
    const float* ri = r + (size_t) i * 4096;
    const int* tl = tiles + (size_t) t.slot * TILES;
    float c, s;
    turn(d & 63, itok, t.tok, t.page, c, s);
    const int rt = tl[MAXB + (t.pos % WIN) / BL], k = t.pos % BL;
    const bool in = t.pos < t.nb * BL;
    const int it = in ? tl[t.pos / BL] : 0;
#pragma unroll 1
    for (int h = 0; h < NH; ++h) {
        qr[((size_t) i * NH + h) * HD + d] = turned(ri + h * HD, d, c, s);
        const uint16_t kv = to_b16(turned(ri + H + h * HD, d, c, s)), vv = to_b16(ri[2 * H + h * HD + d]);
        const size_t ok = (size_t) h * BL * HD + (d >> 3) * 256 + k * 8 + (d & 7), ov = ((size_t) h * BL + k) * HD + d;
        K[rt * KT + ok] = kv, V[rt * KT + ov] = vv;
        if (in) K[it * KT + ok] = kv, V[it * KT + ov] = vv;
    }
    auto normed = [&](const float* v, const float* w) {   // the router's norm, then positions; result in a[]
        const float q = warp_sum(v[d] * v[d]);
        if ((d & 31) == 0) part[d >> 5] = q;
        __syncthreads();
        const float g = rsqrtf((part[0] + part[1] + part[2] + part[3]) / HD + EPS);
        z[d] = fminf(fmaxf(fminf(fmaxf(v[d] * g, -CLAMP), CLAMP) * w[d], -CLAMP), CLAMP);
        __syncthreads();
        const float o = turned(z, d, c, s);
        __syncthreads();
        a[d] = o;
        __syncthreads();
    };
    float* kb = kbar + (size_t) t.slot * MAXB * HD;
    if (in) {   // the picture's last tile is still filling
        float* ib = ikb + (size_t) t.slot * BL * HD;
        normed(ri + 3 * H + HD, nk);
        ib[k * HD + d] = a[d];
        if (k == BL - 1) {   // full: its summary
            __syncthreads();
            if (d < BL) {
                float w = 0.f;
                for (int j = 0; j < HD; ++j) w += (d == k ? a[j] : ib[d * HD + j]) * hc[j];
                z[d] = fminf(fmaxf(w * 0.08838834764831845f, -CLAMP), CLAMP);
            }
            __syncthreads();
            float m = -INFINITY, u = 0.f, o = 0.f;
            for (int j = 0; j < BL; ++j) m = fmaxf(m, z[j]);
            for (int j = 0; j < BL; ++j) { const float e = expf(z[j] - m); u += e, o += e * (j == k ? a[d] : ib[j * HD + d]); }
            kb[(size_t) (t.pos / BL) * HD + d] = o / u;
        }
        __syncthreads();
    }
    normed(ri + 3 * H, nq);
    const int nc = min(t.nb, t.pos / BL - RING + 1);   // tiles that stand wholly before the last 128 tokens
    if (d < nc) {
        float w = 0.f;
        const float4* b = (const float4*) (kb + (size_t) d * HD);
#pragma unroll 4
        for (int j = 0; j < HD / 4; ++j) { const float4 q = b[j]; w += q.x * a[4 * j] + q.y * a[4 * j + 1] + q.z * a[4 * j + 2] + q.w * a[4 * j + 3]; }
        z[d] = fminf(fmaxf(w * 0.08838834764831845f, -CLAMP), CLAMP) * scale;
    }
    __syncthreads();
    if (d == 0) {
        Pick p;
        int np = 0;
        route(z, max(nc, 0), t.pos / BL + 1, floor_, p.blk, p.bias, np);
        p.n = np;
        for (int j = 0; j < np; ++j) p.tile[j] = tl[p.blk[j]];
        pk[i] = p;
    }
}
// Attention of a writing step: a head reads the chosen tiles, each with its bias, and the ring. Grid (NH, n), 128 threads. o [n][H]
__global__ void __launch_bounds__(HD) k_att(const float* __restrict__ qr, const Tok* __restrict__ tk, const int* __restrict__ tiles, const Pick* __restrict__ pk, const uint16_t* __restrict__ K,
                                            const uint16_t* __restrict__ V, float* __restrict__ o) {
    __shared__ float4 q[HD / 4];
    __shared__ float S[TOPK + RING][BL], A[4][HD], part[4];
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x, lane = d & 31, wp = d >> 5;
    const Tok t = tk[i];
    const int np = pk[i].n, nt = np + RING;
    if (d < HD / 4) q[d] = ((const float4*) (qr + ((size_t) i * NH + h) * HD))[d];
    __syncthreads();
    float m = -INFINITY;
#pragma unroll 1
    for (int j = wp; j < nt; j += 4) {
        const bool rem = j < np;
        const int tile = rem ? pk[i].tile[j] : tiles[(size_t) t.slot * TILES + MAXB + j - np];
        const uint4* kp = (const uint4*) (K + tile * KT + (size_t) h * BL * HD) + lane;
        float s = 0.f;
#pragma unroll 1
        for (int c = 0; c < 16; c += 4) {
            uint4 w[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) w[e] = __ldg(kp + (c + e) * 32);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 a = q[2 * (c + e)], b = q[2 * (c + e) + 1];
                s = fmaf(a.x, b16lo(w[e].x), s), s = fmaf(a.y, b16hi(w[e].x), s), s = fmaf(a.z, b16lo(w[e].y), s), s = fmaf(a.w, b16hi(w[e].y), s);
                s = fmaf(b.x, b16lo(w[e].z), s), s = fmaf(b.y, b16hi(w[e].z), s), s = fmaf(b.z, b16lo(w[e].w), s), s = fmaf(b.w, b16hi(w[e].w), s);
            }
        }
        s *= 0.08838834764831845f;
        if (rem) s = pk[i].blk[j] * BL + lane > t.pos - WIN ? -INFINITY : s + pk[i].bias[j];   // a token of the last 128 is read in the ring
        S[j][lane] = s, m = fmaxf(m, s);
    }
    m = warp_max(m);
    if (lane == 0) part[wp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]));
    __syncthreads();
    float sum = 0.f, a[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] = 0.f;
    for (int j = wp; j < nt; j += 4) { const float e = expf(S[j][lane] - m); S[j][lane] = e, sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) part[wp] = sum;
    __syncwarp();
    const int pc = lane & 15, hi = lane >> 4;
#pragma unroll 1
    for (int j = wp; j < nt; j += 4) {
        const int tile = j < np ? pk[i].tile[j] : tiles[(size_t) t.slot * TILES + MAXB + j - np];
        const uint4* vp = (const uint4*) (V + tile * KT + (size_t) h * BL * HD) + lane;
#pragma unroll 1
        for (int c = 0; c < 16; c += 4) {
            uint4 w[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) w[e] = __ldg(vp + (c + e) * 32);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float g = S[j][2 * (c + e) + hi];
                a[0] = fmaf(g, b16lo(w[e].x), a[0]), a[1] = fmaf(g, b16hi(w[e].x), a[1]), a[2] = fmaf(g, b16lo(w[e].y), a[2]), a[3] = fmaf(g, b16hi(w[e].y), a[3]);
                a[4] = fmaf(g, b16lo(w[e].z), a[4]), a[5] = fmaf(g, b16hi(w[e].z), a[5]), a[6] = fmaf(g, b16lo(w[e].w), a[6]), a[7] = fmaf(g, b16hi(w[e].w), a[7]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        a[e] += __shfl_xor_sync(0xffffffffu, a[e], 16);
        if (!hi) A[wp][pc * 8 + e] = a[e];
    }
    __syncthreads();
    o[(size_t) i * H + h * HD + d] = (A[0][d] + A[1][d] + A[2][d] + A[3][d]) / (part[0] + part[1] + part[2] + part[3]);
}
// ---- the experts: who takes which token
// lg [n][64] -> the 6 best and their share. Grid n, 64 threads. cnt [64] must be 0; own [n][6] (expert, place among its tokens)
__global__ void __launch_bounds__(NE) k_pick(const float* __restrict__ lg, int* __restrict__ cnt, int2* __restrict__ own, float* __restrict__ share) {
    __shared__ float p[NE], m[2], u[2];
    const int t = blockIdx.x, e = threadIdx.x;
    const float v = lg[(size_t) t * NE + e];
    p[e] = v;
    const float a = warp_max(v);
    if ((e & 31) == 0) m[e >> 5] = a;
    __syncthreads();
    const float x = expf(v - fmaxf(m[0], m[1])), s = warp_sum(x);
    if ((e & 31) == 0) u[e >> 5] = s;
    int rank = 0;
    for (int j = 0; j < NE; ++j) rank += p[j] > v || (p[j] == v && j < e);
    __syncthreads();
    if (rank < NPICK) own[t * NPICK + rank] = make_int2(e, atomicAdd(cnt + e, 1)), share[t * NPICK + rank] = x / (u[0] + u[1]);
}
// where each expert's tokens start, and its jobs. One block, 64 threads
__global__ void __launch_bounds__(NE) k_offsets(int* __restrict__ cnt, int* __restrict__ off, Jobs* __restrict__ J) {
    if (threadIdx.x) return;
    int a = 0, j = 0;
    for (int e = 0; e < NE; ++e) {
        const int n = cnt[e];
        off[e] = a, J->at[e] = j, a += n;
        for (int k = 0; k < n; k += 16) J->of[j++] = e;
        cnt[e] = 0;
    }
    off[NE] = a, J->at[NE] = j, J->n = j;
}
// the lists. Grid n pairs / 192
__global__ void __launch_bounds__(192) k_place(int pairs, const int2* __restrict__ own, const float* __restrict__ share, const int* __restrict__ off, int* __restrict__ tok, float* __restrict__ wt,
                                               int* __restrict__ where) {
    const int i = blockIdx.x * 192 + threadIdx.x;
    if (i >= pairs) return;
    const int2 o = own[i];
    const int w = off[o.x] + o.y;
    tok[w] = i / NPICK, wt[w] = share[i], where[i] = w;
}
// x += the shared experts' part + the 6 experts'. Grid n, 160 threads
__global__ void __launch_bounds__(160) k_moe_sum(const float* __restrict__ sh, const float* __restrict__ y, const int* __restrict__ where, float* __restrict__ x) {
    const int t = blockIdx.x, d = threadIdx.x;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float4 a = __ldg((const float4*) (sh + (size_t) t * H) + 2 * d + k);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int r = 0; r < NPICK; ++r) { const float4 v = __ldg((const float4*) (y + (size_t) where[t * NPICK + r] * H) + 2 * d + k); s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w; }
        float4* p = (float4*) (x + (size_t) t * H) + 2 * d + k;
        const float4 b = *p;
        *p = make_float4(b.x + a.x + s.x, b.y + a.y + s.y, b.z + a.z + s.z, b.w + a.w + s.w);
    }
}
// r [n][2 F] (gate, up) -> h [n][F]. Grid (F / 128, n)
__global__ void __launch_bounds__(HD) k_glu(const float* __restrict__ r, int F, float* __restrict__ h) {
    const int f = blockIdx.x * HD + threadIdx.x;
    if (f >= F) return;
    const float* p = r + (size_t) blockIdx.y * 2 * F;
    h[(size_t) blockIdx.y * F + f] = silu(p[f]) * p[F + f];
}
// the 4 likeliest words. lg [n][NV]. Grid n, 256 threads. out [n][4]
struct Best { float v[4]; int i[4]; };
__device__ __forceinline__ void put(Best& b, float v, int i) {
    if (!(v > b.v[3])) return;
    int j = 3;
    while (j > 0 && v > b.v[j - 1]) b.v[j] = b.v[j - 1], b.i[j] = b.i[j - 1], --j;
    b.v[j] = v, b.i[j] = i;
}
__global__ void __launch_bounds__(256) k_top(const float* __restrict__ lg, Best* __restrict__ out) {
    __shared__ Best sh[256];
    const float* l = lg + (size_t) blockIdx.x * NV;
    Best b;
#pragma unroll
    for (int j = 0; j < 4; ++j) b.v[j] = -INFINITY, b.i[j] = 0;
    for (int i = threadIdx.x; i < NV; i += 256) put(b, __ldg(l + i), i);
    sh[threadIdx.x] = b;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o)
            for (int j = 0; j < 4; ++j) put(sh[threadIdx.x], sh[threadIdx.x + o].v[j], sh[threadIdx.x + o].i[j]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}

// ---- reading the prompt: P pages of S tokens each, all at once
// after the product [P S][q k v iq ik]: positions; q, k, v [P][NH][S][HD]; the router's [P][S][HD]; keys and values put away. Grid P S, 128 threads
__global__ void __launch_bounds__(HD) k_pf_pos(const float* __restrict__ r, const Tok* __restrict__ tk, int S, const int* __restrict__ tiles, const float* __restrict__ itok,
                                               const float* __restrict__ nq, const float* __restrict__ nk, uint16_t* __restrict__ K, uint16_t* __restrict__ V, float* __restrict__ q,
                                               float* __restrict__ k, float* __restrict__ v, float* __restrict__ iq, float* __restrict__ ik) {
    __shared__ float z[2][HD], part[2][4];
    const int i = blockIdx.x, d = threadIdx.x, p = i / S, j = i % S;
    const Tok t = tk[i];
    const float* ri = r + (size_t) i * 4096;
    const int* tl = tiles + (size_t) t.slot * TILES;
    float c, s;
    turn(d & 63, itok, t.tok, t.page, c, s);
    const bool ring = j >= S - WIN, in = j < t.nb * BL;
    const int rt = tl[MAXB + (j % WIN) / BL], it = in ? tl[j / BL] : 0, kk = j % BL;
#pragma unroll 1
    for (int h = 0; h < NH; ++h) {
        const size_t o = (((size_t) p * NH + h) * S + j) * HD + d;
        const float a = turned(ri + H + h * HD, d, c, s), b = ri[2 * H + h * HD + d];
        q[o] = turned(ri + h * HD, d, c, s), k[o] = a, v[o] = b;
        const uint16_t ka = to_b16(a), va = to_b16(b);
        const size_t ok = (size_t) h * BL * HD + (d >> 3) * 256 + kk * 8 + (d & 7), ov = ((size_t) h * BL + kk) * HD + d;
        if (ring) K[rt * KT + ok] = ka, V[rt * KT + ov] = va;
        if (in) K[it * KT + ok] = ka, V[it * KT + ov] = va;
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) { const float u = ri[3 * H + n * HD + d], w = warp_sum(u * u); if ((d & 31) == 0) part[n][d >> 5] = w; }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const float g = rsqrtf((part[n][0] + part[n][1] + part[n][2] + part[n][3]) / HD + EPS);
        z[n][d] = fminf(fmaxf(fminf(fmaxf(ri[3 * H + n * HD + d] * g, -CLAMP), CLAMP) * (n ? nk : nq)[d], -CLAMP), CLAMP);
    }
    __syncthreads();
    iq[(size_t) i * HD + d] = turned(z[0], d, c, s), ik[(size_t) i * HD + d] = turned(z[1], d, c, s);
}
// the summary of each tile of the prompt. Grid (tiles, P), 128 threads. The keys of the picture's last tile are kept if it is not full yet
__global__ void __launch_bounds__(HD) k_pf_sum(const float* __restrict__ ik, const Tok* __restrict__ tk, int S, const float* __restrict__ hc, float* __restrict__ kbar, float* __restrict__ ikb) {
    __shared__ float z[BL];
    const int b = blockIdx.x, p = blockIdx.y, d = threadIdx.x;
    const Tok t = tk[(size_t) p * S];
    if (b >= t.nb) return;
    const int n = min(BL, S - b * BL);
    const float* k = ik + ((size_t) p * S + b * BL) * HD;
    if (d < n) {
        float w = 0.f;
        for (int j = 0; j < HD; ++j) w += k[d * HD + j] * hc[j];
        z[d] = fminf(fmaxf(w * 0.08838834764831845f, -CLAMP), CLAMP);
    }
    __syncthreads();
    float m = -INFINITY, u = 0.f, o = 0.f;
    for (int j = 0; j < n; ++j) m = fmaxf(m, z[j]);
    for (int j = 0; j < n; ++j) { const float e = expf(z[j] - m); u += e, o += e * k[j * HD + d]; }
    kbar[((size_t) t.slot * MAXB + b) * HD + d] = o / u;
    if (b == t.nb - 1)
        for (int j = 0; j < n; ++j) ikb[((size_t) t.slot * BL + j) * HD + d] = k[j * HD + d];
}
// the bias of each tile for each token of the prompt, -inf where it does not read. Grid P S, 64 threads. bt [P S][64]
__global__ void __launch_bounds__(64) k_pf_route(const float* __restrict__ iq, const Tok* __restrict__ tk, int S, const float* __restrict__ kbar, float scale, float floor_, float* __restrict__ bt) {
    __shared__ float z[64];
    const int i = blockIdx.x, d = threadIdx.x, j = i % S;
    const Tok t = tk[i];
    const int nc = max(0, min(t.nb, j / BL - RING + 1));
    if (d < nc) {
        const float *a = iq + (size_t) i * HD, *b = kbar + ((size_t) t.slot * MAXB + d) * HD;
        float w = 0.f;
        for (int e = 0; e < HD; ++e) w += a[e] * b[e];
        z[d] = fminf(fmaxf(w * 0.08838834764831845f, -CLAMP), CLAMP) * scale;
    }
    bt[(size_t) i * 64 + d] = -INFINITY;
    __syncthreads();
    if (d == 0 && nc) {
        int id[TOPK], np;
        float bi[TOPK];
        route(z, nc, (S + BL - 1) / BL, floor_, id, bi, np);
        for (int e = 0; e < np; ++e) bt[(size_t) i * 64 + id[e]] = bi[e];
    }
}
// scores [P][NH][S (query)][S (key)] -> weights. Grid (NH S, P), 128 threads
__global__ void __launch_bounds__(HD) k_pf_soft(float* __restrict__ sc, int S, const float* __restrict__ bt) {
    __shared__ float part[4];
    const int p = blockIdx.y, h = blockIdx.x / S, j = blockIdx.x % S, d = threadIdx.x;
    float* s = sc + (((size_t) p * NH + h) * S + j) * S;
    const float* b = bt + ((size_t) p * S + j) * 64;
    float m = -INFINITY;
    for (int k = d; k <= j; k += HD) {
        const float v = k > j - WIN ? s[k] : s[k] + b[k / BL];
        s[k] = v, m = fmaxf(m, v);
    }
    m = warp_max(m);
    if ((d & 31) == 0) part[d >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]));
    float u = 0.f;
    for (int k = d; k <= j; k += HD) { const float e = expf(s[k] - m); s[k] = e, u += e; }
    u = warp_sum(u);
    __syncthreads();
    if ((d & 31) == 0) part[d >> 5] = u;
    __syncthreads();
    u = 1.f / (part[0] + part[1] + part[2] + part[3]);
    for (int k = d; k < S; k += HD) s[k] = k <= j ? s[k] * u : 0.f;
}
// [P][NH][S][HD] -> [P S][H]. Grid P S, 128 threads
__global__ void __launch_bounds__(HD) k_pf_join(const float* __restrict__ a, int S, float* __restrict__ o) {
    const int i = blockIdx.x, p = i / S, j = i % S, d = threadIdx.x;
#pragma unroll 1
    for (int h = 0; h < NH; ++h) o[(size_t) i * H + h * HD + d] = a[(((size_t) p * NH + h) * S + j) * HD + d];
}
}  // namespace ocr

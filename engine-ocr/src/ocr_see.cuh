// ocr_see.cuh: the kernels of Unlimited-OCR-2's eyes. Two readers one after the other: SAM ViT-B (12 layers of 768, windows of 14 patches and 4 layers
// that see the whole view, with a bias for the distance in rows and in columns) and CLIP-L (24 layers of 1024), which reads the first one's output.
// Tokens stand row by row, [token][channels], in 32 bits.
#pragma once
#include "ocr_kern.cuh"

namespace ocr {
constexpr int AH = 64;   // dimensions a head, in both

// 8-bit views [v][side][side][3] -> patches [v N][768], channel after channel, from -1 to 1. Grid v N, 256 threads
__global__ void __launch_bounds__(256) k_patches(const uint8_t* __restrict__ im, int side, float* __restrict__ o) {
    const int g = side / 16, N = g * g, v = blockIdx.x / N, t = blockIdx.x % N, y = t / g * 16 + (threadIdx.x >> 4), x = t % g * 16 + (threadIdx.x & 15);
    const uint8_t* p = im + (((size_t) v * side + y) * side + x) * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) o[(size_t) blockIdx.x * 768 + c * 256 + threadIdx.x] = p[c] * (2.f / 255.f) - 1.f;
}
// x += a + ab (if any); y = layer norm of x, times w plus b. Rows of D (a multiple of 4) numbers. Grid rows, 128 threads
__global__ void __launch_bounds__(128) k_add_ln(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ ab, int D, float eps, const float* __restrict__ w, const float* __restrict__ b,
                                                float* __restrict__ y) {
    __shared__ float part[4];
    float4* px = (float4*) (x + (size_t) blockIdx.x * D);
    const int n = D / 4, t = threadIdx.x;
    auto all = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if ((t & 31) == 0) part[t >> 5] = v;
        __syncthreads();
        return (part[0] + part[1] + part[2] + part[3]) / D;
    };
    float4 u[2];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + j * 128;
        u[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i >= n) continue;
        u[j] = px[i];
        if (a) {
            const float4 p = __ldg((const float4*) (a + (size_t) blockIdx.x * D) + i), q = __ldg((const float4*) ab + i);
            u[j].x += p.x + q.x, u[j].y += p.y + q.y, u[j].z += p.z + q.z, u[j].w += p.w + q.w;
            px[i] = u[j];
        }
        s += u[j].x + u[j].y + u[j].z + u[j].w;
    }
    if (!y) return;
    const float m = all(s);
    s = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (t + j * 128 < n) { const float p = u[j].x - m, q = u[j].y - m, r = u[j].z - m, k = u[j].w - m; s += p * p + q * q + r * r + k * k; }
    const float g = rsqrtf(all(s) + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + j * 128;
        if (i >= n) continue;
        const float4 p = __ldg((const float4*) w + i), q = __ldg((const float4*) b + i);
        ((float4*) (y + (size_t) blockIdx.x * D))[i] = make_float4((u[j].x - m) * g * p.x + q.x, (u[j].y - m) * g * p.y + q.y, (u[j].z - m) * g * p.z + q.z, (u[j].w - m) * g * p.w + q.w);
    }
}
// the token of a view that stands at place t of window w (windows of ws x ws over a grid of g x g; -1: past the edge). g = 0: no windows
__device__ __forceinline__ int seat(int g, int ws, int w, int t) {
    if (!g) return t;
    const int nw = (g + ws - 1) / ws, y = w / nw * ws + t / ws, x = w % nw * ws + t % ws;
    return y < g && x < g ? y * g + x : -1;
}
// [v N][3][NH][64] + bias -> q, k, v [view][window][head][T][64]. Grid (T, views x windows), NH x 64 / 4 threads
__global__ void k_heads(const float* __restrict__ r, const float* __restrict__ bias, int N, int g, int ws, int nw, int T, int nh, float* __restrict__ q, float* __restrict__ k, float* __restrict__ v) {
    const int t = blockIdx.x, W = blockIdx.y, s = seat(g, ws, W % nw, t), h = threadIdx.x >> 4, d = threadIdx.x & 15, D = nh * AH;
    float* o[3] = {q, k, v};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        float4 a = __ldg((const float4*) (bias + i * D) + threadIdx.x);
        if (s >= 0) { const float4 b = __ldg((const float4*) (r + ((size_t) (W / nw) * N + s) * 3 * D + i * D) + threadIdx.x); a.x += b.x, a.y += b.y, a.z += b.z, a.w += b.w; }
        ((float4*) (o[i] + (((size_t) W * nh + h) * T + t) * AH))[d] = a;
    }
}
// back: [view][window][head][T][64] -> [v N][D]. Grid (T, views x windows)
__global__ void k_unheads(const float* __restrict__ a, int N, int g, int ws, int nw, int T, int nh, float* __restrict__ o) {
    const int t = blockIdx.x, W = blockIdx.y, s = seat(g, ws, W % nw, t), h = threadIdx.x >> 4, d = threadIdx.x & 15;
    if (s >= 0) ((float4*) (o + ((size_t) (W / nw) * N + s) * nh * AH))[threadIdx.x] = __ldg((const float4*) (a + (((size_t) W * nh + h) * T + t) * AH) + d);
}
// The bias for distances: for the ws queries of a row (DIR 0) or of a column (DIR 1), q . R[own - key + ws - 1] for the ws keys' rows or columns.
// q [B][ws ws][64], o [B][ws ws][2 ws]. Grid (ws, B), 256 threads
template <int DIR>
__global__ void __launch_bounds__(256) k_rel(const float* __restrict__ q, const float* __restrict__ R, int ws, float* __restrict__ o) {
    __shared__ float4 r[64][16];
    const int c = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < ws * 16; i += 256) r[i >> 4][i & 15] = __ldg((const float4*) (R + (c - (i >> 4) + ws - 1) * AH) + (i & 15));
    __syncthreads();
    const float* qb = q + (size_t) blockIdx.y * ws * ws * AH;
    float* ob = o + (size_t) blockIdx.y * ws * ws * 2 * ws;
    for (int i = t >> 4; i < ws; i += 16) {   // 16 threads a query: each 4 dimensions, for all keys in turn
        const int s = DIR ? i * ws + c : c * ws + i;
        const float4 a = __ldg((const float4*) (qb + (size_t) s * AH) + (t & 15));
        for (int k = 0; k < ws; ++k) {
            const float4 b = r[k][t & 15];
            float z = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
#pragma unroll
            for (int j = 8; j; j >>= 1) z += __shfl_xor_sync(0xffffffffu, z, j);
            if ((t & 15) == 0) ob[(size_t) s * 2 * ws + DIR * ws + k] = z;
        }
    }
}
// scores [B][T][T] + the bias of distances (rel, or null) -> softmax. Grid (T, B), 128 threads
__global__ void __launch_bounds__(128) k_see_soft(float* __restrict__ S, int T, const float* __restrict__ rel, int ws) {
    __shared__ float e[128], part[4];
    const int t = threadIdx.x;
    float* s = S + ((size_t) blockIdx.y * T + blockIdx.x) * T;
    if (rel) {
        if (t < 2 * ws) e[t] = rel[((size_t) blockIdx.y * T + blockIdx.x) * 2 * ws + t];
        __syncthreads();
    }
    float m = -INFINITY;
    for (int k = t; k < T; k += 128) {
        float v = s[k];
        if (rel) s[k] = v = v + e[k / ws] + e[ws + k % ws];
        m = fmaxf(m, v);
    }
    m = warp_max(m);
    if ((t & 31) == 0) part[t >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]));
    float u = 0.f;
    for (int k = t; k < T; k += 128) { const float v = expf(s[k] - m); s[k] = v, u += v; }
    u = warp_sum(u);
    __syncthreads();
    if ((t & 31) == 0) part[t >> 5] = u;
    __syncthreads();
    u = 1.f / (part[0] + part[1] + part[2] + part[3]);
    for (int k = t; k < T; k += 128) s[k] *= u;
}
// The same, for the one-pass attention below: q in 32 bits as before; k and v in 16 [view][window][head][cap][64], cap = T up to a multiple of 128: values row
// by row, keys in tiles of 32, [tile][8 dimensions of 64][key][8]; zeros from T to cap. Grid (cap, views x windows), NH x 64 / 4 threads
__global__ void k_heads16(const float* __restrict__ r, const float* __restrict__ bias, int N, int g, int ws, int nw, int T, int nh, float* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = blockIdx.x, W = blockIdx.y, s = seat(g, ws, W % nw, t), h = threadIdx.x >> 4, d = threadIdx.x & 15, D = nh * AH, cap = (T + 127) & ~127;
    const size_t o = ((size_t) W * nh + h) * cap * AH;
    ushort4 *kp = (ushort4*) (k + o + (size_t) (t >> 5) * 32 * AH + (d >> 1) * 256 + (t & 31) * 8 + (d & 1) * 4), *vp = (ushort4*) (v + o + (size_t) t * AH + d * 4);
    if (t >= T) { *kp = *vp = make_ushort4(0, 0, 0, 0); return; }
    float4 e[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        e[i] = __ldg((const float4*) (bias + i * D) + threadIdx.x);
        if (s >= 0) { const float4 b = __ldg((const float4*) (r + ((size_t) (W / nw) * N + s) * 3 * D + i * D) + threadIdx.x); e[i].x += b.x, e[i].y += b.y, e[i].z += b.z, e[i].w += b.w; }
    }
    ((float4*) (q + (((size_t) W * nh + h) * T + t) * AH))[d] = e[0];
    *kp = make_ushort4(to_b16(e[1].x), to_b16(e[1].y), to_b16(e[1].z), to_b16(e[1].w));
    *vp = make_ushort4(to_b16(e[2].x), to_b16(e[2].y), to_b16(e[2].z), to_b16(e[2].w));
}
// Attention in one pass, no table of scores in memory (a whole view would need 800 MB a layer, written once and read twice). Warps work in pairs, as in
// engine-common's att.cuh: the first scores QW queries against 128 keys, a lane 4 whole keys, adds the bias of distances, and leaves the terms
// e^(score - best so far) in shared memory; the second adds up the values with the terms of the 128 keys before, a lane 8 dimensions.
// Grid (T / (QW NP), B), 64 NP threads. o [B][T][64]
template <int QW, int NP>
__global__ void __launch_bounds__(64 * NP) k_see_att(const float* __restrict__ q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, int T, const float* __restrict__ rel, int ws, float* __restrict__ o) {
    __shared__ float4 QS[NP][QW][16];
    __shared__ float RS[NP * QW][128];
    __shared__ float4 ES[2][NP][QW][32];   // the terms of keys j, j + 32, j + 64, j + 96
    __shared__ float FS[2][NP][QW], SS[NP][QW];
    const int tid = threadIdx.x, lane = tid & 31, pr = tid >> 6, cap = (T + 127) & ~127, nt = cap / 128, q0 = blockIdx.x * QW * NP;
    const size_t b = blockIdx.y;
    for (int i = tid; i < NP * QW * 16; i += 64 * NP) {
        const int t = q0 + i / 16;
        QS[i / 16 / QW][i / 16 % QW][i % 16] = t < T ? __ldg((const float4*) (q + (b * T + t) * AH) + i % 16) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (rel)
        for (int i = tid; i < NP * QW * 2 * ws; i += 64 * NP) { const int j = i / (2 * ws), t = q0 + j; RS[j][i % (2 * ws)] = t < T ? __ldg(rel + (b * T + t) * 2 * ws + i % (2 * ws)) : 0.f; }
    __syncthreads();
    if (!(tid & 32)) {
        const uint4* kp = (const uint4*) (K + b * cap * AH) + lane;
        float m[QW], sum[QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) m[i] = -1e30f, sum[i] = 0.f;
        uint4 n[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) n[j] = __ldg(kp + j * 256);
#pragma unroll 1
        for (int it = 0; it <= nt; ++it) {
            if (it < nt) {
                float s[QW][4];
#pragma unroll
                for (int i = 0; i < QW; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll 1
                for (int c = 0; c < 8; ++c) {
                    float w[4][8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j][0] = b16lo(n[j].x), w[j][1] = b16hi(n[j].x), w[j][2] = b16lo(n[j].y), w[j][3] = b16hi(n[j].y);
                        w[j][4] = b16lo(n[j].z), w[j][5] = b16hi(n[j].z), w[j][6] = b16lo(n[j].w), w[j][7] = b16hi(n[j].w);
                    }
                    const uint4* nx = c < 7 ? kp + it * 1024 + (c + 1) * 32 : kp + min(it + 1, nt - 1) * 1024;
#pragma unroll
                    for (int j = 0; j < 4; ++j) n[j] = __ldg(nx + j * 256);
#pragma unroll
                    for (int i = 0; i < QW; ++i) {
                        const float4 a = QS[pr][i][2 * c], e = QS[pr][i][2 * c + 1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float z = s[i][j];
                            z = fmaf(a.x, w[j][0], z), z = fmaf(a.y, w[j][1], z), z = fmaf(a.z, w[j][2], z), z = fmaf(a.w, w[j][3], z);
                            z = fmaf(e.x, w[j][4], z), z = fmaf(e.y, w[j][5], z), z = fmaf(e.z, w[j][6], z), z = fmaf(e.w, w[j][7], z);
                            s[i][j] = z;
                        }
                    }
                }
                int kh[4], kw[4];
                bool in[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { const int k = it * 128 + j * 32 + lane; in[j] = k < T; if (rel) kh[j] = min(k / ws, ws - 1), kw[j] = ws + k % ws; }
#pragma unroll
                for (int i = 0; i < QW; ++i) {
                    float t = -1e30f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float z = s[i][j] * 0.125f;
                        if (rel) z += RS[pr * QW + i][kh[j]] + RS[pr * QW + i][kw[j]];
                        s[i][j] = z = in[j] ? z : -1e30f, t = fmaxf(t, z);
                    }
                    t = fmaxf(m[i], warp_max(t));
                    const float f = expf(m[i] - t);
                    m[i] = t;
                    const float4 e = make_float4(expf(s[i][0] - t), expf(s[i][1] - t), expf(s[i][2] - t), expf(s[i][3] - t));
                    sum[i] = sum[i] * f + e.x + e.y + e.z + e.w;
                    ES[it & 1][pr][i][lane] = e;
                    if (lane == 0) FS[it & 1][pr][i] = f;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < QW; ++i) { const float z = warp_sum(sum[i]); if (lane == 0) SS[pr][i] = 1.f / z; }
        __syncthreads();
    } else {
        const int g = lane >> 3;   // this lane has the keys g, g + 4, ... of each 32
        const uint4* vp = (const uint4*) (V + (b * cap + g) * AH) + (lane & 7);
        float a[QW][8];
#pragma unroll
        for (int i = 0; i < QW; ++i)
#pragma unroll
            for (int d = 0; d < 8; ++d) a[i][d] = 0.f;
        uint4 n[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) n[j] = __ldg(vp + j * 256);
#pragma unroll 1
        for (int it = 0; it <= nt; ++it) {
            if (it) {
                const int u = it - 1;
#pragma unroll
                for (int i = 0; i < QW; ++i) {
                    const float f = FS[u & 1][pr][i];
#pragma unroll
                    for (int d = 0; d < 8; ++d) a[i][d] *= f;
                }
#pragma unroll 1
                for (int c = 0; c < 8; ++c) {
                    float w[4][8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j][0] = b16lo(n[j].x), w[j][1] = b16hi(n[j].x), w[j][2] = b16lo(n[j].y), w[j][3] = b16hi(n[j].y);
                        w[j][4] = b16lo(n[j].z), w[j][5] = b16hi(n[j].z), w[j][6] = b16lo(n[j].w), w[j][7] = b16hi(n[j].w);
                    }
                    const uint4* nx = c < 7 ? vp + u * 1024 + (c + 1) * 32 : vp + min(u + 1, nt - 1) * 1024;
#pragma unroll
                    for (int j = 0; j < 4; ++j) n[j] = __ldg(nx + j * 256);
#pragma unroll
                    for (int i = 0; i < QW; ++i) {
                        const float4 e = ES[u & 1][pr][i][4 * c + g];
#pragma unroll
                        for (int d = 0; d < 8; ++d) a[i][d] = fmaf(e.x, w[0][d], fmaf(e.y, w[1][d], fmaf(e.z, w[2][d], fmaf(e.w, w[3][d], a[i][d]))));
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const int t = q0 + pr * QW + i;
            const float z = SS[pr][i];
#pragma unroll
            for (int d = 0; d < 8; ++d) { a[i][d] += __shfl_xor_sync(0xffffffffu, a[i][d], 16); a[i][d] = (a[i][d] + __shfl_xor_sync(0xffffffffu, a[i][d], 8)) * z; }
            if (lane < 8 && t < T) { float4* p = (float4*) (o + (b * T + t) * AH) + 2 * lane; p[0] = make_float4(a[i][0], a[i][1], a[i][2], a[i][3]), p[1] = make_float4(a[i][4], a[i][5], a[i][6], a[i][7]); }
        }
    }
}
// what stands between the two halves of a layer's last part: GELU (Q 0) or x sigmoid(1.702 x) (Q 1), after the bias. Grid (D / 256, rows)
template <int Q>
__global__ void __launch_bounds__(256) k_gelu(float* __restrict__ x, const float* __restrict__ b, int D) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float* p = x + (size_t) blockIdx.y * D + i;
    const float v = *p + __ldg(b + i);
    *p = Q ? v / (1.f + expf(-1.702f * v)) : 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}
// the 3 x 3 neighbours of each place, for a convolution made as a product: [v][g][g][C] -> [v][g / st][g / st][C][9]. Grid (v places, C / 64), 64 threads
__global__ void __launch_bounds__(64) k_near(const float* __restrict__ x, int g, int C, int st, float* __restrict__ o) {
    const int go = g / st, n = go * go, v = blockIdx.x / n, p = blockIdx.x % n, c = blockIdx.y * 64 + threadIdx.x;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int y = p / go * st + i / 3 - 1, u = p % go * st + i % 3 - 1;
        o[((size_t) blockIdx.x * C + c) * 9 + i] = y >= 0 && y < g && u >= 0 && u < g ? __ldg(x + (((size_t) v * g + y) * g + u) * C + c) : 0.f;
    }
}
// CLIP's input: its own token, then the first reader's output; plus positions. x [v][1 + n][1024]. Grid (1 + n, v), 256 threads
__global__ void __launch_bounds__(256) k_clip_in(const float* __restrict__ s, const float* __restrict__ cls, const float* __restrict__ pos, int n, float* __restrict__ x) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float4 a = t ? __ldg((const float4*) (s + ((size_t) blockIdx.y * n + t - 1) * 1024) + i) : __ldg((const float4*) cls + i), b = __ldg((const float4*) (pos + (size_t) t * 1024) + i);
    ((float4*) (x + ((size_t) blockIdx.y * (n + 1) + t) * 1024))[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// both outputs side by side: [v][n][CLIP 1024, SAM 1024]. Grid (n, v), 256 threads
__global__ void __launch_bounds__(256) k_both(const float* __restrict__ x, const float* __restrict__ s, int n, float* __restrict__ o) {
    const size_t t = (size_t) blockIdx.y * n + blockIdx.x;
    float4* p = (float4*) (o + t * 2048);
    p[threadIdx.x] = __ldg((const float4*) (x + (t + blockIdx.y + 1) * 1024) + threadIdx.x), p[256 + threadIdx.x] = __ldg((const float4*) (s + t * 1024) + threadIdx.x);
}
// The tokens of a page from those of its views: w x h tiles as one picture, a row's end after each row, then the whole view, then the end mark.
// f [tokens][1280] (tiles first, side a tile, sg a side of the whole view), b the projector's bias. Grid tokens, 160 threads
__global__ void __launch_bounds__(160) k_page(const float* __restrict__ f, const float* __restrict__ b, int w, int h, int side, int sg, const float* __restrict__ nl, const float* __restrict__ sep, float* __restrict__ o) {
    const int W = w * side, nt = w * h > 1 ? h * side * (W + 1) : 0, t = blockIdx.x;
    int s = -1;   // the token of f; -1 a row's end, -2 the end
    if (t < nt) { const int y = t / (W + 1), x = t % (W + 1); if (x < W) s = ((y / side * w + x / side) * side + y % side) * side + x % side; }
    else if (t < nt + sg * (sg + 1)) { const int k = t - nt, y = k / (sg + 1), x = k % (sg + 1); if (x < sg) s = (nt ? w * h * side * side : 0) + y * sg + x; }
    else s = -2;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = 2 * threadIdx.x + k;
        float4 v = __ldg((const float4*) (s == -1 ? nl : s == -2 ? sep : f + (size_t) s * H) + i);
        if (s >= 0) { const float4 c = __ldg((const float4*) b + i); v.x += c.x, v.y += c.y, v.z += c.z, v.w += c.w; }
        ((float4*) (o + (size_t) t * H))[i] = v;
    }
}
}  // namespace ocr

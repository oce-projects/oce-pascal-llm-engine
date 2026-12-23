// q4e_small.cuh: the exact-T windows' kernels with less code (22 Dec 2026). A window runs ~17 kernels in turn, ~111 KB of code at T 3,
// and an SM keeps ~32 KB of it: every launch reads its code again, and from memory, not from L2, since the experts' weights went
// through L2 meanwhile (bench/mb_switch.cu: 3.3 us a launch for 5.6 KB of code, 6.9 us for 10.9 KB). Here the long unrolled loops are
// loops, the next pass's weights loaded before the current pass is summed. The same sums in the same order: the same bits.
#pragma once
#include <type_traits>

#include "q4e_win.cuh"

namespace q4e {

// poll a window exchange's 8-byte word until its counter is `want` (one copy of the wait's code)
__device__ __noinline__ unsigned long long x8_wait(const volatile unsigned long long* p, unsigned want) {
    const long long t0 = clock64();
    unsigned long long w;
    while ((unsigned) ((w = *p) >> 32) != want)
        if (clock64() - t0 > 30000000000LL) {
            printf("q4e: window exchange %u (8-byte words) waits too long\n", want - 1);
            __trap();
        }
    return w;
}
// k_w_xchg8 for a window of exactly TT tokens
template <int TT>
__global__ void __launch_bounds__(1024) k_xchg8_s(const float* __restrict__ part, unsigned long long* slot, const unsigned long long* other, unsigned* cnt,
                                                  float* __restrict__ full, int c) {
    constexpr int NI = TT * N / 1024;
    const unsigned k = cnt[0], want = k + 1;
    const size_t at = (size_t) (k % XR) * TMAX * N + threadIdx.x;
    float mine[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) mine[j] = part[j * 1024 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < NI; ++j) slot[at + j * 1024] = ((unsigned long long) want << 32) | __float_as_uint(mine[j]);
    const volatile unsigned long long* o = other + at;
    unsigned long long w[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) w[j] = o[j * 1024];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        if ((unsigned) (w[j] >> 32) != want) w[j] = x8_wait(o + j * 1024, want);
        const float theirs = __uint_as_float((unsigned) w[j]);
        full[j * 1024 + threadIdx.x] = c == 0 ? mine[j] + theirs : theirs + mine[j];
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = want;
}

// the exchange and k_w_combine in one launch, blocks (4, tokens): a block takes 512 columns of a token, puts and gets them, adds them to
// the 4 streams and makes their 8 sums of squares; the last block to finish (done) moves the exchange's counter. The same bits.
// A slot is 4 bytes, the value alone (half the bytes of the 8-byte words): it holds X4_NONE, a NaN no sum makes, until the other card
// writes it, and its reader puts X4_NONE back. A card is at most one exchange ahead, so with XR >= 3 no value lands before that
constexpr int XCB = 4;   // blocks a token
constexpr unsigned X4_NONE = 0xFFFFFFFFu;   // (the cards' own NaN is 0x7FFFFFFF)
static_assert(XR >= 3, "k_xchgc_s: a slot must be read and emptied before its next value");
__global__ void __launch_bounds__(N / XCB) k_xchgc_s(const float* __restrict__ part, float* slot, volatile unsigned* other, unsigned* cnt,
                                                     unsigned* done, int c, float* __restrict__ res, const float* __restrict__ li, float* __restrict__ sqp) {
    constexpr int NT = N / XCB, NCH = NT / 256;
    const unsigned k = cnt[0];
    const int t = blockIdx.y, i = blockIdx.x * NT + threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t at = (size_t) (k % XR) * TMAX * N + t * N + i;
    const float mine = part[t * N + i];
    slot[at] = mine;
    float rv[HC], sg[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) rv[s] = res[t * D + s * N + i], sg[s] = li[t * (LR + HC) + LR + s];
    unsigned w;
    const long long t0 = clock64();
    while ((w = other[at]) == X4_NONE)
        if (clock64() - t0 > 30000000000LL) {
            printf("q4e: window exchange %u (4-byte slots) waits too long\n", k);
            __trap();
        }
    other[at] = X4_NONE;
    const float theirs = __uint_as_float(w);
    const float full = c == 0 ? mine + theirs : theirs + mine;
    __shared__ float parts[HC * NCH][8];   // [stream, 256-value chunk][warp of the chunk]
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float r = rv[s] + full * 2.f * sigm(sg[s]);
        res[t * D + s * N + i] = r;
        const float v = warp_sum(r * r);
        if (lane == 0) parts[s * NCH + (warp >> 3)][warp & 7] = v;
    }
    __syncthreads();
    if (warp < HC * NCH) {   // warp b: chunk b's 8 warp sums (block_sum's last step)
        const float sm = warp_sum(lane < 8 ? parts[warp][lane] : 0.f);
        if (lane == 0) sqp[t * 32 + (warp / NCH) * (N / 256) + blockIdx.x * NCH + warp % NCH] = sm;
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1) *done = 0, cnt[0] = k + 1;
}

// one card (Q4E_ONE_CARD=1): both halves' partial sums in one launch, which starts when both are there (the graph's edges), so nothing waits
// on the card: k_xchgc_s's sums and squares, for both halves' residuals. Blocks (4, windows' rows); rows past pT's count: nothing
__global__ void __launch_bounds__(N / XCB) k_join_s(const float* __restrict__ p0, const float* __restrict__ p1, const float* __restrict__ li,
                                                    float* __restrict__ res0, float* __restrict__ res1, float* __restrict__ sqp0, float* __restrict__ sqp1,
                                                    const int* __restrict__ pT) {
    constexpr int NT = N / XCB, NCH = NT / 256;
    const int t = blockIdx.y, i = blockIdx.x * NT + threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (t >= pT[0]) return;
    const float full = p0[t * N + i] + p1[t * N + i];
    __shared__ float parts[HC * NCH][8];   // [stream, 256-value chunk][warp of the chunk]
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float r = res0[t * D + s * N + i] + full * 2.f * sigm(li[t * (LR + HC) + LR + s]);
        res0[t * D + s * N + i] = r;
        res1[t * D + s * N + i] = r;
        const float v = warp_sum(r * r);
        if (lane == 0) parts[s * NCH + (warp >> 3)][warp & 7] = v;
    }
    __syncthreads();
    if (warp < HC * NCH) {
        const float sm = warp_sum(lane < 8 ? parts[warp][lane] : 0.f);
        const int at = t * 32 + (warp / NCH) * (N / 256) + blockIdx.x * NCH + warp % NCH;
        if (lane == 0) sqp0[at] = sm, sqp1[at] = sm;
    }
}
// the same for a token alone (step()): both halves' full sums
__global__ void k_join1(const float* __restrict__ p0, const float* __restrict__ p1, float* __restrict__ full0, float* __restrict__ full1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) full0[i] = full1[i] = p0[i] + p1[i];
}
// k_fold_tok on one card: both halves' argmax rows are there
__global__ void k_fold_tok1(const float* __restrict__ am0, const float* __restrict__ am1, int T, int* __restrict__ tok) {
    const int t = threadIdx.x;
    if (t < T) tok[t] = __float_as_int(am1[2 * t] > am0[2 * t] ? am1[2 * t + 1] : am0[2 * t + 1]);
}

__device__ __forceinline__ void s8x16(const int4& w, float* f) {
    const float4 a = s8x4((uint32_t) w.x), b = s8x4((uint32_t) w.y), c = s8x4((uint32_t) w.z), d = s8x4((uint32_t) w.w);
    f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
    f[8] = c.x, f[9] = c.y, f[10] = c.z, f[11] = c.w, f[12] = d.x, f[13] = d.y, f[14] = d.z, f[15] = d.w;
}

// k_hcB<TT, CPB>: the four streams in a loop
template <int TT, int CPB>
__global__ void __launch_bounds__(CPB * 8) k_hcB_s(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                   const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                                   const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8;
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int part = threadIdx.x & 7, i = blockIdx.x * CPB + (threadIdx.x >> 3);
    int4 n0, n1;
    float nsc, nw = 0.f, nr[TT];
    auto load = [&](int s4) {   // stream s4's weights and, on part 0, its res and w
        const size_t row = (size_t) (s4 * N + i);
        const int8_t* wr = q + row * LR + 32 * part;
        n0 = __ldg((const int4*) wr), n1 = __ldg((const int4*) (wr + 16));
        nsc = __half2float(d[row * (LR >> 5) + part]);
        if (part == 0) {
            nw = w[row];
#pragma unroll
            for (int t = 0; t < TT; ++t) nr[t] = res[t * D + row];
        }
    };
    load(0);
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * LR; e += CPB * 8) {
        const int t = e / LR, k = e % LR;
        const float* p = lip + (size_t) t * (LR + HC) + k;
        lo[t * LP + k + 4 * (k >> 5)] = silu(((p[0] + p[PS]) + p[2 * PS]) + p[3 * PS]);
    }
    if (threadIdx.x < TT * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0) {
            const float* p = lip + (size_t) t * (LR + HC) + LR + s;
            li[(size_t) t * (LR + HC) + LR + s] = ((p[0] + p[PS]) + p[2 * PS]) + p[3 * PS];
        }
    }
    __syncthreads();
    float m[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = 0.f;
#pragma unroll 1
    for (int s4 = 0; s4 < HC; ++s4) {
        float wf[32], rv[TT];
        s8x16(n0, wf), s8x16(n1, wf + 16);
        const float sc = nsc, wc = nw;
#pragma unroll
        for (int t = 0; t < TT; ++t) rv[t] = nr[t];
        if (s4 < HC - 1) load(s4 + 1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* lv = lo + t * LP + 36 * part;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 x4 = *(const float4*) (lv + l);
                a += wf[l] * x4.x;
                a += wf[l + 1] * x4.y;
                a += wf[l + 2] * x4.z;
                a += wf[l + 3] * x4.w;
            }
            float v = sc * a;
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            if (part == 0) m[t] += rv[t] * rsq[t * HC + s4] * wc * sigm(v);
        }
    }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) mixed[t * N + i] = m[t] * (1.f / HC);
}

// RW rows' 512-column chunks in a loop, for k_gq8_s and k_hcA_s: x staged with 4 pad floats after every 32, a[i][t] row i's sums. An input is
// read from shared memory once for the RW rows: with 5 tokens those reads are what a product waits for (bench/mb_warps.cu)
template <int NC, int TT, int RW, int KK = NC * 512>
__device__ __forceinline__ void rows_dot(const int8_t* qr, const __half* dr, const float* xs, int lane, float (&a)[RW][TT]) {
    constexpr int KP = NC * 576;   // KK: a row's length in memory
    int4 nx[RW];
    float ns[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        nx[i] = __ldg((const int4*) (qr + i * KK + 16 * lane)), ns[i] = __half2float(dr[i * (KK >> 5) + (lane >> 1)]);
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
    }
#pragma unroll 1
    for (int j = 0; j < NC; ++j) {
        float wf[RW][16], sc[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            s8x16(nx[i], wf[i]), sc[i] = ns[i];
            if (j < NC - 1) nx[i] = __ldg((const int4*) (qr + i * KK + 512 * (j + 1) + 16 * lane)), ns[i] = __half2float(dr[i * (KK >> 5) + 16 * (j + 1) + (lane >> 1)]);
        }
        const float* xb = xs + 576 * j + 16 * lane + 4 * (lane >> 1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float s[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) s[i] = 0.f;
#pragma unroll
            for (int v = 0; v < 16; v += 4) {
                const float4 x = *(const float4*) (xb + t * KP + v);
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    s[i] += wf[i][v] * x.x;
                    s[i] += wf[i][v + 1] * x.y;
                    s[i] += wf[i][v + 2] * x.z;
                    s[i] += wf[i][v + 3] * x.w;
                }
            }
#pragma unroll
            for (int i = 0; i < RW; ++i) a[i][t] += sc[i] * s[i];
        }
    }
}
// k_gq8 without the options no window product of TT tokens uses (no gate, y written): RW rows a warp
template <int KK, int TT, int RW = 1>
__global__ void __launch_bounds__(256) k_gq8_s(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X, int ldx,
                                               float* __restrict__ Y, int ldy, int M) {
    constexpr int KP = KK + KK / 8;
    extern __shared__ float xs[];
#pragma unroll 1
    for (int e = threadIdx.x; e < TT * KK / 4; e += 256) {
        const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
        *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = *(const float4*) (X + (size_t) t * ldx + c);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RW; r < M; r += gridDim.x * 8 * RW) {   // (M: a multiple of RW)
        float a[RW][TT];
        rows_dot<KK / 512, TT, RW>(q + (size_t) r * KK, d + (size_t) r * (KK >> 5), xs, lane, a);
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum(a[i][t]);
                if (lane == 0) Y[(size_t) t * ldy + r + i] = 0.f + 1.f * s;
            }
    }
}
// k_hcA<1, TT, false, WPB>, RW rows a warp
template <int TT, int WPB, int RW = 1>
__global__ void __launch_bounds__(WPB * 32) k_hcA_s(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                    const int8_t* __restrict__ q, const __half* __restrict__ d, int M, float* __restrict__ lip) {
    constexpr int KP = N + N / 8, NT = WPB * 32, NE = TT * N / 4;
    extern __shared__ float xs[];
    __shared__ float rsq[TT];
    const int s = blockIdx.y;
    if (threadIdx.x < TT) {
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[threadIdx.x * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
    }
    __syncthreads();
#pragma unroll 1
    for (int e = threadIdx.x; e < NE; e += NT) {
        const int t = e / (N / 4), c = 4 * (e % (N / 4));
        const float4 r = *(const float4*) (res + (size_t) t * D + s * N + c), ww = *(const float4*) (w + s * N + c);
        const float rq = rsq[t];
        *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = make_float4(r.x * rq * ww.x, r.y * rq * ww.y, r.z * rq * ww.z, r.w * rq * ww.w);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = (blockIdx.x * WPB + (threadIdx.x >> 5)) * RW; r < M; r += gridDim.x * WPB * RW) {
        float a[RW][TT];
        rows_dot<N / 512, TT, RW, D>(q + (size_t) s * N + (size_t) r * D, d + (size_t) s * (N >> 5) + (size_t) r * (D >> 5), xs, lane, a);
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[i][t]);
                if (lane == 0) lip[((size_t) s * TMAX + t) * (LR + HC) + r + i] = 0.f + 1.f * (1.f / HC) * v;
            }
    }
}
// k_router<TT, 8, B16>: the row's chunks and the picks' eighths in loops
template <int TT, bool B16 = false>
__global__ void __launch_bounds__(256) k_router_s(const float* __restrict__ W, const float* __restrict__ X, int ldx, float* Y, int ldy, int M, unsigned* cnt,
                                                  int* __restrict__ sel, float* __restrict__ wsel) {
    constexpr int KK = 2048, NE = TT * KK / 4;
    __shared__ __align__(16) float xs[TT * KK];
    __shared__ bool last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    using In = std::conditional_t<B16, uint2, float4>;   // four weights: BF16 (the high halves) or F32
    In nx[4];
    const In* w = (const In*) W + (size_t) min(r, M - 1) * (KK / 4) + lane;
    auto load = [&](int c) {
#pragma unroll
        for (int u = 0; u < 4; ++u) nx[u] = __ldg(w + (KC / 4) * c + 32 * u);
    };
    load(0);
#pragma unroll 1
    for (int e = threadIdx.x; e < NE; e += 256) {
        const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
        *(float4*) (xs + t * KK + c) = *(const float4*) (X + (size_t) t * ldx + c);
    }
    __syncthreads();
    float a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
    for (int c = 0; c < KK / KC; ++c) {
        float4 wv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if constexpr (B16) wv[u] = bf4(nx[u]);
            else wv[u] = nx[u];
        if (c < KK / KC - 1) load(c + 1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float s = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float4 x0 = *(const float4*) (xs + t * KK + KC * c + 128 * u + 4 * lane);
                s += wv[u].x * x0.x + wv[u].y * x0.y + wv[u].z * x0.z + wv[u].w * x0.w;
            }
            a[t] += s;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float s = warp_sum(a[t]);
        if (lane == 0 && r < M) Y[(size_t) t * ldy + r] = s;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // k_route3's picks for token t = warp: v in shared memory (xs), read by index in the loops
    if (warp < TT) {
        const float* lg = Y + (size_t) warp * ldy;
        float* v = xs + warp * NEXP + lane;
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < NEL; ++j) {
            const float x = __ldcg(lg + lane + 32 * j);
            v[32 * j] = x;
            mx = fmaxf(mx, x);
        }
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll 1
        for (int j = 0; j < NEL; ++j) {
            const float x = __expf(v[32 * j] - mx);
            v[32 * j] = x;
            s += x;
        }
        s = warp_sum(s);
#pragma unroll 1
        for (int j = 0; j < NEL; ++j) v[32 * j] /= s;
        float ws = 0.f;
        float* pk = xs + TT * NEXP + warp * TOPK;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -1.f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < NEL; ++j) {
                const float x = v[32 * j];
                if (x > bv) bv = x, bi = lane + 32 * j;
            }
#pragma unroll 1
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
            }
            if ((bi & 31) == lane) xs[warp * NEXP + bi] = -1.f;
            ws += bv;
            if (lane == 0) sel[warp * TOPK + k] = bi, pk[k] = bv;
        }
        if (lane == 0)
#pragma unroll 1
            for (int k = 0; k < TOPK; ++k) wsel[warp * TOPK + k] = pk[k] / ws;
    }
    __syncthreads();
    if (threadIdx.x == 0) *cnt = 0;
}

// k_w_moe_gu3<T_Q8_X, 2>: the warp's four quarter rows (gate and up of two rows) in a loop. AH: how many are in flight while one is summed
// SH: the shared expert's gate|up rows too (k_gq8_s's sums, 512 rows a token to shgu), in the blocks after the experts': no launch for them
template <int AH = 1, bool SH = false>
__global__ void __launch_bounds__(256) k_moe_gu_s(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t ebytes, const int* __restrict__ sel,
                                                  const float* __restrict__ x, float* __restrict__ h, int rows, const int8_t* __restrict__ shq = nullptr,
                                                  const __half* __restrict__ shd = nullptr, float* __restrict__ shgu = nullptr) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
#pragma unroll 1
    for (int j = threadIdx.x; j < N / 4; j += 256) *(float4*) (xs + 68 * (j >> 4) + 4 * (j & 15)) = *(const float4*) (x + (size_t) t * N + 4 * j);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
    const float* xq = xs + 68 * lane;
    const int nby = 8 * rows / 16;
    if constexpr (SH) {
        if ((int) blockIdx.y >= nby) {   // block nby + b: rows 8 b + warp of the 2 x rows
            const int r = ((int) blockIdx.y - nby) * 8 + warp;
            const int8_t* qr = shq + (size_t) r * N;
            const __half* dr = shd + (size_t) r * (N >> 5);
            int4 nx = __ldg((const int4*) (qr + 16 * lane));
            float nsc = __half2float(dr[lane >> 1]), a = 0.f;
#pragma unroll 1
            for (int j = 0; j < N / 512; ++j) {
                float wf[16];
                s8x16(nx, wf);
                const float sc = nsc;
                if (j < N / 512 - 1) {
                    nx = __ldg((const int4*) (qr + 512 * (j + 1) + 16 * lane));
                    nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
                }
                const float* xb = xs + 68 * (8 * j + (lane >> 2)) + 16 * (lane & 3);
                float s = 0.f;
#pragma unroll
                for (int v = 0; v < 16; v += 4) {
                    const float4 x4 = *(const float4*) (xb + v);
                    s += wf[v] * x4.x;
                    s += wf[v + 1] * x4.y;
                    s += wf[v + 2] * x4.z;
                    s += wf[v + 3] * x4.w;
                }
                a += sc * s;
            }
            a = warp_sum(a);
            if (lane == 0) shgu[t * 2 * rows + r] = 0.f + 1.f * a;
            return;
        }
    }
#pragma unroll 1
    for (int by = blockIdx.y; by < nby; by += SH ? nby : gridDim.y) {
        KQ<T_Q8_X> nx[AH];
        auto load = [&](int u, KQ<T_Q8_X>& to) {   // 0, 1: row 0's gate and up; 2, 3: row 1's
            const int w = (by * 2 + (u >> 1)) * 8 + warp, k = w / rows, r = w % rows;
            kq_load<T_Q8_X>((u & 1 ? U : G) + (size_t) sel[t * 8 + k] * ebytes + (size_t) (8 * r + (lane >> 2)) * Q8X_SB, qq, to);
        };
#pragma unroll
        for (int u = 0; u < AH; ++u) load(u, nx[u]);
        float ga = 0.f;
#pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            const KQ<T_Q8_X> c = nx[0];
#pragma unroll
            for (int v = 1; v < AH; ++v) nx[v - 1] = nx[v];
            if (u + AH < 4) load(u + AH, nx[AH - 1]);
            const float v = warp_sum(kq_dot<T_Q8_X>(c, qq, xq, 0.f, 0.f));
            if (!(u & 1)) ga = v;
            else if (lane == 0) h[t * 8 * rows + (by * 2 + (u >> 1)) * 8 + warp] = silu(ga) * v;
        }
    }
}

// k_w_moe_down3<T_Q8_X, 2, SH> with its two rows in a loop. SH: the shared expert's gate|up rows come as they are (shgu: gate, then up,
// 256 each) and get k_w_swiglu's product while they are staged: no launch for it
template <bool SH>
__global__ void __launch_bounds__(256) k_moe_down_s(const uint8_t* __restrict__ Dw, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                    const float* __restrict__ h, float* __restrict__ y, const int8_t* __restrict__ shq,
                                                    const __half* __restrict__ shd, const float* __restrict__ shgu, const float* __restrict__ gs, int gstride) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float hs[32 * 68];
    __shared__ __align__(16) float sh[SH ? 256 : 4];
#pragma unroll 1
    for (int j = threadIdx.x; j < 512; j += 256) *(float4*) (hs + 68 * (j >> 4) + 4 * (j & 15)) = *(const float4*) (h + (size_t) t * 8 * 256 + 4 * j);
    if (SH) sh[threadIdx.x] = silu(shgu[t * 512 + threadIdx.x]) * shgu[t * 512 + 256 + threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = lane >> 2, qq = lane & 3;
    const float* xq = hs + 68 * lane;
    const float wk = wsel[t * 8 + k], g = SH ? sigm(gs[t * gstride]) : 0.f;
    const uint8_t* E = Dw + (size_t) sel[t * 8 + k] * ebytes;
#pragma unroll 1
    for (int yb = blockIdx.y; yb < N / 16; yb += gridDim.y) {
        KQ<T_Q8_X> nx;
        int2 ns;
        float nd = 0.f;
        auto load = [&](int i) {
            const int r = (yb * 2 + i) * 8 + warp;
            kq_load<T_Q8_X>(E + (size_t) r * Q8X_SB, qq, nx);
            if (SH) ns = __ldg((const int2*) (shq + (size_t) r * 256 + 8 * lane)), nd = __half2float(shd[(size_t) r * 8 + (lane >> 2)]);
        };
        load(0);
#pragma unroll 1
        for (int i = 0; i < 2; ++i) {
            const int r = (yb * 2 + i) * 8 + warp;
            const KQ<T_Q8_X> c = nx;
            const int2 w2 = ns;
            const float sc = nd;
            if (i < 1) load(1);
            const float v = warp_sum(wk * kq_dot<T_Q8_X>(c, qq, xq, 0.f, 0.f));
            if constexpr (SH) {
                const float4 f0 = s8x4((uint32_t) w2.x), f1 = s8x4((uint32_t) w2.y), x0 = *(const float4*) (sh + 8 * lane), x1 = *(const float4*) (sh + 8 * lane + 4);
                float sv = 0.f;
                sv += f0.x * x0.x, sv += f0.y * x0.y, sv += f0.z * x0.z, sv += f0.w * x0.w;
                sv += f1.x * x1.x, sv += f1.y * x1.y, sv += f1.z * x1.z, sv += f1.w * x1.w;
                float a = 0.f;
                a += sc * sv;
                a = warp_sum(a);
                if (lane == 0) y[t * N + r] = (0.f + v) + g * 1.f * a;
            } else if (lane == 0) {
                y[t * N + r] = 0.f + v;
            }
        }
    }
}

// The experts of a window of TT tokens, each different one read once (23 Dec 2026). In a coding agent's use the 8 TT choices of a window
// name 77 % of different experts at 2 tokens, 71 % at 3, 61 % at 5: the rest was read from memory again. Blocks share the work out by
// (different expert, eight rows) and hold every token's input; the sums are k_moe_gu_s's and k_moe_down_s's, term by term
template <int TT>
struct Uniq {
    uint8_t m[TT * 8][TT];   // slot i (token * 8 + choice), token t: t's choice of the same expert, 8: none
    uint8_t ul[TT * 8];      // the first slot of each different expert
    int n0, n1;
};
template <int TT>
__device__ __forceinline__ int uniq_make(const int* __restrict__ sel, Uniq<TT>& q) {   // 256 threads; returns how many are different
    const int tid = threadIdx.x, i = tid / TT, t = tid % TT;
    if (i < TT * 8) {
        const int e = sel[i];
        int k = 8;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (sel[t * 8 + j] == e) k = j;
        q.m[i][t] = (uint8_t) k;
    }
    if (tid == 0) q.n1 = 0;
    __syncthreads();
    bool lead = tid < TT * 8;
    if (lead)
#pragma unroll 1
        for (int u = 0; u < tid / 8; ++u) lead &= q.m[tid][u] == 8;
    const unsigned b = __ballot_sync(0xffffffffu, lead);
    if (tid == 0) q.n0 = __popc(b);
    if (TT > 4 && tid == 32) q.n1 = __popc(b);
    __syncthreads();
    if (lead) q.ul[(tid >= 32 ? q.n0 : 0) + __popc(b & ((1u << (tid & 31)) - 1u))] = (uint8_t) tid;
    __syncthreads();
    return q.n0 + q.n1;
}
// gate and up of the experts, then (SH) the shared expert's 512 gate|up rows for every token: blocks (any number)
template <int TT, bool SH>
__global__ void __launch_bounds__(256) k_moe_guu_s(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t ebytes, const int* __restrict__ sel,
                                                   const float* __restrict__ x, float* __restrict__ h, const int8_t* __restrict__ shq,
                                                   const __half* __restrict__ shd, float* __restrict__ shgu) {
    constexpr int R = 256, LP = (N / 64) * 68;
    __shared__ __align__(16) float xs[TT * LP];
    __shared__ float ga[8][TT];
    __shared__ Uniq<TT> q;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * N / 4; j += 256) {
        const int c = j & (N / 4 - 1);
        *(float4*) (xs + (j / (N / 4)) * LP + 68 * (c >> 4) + 4 * (c & 15)) = *(const float4*) (x + 4 * j);
    }
    const int nu = uniq_make<TT>(sel, q), ne = nu * (R / 8), ni = ne + (SH ? 2 * R / 8 : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
    int it = blockIdx.x;
    KQ<T_Q8_X> nx;
    auto load = [&](int i, int up) {
        const int r = (i & (R / 8 - 1)) * 8 + warp;
        kq_load<T_Q8_X>((up ? U : G) + (size_t) sel[q.ul[i / (R / 8)]] * ebytes + (size_t) (8 * r + (lane >> 2)) * Q8X_SB, qq, nx);
    };
    if (it < ne) load(it, 0);
#pragma unroll 1
    for (; it < ne; it += gridDim.x) {
        const int s = q.ul[it / (R / 8)], r = (it & (R / 8 - 1)) * 8 + warp;
#pragma unroll 1
        for (int up = 0; up < 2; ++up) {
            const KQ<T_Q8_X> c = nx;
            if (!up) load(it, 1);
            else if (it + (int) gridDim.x < ne) load(it + gridDim.x, 0);
#pragma unroll 1
            for (int t = s >> 3; t < TT; ++t) {
                const int k = q.m[s][t];
                if (k == 8) continue;
                const float v = warp_sum(kq_dot<T_Q8_X>(c, qq, xs + t * LP + 68 * lane, 0.f, 0.f));
                if (lane) continue;
                if (!up) ga[warp][t] = v;
                else h[(t * 8 + k) * R + r] = silu(ga[warp][t]) * v;
            }
        }
    }
    if constexpr (SH) {
#pragma unroll 1
        for (; it < ni; it += gridDim.x) {
            const int r = (it - ne) * 8 + warp;
            const int8_t* qr = shq + (size_t) r * N;
            const __half* dr = shd + (size_t) r * (N >> 5);
            int4 n4 = __ldg((const int4*) (qr + 16 * lane));
            float nsc = __half2float(dr[lane >> 1]), a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
            for (int j = 0; j < N / 512; ++j) {
                float wf[16];
                s8x16(n4, wf);
                const float sc = nsc;
                if (j < N / 512 - 1) {
                    n4 = __ldg((const int4*) (qr + 512 * (j + 1) + 16 * lane));
                    nsc = __half2float(dr[16 * (j + 1) + (lane >> 1)]);
                }
                const float* xb = xs + 68 * (8 * j + (lane >> 2)) + 16 * (lane & 3);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; v += 4) {
                        const float4 x4 = *(const float4*) (xb + t * LP + v);
                        s += wf[v] * x4.x;
                        s += wf[v + 1] * x4.y;
                        s += wf[v + 2] * x4.z;
                        s += wf[v + 3] * x4.w;
                    }
                    a[t] += sc * s;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[t]);
                if (lane == 0) shgu[t * 2 * R + r] = 0.f + 1.f * v;
            }
        }
    }
}
// down: a warp has a row; eight different experts at a time, a quarter of a row of one a lane; each quarter's sum waits in shared memory
// for the token's other experts, then the sum over the lanes as k_moe_down_s makes it
template <int TT, bool SH>
__global__ void __launch_bounds__(256) k_moe_downu_s(const uint8_t* __restrict__ Dw, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                     const float* __restrict__ h, float* __restrict__ y, const int8_t* __restrict__ shq,
                                                     const __half* __restrict__ shd, const float* __restrict__ shgu, const float* __restrict__ gs, int gstride) {
    __shared__ __align__(16) float hs[TT * 32 * 68];
    __shared__ __align__(16) float p[TT * 256];   // the shared expert's input at first, then [warp][slot][quarter]
    __shared__ Uniq<TT> q;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qq = lane & 3;
#pragma unroll 1
    for (int j = threadIdx.x; j < TT * 512; j += 256) *(float4*) (hs + 68 * (j >> 4) + 4 * (j & 15)) = *(const float4*) (h + 4 * j);
    if (SH)
#pragma unroll 1
        for (int t = 0; t < TT; ++t) p[t * 256 + threadIdx.x] = silu(shgu[t * 512 + threadIdx.x]) * shgu[t * 512 + 256 + threadIdx.x];
    const int nu = uniq_make<TT>(sel, q), ns = (nu + 7) / 8;
    float4 x0[SH ? TT : 1], x1[SH ? TT : 1];
    float g[SH ? TT : 1], wk[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wk[t] = wsel[t * 8 + (lane >> 2)];
        if (SH) x0[t] = *(const float4*) (p + t * 256 + 8 * lane), x1[t] = *(const float4*) (p + t * 256 + 8 * lane + 4), g[t] = sigm(gs[t * gstride]);
    }
    __syncthreads();
    float* const pw = p + warp * TT * 32;
    KQ<T_Q8_X> nx;
    auto load = [&](int rg, int s) {
        const int u = s * 8 + (lane >> 2);
        if (u < nu) kq_load<T_Q8_X>(Dw + (size_t) sel[q.ul[u]] * ebytes + (size_t) (rg * 8 + warp) * Q8X_SB, qq, nx);
    };
    int rg = blockIdx.x;
    if (rg < N / 8) load(rg, 0);
#pragma unroll 1
    for (; rg < N / 8; rg += gridDim.x) {
        const int r = rg * 8 + warp;
#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            const KQ<T_Q8_X> c = nx;
            if (s + 1 < ns) load(rg, s + 1);
            else if (rg + (int) gridDim.x < N / 8) load(rg + gridDim.x, 0);
            const int u = s * 8 + (lane >> 2), i = u < nu ? q.ul[u] : 0;
            int t = u < nu ? i >> 3 : TT;
            while (t < TT) {
                const int sl = t * 8 + q.m[i][t];
                pw[sl * 4 + qq] = kq_dot<T_Q8_X>(c, qq, hs + 68 * (sl * 4 + qq), 0.f, 0.f);
                do ++t;
                while (t < TT && q.m[i][t] == 8);
            }
        }
        __syncwarp();
        int2 w2;
        float sc = 0.f;
        if (SH) w2 = __ldg((const int2*) (shq + (size_t) r * 256 + 8 * lane)), sc = __half2float(shd[(size_t) r * 8 + (lane >> 2)]);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float v = warp_sum(wk[t] * pw[t * 32 + lane]);
            if constexpr (SH) {
                const float4 f0 = s8x4((uint32_t) w2.x), f1 = s8x4((uint32_t) w2.y);
                float sv = 0.f;
                sv += f0.x * x0[t].x, sv += f0.y * x0[t].y, sv += f0.z * x0[t].z, sv += f0.w * x0[t].w;
                sv += f1.x * x1[t].x, sv += f1.y * x1[t].y, sv += f1.z * x1[t].z, sv += f1.w * x1[t].w;
                float a = 0.f;
                a += sc * sv;
                a = warp_sum(a);
                if (lane == 0) y[t * N + r] = (0.f + v) + g[t] * 1.f * a;
            } else if (lane == 0) {
                y[t * N + r] = 0.f + v;
            }
        }
    }
}

// k_w_gdn<TT, RR> for one conversation and a window of up to TG tokens: the keys and queries read four at a time, the rows in shared
// memory in loops, one copy of a token's code
template <int TT, int RR>
__global__ void __launch_bounds__(128) k_gdn_s(const float* __restrict__ qkvz, int ldq, const float* __restrict__ cw, float* __restrict__ cst,
                                               float* __restrict__ csnap, float* __restrict__ S_, const float* __restrict__ dt_bias,
                                               const float* __restrict__ ssm_a, const float* __restrict__ nw, float* __restrict__ o, int nvh, float eps,
                                               float* __restrict__ snap, const int* __restrict__ psnap) {
    static_assert(RR % 8 == 0 && RR < 128, "k_gdn_s: rows in registers in eights");
    const bool sn = psnap[0];
    const int h = blockIdx.x, j = threadIdx.x, kh = h % (nvh / 2);
    const bool own_qk = h < nvh / 2;
    const int ch[3] = {kh * 128 + j, 1024 + kh * 128 + j, 2048 + h * 128 + j};
    __shared__ __align__(16) float ks[128], qs[128];
    __shared__ float Ss[128 - RR][128], pin[TT][4][128], pba[TT][2];
    float st[3][3], cwv[3][4], S[RR];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
#pragma unroll
        for (int e = 0; e < 3; ++e) st[u][e] = cst[3 * ch[u] + e];
#pragma unroll
        for (int e = 0; e < 4; ++e) cwv[u][e] = cw[4 * ch[u] + e];
    }
    float* Sh = S_ + (size_t) h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < RR; ++i) S[i] = Sh[i * 128];
#pragma unroll 1
    for (int i = RR; i < 128; i += 8) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = Sh[(i + e) * 128];
#pragma unroll
        for (int e = 0; e < 8; ++e) Ss[i + e - RR][j] = v[e];
    }
#pragma unroll 1
    for (int t = 0; t < TT; ++t) {
        const float* r = qkvz + (size_t) t * ldq;
        const float a = r[ch[0]], b = r[ch[1]], c = r[ch[2]], z = r[4096 + h * 128 + j];
        pin[t][0][j] = a, pin[t][1][j] = b, pin[t][2][j] = c, pin[t][3][j] = z;
    }
    if (j < TT) {
        pba[j][0] = qkvz[(size_t) j * ldq + 6144 + h];
        pba[j][1] = qkvz[(size_t) j * ldq + 6144 + nvh + h];
    }
    const float dtb = dt_bias[h], sa = ssm_a[h], nwj = nw[j];
#pragma unroll 1
    for (int t = 0; t < TT; ++t) {
        float cv[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float v = pin[t][u][j];
            cv[u] = silu(cwv[u][0] * st[u][0] + cwv[u][1] * st[u][1] + cwv[u][2] * st[u][2] + cwv[u][3] * v);
            st[u][0] = st[u][1];
            st[u][1] = st[u][2];
            st[u][2] = v;
            if (sn && t < TT - 1 && (u == 2 || own_qk)) {
                float* sp = csnap + (size_t) t * 3 * 4096 + 3 * ch[u];
                sp[0] = st[u][0], sp[1] = st[u][1], sp[2] = st[u][2];
            }
        }
        const float sq = block_sum(cv[0] * cv[0]);
        const float qn = cv[0] * rsqrtf(sq + eps);
        const float sk2 = block_sum(cv[1] * cv[1]);
        const float kn = cv[1] * rsqrtf(sk2 + eps);
        __syncthreads();
        ks[j] = kn;
        qs[j] = qn;
        __syncthreads();
        const float beta = sigm(pba[t][0]);
        const float a = pba[t][1] + dtb;
        const float sp = a > 20.f ? a : log1pf(__expf(a));
        const float g = __expf(sp * sa);
        float sk = 0.f;
#pragma unroll
        for (int i = 0; i < RR; i += 4) {
            const float4 k = *(const float4*) (ks + i);
            S[i] *= g, sk += S[i] * k.x;
            S[i + 1] *= g, sk += S[i + 1] * k.y;
            S[i + 2] *= g, sk += S[i + 2] * k.z;
            S[i + 3] *= g, sk += S[i + 3] * k.w;
        }
        auto four = [&](int i, float* v) {   // shared rows i .. i + 3 of this column
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = Ss[i - RR + e][j];
        };
#pragma unroll 1
        for (int i = RR; i < 128; i += 8)
#pragma unroll
            for (int q = i; q < i + 8; q += 4) {
                const float4 k = *(const float4*) (ks + q);
                float v[4];
                four(q, v);
#pragma unroll
                for (int e = 0; e < 4; ++e) Ss[q - RR + e][j] = v[e] *= g;
                sk += v[0] * k.x;
                sk += v[1] * k.y;
                sk += v[2] * k.z;
                sk += v[3] * k.w;
            }
        const float dlt = (cv[2] - sk) * beta;
        float sqq = 0.f;
#pragma unroll
        for (int i = 0; i < RR; i += 4) {
            const float4 k = *(const float4*) (ks + i), q = *(const float4*) (qs + i);
            S[i] += k.x * dlt, sqq += S[i] * q.x;
            S[i + 1] += k.y * dlt, sqq += S[i + 1] * q.y;
            S[i + 2] += k.z * dlt, sqq += S[i + 2] * q.z;
            S[i + 3] += k.w * dlt, sqq += S[i + 3] * q.w;
        }
#pragma unroll 1
        for (int i = RR; i < 128; i += 8)
#pragma unroll
            for (int p = i; p < i + 8; p += 4) {
                const float4 k = *(const float4*) (ks + p), q = *(const float4*) (qs + p);
                float v[4];
                four(p, v);
                v[0] += k.x * dlt, sqq += v[0] * q.x;
                v[1] += k.y * dlt, sqq += v[1] * q.y;
                v[2] += k.z * dlt, sqq += v[2] * q.z;
                v[3] += k.w * dlt, sqq += v[3] * q.w;
#pragma unroll
                for (int e = 0; e < 4; ++e) Ss[p - RR + e][j] = v[e];
            }
        const float ov = sqq * 0.08838834764831845f;
        const float ss = block_sum(ov * ov);
        o[t * 2048 + h * 128 + j] = ov * rsqrtf(ss / 128.f + eps) * nwj * gdn_gate(pin[t][3][j]);
        // the state after token t: its snapshot, and after the last token its own place
        float* to = t < TT - 1 ? (sn ? snap + (size_t) t * nvh * 128 * 128 + (size_t) h * 128 * 128 + j : nullptr) : Sh;
        if (to) {
#pragma unroll
            for (int i = 0; i < RR; ++i) to[i * 128] = S[i];
#pragma unroll 1
            for (int i = RR; i < 128; i += 8)
#pragma unroll
                for (int q = i; q < i + 8; q += 4) {
                    float v[4];
                    four(q, v);
#pragma unroll
                    for (int e = 0; e < 4; ++e) to[(q + e) * 128] = v[e];
                }
        }
    }
#pragma unroll
    for (int u = 0; u < 3; ++u)
        if (u == 2 || own_qk)
#pragma unroll
            for (int e = 0; e < 3; ++e) cst[3 * ch[u] + e] = st[u][e];
}

}  // namespace q4e

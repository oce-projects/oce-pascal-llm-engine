// ocr_moe.cuh: the experts of a layer in two launches, each expert with the rows it really has.
//
// A block takes 32 rows of one expert and up to 16 of the tokens that chose it: no empty rows. An expert with more tokens has more blocks for the
// same rows, one after the other: they run at the same time, so the card's cache gives the weights to all but the first.
// off [E + 1]: where an expert's tokens start in the list; tok [pairs]: the token (gate, up) of each pair.
#pragma once
#include "ocr_prod.cuh"

namespace ocr {
struct Jobs {   // sixteens of tokens: of[j] the expert of number j, at[e] the first of expert e; n of them
    int n, at[65], of[1];
};
// block b of a grid with K rows of blocks an expert: its expert, row of blocks, first token, tokens
__device__ __forceinline__ bool job(const Jobs* J, const int* off, int b, int K, int& e, int& k, int& o, int& n) {
    const int j = b / K;
    if (j >= J->n) return false;
    e = J->of[j];
    const int a = J->at[e], c = J->at[e + 1] - a, i = b - a * K;
    k = i / c, o = off[e] + i % c * 16, n = min(16, off[e + 1] - o);
    return true;
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

template <int T>
__device__ __forceinline__ void gate_up(const uint16_t* W, int H, const float* x, const int* tok, int o, int n, int row, const float* wt, float* h, int F, float4 (*sx)[64]) {
    product<T, 4>(W, H, x, H, sx, [&](int t) { return t < n ? tok[o + t] : -1; },
                  [&](const float* s, int wp, int lane) {   // rows of a warp: gate 2k, up 2k, gate 2k + 1, up 2k + 1
                      const int m = T * 4;
                      if (m >= 64) {
#pragma unroll
                          for (int j = 0; j < m / 64; ++j) {
                              const int i = (lane * (m / 32)) / 2 + j, t = i >> 1, k = i & 1;   // pair (gate, up) number i
                              if (t < n) h[(size_t) (o + t) * F + row + wp * 2 + k] = silu(s[2 * j]) * s[2 * j + 1] * wt[o + t];
                          }
                      } else {   // m = 32: a value a lane; m = 16: a value two lanes
                          const int st = 32 / m, i = lane / st, t = i >> 2, k = (i >> 1) & 1;
                          const float u = __shfl_xor_sync(0xffffffffu, s[0], st);
                          if (!(i & 1) && lane % st == 0 && t < n) h[(size_t) (o + t) * F + row + wp * 2 + k] = silu(s[0]) * u * wt[o + t];
                      }
                  });
}
// W [E][2 F][H], rows gate and up in turn. Grid F / 16 a job. h [pairs][F]: silu(gate) up, times the token's weight for the expert
__global__ void __launch_bounds__(256, 2) k_moe_up(const uint16_t* __restrict__ W, int H, int F, const float* __restrict__ x, const Jobs* __restrict__ J, const int* __restrict__ off, const int* __restrict__ tok,
                                                   const float* __restrict__ wt, float* __restrict__ h) {
    __shared__ float4 sx[16][64];
    int e, k, o, n;
    if (!job(J, off, blockIdx.x, F / 16, e, k, o, n)) return;
    const int row = k * 16;
    const uint16_t* w = W + ((size_t) e * 2 * F + 2 * row) * H;
    if (n > 8) gate_up<16>(w, H, x, tok, o, n, row, wt, h, F, sx);
    else if (n > 4) gate_up<8>(w, H, x, tok, o, n, row, wt, h, F, sx);
    else gate_up<4>(w, H, x, tok, o, n, row, wt, h, F, sx);
}
template <int T>
__device__ __forceinline__ void down(const uint16_t* W, int F, const float* h, int o, int n, int row, float* y, int H, float4 (*sx)[64]) {
    product<T, 4>(W, F, h, F, sx, [&](int t) { return t < n ? o + t : -1; },
                  [&](const float* s, int wp, int lane) {
                      const int m = T * 4;
                      if (m >= 32) {
#pragma unroll
                          for (int j = 0; j < m / 32; ++j) {
                              const int i = lane * (m / 32) + j, t = i >> 2;
                              if (t < n) y[(size_t) (o + t) * H + row + wp * 4 + (i & 3)] = s[j];
                          }
                      } else {
                          const int st = 32 / m, i = lane / st, t = i >> 2;
                          if (lane % st == 0 && t < n) y[(size_t) (o + t) * H + row + wp * 4 + (i & 3)] = s[0];
                      }
                  });
}
// W [E][H][F]. Grid H / 32 a job. y [pairs][H]
__global__ void __launch_bounds__(256, 2) k_moe_down(const uint16_t* __restrict__ W, int F, int H, const float* __restrict__ h, const Jobs* __restrict__ J, const int* __restrict__ off,
                                                     float* __restrict__ y) {
    __shared__ float4 sx[16][64];
    int e, k, o, n;
    if (!job(J, off, blockIdx.x, H / 32, e, k, o, n)) return;
    const int row = k * 32;
    const uint16_t* w = W + ((size_t) e * H + row) * F;
    if (n > 8) down<16>(w, F, h, o, n, row, y, H, sx);
    else if (n > 4) down<8>(w, F, h, o, n, row, y, H, sx);
    else down<4>(w, F, h, o, n, row, y, H, sx);
}
}  // namespace ocr

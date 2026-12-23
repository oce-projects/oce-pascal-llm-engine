// mb_int.cu: the window kernels with 16-bit activations (q4e_int.cuh) beside the f32 ones (q4e_small.cuh) on random data: the time of each
// in a graph of launches in turn (the least of many graphs: another program may use the card) and how far the sums are. One card.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../../src -o mb_int mb_int.cu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "q4e_int.cuh"
using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
template <class F> static float us(F f) {   // f(i): launch i of 24, with weights of its own
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 24; ++i) f(i);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int i = 0; i < 60; ++i) {
        float ms;
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms * 1e3f / 24);
    }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return best;
}
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class F, class G> static void pair(const std::string& nm, int t, float* y, size_t n, F f, G g) {
    std::vector<float> a(n), b(n);
    CK(cudaMemset(y, 0, n * 4)); f(0); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(a.data(), y, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemset(y, 0, n * 4)); g(0); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(b.data(), y, n * 4, cudaMemcpyDeviceToHost));
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) e += (double) (a[i] - b[i]) * (a[i] - b[i]), s += (double) a[i] * a[i];
    std::printf("%-4s T %d %-22s %7.2f -> %7.2f us, off by %.1e\n", s > 0 && e < 1e-6 * s ? "ok" : "BAD", t, nm.c_str(), us(f), us(g), std::sqrt(e / s));
}
int main(int argc, char** argv) {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 g(7);
    auto rf = [&](float a) { return a * ((int) (g() % 20001) - 10000) / 1e4f; };
    constexpr size_t W1 = (size_t) 6176 * 2048;   // 24 matrices one after the other: nothing stays in L2
    std::vector<int8_t> hq(24 * W1);
    { uint32_t r = 1; for (auto& v : hq) r = r * 1664525u + 1013904223u, v = (int8_t) ((int) (r >> 24) % 127); }
    std::vector<__half> hd(hq.size() / 32);
    for (auto& v : hd) v = __float2half(1e-3f + rf(5e-4f));
    std::vector<float> hx((size_t) TMAX * D);
    for (auto& v : hx) v = rf(2.f);
    std::vector<float> hw(D), hs(TMAX * 32), hl((size_t) TMAX * HC * (LR + HC)), hws(TMAX * 8, .125f), hh((size_t) TMAX * 8 * 256);
    for (auto& v : hw) v = 1.f + rf(.3f);
    for (auto& v : hl) v = rf(2.f);
    for (auto& v : hh) v = rf(1.f) * rf(1.f);
    for (int t = 0; t < TMAX; ++t) for (int b = 0; b < 32; ++b) { float s = 0; for (int i = 0; i < 256; ++i) { const float v = hx[(size_t) t * D + b * 256 + i]; s += v * v; } hs[t * 32 + b] = s; }
    // experts: 6 layers of 256, gate, up [256 rows][8 superblocks], down [2048 rows][1]
    constexpr size_t EB = (size_t) 256 * 8 * Q8X_SB, LB = 256 * EB;
    std::vector<uint8_t> he(6 * 3 * LB);
    { uint32_t r = 9; for (size_t i = 0; i + 4 <= he.size(); i += 4) { r = r * 1664525u + 1013904223u; const uint32_t v = (r >> 7) ^ (r << 11); std::memcpy(&he[i], &v, 4); } }
    for (size_t s = 0; s < he.size(); s += Q8X_SB) for (int i = 0; i < 8; ++i) { const __half h = __float2half(1e-3f + 1e-6f * (float) (g() % 500)); std::memcpy(&he[s + 2 * i], &h, 2); }
    const uint8_t* E = up(he); const float *w = up(hw), *sq = up(hs), *lip = up(hl), *wsel = up(hws), *h8 = up(hh); float* li = up(std::vector<float>((size_t) TMAX * (LR + HC)));
    std::vector<int> picks(64 * 40 * 5 * 8);   // tre_schede/picks5.i32: 64 windows x 40 layers x 5 tokens x 8 choices
    { FILE* f = argc > 1 ? std::fopen(argv[1], "rb") : nullptr; if (!f || std::fread(picks.data(), 4, picks.size(), f) != picks.size()) return std::fprintf(stderr, "mb_int PICKS5.i32\n"), 2; std::fclose(f); }
    const int8_t* q = up(hq); const __half* d = up(hd); const float* x = up(hx);
    float* y = up(std::vector<float>((size_t) TMAX * D));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const size_t sm = (size_t) T * (N + N / 8) * 4;
        CK(cudaFuncSetAttribute(k_gq8_s<2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        for (int rows : {6176, 2048, 512}) {
            int b0, b1;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_gq8_s<2048, T>, 256, sm));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_gq16_s<2048, T>, 256, 0));
            pair("dense " + std::to_string(rows) + " (" + std::to_string(b0) + "/" + std::to_string(b1) + ")", T, y, (size_t) T * rows,
                 [&](int i) { k_gq8_s<2048, T><<<std::min(rows / 8, 30 * b0), 256, sm, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); },
                 [&](int i) { k_gq16_s<2048, T><<<std::min(rows / 8, 30 * b1), 256, 0, st>>>(q + i * W1, d + i * (W1 / 32), x, N, y, rows, rows); });
        }
        const int M = LR + HC;
        CK(cudaFuncSetAttribute(k_hcA_s<T, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        pair("mixer A", T, y, (size_t) TMAX * HC * M, [&](int i) { k_hcA_s<T, 32><<<dim3(9, HC), 1024, sm, st>>>(x, w, sq, 1e-6f, q + i * W1, d + i * (W1 / 32), M, y); },
             [&](int i) { k_hcA16_s<T, 32><<<dim3(9, HC), 1024, 0, st>>>(x, w, sq, 1e-6f, q + i * W1, d + i * (W1 / 32), M, y); });
        pair("mixer B", T, y, (size_t) T * N, [&](int i) { k_hcB_s<T, 32><<<N / 32, 256, 0, st>>>(x, w, sq, 1e-6f, lip, li, q + i * W1, d + i * (W1 / 32), y); },
             [&](int i) { k_hcB16_s<T, 32><<<N / 32, 256, 0, st>>>(x, w, sq, 1e-6f, lip, li, q + i * W1, d + i * (W1 / 32), y); });
        if constexpr (T > 1) {
            std::vector<int> ps((size_t) 24 * T * 8);
            for (int i = 0; i < 24; ++i) std::copy_n(picks.begin() + ((size_t) (i % 64) * 40 + i) * 40, T * 8, ps.begin() + (size_t) i * T * 8);
            const int* sel = up(ps);
            auto G = [&](int i) { return E + (size_t) (i % 6) * 3 * LB; };
            pair("gate and up, shared", T, y, (size_t) T * (2048 + 512), [&](int i) { k_moe_guu_s<T, true><<<60, 256, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); },
                 [&](int i) { k_moe_guu16_s<T, true><<<60, 256, 0, st>>>(G(i), G(i) + LB, EB, sel + i * T * 8, x, y, q + i * W1, d + i * (W1 / 32), y + T * 2048); });
            auto f32 = [&](int i) { k_moe_down_s<true><<<dim3(T, N / 16), 256, 0, st>>>(G(i) + 2 * LB, (size_t) N * Q8X_SB, sel + i * T * 8, wsel, h8, y, q + i * W1, d + i * (W1 / 32), x + 777, x + 5, 257); };
            pair("down, shared, once", T, y, (size_t) T * N, f32, [&](int i) { k_moe_downu16_s<T, true><<<60, 256, 0, st>>>(G(i) + 2 * LB, (size_t) N * Q8X_SB, sel + i * T * 8, wsel, h8, y, q + i * W1, d + i * (W1 / 32), x + 777, x + 5, 257); });
        }
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 5>{});
}

// mb_gdn.cu: a GDN layer's pieces in the prompt reader over a half chunk of T tokens, and the recurrence in other shapes: time and how far
// the results are from k_pf_gdn_core4's. One card, random numbers. mb_gdn [T]
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../../src -o mb_gdn mb_gdn.cu
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "q4e_gdn.cuh"
using namespace q4e;
using namespace q4e::pf;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
template <class U> U* dev(size_t n) { U* p; CK(cudaMalloc(&p, n * sizeof(U))); CK(cudaMemset(p, 0, n * sizeof(U))); return p; }
template <class U> U* up(const std::vector<U>& v) { U* d = dev<U>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice)); return d; }
template <class F> double us(int n, F&& f) {   // the least of 12 n launches timed one by one: another program may use the card meanwhile
    double best = 1e30;
    f();
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < 12 * n; ++i) {
        const auto t = std::chrono::steady_clock::now();
        f();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
static double far(const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    CK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) d += (double) (x[i] - y[i]) * (x[i] - y[i]), s += (double) x[i] * x[i];
    return std::sqrt(d / s);
}
int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 3072;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> un(0.f, 1.f);
    std::vector<float> cyv((size_t) T * 4096), s0(16 * 128 * 128), xv((size_t) T * 6176);
    for (auto& a : cyv) a = nd(g);
    for (size_t t = 0; t < (size_t) T; ++t)
        for (int h = 0; h < 16; ++h) {   // the q and k heads have length 1
            float s = 0;
            for (int i = 0; i < 128; ++i) s += cyv[t * 4096 + h * 128 + i] * cyv[t * 4096 + h * 128 + i];
            for (int i = 0; i < 128; ++i) cyv[t * 4096 + h * 128 + i] /= std::sqrt(s);
        }
    for (auto& a : s0) a = 0.1f * nd(g);
    for (auto& a : xv) a = nd(g);
    std::vector<float2> gv((size_t) T * 16);
    for (auto& a : gv) a.x = un(g) < 0.02f ? 0.001f : 1.f - 0.1f * un(g), a.y = un(g);
    float *cy = up(cyv), *x = up(xv), *w = up(std::vector<float>(4 * 4096, 0.3f)), *st = dev<float>(3 * 4096), *y = dev<float>((size_t) T * 4096);
    float *S = up(s0), *S1 = up(s0), *o = dev<float>((size_t) T * 2048), *o1 = dev<float>((size_t) T * 2048), *nw = up(std::vector<float>(128, 1.f));
    float2 *gb = up(gv), *gb1 = dev<float2>((size_t) T * 16);
    float *db = up(std::vector<float>(16, 0.1f)), *sa = up(std::vector<float>(16, -0.1f));
    __half* out = dev<__half>((size_t) T * 2048);
    auto say = [&](const char* n, double u) { std::printf("%-44s %8.0f us, %6.3f us a token\n", n, u, u / T); };
    std::printf("%d tokens\n", T);
    say("conv", us(10, [&] { k_pf_gdn_conv<<<dim3(32, T), 128>>>(x, 6176, w, st, y, 1e-6f); }));
    say("decay and beta", us(10, [&] { k_pf_gdn_gb<<<(T * 16 + 255) / 256, 256>>>(x, 6176, db, sa, gb1, T); }));
    say("norm", us(10, [&] { k_pf_gdn_norm<<<dim3(16, T), 128>>>(o, x, 6176, nw, out, 1e-6f); }));
    auto back = [&](float* p) { CK(cudaMemcpy(p, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice)); };
    say("recurrence, k_pf_gdn_core4", us(5, [&] { k_pf_gdn_core4<<<64, 128>>>(S, cy, gb, o, T); }));
    back(S);
    k_pf_gdn_core4<<<64, 128>>>(S, cy, gb, o, T);
    auto one = [&](const char* n, auto k, int blocks, int thr) {
        const double u = us(5, [&] { k(blocks, thr); });
        back(S1), k(blocks, thr);
        CK(cudaDeviceSynchronize());
        say(n, u);
        std::printf("%44s from core4: outputs %.1e, state %.1e\n", "", far(o, o1, (size_t) T * 2048), far(S, S1, s0.size()));
    };
    one("8 rows x 4 columns, 128 threads, 16 tokens", [&](int b, int t) { k_pf_gdn_core30<128, 16><<<b, t>>>(S1, cy, gb, o1, T); }, 64, 128);
    one("8 x 4, 128 threads, 24 tokens", [&](int b, int t) { k_pf_gdn_core30<128, 24><<<b, t>>>(S1, cy, gb, o1, T); }, 64, 128);
    one("8 x 4, 64 threads, 16 tokens", [&](int b, int t) { k_pf_gdn_core30<64, 16><<<b, t>>>(S1, cy, gb, o1, T); }, 128, 64);
    one("8 x 4, 256 threads, 16 tokens", [&](int b, int t) { k_pf_gdn_core30<256, 16><<<b, t>>>(S1, cy, gb, o1, T); }, 32, 256);
}

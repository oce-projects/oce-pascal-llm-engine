// mb_pf16.cu: a dense product of the prompt reader with its activations as f16 (f32 sums), 8 bits and 16 bits: time (the least of many
// launches, so another program may use the card) and how far each is from the exact sums over the f16 rows. mb_pf16 [T]
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../src -o mb_pf16 mb_pf16.cu
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "q4e_pf8.cuh"
using namespace q4e;
using namespace q4e::pf;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
template <class U> U* dev(size_t n) { U* p; CK(cudaMalloc(&p, n * sizeof(U))); CK(cudaMemset(p, 0, n * sizeof(U))); return p; }
template <class U> U* up(const std::vector<U>& v) { U* d = dev<U>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice)); return d; }
static int cd(int a, int b) { return (a + b - 1) / b; }
template <class F> double us(F&& f) {
    double best = 1e30;
    for (int i = 0; i < 40; ++i) {
        CK(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 3072, M = 6176, K = N;
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> qv((size_t) M * K);
    std::vector<__half> dv((size_t) M * K / 32), xv((size_t) T * K);
    for (auto& a : qv) a = (int8_t) std::max(-127.f, std::min(127.f, 40.f * nd(g)));
    for (auto& a : dv) a = __float2half_rn(1e-4f + 1e-3f * (float) (g() & 1023) / 1024.f);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = __float2half_rn(nd(g) * (i % 97 == 0 ? 12.f : 1.f));   // some large values, as real rows have
    int8_t* q = up(qv);
    __half *d = up(dv), *x = up(xv);
    XI<int8_t> x8{dev<int8_t>((size_t) T * K), dev<float>((size_t) T * K / 32)};
    XI<int16_t> x16{dev<int16_t>((size_t) T * K), x8.d};
    float* y = dev<float>((size_t) T * M);
    const int CT = 64;   // tokens checked against sums in double
    std::vector<double> ref((size_t) CT * M);
    for (int t = 0; t < CT; ++t)
        for (int m = 0; m < M; ++m) {
            double s = 0;
            for (int b = 0; b < K / 32; ++b) {
                double a = 0;
                for (int i = 0; i < 32; ++i) a += (double) qv[(size_t) m * K + b * 32 + i] * __half2float(xv[(size_t) t * K + b * 32 + i]);
                s += a * __half2float(dv[(size_t) m * (K / 32) + b]);
            }
            ref[(size_t) t * M + m] = s;
        }
    std::vector<float> h((size_t) CT * M);
    auto say = [&](const char* n, double u) {
        CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
        double e = 0, s = 0;
        for (size_t i = 0; i < h.size(); ++i) e += (h[i] - ref[i]) * (h[i] - ref[i]), s += ref[i] * ref[i];
        std::printf("%-46s %8.0f us, %6.2f T products/s, off by %.1e\n", n, u, (double) T * M * K / u * 1e-6, std::sqrt(e / s));
    };
    std::printf("%d x %d over %d tokens\n", M, K, T);
    const Dense8 p{q, d, M, K, K, x, K, T, y, M, 0, 1.f, 0, nullptr, 0};
    say("f32", us([&] { k_gemm32<Dense8, 128, 8, 8, 4><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(p); }));
    const Dense8I<int8_t> pi{q, d, M, K, K, 1, x8, T, y, M, 0, 1.f, 0, nullptr, 0};
    k_pf_xi<<<dim3(K / 256, T), 256>>>(x, K, K, x8.q, x8.d);
    const Dense8I<int16_t> pj{q, d, M, K, K, 1, x16, T, y, M, 0, 1.f, 0, nullptr, 0};
    say("8 bits, 64 x 64 (4 x 8), 3 an SM", us([&] { k_gemm8<Dense8I<int8_t>, 128, 16, 4, 8, 3><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(pi); }));
    say("8 bits, 64 x 128 (8 x 8), 2 an SM", us([&] { k_gemm8<Dense8I<int8_t>, 128, 8, 8, 8, 2><<<dim3(cd(M, 64), cd(T, 128), 1), 128>>>(pi); }));
    std::printf("activations to 16 bits: %.0f us\n", us([&] { k_pf_xi<<<dim3(K / 256, T), 256>>>(x, K, K, x16.q, x16.d); }));
    say("16 bits, 64 x 64 (4 x 8), 2 an SM", us([&] { k_gemm16<Dense8I<int16_t>, 128, 16, 4, 8, 2><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(pj); }));
}

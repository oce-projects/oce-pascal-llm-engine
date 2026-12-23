// mb_route.cu: the small pieces around the experts in the prompt reader, for a half chunk of T tokens: the router's product, the choice
// of the experts, their grouping, the sums. mb_route PICKS.i32 T: the experts' choices as in mb_pf8.cu. One card, no model file.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../src -o mb_route mb_route.cu
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "q4e_pf8.cuh"
using namespace q4e;
using namespace q4e::pf;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
constexpr int NEXP = NEXP_PF;
template <class U> U* dev(size_t n) { U* p; CK(cudaMalloc(&p, n * sizeof(U))); CK(cudaMemset(p, 0, n * sizeof(U))); return p; }
template <class U> U* up(const std::vector<U>& v) { U* d = dev<U>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice)); return d; }
template <class U> std::vector<U> down(const U* p, size_t n) { std::vector<U> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(U), cudaMemcpyDeviceToHost)); return v; }
static int cd(int a, int b) { return (a + b - 1) / b; }
template <class F> void say(const char* n, F&& f) {
    double best = 1e30;
    for (int i = 0; i < 100; ++i) {
        CK(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    std::printf("  %-52s %8.1f us\n", n, best);
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const int T = std::atoi(argv[2]);
    std::vector<int> pk((size_t) T * 8);
    FILE* f = std::fopen(argv[1], "rb");
    if (!f || std::fread(pk.data(), 4, pk.size(), f) != pk.size()) return 2;
    std::fclose(f);
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n) { std::vector<float> v(n); for (auto& a : v) a = nd(g); return v; };
    float *W = up(rnd((size_t) (NEXP + 1) * N)), *X = up(rnd((size_t) T * N)), *lg = dev<float>((size_t) T * (NEXP + 1)), *ws = dev<float>((size_t) T * 8);
    float *ye = dev<float>((size_t) T * 8 * N), *ysh = dev<float>((size_t) T * N), *part = dev<float>((size_t) T * N);
    int *sel = up(pk), *s2 = dev<int>((size_t) T * 8), *cnt = dev<int>(NEXP), *off = dev<int>(NEXP), *list = dev<int>((size_t) T * 8), *nt = dev<int>(1);
    int4* tiles = dev<int4>(T + NEXP);
    std::printf("%d tokens\n", T);
    say("router, k_pf_sgemm", [&] { k_pf_sgemm<<<dim3(cd(NEXP + 1, 64), cd(T, 64)), 256>>>(W, NEXP + 1, N, X, N, T, lg, NEXP + 1); });
    say("choice, k_route3", [&] { k_route3<<<T, 32>>>(lg, NEXP + 1, s2, ws); });
    say("counts", [&] { k_pf_moe_count<<<NEXP, 256>>>(sel, 8 * T, cnt); });
    say("scan", [&] { k_pf_moe_scan<<<1, NEXP>>>(cnt, off, tiles, nt, 64); });
    say("list", [&] { k_pf_moe_list<<<NEXP, 256>>>(sel, 8 * T, off, list); });
    say("sum of 8 experts and the shared one", [&] { k_pf_moe_sum<<<dim3(N / 256, T), 256>>>((const float*) ye, ysh, part); });
    __half* yh = dev<__half>((size_t) T * 8 * N);
    say("the same from f16", [&] { k_pf_moe_sum<<<dim3(N / 256, T), 256>>>((const __half*) yh, ysh, part); });
}

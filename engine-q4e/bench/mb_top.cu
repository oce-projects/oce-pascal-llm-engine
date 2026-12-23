// mb_top.cu (23 Dec 2026): the candidates of a sampled token from a window's rows: k_top_rows (blocks of 2048 sorted) against k_top_few (a bound
// first, few values sorted), on one card. Checked against a sort on the host.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -I../src -o mb_top mb_top.cu     Usage: mb_top
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "q4e_top.cuh"
using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
int main() {
    constexpr int M = 124160, T = 5, NB0 = (M + TOP_BLOCK - 1) / TOP_BLOCK;
    std::mt19937 g(4); std::normal_distribution<float> nd(0.f, 3.f);
    int bad = 0;
    float* dx; unsigned long long* dout; int* dover; unsigned long long* hout;
    CK(cudaMalloc(&dx, (size_t) T * M * 4)); CK(cudaMalloc(&dout, (size_t) T * NB0 * 1024 * 8)); CK(cudaMalloc(&dover, 4)); CK(cudaHostAlloc(&hout, (size_t) T * NB0 * 1024 * 8, 0));
    for (int kind = 0; kind < 4; ++kind) {   // 0: normal, 1: rounded (many ties), 2: rising (the best together), 3: all equal
        std::vector<float> x((size_t) T * M);
        for (size_t i = 0; i < x.size(); ++i) x[i] = kind == 0 ? nd(g) : kind == 1 ? std::round(4 * nd(g)) / 4 : kind == 2 ? 1e-3f * (float) (i % M) : 1.f;
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        for (int k : {64, 130, 256}) {
            std::vector<std::vector<unsigned long long>> want(T);
            for (int r = 0; r < T; ++r) {
                std::vector<std::pair<float, int>> v(M);
                for (int i = 0; i < M; ++i) v[i] = {x[(size_t) r * M + i], i};
                std::partial_sort(v.begin(), v.begin() + k, v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                for (int i = 0; i < k; ++i) want[r].push_back((unsigned long long) v[i].second);
            }
            for (int NB : {0, 4, 8, 16}) {
                double ms[2] = {};
                int over = 0;
                for (int t : {1, 5}) {
                    CK(cudaMemset(dover, 0, 4)); CK(cudaDeviceSynchronize());
                    const auto a = std::chrono::steady_clock::now();
                    for (int rep = 0; rep < 200; ++rep)
                        if (NB) k_top_few<<<dim3(NB, t), 1024>>>(dx, M, 0, nullptr, k, dout, dover); else k_top_rows<<<dim3(NB0, t), 1024>>>(dx, M, 0, nullptr, k, dout);
                    CK(cudaDeviceSynchronize());
                    ms[t == 5] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 200;
                }
                CK(cudaMemcpy(&over, dover, 4, cudaMemcpyDeviceToHost));
                const int nb = NB ? NB : NB0;
                CK(cudaMemcpy(hout, dout, (size_t) T * nb * k * 8, cudaMemcpyDeviceToHost));
                bool ok = true;
                if (!over) for (int r = 0; r < T; ++r) {
                    std::vector<unsigned long long> m(hout + (size_t) r * nb * k, hout + (size_t) (r + 1) * nb * k);
                    std::sort(m.begin(), m.end(), std::greater<>());
                    for (int i = 0; i < k; ++i) ok = ok && (unsigned long long) top_id(m[i]) == want[r][i];
                }
                bad += !ok || (over && kind < 3);
                std::printf("values %d, k %3d, %s %2d blocks a row: T1 %6.1f us, T5 %6.1f us  %s\n", kind, k, NB ? "few " : "sort", nb, ms[0], ms[1], over ? "too many, said so" : ok ? "right" : "WRONG");
            }
        }
    }
    std::printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}

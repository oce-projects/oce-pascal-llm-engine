// mb_tune.cu: what the grids and the snapshots of the short window kernels cost on a P40 (30 SMs; the grids were chosen on a P100's 56)
// (23 Dec 2026). A recurrence spread over 64 blocks (all 30 SMs) was no faster than 16 blocks: 26.9 against 28.2 us at T 3.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_tune mb_tune.cu
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include "q4e_small.cuh"
using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
template <class F> static float us(F f) {   // us a call, 50 in turn in a graph, median of 7
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b; std::vector<float> v;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < 50; ++i) f(i); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaGraphLaunch(ge, st));
    for (int i = 0; i < 7; ++i) { float ms; CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(20.f * ms); }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[3];
}
template <class T> static T* mem(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
int main() {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // the weights of 50 calls each in their own place, as in a window (none left in L2)
    constexpr int R = 50, M = LR + HC; constexpr size_t QA = (size_t) D * 264, QB = (size_t) D * LR;
    int8_t* q = mem<int8_t>(R * QA); __half* d = mem<__half>(R * QA / 32); float *res = mem<float>((size_t) TMAX * D), *w = mem<float>(D), *sq = mem<float>(TMAX * 32), *lip = mem<float>((size_t) TMAX * HC * M), *li = mem<float>((size_t) TMAX * M), *y = mem<float>((size_t) TMAX * 6176);
    float *S = mem<float>((size_t) R * 16 * 128 * 128), *cs = mem<float>(3 * 4096), *css = mem<float>((size_t) TMAX * 3 * 4096), *sn = mem<float>((size_t) 5 * 16 * 128 * 128), *cw = mem<float>(4 * 4096);
    int *yes = mem<int>(1), *no = mem<int>(1); const int one = 1; CK(cudaMemcpy(yes, &one, 4, cudaMemcpyHostToDevice));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value; const size_t sm = (size_t) T * (N + N / 8) * 4;
        std::printf("T %d\n  recurrence: with snapshots %.2f, without %.2f us\n", T, us([&](int i) { k_gdn_s<T, 80><<<16, 128, 0, st>>>(y, 6176, cw, cs, css, S + (size_t) i * 16 * 128 * 128, w, w, w, y, 16, 1e-6f, sn, yes); }),
                    us([&](int i) { k_gdn_s<T, 80><<<16, 128, 0, st>>>(y, 6176, cw, cs, css, S + (size_t) i * 16 * 128 * 128, w, w, w, y, 16, 1e-6f, sn, no); }));
        auto A = [&](auto wpb, int gx) { constexpr int WPB = decltype(wpb)::value; int b; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_hcA_s<T, WPB>, WPB * 32, sm));
            std::printf("  mixer A, %2d warps a block, %2d blocks a stream (%d an SM): %.2f us\n", WPB, gx, b, us([&](int i) { k_hcA_s<T, WPB><<<dim3(gx, HC), WPB * 32, sm, st>>>(res, w, sq, 1e-6f, q + i * QA, d + i * QA / 32, M, lip); })); };
        for (int g : {14, 6, 5, 4}) A(std::integral_constant<int, 32>{}, g);
        for (int g : {17, 14, 9, 7}) A(std::integral_constant<int, 16>{}, g);
        for (int g : {33, 17, 15, 12, 10}) A(std::integral_constant<int, 8>{}, g);
        std::printf("  mixer A, the long kernel: %.2f us; mixer B, the long kernel: %.2f us\n", us([&](int i) { if constexpr (T == 1) k_hcA<1, T, false, 8><<<dim3(33, HC), 256, sm, st>>>(res, w, sq, 1e-6f, q + i * QA, d + i * QA / 32, M, lip); else k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, st>>>(res, w, sq, 1e-6f, q + i * QA, d + i * QA / 32, M, lip); }),
                    us([&](int i) { k_hcB<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip, li, q + i * QB, d + i * QB / 32, y); }));
        auto B = [&](auto cpb) { constexpr int CPB = decltype(cpb)::value; int b; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_hcB_s<T, CPB>, CPB * 8, 0));
            std::printf("  mixer B, %2d columns a block (%d an SM): %.2f us\n", CPB, b, us([&](int i) { k_hcB_s<T, CPB><<<N / CPB, CPB * 8, 0, st>>>(res, w, sq, 1e-6f, lip, li, q + i * QB, d + i * QB / 32, y); })); };
        B(std::integral_constant<int, 8>{}); B(std::integral_constant<int, 16>{}); B(std::integral_constant<int, 32>{}); B(std::integral_constant<int, 64>{});
        {   // the experts' gate and up, 8 experts a token in their own places
            constexpr size_t EB = (size_t) 256 * 8 * Q8X_SB; static uint8_t* E = mem<uint8_t>(R * 80 * EB); static int* sel = [] { int* p = mem<int>(TMAX * 8); std::vector<int> v(TMAX * 8); for (int i = 0; i < TMAX * 8; ++i) v[i] = i % 40; CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return p; }();
            auto G = [&](auto ah) { constexpr int AH = decltype(ah)::value; int b; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_moe_gu_s<AH>, 256, 0));
                for (int g : {128, 30 * b / T}) std::printf("  experts, %d ahead, %3d blocks a token (%d an SM): %.2f us\n", AH, g, b, us([&](int i) { k_moe_gu_s<AH><<<dim3(T, std::min(g, 128)), 256, 0, st>>>(E + i * 80 * EB, E + (i * 80 + 40) * EB, EB, sel, res, y, 256); })); };
            G(std::integral_constant<int, 1>{}); 
            int b; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_w_moe_gu3<T_Q8_X, 2>, 256, 0));
            std::printf("  experts, the long kernel (%d an SM): %.2f us\n", b, us([&](int i) { k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, 128), 256, 0, st>>>(E + i * 80 * EB, E + (i * 80 + 40) * EB, (size_t) 8 * Q8X_SB, EB, sel, res, y, 256); }));
        }
        if constexpr (T >= 3) std::printf("  dense 6144 rows, the long kernel: %.2f us\n", us([&](int i) { k_gq8<T == 5 ? 2 : 1, 2048, T, false, 16><<<T == 5 ? 30 : 30, 512, sm, st>>>(q + (i % 8) * (size_t) 6144 * N, d + (i % 8) * (size_t) 6144 * N / 32, res, N, y, 6144, 6144, 1.f, 0, nullptr, 0); }));
        for (int rows : {2048, 6144}) { int b; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k_gq8_s<2048, T>, 256, sm));
            for (int g : {30 * b, 60}) if (g <= 30 * b) std::printf("  dense %d rows, %d blocks: %.2f us (%.0f GB/s)\n", rows, g, us([&](int i) { k_gq8_s<2048, T><<<g, 256, sm, st>>>(q + (i % 8) * (size_t) rows * N, d + (i % 8) * (size_t) rows * N / 32, res, N, y, rows, rows); }),
                rows * N * 1.0625 / 1e3 / us([&](int i) { k_gq8_s<2048, T><<<g, 256, sm, st>>>(q + (i % 8) * (size_t) rows * N, d + (i % 8) * (size_t) rows * N / 32, res, N, y, rows, rows); })); }
        std::fflush(stdout);
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 4>{}); run(std::integral_constant<int, 5>{});
}

// mb_dense.cu (23 Dec 2026): attention over the whole context in the reader, k_pf_attn against k_dn_attn (q4e_dense.cuh), on card 0:
// random K, V, q; T tokens at pos0. Prints the time (the best of the runs: the card may be shared), the rate and the largest
// difference of the outputs. Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -DQ4E_QWEN36 -I../src -o mb_dense mb_dense.cu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "q4e_pf.cuh"
#include "q4e_dense.cuh"

using namespace q4e;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 3, deep = argc > 2 ? std::atoi(argv[2]) : 40000;
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(11);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    const int TT = 512;
    const size_t nkv = (size_t) (deep + TT) * 256;
    std::vector<__half> hk(nkv), hv(nkv);
    for (size_t i = 0; i < nkv; ++i) hk[i] = __float2half(rf(2.f)), hv[i] = __float2half(rf(2.f));
    std::vector<float> hq((size_t) TT * 4608);
    for (auto& v : hq) v = rf(2.f);
    __half *K, *V, *o;
    float* q;
    CK(cudaMalloc(&K, nkv * 2));
    CK(cudaMalloc(&V, nkv * 2));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&o, (size_t) TT * 2048 * 2));
    CK(cudaMemcpy(K, hk.data(), nkv * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hv.data(), nkv * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    int bad = 0;
    const int depths[] = {0, 1000, 10007, deep};
    for (int pos0 : depths) {
        for (int T : {TT, 77}) {
            std::vector<__half> r((size_t) TT * 2048), x(r.size());
            auto run = [&](auto f, std::vector<__half>& e) {
                float best = 1e9f;
                for (int i = 0; i < reps; ++i) {
                    CK(cudaMemset(o, 0, e.size() * 2));
                    CK(cudaDeviceSynchronize());
                    cudaEvent_t a, b;
                    CK(cudaEventCreate(&a));
                    CK(cudaEventCreate(&b));
                    CK(cudaEventRecord(a, st));
                    f();
                    CK(cudaEventRecord(b, st));
                    CK(cudaEventSynchronize(b));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, a, b));
                    best = std::min(best, ms);
                    CK(cudaEventDestroy(a));
                    CK(cudaEventDestroy(b));
                }
                CK(cudaMemcpy(e.data(), o, e.size() * 2, cudaMemcpyDeviceToHost));
                return best;
            };
            auto cmp = [&](const char* n, float ms, float ms0) {
                double md = 0, mv = 0;
                for (size_t i = 0; i < r.size(); ++i) {
                    const double p = __half2float(r[i]), s = __half2float(x[i]);
                    md = std::max(md, std::isfinite(s) ? std::fabs(p - s) : 1e9), mv = std::max(mv, std::fabs(p));
                }
                double mac = 0;
                for (int t = 0; t < T; ++t) mac += (double) (pos0 + t + 1) * 8 * 512;
                std::printf("  %-14s %9.3f ms  %6.2f T products/s  x%.2f  largest difference %.2e of %.2e\n", n, ms, mac / ms * 1e-9, ms0 / ms, md, mv);
                bad += md > 5e-3 * mv;
            };
            std::printf("pos0 %d, T %d\n", pos0, T);
            const float m0 = run([&] { pf::k_pf_attn<<<(T + 3) / 4, 256, 0, st>>>(q, K, V, pos0, T, 1.f / 16.f, o, KvTier{}); }, r);
            x = r;
            cmp("k_pf_attn", m0, m0);
            float t = run([&] { dn::k_dn_attn<2><<<(T + 7) / 8, 256, 0, st>>>(q, K, V, pos0, T, 1.f / 16.f, o); }, x);
            cmp("k_dn_attn<2>", t, m0);
            t = run([&] { dn::k_dn_attn<4><<<(T + 7) / 8, 256, 0, st>>>(q, K, V, pos0, T, 1.f / 16.f, o); }, x);
            cmp("k_dn_attn<4>", t, m0);
            t = run([&] { dn::k_dn_attn<8><<<(T + 7) / 8, 256, 0, st>>>(q, K, V, pos0, T, 1.f / 16.f, o); }, x);
            cmp("k_dn_attn<8>", t, m0);
        }
    }
    // ---- a window's tokens: k_w_attn3 (each reads the rows for itself) against k_dn_win, both added by k_w_attn3c
    float *part, *ow;
    int *pos, *pT;
    const size_t np = (size_t) TMAX * ATT_G * 8 * 258;
    CK(cudaMalloc(&part, np * 4));
    CK(cudaMalloc(&ow, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&pos, 4));
    CK(cudaMalloc(&pT, 4));
    for (int d : {500, 2000, 5003, 10000, 20000, deep}) {
        CK(cudaMemcpy(pos, &d, 4, cudaMemcpyHostToDevice));
        for (int T = 1; T <= 5; ++T) {
            CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
            std::vector<float> r((size_t) T * 2048), x(r.size());
            auto run = [&](auto f, std::vector<float>& e) {
                float best = 1e9f;
                for (int i = 0; i < reps + 2; ++i) {
                    CK(cudaMemsetAsync(part, 0x7f, np * 4, st));
                    cudaEvent_t a, b;
                    CK(cudaEventCreate(&a));
                    CK(cudaEventCreate(&b));
                    CK(cudaEventRecord(a, st));
                    for (int j = 0; j < 20; ++j) f();
                    CK(cudaEventRecord(b, st));
                    CK(cudaEventSynchronize(b));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, a, b));
                    best = std::min(best, ms * 50.f);
                    CK(cudaEventDestroy(a));
                    CK(cudaEventDestroy(b));
                }
                k_w_attn3c<<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, nullptr, nullptr, q, ow, pT);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(e.data(), ow, e.size() * 4, cudaMemcpyDeviceToHost));
                return best;
            };
            float t0 = 0;
            std::printf("window: %6d positions, %d tokens:", d, T);
            auto one = [&](const char* n, auto f) {
                const bool first = t0 == 0;
                const float us = run(f, first ? r : x);
                double md = 0, mv = 0;
                if (first) t0 = us;
                else
                    for (size_t i = 0; i < r.size(); ++i) md = std::max(md, std::isfinite(x[i]) ? (double) std::fabs(r[i] - x[i]) : 1e9), mv = std::max(mv, (double) std::fabs(r[i]));
                std::printf("  %s %.1f us", n, us);
                if (!first) std::printf(" (diff %.0e)", md / mv);
                bad += md > 5e-3 * mv;
            };
            one("now", [&] { w_attn3(dim3(ATT_G, T), st, q, K, V, pos, (const int*) nullptr, (const int*) nullptr, QSA_PL, 1.f / 16.f, part, pT, KvTier{}); });
#define W(NT, WPT, BPS) one(#WPT "w" #BPS "b", [&] { dn::k_dn_win<NT, WPT, BPS><<<ATT_G, 32 * NT * WPT, 0, st>>>(q, K, V, pos, 1.f / 16.f, part); })
            if (T == 1) W(1, 8, 2), W(1, 4, 2);
            if (T == 2) W(2, 4, 2), W(2, 4, 1), W(2, 2, 2);
            if (T == 3) W(3, 2, 2), W(3, 2, 1), W(3, 1, 2);
            if (T == 4) W(4, 2, 2), W(4, 2, 1), W(4, 1, 2);
            if (T == 5) W(5, 2, 1), W(5, 1, 1), W(5, 2, 2);
#undef W
            std::printf("\n");
        }
    }
    std::printf("%s\n", bad ? "mb_dense: DIFFERENT" : "mb_dense: the same up to rounding");
    return bad ? 1 : 0;
}

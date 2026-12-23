// mb_pf8q.cu: the prompt reader's experts of 3 and 4 bits with activations of 8 bits (q4e_pf8.cuh) beside its f32 products: how far the
// results are and the time of each, for a half chunk of T tokens, in tiles of 64 and of 32 slots. 23 Dec 2026.
// mb_pf8q PICKS.i32 T [GU DOWN]: the experts' choices, [layers][T][TOPK] ints of a recorded prompt; GU, DOWN: the types' numbers (21 IQ3_S, 23 IQ4_XS,
// 12 Q4_K; 21 12). Random weights: every byte is a valid one but the scales', which keep
// the products within f16 (down's results are f16 in both readers' users). One card, no model file.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 [-DQ4E_QWEN3NEXT] -I../src -o mb_pf8q mb_pf8q.cu
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "q4e_pf8.cuh"

using namespace q4e;
using namespace q4e::pf;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static int bad = 0;
template <class U> U* dev(size_t n) { U* p; CK(cudaMalloc(&p, n * sizeof(U))); CK(cudaMemset(p, 0, n * sizeof(U))); return p; }
template <class U> U* up(const std::vector<U>& v) { U* d = dev<U>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice)); return d; }
template <class U> std::vector<U> down_(const U* a, size_t n) { std::vector<U> x(n); CK(cudaMemcpy(x.data(), a, n * sizeof(U), cudaMemcpyDeviceToHost)); return x; }
template <class F> double us(int n, F&& f) {   // the least of n launches timed one by one: another program may use the card meanwhile
    double best = 1e30;
    for (int i = 0; i < n; ++i) {
        CK(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
static void far(const char* what, const std::vector<float>& x, const std::vector<float>& y) {
    double s = 0, e = 0;
    for (size_t i = 0; i < x.size(); ++i) s += (double) x[i] * x[i], e += ((double) x[i] - y[i]) * ((double) x[i] - y[i]);
    const double r = std::sqrt(e / s);
    const bool ok = s > 0 && r < 0.03;
    bad += !ok;
    std::printf("      %-3s %s: %.2e of the size away from f32\n", ok ? "ok" : "BAD", what, r);
}
static std::vector<float> fl(const std::vector<__half>& v) { std::vector<float> w(v.size()); for (size_t i = 0; i < v.size(); ++i) w[i] = __half2float(v[i]); return w; }

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "mb_pf8q PICKS.i32 T [GU DOWN]\n"), 2;
    const int T = std::atoi(argv[2]), tg = argc > 4 ? std::atoi(argv[3]) : T_IQ3_S, td = argc > 4 ? std::atoi(argv[4]) : T_Q4_K;
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 2;
    std::fseek(f, 0, SEEK_END);
    std::vector<int> picks(std::ftell(f) / 4);
    std::rewind(f);
    if (std::fread(picks.data(), 4, picks.size(), f) != picks.size()) return 2;
    std::fclose(f);
    const size_t slots = (size_t) T * TOPK;
    const int layers = (int) (picks.size() / slots), nl = std::min(layers, 6);
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    // superblocks of type ty: random bytes, sensible scales
    auto sb = [&](int ty, size_t rows) {
        size_t B = 0;
        kq8_dispatch(ty, [&](auto z) { B = KSB<decltype(z)::value>::B; });
        std::vector<uint8_t> b(rows * B);
        for (auto& x : b) x = (uint8_t) g();
        for (size_t s = 0; s < b.size(); s += B) {
            const __half h = __float2half_rn((ty == T_IQ3_S ? 1.f : ty == T_Q4_K ? .25f : .03f) * (1e-3f + 1e-3f * (float) (g() & 1023) / 1024.f));   // (sums within f16)
            std::memcpy(&b[s + (ty == T_IQ3_S ? IQ3S_D : 0)], &h, 2);
            if (ty == T_Q4_K) std::memcpy(&b[s + 2], &h, 2);
        }
        return std::make_pair(up(b), B);
    };
    const auto G = sb(tg, (size_t) NEXP * FFH * (N / 256)), U = sb(tg, (size_t) NEXP * FFH * (N / 256)), W = sb(td, (size_t) NEXP * N);
    const size_t grb = G.second * (N / 256), geb = grb * FFH, drb = W.second, deb = drb * N;
    std::vector<__half> xv((size_t) T * N);
    for (auto& a : xv) a = __float2half_rn(nd(g) + .3f);   // (not centred: Q4_K's second part counts)
    __half *x = up(xv), *h0 = dev<__half>(slots * FFH), *y2 = dev<__half>(slots * N);
    float *wsel = up(std::vector<float>(slots, 1.f / TOPK)), *y0 = dev<float>(slots * N);
    int *cnt = dev<int>(NEXP), *off = dev<int>(NEXP), *list = dev<int>(slots), *nt = dev<int>(1);
    int4* tiles = dev<int4>(slots / 16 + NEXP);
    XI<int8_t> x8{dev<int8_t>((size_t) T * N), dev<float>((size_t) T * N / 32)}, hi{dev<int8_t>(slots * FFH), dev<float>(slots * FFH / 32)};
    double t[6] = {};
    long ntl[2] = {};
    std::printf("%d tokens, %d layers of choices, gate and up type %d, down type %d\n", T, layers, tg, td);
    for (int l = 0; l < nl; ++l) {
        int* sel = up(std::vector<int>(picks.begin() + l * slots, picks.begin() + (l + 1) * slots));
        for (int mb : {32, 64}) {
            k_pf_moe_count<<<NEXP, 256>>>(sel, (int) slots, cnt);
            k_pf_moe_scan<<<1, NEXP>>>(cnt, off, tiles, nt, mb);
            k_pf_moe_list<<<NEXP, 256>>>(sel, (int) slots, off, list);
            ntl[mb == 64] += down_(nt, 1)[0];
            const MoeTiles mt{list, tiles, nt, 0};
            const int maxt = (int) slots / mb + NEXP, k = mb == 64;
            if (mb == 32) {
                kq8_dispatch(tg, [&](auto z) {
                    const MoeGU<decltype(z)::value> p{G.first, U.first, grb, geb, mt, x, N, h0, .05f};
                    t[0] += us(12, [&] { k_gemm32<MoeGU<decltype(z)::value>, 128, 16, 8, 4><<<dim3(maxt, FFH / 64), 128>>>(p); });
                });
                kq8_dispatch(td, [&](auto z) {
                    const MoeDown<decltype(z)::value> p{W.first, drb, deb, mt, h0, wsel, y0, 20.f, FFH};
                    t[1] += us(12, [&] { k_gemm32<MoeDown<decltype(z)::value>, 128, 16, 8, 4><<<dim3(maxt, N / 128), 128>>>(p); });
                });
            }
            k_pf_xi<int8_t><<<dim3(N / 256, T), 256>>>(x, N, N, x8.q, x8.d);
            kq8_dispatch(tg, [&](auto z) {
                const MoeGUI<int8_t, decltype(z)::value> p{G.first, U.first, grb, geb, mt, x8, N, hi, .05f};
                t[2 + 2 * k] += us(20, [&] { run_moe8(p, mb, dim3(maxt, FFH / 32), 0); });
            });
            kq8_dispatch(td, [&](auto z) {
                const MoeDownI<int8_t, decltype(z)::value> p{W.first, drb, deb, mt, hi, wsel, y2, 20.f, FFH};
                t[3 + 2 * k] += us(20, [&] { run_moe8(p, mb, dim3(maxt, N / 64), 0); });
            });
            if (l == 0) {
                const auto q = down_(hi.q, slots * FFH);
                const auto d = down_(hi.d, slots * FFH / 32);
                std::vector<float> v(q.size());
                for (size_t i = 0; i < q.size(); ++i) v[i] = q[i] * d[i / 32];
                far(mb == 32 ? "gate and up, 32" : "gate and up, 64", fl(down_(h0, slots * FFH)), v);
                far(mb == 32 ? "down, 32" : "down, 64", down_(y0, slots * N), fl(down_(y2, slots * N)));
            }
        }
        CK(cudaFree(sel));
    }
    std::printf("mean of the layers (%.0f tiles of 32, %.0f of 64 a layer)\n", (double) ntl[0] / nl, (double) ntl[1] / nl);
    const char* nm[6] = {"gate and up, f32, tiles of 32", "down, f32, tiles of 32", "gate and up, int, tiles of 32", "down, int, tiles of 32", "gate and up, int, tiles of 64", "down, int, tiles of 64"};
    for (int i = 0; i < 6; ++i) std::printf("  %-40s %9.1f us\n", nm[i], t[i] / nl);
    std::printf(bad ? "%d BAD\n" : "all close\n", bad);
    return bad != 0;
}

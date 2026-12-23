// mb_pf8.cu: the prompt reader's Q8_0 products in 8 bits (q4e_pf8.cuh) beside its f32 ones on the model's shapes: how far the
// results are and the time of each, for a half chunk of T tokens. mb_pf8 PICKS.i32 T: the experts' choices, [layers][T][8] ints from a
// recorded prompt (the tiles' fill follows them); every layer's are timed. One card, no model file.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../src -o mb_pf8 mb_pf8.cu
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

constexpr int NEXP = NEXP_PF;
static int bad = 0;
template <class U> U* dev(size_t n) { U* p; CK(cudaMalloc(&p, n * sizeof(U))); CK(cudaMemset(p, 0, n * sizeof(U))); return p; }
template <class U> U* up(const std::vector<U>& v) { U* d = dev<U>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice)); return d; }
static int cd(int a, int b) { return (a + b - 1) / b; }
template <class F> double us(int n, F&& f) {
    f();
    CK(cudaDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / n;
}
static float val(float v) { return v; }
static float val(__half v) { return __half2float(v); }
template <class U> void far(const char* what, const U* a, const U* b, size_t n) {
    std::vector<U> x(n), y(n);
    CK(cudaMemcpy(x.data(), a, n * sizeof(U), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), b, n * sizeof(U), cudaMemcpyDeviceToHost));
    double s = 0, e = 0;
    for (size_t i = 0; i < n; ++i) { const double u = val(x[i]), v = val(y[i]); s += u * u, e += (u - v) * (u - v); }
    const double r = std::sqrt(e / s);
    const bool ok = s > 0 && r < 0.02;
    bad += !ok;
    std::printf("      %-3s %s: %.2e of the size away from f32\n", ok ? "ok" : "BAD", what, r);
}
static void say(const char* n, double t) { std::printf("  %-52s %9.1f us\n", n, t); }

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "mb_pf8 PICKS.i32 T\n"), 2;
    const int T = std::atoi(argv[2]);
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 2;
    std::fseek(f, 0, SEEK_END);
    std::vector<int> picks(std::ftell(f) / 4);
    std::rewind(f);
    if (std::fread(picks.data(), 4, picks.size(), f) != picks.size()) return 2;
    std::fclose(f);
    const int layers = (int) (picks.size() / ((size_t) T * 8));
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd8 = [&](size_t n) { std::vector<int8_t> v(n); for (auto& a : v) a = (int8_t) std::max(-127.f, std::min(127.f, 40.f * nd(g))); return v; };
    auto rndh = [&](size_t n, float s) { std::vector<__half> v(n); for (auto& a : v) a = __float2half_rn(s * nd(g)); return v; };
    auto scal = [&](size_t n) { std::vector<__half> v(n); for (auto& a : v) a = __float2half_rn(1e-4f + 1e-3f * (float) (g() & 1023) / 1024.f); return v; };
    X8 x8{dev<int8_t>((size_t) T * D), dev<float>((size_t) T * D / 32)};
    std::printf("%d tokens, %d layers of choices\n", T, layers);
    {   // dense, rows x 2048
        const int M = 6176;
        int8_t* q = up(rnd8((size_t) M * N));
        __half *d = up(scal((size_t) M * N / 32)), *x = up(rndh((size_t) T * N, 1.f));
        float *y0 = dev<float>((size_t) T * M), *y1 = dev<float>((size_t) T * M);
        const Dense8 p{q, d, M, N, N, x, N, T, y0, M, 0, 1.f, 0, nullptr, 0};
        const Dense8I pi{q, d, M, N, N, 1, x8, T, y1, M, 0, 1.f, 0, nullptr, 0};
        say("dense 6176 x 2048, f32", us(4, [&] { k_gemm32<Dense8, 128, 8, 8, 4><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(p); }));
        say("its activations to 8 bits", us(20, [&] { k_pf_x8<<<dim3(N / 256, T), 256>>>(x, N, N, x8.q, x8.d); }));
        say("8 bits, 64 rows x 64 tokens (4 x 8 a lane), 3 an SM", us(8, [&] { k_gemm8<Dense8I, 128, 16, 4, 8, 3><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(pi); }));
        far("dense", y0, y1, (size_t) T * M);
        say("8 bits, 64 x 64 (4 x 8), 4 an SM", us(8, [&] { k_gemm8<Dense8I, 128, 16, 4, 8, 4><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(pi); }));
        say("8 bits, 128 x 64 (4 x 8), 256 threads, 2", us(8, [&] { k_gemm8<Dense8I, 256, 32, 4, 8, 2><<<dim3(cd(M, 128), cd(T, 64), 1), 256>>>(pi); }));
        say("8 bits, 64 x 128 (4 x 8), 256 threads, 2", us(8, [&] { k_gemm8<Dense8I, 256, 16, 4, 8, 2><<<dim3(cd(M, 64), cd(T, 128), 1), 256>>>(pi); }));
        for (void* v : {(void*) q, (void*) d, (void*) x, (void*) y0, (void*) y1}) CK(cudaFree(v));
    }
    {   // a mixer: the first product (256 x 8192 in four splits) and the second with the mix (8192 x 256)
        int8_t *qa = up(rnd8((size_t) 260 * D)), *qb = up(rnd8((size_t) D * LR));
        __half *da = up(scal((size_t) 260 * D / 32)), *db = up(scal((size_t) D * LR / 32)), *xn = up(rndh((size_t) T * D, 1.f)), *lo = up(rndh((size_t) T * LR, 1.f));
        std::vector<float> r((size_t) T * D), w(D), sq((size_t) T * 32, 256.f);
        for (auto& a : r) a = nd(g);
        for (auto& a : w) a = 1.f + 0.1f * nd(g);
        float *res = up(r), *nw = up(w), *sqp = up(sq), *rs = dev<float>((size_t) T * HC), *l0 = dev<float>((size_t) T * D), *l1 = dev<float>((size_t) T * D);
        float *m0 = dev<float>((size_t) T * N), *m1 = dev<float>((size_t) T * N);
        __half *h0 = dev<__half>((size_t) T * N), *h1 = dev<__half>((size_t) T * N);
        say("mixer: xn, f16", us(20, [&] { k_pf_xn<<<dim3(D / 256, T), 256>>>(res, nw, sqp, xn, rs, 1e-6f); }));
        say("mixer: xn, 8 bits", us(20, [&] { k_pf_xn8<<<dim3(D / 256, T), 256>>>(res, nw, sqp, x8.q, x8.d, rs, 1e-6f); }));
        const Dense8 p{qa, da, LR, N, D, xn, D, T, l0, LR, (size_t) T * LR, .25f, 0, nullptr, 0};
        const Dense8I pi{qa, da, LR, N, D, HC, x8, T, l1, LR, (size_t) T * LR, .25f, 0, nullptr, 0};
        say("mixer A, f32", us(8, [&] { k_gemm32<Dense8, 128, 8, 8, 4><<<dim3(cd(LR, 64), cd(T, 64), HC), 128>>>(p); }));
        say("mixer A, 8 bits", us(8, [&] { k_gemm8<Dense8I, 128, 16, 4, 8, 3><<<dim3(cd(LR, 64), cd(T, 64), HC), 128>>>(pi); }));
        far("mixer A", l0, l1, (size_t) T * LR * HC);
        const HcUp u{qb, db, lo, T, LR, res, rs, nw, m0, h0};
        say("mixer B, f32", us(8, [&] { k_gemm32<HcUp, 128, 8, 8, 4><<<dim3(D / 64, cd(T, 64)), 128>>>(u); }));
        say("lo to 8 bits", us(20, [&] { k_pf_x8<<<dim3(LR / 256, T), 256>>>(lo, LR, LR, x8.q, x8.d); }));
        const HcUpI ui{qb, db, x8, T, LR, res, rs, nw, m1, h1};
        say("mixer B, 8 bits", us(8, [&] { k_gemm8<HcUpI, 128, 16, 4, 8, 3><<<dim3(D / 64, cd(T, 64)), 128>>>(ui); }));
        far("mixer B", m0, m1, (size_t) T * N);
        for (void* v : {(void*) qa, (void*) qb, (void*) da, (void*) db, (void*) xn, (void*) lo, (void*) res, (void*) nw, (void*) sqp, (void*) rs, (void*) l0, (void*) l1, (void*) m0, (void*) m1, (void*) h0, (void*) h1}) CK(cudaFree(v));
    }
    {   // the experts
        const size_t gub = (size_t) FFH * (N / 256) * Q8X_SB, dnb = (size_t) N * Q8X_SB;
        auto sb = [&](size_t n) {
            std::vector<uint8_t> b(n);
            for (size_t s = 0; s < n; s += Q8X_SB) {
                for (int i = 0; i < 8; ++i) { const __half h = __float2half_rn(1e-3f + 1e-2f * (float) (g() & 1023) / 1024.f); std::memcpy(&b[s + 2 * i], &h, 2); }
                for (int i = 0; i < 256; ++i) b[s + Q8X_Q + i] = (uint8_t) (int8_t) ((int) (g() % 121) - 60);
            }
            return b;
        };
        const uint8_t *G = up(sb(NEXP * gub)), *U = up(sb(NEXP * gub)), *W = up(sb(NEXP * dnb));
        __half *x = up(rndh((size_t) T * N, 1.f)), *h0 = dev<__half>((size_t) T * 8 * FFH), *h1 = dev<__half>((size_t) T * 8 * FFH);
        std::vector<float> ws((size_t) T * 8, .125f);
        float *wsel = up(ws), *y0 = dev<float>((size_t) T * 8 * N), *y1 = dev<float>((size_t) T * 8 * N);
        int *cnt = dev<int>(NEXP), *off = dev<int>(NEXP), *list = dev<int>((size_t) T * 8), *nt = dev<int>(1);
        int4* tiles = dev<int4>(T + NEXP);
        double t[8] = {};
        long ntl[2] = {};
        for (int l = 0; l < layers; ++l) {
            int* sel = up(std::vector<int>(picks.begin() + (size_t) l * T * 8, picks.begin() + (size_t) (l + 1) * T * 8));
            for (int mb : {32, 64}) {
                k_pf_moe_count<<<NEXP, 256>>>(sel, 8 * T, cnt);
                k_pf_moe_scan<<<1, NEXP>>>(cnt, off, tiles, nt, mb);
                k_pf_moe_list<<<NEXP, 256>>>(sel, 8 * T, off, list);
                int n = 0;
                CK(cudaMemcpy(&n, nt, 4, cudaMemcpyDeviceToHost));
                ntl[mb == 64] += n;
                const MoeTiles mt{list, tiles, nt, 0};
                const int maxt = 8 * T / mb + NEXP;
                if (mb == 32) {
                    const MoeGU<T_Q8_X> p{G, U, (size_t) (N / 256) * Q8X_SB, gub, mt, x, N, h0, .05f};
                    t[0] += us(2, [&] { k_gemm32<MoeGU<T_Q8_X>, 128, 16, 8, 4><<<dim3(maxt, FFH / 64), 128>>>(p); });
                    const MoeDown<T_Q8_X> q{W, (size_t) Q8X_SB, dnb, mt, h0, wsel, y0, 20.f, FFH};
                    t[1] += us(2, [&] { k_gemm32<MoeDown<T_Q8_X>, 128, 16, 8, 4><<<dim3(maxt, N / 128), 128>>>(q); });
                }
                k_pf_x8<<<dim3(N / 256, T), 256>>>(x, N, N, x8.q, x8.d);
                const MoeGUI pi{G, U, (size_t) (N / 256) * Q8X_SB, gub, mt, x8, N, h1, .05f};
                const int o = mb == 64 ? 5 : 2;
                if (mb == 64) t[o] += us(4, [&] { k_gemm8<MoeGUI, 128, 16, 4, 8, 3><<<dim3(maxt, FFH / 32), 128>>>(pi); });
                else t[o] += us(4, [&] { k_gemm8<MoeGUI, 128, 32, 4, 8, 3><<<dim3(maxt, FFH / 64), 128>>>(pi); });
                if (l == 0) far(mb == 64 ? "gate and up, 64" : "gate and up, 32", h0, h1, (size_t) T * 8 * FFH);
                t[o + 1] += us(8, [&] { k_pf_x8<<<dim3(FFH / 256, 8 * T), 256>>>(h0, FFH, FFH, x8.q, x8.d); });
                const MoeDownI qi{W, (size_t) Q8X_SB, dnb, mt, x8, wsel, y1, 20.f, FFH};
                if (mb == 64) t[o + 2] += us(4, [&] { k_gemm8<MoeDownI, 128, 16, 4, 8, 3><<<dim3(maxt, N / 64), 128>>>(qi); });
                else t[o + 2] += us(4, [&] { k_gemm8<MoeDownI, 128, 32, 4, 8, 3><<<dim3(maxt, N / 128), 128>>>(qi); });
                if (l == 0) far(mb == 64 ? "down, 64" : "down, 32", y0, y1, (size_t) T * 8 * N);
            }
            CK(cudaFree(sel));
        }
        std::printf("experts, mean of the layers (%.0f tiles of 32, %.0f of 64 a layer)\n", (double) ntl[0] / layers, (double) ntl[1] / layers);
        const char* nm[8] = {"gate and up, f32, tiles of 32", "down, f32, tiles of 32", "gate and up, 8 bits, tiles of 32", "h to 8 bits", "down, 8 bits, tiles of 32",
                             "gate and up, 8 bits, tiles of 64", "h to 8 bits", "down, 8 bits, tiles of 64"};
        for (int i = 0; i < 8; ++i) say(nm[i], t[i] / layers);
    }
    std::printf(bad ? "%d BAD\n" : "all close\n", bad);
    return bad != 0;
}

// mb_q8x.cu: the experts' Q8_0 kernels (T_Q8_X, 22 Dec 2026) against a CPU reference in double, and their time beside Q6_K's
// (T_Q6_KX) on the same shapes: 256 random experts laid out as the engine loads them, 8 a token. One card, no model file.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_q8x mb_q8x.cu   (P100: -arch=sm_60, without -DQ4E_TITAN)
// Exit status 1 when a value is further from the reference than TOL of the largest one.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "q4e_pf.cuh"

using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int NE = 256, R = 256, TT = 64;   // experts, gate|up rows a card, tokens
constexpr double TOL = 2e-6, TOL16 = 2e-3;  // f32 sums; the prompt path's f16 activations and outputs
static int bad = 0;

template <class T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> std::vector<T> down(const T* d, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }

struct Q8 {   // rows of cols Q8_0 values in the engine's layout, with their exact values
    int cols; std::vector<uint8_t> b;
    double at(size_t row, int c) const {
        const uint8_t* s = b.data() + (row * (cols / 256) + c / 256) * Q8X_SB;
        __half_raw h; std::memcpy(&h.x, s + 2 * ((c & 255) / 32), 2);
        return (double) __half2float(__half(h)) * (double) (int8_t) s[Q8X_Q + (c & 255)];
    }
};
Q8 make(size_t rows, int cols, std::mt19937& g) {
    Q8 m{cols, std::vector<uint8_t>(rows * (cols / 256) * Q8X_SB)};
    for (size_t s = 0; s < m.b.size(); s += Q8X_SB) {
        for (int i = 0; i < 8; ++i) { const __half h = __float2half_rn(1e-4f + 1e-3f * (float) (g() & 1023) / 1024.f); std::memcpy(&m.b[s + 2 * i], &h, 2); }
        for (int i = 0; i < 256; i += 4) { const uint32_t w = g(); std::memcpy(&m.b[s + Q8X_Q + i], &w, 4); }   // -128 too
    }
    return m;
}
void cmp(const char* name, const std::vector<double>& ref, const std::vector<float>& got, double tol) {
    double mx = 0, er = 0;
    for (size_t i = 0; i < ref.size(); ++i) { mx = std::max(mx, std::fabs(ref[i])); const double d = std::fabs(ref[i] - got[i]); er = std::isfinite(d) ? std::max(er, d) : INFINITY; }
    const bool ok = er <= tol * mx && mx > 0; bad += !ok;
    std::printf("%-4s %-34s %8zu values, largest %.4g, worst error %.2e of it\n", ok ? "ok" : "BAD", name, ref.size(), mx, er / mx);
}
template <class F> double us(F&& f) {
    for (int i = 0; i < 20; ++i) f();
    CK(cudaDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 400; ++i) f();
    CK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 400;
}
static double dsilu(double a) { return a / (1.0 + std::exp(-a)); }

int main() {
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Q8 G = make((size_t) NE * R, N, g), U = make((size_t) NE * R, N, g), D = make((size_t) NE * N, R, g);
    const uint8_t *dG = up(G.b), *dU = up(U.b), *dD = up(D.b);
    const size_t rb = (N / 256) * Q8X_SB, eb = rb * R, deb = (size_t) N * Q8X_SB;
    std::vector<int> sel(TT * 8); std::vector<float> wsel(TT * 8), x((size_t) TT * N);
    std::vector<__half> xh(x.size());
    for (int t = 0; t < TT; ++t) for (int k = 0; k < 8; ++k) {
        int e; bool dup;
        do { e = g() % NE; dup = false; for (int j = 0; j < k; ++j) dup |= sel[t * 8 + j] == e; } while (dup);
        sel[t * 8 + k] = e, wsel[t * 8 + k] = 0.05f + (g() & 255) / 1024.f;
    }
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half_rn(nd(g)), x[i] = __half2float(xh[i]);   // the same values for both paths
    const int* dsel = up(sel); const float *dw = up(wsel), *dx = up(x);
    // references: h[t][k][r], and down on that h (rounded to f32 as the kernels hand it over)
    std::vector<double> rh((size_t) TT * 8 * R);
    for (int s = 0; s < TT * 8; ++s) for (int r = 0; r < R; ++r) {
        double a = 0, b = 0; const float* p = &x[(size_t) (s / 8) * N]; const size_t row = (size_t) sel[s] * R + r;
        for (int c = 0; c < N; ++c) a += G.at(row, c) * p[c], b += U.at(row, c) * p[c];
        rh[(size_t) s * R + r] = dsilu(a) * b;
    }
    double hm = 0; for (double v : rh) hm = std::max(hm, std::fabs(v));
    const float hs = (float) std::exp2(-std::ceil(std::log2(hm)));   // h in (-1, 1): the f16 path's scale
    std::vector<__half> hh(rh.size()); std::vector<float> hf(rh.size());
    for (size_t i = 0; i < rh.size(); ++i) hh[i] = __float2half_rn((float) rh[i] * hs), hf[i] = __half2float(hh[i]);
    std::vector<double> rs((size_t) TT * 8 * N), ry((size_t) TT * N, 0.0);
    for (int s = 0; s < TT * 8; ++s) for (int r = 0; r < N; ++r) {
        double a = 0; for (int c = 0; c < R; ++c) a += D.at((size_t) sel[s] * N + r, c) * hf[(size_t) s * R + c];
        rs[(size_t) s * N + r] = wsel[s] * a; ry[(size_t) (s / 8) * N + r] += wsel[s] * a;
    }
    const float* dhf = up(hf); const __half *dxh = up(xh), *dhh = up(hh);
    float *oh = up(std::vector<float>(rh.size())), *oy = up(std::vector<float>(ry.size()));
    const std::vector<int> tv{16}; const int* dT = up(tv);
    const int T = 16, gy1 = 8 * R / 8, gy2 = 8 * R / 16, dy = N / 16;
    const size_t nh = (size_t) T * 8 * R, ny = (size_t) T * N;
    const std::vector<double> rh16(rh.begin(), rh.begin() + nh), ry16(ry.begin(), ry.begin() + ny);
    auto zero = [&] { CK(cudaMemset(oh, 0, rh.size() * 4)); CK(cudaMemset(oy, 0, ry.size() * 4)); };
    zero(); k_w_moe_gu3<T_Q8_X, 1><<<dim3(T, gy1), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R); cmp("window gate|up, 1 row a warp", rh16, down(oh, nh), TOL);
    zero(); k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, gy2), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R); cmp("window gate|up, 2 rows a warp", rh16, down(oh, nh), TOL);
    zero(); k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, 40), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R); cmp("window gate|up, capped grid", rh16, down(oh, nh), TOL);
    zero(); k_w_moe_gu<T_Q8_X><<<dim3(T, gy2), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R, 2, dT); cmp("any-T window gate|up", rh16, down(oh, nh), TOL);
    zero(); k_moe_gu2<T_Q8_X><<<gy2, 256>>>(dG, dU, rb, eb, dsel, dx, oh, R, 8, 2); cmp("one-token gate|up", std::vector<double>(rh.begin(), rh.begin() + 8 * R), down(oh, 8 * R), TOL);
    zero(); k_w_moe_down3<T_Q8_X, 2, false><<<dim3(T, dy), 256>>>(dD, (size_t) Q8X_SB, deb, dsel, dw, dhf, oy, nullptr, nullptr, nullptr, nullptr, 0); cmp("window down, 2 rows a warp", ry16, down(oy, ny), TOL);
    zero(); k_w_moe_down<T_Q8_X><<<dim3(T, dy), 256>>>(dD, (size_t) Q8X_SB, deb, dsel, dw, dhf, oy, 2, dT); cmp("any-T window down", ry16, down(oy, ny), TOL);
    zero(); k_moe_down2<T_Q8_X><<<dy, 256>>>(dD, (size_t) Q8X_SB, deb, dsel, dw, dhf, oy, 2); cmp("one-token down", std::vector<double>(ry.begin(), ry.begin() + N), down(oy, N), TOL);
    // the prompt path: every slot of an expert in tiles of 32
    std::vector<int> list; std::vector<int4> tiles;
    for (int e = 0; e < NE; ++e) {
        const int f = (int) list.size();
        for (int s = 0; s < TT * 8; ++s) if (sel[s] == e) list.push_back(s);
        for (int i = f; i < (int) list.size(); i += 32) tiles.push_back(make_int4(e, i, std::min(32, (int) list.size() - i), 0));
    }
    const int nt = (int) tiles.size();
    const pf::MoeTiles mt{up(list), up(tiles), up(std::vector<int>{nt}), 0};
    __half* ph = up(std::vector<__half>(rh.size())); float* py = up(std::vector<float>(rs.size()));
    const pf::MoeGU<T_Q8_X> pg{dG, dU, rb, eb, mt, dxh, N, ph, hs};
    const pf::MoeDown<T_Q8_X> pd{dD, (size_t) Q8X_SB, deb, mt, dhh, dw, py, 1.f, R};
    auto chk = [&](const char* a, const char* b) {
        const std::vector<__half> v = down(ph, rh.size()); std::vector<float> f(v.size()); std::vector<double> r(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = __half2float(v[i]), r[i] = rh[i] * hs;
        cmp(a, r, f, TOL16); cmp(b, rs, down(py, rs.size()), TOL16);
    };
    pf::k_gemm<pf::MoeGU<T_Q8_X>, 128, 16, 8, 4, 0><<<dim3(nt, R / 64), 128>>>(pg);
    pf::k_gemm<pf::MoeDown<T_Q8_X>, 128, 16, 8, 4, 0><<<dim3(nt, N / 128), 128>>>(pd);
    CK(cudaDeviceSynchronize()); chk("prompt gate|up, f16 product", "prompt down, f16 product");
#ifdef Q4E_TITAN
    CK(cudaMemset(ph, 0, rh.size() * 2)); CK(cudaMemset(py, 0, rs.size() * 4));
    pf::k_gemm32<pf::MoeGU<T_Q8_X>, 128, 16, 8, 4><<<dim3(nt, R / 64), 128>>>(pg);
    pf::k_gemm32<pf::MoeDown<T_Q8_X>, 128, 16, 8, 4><<<dim3(nt, N / 128), 128>>>(pd);
    CK(cudaDeviceSynchronize()); chk("prompt gate|up, f32 product", "prompt down, f32 product");
#endif
    // time beside Q6_KX: the same random bytes read as Q6_K (only the time counts)
    const size_t rb6 = (N / 256) * 210, eb6 = rb6 * R, deb6 = (size_t) N * 210;
    std::printf("\nus a launch        gate|up: Q6_K 2 rows, Q8_0 1 row, Q8_0 2 rows | down: Q6_K, Q8_0\n");
    for (int t : {1, 2, 3, 4, 8, 16}) {
        const double a6 = us([&] { k_w_moe_gu3<T_Q6_KX, 2><<<dim3(t, gy2), 256>>>(dG, dU, rb6, eb6, dsel, dx, oh, R); });
        const double a1 = us([&] { k_w_moe_gu3<T_Q8_X, 1><<<dim3(t, gy1), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R); });
        const double a2 = us([&] { k_w_moe_gu3<T_Q8_X, 2><<<dim3(t, gy2), 256>>>(dG, dU, rb, eb, dsel, dx, oh, R); });
        const double d6 = us([&] { k_w_moe_down3<T_Q6_KX, 2, false><<<dim3(t, dy), 256>>>(dD, (size_t) Q6X_SB, deb6, dsel, dw, dhf, oy, nullptr, nullptr, nullptr, nullptr, 0); });
        const double d8 = us([&] { k_w_moe_down3<T_Q8_X, 2, false><<<dim3(t, dy), 256>>>(dD, (size_t) Q8X_SB, deb, dsel, dw, dhf, oy, nullptr, nullptr, nullptr, nullptr, 0); });
        std::printf("T %2d               %7.1f %7.1f %7.1f | %7.1f %7.1f\n", t, a6, a1, a2, d6, d8);
    }
    // gate|up with an expert's 512 rows shared by three cards in whole Q8_0 blocks of down's columns: 192, 160 and 160 rows a card
    // (two cards: 256, four: 128). The first rows of every expert, the same kernel: checked at 16 tokens, then timed.
    for (int r : {192, 160, 128}) {
        std::vector<double> rr((size_t) T * 8 * r);
        for (int s = 0; s < T * 8; ++s) for (int i = 0; i < r; ++i) rr[(size_t) s * r + i] = rh[(size_t) s * R + i];
        zero(); k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, 8 * r / 16), 256>>>(dG, dU, rb, eb, dsel, dx, oh, r);
        char nm[48]; std::snprintf(nm, sizeof nm, "window gate|up, %d rows a card", r); cmp(nm, rr, down(oh, rr.size()), TOL);
    }
    std::printf("\nus a launch, Q8_0 gate|up, the faster of 1 and 2 rows a warp (median of 5): rows a card 256, 192, 160, 128\n");
    for (int t : {1, 2, 3, 4, 8, 16}) {
        std::printf("T %2d  ", t);
        for (int r : {256, 192, 160, 128}) {
            double best = 1e30;
            for (int w : {1, 2}) {
                std::vector<double> v;
                for (int i = 0; i < 5; ++i) v.push_back(us([&] {
                    if (w == 1) k_w_moe_gu3<T_Q8_X, 1><<<dim3(t, r), 256>>>(dG, dU, rb, eb, dsel, dx, oh, r);
                    else k_w_moe_gu3<T_Q8_X, 2><<<dim3(t, r / 2), 256>>>(dG, dU, rb, eb, dsel, dx, oh, r); }));
                std::sort(v.begin(), v.end()); best = std::min(best, v[2]);
            }
            std::printf(" %7.1f", best);
        }
        std::printf("\n");
    }
    std::printf("%s\n", bad ? "FAILED" : "all kernels agree with the reference");
    return bad ? 1 : 0;
}

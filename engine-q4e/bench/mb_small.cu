// mb_small.cu: the window kernels with less code (q4e_small.cuh) against the ones they replace: the same bits on random data, and the
// time of each alone in a graph. The gain shows in mb_win3, where the kernels run in turn (22 Dec 2026).
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_small mb_small.cu
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "q4e_small.cuh"

using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
__global__ void k_none(float* y) { if (blockIdx.x == 100000) *y = 1.f; }
static cudaStream_t st; static int bad = 0;
template <class F> static float us(F f) {
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b; std::vector<float> v;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < 100; ++i) f(); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaGraphLaunch(ge, st));
    for (int i = 0; i < 5; ++i) { float ms; CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(10.f * ms); }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[2];
}
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
// f and g write n floats at y (zeroed before each): the same bits, and their times
template <class F, class G> static void same(const char* nm, int t, float* y, size_t n, F f, G g) {
    std::vector<float> a(n), b(n);
    CK(cudaMemset(y, 0, n * 4)); CK(cudaDeviceSynchronize()); f(); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(a.data(), y, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemset(y, 0, n * 4)); CK(cudaDeviceSynchronize()); g(); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(b.data(), y, n * 4, cudaMemcpyDeviceToHost));
    size_t d = 0, z = 0; for (size_t i = 0; i < n; ++i) d += std::memcmp(&a[i], &b[i], 4) != 0, z += a[i] != 0.f && std::isfinite(a[i]);
    bad += d || !z;
    std::printf("%-4s T %d %-14s %8zu values (%zu not zero), %zu differ | %6.2f -> %6.2f us alone\n", d || !z ? "BAD" : "ok", t, nm, n, z, d, us(f), us(g));
}
int main() {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 g(7); auto rf = [&](float a) { return a * ((int) (g() % 20001) - 10000) / 1e4f; };
    std::vector<int8_t> hq((size_t) D * 520); for (auto& v : hq) v = (int8_t) (g() % 255 - 127);
    std::vector<__half> hd(hq.size() / 32); for (auto& v : hd) v = __float2half(rf(2e-3f));
    std::vector<float> hx((size_t) TMAX * D), hw(D), hs(TMAX * 32), hl((size_t) TMAX * HC * (LR + HC)), hr((size_t) 257 * N); for (auto& v : hx) v = rf(2.f); for (auto& v : hw) v = 1.f + rf(.3f); for (auto& v : hl) v = rf(1.f); for (auto& v : hr) v = rf(.05f);
    for (int t = 0; t < TMAX; ++t) for (int b = 0; b < 32; ++b) { float a = 0; for (int i = 0; i < 256; ++i) { const float v = hx[(size_t) t * D + b * 256 + i]; a += v * v; } hs[t * 32 + b] = a; }
    const int8_t* q = up(hq); const __half* d = up(hd); const float *x = up(hx), *w = up(hw), *sq = up(hs), *lip0 = up(hl), *rw = up(hr); float* res = up(hx);
    constexpr int NE = 64, R = 256; std::vector<uint8_t> he((size_t) NE * R * 8 * Q8X_SB); for (size_t i = 0; i < he.size(); ++i) he[i] = (uint8_t) g();
    for (size_t s = 0; s < he.size(); s += Q8X_SB) for (int i = 0; i < 8; ++i) { const __half h = __float2half(rf(2e-3f)); std::memcpy(&he[s + 2 * i], &h, 2); }
    std::vector<int> sel(TMAX * 8); for (int t = 0; t < TMAX; ++t) for (int k = 0; k < 8; ++k) for (bool dup = true; dup;) { sel[t * 8 + k] = (int) (g() % (t % 2 ? 20 : NE)); dup = false; for (int j = 0; j < k; ++j) dup |= sel[t * 8 + j] == sel[t * 8 + k]; } const uint8_t* E = up(he); const int* ds = up(sel); std::vector<float> hws(TMAX * 8); for (auto& v : hws) v = .1f + rf(.09f); const float* wd = up(hws);
    std::vector<uint16_t> hb((size_t) 257 * N); for (size_t i = 0; i < hb.size(); ++i) { uint32_t u; std::memcpy(&u, &hr[i], 4); hb[i] = (uint16_t) (u >> 16); }
    const uint16_t* rb = up(hb);
    const size_t ny = (size_t) TMAX * D + 4096; float* y = up(std::vector<float>(ny + 4096)); float* li = up(std::vector<float>((size_t) TMAX * (LR + HC)));
    unsigned* cnt = up(std::vector<unsigned>(TMAX, 0u)); unsigned *c1 = up(std::vector<unsigned>(1, 0u)), *c2 = up(std::vector<unsigned>(1, 0u));
    int* pT = up(std::vector<int>(1, 0)); unsigned long long* slot = up(std::vector<unsigned long long>((size_t) XR * TMAX * N, 0ull)); int* ys = up(std::vector<int>(TMAX * 8)); float* yl = up(std::vector<float>(TMAX * 257));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value, M = LR + HC; const size_t sm = (size_t) T * (N + N / 8) * 4; CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
        CK(cudaFuncSetAttribute(k_gq8<1, 2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm)); CK(cudaFuncSetAttribute(k_gq8_s<2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        CK(cudaFuncSetAttribute(k_hcA<1, T, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm)); CK(cudaFuncSetAttribute(k_hcA_s<T, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        for (int rows : {2048, 512}) {
            int b0, b1; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, k_gq8<1, 2048, T>, 256, sm)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, k_gq8_s<2048, T>, 256, sm));
            const std::string nm = "dense " + std::to_string(rows) + " (" + std::to_string(b0) + "/" + std::to_string(b1) + ")";
            same(nm.c_str(), T, y, (size_t) T * rows, [&, b0] { k_gq8<1, 2048, T><<<std::min(rows / 8, 30 * b0), 256, sm, st>>>(q, d, x, N, y, rows, rows, 1.f, 0, nullptr, 0); },
                 [&, b1] { k_gq8_s<2048, T><<<std::min(rows / 8, 30 * b1), 256, sm, st>>>(q, d, x, N, y, rows, rows); });
        }
        same("mixer A", T, y, (size_t) TMAX * HC * M, [&] { k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, st>>>(res, w, sq, 1e-6f, q, d, M, y); }, [&] { k_hcA_s<T, 32><<<dim3(14, HC), 1024, sm, st>>>(res, w, sq, 1e-6f, q, d, M, y); });
        same("mixer B", T, y, (size_t) T * N, [&] { k_hcB<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip0, li, q, d, y); }, [&] { k_hcB_s<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip0, li, q, d, y); });
        same("mixer B's li", T, li, (size_t) T * M, [&] { k_hcB<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip0, li, q, d, y); }, [&] { k_hcB_s<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip0, li, q, d, y); });
        same("router's sums", T, yl, (size_t) T * 257, [&] { k_router<T, 8><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); }, [&] { k_router_s<T><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); });
        same("router's w", T, y, (size_t) T * 8, [&] { k_router<T, 8><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); }, [&] { k_router_s<T><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); });
        same("router's picks", T, (float*) ys, (size_t) T * 8, [&] { k_router<T, 8><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); }, [&] { k_router_s<T><<<33, 256, 0, st>>>(rw, x, N, yl, 257, 257, cnt, ys, y); });
        same("router bf16", T, y, (size_t) T * 8, [&] { k_router<T, 8, true><<<33, 256, 0, st>>>((const float*) rb, x, N, yl, 257, 257, cnt, ys, y); }, [&] { k_router_s<T, true><<<33, 256, 0, st>>>((const float*) rb, x, N, yl, 257, 257, cnt, ys, y); });
        for (int r : {256, 192}) same(r == 256 ? "experts 256" : "experts 192", T, y, (size_t) T * 8 * r, [&, r] { k_w_moe_gu3<T_Q8_X, 2><<<dim3(T, r / 2), 256, 0, st>>>(E, E + 8 * Q8X_SB, (size_t) 8 * Q8X_SB, (size_t) (R - 1) * 8 * Q8X_SB, ds, x, y, r); },
             [&, r] { k_moe_gu_s<1><<<dim3(T, r / 2), 256, 0, st>>>(E, E + 8 * Q8X_SB, (size_t) (R - 1) * 8 * Q8X_SB, ds, x, y, r); });
        {   // the recurrence: its outputs, its state, the convolution's, the snapshots (each run starts from the same state)
            static float *S = up(std::vector<float>(16 * 128 * 128)), *cs = up(std::vector<float>(3 * 4096)), *css = up(std::vector<float>((size_t) TMAX * 3 * 4096)), *sn = up(std::vector<float>((size_t) 5 * 16 * 128 * 128));
            static const float *S0 = up([&] { std::vector<float> v(16 * 128 * 128); for (auto& a : v) a = rf(.3f); return v; }()), *cw = up([&] { std::vector<float> v(4 * 4096); for (auto& a : v) a = rf(.5f); return v; }()), *neg = up(std::vector<float>(16, -.5f));
            static int* one = up(std::vector<int>(1, 1));
            const float* in = x; auto go = [&](auto f) { cudaMemcpyAsync(S, S0, 16 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, st); cudaMemsetAsync(cs, 0, 3 * 4096 * 4, st); f(); };
            auto o96 = [&] { go([&] { k_w_gdn<T, 96><<<16, 128, 0, st>>>(in, 6176, cw, cs, css, S, neg, neg, w, y, 16, 1e-6f, sn, one); }); };
            auto test = [&](const char* nm, auto f) { auto g2 = [&] { go(f); }; same((std::string(nm) + " out").c_str(), T, y, (size_t) T * 2048, o96, g2); same((std::string(nm) + " state").c_str(), T, S, 16 * 128 * 128, o96, g2);
                same((std::string(nm) + " conv").c_str(), T, cs, 3 * 2048, o96, g2); if (T > 1) same((std::string(nm) + " snap").c_str(), T, sn, (size_t) (T - 1) * 16 * 128 * 128, o96, g2), same((std::string(nm) + " csnap").c_str(), T, css, (size_t) (T - 1) * 3 * 4096, o96, g2); };
            test("gdn 80", [&] { k_gdn_s<T, 80><<<16, 128, 0, st>>>(in, 6176, cw, cs, css, S, neg, neg, w, y, 16, 1e-6f, sn, one); });
        }
        {   // the experts' gate and up with the shared expert's
            auto two = [&] { k_moe_gu_s<1><<<dim3(T, 128), 256, 0, st>>>(E, E + 8 * Q8X_SB, (size_t) (R - 1) * 8 * Q8X_SB, ds, x, y, 256); k_gq8_s<2048, T><<<64, 256, sm, st>>>(q, d, x, N, y + (size_t) T * 2048, 512, 512); };
            auto one = [&] { k_moe_gu_s<1, true><<<dim3(T, 128 + 64), 256, 0, st>>>(E, E + 8 * Q8X_SB, (size_t) (R - 1) * 8 * Q8X_SB, ds, x, y, 256, q, d, y + (size_t) T * 2048); };
            same("experts+shared", T, y, (size_t) T * (2048 + 512), two, one);
            if constexpr (T > 1) for (int gr : {30, 60, 90, 120}) same(("read once " + std::to_string(gr)).c_str(), T, y, (size_t) T * (2048 + 512), one, [&, gr] { k_moe_guu_s<T, true><<<gr, 256, 0, st>>>(E, E + 8 * Q8X_SB, (size_t) (R - 1) * 8 * Q8X_SB, ds, x, y, q, d, y + (size_t) T * 2048); });
        }
        {   // down with the shared expert: its gate|up through k_w_swiglu, or as they are
            const float *hh = x, *gu = x + 777, *gs = x + 5; const int8_t* sq8 = q + 4096; const __half* sd = d + 64; float* shh = li;
            auto old = [&](auto sh) { constexpr bool S = decltype(sh)::value; if (S) k_w_swiglu<<<dim3(1, T), 256, 0, st>>>(gu, shh, 256, 512, pT);
                k_w_moe_down3<T_Q8_X, 2, S><<<dim3(T, N / 16), 256, 0, st>>>(E, (size_t) Q8X_SB, (size_t) N * Q8X_SB, ds, wd, hh, y, sq8, sd, shh, gs, 257); };
            auto nw = [&](auto sh) { constexpr bool S = decltype(sh)::value; k_moe_down_s<S><<<dim3(T, N / 16), 256, 0, st>>>(E, (size_t) N * Q8X_SB, ds, wd, hh, y, sq8, sd, gu, gs, 257); };
            same("down", T, y, (size_t) T * N, [&] { old(std::false_type{}); }, [&] { nw(std::false_type{}); });
            same("down + shared", T, y, (size_t) T * N, [&] { old(std::true_type{}); }, [&] { nw(std::true_type{}); });
            if constexpr (T > 1) for (int gr : {30, 60, 90, 128}) same(("down once " + std::to_string(gr)).c_str(), T, y, (size_t) T * N, [&] { nw(std::true_type{}); }, [&, gr] { k_moe_downu_s<T, true><<<gr, 256, 0, st>>>(E, (size_t) N * Q8X_SB, ds, wd, hh, y, sq8, sd, gu, gs, 257); });
        }
        {   // the exchange (with itself) and the combine: two launches, one (T 1: k_w_xchg8c), the new one
            static float* full = up(std::vector<float>(TMAX * N)); static unsigned* done = up(std::vector<unsigned>(1, 0u)); static unsigned* slot4 = up(std::vector<unsigned>((size_t) XR * TMAX * N, X4_NONE));
            auto two = [&] { cudaMemcpyAsync(y, res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, st); k_w_xchg8<<<1, 1024, 0, st>>>(x + 99, slot, slot, c1, full, 0, pT, nullptr); k_w_combine<<<dim3(D / 256, T), 256, 0, st>>>(y, full, lip0, y + (size_t) TMAX * D, pT); };
            auto sep = [&] { cudaMemcpyAsync(y, res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, st); if constexpr (T <= 3) k_xchg8_s<T><<<1, 1024, 0, st>>>(x + 99, slot, slot, c1, full, 0); k_w_combine<<<dim3(D / 256, T), 256, 0, st>>>(y, full, lip0, y + (size_t) TMAX * D, pT); };
            auto one = [&] { cudaMemcpyAsync(y, res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, st); k_xchgc_s<<<dim3(XCB, T), N / XCB, 0, st>>>(x + 99, (float*) slot4, slot4, c1, done, 0, y, lip0, y + (size_t) TMAX * D); };
            auto old1 = [&] { cudaMemcpyAsync(y, res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, st); k_w_xchg8c<1><<<1, 1024, 0, st>>>(x + 99, slot, slot, c1, 0, y, lip0, y + (size_t) TMAX * D); };
            const size_t nn = (size_t) TMAX * D + T * 32;
            if (T <= 3) same("xchg+combine s", T, y, nn, two, sep); same("xchg+combine 1", T, y, nn, two, one); if (T == 1) same("xchg8c / new", T, y, nn, old1, one);
            std::printf("     T %d: the copy alone %.2f us, an empty launch of 1 / 240 blocks %.2f / %.2f us, 240 of 256 threads x 4: %.2f\n", T, us([&] { cudaMemcpyAsync(y, res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, st); }), us([&] { k_none<<<1, 32, 0, st>>>(y); }), us([&] { k_none<<<240, 256, 0, st>>>(y); }), us([&] { for (int i = 0; i < 4; ++i) k_none<<<240, 256, 0, st>>>(y); }));
        }
        if (T <= 3) same("exchange", T, y, (size_t) T * N, [&] { k_w_xchg8<<<1, 1024, 0, st>>>(x, slot, slot, c1, y, 0, pT, nullptr); }, [&] { k_xchg8_s<T><<<1, 1024, 0, st>>>(x, slot, slot, c1, y, 0); });
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 5>{});
    (void) c2; std::printf("%s\n", bad ? "FAILED" : "all the same bits"); return bad ? 1 : 0;
}

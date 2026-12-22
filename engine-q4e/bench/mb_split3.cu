// mb_split3.cu: what a window's parts take on one card with a half of the model (two cards) and with the largest share of three
// (12 of 32 value heads, 6 of 16 query / key heads: 37.5 %), 22 Dec 2026. The engine's own kernels in CUDA graphs of REPS launches;
// one card, no model file, random weights. The exchange is a loopback through mapped host memory: a card puts its partials and
// reads them back once (two cards) or twice (three), so it holds the link's time but not the wait for a slower card.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_split3 mb_split3.cu   (P100: -arch=sm_60, without -DQ4E_TITAN)
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "q4e_win.cuh"

using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int REPS = 100;
constexpr float EPSN = 1e-6f;
static cudaStream_t st;

template <class F> static float once(F launch, int reps) {   // us a launch, the median of 5 runs of the graph
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < reps; ++i) launch();
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
    std::vector<float> v;
    for (int i = 0; i < 5; ++i) {
        float ms; CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(1e3f * ms / reps);
    }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    std::sort(v.begin(), v.end());
    return v[2];
}
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

__global__ void k_empty(int* p) { if (p && threadIdx.x == 4096) *p = 1; }
// k_w_xchg8 for three cards: one put, then the partials of two others, summed in the cards' order (the same bits on every card)
__global__ void __launch_bounds__(1024) k_xchg8_3(const float* __restrict__ part, unsigned long long* slot, const unsigned long long* oa,
                                                  const unsigned long long* ob, unsigned* cnt, float* __restrict__ full, int c, int T) {
    const unsigned k = cnt[0];
    const int n = T * N;
    const size_t at = (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) slot[at + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(part[i]);
    const volatile unsigned long long *a = oa + at, *b = ob + at;
    for (int base = threadIdx.x; base < n; base += blockDim.x * 4) {
        unsigned long long wa[4], wb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int i = base + j * blockDim.x; wa[j] = i < n ? a[i] : 0ull; wb[j] = i < n ? b[i] : 0ull; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j * blockDim.x;
            if (i >= n) break;
            const long long t0 = clock64();
            while ((unsigned) (wa[j] >> 32) != k + 1 || (unsigned) (wb[j] >> 32) != k + 1) {
                wa[j] = a[i], wb[j] = b[i];
                if (clock64() - t0 > 3000000000LL) __trap();
            }
            const float m = part[i], x = __uint_as_float((unsigned) wa[j]), y = __uint_as_float((unsigned) wb[j]);
            full[i] = c == 0 ? (m + x) + y : c == 1 ? (x + m) + y : (x + y) + m;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}

int main(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    CK(cudaSetDevice(card)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, card));
    std::printf("%s, %d SMs, pci %02x | us a launch in a graph of %d, median of 5\n", pr.name, pr.multiProcessorCount, pr.pciBusID, REPS);
    const int NSM = pr.multiProcessorCount, MD = LR + HC, HEAD = 124160;
    std::mt19937 g(11);
    std::vector<int8_t> hq((size_t) HEAD * N);
    for (size_t i = 0; i + 4 <= hq.size(); i += 4) { const uint32_t w = g(); std::memcpy(&hq[i], &w, 4); }
    for (auto& v : hq) if (v == -128) v = -127;
    std::vector<__half> hd((size_t) HEAD * N / 32);
    for (auto& v : hd) v = __float2half(1e-3f * (float) (1 + g() % 1000) / 1000.f);
    std::vector<float> hx((size_t) TMAX * D), hf((size_t) 256 * N);
    for (auto& v : hx) v = (float) ((int) (g() % 2001) - 1000) / 1000.f;
    for (auto& v : hf) v = (float) ((int) (g() % 2001) - 1000) / 1e5f;
    int8_t* q = up(hq); __half* d = up(hd);
    float *x = up(hx), *w32 = up(hf), *y = dev<float>((size_t) TMAX * HEAD), *res = up(hx), *one = up(std::vector<float>(D, 1.f)),
          *sqp = up(std::vector<float>(TMAX * 32, 256.f)), *lip = dev<float>((size_t) HC * TMAX * MD), *li = dev<float>((size_t) TMAX * MD), *mixed = dev<float>((size_t) TMAX * N);
    int* pT = dev<int>(1); int* sn = up(std::vector<int>(4, 1));
    float *gin = dev<float>((size_t) TMAX * 6176), *cst = dev<float>(3 * 4096), *csnap = dev<float>((size_t) TMAX * 3 * 4096), *S = dev<float>(16 * 128 * 128), *snap = dev<float>((size_t) TMAX * 16 * 128 * 128),
          *go = dev<float>((size_t) TMAX * 2048);
    const size_t sb = (size_t) XR * TMAX * N * 8;
    unsigned long long *h1, *h2, *s1, *s2;   // two host slots; both puts are timed as one card's work is
    CK(cudaHostAlloc(&h1, sb, cudaHostAllocMapped)); CK(cudaHostAlloc(&h2, sb, cudaHostAllocMapped));
    std::memset(h1, 0, sb); std::memset(h2, 0, sb);
    CK(cudaHostGetDevicePointer(&s1, h1, 0)); CK(cudaHostGetDevicePointer(&s2, h2, 0));
    unsigned *c1 = dev<unsigned>(1), *c2 = dev<unsigned>(1);
    std::printf("an empty kernel: %.2f us\n", once([&] { k_empty<<<1, 32, 0, st>>>(nullptr); }, REPS));

    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value, RPW = T == 5 ? 2 : 1;
        CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
        const size_t sm = (size_t) T * (2048 + 256) * 4;
        CK(cudaFuncSetAttribute(k_gq8<RPW, 2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        int bps = 1; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_gq8<RPW, 2048, T>, 256, sm)); bps = std::max(bps, 1);
        auto dense = [&](int rows, int reps) {
            return once([&] { k_gq8<RPW, 2048, T><<<std::min((rows + 8 * RPW - 1) / (8 * RPW), NSM * bps), 256, sm, st>>>(q, d, x, N, y, rows, rows, 1.f, 0, nullptr, 0); }, reps); };
        auto cols = [&](int rows, int k) {   // the engine's product for columns that k_gq8 does not take
            return once([&] { k_bq8<4, 16, T><<<(rows + 31) / 32, 256, 0, st>>>(q, d, k, x, N, y, rows, rows, pT, 1.f, 0, nullptr, 0); }, REPS); };
        auto show = [&](const char* nm, double two, double three) { std::printf("  %-44s %8.1f %8.1f   %.3f\n", nm, two, three, three / two); };
        std::printf("\nT %d%43s two cards  three   ratio\n", T, "");
        show("GDN in: 16 / 12 value heads (6176 / 4632 rows)", dense(6176, REPS), dense(4632, REPS));
        auto gdn = [&](int nv) { return once([&] { k_w_gdn<T, 96><<<nv, 128, 0, st>>>(gin, 6176, one, cst, csnap, S, one, one, one, go, 16, EPSN, snap, sn); }, REPS); };
        show("GDN core: 16 / 12 heads", gdn(16), gdn(12));
        show("GDN out: 2048 / 1536 columns", dense(2048, REPS), std::min(cols(2048, 1536), dense(2048, REPS)));
        show("head: 124160 / 82784 rows", dense(HEAD, 10), dense(82784, 10));
        show("shared expert gate|up: 512 / 384 rows", dense(512, REPS), dense(384, REPS));
        auto route = [&](int m) { return once([&] { k_bf32<1, T><<<(m + 7) / 8, 256, 0, st>>>(w32, N, x, N, y, m, m, pT); }, REPS); };
        show("router: 256 rows on every card / 88", route(256), route(88));
        const size_t sa = (size_t) T * (N + N / 8) * 4;
        CK(cudaFuncSetAttribute(k_hcA<1, T, false, T == 1 ? 8 : 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sa));
        auto hca = [&](int m) { return once([&] {
            if constexpr (T == 1) k_hcA<1, T, false, 8><<<dim3((m + 7) / 8, HC), 256, sa, st>>>(res, one, sqp, EPSN, q, d, m, lip);
            else k_hcA<1, T, false, 32><<<dim3((m + 31) / 32, HC), 1024, sa, st>>>(res, one, sqp, EPSN, q, d, m, lip); }, REPS); };
        show("mixer A: 260 rows on every card / 88", hca(MD), hca(88));
        auto hcb = [&](int n) { return once([&] { k_hcB<T, 16><<<n / 16, 128, 0, st>>>(res, one, sqp, EPSN, lip, li, q, d, mixed); }, REPS); };
        show("mixer B: 2048 columns on every card / 688", hcb(N), hcb(688));
        show("exchange, host loopback: 1 / 2 other cards", once([&] { k_w_xchg8<<<1, 1024, 0, st>>>(x, s1, s1, c1, mixed, 0, pT, nullptr); }, REPS),
             once([&] { k_xchg8_3<<<1, 1024, 0, st>>>(x, s2, s2, s2, c2, mixed, 0, T); }, REPS));
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 5>{});
    return 0;
}

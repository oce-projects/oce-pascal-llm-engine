// mb_switch.cu: what it costs a card to go from one kernel to another in a CUDA graph (22 Dec 2026). The same launches in two orders,
// all of a kind together or in turn: the difference is the price of the change. Small kernels, then the window's own pair (the mixer's).
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_switch mb_switch.cu
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "q4e_win.cuh"

using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
using L = std::function<void()>;
static float graph(const std::vector<L>& v) {   // us for the whole list, the median of 9
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (auto& f : v) f(); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
    std::vector<float> r;
    for (int i = 0; i < 9; ++i) { float ms; CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); r.push_back(1e3f * ms); }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); std::sort(r.begin(), r.end());
    return r[4];
}
// K different kernels, R launches of each: grouped, then in turn; us a launch
static void pair(const char* nm, const std::vector<L>& k, int R = 200) {
    std::vector<L> a, b;
    for (auto& f : k) for (int i = 0; i < R; ++i) a.push_back(f);
    for (int i = 0; i < R; ++i) for (auto& f : k) b.push_back(f);
    const float n = (float) a.size(), x = graph(a) / n, y = graph(b) / n;
    std::printf("%-62s %6.2f %6.2f   %+5.2f\n", nm, x, y, y - x);
}
template <int I> __global__ void k_small(float* p) { if (threadIdx.x == 99999) p[I] += I + 1; }
template <int I, int S> __global__ void k_shared(float* p) { __shared__ float s[S]; s[threadIdx.x] = p[threadIdx.x] * I; __syncthreads(); if (s[(threadIdx.x + 1) % 32] == 1e30f) p[I] = 1.f; }
// much code: a chain of different operations the compiler cannot fold
template <int I, int NOP> __global__ void k_long(float* p) {
    float v = p[threadIdx.x], w = p[threadIdx.x + 1];
#pragma unroll
    for (int i = 0; i < NOP; ++i) { v = v * (1.f + 1e-3f * (i * 7 + I)) + w; w = w * v + (float) (i ^ I); }
    if (v == 1e30f) p[I] = w;
}
__global__ void k_stream(const float* a, size_t n, float* out) {
    float v = 0.f;
    for (size_t i = (size_t) (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += (size_t) gridDim.x * blockDim.x * 4) { const float4 x = __ldg((const float4*) (a + i)); v += x.x + x.w; }
    if (v == 1e30f) out[0] = v;
}
template <int NOP> static std::vector<L> eight(float* p) {
    return {[=] { k_long<0, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<1, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<2, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<3, NOP><<<30, 256, 0, st>>>(p); },
            [=] { k_long<4, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<5, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<6, NOP><<<30, 256, 0, st>>>(p); }, [=] { k_long<7, NOP><<<30, 256, 0, st>>>(p); }};
}
int main() {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto dev = [](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    float* p = dev(1 << 20);
    std::printf("us a launch%51s grouped  in turn  change\n", "");
    pair("2 empty kernels, 1 block", {[&] { k_small<0><<<1, 32, 0, st>>>(p); }, [&] { k_small<1><<<1, 32, 0, st>>>(p); }});
    pair("4 empty kernels, 1 block", {[&] { k_small<0><<<1, 32, 0, st>>>(p); }, [&] { k_small<1><<<1, 32, 0, st>>>(p); }, [&] { k_small<2><<<1, 32, 0, st>>>(p); }, [&] { k_small<3><<<1, 32, 0, st>>>(p); }});
    pair("1 empty kernel, 1 and 240 blocks", {[&] { k_small<0><<<1, 32, 0, st>>>(p); }, [&] { k_small<0><<<240, 32, 0, st>>>(p); }});
    pair("2 kernels, the same shared memory (4 KB)", {[&] { k_shared<0, 1024><<<30, 32, 0, st>>>(p); }, [&] { k_shared<1, 1024><<<30, 32, 0, st>>>(p); }});
    pair("2 kernels, 4 and 32 KB of shared memory", {[&] { k_shared<0, 1024><<<30, 32, 0, st>>>(p); }, [&] { k_shared<1, 8192><<<30, 32, 0, st>>>(p); }});
    pair("2 kernels of 32 and 256 threads a block", {[&] { k_small<0><<<30, 32, 0, st>>>(p); }, [&] { k_small<1><<<30, 256, 0, st>>>(p); }});
    pair("2 kernels, about 1,500 instructions", {[&] { k_long<0, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<1, 256><<<30, 256, 0, st>>>(p); }});
    pair("2 kernels, about 6,000 instructions", {[&] { k_long<0, 1024><<<30, 256, 0, st>>>(p); }, [&] { k_long<1, 1024><<<30, 256, 0, st>>>(p); }});
    pair("8 kernels, about 1,500 instructions", {[&] { k_long<0, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<1, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<2, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<3, 256><<<30, 256, 0, st>>>(p); },
        [&] { k_long<4, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<5, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<6, 256><<<30, 256, 0, st>>>(p); }, [&] { k_long<7, 256><<<30, 256, 0, st>>>(p); }}, 60);
    // the code again from memory: a kernel after another that read FL MB of data (the experts read ~13 MB a layer), itself alone
    // (its code still in the SMs' caches) against eight of its size in turn (its code gone from them, and from L2 when FL is large)
    float* big = dev((size_t) 64 << 18);
    for (int fl : {0, 1, 16}) {
        auto F = [&] { k_stream<<<120, 256, 0, st>>>(big, (size_t) fl << 18, p); };
        auto one = [&](const char* nm, const std::vector<L>& k) {
            std::vector<L> a, b, f;
            for (int i = 0; i < 40; ++i) for (size_t j = 0; j < k.size(); ++j) { f.push_back(F); a.push_back(F); a.push_back(k[0]); b.push_back(F); b.push_back(k[j]); }
            const float n = (float) f.size(), z = graph(f) / n;
            const float x = graph(a) / n - z, y = graph(b) / n - z;
            std::printf("after %2d MB read: %-20s itself %6.2f, eight in turn %6.2f   %+5.2f us\n", fl, nm, x, y, y - x);
        };
        one("64 steps", eight<64>(p)); one("96 steps", eight<96>(p)); one("128 steps", eight<128>(p)); one("160 steps", eight<160>(p)); one("192 steps", eight<192>(p));
        one("256 steps", eight<256>(p)); one("384 steps", eight<384>(p)); one("512 steps", eight<512>(p));
    }
    constexpr int T = 3; const int M = LR + HC; const size_t sm = (size_t) T * (N + N / 8) * 4;
    CK(cudaFuncSetAttribute(k_hcA<1, T, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
    float *res = dev((size_t) TMAX * D), *w = dev(D), *sq = dev(TMAX * 32), *lip = dev((size_t) TMAX * HC * M), *li = dev((size_t) TMAX * M), *mx = dev(TMAX * N), *q = dev((size_t) 200 * D * 516 / 4), *d = dev((size_t) D * 516);
    int ia = 0, ib = 0;
    auto A = [&](bool far) { return [&, far] { const int8_t* Q = (const int8_t*) q + (far ? (size_t) (ia++ % 200) * D * 516 : 0); k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, st>>>(res, w, sq, 1e-6f, Q, (const __half*) d, M, lip); }; };
    auto B = [&](bool far) { return [&, far] { const int8_t* Q = (const int8_t*) q + (far ? (size_t) (ib++ % 200) * D * 516 : 0) + (size_t) D * M; k_hcB<T, 16><<<N / 16, 128, 0, st>>>(res, w, sq, 1e-6f, lip, li, Q, (const __half*) d, mx); }; };
    pair("the mixer's two kernels, T 3, one mixer's weights", {A(false), B(false)});
    pair("the mixer's two kernels, T 3, 200 mixers' weights", {A(true), B(true)});
    int ic = 0, id = 0; float *out = dev((size_t) TMAX * N); int* pT = (int*) dev(1); const int t3 = T; CK(cudaMemcpy(pT, &t3, 4, cudaMemcpyHostToDevice)); (void) ic; (void) id;
    pair("the mixer's and the combine, T 3, 200 mixers' weights", {A(true), B(true), [&] { k_w_combine<<<dim3(D / 256, T), 256, 0, st>>>(res, out, li, sq, pT); }});
    return 0;
}

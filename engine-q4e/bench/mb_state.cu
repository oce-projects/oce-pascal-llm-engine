// mb_state.cu: the least time to read and write back the recurrent state of a layer (16 x 128 x 128 floats, 1 MB) on a P40, by blocks and
// ways (23 Dec 2026). Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -I../src -o mb_state mb_state.cu
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
template <class F> static float us(F f) {
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t a, b; std::vector<float> v;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < 50; ++i) f(i); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaGraphLaunch(ge, st));
    for (int i = 0; i < 7; ++i) { float ms; CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(20.f * ms); }
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[3];
}
// n float4 a thread, every one read, then written back (W), 65536 float4 in all
template <int NF, bool R, bool WR> __global__ void k_io(float4* s, float* out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
    float4 v[NF]; float a = 0.f;
#pragma unroll
    for (int i = 0; i < NF; ++i) v[i] = R ? s[e + i * all] : make_float4(e, e, e, e);
#pragma unroll
    for (int i = 0; i < NF; ++i) if (WR) { v[i].x *= 1.5f; s[e + i * all] = v[i]; } else a += v[i].x + v[i].y + v[i].z + v[i].w;
    if (!WR && a == 12345.f) *out = a;
}
template <int TOK> __global__ void k_chain(float* s) {   // one warp a block: TOK x 128 dependent sums, 4 of them apart
    float a = s[threadIdx.x], b = a + 1;
    for (int i = 0; i < TOK * 128; ++i) a = a * b + 0.5f;
    if (a == 12345.f) s[threadIdx.x] = a;
}
int main() {
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float4* s; CK(cudaMalloc(&s, (size_t) 50 << 20)); CK(cudaMemset(s, 0, (size_t) 50 << 20)); float* o = (float*) s; const int M = 65536;
    auto go = [&](auto nf, int thr) { constexpr int F = decltype(nf)::value; const int bl = M / F / thr;
        std::printf("%4d blocks of %4d threads, %2d x 16 bytes a thread: read %6.2f, write %6.2f, both %6.2f us\n", bl, thr, F, us([&](int i) { k_io<F, true, false><<<bl, thr, 0, st>>>(s + (size_t) i * M, o); }),
                    us([&](int i) { k_io<F, false, true><<<bl, thr, 0, st>>>(s + (size_t) i * M, o); }), us([&](int i) { k_io<F, true, true><<<bl, thr, 0, st>>>(s + (size_t) i * M, o); })); };
    go(std::integral_constant<int, 32>{}, 128); go(std::integral_constant<int, 8>{}, 128); go(std::integral_constant<int, 4>{}, 256); go(std::integral_constant<int, 2>{}, 256); go(std::integral_constant<int, 1>{}, 512); go(std::integral_constant<int, 2>{}, 1024); go(std::integral_constant<int, 4>{}, 512);
    std::printf("chains: 1 token %.2f, 4 tokens %.2f us\n", us([&](int) { k_chain<1><<<64, 32, 0, st>>>(o); }), us([&](int) { k_chain<4><<<64, 32, 0, st>>>(o); }));
    int clk; CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0)); std::printf("clock %d MHz\n", clk / 1000);
}

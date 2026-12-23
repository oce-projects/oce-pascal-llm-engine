// mb_peak.cu: a P40's plain speed in dp2a, dp4a, multiply-add and whole number to float (23 Dec 2026)
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -o mb_peak mb_peak.cu
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
__device__ __forceinline__ int dp2(uint32_t x, uint32_t w, int c) { int r; asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(w), "r"(c)); return r; }
__device__ __forceinline__ int dp4(int x, int w, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(w), "r"(c)); return r; }
// OP 0 dp2a, 1 dp4a, 2 fma, 3 int to float; A sums, IT x 16 rounds
template <int OP, int A, int LD> __global__ void k(int* o, int it, int s) {
    __shared__ uint4 sh[64][8];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sh[i / 8][i % 8] = make_uint4(i * s, i, s, i + s);
    __syncthreads();
    int a[A]; uint32_t x[4], w[4];
    for (int i = 0; i < A; ++i) a[i] = threadIdx.x * i + s;
    for (int i = 0; i < 4; ++i) x[i] = s * i + threadIdx.x, w[i] = s + i * 77;
    for (int n = 0; n < it; ++n) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int l = 0; l < LD; ++l) { const uint4 v = sh[(n + u * LD + l + (threadIdx.x >> 3)) & 63][(threadIdx.x + u) & 7]; x[l & 3] ^= v.x + v.y, w[l & 3] ^= v.z + v.w; }
#pragma unroll
            for (int i = 0; i < A; ++i) {
                if (OP == 0) a[i] = dp2(x[(i + u) & 3], w[i >> 2 & 3], a[i]);
                if (OP == 1) a[i] = dp4(x[(i + u) & 3], w[i >> 2 & 3], a[i]);
                if (OP == 2) a[i] = __float_as_int(fmaf(__int_as_float(x[(i + u) & 3]), __int_as_float(w[i >> 2 & 3]), __int_as_float(a[i])));
                if (OP == 3) a[i] = __float_as_int((float) a[i]);
            }
        }
    }
    int t = 0; for (int i = 0; i < A; ++i) t ^= a[i];
    if (t == 12345) o[0] = t;
}
int main() {
    int* o; CK(cudaMalloc(&o, 4));
    auto go = [&](const char* n, auto f, int A) {
        double b = 1e30; const int it = 2000;
        for (int i = 0; i < 30; ++i) { CK(cudaDeviceSynchronize()); auto t = std::chrono::steady_clock::now(); f(it); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); b = std::min(b, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count()); }
        std::printf("%-40s %6.2f T instructions/s\n", n, (double) 240 * 128 * it * 4 * A / b * 1e-12);
    };
    go("dp2a", [&](int it) { k<0, 32, 0><<<240, 128>>>(o, it, 3); }, 32);
    go("dp4a", [&](int it) { k<1, 32, 0><<<240, 128>>>(o, it, 3); }, 32);
    go("fma", [&](int it) { k<2, 32, 0><<<240, 128>>>(o, it, 3); }, 32);
    go("int to float", [&](int it) { k<3, 32, 0><<<240, 128>>>(o, it, 3); }, 32);
    go("dp2a, a 16-byte load every 32", [&](int it) { k<0, 32, 1><<<240, 128>>>(o, it, 3); }, 32);
    go("dp2a, every 16", [&](int it) { k<0, 32, 2><<<240, 128>>>(o, it, 3); }, 32);
    go("dp2a, every 8", [&](int it) { k<0, 32, 4><<<240, 128>>>(o, it, 3); }, 32);
}

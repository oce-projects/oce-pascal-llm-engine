// mb_dp4a.cu: the prompt reader's Q8_0 products with 8-bit activations (dp4a, sm_61 and later) beside its f32 ones, on one card, no
// model file: 1. the plain rate of dp4a against fma, 2. a dense product (M rows x 2048 columns, T tokens) both ways, the time to make
// the 8-bit activations (a scale a block of 32 values, like the weights' Q8_0) and how far the sums are from the f32 ones.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DQ4E_TITAN -DQ4E_ARCH=61 -I../src -o mb_dp4a mb_dp4a.cu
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

template <bool INT>
__global__ void k_rate(int* out, int n, int s) {
    int a0 = threadIdx.x + s, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    float f0 = a0, f1 = a1, f2 = a2, f3 = a3;
    const float m = 1e-3f * s;
    for (int i = 0; i < n; ++i) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (INT) a0 = __dp4a(a1, s, a0), a1 = __dp4a(a2, s, a1), a2 = __dp4a(a3, s, a2), a3 = __dp4a(a0, s, a3);
            else f0 = fmaf(f1, m, f0), f1 = fmaf(f2, m, f1), f2 = fmaf(f3, m, f2), f3 = fmaf(f0, m, f3);
        }
    }
    out[(blockIdx.x * blockDim.x + threadIdx.x) & 1023] = INT ? a0 + a1 + a2 + a3 : __float_as_int(f0 + f1 + f2 + f3);
}

// x (f16) [T][ldx] -> 8-bit values and a scale a block of 32: a warp a block
__global__ void __launch_bounds__(256) k_x8(const __half* __restrict__ x, int ldx, int8_t* __restrict__ q, float* __restrict__ d) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;   // 8 blocks (256 values) a launch block
    const float v = __half2float(x[(size_t) blockIdx.y * ldx + blk * 32 + lane]);
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
    const float sc = m * (1.f / 127.f);
    q[(size_t) blockIdx.y * ldx + blk * 32 + lane] = (int8_t) (m > 0.f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[(size_t) blockIdx.y * (ldx / 32) + blk] = sc;
}

// Y[t][r] = W[r] . X[t], both 8 bits with a scale a block of 32: NT threads, RG row groups of RL rows x NT / RG token groups of TL. A step
// stages KB blocks of 32 columns as bytes; a lane sums a block's 32 products exactly (8 dp4a from the bits of 1.5 x 2^23: the int
// sum read as a float needs one subtraction and no conversion, a quarter-rate instruction), then scales
template <int NT, int RG, int RL, int TL, int KB, int BPS>
__global__ void __launch_bounds__(NT, BPS) k_gemm8(const int8_t* __restrict__ q, const __half* __restrict__ d, int M, int K, const int8_t* __restrict__ X,
                                                 const float* __restrict__ xd, int ldx, int T, float* __restrict__ Y, int ldy) {
    constexpr int BM = RG * RL, BT = NT / RG * TL, WPT = BM * KB * 2 / NT, XPT = BT * KB * 2 / NT;
    static_assert(BM * KB * 2 % NT == 0 && BT * KB * 2 % NT == 0 && NT >= BM && NT >= BT && KB == 4, "k_gemm8: tile shape");
    __shared__ uint4 sw[BM][2 * KB], sx[BT][2 * KB];
    __shared__ float4 swd[BM], sxd[BT];
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG, r0 = blockIdx.x * BM, t0 = blockIdx.y * BT;
    uint4 wv[WPT], xv[XPT];
    uint2 wd;
    float4 xs;
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + j * NT;
            wv[j] = __ldg((const uint4*) (q + (size_t) min(r0 + u / (2 * KB), M - 1) * K + k0) + u % (2 * KB));
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int u = tid + j * NT;
            xv[j] = __ldg((const uint4*) (X + (size_t) min(t0 + u / (2 * KB), T - 1) * ldx + k0) + u % (2 * KB));
        }
        if (tid < BM) wd = __ldg((const uint2*) (d + (size_t) min(r0 + tid, M - 1) * (K / 32) + k0 / 32));
        if (tid < BT) xs = __ldg((const float4*) (xd + (size_t) min(t0 + tid, T - 1) * (ldx / 32) + k0 / 32));
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += 32 * KB) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) sw[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = wv[j];
#pragma unroll
        for (int j = 0; j < XPT; ++j) sx[(tid + j * NT) / (2 * KB)][(tid + j * NT) % (2 * KB)] = xv[j];
        if (tid < BM) {
            const float2 a = __half22float2(pf::u2h(wd.x)), b = __half22float2(pf::u2h(wd.y));
            swd[tid] = make_float4(a.x, a.y, b.x, b.y);
        }
        if (tid < BT) sxd[tid] = xs;
        if (k0 + 32 * KB < K) fetch(k0 + 32 * KB);
        __syncthreads();
#pragma unroll 1
        for (int st = 0; st < KB; ++st) {
            const int b = ((tid >> 1) + st) & (KB - 1);   // the lanes of a quarter warp read different banks
            int a[TL][RL];
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) a[i][r] = 0x4B400000;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 2 * b + ((tid ^ j) & 1);
                uint4 w[RL], x[TL];
#pragma unroll
                for (int r = 0; r < RL; ++r) w[r] = sw[ni * RL + r][c];
#pragma unroll
                for (int i = 0; i < TL; ++i) x[i] = sx[ti * TL + i][c];
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int r = 0; r < RL; ++r)
                        a[i][r] = __dp4a((int) w[r].w, (int) x[i].w, __dp4a((int) w[r].z, (int) x[i].z, __dp4a((int) w[r].y, (int) x[i].y, __dp4a((int) w[r].x, (int) x[i].x, a[i][r]))));
            }
            float dw[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) dw[r] = ((const float*) &swd[ni * RL + r])[b];
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const float dx = ((const float*) &sxd[ti * TL + i])[b];
#pragma unroll
                for (int r = 0; r < RL; ++r) s[i][r] = fmaf((__int_as_float(a[i][r]) - 12582912.f) * dx, dw[r], s[i][r]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + ti * TL + i;
        if (t >= T) break;
        float* y = Y + (size_t) t * ldy + r0 + ni * RL;
#pragma unroll
        for (int r = 0; r < RL; ++r)
            if (r0 + ni * RL + r < M) y[r] = s[i][r];
    }
}

template <class F> double us(int n, F&& f) {
    for (int i = 0; i < 2; ++i) f();
    CK(cudaDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / n;
}

int main() {
    int sms, mhz;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&mhz, cudaDevAttrClockRate, 0));
    int* out;
    CK(cudaMalloc(&out, 4096));
    const int B = sms * 8, L = 2000;
    const double ops = (double) B * 256 * L * 128;
    const double ti = us(5, [&] { k_rate<true><<<B, 256>>>(out, L, 3); }), tf = us(5, [&] { k_rate<false><<<B, 256>>>(out, L, 3); });
    std::printf("%d SMs, %d MHz top: dp4a %.2f T instructions/s (%.1f T products/s), fma %.2f T/s\n", sms, mhz / 1000, ops / ti / 1e6, 4 * ops / ti / 1e6, ops / tf / 1e6);
    constexpr int K = 2048;
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int M : {6144, 2048, 512})
        for (int T : {4096}) {
            std::vector<int8_t> w((size_t) M * K);
            for (auto& v : w) v = (int8_t) std::max(-127.f, std::min(127.f, 40.f * nd(g)));
            std::vector<__half> dw((size_t) M * K / 32), x((size_t) T * K);
            for (auto& v : dw) v = __float2half_rn(1e-4f + 1e-3f * (float) (g() & 1023) / 1024.f);
            for (auto& v : x) v = __float2half_rn(nd(g));
            int8_t *dq, *dx8; __half *dd, *dx; float *xd, *y0, *y1;
            CK(cudaMalloc(&dq, w.size())); CK(cudaMalloc(&dd, dw.size() * 2)); CK(cudaMalloc(&dx, x.size() * 2)); CK(cudaMalloc(&dx8, x.size()));
            CK(cudaMalloc(&xd, x.size() / 8)); CK(cudaMalloc(&y0, (size_t) T * M * 4)); CK(cudaMalloc(&y1, (size_t) T * M * 4));
            CK(cudaMemcpy(dq, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dd, dw.data(), dw.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
            const pf::Dense8 p{dq, dd, M, K, K, dx, K, T, y0, M, 0, 1.f, 0, nullptr, 0};
            const double gf = 2.0 * M * K * T;
            auto say = [&](const char* n, double t) { std::printf("  %-44s %9.1f us  %6.2f T flop/s\n", n, t, gf / t / 1e6); };
            std::printf("dense %d x %d, %d tokens\n", M, K, T);
            auto cd = [](int a, int b) { return (a + b - 1) / b; };
            say("f32, 64 rows x 64 tokens (the engine's)", us(3, [&] { pf::k_gemm32<pf::Dense8, 128, 8, 8, 4><<<dim3(cd(M, 64), cd(T, 64), 1), 128>>>(p); }));
            say("f32, 128 rows x 32 tokens", us(3, [&] { pf::k_gemm32<pf::Dense8, 128, 16, 8, 4><<<dim3(cd(M, 128), cd(T, 32), 1), 128>>>(p); }));
            say("the activations to 8 bits", us(10, [&] { k_x8<<<dim3(K / 256, T), 256>>>(dx, K, dx8, xd); }));
            auto err = [&] {
                std::vector<float> a((size_t) T * M), b(a.size());
                CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost));
                double n = 0, e = 0;
                for (size_t i = 0; i < a.size(); ++i) n += (double) a[i] * a[i], e += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                std::printf("      difference from f32: %.2e of the size\n", std::sqrt(e / n));
                CK(cudaMemset(y1, 0, a.size() * 4));
            };
#define G8(NT, RG, RL, TL, BPS) \
            { constexpr int BM = RG * RL, BT = NT / RG * TL; char n[96]; std::snprintf(n, sizeof n, "8 bits, %d rows x %d tokens, %d x %d a lane, %d", BM, BT, RL, TL, BPS); \
              say(n, us(3, [&] { k_gemm8<NT, RG, RL, TL, 4, BPS><<<dim3(cd(M, BM), cd(T, BT)), NT>>>(dq, dd, M, K, dx8, xd, K, T, y1, M); })); err(); }
            G8(256, 16, 4, 4, 2)
            G8(256, 16, 8, 4, 2)
            G8(128, 8, 8, 4, 4)
            G8(128, 16, 8, 4, 4)
            G8(128, 8, 8, 8, 2)
            G8(128, 16, 4, 8, 3)
            for (void* v : {(void*) dq, (void*) dd, (void*) dx, (void*) dx8, (void*) xd, (void*) y0, (void*) y1}) CK(cudaFree(v));
        }
    return 0;
}

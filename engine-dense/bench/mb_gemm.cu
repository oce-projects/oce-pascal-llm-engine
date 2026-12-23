// mb_gemm.cu: the prompt reader's product alone: the order in which the card takes its tiles (rows first, or squares of rows by tokens: more of the
// weights and activations found in the second-level cache), tile sizes
#include "../src/dn_kern.cuh"
#include "../src/dn_pf.cuh"
#include <cstdlib>
#include <cstring>
#include <vector>
#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
using namespace dn;
using oss::k_gemm8;
// y [t][r] = W[r] . x[t] for a Q8_0 matrix; EPI 1: added to y; 2: the rows in pairs, y [t][r / 2] = silu(gate) up. Rows stored up to a multiple of 64. Grid (rows / 64, T / 64)
template <int EPI>
struct Mat {
    static constexpr bool MX = false;
    const int8_t* Q;
    const uint16_t* S;
    int K, rows, T;
    const int8_t* xq;
    const float* xd;
    float* y;
    struct Tile { int r0, t0, n; };
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * 64, c.t0 = blockIdx.y * 64, c.n = min(64, T - c.t0);
        return c.r0 < rows;
    }
    __device__ const uint8_t* wq(const Tile& c, int r) const { return (const uint8_t*) (Q + (size_t) (c.r0 + r) * K); }
    __device__ const uint8_t* ws(const Tile& c, int r) const { return (const uint8_t*) (S + (size_t) (c.r0 + r) * (K / 32)); }
    __device__ size_t xrow(const Tile& c, int t) const { return c.t0 + t; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int t, int r, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i)
            if (t + i < c.n)
#pragma unroll
                for (int j = 0; j < RL; j += EPI == 2 ? 2 : 1)
                    if (c.r0 + r + j < rows) {
                        if (EPI == 2) y[(size_t) (c.t0 + t + i) * (rows / 2) + (c.r0 + r + j) / 2] = silu(s[i][j]) * s[i][j + 1];
                        else if (EPI == 1) y[(size_t) (c.t0 + t + i) * rows + c.r0 + r + j] += s[i][j];
                        else y[(size_t) (c.t0 + t + i) * rows + c.r0 + r + j] = s[i][j];
                    }
    }
};
template <int EPI>
struct Sq : Mat<EPI> {   // grid (tokens' tiles of a square, rows' tiles, squares)
    __device__ bool setup(typename Mat<EPI>::Tile& c) const {
        c.r0 = blockIdx.y * 64, c.t0 = (blockIdx.z * gridDim.x + blockIdx.x) * 64, c.n = min(64, this->T - c.t0);
        return c.r0 < this->rows && c.n > 0;
    }
};
template <class F>
float tm(F f, int n = 6) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    f(); CU(cudaEventRecord(a));
    for (int i = 0; i < n; ++i) f();
    CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
    float t; CU(cudaEventElapsedTime(&t, a, b)); CU(cudaGetLastError());
    return t * 1e3f / n;
}
int main() {
    const int K = 5120, R = 17408;
    int8_t *Q, *xq; uint16_t* S; float *xd, *y, *y2;
    CU(cudaMalloc(&Q, (size_t) R * K)); CU(cudaMalloc(&S, (size_t) R * K / 16)); CU(cudaMalloc(&xq, 2048 * K)); CU(cudaMalloc(&xd, 2048 * K / 8)); CU(cudaMalloc(&y, (size_t) 2048 * R * 4)); CU(cudaMalloc(&y2, (size_t) 2048 * R * 4));
    std::vector<uint32_t> r((size_t) R * K / 4); for (auto& v : r) v = rand() * 31u + rand();
    CU(cudaMemcpy(Q, r.data(), (size_t) R * K, cudaMemcpyHostToDevice)); CU(cudaMemcpy(xq, r.data() + 777, 2048 * K, cudaMemcpyHostToDevice));
    std::vector<uint16_t> s((size_t) R * K / 32); for (auto& v : s) v = 0x1400 + rand() % 1024;
    CU(cudaMemcpy(S, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    std::vector<float> d(2048 * K / 32); for (auto& v : d) { v = (rand() % 1000 + 1) * 1e-5f; uint32_t u; memcpy(&u, &v, 4); u = (u + 2) & ~3u; memcpy(&v, &u, 4); }
    CU(cudaMemcpy(xd, d.data(), d.size() * 4, cudaMemcpyHostToDevice));
    for (int T : {512, 1024, 2048})
        for (int rows : {17408, 5120}) {
            const double mac = (double) T * rows * K;
            auto say = [&](const char* n, float t) { printf("T %4d rows %5d %-22s %8.1f us  %5.2f T MAC/s\n", T, rows, n, t, mac / t / 1e6); };
            const Mat<0> m{Q, S, K, rows, T, xq, xd, y};
            say("rows first", tm([&] { k_gemm8<Mat<0>, 128, 3><<<dim3((rows + 63) / 64, (T + 63) / 64), 128>>>(m); }));
            Sq<0> q; (Mat<0>&) q = m; q.y = y2;
            say("k_g8", tm([&] { k_g8<0><<<dim3(4, (rows + 63) / 64, (T + 255) / 256), 128>>>(Q, S, K, rows, T, xq, xd, y2); }));
            for (int w : {4}) { if (rows == R && T == 2048) break;
                char n[32]; sprintf(n, "squares %d", w);
                if (w * 64 <= T) say(n, tm([&] { k_gemm8<Sq<0>, 128, 3><<<dim3(w, (rows + 63) / 64, (T / 64 + w - 1) / w), 128>>>(q); }));
            }
        }
    k_g8<0><<<dim3(4, 80, 8), 128>>>(Q, S, K, 5120, 2048, xq, xd, y2);
    std::vector<float> a((size_t) 2048 * 5120), b(a.size());
    CU(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost)); CU(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
    size_t e = 0; for (size_t i = 0; i < a.size(); ++i) e += a[i] != b[i];
    printf("different numbers: %zu\n", e);
}

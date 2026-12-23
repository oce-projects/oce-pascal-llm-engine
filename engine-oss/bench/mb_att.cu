// mb_att.cu 2.0.0: engine-common's attention with GPT-OSS's shape (8 heads of 64 a group) on random keys: how many ranges, which block shape
#include "../src/oss_kern.cuh"
#include <cstdlib>
#include <functional>
#include <vector>
#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
using namespace oss;
static double tm(int n, const std::function<void()>& f) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    f(); CU(cudaEventRecord(a));
    for (int i = 0; i < n; ++i) f();
    CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
    float t; CU(cudaEventElapsedTime(&t, a, b)); CU(cudaGetLastError());
    return t * 1e3 / n;
}
constexpr int CAP = 65536;
static __half *K, *V; static float *q, *o, *sink; static Seg* sg;
template <int QW, int NQ, int NR>
static void line(int T, int k1, int gc) {
    printf("  %dx%dx%d:", QW, NQ, NR);
    for (int bl : {30, 60, 75, 90, 105, 120, 150, 180, 240, 300, 360}) {
        const int NG = (T * HPG + QW * NQ - 1) / (QW * NQ), most = std::max(1, bl * NR / (NG * gc)), tiles = (k1 + ATILE - 1) / ATILE, L = (tiles + most - 1) / most, ns = (tiles + L - 1) / L;
        printf(" %.1f", tm(20, [&] {
            k_att<HD, HPG, QW, NQ, NR><<<dim3((ns + NR - 1) / NR, NG, gc), 64 * NQ * NR>>>(q, gc, K, V, CAP, k1, 0, L, k1 - T, T, ns, sg);
            k_att_out<HD, HPG><<<dim3(gc * HPG, T), HD>>>(sg, ns, QW * NQ * NG, gc, sink, nullptr, 0, o);
        }));
    }
}
int main() {
    const size_t N1 = (size_t) KVG * CAP * HD;
    CU(cudaMalloc(&K, N1 * 2)); CU(cudaMalloc(&V, N1 * 2)); CU(cudaMalloc(&q, 8 * KVG * GQ * 4)); CU(cudaMalloc(&o, 8 * KVG * GQ * 4)); CU(cudaMalloc(&sink, 256));
    CU(cudaMalloc(&sg, sizeof(Seg) * 2048 * 128));
    std::vector<__half> h(1 << 22); std::vector<float> f(8 * KVG * GQ);
    for (auto& x : h) x = __float2half((rand() % 2001 - 1000) * 1.5e-3f);
    for (auto& x : f) x = (rand() % 2001 - 1000) * 1.5e-3f;
    for (size_t i = 0; i < N1; i += h.size()) { CU(cudaMemcpy(K + i, h.data(), std::min(h.size(), N1 - i) * 2, cudaMemcpyHostToDevice)); CU(cudaMemcpy(V + i, h.data(), std::min(h.size(), N1 - i) * 2, cudaMemcpyHostToDevice)); }
    CU(cudaMemcpy(q, f.data(), f.size() * 4, cudaMemcpyHostToDevice)); CU(cudaMemcpy(sink, f.data(), 256, cudaMemcpyHostToDevice));
    puts("at most 30, 60, 75, 90, 105, 120, 150, 180, 240, 300, 360 blocks");
    for (int gc : {8, 3})
        for (int k1 : {1000, 4000, 10534, 50000}) {
            printf("-- %d groups, %d keys\nT 1", gc, k1); line<4, 2, 1>(1, k1, gc); line<8, 1, 2>(1, k1, gc); line<8, 1, 1>(1, k1, gc);
            printf("\nT 2"); line<8, 2, 1>(2, k1, gc); line<8, 1, 2>(2, k1, gc); printf("\nT 4"); line<8, 2, 1>(4, k1, gc); line<8, 1, 2>(4, k1, gc); printf("\nT 5"); line<8, 2, 1>(5, k1, gc); puts("");
        }
}

// mb_group.cu: the grouped expert kernels alone (a window of 8 tokens, 32 picks in 14 groups): mb_group [fc]
#include "../src/oss_kern.cuh"
#include <cstdlib>
#include <string>
#include <vector>
using namespace oss;
#define CU(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class F>
double tm(const char* n, double mb, F f) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    f(0);
    CU(cudaEventRecord(a));
    for (int i = 0; i < 50; ++i) f(i);
    CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
    float t; CU(cudaEventElapsedTime(&t, a, b)); CU(cudaGetLastError());
    printf("%-34s %8.1f us  %6.1f MB  %6.1f GB/s\n", n, t * 20, mb, mb / (t * 20) * 1e3);
    return t;
}
int main(int c, char** v) {
    const int fc = c > 1 ? atoi(v[1]) : 2880, NEX = fc > 1500 ? 32 : 96;
    Exp X = exp_shape(fc);
    const size_t eb = X.eb * NEX;
    uint8_t* E; CU(cudaMalloc(&E, eb + 4096)); CU(cudaMemset(E, 0x35, eb));
    for (int e = 0; e < NEX; ++e) { CU(cudaMemset(E + e * X.eb + X.gs, 120, X.dq - X.gs)); CU(cudaMemset(E + e * X.eb + X.ds, 120, X.eb - X.ds)); }
    float *f, *x, *h, *w; CU(cudaMalloc(&f, 64 << 20)); CU(cudaMemset(f, 0, 64 << 20)); X.E = E, X.gb = f;
    CU(cudaMalloc(&x, 1 << 22)); CU(cudaMalloc(&h, 1 << 22)); CU(cudaMalloc(&w, 4096)); CU(cudaMemset(x, 0, 1 << 22)); CU(cudaMemset(h, 0, 1 << 22)); CU(cudaMemset(w, 0, 4096));
    const int sz[14] = {4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1};
    std::vector<Grp> g(32 * 50);
    for (int i = 0; i < 50; ++i) {
        int left[32]; for (int k = 0; k < 32; ++k) left[k] = k;
        int at = 0;
        for (int j = 0; j < 32; ++j) {
            Grp& G = g[i * 32 + j]; G.n = j < 14 ? sz[j] : 0; G.e = (i * 7 + j * 5) % NEX;
            for (int m = 0; m < G.n; ++m) G.kk[m] = (at * 5 + i) % 32, ++at;
        }
    }
    Grp* dg; CU(cudaMalloc(&dg, g.size() * sizeof(Grp))); CU(cudaMemcpy(dg, g.data(), g.size() * sizeof(Grp), cudaMemcpyHostToDevice));
    const double gmb = 14. * 2 * fc * N * 17 / 32 / 1e6;
    for (int j = 0; j < 14; ++j) (void) j;
#define G1(RP, Y) tm("gu_g RP " #RP " columns " #Y, gmb, [&](int i) { k_gu_g<RP><<<dim3((fc + 8 * RP - 1) / (8 * RP), Y), 256>>>(X, dg + 32 * i, 32, x, h); });
    G1(2, 1) G1(2, 8) G1(2, 16) G1(1, 16) G1(4, 16)
#define D1(T, RP) tm("dn_g T " #T " RP " #RP, gmb / 2, [&](int i) { k_dn_g<T, RP><<<N / (8 * RP), 256>>>(X, dg + 32 * i, w, h, x); });
    D1(8, 1) D1(8, 2) D1(8, 4)
}

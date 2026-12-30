// mb_moe.cu: the experts of a layer, time and check against double precision. mb_moe <counts.txt> [n]: a line a layer, tokens an expert (64 numbers).
// -DB8: weights of 8 bits (ocr_moe8.cuh); the check is then against the same weights in 16 bits.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/ocr_moe8.cuh"
using namespace std;
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static float b2f(uint16_t v) { uint32_t u = (uint32_t) v << 16; float f; memcpy(&f, &u, 4); return f; }
int main(int c, char** v) {
    const int E = 64, F = 896, H = 1280, L = 4;   // L different layers, so that the weights come from memory
    vector<vector<int>> C;
    ifstream in(v[1]);
    for (string l; getline(in, l);) { istringstream s(l); vector<int> r; for (int x; s >> x;) r.push_back(x); if (r.size() == 64) C.push_back(r); }
    if (c > 2) C.assign(110, vector<int>(64, atoi(v[2])));   // the same tokens for every expert
    const size_t nu = (size_t) L * E * 2 * F * H, nd = (size_t) L * E * H * F;
    vector<uint16_t> U(nu), D(nd);
    uint32_t s = 1;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s >> 16; };
    for (auto* m : {&U, &D}) for (auto& w : *m) w = (uint16_t) (((rnd() & 1) << 15) | (0x3c00 + (rnd() & 0x17f)));
    uint16_t *dU, *dD;
    CK(cudaMalloc(&dU, nu * 2)); CK(cudaMalloc(&dD, nd * 2));
    CK(cudaMemcpy(dU, U.data(), nu * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dD, D.data(), nd * 2, cudaMemcpyHostToDevice));
    int P = 0; for (int x : C[0]) P += x;
    const int B = max(1, P / 6);
    vector<float> X((size_t) B * H), wt(P); for (auto& a : X) a = ((int) (rnd() & 1023) - 512) / 512.f; for (auto& a : wt) a = (rnd() & 255) / 1024.f;
    vector<int> tok(P); for (auto& a : tok) a = rnd() % B;
    float *x, *dw, *h, *y; int *dt, *off;
    CK(cudaMalloc(&x, X.size() * 4)); CK(cudaMalloc(&dw, P * 4)); CK(cudaMalloc(&h, (size_t) P * F * 4)); CK(cudaMalloc(&y, (size_t) P * H * 4)); CK(cudaMalloc(&dt, P * 4)); CK(cudaMalloc(&off, C.size() * 65 * 4));
    CK(cudaMemcpy(x, X.data(), X.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, wt.data(), P * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dt, tok.data(), P * 4, cudaMemcpyHostToDevice));
    vector<int> O; for (auto& r : C) { int a = 0; for (int i = 0; i < 64; ++i) O.push_back(a), a += r[i]; O.push_back(a); }
    CK(cudaMemcpy(off, O.data(), O.size() * 4, cudaMemcpyHostToDevice));
    const int MJ = 64 + P / 16, JW = 66 + MJ;   // jobs at most; ints a table
    vector<int> JJ(C.size() * JW, 0);
    for (size_t l = 0; l < C.size(); ++l) { int* q = &JJ[l * JW], j = 0; for (int e = 0; e < 64; ++e) { q[1 + e] = j; for (int n = C[l][e]; n > 0; n -= 16) q[66 + j++] = e; } q[65] = q[0] = j; }
    int* dj; CK(cudaMalloc(&dj, JJ.size() * 4)); CK(cudaMemcpy(dj, JJ.data(), JJ.size() * 4, cudaMemcpyHostToDevice));
#ifdef B8
    int8_t *qU, *qD; uint16_t *cU, *cD; float *cx, *ch; short *x16, *h16;
    CK(cudaMalloc(&qU, nu)); CK(cudaMalloc(&qD, nd)); CK(cudaMalloc(&cU, nu / H * 64)); CK(cudaMalloc(&cD, nd / F * 64)); CK(cudaMalloc(&cx, B * 4)); CK(cudaMalloc(&ch, P * 4)); CK(cudaMalloc(&x16, (size_t) B * H * 2)); CK(cudaMalloc(&h16, (size_t) P * F * 2));
    ocr::k_to8<<<(int) (nu / H), 32>>>(dU, H, qU, cU); ocr::k_to8<<<(int) (nd / F), 32>>>(dD, F, qD, cD);
    auto up = [&](int i) { ocr::k_to16<<<B, 128>>>(x, H, B, x16, cx); ocr::k_moe_up8<<<MJ * (F / 32), 256>>>(qU + (size_t) (i % L) * E * 2 * F * H, cU + (size_t) (i % L) * E * 2 * F * 32, H, F, x16, cx, (const ocr::Jobs*) (dj + (size_t) i * JW), off + 65 * i, dt, dw, h); };
    auto dn = [&](int i) { ocr::k_to16<<<P, 128>>>(h, F, P, h16, ch); ocr::k_moe_down8<<<MJ * (H / 64), 256>>>(qD + (size_t) (i % L) * E * H * F, cD + (size_t) (i % L) * E * H * 32, F, H, h16, ch, (const ocr::Jobs*) (dj + (size_t) i * JW), off + 65 * i, y); };
#else
    auto up = [&](int i) { ocr::k_moe_up<<<MJ * (F / 16), 256>>>(dU + (size_t) (i % L) * E * 2 * F * H, H, F, x, (const ocr::Jobs*) (dj + (size_t) i * JW), off + 65 * i, dt, dw, h); };
    auto dn = [&](int i) { ocr::k_moe_down<<<MJ * (H / 32), 256>>>(dD + (size_t) (i % L) * E * H * F, F, H, h, (const ocr::Jobs*) (dj + (size_t) i * JW), off + 65 * i, y); };
#endif
    double tu = 0, td = 0;
    const int N = min<int>(C.size(), 110);
    for (int k = 0; k < 2; ++k) {
        cudaDeviceSynchronize(); double t = now(); for (int i = 0; i < N; ++i) up(i); CK(cudaDeviceSynchronize()); tu = now() - t;
        t = now(); for (int i = 0; i < N; ++i) dn(i); CK(cudaDeviceSynchronize()); td = now() - t;
    }
    const double fl = 2.0 * P * F * H * N;
    printf("pages %d: gate and up %.3f ms a layer (%.2f TFLOP/s), down %.3f ms (%.2f TFLOP/s) | 11 layers %.2f ms\n", B, tu / N * 1e3, 2 * fl / tu / 1e12, td / N * 1e3, fl / td / 1e12, 11 * (tu + td) / N * 1e3);
    // the check: some pairs
    int i = 5; memset(X.data(), 0, 0); up(i); dn(i); CK(cudaDeviceSynchronize());
    vector<float> hh((size_t) P * F), yy((size_t) P * H); CK(cudaMemcpy(hh.data(), h, hh.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(yy.data(), y, yy.size() * 4, cudaMemcpyDeviceToHost));
    double eu = 0, ed = 0, su = 0, sd = 0;
    for (int e = 0; e < E; e += 3)
        for (int p = O[65 * i + e]; p < O[65 * i + e + 1]; ++p) {
            const float* xx = &X[(size_t) tok[p] * H];
            const uint16_t* w = &U[((size_t) (i % L) * E + e) * 2 * F * H];
            for (int r = 0; r < F; r += 5) { double g = 0, u = 0; for (int k = 0; k < H; ++k) g += (double) b2f(w[(size_t) 2 * r * H + k]) * xx[k], u += (double) b2f(w[(size_t) (2 * r + 1) * H + k]) * xx[k]; double z = g / (1 + exp(-g)) * u * wt[p]; eu = max(eu, fabs(z - hh[(size_t) p * F + r])); su = max(su, fabs(z)); }
            const uint16_t* d = &D[((size_t) (i % L) * E + e) * H * F];
            for (int r = 0; r < H; r += 7) { double z = 0; for (int k = 0; k < F; ++k) z += (double) b2f(d[(size_t) r * F + k]) * hh[(size_t) p * F + k]; ed = max(ed, fabs(z - yy[(size_t) p * H + r])); sd = max(sd, fabs(z)); }
        }
    printf("largest error: gate and up %.2e of %.2e, down %.2e of %.2e\n", eu, su, ed, sd);
}

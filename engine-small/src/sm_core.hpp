// sm_core.hpp: what every model of engine-small stands on: the card, the products, the file. A model's own half is ling_model.hpp or qwen_model.hpp
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "../../engine-q4e/src/gguf_min.hpp"
#include "../../engine-q4e/src/q4e_top.cuh"

namespace sm {
using q4e::GgufMin;
using q4e::GTensor;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
static void cu_ok(cudaError_t e, const char* at) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("small: ") + cudaGetErrorString(e) + " at " + at);
}
static void cb_ok(cublasStatus_t e, const char* at) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("small: cuBLAS " + std::to_string((int) e) + " at " + at);
}
#define CU(x) cu_ok((x), #x)
#define CB(x) cb_ok((x), #x)
static int env_i(const char* n, int d) {
    const char* v = std::getenv(n);
    return v && *v ? std::atoi(v) : d;
}
static void par(int n, const std::function<void(int)>& f, int nt = 12) {
    std::atomic<int> i{0};
    std::vector<std::thread> t;
    for (int k = 0; k < std::min(nt, n); ++k) t.emplace_back([&] { for (int j; (j = i++) < n;) f(j); });
    for (auto& x : t) x.join();
}

struct Q8 {
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    int rows = 0, cols = 0;
};
struct Work {   // tokens for the card: of one chat or of several, each chat's one after the other
    std::vector<Tok> K;
    std::vector<Seg> S;
    std::vector<int> I;
    std::vector<int> L;     // how many times each token goes through the layers that loop, in a model that has some
    std::vector<const int*> P;   // and the pages of its chat
    std::vector<AJob> J;    // writing: the keys every token looks at, and which of these jobs are whose
    std::vector<int2> R;
    bool many = false;      // a chat has more than one token here
    std::vector<const std::vector<int>*> pages;   // each segment's chat's pages of keys
    std::vector<const float*> E;   // where the numbers of a picture's tokens are (null: a word); empty when there is no picture
};

struct Pair {   // for the draft layer: token w at pos of a chat, and where the last state of the token before it is
    int chat, pos, w, page;
    const float* from;
    const std::vector<int>* pages;
    bool want;   // the next word, too; else keys and values only
    Tok at;            // its place on the card, and where it turns to
    const float* e;    // a picture's token: its numbers
};
struct Guess {
    int chat = 0, w = 0;
    float p = 0.f;
};

class Core {
public:
    const bool prof = env_i("SM_PROF", 0) != 0, exact = env_i("SM_EXACT", 0) != 0;
    int pool_pages = 0;
    static constexpr bool SEES = false;   // a model with eyes says so (qwen_eye.hpp)
    static constexpr int see_most = 0;
    static constexpr int TB = 8, TOPN = 64;   // the card's lists of a row: 8, each the best 64 of its eighth of the words
    explicit Core(const std::string& path) : g(path) {
        CU(cudaSetDevice(0));
        CU(cudaStreamCreate(&s));
        CB(cublasCreate(&h)), CB(cublasSetStream(h, s));
        CU(cudaMallocHost(&hup, UP)), CU(cudaMallocHost(&htop, (size_t) MAXB * TB * TOPN * 8 + 64));
    }
    // the merged best words of row j of the last products: (value, id), the best first
    std::vector<std::pair<float, int>> best(int j, int k = TOPN) const {
        std::vector<unsigned long long> v(htop + (size_t) j * TB * TOPN, htop + (size_t) (j + 1) * TB * TOPN);
        std::partial_sort(v.begin(), v.begin() + k, v.end(), std::greater<unsigned long long>());
        std::vector<std::pair<float, int>> r;
        for (int i = 0; i < k; ++i) r.push_back({q4e::top_value(v[(size_t) i]), q4e::top_id(v[(size_t) i])});
        return r;
    }

protected:
    static constexpr size_t UP = 8u << 20;
    void open_eyes(const std::string&, int) {}
    std::vector<float> look(const uint8_t*, int, int) { throw std::runtime_error("small: this model has no eyes"); }
    GgufMin g;
    cudaStream_t s = nullptr;
    cublasHandle_t h = nullptr;
    size_t used = 0, hat = 0, en = 0;
    Q8 emb, head;
    float *logit = nullptr;
    int* over = nullptr;
    unsigned long long *top = nullptr, *htop = nullptr;
    char* hup = nullptr;
    __half* pool = nullptr;   // the keys: pages of PG positions, in all the attention layers
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> evn;
    std::map<std::string, std::pair<double, long>> prof_;

    void mark(const char* what) {
        if (!prof) return;
        if (en == ev.size()) {
            ev.emplace_back(), evn.emplace_back();
            CU(cudaEventCreate(&ev[en]));
        }
        evn[en] = what;
        CU(cudaEventRecord(ev[en++], s));
    }
    void marks() {
        for (size_t i = 1; i < en; ++i) {
            if (!*evn[i]) continue;
            float t = 0;
            CU(cudaEventElapsedTime(&t, ev[i - 1], ev[i]));
            auto& a = prof_[evn[i]];
            a.first += t, ++a.second;
        }
        en = 0;
    }
    template <class T>
    T* get(size_t n) {
        void* r = nullptr;
        const size_t b = (n * sizeof(T) + 255) & ~(size_t) 255;
        CU(cudaMalloc(&r, b));
        used += b;
        return (T*) r;
    }
    template <class T>
    void up(T* dst, const T* src, size_t n) {   // small things of a step, by way of memory the card reads itself
        const size_t b = n * sizeof(T);
        if (hat + b > UP) CU(cudaStreamSynchronize(s)), hat = 0;
        memcpy(hup + hat, src, b);
        CU(cudaMemcpyAsync(dst, hup + hat, b, cudaMemcpyHostToDevice, s));
        hat = (hat + b + 255) & ~(size_t) 255;
    }
    __half* at(int l) { return pool + PAGE * pool_pages * l; }
    // ---- products
    template <int T, int EPI = 0>
    void few(const Q8& w, const float* x_, int ldx, float* y_, int ldy, const char* what) {
        constexpr int R = T == 8 ? 2 : 4;   // 8 vectors by 4 rows do not fit in 128 registers
        k_few<T, R, EPI, Plain><<<(w.rows + 8 * R - 1) / (8 * R), 256, 0, s>>>(Plain{w.q, w.s, x_, y_, w.rows, EPI == 2}, w.cols, ldx, ldy);
        mark(what);
    }
    void i8(const float* x_, int K, int T, int8_t* q_, float* d_) {
        dn::k_i8<<<dim3((K + 255) / 256, T), 256, 0, s>>>(x_, K, K, q_, d_);
        mark("r whole numbers");
    }
    template <int EPI = 0>
    void many(const Q8& w, int T, const int8_t* q_, const float* d_, float* y_, const char* what) {
        dn::k_g8<EPI><<<dim3(4, (w.rows + 63) / 64, (T + 255) / 256), 128, 0, s>>>(w.q, w.s, w.cols, w.rows, T, q_, d_, y_);
        mark(what);
    }
    // the best words of n rows of states
    void words(const float* y_, int n) {
        switch (n) {
            case 1: few<1>(head, y_, N, logit, VOCAB, "words"); break;
            case 2: few<2>(head, y_, N, logit, VOCAB, "words"); break;
            case 3: few<3>(head, y_, N, logit, VOCAB, "words"); break;
            case 4: few<4>(head, y_, N, logit, VOCAB, "words"); break;
            case 5: few<5>(head, y_, N, logit, VOCAB, "words"); break;
            case 6: few<6>(head, y_, N, logit, VOCAB, "words"); break;
            case 7: few<7>(head, y_, N, logit, VOCAB, "words"); break;
            default: few<8>(head, y_, N, logit, VOCAB, "words");
        }
        CU(cudaMemsetAsync(over, 0, 4, s));
        q4e::k_top_few<<<dim3(TB, n), 1024, 0, s>>>(logit, VOCAB, 0, nullptr, TOPN, top, over);
        CU(cudaMemcpyAsync(htop, top, (size_t) n * TB * TOPN * 8, cudaMemcpyDeviceToHost, s));
        mark("best words");
    }

    // ---- the file
    float* floats(const std::string& n, size_t want) {
        const GTensor& t = g.t(n);
        if (t.type != q4e::G_F32 || t.nbytes != want * 4) throw std::runtime_error("small: " + n + " is not as expected");
        float* r = get<float>(want);
        CU(cudaMemcpy(r, t.data, want * 4, cudaMemcpyHostToDevice));
        return r;
    }
    // rows of Q8_0 tensors one after the other (or in turn, one of each), experts kept together; stored up to a multiple of 64 rows
    // after: rows that follow, in turn too; only: of one tensor, these rows
    static void block8(const float* x, uint8_t* p) {
        float t = 0;
        for (int i = 0; i < 32; ++i) t = std::max(t, std::fabs(x[i]));
        const float d = t / 127, id = d > 0 ? 1 / d : 0;
        const __half hd = __float2half_rn(d);
        memcpy(p, &hd, 2);
        for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) std::lround(x[i] * id);
    }
    static bool in_k(int t) { return t == q4e::G_Q4_K || t == q4e::G_Q5_K || t == q4e::G_Q6_K; }
    // the scale and the least value of block j (of 8) of 256 weights in Q4_K or Q5_K, 6 bits each
    static void k_scale(const uint8_t* q, int j, int& sc, int& m) {
        if (j < 4) sc = q[j] & 63, m = q[j + 4] & 63;
        else sc = (q[j + 4] & 15) | (q[j - 4] >> 6) << 4, m = q[j + 4] >> 4 | (q[j] >> 6) << 4;
    }
    static float half(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return __half2float(__ushort_as_half(v)); }
    // 256 weights of a K format as floats, as ggml's dequantize_row_* gives them
    static void open_k(int type, const uint8_t* b, float* o) {
        if (type == q4e::G_Q6_K) {
            const float d = half(b + 208);
            for (int i = 0; i < 256; ++i) {   // halves of 128: 4 runs of 32, low 4 bits in turn in two rows of bytes, the high 2 bits in one
                const int n = i >> 7, r = i >> 5 & 3, l = i & 31, lo = b[64 * n + 32 * (r & 1) + l] >> 4 * (r >> 1) & 15, hi = b[128 + 32 * n + l] >> 2 * r & 3;
                o[i] = d * (float) ((const int8_t*) b)[192 + (i >> 4)] * (float) ((lo | hi << 4) - 32);
            }
            return;
        }
        const bool five = type == q4e::G_Q5_K;
        const float d = half(b), least = half(b + 2);
        for (int j = 0; j < 8; ++j) {
            int sc, m;
            k_scale(b + 4, j, sc, m);
            const float a = d * sc, c = least * m;
            for (int l = 0; l < 32; ++l) o[j * 32 + l] = a * (float) ((b[(five ? 48 : 16) + 32 * (j >> 1) + l] >> 4 * (j & 1) & 15) + (five ? (b[16 + l] >> j & 1) << 4 : 0)) - c;
        }
    }
    // row r of a tensor as floats: F32, F16, BF16 or Q8_0
    static void open_row(const GTensor& t, int64_t r, float* o) {
        const size_t n = (size_t) t.ne[0];
        if (t.type == q4e::G_F32) memcpy(o, t.data + (size_t) r * n * 4, n * 4);
        else if (t.type == q4e::G_F16)
            for (size_t i = 0; i < n; ++i) o[i] = half(t.data + ((size_t) r * n + i) * 2);
        else if (t.type == q4e::G_BF16)
            for (size_t i = 0; i < n; ++i) {
                uint16_t v;
                memcpy(&v, t.data + ((size_t) r * n + i) * 2, 2);
                const uint32_t w = (uint32_t) v << 16;
                memcpy(o + i, &w, 4);
            }
        else if (t.type == q4e::G_Q8_0)
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* b = t.data + ((size_t) r * (n / 32) + i / 32) * 34;
                o[i] = half(b) * (float) (int8_t) b[2 + i % 32];
            }
        else throw std::runtime_error("small: " + t.name + " has a format this engine does not read");
    }
    static bool whole(uint32_t t) { return t == q4e::G_F32 || t == q4e::G_F16 || t == q4e::G_BF16; }   // not quantized
    Q8 mat(const std::vector<std::string>& names, bool turn = false, const std::vector<std::string>& after = {}, const std::vector<int>* only = nullptr) {
        struct Src { const GTensor* t; int rows; };
        std::vector<Src> S;
        int rows = 0, cols = 0, first = 0;
        std::vector<std::string> all = names;
        all.insert(all.end(), after.begin(), after.end());
        for (auto& n : all) {
            const GTensor& t = g.t(n);
            if (t.type != q4e::G_Q8_0 && !(whole(t.type) && t.ne[0] % 32 == 0) && !in_k(t.type)) throw std::runtime_error("small: " + n + " is not Q8_0");
            const int r = (int) (t.ne[1] * t.ne[2]);
            if (cols && cols != t.ne[0]) throw std::runtime_error("small: " + n + " has other columns");
            cols = (int) t.ne[0], rows += r, S.push_back({&t, r});
            if (S.size() <= names.size()) first = rows;
        }
        if (only) rows = (int) only->size();
        Q8 m;
        m.rows = rows, m.cols = cols;
        const int nb = cols / 32, full = (rows + 63) / 64 * 64;
        m.q = get<int8_t>((size_t) full * cols), m.s = get<uint16_t>((size_t) full * nb);
        CU(cudaMemset(m.q, 0, (size_t) full * cols)), CU(cudaMemset(m.s, 0, (size_t) full * nb * 2));
        const int STEP = std::max(1, (int) ((32u << 20) / cols));
        if (!hq) CU(cudaMallocHost(&hq, 40u << 20)), CU(cudaMallocHost(&hs, 4u << 20));
        for (int r0 = 0; r0 < rows; r0 += STEP) {
            const int n = std::min(STEP, rows - r0), pc = (n + 255) / 256;
            par(pc, [&](int c) {
                for (int i = c * 256; i < std::min(n, (c + 1) * 256); ++i) {
                    int r = r0 + i;
                    size_t k = 0;
                    if (only) r = (*only)[(size_t) r];
                    else if (turn && r >= first) r -= first, k = names.size() + (size_t) r % after.size(), r /= (int) after.size();
                    else if (turn) k = (size_t) r % names.size(), r /= (int) names.size();
                    else while (r >= S[k].rows) r -= S[k++].rows;
                    const uint8_t* b = S[k].t->data + (size_t) r * nb * 34;
                    std::vector<uint8_t> cut;
                    if (whole(S[k].t->type)) {   // a matrix the file keeps in 16 or 32 bits: cut to Q8_0 as llama-quantize does
                        cut.resize((size_t) nb * 34);
                        std::vector<float> v((size_t) cols);
                        open_row(*S[k].t, r, v.data());
                        for (int j = 0; j < nb; ++j) block8(&v[(size_t) j * 32], &cut[(size_t) j * 34]);
                        b = cut.data();
                    }
                    if (in_k(S[k].t->type)) {   // a matrix in fewer bits whose neighbour in the pair, or whose kernel, wants 8: the same numbers, cut to Q8_0
                        const int sb = S[k].t->type == q4e::G_Q4_K ? 144 : S[k].t->type == q4e::G_Q5_K ? 176 : 210;
                        cut.resize((size_t) nb * 34);
                        float v[256];
                        for (int j = 0; j < nb; ++j) {
                            if (j % 8 == 0) open_k(S[k].t->type, S[k].t->data + ((size_t) r * (nb / 8) + j / 8) * sb, v);
                            block8(v + j % 8 * 32, &cut[(size_t) j * 34]);
                        }
                        b = cut.data();
                    }
                    for (int j = 0; j < nb; ++j, b += 34) memcpy(hs + (size_t) i * nb + j, b, 2), memcpy(hq + (size_t) i * cols + j * 32, b + 2, 32);
                }
            });
            CU(cudaMemcpy(m.q + (size_t) r0 * cols, hq, (size_t) n * cols, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(m.s + (size_t) r0 * nb, hs, (size_t) n * nb * 2, cudaMemcpyHostToDevice));
        }
        return m;
    }
    int8_t* hq = nullptr;
    uint16_t* hs = nullptr;
    float* opened(const std::string& n) {   // a small Q8_0 tensor as floats
        const GTensor& t = g.t(n);
        const size_t m = (size_t) (t.ne[0] * t.ne[1] * t.ne[2]);
        std::vector<float> v(m);
        for (size_t i = 0; i < m; i += 32) {
            const uint8_t* b = t.data + i / 32 * 34;
            uint16_t h16_;
            memcpy(&h16_, b, 2);
            const float sc = __half2float(__ushort_as_half(h16_));
            for (int j = 0; j < 32; ++j) v[i + j] = sc * ((const int8_t*) b)[2 + j];
        }
        float* r = get<float>(m);
        CU(cudaMemcpy(r, v.data(), m * 4, cudaMemcpyHostToDevice));
        return r;
    }
};
}  // namespace sm

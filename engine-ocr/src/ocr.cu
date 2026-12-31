// ocr.cu 0.2.0: Unlimited-OCR-2 on one Tesla P40 (sm_61), from the picture to the words. Pages enter when others end, and advance together, one token a step.
// Weights: the official .safetensors. bits=8 (the default) turns the experts' weights to 8 bits at load, eyebits=8 those of the eyes; the products are in
// whole numbers (ocr_moe8.cuh, ocr_dense8.cuh). bits=16 and eyebits=32: as they are. All the rest in 32-bit floats.
#include <cublas_v2.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

#include "ocr_kern.cuh"
#include "ocr_moe8.cuh"
#include "ocr_dense8.cuh"
#include "ocr_see.cuh"
#include "safet.hpp"
using namespace std;
namespace ocr {
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) throw runtime_error(string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
#define CB(x) do { auto e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw runtime_error(string(#x) + ": cuBLAS error " + to_string((int) e_)); } while (0)
constexpr int EOS = 1, PAGE = 128827, IMAGE = 128815;

// [rows][cols] in 16 bits -> [cols][rows] in 32 bits: what the library multiplies fastest
__global__ void k_turn32(const uint16_t* in, int rows, int cols, float* out) {
    const int r = blockIdx.y * 32 + (threadIdx.x >> 3), c0 = blockIdx.x * 64 + (threadIdx.x & 7) * 8;
    if (r >= rows) return;
    for (int c = c0; c < c0 + 8 && c < cols; ++c) out[(size_t) c * rows + r] = __uint_as_float((uint32_t) in[(size_t) r * cols + c] << 16);
}

// loop, kinds: a page whose last `loop` tokens are at most `kinds` different ones goes round in circles (empty rows of a table that is not there).
// Measured on 200 pages: a page that is really being read has 26 or more in 256, one that turns 12
struct Options {
    int eye_bits = 8; int slots = 144, tiles = 0, chunk = 4608, max_new = 8192, ngram = 35, window = 128, loop = 256, kinds = 16, bits = 8; bool prof = false; };
struct Request {
    int id = 0;
    vector<int> ids;       // the prompt
    vector<float> emb;     // [picture tokens][H], in the place of the IMAGE tokens
    int max_new = 0;
    vector<uint8_t> views; // or the picture itself: w x h tiles of 640 x 640 (if more than one), then the page in 1024 x 1024; RGB
    int w = 1, h = 1;
    int tokens() const { return (w * h > 1 ? 10 * h * (10 * w + 1) : 0) + 273; }
};
struct Page {   // a page being written
    Request rq;
    int slot = 0, pos = 0, tok = 0, page = 0, npg = 1, nb = 0, seen = 0;
    vector<int> pf, out, tiles;
    vector<float> sure;              // how likely each token was, among the best 4
    float* seen_on = nullptr;          // the picture's tokens, on the card until the prompt is read
    unordered_map<int, int> kinds, kinds2;   // the different tokens among the last `loop`, and among the last LONG
    unordered_map<uint64_t, int> met;        // where each run of 16 tokens was last seen
    int lag = 0, run = 0;                    // the page now repeats, token by token, what it wrote `lag` tokens before, and has for `run`
    int why = 0;                     // how it ended: 0 by itself, 1 too long, 2 in circles
    double t0 = 0;
    size_t sent = 0;                 // tokens already given to whoever asked (serve)
};
struct Done { int id; vector<int> out; vector<float> sure; int why; double seconds; size_t sent; };

// a cubic resize of a square table [n][n][C], as the official code does it (torch's bicubic with antialias)
static vector<float> resized(const vector<float>& in, int n, int m, int C) {
    if (n == m) return in;
    const double sc = (double) n / m, fs = max(sc, 1.), sup = 2 * fs;
    auto cub = [](double x) { x = fabs(x); const double a = -0.5; return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0.; };
    vector<vector<pair<int, float>>> w(m);
    for (int i = 0; i < m; ++i) {
        const double c = sc * (i + 0.5);
        const int a = max(0, (int) (c - sup + 0.5)), b = min(n, (int) (c + sup + 0.5));
        double t = 0;
        for (int j = a; j < b; ++j) t += cub((j + 0.5 - c) / fs);
        for (int j = a; j < b; ++j) w[i].push_back({j, (float) (cub((j + 0.5 - c) / fs) / t)});
    }
    vector<float> h((size_t) n * m * C, 0.f), o((size_t) m * m * C, 0.f);
    for (int y = 0; y < n; ++y) for (int x = 0; x < m; ++x) for (auto& k : w[x]) for (int c = 0; c < C; ++c) h[((size_t) y * m + x) * C + c] += k.second * in[((size_t) y * n + k.first) * C + c];
    for (int y = 0; y < m; ++y) for (auto& k : w[y]) for (int x = 0; x < m; ++x) for (int c = 0; c < C; ++c) o[((size_t) y * m + x) * C + c] += k.second * h[((size_t) k.first * m + x) * C + c];
    return o;
}
// The eyes: views of 1024 x 1024 or 640 x 640 -> tokens of 1280 numbers, 256 or 100 a view.
struct Eyes {
    struct Mat { float* f = nullptr; int8_t* q = nullptr; float* sc = nullptr; };   // 32-bit floats, or 8 bits with their scales
    struct Block { float *n1, *b1, *qb, *ob, *n2, *b2, *ub, *db; Mat qkv, out, up, dn; vector<float> rh, rw; map<int, float*> R; } S[12], C[24];
    Mat pe, nk0, nk2, net2, net3, pr;
    float *peb, *l1, *lb1, *l3, *lb3, *cls, *pl, *plb, *prb, *nl, *sep, *xs;
    short* x16;
    int bits = 8;
    vector<float> ps, pc;
    map<int, float*> PS, PC;
    float *x, *y, *r, *q, *k, *v, *a, *m, *sc, *rel, *s2;
    size_t room_n = 0;
    cublasHandle_t cb;
    function<void(const char*)> lap;
    static constexpr int WS = 14, QW = 6, NP = 4;   // the windows' side; queries a warp and pairs of warps a block in the one-pass attention
    int from = 0;   // tokens from which attention is made in one pass

    template <class E> void load(E& en, const Folder& F, uint16_t* tmp) {
        cb = en.cb, lap = [&en](const char* n) { en.lap(n); };
        auto host = [&](const string& n) { const Tensor& t = F[n]; vector<float> f(t.count()); for (size_t i = 0; i < f.size(); ++i) f[i] = bf(((const uint16_t*) t.p)[i]); return f; };
        auto mat = [&](const string& n) {   // a convolution as a matrix, too
            Tensor t = F[n]; int64_t c = 1; for (size_t i = 1; i < t.shape.size(); ++i) c *= t.shape[i]; t.shape = {t.shape[0], c};
            Mat m;
            if (bits == 32) { m.f = en.dense(t, tmp); return m; }
            const int r = t.shape[0];
            CK(cudaMemcpy(tmp, t.p, t.bytes, cudaMemcpyHostToDevice));
            m.q = en.template gpu<int8_t>((size_t) r * c), m.sc = en.template gpu<float>((size_t) r * (c / DRUN));
            k_dense_to8<<<dim3(r, c / DRUN), 128>>>(tmp, c, m.q, m.sc);
            CK(cudaDeviceSynchronize());
            return m;
        };
        const string s = "model.sam_model.", c = "model.vision_model.";
        pe = mat(s + "patch_embed.proj.weight"), peb = en.vec(F[s + "patch_embed.proj.bias"]), ps = host(s + "pos_embed");
        for (int l = 0; l < 12; ++l) {
            const string p = s + "blocks." + to_string(l) + ".";
            Block& B = S[l];
            B.n1 = en.vec(F[p + "norm1.weight"]), B.b1 = en.vec(F[p + "norm1.bias"]), B.n2 = en.vec(F[p + "norm2.weight"]), B.b2 = en.vec(F[p + "norm2.bias"]);
            B.qkv = mat(p + "attn.qkv.weight"), B.qb = en.vec(F[p + "attn.qkv.bias"]), B.out = mat(p + "attn.proj.weight"), B.ob = en.vec(F[p + "attn.proj.bias"]);
            B.up = mat(p + "mlp.lin1.weight"), B.ub = en.vec(F[p + "mlp.lin1.bias"]), B.dn = mat(p + "mlp.lin2.weight"), B.db = en.vec(F[p + "mlp.lin2.bias"]);
            B.rh = host(p + "attn.rel_pos_h"), B.rw = host(p + "attn.rel_pos_w");
        }
        nk0 = mat(s + "neck.0.weight"), l1 = en.vec(F[s + "neck.1.weight"]), lb1 = en.vec(F[s + "neck.1.bias"]), nk2 = mat(s + "neck.2.weight"), l3 = en.vec(F[s + "neck.3.weight"]), lb3 = en.vec(F[s + "neck.3.bias"]);
        net2 = mat(s + "net_2.weight"), net3 = mat(s + "net_3.weight");
        cls = en.vec(F[c + "embeddings.class_embedding"]), pc = host(c + "embeddings.position_embedding.weight"), pl = en.vec(F[c + "pre_layrnorm.weight"]), plb = en.vec(F[c + "pre_layrnorm.bias"]);
        for (int l = 0; l < 24; ++l) {
            const string p = c + "transformer.layers." + to_string(l) + ".";
            Block& B = C[l];
            B.n1 = en.vec(F[p + "layer_norm1.weight"]), B.b1 = en.vec(F[p + "layer_norm1.bias"]), B.n2 = en.vec(F[p + "layer_norm2.weight"]), B.b2 = en.vec(F[p + "layer_norm2.bias"]);
            B.qkv = mat(p + "self_attn.qkv_proj.weight"), B.qb = en.vec(F[p + "self_attn.qkv_proj.bias"]), B.out = mat(p + "self_attn.out_proj.weight"), B.ob = en.vec(F[p + "self_attn.out_proj.bias"]);
            B.up = mat(p + "mlp.fc1.weight"), B.ub = en.vec(F[p + "mlp.fc1.bias"]), B.dn = mat(p + "mlp.fc2.weight"), B.db = en.vec(F[p + "mlp.fc2.bias"]);
        }
        pr = mat("model.projector.layers.weight"), prb = en.vec(F["model.projector.layers.bias"]), nl = en.vec(F["model.image_newline"]), sep = en.vec(F["model.view_seperator"]);
        const size_t N = 4900;   // the windows of one large view, with their edges
        x = en.template gpu<float>(N * 768), y = en.template gpu<float>(N * 2304), r = en.template gpu<float>(N * 2304), q = en.template gpu<float>(N * 768), k = en.template gpu<float>(N * 768), v = en.template gpu<float>(N * 768);
        a = en.template gpu<float>(N * 768), m = en.template gpu<float>((size_t) 4096 * 3072), sc = en.template gpu<float>((size_t) 4 * 4096 * 4096), rel = en.template gpu<float>((size_t) 12 * 4096 * 128), s2 = en.template gpu<float>((size_t) 512 * 1024);
        if (bits != 32) x16 = en.template gpu<short>((size_t) 4096 * 3072), xs = en.template gpu<float>(N + DX);
    }
    float* up(const vector<float>& f) { float* p; CK(cudaMalloc(&p, f.size() * 4)); CK(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice)); return p; }
    float* distances(Block& B, int ws) {   // [rows, columns][2 ws - 1][64]
        float*& p = B.R[ws];
        if (p) return p;
        vector<float> o;
        for (auto* t : {&B.rh, &B.rw}) {
            const int n = t->size() / AH, w = 2 * ws - 1;
            for (int i = 0; i < w; ++i) {
                const double c = min(max((i + 0.5) * n / w - 0.5, 0.), n - 1.); const int j = (int) c, e = min(j + 1, n - 1); const float f = (float) (c - j);
                for (int d = 0; d < AH; ++d) o.push_back((*t)[(size_t) j * AH + d] * (1 - f) + (*t)[(size_t) e * AH + d] * f);
            }
        }
        return p = up(o);
    }
    void mul(const Mat& M, int rows, int cols, int n, const float* X, float* Y, bool ready = false) {   // ready: the vectors are in x16
        if (M.q) {
            if (!ready) k_dense_to16<0><<<n, 128>>>(X, nullptr, cols, x16, xs);
            k_dense8<<<dim3(rows / DB, (n + DX - 1) / DX), 32 * DNW>>>(M.q, M.sc, x16, xs, cols, n, Y);
            return;
        }
        const float one = 1.f, zero = 0.f;
        CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, rows, n, cols, &one, M.f, rows, X, cols, &zero, Y, rows));
    }
    template <int Q> void forward(Block& B, int D, int F, int n) {   // a layer's last part, from y to a
        mul(B.up, F, D, n, y, m);
        if (B.dn.q) k_dense_to16<Q + 1><<<n, 128>>>(m, B.ub, F, x16, xs); else k_gelu<Q><<<dim3(F / 256, n), 256>>>(m, B.ub, F);
        mul(B.dn, D, F, n, m, a, true);
    }
    // a layer's attention, from y [V N][D] to a [V N][D]. g: a view's side in tokens (0: no windows), ws: a window's
    void attend(Block& B, int V, int N, int D, int g, int ws) {
        const int nh = D / AH, nw = g ? (g + ws - 1) / ws * ((g + ws - 1) / ws) : 1, T = g ? ws * ws : N, W = V * nw;
        const float one = 1.f, zero = 0.f, inv = 0.125f;
        mul(B.qkv, 3 * D, D, V * N, y, r);
        lap("eyes: query, key, value");
        const bool one_pass = T >= from;
        if (one_pass) k_heads16<<<dim3((T + 127) & ~127, W), D / 4>>>(r, B.qb, N, g, ws, nw, T, nh, q, (uint16_t*) k, (uint16_t*) v);
        else k_heads<<<dim3(T, W), D / 4>>>(r, B.qb, N, g, ws, nw, T, nh, q, k, v);
        lap("eyes: heads apart");
        float* R = nullptr;
        if (g) { R = distances(B, ws); k_rel<0><<<dim3(ws, W * nh), 256>>>(q, R, ws, rel); k_rel<1><<<dim3(ws, W * nh), 256>>>(q, R + (2 * ws - 1) * AH, ws, rel); lap("eyes: distances"); }
        if (one_pass) k_see_att<QW, NP><<<dim3((T + QW * NP - 1) / (QW * NP), W * nh), 64 * NP>>>(q, (const uint16_t*) k, (const uint16_t*) v, T, R ? rel : nullptr, ws, a);
        else {
        const size_t t2 = (size_t) T * T, th = (size_t) T * AH;
        const int most = max<int>(1, min<size_t>(W * nh, (size_t) 4 * 4096 * 4096 / t2));
        for (int i = 0; i < W * nh; i += most) {
            const int n = min(most, W * nh - i);
            CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, AH, &inv, k + i * th, AH, th, q + i * th, AH, th, &zero, sc, T, t2, n));
            k_see_soft<<<dim3(T, n), 128>>>(sc, T, R ? rel + (size_t) i * T * 2 * ws : nullptr, ws);
            CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, AH, T, T, &one, v + i * th, AH, th, sc, T, t2, &zero, a + i * th, AH, th, n));
        }
        }
        lap(T > 1000 ? "eyes: attention, whole view" : "eyes: attention, windows");
        k_unheads<<<dim3(T, W), D / 4>>>(a, N, g, ws, nw, T, nh, r);
        mul(B.out, D, D, V * N, r, a);
        lap("eyes: attention, out");
    }
    // V views of side x side pixels -> f [V n][1280] without the projector's bias
    void see(const uint8_t* im, int V, int side, float* f) {
        const int g = side / 16, N = g * g, n = N / 16, M = V * N;
        if (!PS.count(g)) PS[g] = up(resized(ps, 64, g, 768));
        if (!PC.count(g)) {
            vector<float> t(pc.begin() + 1024, pc.end()), p(pc.begin(), pc.begin() + 1024); t = resized(t, 16, g / 4, 1024); p.insert(p.end(), t.begin(), t.end()); PC[g] = up(p);
        }
        k_patches<<<M, 256>>>(im, side, r);
        mul(pe, 768, 768, M, r, a);
        for (int j = 0; j < V; ++j) CK(cudaMemcpyAsync(x + (size_t) j * N * 768, PS[g], (size_t) N * 768 * 4, cudaMemcpyDeviceToDevice, 0));
        const float *add = a, *bias = peb;
        for (int l = 0; l < 12; ++l) {
            Block& B = S[l];
            const bool whole = l % 3 == 2;
            k_add_ln<<<M, 128>>>(x, add, bias, 768, 1e-6f, B.n1, B.b1, y);
            attend(B, V, N, 768, g, whole ? g : WS);
            k_add_ln<<<M, 128>>>(x, a, B.ob, 768, 1e-6f, B.n2, B.b2, y);
            forward<0>(B, 768, 3072, M);
            lap("eyes: feed-forward");
            add = a, bias = B.db;
        }
        k_add_ln<<<M, 128>>>(x, add, bias, 768, 1e-6f, nullptr, nullptr, nullptr);
        mul(nk0, 256, 768, M, x, y); k_add_ln<<<M, 128>>>(y, nullptr, nullptr, 256, 1e-6f, l1, lb1, a);
        k_near<<<dim3(M, 4), 64>>>(a, g, 256, 1, r); mul(nk2, 256, 2304, M, r, y); k_add_ln<<<M, 128>>>(y, nullptr, nullptr, 256, 1e-6f, l3, lb3, a);
        k_near<<<dim3(M / 4, 4), 64>>>(a, g, 256, 2, r); mul(net2, 512, 2304, M / 4, r, a);
        k_near<<<dim3(M / 16, 8), 64>>>(a, g / 2, 512, 2, r); mul(net3, 1024, 4608, M / 16, r, s2);
        lap("eyes: neck");
        const int K = V * (n + 1);
        k_clip_in<<<dim3(n + 1, V), 256>>>(s2, cls, PC[g], n, y);
        k_add_ln<<<K, 128>>>(y, nullptr, nullptr, 1024, 1e-5f, pl, plb, x);
        add = bias = nullptr;
        for (int l = 0; l < 24; ++l) {
            Block& B = C[l];
            k_add_ln<<<K, 128>>>(x, add, bias, 1024, 1e-5f, B.n1, B.b1, y);
            attend(B, V, n + 1, 1024, 0, 0);
            k_add_ln<<<K, 128>>>(x, a, B.ob, 1024, 1e-5f, B.n2, B.b2, y);
            forward<1>(B, 1024, 4096, K);
            lap("eyes: feed-forward 2");
            add = a, bias = B.db;
        }
        k_add_ln<<<K, 128>>>(x, add, bias, 1024, 1e-5f, nullptr, nullptr, nullptr);
        k_both<<<dim3(n, V), 256>>>(x, s2, n, r);
        mul(pr, H, 2048, V * n, r, f);
    }
};

struct Engine {
    Options o;
    cublasHandle_t cb = nullptr;
    Eyes eyes;
    struct Layer { float *qkv, *out, *n1, *n2, *nq, *nk, *hc, *gate, *up, *down; uint16_t *eu, *ed; int8_t *qu, *qd; uint16_t *su, *sd; uint16_t *K, *V; float *kbar, *ikb; } L[NL];
    uint16_t* emb;
    float *head, *nw, *itok, scale[NL], floor_[NL];
    // work
    float *x, *hn, *r, *a, *ao, *sh, *shh, *sho, *lg, *share, *wt, *h, *y, *gl, *q, *k, *v, *iq, *ik, *bt, *sc;
    short *x16, *h16;
    float *xsc, *hsc;
    int *cnt, *off, *tok, *where, *tiles;
    int2* own;
    Jobs* jobs;
    Tok *tk, *htk;
    Pick* pk;
    Best *best, *hbest;
    size_t score_room = 0;
    vector<int> free_slots, free_tiles;
    vector<unique_ptr<Page>> act;
    deque<Request> wait;
    vector<Done> done;
    map<string, double> T;
    double mark = 0;
    long steps = 0, written = 0, read = 0;

    template <class A> A* gpu(size_t n) { A* p; CK(cudaMalloc(&p, n * sizeof(A))); return p; }
    void lap(const char* n) { if (!o.prof) return; CK(cudaDeviceSynchronize()); const double t = now(); T[n] += t - mark; mark = t; }

    float* dense(const Tensor& t, uint16_t* tmp) {
        const int rows = t.shape[0], cols = t.shape[1];
        float* p = gpu<float>((size_t) rows * cols);
        dense_into(t, tmp, p);
        return p;
    }
    void dense_into(const Tensor& t, uint16_t* tmp, float* p) {
        const int rows = t.shape[0], cols = t.shape[1];
        CK(cudaMemcpy(tmp, t.p, t.bytes, cudaMemcpyHostToDevice));
        k_turn32<<<dim3((cols + 63) / 64, (rows + 31) / 32), 256>>>(tmp, rows, cols, p);
        CK(cudaDeviceSynchronize());
    }
    // several matrices one under the other: [cols][sum of rows]
    float* dense(const vector<const Tensor*>& ts, uint16_t* tmp) {
        const int cols = ts[0]->shape[1];
        size_t rows = 0, bytes = 0;
        for (auto* t : ts) rows += t->shape[0], bytes += t->bytes;
        vector<uint8_t> b(bytes);
        size_t at = 0;
        for (auto* t : ts) memcpy(&b[at], t->p, t->bytes), at += t->bytes;
        Tensor j; j.p = b.data(), j.bytes = bytes, j.shape = {(int64_t) rows, cols};
        return dense(j, tmp);
    }
    float* vec(const Tensor& t, float plus = 0.f) {
        vector<float> f(t.count());
        for (size_t i = 0; i < f.size(); ++i) f[i] = bf(((const uint16_t*) t.p)[i]) + plus;
        float* p = gpu<float>(f.size());
        CK(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
        return p;
    }

    Engine(const string& dir, const Options& op) : o(op) {
        const double t0 = now();
        Folder F(dir);
        CB(cublasCreate(&cb));
        uint16_t* tmp = gpu<uint16_t>((size_t) NV * H);
        for (auto n : {"model.embed_tokens.weight", "lm_head.weight"})
            if (F[n].shape != vector<int64_t>{NV, H}) throw runtime_error(string(n) + ": not the shape of Unlimited-OCR-2");
        emb = gpu<uint16_t>((size_t) NV * H);
        CK(cudaMemcpy(emb, F["model.embed_tokens.weight"].p, (size_t) NV * H * 2, cudaMemcpyHostToDevice));
        head = dense(F["lm_head.weight"], tmp), nw = vec(F["model.norm.weight"]);
        vector<float> it(63);
        for (int i = 0; i < 63; ++i) it[i] = 1.f / powf(10000.f, (float) i / 63.f);
        itok = gpu<float>(63); CK(cudaMemcpy(itok, it.data(), 63 * 4, cudaMemcpyHostToDevice));
        const size_t nu = (size_t) NE * 2 * FE * H, nd = (size_t) NE * H * FE;
        uint16_t* pin; CK(cudaMallocHost(&pin, (nu + nd) * 2));
        uint16_t *gu = nullptr, *gd = nullptr;   // 16-bit experts of a layer on their way to 8
        if (o.bits == 8) gu = gpu<uint16_t>(nu), gd = gpu<uint16_t>(nd);
        if (!o.tiles) o.tiles = o.slots * 13;
        for (int l = 0; l < NL; ++l) {
            const string p = "model.layers." + to_string(l) + ".", s = p + "self_attn.", d = s + "dash_router.";
            Layer& Y = L[l];
            Y.qkv = dense({&F[s + "q_proj.weight"], &F[s + "k_proj.weight"], &F[s + "v_proj.weight"], &F[d + "q_proj.weight"], &F[d + "k_proj.weight"]}, tmp);
            Y.out = dense(F[s + "o_proj.weight"], tmp);
            Y.n1 = vec(F[p + "input_layernorm.weight"]), Y.n2 = vec(F[p + "post_attention_layernorm.weight"]);
            Y.nq = vec(F[d + "q_norm.weight"], 1.f), Y.nk = vec(F[d + "k_norm.weight"], 1.f), Y.hc = vec(F[d + "head_cls"]);
            const string m = p + "mlp." + (l ? "shared_experts." : "");
            Y.up = dense({&F[m + "gate_proj.weight"], &F[m + "up_proj.weight"]}, tmp), Y.down = dense(F[m + "down_proj.weight"], tmp);
            Y.eu = Y.ed = nullptr, Y.gate = nullptr, Y.qu = Y.qd = nullptr;
            if (l) {
                Y.gate = dense(F[p + "mlp.gate.weight"], tmp);
                if (o.bits == 8) Y.eu = gu, Y.ed = gd; else Y.eu = gpu<uint16_t>(nu), Y.ed = gpu<uint16_t>(nd);
                vector<thread> th;
                for (int w = 0; w < 8; ++w)
                    th.emplace_back([&, w] {
                        for (int e = w; e < NE; e += 8) {
                            const string q = p + "mlp.experts." + to_string(e) + ".";
                            const uint8_t *g = F[q + "gate_proj.weight"].p, *u = F[q + "up_proj.weight"].p;
                            uint16_t* to = pin + (size_t) e * 2 * FE * H;
                            for (int i = 0; i < FE; ++i) memcpy(to + (size_t) 2 * i * H, g + (size_t) i * H * 2, H * 2), memcpy(to + (size_t) (2 * i + 1) * H, u + (size_t) i * H * 2, H * 2);
                            memcpy(pin + nu + (size_t) e * H * FE, F[q + "down_proj.weight"].p, (size_t) H * FE * 2);
                        }
                    });
                for (auto& t : th) t.join();
                CK(cudaMemcpy(Y.eu, pin, nu * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Y.ed, pin + nu, nd * 2, cudaMemcpyHostToDevice));
                if (o.bits == 8) {
                    const int ru = NE * 2 * FE, rd = NE * H;
                    Y.qu = gpu<int8_t>(nu), Y.qd = gpu<int8_t>(nd), Y.su = gpu<uint16_t>((size_t) ru * 32), Y.sd = gpu<uint16_t>((size_t) rd * 32);
                    k_to8<<<ru, 32>>>(gu, H, Y.qu, Y.su); k_to8<<<rd, 32>>>(gd, FE, Y.qd, Y.sd);
                    CK(cudaDeviceSynchronize());
                }
            }
            Y.K = gpu<uint16_t>(o.tiles * KT), Y.V = gpu<uint16_t>(o.tiles * KT);
            Y.kbar = gpu<float>((size_t) o.slots * MAXB * HD), Y.ikb = gpu<float>((size_t) o.slots * BL * HD);
            scale[l] = 128.f / sqrtf(128.f), floor_[l] = 1e-4f;
        }
        eyes.bits = o.eye_bits, eyes.load(*this, F, tmp);
        CK(cudaFreeHost(pin)); CK(cudaFree(tmp));
        if (gu) { CK(cudaFree(gu)); CK(cudaFree(gd)); }
        const size_t N = max(o.chunk, o.slots), P = N * NPICK;
        x = gpu<float>(N * H), hn = gpu<float>(N * H), r = gpu<float>(N * 4096), a = gpu<float>(N * H), ao = gpu<float>(N * H);
        sh = gpu<float>(N * 2 * FD), shh = gpu<float>(N * FD), sho = gpu<float>(N * H), lg = gpu<float>((size_t) o.slots * NV);
        gl = gpu<float>(N * NE), share = gpu<float>(P), wt = gpu<float>(P), h = gpu<float>(P * FE), y = gpu<float>(P * H);
        q = gpu<float>(N * H), k = gpu<float>(N * H), v = gpu<float>(N * H), iq = gpu<float>(N * HD), ik = gpu<float>(N * HD), bt = gpu<float>(N * 64);
        if (o.bits == 8) x16 = gpu<short>(N * H), h16 = gpu<short>(P * FE), xsc = gpu<float>(N), hsc = gpu<float>(P);
        score_room = (size_t) 10 * 2048 * 2048; sc = gpu<float>(score_room);
        cnt = gpu<int>(NE), off = gpu<int>(NE + 1), tok = gpu<int>(P), where = gpu<int>(P), own = gpu<int2>(P), tiles = gpu<int>((size_t) o.slots * TILES);
        jobs = (Jobs*) gpu<int>(66 + NE + P / 16 + 1), tk = gpu<Tok>(N), pk = gpu<Pick>(o.slots), best = gpu<Best>(o.slots);
        CK(cudaMemset(cnt, 0, NE * 4));
        CK(cudaMallocHost(&htk, N * sizeof(Tok))); CK(cudaMallocHost(&hbest, o.slots * sizeof(Best)));
        for (int i = o.slots; i--;) free_slots.push_back(i);
        for (int i = o.tiles; i--;) free_tiles.push_back(i);
        CK(cudaDeviceSynchronize());
        size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
        fprintf(stderr, "ocr: ready in %.1f s, %d slots, %d tiles, %.1f GB of the card free\n", now() - t0, o.slots, o.tiles, fr / 1e9);
    }
    void mul(const float* W, int rows, int cols, int n, const float* X, float* Y) {   // Y [n][rows] = X [n][cols] W
        const float one = 1.f, zero = 0.f;
        CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, rows, n, cols, &one, W, rows, X, cols, &zero, Y, rows));
    }
    // the feed-forward part of layer l, from hn; returns what is still to be added to x (null: added)
    const float* ffn(int l, int n) {
        const Layer& Y = L[l];
        const int F = l ? FS : FD;
        mul(Y.up, 2 * F, H, n, hn, sh);
        k_glu<<<dim3((F + HD - 1) / HD, n), HD>>>(sh, F, shh);
        mul(Y.down, H, F, n, shh, sho);
        lap(l ? "shared experts" : "dense layer");
        if (!l) return sho;
        const int P = n * NPICK, MJ = NE + P / 16;
        mul(Y.gate, NE, H, n, hn, gl);
        k_pick<<<n, NE>>>(gl, cnt, own, share);
        k_offsets<<<1, NE>>>(cnt, off, jobs);
        k_place<<<(P + 191) / 192, 192>>>(P, own, share, off, tok, wt, where);
        lap("experts: choice");
        if (o.bits == 8) {
            k_to16<<<n, 128>>>(hn, H, n, x16, xsc);
            k_moe_up8<<<MJ * (FE / 32), 256>>>(Y.qu, Y.su, H, FE, x16, xsc, jobs, off, tok, wt, h);
            lap("experts: gate and up");
            k_to16<<<P, 128>>>(h, FE, P, h16, hsc);
            k_moe_down8<<<MJ * (H / 64), 256>>>(Y.qd, Y.sd, FE, H, h16, hsc, jobs, off, y);
        } else {
            k_moe_up<<<MJ * (FE / 16), 256>>>(Y.eu, H, FE, hn, jobs, off, tok, wt, h);
            lap("experts: gate and up");
            k_moe_down<<<MJ * (H / 32), 256>>>(Y.ed, FE, H, h, jobs, off, y);
        }
        lap("experts: down");
        k_moe_sum<<<n, 160>>>(sho, y, where, x);
        lap("experts: sum");
        return nullptr;
    }
    static int img_end(const Request& q) { int e = -1; for (size_t i = 0; i < q.ids.size(); ++i) if (q.ids[i] == IMAGE) e = i; return e; }

    // a page's picture -> its tokens, on the card
    float* look(const Request& q) {
        const size_t big = (size_t) 1024 * 1024 * 3, small = (size_t) 640 * 640 * 3;
        const int nt = q.w * q.h > 1 ? q.w * q.h : 0, n = nt * 100 + 256;
        if (q.views.size() != nt * small + big) throw runtime_error("a picture of the wrong size");
        if (o.prof) mark = now();
        uint8_t* im = gpu<uint8_t>(q.views.size());
        CK(cudaMemcpy(im, q.views.data(), q.views.size(), cudaMemcpyHostToDevice));
        float *f = gpu<float>((size_t) n * H), *e = gpu<float>((size_t) q.tokens() * H);
        for (int i = 0; i < nt; i += 2) eyes.see(im + i * small, min(2, nt - i), 640, f + (size_t) i * 100 * H);
        eyes.see(im + nt * small, 1, 1024, f + (size_t) nt * 100 * H);
        k_page<<<q.tokens(), 160>>>(f, eyes.prb, q.w, q.h, 10, 16, eyes.nl, eyes.sep, e);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(im)); CK(cudaFree(f));
        lap("eyes: neck");
        return e;
    }
    void prefill(vector<unique_ptr<Page>>& pg) {   // pages with prompts of the same length
        if (o.prof) mark = now();
        const int P = pg.size(), S = pg[0]->rq.ids.size(), N = P * S;
        for (int p = 0; p < P; ++p) {
            Page& g = *pg[p];
            const auto& id = g.rq.ids;
            const int last = img_end(g.rq);
            int marks = 0;
            for (int j = 0; j <= last; ++j) marks += id[j] == PAGE;
            g.pf.assign(marks + 1, 0);
            vector<int> run(marks + 2, 0);
            int cum = 0;
            for (int j = 0; j < S; ++j) {
                cum += id[j] == PAGE;
                const int b = max(0, j <= last ? cum : cum - marks);
                if (j <= last) ++g.pf[b];
                htk[p * S + j] = Tok{g.slot, id[j], j, run[b]++, b, g.nb};
                g.page = b, g.tok = run[b] - 1;
            }
            g.npg = marks + 1, g.pos = S - 1;
            vector<int> t(TILES, 0);
            for (int i = 0; i < g.nb; ++i) t[i] = g.tiles[i];
            for (int i = 0; i < RING; ++i) t[MAXB + i] = g.tiles[g.nb + i];
            CK(cudaMemcpy(tiles + (size_t) g.slot * TILES, t.data(), TILES * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(tk, htk, N * sizeof(Tok), cudaMemcpyHostToDevice));
        k_embed<<<N, 160>>>(emb, tk, x);
        for (int p = 0; p < P; ++p) {
            const auto& id = pg[p]->rq.ids;
            size_t at = 0;
            for (int j = 0; j < S;) {
                if (id[j] != IMAGE) { ++j; continue; }
                int e = j; while (e < S && id[e] == IMAGE) ++e;
                const Page& g = *pg[p];
                if (at + e - j > (g.seen_on ? (size_t) g.rq.tokens() : g.rq.emb.size() / H)) throw runtime_error("a picture has fewer tokens than its prompt");
                CK(cudaMemcpy(x + ((size_t) p * S + j) * H, (g.seen_on ? g.seen_on : g.rq.emb.data()) + at * H, (size_t) (e - j) * H * 4, g.seen_on ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
                at += e - j, j = e;
            }
        }
        lap("prompt: embeddings");
        const float one = 1.f, zero = 0.f, inv = 1.f / sqrtf(HD);
        const float* add = nullptr;
        for (int l = 0; l < NL; ++l) {
            const Layer& Y = L[l];
            k_add_norm<<<N, 160>>>(x, add, Y.n1, hn);
            mul(Y.qkv, 4096, H, N, hn, r);
            k_pf_pos<<<N, HD>>>(r, tk, S, tiles, itok, Y.nq, Y.nk, Y.K, Y.V, q, k, v, iq, ik);
            k_pf_sum<<<dim3((S + BL - 1) / BL, P), HD>>>(ik, tk, S, Y.hc, Y.kbar, Y.ikb);
            k_pf_route<<<N, 64>>>(iq, tk, S, Y.kbar, scale[l], floor_[l], bt);
            const size_t sk = (size_t) S * HD, ss = (size_t) S * S;
            CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, S, S, HD, &inv, k, HD, sk, q, HD, sk, &zero, sc, S, ss, P * NH));
            k_pf_soft<<<dim3(NH * S, P), HD>>>(sc, S, bt);
            CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, S, S, &one, v, HD, sk, sc, S, ss, &zero, q, HD, sk, P * NH));
            k_pf_join<<<N, HD>>>(q, S, a);
            mul(Y.out, H, H, N, a, ao);
            k_add_norm<<<N, 160>>>(x, ao, Y.n2, hn);
            lap("prompt: attention");
            add = ffn(l, N);
        }
        k_add_norm<<<N, 160>>>(x, add, nw, hn);
        CK(cudaMemcpy2D(a, H * 4, hn + (size_t) (S - 1) * H, (size_t) S * H * 4, H * 4, P, cudaMemcpyDeviceToDevice));
        words(P);
        read += N;
    }
    void words(int n) {
        mul(head, NV, H, n, a, lg);
        k_top<<<n, 256>>>(lg, best);
        CK(cudaMemcpy(hbest, best, n * sizeof(Best), cudaMemcpyDeviceToHost));
        lap("words");
    }
    void step() {   // every active page one token further; htk is filled
        if (o.prof) mark = now();
        const int n = act.size();
        CK(cudaMemcpyAsync(tk, htk, n * sizeof(Tok), cudaMemcpyHostToDevice, 0));
        k_embed<<<n, 160>>>(emb, tk, x);
        const float* add = nullptr;
        for (int l = 0; l < NL; ++l) {
            const Layer& Y = L[l];
            k_add_norm<<<n, 160>>>(x, add, Y.n1, hn);
            mul(Y.qkv, 4096, H, n, hn, r);
            lap("attention: product");
            k_pos<<<n, HD>>>(r, tk, tiles, itok, Y.nq, Y.nk, Y.hc, scale[l], floor_[l], Y.K, Y.V, Y.kbar, Y.ikb, q, pk);
            lap("attention: tiles to read");
            k_att<<<dim3(NH, n), HD>>>(q, tk, tiles, pk, Y.K, Y.V, a);
            lap("attention: reading");
            mul(Y.out, H, H, n, a, ao);
            k_add_norm<<<n, 160>>>(x, ao, Y.n2, hn);
            lap("attention: product");
            add = ffn(l, n);
        }
        k_add_norm<<<n, 160>>>(x, add, nw, a);
        words(n);
        ++steps;
    }
    // Is the page going round in circles? How many tokens to take back, or 0. Three signs, each chosen on 1,101 readings so that none of the 1,024 pages that
    // ended by themselves shows it: 16 different tokens or fewer in the last 256; 35 or fewer in the last 1,024 (a page that counts on and on); more than
    // 1,000 tokens written again, all the same.
    static constexpr int LONG = 1024, LONG_KINDS = 35, AGAIN = 1000, GRAM = 16;
    int circles(Page& g) {
        const auto& s = g.out;
        const int n = s.size(), c = s.back();
        auto few = [&](unordered_map<int, int>& k, int w, int most) {
            ++k[c];
            if (n > w) { auto i = k.find(s[n - 1 - w]); if (!--i->second) k.erase(i); }
            return n >= w && (int) k.size() <= most;
        };
        if (g.lag && c == s[n - 1 - g.lag]) ++g.run; else g.lag = g.run = 0;
        if (n >= GRAM) {
            uint64_t h = 0;
            for (int i = n - GRAM; i < n; ++i) h = (h ^ (uint64_t) s[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
            auto i = g.met.find(h);
            if (!g.lag && i != g.met.end() && equal(s.end() - GRAM, s.end(), s.begin() + i->second - GRAM)) g.lag = n - i->second, g.run = GRAM;
            g.met[h] = n;
        }
        const bool a = few(g.kinds, o.loop, o.kinds), b = few(g.kinds2, LONG, LONG_KINDS);
        return a ? o.loop : b ? LONG : g.run > AGAIN ? g.run : 0;
    }
    // the word a page takes; false: the page has ended
    bool take(Page& g, const Best& b) {
        set<int> ban;
        const auto& s = g.out;
        const int n = s.size(), G = o.ngram;
        if (G > 0 && n >= G)
            for (int i = max(0, n - o.window); i <= n - G; ++i)
                if (equal(s.begin() + i, s.begin() + i + G - 1, s.end() - (G - 1))) ban.insert(s[i + G - 1]);
        int c = b.i[0];
        for (int j = 0; j < 4; ++j)
            if (!ban.count(b.i[j]) && !(b.i[j] == EOS && !g.seen)) { c = b.i[j]; break; }
        if (g.seen > 1 || c == EOS) return false;
        if (n >= g.rq.max_new) return g.why = 1, false;
        g.seen += c == PAGE;
        g.out.push_back(c), ++g.pos, ++written;
        float all = 0.f, own = 0.f;
        for (int j = 0; j < 4; ++j) { const float e = expf(b.v[j] - b.v[0]); all += e; if (b.i[j] == c) own = e; }
        g.sure.push_back(own / all);
        if (o.loop > 0)
            if (const int cut = circles(g)) return g.out.resize(n + 1 - cut), g.sure.resize(n + 1 - cut), g.why = 2, false;
        if (c == PAGE) g.page = min(g.page + 1, g.npg - 1), g.tok = g.pf[g.page];
        else ++g.tok;
        return true;
    }
    void leave(Page& g) {
        done.push_back(Done{g.rq.id, g.out, g.sure, g.why, now() - g.t0, g.sent});
        free_slots.push_back(g.slot);
        for (int t : g.tiles) free_tiles.push_back(t);
    }
    bool fits(const Request& q) const {   // can this page ever be read?
        const size_t n = std::count(q.ids.begin(), q.ids.end(), IMAGE), S = q.ids.size(), have = q.views.empty() ? q.emb.size() / H : q.tokens();
        return n == have && S <= (size_t) o.chunk && NH * S * S <= score_room && img_end(q) / BL + 1 <= MAXB && (size_t) img_end(q) / BL + 1 + RING <= free_tiles.size() + used_tiles();
    }
    size_t used_tiles() const { size_t n = 0; for (auto& g : act) n += g->tiles.size(); return n; }
    void drop(int id) {   // a page nobody wants any more
        for (auto i = wait.begin(); i != wait.end();) if (i->id == id) i = wait.erase(i); else ++i;
        for (size_t i = 0; i < act.size(); ++i) if (act[i]->rq.id == id) { leave(*act[i]); done.pop_back(); act.erase(act.begin() + i); break; }
    }
    void admit() {
        while (!wait.empty() && !free_slots.empty()) {
            if (!act.empty() && free_slots.size() < min<size_t>(wait.size(), 8)) return;   // a few at a time: reading a prompt alone costs more
            const size_t S = wait.front().ids.size();
            vector<unique_ptr<Page>> pg;
            const size_t most = max<size_t>(1, min(o.chunk / S, score_room / (NH * S * S)));
            for (auto i = wait.begin(); i != wait.end() && pg.size() < most && !free_slots.empty();) {
                const int nb = img_end(*i) / BL + 1;
                if (i->ids.size() != S || free_tiles.size() < (size_t) nb + RING) { ++i; continue; }
                auto g = make_unique<Page>();
                g->rq = move(*i), g->nb = nb, g->t0 = now(), g->slot = free_slots.back(), free_slots.pop_back();
                if (g->rq.max_new <= 0) g->rq.max_new = o.max_new;
                for (int t = 0; t < nb + RING; ++t) g->tiles.push_back(free_tiles.back()), free_tiles.pop_back();
                pg.push_back(move(g)), i = wait.erase(i);
            }
            if (pg.empty()) return;
            double t = now();
            for (auto& g : pg) if (!g->rq.views.empty()) g->seen_on = look(g->rq), vector<uint8_t>().swap(g->rq.views);
            T["seeing"] += now() - t, t = now();
            prefill(pg);
            for (auto& g : pg) if (g->seen_on) { CK(cudaFree(g->seen_on)); g->seen_on = nullptr; }
            T["reading prompts"] += now() - t;
            for (size_t p = 0; p < pg.size(); ++p)
                if (take(*pg[p], hbest[p])) act.push_back(move(pg[p])); else leave(*pg[p]);
        }
    }
    bool pump() {   // one step; false when there is nothing to do
        admit();
        if (act.empty()) return !wait.empty();
        const double t = now();
        for (size_t i = 0; i < act.size(); ++i) { const Page& g = *act[i]; htk[i] = Tok{g.slot, g.out.back(), g.pos, g.tok, g.page, g.nb}; }
        step();
        size_t j = 0;
        for (size_t i = 0; i < act.size(); ++i)
            if (take(*act[i], hbest[i])) { if (i != j) act[j] = move(act[i]); ++j; } else leave(*act[i]);
        act.resize(j);
        T["writing"] += now() - t;
        return true;
    }
};
// ocr <model folder> serve [name=value ...]: stays on, takes pages from the standard input at any time and gives their tokens as they are written.
// In: int32 id, S, n, most tokens (0: the option max); then as a page of the pages file. S = 0: page id is no longer wanted. The end of the input: finish and leave.
// Out: int32 id, k, why, total; then k tokens, int32, and k floats, how likely each was. why -1: still writing; 0 ended, 1 too long, 2 in circles, 3 refused;
// total: how many tokens of the page count (a page that turned in circles is cut back). id -1: the engine is ready.
static bool all_of(int fd, void* p, size_t n) {
    for (char* c = (char*) p; n;) { const ssize_t k = read(fd, c, n); if (k <= 0) return false; c += k, n -= k; }
    return true;
}
static void serve(Engine& E) {
    mutex mu; condition_variable cv; deque<Request> in; vector<int> gone; bool end = false;
    const int out = dup(1); dup2(2, 1);   // nothing else may write among the answers
    auto say = [&](int id, const vector<int>& t, const vector<float>& p, size_t from, int why) {
        const size_t a = min(from, t.size()), k = t.size() - a;
        vector<char> b(16 + 8 * k);
        const int h[4] = {id, (int) k, why, (int) t.size()};
        memcpy(b.data(), h, 16);
        if (k) memcpy(b.data() + 16, t.data() + a, 4 * k), memcpy(b.data() + 16 + 4 * k, p.data() + a, 4 * k);
        for (size_t i = 0; i < b.size();) { const ssize_t w = write(out, b.data() + i, b.size() - i); if (w <= 0) throw runtime_error("nobody listens"); i += w; }
    };
    say(-1, {}, {}, 0, 0);
    thread reader([&] {
        int h[4];
        while (all_of(0, h, 16)) {
            Request q; q.id = h[0], q.max_new = h[3];
            if (h[1] > 0) {
                if (h[1] > 1 << 16 || h[2] < -1616) break;
                q.ids.resize(h[1]);
                if (h[2] < 0) q.w = -h[2] / 100, q.h = -h[2] % 100, q.views.resize((q.w * q.h > 1 ? (size_t) q.w * q.h * 640 * 640 * 3 : 0) + (size_t) 1024 * 1024 * 3); else q.emb.resize((size_t) h[2] * H);
                if (!all_of(0, q.ids.data(), h[1] * 4) || !all_of(0, q.emb.data(), q.emb.size() * 4) || !all_of(0, q.views.data(), q.views.size())) break;
            }
            lock_guard<mutex> l(mu);
            if (h[1] > 0) in.push_back(move(q)); else gone.push_back(h[0]);
            cv.notify_one();
        }
        lock_guard<mutex> l(mu);
        end = true, cv.notify_one();
    });
    for (;;) {
        {
            unique_lock<mutex> l(mu);
            if (E.wait.empty() && E.act.empty()) cv.wait(l, [&] { return end || !in.empty(); });
            if (end && in.empty() && E.wait.empty() && E.act.empty()) break;
            for (auto& q : in) if (E.fits(q)) E.wait.push_back(move(q)); else say(q.id, {}, {}, 0, 3);
            in.clear();
            for (int id : gone) E.drop(id);
            gone.clear();
        }
        E.pump();
        for (auto& g : E.act) if (g->out.size() > g->sent) say(g->rq.id, g->out, g->sure, g->sent, -1), g->sent = g->out.size();
        for (auto& d : E.done) say(d.id, d.out, d.sure, d.sent, d.why);
        E.done.clear();
    }
    reader.join();
}
}  // namespace ocr

// ocr <model folder> <pages file> <out file> [name=value ...]: reads pages whose pictures are already tokens (a test of the text model).
// The pages file: int32 count; for each page int32 S, int32 n, int32 ids [S], and the picture: n >= 0, its n tokens, float [n][1280]; n < 0, -(100 w + h), the
// views, bytes [w h][640][640][3] (if w h > 1) and [1024][1024][3]. eyes=FILE: only compares
// the eyes with the tokens of the same pages in FILE.
int main(int c, char** v) {
    using namespace ocr;
    if (c < 3 || (c < 4 && string(v[2]) != "serve")) { fprintf(stderr, "ocr <model folder> <pages file> <out file> | serve [slots= tiles= max= chunk= loop= bits= prof= repeat=]\n"); return 2; }
    try {
        Options o;
        int rep = 1;
        string cmp, sure;
        int from = 0;
        for (int i = string(v[2]) == "serve" ? 3 : 4; i < c; ++i) {
            const string s = v[i], n = s.substr(0, s.find('=')); const int x = atoi(s.c_str() + s.find('=') + 1);
            if (n == "slots") o.slots = x; else if (n == "tiles") o.tiles = x; else if (n == "max") o.max_new = x; else if (n == "prof") o.prof = x; else if (n == "chunk") o.chunk = x; else if (n == "loop") o.loop = x; else if (n == "bits") o.bits = x; else if (n == "sure") sure = s.substr(5); else if (n == "eyebits") o.eye_bits = x; else if (n == "from") from = x; else if (n == "repeat") rep = x; else if (n == "eyes") cmp = s.substr(5); else throw runtime_error("unknown option " + n);
        }
        if (string(v[2]) == "serve") { Engine E(v[1], o); serve(E); return 0; }
        FILE* f = fopen(v[2], "rb"); if (!f) throw runtime_error("no pages file");
        int np; vector<Request> rq;
        auto get = [&](void* p, size_t b) { if (fread(p, 1, b, f) != b) throw runtime_error("the pages file is cut"); };
        get(&np, 4);
        for (int i = 0; i < np; ++i) { int s[2]; get(s, 8); Request q; q.id = i, q.ids.resize(s[0]);
            if (s[1] < 0) q.w = -s[1] / 100, q.h = -s[1] % 100, q.views.resize((q.w * q.h > 1 ? (size_t) q.w * q.h * 640 * 640 * 3 : 0) + (size_t) 1024 * 1024 * 3); else q.emb.resize((size_t) s[1] * H);
            get(q.ids.data(), s[0] * 4); get(q.emb.data(), q.emb.size() * 4); get(q.views.data(), q.views.size()); rq.push_back(q); }
        fclose(f);
        Engine E(v[1], o);
        E.eyes.from = from;
        if (!cmp.empty()) {   // the eyes alone, against the official ones
            FILE* g = fopen(cmp.c_str(), "rb"); if (!g) throw runtime_error("no file " + cmp);
            int m; if (fread(&m, 4, 1, g) != 1 || m != np) throw runtime_error("not the same pages");
            double es = 0, rs = 0, worst = 0;
            for (auto& q : rq) {
                int s[2]; vector<int> ids; vector<float> b;
                if (fread(s, 4, 2, g) != 2) throw runtime_error("cut"); ids.resize(s[0]), b.resize((size_t) s[1] * H);
                if (fread(ids.data(), 4, s[0], g) != (size_t) s[0] || fread(b.data(), 4, b.size(), g) != b.size() || s[1] != q.tokens() || ids != q.ids) throw runtime_error("not the same pages");
                float* f = E.look(q); vector<float> a(b.size()); CK(cudaMemcpy(a.data(), f, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaFree(f));
                for (int t = 0; t < s[1]; ++t) { double e = 0, r = 0; for (int d = 0; d < H; ++d) { const double x = a[(size_t) t * H + d], y = b[(size_t) t * H + d]; e += (x - y) * (x - y), r += y * y; } es += e, rs += r, worst = max(worst, sqrt(e / r)); }
            }
            fclose(g);
            printf("eyes: error %.2e of the tokens' size, the worst token %.2e\n", sqrt(es / rs), worst);
            if (o.prof) for (auto& p : E.T) printf("  %-28s %9.2f ms a page\n", p.first.c_str(), p.second / np * 1e3);
            return 0;
        }
        const double t0 = now();
        for (int k = 0; k < rep; ++k) for (auto q : rq) { q.id += k * np; E.wait.push_back(q); }
        while (E.pump()) {}
        const double t = now() - t0;
        f = fopen(v[3], "wb");
        int n = E.done.size(); fwrite(&n, 4, 1, f);
        for (auto& d : E.done) { if (d.why) fprintf(stderr, "ocr: page %d stopped: %s\n", d.id, d.why == 1 ? "too long" : "going round in circles"); int s[2] = {d.id, (int) d.out.size()}; fwrite(s, 4, 2, f); fwrite(d.out.data(), 4, d.out.size(), f); }
        fclose(f);
        if (!sure.empty()) { f = fopen(sure.c_str(), "wb"); for (auto& d : E.done) { int s[2] = {d.id, (int) d.sure.size()}; fwrite(s, 4, 2, f); fwrite(d.sure.data(), 4, d.sure.size(), f); } fclose(f); }
        if (E.T.count("seeing") && E.T["seeing"] > 0.01) printf("seeing %.2f s = %.3f s a page | ", E.T["seeing"], E.T["seeing"] / n);
        printf("pages %d, tokens written %ld in %ld steps: %.2f s = %.3f s a page | prompts %.2f s (%.0f tok/s), writing %.2f s (%.1f tok/s, %.1f steps/s)\n", n, E.written, E.steps, t, t / n, E.T["reading prompts"],
               E.read / E.T["reading prompts"], E.T["writing"], E.written / E.T["writing"], E.steps / E.T["writing"]);
        if (o.prof) for (auto& p : E.T) printf("  %-28s %9.2f ms a step\n", p.first.c_str(), p.second / E.steps * 1e3);
    } catch (exception& e) { fprintf(stderr, "ocr: %s\n", e.what()); return 1; }
}

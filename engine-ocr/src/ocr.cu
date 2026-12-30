// ocr.cu 0.1.0: Unlimited-OCR-2 on one Tesla P40 (sm_61). Pages enter when others end, and advance together, one token a step.
// Weights: the official .safetensors, 16 bits; every sum in 32 bits.
#include <cublas_v2.h>

#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>

#include "ocr_kern.cuh"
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
struct Options { int slots = 144, tiles = 0, chunk = 4608, max_new = 4096, ngram = 35, window = 128, loop = 256, kinds = 16; bool prof = false; };
struct Request {
    int id = 0;
    vector<int> ids;       // the prompt
    vector<float> emb;     // [picture tokens][H], in the place of the IMAGE tokens
    int max_new = 0;
};
struct Page {   // a page being written
    Request rq;
    int slot = 0, pos = 0, tok = 0, page = 0, npg = 1, nb = 0, seen = 0;
    vector<int> pf, out, tiles;
    unordered_map<int, int> kinds;   // the different tokens among the last `loop`
    int why = 0;                     // how it ended: 0 by itself, 1 too long, 2 in circles
    double t0 = 0;
};
struct Done { int id; vector<int> out; int why; double seconds; };

struct Engine {
    Options o;
    cublasHandle_t cb = nullptr;
    struct Layer { float *qkv, *out, *n1, *n2, *nq, *nk, *hc, *gate, *up, *down; uint16_t *eu, *ed; uint16_t *K, *V; float *kbar, *ikb; } L[NL];
    uint16_t* emb;
    float *head, *nw, *itok, scale[NL], floor_[NL];
    // work
    float *x, *hn, *r, *a, *ao, *sh, *shh, *sho, *lg, *share, *wt, *h, *y, *gl, *q, *k, *v, *iq, *ik, *bt, *sc;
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
            Y.eu = Y.ed = nullptr, Y.gate = nullptr;
            if (l) {
                Y.gate = dense(F[p + "mlp.gate.weight"], tmp), Y.eu = gpu<uint16_t>(nu), Y.ed = gpu<uint16_t>(nd);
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
            }
            Y.K = gpu<uint16_t>(o.tiles * KT), Y.V = gpu<uint16_t>(o.tiles * KT);
            Y.kbar = gpu<float>((size_t) o.slots * MAXB * HD), Y.ikb = gpu<float>((size_t) o.slots * BL * HD);
            scale[l] = 128.f / sqrtf(128.f), floor_[l] = 1e-4f;
        }
        CK(cudaFreeHost(pin)); CK(cudaFree(tmp));
        const size_t N = max(o.chunk, o.slots), P = N * NPICK;
        x = gpu<float>(N * H), hn = gpu<float>(N * H), r = gpu<float>(N * 4096), a = gpu<float>(N * H), ao = gpu<float>(N * H);
        sh = gpu<float>(N * 2 * FD), shh = gpu<float>(N * FD), sho = gpu<float>(N * H), lg = gpu<float>((size_t) o.slots * NV);
        gl = gpu<float>(N * NE), share = gpu<float>(P), wt = gpu<float>(P), h = gpu<float>(P * FE), y = gpu<float>(P * H);
        q = gpu<float>(N * H), k = gpu<float>(N * H), v = gpu<float>(N * H), iq = gpu<float>(N * HD), ik = gpu<float>(N * HD), bt = gpu<float>(N * 64);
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
        k_moe_up<<<MJ * (FE / 16), 256>>>(Y.eu, H, FE, hn, jobs, off, tok, wt, h);
        lap("experts: gate and up");
        k_moe_down<<<MJ * (H / 32), 256>>>(Y.ed, FE, H, h, jobs, off, y);
        lap("experts: down");
        k_moe_sum<<<n, 160>>>(sho, y, where, x);
        lap("experts: sum");
        return nullptr;
    }
    static int img_end(const Request& q) { int e = -1; for (size_t i = 0; i < q.ids.size(); ++i) if (q.ids[i] == IMAGE) e = i; return e; }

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
                if ((at + e - j) * H > pg[p]->rq.emb.size()) throw runtime_error("a picture has fewer tokens than its prompt");
                CK(cudaMemcpy(x + ((size_t) p * S + j) * H, pg[p]->rq.emb.data() + at * H, (size_t) (e - j) * H * 4, cudaMemcpyHostToDevice));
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
        if (o.loop > 0) {
            ++g.kinds[c];
            if (n >= o.loop) { auto i = g.kinds.find(s[n - o.loop]); if (!--i->second) g.kinds.erase(i); }
            if (n + 1 >= o.loop && (int) g.kinds.size() <= o.kinds) return g.out.resize(n + 1 - o.loop), g.why = 2, false;
        }
        if (c == PAGE) g.page = min(g.page + 1, g.npg - 1), g.tok = g.pf[g.page];
        else ++g.tok;
        return true;
    }
    void leave(Page& g) {
        done.push_back(Done{g.rq.id, g.out, g.why, now() - g.t0});
        free_slots.push_back(g.slot);
        for (int t : g.tiles) free_tiles.push_back(t);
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
            const double t = now();
            prefill(pg);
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
}  // namespace ocr

// ocr <model folder> <pages file> <out file> [name=value ...]: reads pages whose pictures are already tokens (a test of the text model).
// The pages file: int32 count; for each page int32 S, int32 picture tokens, int32 ids [S], float [picture tokens][1280].
int main(int c, char** v) {
    using namespace ocr;
    if (c < 4) { fprintf(stderr, "ocr <model folder> <pages file> <out file> [slots= tiles= max= chunk= loop= prof= repeat=]\n"); return 2; }
    try {
        Options o;
        int rep = 1;
        for (int i = 4; i < c; ++i) {
            const string s = v[i], n = s.substr(0, s.find('=')); const int x = atoi(s.c_str() + s.find('=') + 1);
            if (n == "slots") o.slots = x; else if (n == "tiles") o.tiles = x; else if (n == "max") o.max_new = x; else if (n == "prof") o.prof = x; else if (n == "chunk") o.chunk = x; else if (n == "loop") o.loop = x; else if (n == "repeat") rep = x; else throw runtime_error("unknown option " + n);
        }
        FILE* f = fopen(v[2], "rb"); if (!f) throw runtime_error("no pages file");
        int np; vector<Request> rq;
        auto get = [&](void* p, size_t b) { if (fread(p, 1, b, f) != b) throw runtime_error("the pages file is cut"); };
        get(&np, 4);
        for (int i = 0; i < np; ++i) { int s[2]; get(s, 8); Request q; q.id = i, q.ids.resize(s[0]), q.emb.resize((size_t) s[1] * H); get(q.ids.data(), s[0] * 4); get(q.emb.data(), q.emb.size() * 4); rq.push_back(q); }
        fclose(f);
        Engine E(v[1], o);
        const double t0 = now();
        for (int k = 0; k < rep; ++k) for (auto q : rq) { q.id += k * np; E.wait.push_back(q); }
        while (E.pump()) {}
        const double t = now() - t0;
        f = fopen(v[3], "wb");
        int n = E.done.size(); fwrite(&n, 4, 1, f);
        for (auto& d : E.done) { if (d.why) fprintf(stderr, "ocr: page %d stopped: %s\n", d.id, d.why == 1 ? "too long" : "going round in circles"); int s[2] = {d.id, (int) d.out.size()}; fwrite(s, 4, 2, f); fwrite(d.out.data(), 4, d.out.size(), f); }
        fclose(f);
        printf("pages %d, tokens written %ld in %ld steps: %.2f s = %.3f s a page | prompts %.2f s (%.0f tok/s), writing %.2f s (%.1f tok/s, %.1f steps/s)\n", n, E.written, E.steps, t, t / n, E.T["reading prompts"],
               E.read / E.T["reading prompts"], E.T["writing"], E.written / E.T["writing"], E.steps / E.T["writing"]);
        if (o.prof) for (auto& p : E.T) printf("  %-28s %9.2f ms a step\n", p.first.c_str(), p.second / E.steps * 1e3);
    } catch (exception& e) { fprintf(stderr, "ocr: %s\n", e.what()); return 1; }
}

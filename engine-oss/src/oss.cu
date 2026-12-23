// oss.cu: engine-oss 0.2.0 (23 Dec 2026), GPT-OSS 20B and 120B (GGUF architecture gpt-oss, MXFP4 experts, Q8_0 dense weights) on one, two or
// three Pascal cards. Every layer on every card: a card has a share of the attention's 8 key/value groups (with their 8 query heads each), of
// every expert's hidden units and of the output's words; the parts are added card to card (P2P), so all cards hold the same bits. The serving
// protocol is engine-q4e's (q4e_serve.cpp), so the same server runs it.
//   oss --serve --native MODEL.gguf [--max-context N] [--lookup K]        oss --model MODEL.gguf --ids FILE [--greedy N] [--spec K] [--dump FILE]
// OSS_DFLASH=FILE: a DFlash draft model for it (tools/dflash_gguf.py makes the file): it writes the drafts that a window checks together.
// Settings: OSS_CARDS=0,1,2 (after CUDA_VISIBLE_DEVICES), OSS_CHUNK (2048), OSS_KEEP_MIB (a card's memory left free, 300), OSS_CTX, OSS_TIME=1
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#include "gguf_min.hpp"
#include "oss_kern.cuh"
#include "oss_pf.cuh"
#include "q4e_serve.hpp"

namespace oss {
using q4e::GgufMin;
using q4e::GTensor;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
#define CU(x)                                                                                                                     \
    do {                                                                                                                          \
        const cudaError_t e_ = (x);                                                                                               \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("oss: ") + cudaGetErrorString(e_) + " at " #x);                \
    } while (0)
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
};
struct Layer {
    Q8 qkv, out;
    float *bqkv = nullptr, *bout = nullptr, *sink = nullptr, *n1 = nullptr, *n2 = nullptr, *rb = nullptr, *bd = nullptr;
    void* r = nullptr;   // the router, BF16 or f32
    Exp e{};
    __half *K = nullptr, *V = nullptr;
    int cap = 0, mask = 0x7fffffff;   // positions its cache holds; a sliding layer's is a ring (mask = cap - 1)
};
constexpr int NSEG = 128, BLOCKS = 240;   // a window's attention: the most ranges of keys a group, the most blocks

struct Card {
    int dev = 0, c = 0, g0 = 0, gc = 0, u0 = 0, fc = 0, v0 = 0, vc = 0;
    cudaStream_t st = nullptr;
    std::vector<Layer> L;
    Q8 head;
    float* nout = nullptr;
    float2* cs = nullptr;
    // a window's buffers
    float *x = nullptr, *y = nullptr, *ys = nullptr, *qkv = nullptr, *q = nullptr, *o = nullptr, *part = nullptr, *lg = nullptr, *ws = nullptr, *h = nullptr, *logit = nullptr;
    Seg* seg = nullptr;
    int* sel = nullptr;
    unsigned* cnt = nullptr;
    Grp* grp = nullptr;
    Best *btmp = nullptr, *best = nullptr, *d_best = nullptr;   // best: mapped
    unsigned long long* inbox[3] = {};
    Xch X;
    // a chunk's
    float *cx = nullptr, *cy = nullptr, *cqkv = nullptr, *cq = nullptr, *co = nullptr, *cpart = nullptr, *clg = nullptr, *cws = nullptr, *ch = nullptr,
          *cys = nullptr, *cd = nullptr, *chd = nullptr;
    __half *chalf = nullptr, *crecv[3] = {};
    int8_t *ci = nullptr, *chi = nullptr;
    int *csel = nullptr, *ctok = nullptr, *cslot = nullptr;
    ETile* ctile = nullptr;
    cudaEvent_t sent = nullptr, ready = nullptr;
    size_t used = 0;
    // OSS_PROF=1: an event after every launch, the time between them by kind
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> evn;
    size_t en = 0;
    std::map<std::string, std::pair<double, long>> prof;
    void mark(const char* what) {
        if (en == ev.size()) {
            ev.emplace_back(), evn.emplace_back();
            CU(cudaEventCreate(&ev[en]));
        }
        evn[en] = what;
        CU(cudaEventRecord(ev[en++], st));
    }
    void marks() {
        for (size_t i = 1; i < en; ++i) {
            float t = 0;
            CU(cudaEventElapsedTime(&t, ev[i - 1], ev[i]));
            auto& x = prof[evn[i]];
            x.first += t, ++x.second;
        }
        en = 0;
    }
    // small pieces from slabs of 64 MiB (an allocation of its own is rounded up to 2 MiB); dry: only counted
    bool dry = false, p_on = false;   // p_on: OSS_PROF
    char* slab = nullptr;
    size_t left = 0;
    template <class T>
    T* get(size_t n) {
        const size_t b = (n * sizeof(T) + 512 + 255) & ~(size_t) 255, SL = (size_t) 64 << 20;
        used += b;
        if (dry) return nullptr;
        char* p = nullptr;
        if (b >= SL / 4) {
            CU(cudaMalloc(&p, b));
            return (T*) p;
        }
        if (b > left) {
            CU(cudaMalloc(&slab, SL));
            left = SL;
        }
        p = slab, slab += b, left -= b;
        return (T*) p;
    }
};

#include "../../engine-common/src/dflash_host.hpp"

// a thread a card: the windows' launches side by side
class Pool {
public:
    explicit Pool(int n) : n_(n), err_((size_t) n) {
        for (int i = 1; i < n; ++i) t_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_ = true, ++gen_;
        for (auto& t : t_) t.join();
    }
    void run(const std::function<void(int)>& f) {
        f_ = &f, left_ = n_ - 1;
        gen_.fetch_add(1, std::memory_order_release);
        one(0);
        while (left_.load(std::memory_order_acquire) > 0) _mm();
        for (auto& e : err_)
            if (e) {
                std::exception_ptr x = e;
                e = nullptr;
                std::rethrow_exception(x);
            }
    }
private:
    static void _mm() { __builtin_ia32_pause(); }
    void one(int i) {
        try { (*f_)(i); } catch (...) { err_[(size_t) i] = std::current_exception(); }
    }
    void loop(int i) {
        long seen = 0;
        while (true) {
            const auto t0 = Clock::now();
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (ms(t0) > 50.) std::this_thread::sleep_for(std::chrono::microseconds(50)); else _mm();
            }
            ++seen;
            if (stop_) return;
            one(i);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    std::atomic<long> gen_{0};
    std::atomic<int> left_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int)>* f_ = nullptr;
    std::vector<std::exception_ptr> err_;
    std::vector<std::thread> t_;
};

class Engine : public q4e::ServeEngine {
public:
    int NL = 0, NE = 0, NC = 1, ctx = 0, CH = 2048;
    float eps = 1e-5f;
    std::vector<Card> k;
    std::vector<int> toks;
    std::vector<int> eos;

    Engine(const std::string& path, int want_ctx) : g(path) {
        const auto t0 = Clock::now();
        if (g.s("general.architecture") != "gpt-oss") throw std::runtime_error("oss: not a gpt-oss file: " + g.s("general.architecture"));
        NL = (int) g.i("gpt-oss.block_count"), NE = (int) g.i("gpt-oss.expert_count"), eps = (float) g.f("gpt-oss.attention.layer_norm_rms_epsilon");
        auto must = [&](const char* key, int64_t v) {
            if (g.i(std::string("gpt-oss.") + key) != v) throw std::runtime_error(std::string("oss: this engine wants ") + key + " = " + std::to_string(v));
        };
        must("embedding_length", N), must("attention.head_count", KVG * HPG), must("attention.head_count_kv", KVG), must("attention.key_length", HD);
        must("expert_feed_forward_length", FF), must("expert_used_count", TOPK), must("attention.sliding_window", SWA);
        if (NE % 32 || NE > 128) throw std::runtime_error("oss: experts a layer: 32, 64, 96 or 128");
        std::vector<int> cards;
        const char* cv = std::getenv("OSS_CARDS");
        if (cv && *cv) {
            std::stringstream ss(cv);
            for (std::string s; std::getline(ss, s, ',');) cards.push_back(std::stoi(s));
        } else {
            int n = 0;
            CU(cudaGetDeviceCount(&n));
            for (int i = 0; i < std::min(n, 3); ++i) cards.push_back(i);
        }
        NC = (int) cards.size();
        if (NC < 1 || NC > 3) throw std::runtime_error("oss: one, two or three cards");
        CH = std::min(4096, std::max(64, env_i("OSS_CHUNK", 2048))) / 64 * 64;
        if (RING & (RING - 1) || RING < CH + 1024) throw std::runtime_error("oss: OSS_RING must be a power of two above the chunk");
        k.resize((size_t) NC);
        pool = std::make_unique<Pool>(NC);
        for (int c = 0; c < NC; ++c) {
            Card& d = k[(size_t) c];
            d.c = c, d.dev = cards[(size_t) c], d.L.resize((size_t) NL);
            CU(cudaSetDevice(d.dev));
            CU(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&d.sent, cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&d.ready, cudaEventDisableTiming));
            for (int j = 0; j < NC; ++j)
                if (j != c) {
                    const cudaError_t e = cudaDeviceEnablePeerAccess(cards[(size_t) j], 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
                        throw std::runtime_error("oss: cards " + std::to_string(d.dev) + " and " + std::to_string(cards[(size_t) j]) + " do not reach each other's memory (P2P)");
                }
        }
        if (const char* v = std::getenv("OSS_DFLASH")) dfl = std::make_unique<Draft>(v, *this, NC);
        shares(want_ctx);
        load();
        buffers();
        if (dfl) dfl->load(), dfl->buffers(CH);
        context(want_ctx);
        const int64_t e1 = g.has("tokenizer.ggml.eos_token_id") ? g.i("tokenizer.ggml.eos_token_id") : 200002;
        eos = {(int) e1, 200002, 200012};   // <|return|>, <|call|>
        std::fprintf(stderr, "oss: %d layers of %d experts on %d card%s in %.1f s, %d positions, chunks of %d\n", NL, NE, NC, NC > 1 ? "s" : "", ms(t0) / 1e3, ctx, CH);
        for (Card& d : k)
            std::fprintf(stderr, "oss: card %d: K/V groups %d-%d, hidden units %d-%d, words %d-%d, %.2f GB\n", d.dev, d.g0, d.g0 + d.gc - 1, d.u0, d.u0 + d.fc - 1, d.v0,
                         d.v0 + d.vc - 1, (double) d.used / 1e9);
    }

    // ------------------------------------------------------------------ the serving interface
    int vocab() const override { return VOCAB; }
    int max_context() const override { return ctx; }
    bool is_eos(int t) const override { return std::find(eos.begin(), eos.end(), t) != eos.end(); }
    int max_window() const override { return TW; }
    const std::vector<int>& tokens() const override { return toks; }
    // Going back: the full layers hold every position. A sliding layer's ring holds the last RING ever written: when the 127 before p are gone
    // they are made again by reading once more the NL / 2 x 128 tokens before p (as far as a token reaches back through the sliding layers alone;
    // what the full layers hold stays as it is, only the first of these tokens get wrong states, and nobody looks at those later)
    int rewind(int p) override {
        p = std::max(p, 0);
        if (p >= (int) toks.size()) return (int) toks.size();
        if (ctx > RING && p > 0 && std::max(0, p - (SWA - 1)) < top - RING) {
            const int from = std::max(0, p - NL / 2 * SWA) / 64 * 64;
            const std::vector<int> t(toks.begin() + from, toks.begin() + p);
            toks.resize((size_t) from);
            again = true, top = from;
            for (int i = 0; i < (int) t.size();) {
                const int m = std::min(CH, (int) t.size() - i);
                chunk(t.data() + i, m, false);
                toks.insert(toks.end(), t.begin() + i, t.begin() + i + m);
                i += m;
            }
            again = false;
        }
        toks.resize((size_t) p);
        return p;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& done) override {
        int next = -1;
        pf_end = (int) toks.size() + n;
        for (int i = 0; i < n;) {
            const int m = std::min(CH, n - i);
            const bool last = i + m == n;
            if (m <= 2 && last) {   // a token or two: a window
                int nx[TW];
                window(ids + i, m, nx);
                next = nx[m - 1], row0 = m - 1;
            } else next = chunk(ids + i, m, last);
            toks.insert(toks.end(), ids + i, ids + i + m);
            i += m;
            if (done && !done(i) && !last) return -1;
        }
        return next;
    }
    void verify(const int* win, int n, int* next) override {
        const auto t0 = Clock::now();
        window(win, n, next);
        pend.assign(win, win + n), row0 = 0;
        w_ms = ms(t0), t_win += w_ms, ++n_win;
        float& c = cost[shape(n)];
        c = c > 0.f ? 0.9f * c + 0.1f * (float) w_ms : (float) w_ms;
    }
    void commit(int a) override {
        toks.insert(toks.end(), pend.begin(), pend.begin() + a + 1);
        r_tok = 0.95 * r_tok + a + 1, r_ms = 0.95 * r_ms + w_ms + d_ms, d_ms = 0;
        if (!chance.empty() && pend.size() == chance.size() + 1) {
            for (float c : chance) h_all = 0.98 * h_all + c;
            for (size_t i = 0; i < chance.size(); ++i) h_ok = 0.98 * h_ok + ((int) i < a ? 1. : 0.);
            hold = std::min(1.5, std::max(0.3, h_ok / h_all));
            if (dlog) {
                std::fprintf(dlog, "%d %.1f %.4f %.3f %.1f", a, w_ms, r_tok / r_ms, hold, cost[1]);
                for (float c : chance) std::fprintf(dlog, " %.3f", c);
                std::fprintf(dlog, "\n"), std::fflush(dlog);
            }
        }
        chance.clear();
    }
    // The draft model's guesses for the places after `last`. All come from one pass; how many go into the window: as many as bring more tokens
    // (each held with the product of the probabilities so far, times how often such a chance came true lately) than the longer window's time
    // would have brought at the present speed
    int draft(int last, int n, int* out) override {
        chance.clear();
        const int e = (int) toks.size();
        if (!dfl || n < 1 || e + TW >= ctx) return 0;
        const auto t0 = Clock::now();
        embed(last, emb);
        for (int t = 1; t < TW; ++t) embed(dfl->mask, emb + (size_t) t * N);
        const unsigned xc0 = xc;
        pool->run([&](int c) {
            Card& d = k[(size_t) c];
            CU(cudaSetDevice(d.dev));
            dfl->run(d, emb, e, xc0);
            CU(cudaStreamSynchronize(d.st));
            if (prof) d.marks();
        });
        xc += (unsigned) (2 * dfl->NL);
        float pr[TW];
        double chances = 1;
        n = std::min(n, std::min(TW, dfl->block) - 1);
        for (int i = 0; i < n; ++i) {
            const std::pair<int, float> b = dfl->guess(i + 1);
            chances *= b.second, out[i] = b.first, pr[i] = (float) chances;
        }
        d_ms = ms(t0), t_draft += d_ms;
        int m = 0;
        double gain = 1., best = 1. - r_tok / r_ms * time_of(1);
        for (int i = 0; i < n; ++i) {
            gain += pr[i] * hold;
            if (i + 1 < n && shape(i + 3) == shape(i + 2)) continue;   // another draft costs nothing
            const double v = gain - r_tok / r_ms * time_of(i + 2);
            if (v > best) best = v, m = i + 1;
        }
        chance.assign(pr, pr + m), n_draft += m;
        return m;
    }
    const float* logits(int r) override {
        host.resize((size_t) VOCAB);
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            CU(cudaMemcpyAsync(host.data() + d.v0, d.logit + (size_t) (r + row0) * d.vc, (size_t) d.vc * 4, cudaMemcpyDeviceToHost, d.st));
        }
        for (Card& d : k) CU(cudaStreamSynchronize(d.st));
        return host.data();
    }
    std::string info() const override { return "cards=" + std::to_string(NC); }

    // ------------------------------------------------------------------ a window of n <= TW tokens at the conversation's end
    void window(const int* ids, int n, int* next) {
        const int pos = (int) toks.size();
        if (pos + n > ctx) throw std::runtime_error("oss: the context is full");
        for (int t = 0; t < n; ++t) embed(ids[t], emb + (size_t) t * N);
        const int T = shape(n);
        for (int t = n; t < T; ++t) std::memcpy(emb + (size_t) t * N, emb, N * 4);
        const unsigned xc0 = xc;
        pool->run([&](int c) {
            CU(cudaSetDevice(k[(size_t) c].dev));
            if (T == 1) win<1>(k[(size_t) c], pos, n, xc0);
            else if (T == 2) win<2>(k[(size_t) c], pos, n, xc0);
            else if (T == 4) win<4>(k[(size_t) c], pos, n, xc0);
            else win<8>(k[(size_t) c], pos, n, xc0);
            CU(cudaStreamSynchronize(k[(size_t) c].st));
            if (prof) k[(size_t) c].marks();
        });
        xc += (unsigned) (2 * NL), top = std::max(top, pos + n);
        for (int t = 0; t < n; ++t) {
            Best b = k[0].best[t];
            for (int c = 1; c < NC; ++c)
                if (k[(size_t) c].best[t].v > b.v) b = k[(size_t) c].best[t];
            next[t] = b.i;
        }
    }
    template <int T>
    static constexpr int RW = T == 8 ? 2 : 4;   // rows a warp of the products
    // a window's attention (att.cuh): a block's QW NQ query rows are the heads of 1 or 2 tokens; the keys in up to NSEG ranges
    template <int QW, int NQ>
    void att(Card& d, const Layer& L, int pos, int n, int swa) {
        const int NG = (n * HPG + QW * NQ - 1) / (QW * NQ), most = std::max(1, std::min(NSEG, BLOCKS / (NG * d.gc)));
        const int tiles = swa ? (swa - 1 + QW * NQ / HPG + ATILE - 1) / ATILE + 1 : (pos + n + ATILE - 1) / ATILE, per = (tiles + most - 1) / most, ns = (tiles + per - 1) / per;
        k_att<HD, HPG, QW, NQ, 1><<<dim3(ns, NG, d.gc), 64 * NQ, 0, d.st>>>(d.q, d.gc, L.K, L.V, L.cap, pos + n, swa, per, pos, n, ns, d.seg);
        k_att_out<HD, HPG><<<dim3(d.gc * HPG, n), HD, 0, d.st>>>(d.seg, ns, NG * QW * NQ, d.gc, L.sink, nullptr, 0, d.o);
        if (prof) d.mark(swa ? "w att 128" : "w att all");
    }
    template <int T>
    void win(Card& d, int pos, int n, unsigned x) {
        if (prof) d.mark("");
        k_start<<<T, 960, 0, d.st>>>(d_emb, d.x, d.L[0].n1, d.y, eps);
        if (prof) d.mark("w start");
        const int gr = d.gc * GROWS, go = d.gc * GQ;
        for (int l = 0; l < NL; ++l) {
            Layer& L = d.L[(size_t) l];
            k_prod<T, RW<T>><<<(gr + 8 * RW<T> - 1) / (8 * RW<T>), 256, 0, d.st>>>(L.qkv.q, L.qkv.s, N, gr, d.y, N, L.bqkv, d.qkv, gr);
            if (prof) d.mark("w qkv");
            k_rope<<<(n * d.gc * (HPG + 2) + 3) / 4, 256, 0, d.st>>>(d.qkv, n, d.gc, pos, d.cs, d.q, L.K, L.V, L.cap, L.mask);
            if (prof) d.mark("w rope");
            if (n == 1) att<4, 2>(d, L, pos, n, l % 2 == 0 ? SWA : 0);
            else att<8, 2>(d, L, pos, n, l % 2 == 0 ? SWA : 0);
            k_prod<T, RW<T>><<<(N + 8 * RW<T> - 1) / (8 * RW<T>), 256, 0, d.st>>>(L.out.q, L.out.s, go, N, d.o, go, nullptr, d.part, N);
            if (prof) d.mark("w out");
            k_join<<<T, 960, 0, d.st>>>(d.part, d.X, x++, L.bout, 0, nullptr, nullptr, d.x, L.n2, d.y, eps, d.ys);
            if (prof) d.mark("w join1");
            if (rbf) k_router<T><<<NE / 8, 256, 0, d.st>>>((const uint16_t*) L.r, L.rb, NE, d.y, d.lg, d.cnt, d.sel, d.ws, d.grp, n);
            else k_router<T><<<NE / 8, 256, 0, d.st>>>((const float*) L.r, L.rb, NE, d.y, d.lg, d.cnt, d.sel, d.ws, d.grp, n);
            if (prof) d.mark("w router");
            if (T == 1) {
                k_gu<2><<<dim3((d.fc + 15) / 16, 4), 256, 0, d.st>>>(L.e, d.sel, d.ys, d.h);
                if (prof) d.mark("w gu");
                k_dn<4><<<dim3(N / 32, 1), 256, 0, d.st>>>(L.e, d.sel, d.ws, d.h, d.part);
            } else {
                k_gu_g<2><<<dim3((d.fc + 15) / 16, 2 * n), 256, 0, d.st>>>(L.e, d.grp, T * TOPK, d.ys, d.h);
                if (prof) d.mark("w gu");
                k_dn_g<T, 2><<<N / 16, 256, 0, d.st>>>(L.e, d.grp, d.ws, d.h, d.part);
            }
            if (prof) d.mark("w dn");
            k_join<<<T, 960, 0, d.st>>>(d.part, d.X, x++, L.bd, TOPK, d.sel, d.ws, d.x, l + 1 < NL ? d.L[(size_t) l + 1].n1 : d.nout, d.y, eps, nullptr);
            if (prof) d.mark("w join2");
            if (dfl) dfl->template tap<T>(d, l, d.x);
        }
        head<T>(d, d.y);
        if (dfl) dfl->template close<T>(d, pos, n);
    }
    // a chunk's states for the draft model: after layer l, d.cx; at the end they become its context's keys and values
    void tap_read(Card& d, int l, int T) {
        const size_t j = (size_t) dfl->at(l);
        if (j == dfl->layers.size()) return;
        auto& p = dfl->P[(size_t) d.c];
        k_pf_i8<<<dim3((pad128(N) + 255) / 256, T), 256, 0, d.st>>>(d.cx, N, N, d.ci, d.cd);
        k_gemm8<Dense8, 128, 3><<<dim3(N / 64, (T + 63) / 64), 128, 0, d.st>>>(Dense8{p.tap[j].q, p.tap[j].s, N, N, T, d.ci, d.cd, nullptr, p.cacc, j > 0});
        if (prof) d.mark("r draft");
    }
    void close_read(Card& d, int pos, int T) {
        auto& p = dfl->P[(size_t) d.c];
        k_start<<<T, 960, 0, d.st>>>(p.cacc, p.cacc, p.hn, d.cpart, dfl->eps);
        k_pf_i8<<<dim3((pad128(N) + 255) / 256, T), 256, 0, d.st>>>(d.cpart, N, N, d.ci, d.cd);
        k_gemm8<Dense8, 128, 3><<<dim3(p.kv.rows / 64, (T + 63) / 64), 128, 0, d.st>>>(Dense8{p.kv.q, p.kv.s, N, p.kv.rows, T, d.ci, d.cd, p.bkv, d.cqkv, false});
        k_dfl_heads<HD><<<dim3(p.kv.rows / HD, T), HD, 0, d.st>>>(d.cqkv, dfl->NL, p.gc, 0, pos, d.cs, nullptr, p.kn, dfl->eps, nullptr, p.K, p.V, dfl->cap);
        if (prof) d.mark("r draft");
    }
    template <int T>
    void head(Card& d, const float* y) {
        k_prod<T, RW<T>><<<(d.vc + 8 * RW<T> - 1) / (8 * RW<T>), 256, 0, d.st>>>(d.head.q, d.head.s, N, d.vc, y, N, nullptr, d.logit, d.vc);
        if (prof) d.mark("w head");
        k_argmax<<<dim3((d.vc + 1023) / 1024, T), 256, 0, d.st>>>(d.logit, d.vc, d.v0, d.btmp, d.cnt + 8, d.d_best);
        if (prof) d.mark("w argmax");
    }

    // ------------------------------------------------------------------ a chunk of T tokens, layer by layer on all cards; the last token's word when wanted
    template <class F>
    void all(F&& f) {
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            f(d);
        }
    }
    // the cards' parts to each other, then f on each (its own part and the others' in its memory)
    template <class F>
    void swap(int T, F&& f) {
        if (NC > 1) {
            all([&](Card& d) {
                k_half<<<(T * N + 65535) / 65536, 256, 0, d.st>>>(d.cpart, d.chalf, (size_t) T * N);
                if (prof) d.mark("r half");
                for (int j = 0; j < NC; ++j)
                    if (j != d.c) CU(cudaMemcpyAsync(k[(size_t) j].crecv[d.c], d.chalf, (size_t) T * N * 2, cudaMemcpyDeviceToDevice, d.st));
                if (prof) d.mark("r send");
                CU(cudaEventRecord(d.sent, d.st));
            });
            all([&](Card& d) {
                for (int j = 0; j < NC; ++j)
                    if (j != d.c) CU(cudaStreamWaitEvent(d.st, k[(size_t) j].sent, 0));
                if (prof) d.mark("r others");
            });
        }
        all([&](Card& d) {
            const __half* p[3] = {nullptr, nullptr, nullptr};
            for (int j = 0; j < NC; ++j) p[j] = j == d.c ? d.chalf : d.crecv[j];
            f(d, d.cpart, p);
            if (NC > 1) CU(cudaEventRecord(d.ready, d.st));
        });
        // (a card's part is read by the others' copies only: its next product may overwrite it once its own copies are done, in its stream's order; its
        // inbox is overwritten by the next exchange, after the join that reads it: the others wait for it)
        if (NC > 1)
            all([&](Card& d) {
                for (int j = 0; j < NC; ++j)
                    if (j != d.c) CU(cudaStreamWaitEvent(d.st, k[(size_t) j].ready, 0));
            });
    }
    int chunk(const int* ids, int T, bool last) {
        const int pos = (int) toks.size();
        if (pos + T > ctx) throw std::runtime_error("oss: the context is full");
        const auto t0 = Clock::now();
        par(T, [&](int t) { embed(ids[t], cemb + (size_t) t * N); }, 8);
        top = std::max(top, pos + T);
        all([&](Card& d) {
            if (prof) d.mark("");
            CU(cudaMemcpyAsync(d.cpart, cemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, d.st));
            k_start<<<T, 960, 0, d.st>>>(d.cpart, d.cx, d.L[0].n1, d.cy, eps);
            if (prof) d.mark("r start");
        });
        double thost = 0;
        const bool feed = dfl && pos + T > pf_end - dfl->SW - 128;   // the draft model looks no further back
        for (int l = 0; l < NL; ++l) {
            all([&](Card& d) {
                Layer& L = d.L[(size_t) l];
                const int gr = d.gc * GROWS, go = d.gc * GQ;
                k_pf_i8<<<dim3((pad128(N) + 255) / 256, T), 256, 0, d.st>>>(d.cy, N, N, d.ci, d.cd);
                if (prof) d.mark("r i8");
                k_gemm8<Dense8, 128, 3><<<dim3(gr / 64, (T + 63) / 64), 128, 0, d.st>>>(Dense8{L.qkv.q, L.qkv.s, N, gr, T, d.ci, d.cd, L.bqkv, d.cqkv, false});
                if (prof) d.mark("r qkv");
                k_rope<<<(T * d.gc * (HPG + 2) + 3) / 4, 256, 0, d.st>>>(d.cqkv, T, d.gc, pos, d.cs, d.cq, again && l % 2 ? nullptr : L.K, L.V, L.cap, L.mask);
                if (prof) d.mark("r rope");
                k_pf_attn<<<dim3((T + 7) / 8, d.gc), 256, 0, d.st>>>(d.cq, L.K, L.V, L.cap, d.gc, pos, T, l % 2 == 0 ? SWA : 1 << 30, L.sink, d.co, L.mask);
                if (prof) d.mark("r attn");
                k_pf_i8<<<dim3((go + 255) / 256, T), 256, 0, d.st>>>(d.co, go, go, d.ci, d.cd);
                if (prof) d.mark("r i8");
                k_gemm8<Dense8, 128, 3><<<dim3(N / 64, (T + 63) / 64), 128, 0, d.st>>>(Dense8{L.out.q, L.out.s, go, N, T, d.ci, d.cd, nullptr, d.cpart, false});
                if (prof) d.mark("r out");
            });
            swap(T, [&](Card& d, const float* own, const __half* const* p) {
                Layer& L = d.L[(size_t) l];
                k_pf_join<<<T, 960, 0, d.st>>>(own, p[0], p[1], p[2], L.bout, 0, nullptr, nullptr, d.cx, L.n2, d.cy, eps);
                if (prof) d.mark("r join");
                if (rbf) k_pf_router<<<dim3(NE / 32, (T + 31) / 32), 64, 0, d.st>>>((const uint16_t*) L.r, L.rb, NE, d.cy, T, d.clg);
                else k_pf_router<<<dim3(NE / 32, (T + 31) / 32), 64, 0, d.st>>>((const float*) L.r, L.rb, NE, d.cy, T, d.clg);
                k_pf_pick<<<(T + 7) / 8, 256, 0, d.st>>>(d.clg, NE, T, d.csel, d.cws);
                if (prof) d.mark("r router");
                k_pf_i8<<<dim3((pad128(N) + 255) / 256, T), 256, 0, d.st>>>(d.cy, N, N, d.ci, d.cd);
                if (prof) d.mark("r i8");
            });
            // the picks on the host: the slots sorted by expert, tiles of 64 (all cards picked the same)
            Card& a = k[0];
            CU(cudaSetDevice(a.dev));
            CU(cudaMemcpyAsync(hsel, a.csel, (size_t) T * TOPK * 4, cudaMemcpyDeviceToHost, a.st));
            CU(cudaStreamSynchronize(a.st));
            const auto h0 = Clock::now();
            const int S = T * TOPK;
            int at[129] = {}, nt = 0;
            if (stats)   // different experts in windows of 2, 4 and 8 tokens, of 4 picks a token
                for (int w = 0; w < 3; ++w)
                    for (int t0 = 0; t0 + (2 << w) <= T; t0 += 2 << w) {
                        std::vector<char> seen((size_t) NE);
                        for (int s = t0 * TOPK; s < (t0 + (2 << w)) * TOPK; ++s)
                            if (!seen[(size_t) hsel[s]]++) ++st_d[w];
                        ++st_n[w];
                    }
            for (int s = 0; s < S; ++s) ++at[hsel[s] + 1];
            for (int e = 0; e < NE; ++e) {
                for (int s = 0; s < at[e + 1]; s += 64) htile[nt++] = ETile{e, at[e] + s, std::min(64, at[e + 1] - s)};
                at[e + 1] += at[e];
            }
            for (int s = 0; s < S; ++s) {
                const int w = at[hsel[s]]++;
                hslot[s] = w, htok[w] = s / TOPK;
            }
            thost += ms(h0);
            all([&](Card& d) {
                Layer& L = d.L[(size_t) l];
                if (prof) d.mark("r wait");
                CU(cudaMemcpyAsync(d.ctok, htok, (size_t) S * 4, cudaMemcpyHostToDevice, d.st));
                CU(cudaMemcpyAsync(d.cslot, hslot, (size_t) S * 4, cudaMemcpyHostToDevice, d.st));
                CU(cudaMemcpyAsync(d.ctile, htile, (size_t) nt * sizeof(ETile), cudaMemcpyHostToDevice, d.st));
                k_gemm8<Gu8, 128, 3><<<dim3(d.fc / 32, nt), 128, 0, d.st>>>(Gu8{L.e, N, d.ctile, d.ctok, d.ci, d.cd, d.ch});
                if (prof) d.mark("r gu");
                k_pf_i8<<<dim3((pad128(d.fc) + 255) / 256, S), 256, 0, d.st>>>(d.ch, d.fc, d.fc, d.chi, d.chd);
                if (prof) d.mark("r i8");
                k_gemm8<Dn8, 128, 3><<<dim3(N / 64, nt), 128, 0, d.st>>>(Dn8{L.e, d.fc, d.ctile, d.chi, d.chd, d.cys});
                if (prof) d.mark("r dn");
                k_pf_gather<<<dim3(N / 960, T), 320, 0, d.st>>>(d.cys, d.cslot, d.cws, d.cpart);
                if (prof) d.mark("r gather");
            });
            swap(T, [&](Card& d, const float* own, const __half* const* p) {
                k_pf_join<<<T, 960, 0, d.st>>>(own, p[0], p[1], p[2], d.L[(size_t) l].bd, TOPK, d.csel, d.cws, d.cx, l + 1 < NL ? d.L[(size_t) l + 1].n1 : d.nout, d.cy, eps);
                if (prof) d.mark("r join");
                if (feed) tap_read(d, l, T);
            });
            all([&](Card& d) { CU(cudaStreamSynchronize(d.st)); });   // the host lists are free for the next layer
        }
        if (feed) all([&](Card& d) { close_read(d, pos, T); });
        if (prof) all([&](Card& d) {
            CU(cudaStreamSynchronize(d.st));
            d.marks();
        });
        int next = -1;
        if (last) {
            all([&](Card& d) { head<1>(d, d.cy + (size_t) (T - 1) * N); });
            all([&](Card& d) { CU(cudaStreamSynchronize(d.st)); });
            Best b = k[0].best[0];
            for (int c = 1; c < NC; ++c)
                if (k[(size_t) c].best[0].v > b.v) b = k[(size_t) c].best[0];
            next = b.i, row0 = 0;
        }
        if (timing) std::fprintf(stderr, "oss: chunk of %d at %d: %.1f ms (%.0f tok/s), the host's lists %.1f ms\n", T, pos, ms(t0), T / ms(t0) * 1e3, thost);
        return next;
    }
    int row0 = 0;
    double t_win = 0, t_draft = 0;   // the program's own report
    long n_win = 0, n_draft = 0;

private:
    using Draft = DFlash<N, KVG, HPG, HD, TW, Engine, Card>;
    friend Draft;
    std::unique_ptr<Draft> dfl;
    int pf_end = 0;   // where the prompt being read ends
    // what decides how many guesses a window takes: a window's ms by its size (0: not seen yet), the speed of late, how often guesses held
    float cost[TW + 1] = {};
    double r_tok = 80., r_ms = 1000., w_ms = 0., d_ms = 0., hold = 1., h_ok = 20., h_all = 20.;
    std::vector<float> chance;
    std::FILE* dlog = std::getenv("OSS_DRAFTLOG") ? std::fopen(std::getenv("OSS_DRAFTLOG"), "a") : nullptr;
    static int shape(int n) { return n <= 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8; }
    double time_of(int n) const {
        const int s = shape(n);
        const float one = cost[1] > 0.f ? cost[1] : 12.f, guess = one * (s == 1 ? 1.f : s == 2 ? 1.25f : s == 4 ? 1.6f : 2.2f);
        return cost[s] > 0.f ? cost[s] : guess;
    }
    GgufMin g;
    std::unique_ptr<Pool> pool;
    float *emb = nullptr, *d_emb = nullptr, *cemb = nullptr;
    const int RING = std::max(4096, env_i("OSS_RING", 8192));   // a power of two, more than a chunk and the window of 128
    int top = 0;            // the most positions ever written in the present conversation's caches
    bool again = false;     // chunk(): a second reading, the full layers' caches stay as they are
    const bool stats = env_i("OSS_STATS", 0) != 0;
public:
    long st_d[3] = {}, st_n[3] = {};
private:
    int *hsel = nullptr, *htok = nullptr, *hslot = nullptr;
    ETile* htile = nullptr;
    const GTensor* te = nullptr;
    std::vector<int> pend;
    std::vector<float> host;
    unsigned xc = 0;
    bool rbf = false;
    const bool timing = env_i("OSS_TIME", 0) != 0;
public:
    const bool prof = env_i("OSS_PROF", 0) != 0;
private:

    // bytes of card memory for a share, without the context's
    size_t share_bytes(int gc, int fc, int vc) const {
        Card d;
        d.dry = true, d.gc = gc, d.fc = fc, d.vc = vc;
        card_buffers(d);
        const Exp e = exp_shape(fc);
        const size_t layer = (size_t) gc * (GROWS * N + GQ * N) * 34 / 32 + (size_t) gc * GROWS * 4 + 3 * N * 4 + NE * (size_t) (N * 4 + 4) + NE * e.eb + (size_t) NE * fc * 8 + (size_t) NE * N * 4 + 16 * 768;
        return d.used + NL * layer + (size_t) vc * N * 34 / 32 + ((size_t) 160 << 20);   // (160: the slabs' ends, the larger pieces' rounding)
    }
    // the caches for n positions: the odd layers see them all, the even ones the last 128 (a ring, with room for going back in the conversation)
    int ring_of(int n) const { return n > RING ? RING : n; }
    size_t context_bytes(int gc, int n) const { return (size_t) (NL / 2) * gc * HD * 4 * ((size_t) n + ring_of(n)) + (size_t) n * 32 * 8; }
    // What a card does of each layer: K/V groups, hidden units in 32s, output words. The cards wait for each other after the attention, after the
    // experts and at the output, so the slowest card of each part counts: of the splits that fit the cards' free memory with the wanted
    // context the one that reads the fewest bytes a token there. OSS_SPLIT=groups/units: a split by hand, "3,3,2/1024,960,896"
    void shares(int want) {
        const size_t keep = ((size_t) env_i("OSS_KEEP_MIB", 300) << 20) + (dfl ? dfl->bytes(CH) : 0);
        std::vector<size_t> fr((size_t) NC);
        for (int c = 0; c < NC; ++c) {
            size_t f = 0, t = 0;
            CU(cudaSetDevice(k[(size_t) c].dev));
            CU(cudaMemGetInfo(&f, &t));
            fr[(size_t) c] = f > keep ? f - keep : 0;
        }
        const double wb = N * 34. / 32;
        struct Plan { double t = 1e30; int g[3] = {}, f[3] = {}, v[3] = {}; } best;
        std::vector<int> hg, hf;
        if (const char* sp = std::getenv("OSS_SPLIT")) {
            std::stringstream ss(sp);
            std::string x;
            while (std::getline(ss, x, ss.str().find('/') == std::string::npos ? ',' : '/')) {
                std::stringstream y(x);
                for (std::string z; std::getline(y, z, ',');) (hg.size() < (size_t) NC ? hg : hf).push_back(std::stoi(z));
            }
        }
        int cx = std::min(want, 131072);
        for (; cx >= 1024; cx -= std::max(1024, cx / 32)) {
            for (int g0 = 1; g0 <= KVG; ++g0)
                for (int g1 = NC > 1 ? 1 : 0; g1 <= (NC > 1 ? KVG : 0); ++g1) {
                    const int g[3] = {g0, g1, KVG - g0 - g1};
                    if (NC < 3 ? g[2] != 0 : g[2] < 1) continue;
                    if (!hg.empty() && !std::equal(hg.begin(), hg.end(), g)) continue;
                    int room[3] = {}, f[3] = {};   // units of 32 a card can hold with a fair part of the words
                    for (int c = 0; c < NC; ++c)
                        while (room[c] < NB && share_bytes(g[c], (room[c] + 1) * 32, 1024) + context_bytes(g[c], cx) <= fr[(size_t) c]) ++room[c];
                    if (room[0] + room[1] + room[2] < NB) continue;
                    for (int left = NB; left > 0; --left) {   // one at a time to the card with the fewest that has room
                        int b = -1;
                        for (int c = 0; c < NC; ++c)
                            if (f[c] < room[c] && (b < 0 || f[c] < f[b])) b = c;
                        ++f[b];
                    }
                    if (!hf.empty())
                        for (int c = 0; c < NC; ++c) f[c] = hf[(size_t) c] / 32;
                    Plan p;
                    int vr[3] = {}, v = VOCAB, gm = 0, fm = 0, vm = 0;
                    for (int c = 0; c < NC; ++c) {
                        const size_t u = share_bytes(g[c], f[c] * 32, 0) + context_bytes(g[c], cx);
                        vr[c] = u < fr[(size_t) c] ? (int) std::min((double) VOCAB + 1023, (double) (fr[(size_t) c] - u) / (wb + TW * 4 + 1)) / 1024 : 0;
                    }
                    for (; v > 0; v -= 1024) {
                        int b = -1;
                        for (int c = 0; c < NC; ++c)
                            if (p.v[c] / 1024 < vr[c] && (b < 0 || p.v[c] < p.v[b])) b = c;
                        if (b < 0) break;
                        p.v[b] += 1024;
                    }
                    if (v > 0) continue;
                    for (int c = 0; c < NC; ++c) p.g[c] = g[c], p.f[c] = f[c] * 32, gm = std::max(gm, g[c]), fm = std::max(fm, f[c] * 32), vm = std::max(vm, p.v[c]);
                    p.t = NL * (gm * (double) (GROWS + GQ) * wb + fm * (double) N * 3 * TOPK * 17 / 32) + vm * wb;
                    if (p.t < best.t) best = p;
                }
            if (best.t < 1e30) break;
        }
        if (best.t > 1e29) throw std::runtime_error("oss: the model does not fit the cards' free memory");
        int g0 = 0, u0 = 0, v0 = 0;
        for (int c = 0; c < NC; ++c) {
            Card& d = k[(size_t) c];
            d.g0 = g0, d.gc = best.g[c], g0 += d.gc, d.u0 = u0, d.fc = best.f[c], u0 += d.fc;
            d.v0 = v0, d.vc = std::min(VOCAB - v0, best.v[c]), v0 += d.vc;
        }
        for (int c = NC; v0 < VOCAB && c-- > 0;)   // (the words end inside a block of 1,024)
            if (c == NC - 1) k[(size_t) c].vc += VOCAB - v0, v0 = VOCAB;
    }
    const GTensor& ten(int l, const char* n) { return g.t("blk." + std::to_string(l) + "." + n); }
public:
    template <class T>
    static T* put(Card& d, const std::vector<T>& v) {
        T* p = d.get<T>(v.size());
        CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    template <int T>   // half a layer of the draft model: the cards' parts added to x, y = rms(x) nw
    void join(Card& d, const float* part, unsigned slot, const float* bias, float* x, const float* nw, float* y, float ep) {
        k_join<<<T, 960, 0, d.st>>>(part, d.X, slot, bias, 0, nullptr, nullptr, x, nw, y, ep, nullptr);
    }
private:
    static void want(const GTensor& t, uint32_t type) {
        if (t.type != type) throw std::runtime_error("oss: " + t.name + " has type " + std::to_string(t.type) + ", this engine wants " + std::to_string(type));
    }
    std::vector<float> f32(const GTensor& t) {
        want(t, q4e::G_F32);
        return std::vector<float>((const float*) t.data, (const float*) t.data + t.nbytes / 4);
    }
    // rows [r0, r1) x columns [c0, c1) (multiples of 32) of Q8_0 tensors, stacked
    struct Cut { const GTensor* t; int r0, r1, c0, c1; };
    Q8 q8(Card& d, const std::vector<Cut>& cuts) {
        int rows = 0, cols = cuts[0].c1 - cuts[0].c0;
        for (auto& x : cuts) rows += x.r1 - x.r0, want(*x.t, q4e::G_Q8_0);
        std::vector<int8_t> q((size_t) rows * cols);
        std::vector<uint16_t> s((size_t) rows * cols / 32);
        int o = 0;
        for (auto& x : cuts) {
            const size_t rb = (size_t) x.t->ne[0] / 32 * 34;
            par((x.r1 - x.r0 + 255) / 256, [&](int j) {
                for (int r = x.r0 + j * 256; r < std::min(x.r1, x.r0 + j * 256 + 256); ++r)
                    for (int b = 0; b < cols / 32; ++b) {
                        const uint8_t* p = x.t->data + (size_t) r * rb + (size_t) (x.c0 / 32 + b) * 34;
                        const size_t y = (size_t) (o + r - x.r0);
                        std::memcpy(&s[y * (size_t) (cols / 32) + (size_t) b], p, 2);
                        std::memcpy(&q[y * (size_t) cols + (size_t) b * 32], p + 2, 32);
                    }
            });
            o += x.r1 - x.r0;
        }
        return Q8{put(d, q), put(d, s)};
    }
    void load() {
        te = &g.t("token_embd.weight");
        want(*te, q4e::G_Q8_0);
        rbf = true;   // the routers' values: BF16 in f32?
        for (int l = 0; l < NL && rbf; ++l) {
            const GTensor& t = ten(l, "ffn_gate_inp.weight");
            want(t, q4e::G_F32);
            const uint32_t* p = (const uint32_t*) t.data;
            for (size_t i = 0; i < t.nbytes / 4; ++i)
                if (p[i] & 0xffffu) { rbf = false; break; }
        }
        // the rotary's angles (YaRN): base, factor and the ramp between the two betas; cos and sin carry the magnitude
        const double base = g.f("gpt-oss.rope.freq_base"), fac = g.has("gpt-oss.rope.scaling.factor") ? g.f("gpt-oss.rope.scaling.factor") : 1.0;
        const double orig = g.has("gpt-oss.rope.scaling.original_context_length") ? (double) g.i("gpt-oss.rope.scaling.original_context_length") : 4096.0;
        auto dim = [&](double rot) { return HD * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
        const double lo = std::max(0.0, std::floor(dim(32))), hi = std::min((double) HD - 1, std::ceil(dim(1)));
        mag = fac > 1 ? 0.1 * std::log(fac) + 1.0 : 1.0;
        for (int i = 0; i < 32; ++i) {
            const double f = std::pow(base, -2.0 * i / HD), r = 1.0 - std::min(1.0, std::max(0.0, (i - lo) / std::max(0.001, hi - lo)));
            freq[i] = fac > 1 ? f / fac * (1 - r) + f * r : f;
        }
        const size_t eb = exp_shape(FF).eb;
        (void) eb;
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            d.nout = put(d, f32(g.t("output_norm.weight")));
            d.head = q8(d, {{&g.t("output.weight"), d.v0, d.v0 + d.vc, 0, N}});
        }
        const auto t0 = Clock::now();
        std::vector<uint8_t> buf;
        for (int l = 0; l < NL; ++l) {
            const std::vector<float> bq = f32(ten(l, "attn_q.bias")), bk = f32(ten(l, "attn_k.bias")), bv = f32(ten(l, "attn_v.bias"));
            const std::vector<float> sk = f32(ten(l, "attn_sinks.weight")), bg = f32(ten(l, "ffn_gate_exps.bias")), bu = f32(ten(l, "ffn_up_exps.bias"));
            const GTensor &tg = ten(l, "ffn_gate_exps.weight"), &tu = ten(l, "ffn_up_exps.weight"), &td = ten(l, "ffn_down_exps.weight");
            want(tg, q4e::G_MXFP4), want(tu, q4e::G_MXFP4), want(td, q4e::G_MXFP4);
            for (Card& d : k) {
                CU(cudaSetDevice(d.dev));
                Layer& L = d.L[(size_t) l];
                const int g0 = d.g0, g1 = d.g0 + d.gc;
                L.qkv = q8(d, {{&ten(l, "attn_q.weight"), g0 * GQ, g1 * GQ, 0, N}, {&ten(l, "attn_k.weight"), g0 * HD, g1 * HD, 0, N}, {&ten(l, "attn_v.weight"), g0 * HD, g1 * HD, 0, N}});
                L.out = q8(d, {{&ten(l, "attn_output.weight"), 0, N, g0 * GQ, g1 * GQ}});
                std::vector<float> b(bq.begin() + g0 * GQ, bq.begin() + g1 * GQ);
                b.insert(b.end(), bk.begin() + g0 * HD, bk.begin() + g1 * HD), b.insert(b.end(), bv.begin() + g0 * HD, bv.begin() + g1 * HD);
                L.bqkv = put(d, b), L.bout = put(d, f32(ten(l, "attn_output.bias")));
                L.sink = put(d, std::vector<float>(sk.begin() + g0 * HPG, sk.begin() + g1 * HPG));
                L.n1 = put(d, f32(ten(l, "attn_norm.weight")));
                const GTensor* n2 = g.find("blk." + std::to_string(l) + ".post_attention_norm.weight");
                L.n2 = put(d, f32(n2 ? *n2 : ten(l, "ffn_norm.weight")));
                L.rb = put(d, f32(ten(l, "ffn_gate_inp.bias")));
                const std::vector<float> r = f32(ten(l, "ffn_gate_inp.weight"));
                if (rbf) {
                    std::vector<uint16_t> h(r.size());
                    for (size_t i = 0; i < r.size(); ++i) h[i] = (uint16_t) (((const uint32_t*) r.data())[i] >> 16);
                    L.r = put(d, h);
                } else L.r = put(d, r);
                L.bd = put(d, f32(ten(l, "ffn_down_exps.bias")));
                Exp e = exp_shape(d.fc);
                std::vector<float> gb((size_t) NE * d.fc * 2);
                for (int x = 0; x < NE; ++x)
                    for (int u = 0; u < d.fc; ++u) gb[((size_t) x * d.fc + u) * 2] = bg[(size_t) x * FF + d.u0 + u], gb[((size_t) x * d.fc + u) * 2 + 1] = bu[(size_t) x * FF + d.u0 + u];
                e.gb = put(d, gb);
                buf.resize(e.eb * (size_t) NE);
                par(NE, [&](int x) {
                    uint8_t* o = buf.data() + (size_t) x * e.eb;
                    const size_t rb = (size_t) NB * 17;
                    for (int u = 0; u < d.fc; ++u)
                        for (int j = 0; j < 2; ++j) {
                            const uint8_t* p = (j ? tu : tg).data + ((size_t) x * FF + d.u0 + u) * rb;
                            uint8_t *q = o + ((size_t) 2 * u + j) * NB * 16, *s = o + e.gs + ((size_t) 2 * u + j) * NB;
                            for (int b = 0; b < NB; ++b) s[b] = p[17 * b], std::memcpy(q + 16 * b, p + 17 * b + 1, 16);
                        }
                    const size_t db = (size_t) FF / 32 * 17;
                    for (int r = 0; r < N; ++r) {
                        const uint8_t* p = td.data + ((size_t) x * N + r) * db + (size_t) d.u0 / 32 * 17;
                        uint8_t *q = o + e.dq + (size_t) r * e.fb * 16, *s = o + e.ds + (size_t) r * e.fb;
                        for (int b = 0; b < e.fb; ++b) s[b] = p[17 * b], std::memcpy(q + 16 * b, p + 17 * b + 1, 16);
                    }
                }, 16);
                uint8_t* E = d.get<uint8_t>(buf.size());
                CU(cudaMemcpy(E, buf.data(), buf.size(), cudaMemcpyHostToDevice));
                e.E = E, L.e = e;
            }
            for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {   // the file's pages may go
                const GTensor& t = ten(l, n);
                const uintptr_t a = ((uintptr_t) t.data + 4095) & ~(uintptr_t) 4095, z = ((uintptr_t) t.data + t.nbytes) & ~(uintptr_t) 4095;
                if (z > a) madvise((void*) a, z - a, MADV_DONTNEED);
            }
            if (l % 6 == 5) std::fprintf(stderr, "oss: layers 0-%d loaded (%.0f s)\n", l, ms(t0) / 1e3);
        }
    }
    double mag = 1.0, freq[32] = {};

    template <class T>
    static T* pinned(size_t n, T** dv = nullptr) {
        T* p = nullptr;
        CU(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(p, 0, n * sizeof(T));
        if (dv) *dv = p;   // (unified addressing: the same pointer on every card)
        return p;
    }
    void card_buffers(Card& d) const {
        const size_t C = (size_t) CH, S = C * TOPK;
        d.x = d.get<float>(TW * N), d.y = d.get<float>(TW * N), d.ys = d.get<float>(TW * N), d.part = d.get<float>(TW * N);
        d.qkv = d.get<float>((size_t) TW * d.gc * GROWS), d.q = d.get<float>((size_t) TW * d.gc * GQ), d.o = d.get<float>((size_t) TW * d.gc * GQ);
        d.lg = d.get<float>((size_t) TW * NE), d.ws = d.get<float>(TW * TOPK), d.sel = d.get<int>(TW * TOPK), d.h = d.get<float>((size_t) TW * TOPK * d.fc);
        d.logit = d.get<float>((size_t) TW * d.vc), d.btmp = d.get<Best>((size_t) TW * (d.vc / 1024 + 2)), d.cnt = d.get<unsigned>(32), d.grp = d.get<Grp>(TW * TOPK);
        d.seg = d.get<Seg>((size_t) NSEG * d.gc * HPG * TW);
        if (NC > 1) {
            unsigned long long* b = d.get<unsigned long long>((size_t) 3 * XR * TW * N);
            for (int j = 0; j < 3; ++j) d.inbox[j] = b + (size_t) j * XR * TW * N;
        }
        d.cx = d.get<float>(C * N), d.cy = d.get<float>(C * N), d.cpart = d.get<float>(C * N);
        for (int j = 0; j < NC; ++j)
            if (j != d.c) d.crecv[j] = d.get<__half>(C * N);
        if (NC > 1) d.chalf = d.get<__half>(C * N);
        // the attention's buffers and the experts' are not in use together
        const size_t a = C * d.gc * (GROWS + 2 * GQ), m = S * d.fc + S * N;
        float* u = d.get<float>(std::max(a, m));
        d.cqkv = u, d.cq = u + C * d.gc * GROWS, d.co = d.cq + C * d.gc * GQ;
        d.ch = u, d.cys = u + S * d.fc;
        d.clg = d.get<float>(C * NE), d.cws = d.get<float>(S), d.csel = d.get<int>(S), d.ctok = d.get<int>(S), d.cslot = d.get<int>(S), d.ctile = d.get<ETile>(S / 64 + 256);
        const size_t ki = (size_t) std::max(pad128(N), d.gc * GQ);
        d.ci = d.get<int8_t>(C * ki), d.cd = d.get<float>(C * ki / 32);
        d.chi = d.get<int8_t>(S * pad128(d.fc)), d.chd = d.get<float>(S * pad128(d.fc) / 32);
    }
    void buffers() {
        CU(cudaSetDevice(k[0].dev));
        emb = pinned<float>((size_t) TW * N, &d_emb), cemb = pinned<float>((size_t) CH * N);
        hsel = pinned<int>((size_t) CH * TOPK), htok = pinned<int>((size_t) CH * TOPK), hslot = pinned<int>((size_t) CH * TOPK), htile = pinned<ETile>((size_t) CH * TOPK / 64 + 256);
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            card_buffers(d);
            CU(cudaMemset(d.cnt, 0, 32 * 4));
            d.best = pinned<Best>(TW, &d.d_best);
            d.X.c = d.c, d.X.nc = NC, d.p_on = prof;
            if (NC > 1) CU(cudaMemset(d.inbox[0], 0, (size_t) 3 * XR * TW * N * 8));
        }
        for (Card& d : k)
            for (int j = 0; j < NC; ++j)
                if (j != d.c) d.X.send[j] = k[(size_t) j].inbox[d.c], d.X.recv[j] = d.inbox[j];
    }
    void context(int want) {
        const size_t keep = (size_t) env_i("OSS_KEEP_MIB", 300) << 20;
        int n = std::min(131072, std::max(want, 1024)) / 128 * 128;
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            size_t fr = 0, tot = 0;
            CU(cudaMemGetInfo(&fr, &tot));
            while (n >= 1024 && context_bytes(d.gc, n) + keep > fr) n -= 128;
        }
        ctx = n;
        if (ctx < 1024) throw std::runtime_error("oss: no room for a context of 1,024 positions beside the model");
        if (ctx < want) std::fprintf(stderr, "oss: %d positions asked, %d fit\n", want, ctx);
        std::vector<float2> cs((size_t) ctx * 32);
        par(ctx / 64, [&](int j) {
            for (int p = j * 64; p < j * 64 + 64; ++p)
                for (int i = 0; i < 32; ++i) {
                    const double a = p * freq[i];
                    cs[(size_t) p * 32 + i] = make_float2((float) (std::cos(a) * mag), (float) (std::sin(a) * mag));
                }
        });
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            d.cs = put(d, cs);
            for (int l = 0; l < NL; ++l) {
                Layer& L = d.L[(size_t) l];
                L.cap = l % 2 ? ctx : ring_of(ctx);
                if (L.cap < ctx) L.mask = L.cap - 1;
                L.K = d.get<__half>((size_t) d.gc * L.cap * HD), L.V = d.get<__half>((size_t) d.gc * L.cap * HD);
            }
        }
    }
    void embed(int id, float* o) {
        const uint8_t* p = te->data + (size_t) id * (N / 32 * 34);
        for (int b = 0; b < NB; ++b) {
            uint16_t s;
            std::memcpy(&s, p + 34 * b, 2);
            const float d = h2f_host(s);
            const int8_t* q = (const int8_t*) p + 34 * b + 2;
            for (int i = 0; i < 32; ++i) o[32 * b + i] = d * q[i];
        }
    }
    static float h2f_host(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
        if (e == 0) return (s ? -1.f : 1.f) * (float) m * 5.9604644775390625e-8f;
        uint32_t u = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | m << 13;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
};
}  // namespace oss

int main(int argc, char** argv) {
    using namespace oss;
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
    if (q4e::wants_serve(argc, argv)) {
        int code = 1;
        try {
            q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
            Engine e(a.model, a.max_ctx);
            a.spec = std::getenv("OSS_DFLASH") ? TW - 1 : 0, a.lookup = std::min(a.lookup, TW - 1);
            code = q4e::serve(e, a);
        } catch (const std::exception& x) {
            std::printf("ERR %s\n", x.what());
            std::fprintf(stderr, "oss serve: %s\n", x.what());
        }
        std::fflush(stdout);
        std::_Exit(code);
    }
    std::string model, ids, dump;
    int greedy = 32, spec = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i + 1];
        else if (a == "--ids") ids = argv[i + 1];
        else if (a == "--greedy") greedy = std::atoi(argv[i + 1]);
        else if (a == "--dump") dump = argv[i + 1];
        else if (a == "--spec") spec = std::atoi(argv[i + 1]);
        else return std::fprintf(stderr, "unknown option %s\n", argv[i]), 1;
    }
    try {   // one line of ids a prompt: read, then written on; the reply's ids and the speeds. --dump: the prompt's last logits, f32, a prompt after another
        Engine e(model, env_i("OSS_CTX", 32768));
        std::ifstream f(ids);
        std::ofstream df;
        if (!dump.empty()) df.open(dump, std::ios::binary);
        for (std::string line; std::getline(f, line);) {
            std::vector<int> p;
            std::stringstream ss(line);
            for (std::string s; std::getline(ss, s, ',');) p.push_back(std::stoi(s));
            if (p.empty()) continue;
            e.rewind(0);
            auto t0 = Clock::now();
            int nx = -1;
            if (env_i("OSS_STEPS", 0)) {   // the prompt a window at a time: the writing path's sums for all of it
                const int w = env_i("OSS_STEPS", 0);
                for (size_t i = 0; i < p.size(); i += (size_t) w) {
                    int nn[TW];
                    const int m = (int) std::min<size_t>((size_t) w, p.size() - i);
                    e.verify(p.data() + i, m, nn), e.commit(m - 1), e.row0 = m - 1, nx = nn[m - 1];
                }
            } else nx = e.prefill(p.data(), (int) p.size(), nullptr);
            const double tr = ms(t0);
            if (df.is_open()) df.write((const char*) e.logits(0), VOCAB * 4);
            t0 = Clock::now();
            std::string out;
            int n = 0;
            e.t_win = e.t_draft = 0, e.n_win = e.n_draft = 0;
            for (bool on = true; on && n < greedy;) {
                int w[TW], y[TW], a = 0;
                w[0] = nx;
                const int m = e.draft(nx, std::min(TW - 1, spec), w + 1);
                e.verify(w, m + 1, y);
                while (a < m && w[a + 1] == y[a]) ++a;
                e.commit(a), nx = y[a];
                for (int j = 0; j <= a && on; ++j, ++n) out += (n ? "," : "") + std::to_string(w[j]), on = !e.is_eos(w[j]);
            }
            for (Card& d : e.k) {
                if (e.prof) std::fprintf(stderr, "card %d:", d.dev);
                for (auto& [n, v] : d.prof) std::fprintf(stderr, " %s %.2f ms / %ld = %.1f us;", n.c_str(), v.first, v.second, v.first / v.second * 1e3);
                if (e.prof) std::fprintf(stderr, "\n");
                d.prof.clear();
            }
            if (e.st_n[0])
                for (int w = 0; w < 3; ++w) std::fprintf(stderr, "windows of %d: %.2f different experts of %d picks\n", 2 << w, (double) e.st_d[w] / e.st_n[w], (2 << w) * TOPK), e.st_d[w] = e.st_n[w] = 0;
            const double tw = ms(t0);
            std::printf("%zu read %.1f tok/s, %d written %.1f tok/s (%ld windows of %.1f ms, %.2f tokens each; drafts %.1f ms a window): %s\n", p.size(), p.size() / tr * 1e3, n, n / tw * 1e3, e.n_win,
                        e.t_win / e.n_win, (double) n / e.n_win, e.t_draft / e.n_win, out.c_str());
            std::fflush(stdout);
        }
    } catch (const std::exception& x) {
        std::fprintf(stderr, "%s\n", x.what());
        return 1;
    }
    return 0;
}

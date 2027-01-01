// dense.cu: engine-dense 0.4.0 (1 Jan 2027), the dense models of the Qwen3.5 family (GGUF architecture qwen35, all matrices Q8_0; built for
// Qwen3.8-27B, or with DN_NVFLAGS for Qwen3.5-2B, 4B and FrogNano-4B) on two or three Pascal cards, or on one when it fits. Every layer on every card: a card has a share of the recurrent layers'
// heads, of the attention's key/value groups, of the hidden units and of the output's words; the parts are added card to card (P2P) twice a
// layer. The draft layer in the file (MTP) writes the drafts that a window checks together: the window reads the weights once for all of them.
// The serving protocol is engine-q4e's (q4e_serve.cpp), so the same server runs it.
//   dense --serve --native MODEL.gguf [--max-context N] [--spec K] [--lookup K] [--draft-vocab FILE]
//   dense --model MODEL.gguf --ids FILE [--greedy N] [--dump FILE] [--spec K] [--draft-vocab FILE]
// Settings: DN_CARDS=0,1,2 (after CUDA_VISIBLE_DEVICES), DN_CHUNK (2048), DN_KEEP_MIB (a card's memory left free, 300), DN_CTX, DN_TIME=1,
// DN_PROF=1, DN_DRAFT_MIN (0: the engine weighs a draft's chance against the time it adds; above 0: drafts go on while the
// product of their probabilities is above it), DN_DRAFTLOG=FILE (every window's chances and how many drafts held), DN_SNAPS (12: places to come back to)
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>

#include "gguf_min.hpp"
#include "q4e_serve.hpp"
#include "dn_kern.cuh"
#include "dn_pf.cuh"

namespace dn {
using pas::k_prod;
using q4e::GgufMin;
using q4e::GTensor;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
#define CU(x)                                                                                                                     \
    do {                                                                                                                          \
        const cudaError_t e_ = (x);                                                                                               \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("dense: ") + cudaGetErrorString(e_) + " at " #x);              \
    } while (0)
static int env_i(const char* n, int d) {
    const char* v = std::getenv(n);
    return v && *v ? std::atoi(v) : d;
}
static float env_f(const char* n, float d) {
    const char* v = std::getenv(n);
    return v && *v ? (float) std::atof(v) : d;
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
struct Layer {
    bool rec = false;
    Q8 in, out, gu, dn;   // the joined product of the layer's input, what goes back, gate and up in pairs, down
    float *n1 = nullptr, *n2 = nullptr;
    Gdn G{};
    Att A{};
};
constexpr int NSEG = 128;   // the most segments of a window's attention a group
constexpr int CTXMAX = 262144;

struct Card {
    int dev = 0, c = 0, h0 = 0, kc = 0, g0 = 0, gc = 0, u0 = 0, fc = 0, v0 = 0, vc = 0, d0 = 0, dc = 0, e0 = 0, ec = 0;
    cudaStream_t st = nullptr;
    std::vector<Layer> L;
    Q8 head, dhead, eh, ea, eb, mkv;   // the words; the draft layer's words, its joint of embedding and state (this card's rows; whole, by halves), its k | v
    float *nout = nullptr, *ne = nullptr, *nh = nullptr, *ns = nullptr;   // norms: the output's, the draft layer's of embedding, state and output
    float2* cs = nullptr;
    // a window's buffers
    float *x = nullptr, *y = nullptr, *p = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *gb = nullptr, *o = nullptr, *part = nullptr, *h = nullptr, *logit = nullptr;
    float *hr = nullptr, *mh = nullptr, *mc = nullptr, *mx = nullptr, *my = nullptr, *ml = nullptr;   // states by position; the draft layer's
    Seg* seg = nullptr;
    Piece *best = nullptr, *d_best = nullptr;
    unsigned long long* inbox[3] = {};
    Xch X;
    unsigned bits[XR] = {};   // the ready bits of the exchange's next use, a token a bit, by slot
    // a chunk's
    float *cx = nullptr, *cy = nullptr, *cp = nullptr, *cq = nullptr, *ck = nullptr, *cv = nullptr, *cgb = nullptr, *co = nullptr, *ch = nullptr, *cpart = nullptr, *cd = nullptr,
          *chd = nullptr, *ced = nullptr;
    int8_t *ci = nullptr, *chi = nullptr, *cei = nullptr;
    __half *chalf[2] = {}, *crecv[2][3] = {};   // [half layer]: a card may send the next half layer's sums while another still adds up this one's
    cudaStream_t xs = nullptr;                    // the copies to the other cards, beside the work
    cudaEvent_t ready[2][2] = {}, sent[2][2] = {};   // [half layer][part]: its sums are ready to go; they are there
    // the recurrent state in one piece: S of all layers, then raw, then hr; a copy of it made inside a chunk
    float *rs = nullptr, *rs2 = nullptr;
    size_t used = 0;
    // DN_PROF=1: an event after every launch, the time between them by kind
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
            if (!*evn[i]) continue;
            float t = 0;
            CU(cudaEventElapsedTime(&t, ev[i - 1], ev[i]));
            auto& a = prof[evn[i]];
            a.first += t, ++a.second;
        }
        en = 0;
    }
    char* slab = nullptr;
    size_t left = 0;
    template <class T>
    T* get(size_t n) {   // small pieces from slabs of 64 MiB
        const size_t b = (n * sizeof(T) + 512 + 255) & ~(size_t) 255, SL = (size_t) 64 << 20;
        used += b;
        char* r = nullptr;
        if (b >= SL / 4) {
            CU(cudaMalloc(&r, b));
            return (T*) r;
        }
        if (b > left) {
            CU(cudaMalloc(&slab, SL));
            left = SL;
        }
        r = slab, slab += b, left -= b;
        return (T*) r;
    }
};

// a thread a card: the launches side by side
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
        while (left_.load(std::memory_order_acquire) > 0) __builtin_ia32_pause();
        for (auto& e : err_)
            if (e) {
                std::exception_ptr x = e;
                e = nullptr;
                std::rethrow_exception(x);
            }
    }
private:
    void one(int i) {
        try { (*f_)(i); } catch (...) { err_[(size_t) i] = std::current_exception(); }
    }
    void loop(int i) {
        long seen = 0;
        while (true) {
            const auto t0 = Clock::now();
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (ms(t0) > 50.) std::this_thread::sleep_for(std::chrono::microseconds(50)); else __builtin_ia32_pause();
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

struct Best {
    int i = -1;
    float v = 0.f, p = 0.f;
};

class Engine : public q4e::ServeEngine {
public:
    int NC = 1, ctx = 0, CH = 2048;
    float eps = 1e-6f;
    std::vector<Card> k;
    std::vector<int> toks, eos, dvoc;   // dvoc: the draft layer's words (empty: no draft layer)
    const bool prof = env_i("DN_PROF", 0) != 0, timing = env_i("DN_TIME", 0) != 0;
    const float dmin = env_f("DN_DRAFT_MIN", 0.f);
    long n_draft = 0;
    double t_draft = 0, t_win = 0;
    long n_win = 0;

    Engine(const std::string& path, int want_ctx, const std::string& dv) : g(path) {
        const auto t0 = Clock::now();
        if (g.s("general.architecture") != "qwen35") throw std::runtime_error("dense: not a qwen35 file: " + g.s("general.architecture"));
        auto must = [&](const char* key, int64_t v) {
            if (g.i(std::string("qwen35.") + key) != v) throw std::runtime_error(std::string("dense: this build wants ") + key + " = " + std::to_string(v));
        };
        const bool nextn = g.has("qwen35.nextn_predict_layers") && g.i("qwen35.nextn_predict_layers") == 1;
        must("block_count", NL + (nextn ? 1 : 0)), must("embedding_length", N), must("feed_forward_length", FF), must("attention.head_count", KVG * HPG);
        must("attention.head_count_kv", KVG), must("attention.key_length", HD), must("ssm.group_count", NKH), must("ssm.time_step_rank", NVH);
        must("ssm.state_size", HS), must("ssm.conv_kernel", 4), must("full_attention_interval", 4), must("rope.dimension_count", ROT);
        eps = (float) g.f("qwen35.attention.layer_norm_rms_epsilon");
        if (nextn && !dv.empty()) {
            std::ifstream f(dv, std::ios::binary);
            for (int32_t w; f.read((char*) &w, 4);) dvoc.push_back(w);
            if (dvoc.empty()) throw std::runtime_error("dense: no draft words in " + dv);
        }
        std::vector<int> cards;
        const char* cv = std::getenv("DN_CARDS");
        if (cv && *cv) {
            std::stringstream ss(cv);
            for (std::string s; std::getline(ss, s, ',');) cards.push_back(std::stoi(s));
        } else {
            int n = 0;
            CU(cudaGetDeviceCount(&n));
            for (int i = 0; i < std::min(n, 3); ++i) cards.push_back(i);
        }
        NC = (int) cards.size();
        if (NC < 1 || NC > 3) throw std::runtime_error("dense: one, two or three cards");
        CH = std::min(4096, std::max(64, env_i("DN_CHUNK", 2048))) / 64 * 64;
        k.resize((size_t) NC);
        pool = std::make_unique<Pool>(NC);
        auto part = [&](int n, int c) { return n / NC + (c < n % NC ? 1 : 0); };
        int h0 = 0, g0 = 0, u0 = 0, v0 = 0, d0 = 0, e0 = 0;
        for (int c = 0; c < NC; ++c) {
            Card& d = k[(size_t) c];
            d.c = c, d.dev = cards[(size_t) c], d.L.resize((size_t) NL + 1);
            d.h0 = h0, d.kc = part(NKH, c), h0 += d.kc, d.g0 = g0, d.gc = part(KVG, c), g0 += d.gc;
            d.u0 = u0, d.fc = part(FF / 128, c) * 128, u0 += d.fc, d.e0 = e0, d.ec = part(N / 32, c) * 32, e0 += d.ec;
            d.v0 = v0, d.vc = std::min(VOCAB - v0, part((VOCAB + 1023) / 1024, c) * 1024), v0 += d.vc;
            const int dv_n = (int) dvoc.size();
            d.d0 = d0, d.dc = std::min(dv_n - d0, part((dv_n + 1023) / 1024, c) * 1024), d0 += d.dc;
            CU(cudaSetDevice(d.dev));
            CU(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking));
            CU(cudaStreamCreateWithFlags(&d.xs, cudaStreamNonBlocking));
            for (int j = 0; j < 4; ++j) { CU(cudaEventCreateWithFlags(&d.ready[j / 2][j % 2], cudaEventDisableTiming)); CU(cudaEventCreateWithFlags(&d.sent[j / 2][j % 2], cudaEventDisableTiming)); }
            for (int j = 0; j < NC; ++j)
                if (j != c) {
                    const cudaError_t e = cudaDeviceEnablePeerAccess(cards[(size_t) j], 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
                        throw std::runtime_error("dense: cards " + std::to_string(d.dev) + " and " + std::to_string(cards[(size_t) j]) + " do not reach each other's memory (P2P)");
                }
        }
        load();
        buffers();
        context(want_ctx);
        eos = {(int) g.i("tokenizer.ggml.eos_token_id")};
        if (g.has("tokenizer.ggml.eot_token_id")) eos.push_back((int) g.i("tokenizer.ggml.eot_token_id"));
        if (g.has("tokenizer.ggml.padding_token_id")) eos.push_back((int) g.i("tokenizer.ggml.padding_token_id"));
        std::fprintf(stderr, "dense: %d layers on %d card%s in %.1f s, %d positions, chunks of %d, %zu draft words\n", NL, NC, NC > 1 ? "s" : "", ms(t0) / 1e3, ctx, CH, dvoc.size());
        for (Card& d : k)
            std::fprintf(stderr, "dense: card %d: key heads %d-%d, K/V groups %d-%d, hidden units %d-%d, words %d-%d, %.2f GB\n", d.dev, d.h0, d.h0 + d.kc - 1, d.g0, d.g0 + d.gc - 1,
                         d.u0, d.u0 + d.fc - 1, d.v0, d.v0 + d.vc - 1, (double) d.used / 1e9);
    }

    // ------------------------------------------------------------------ the serving interface
    int vocab() const override { return VOCAB; }
    int max_context() const override { return ctx; }
    bool is_eos(int t) const override { return std::find(eos.begin(), eos.end(), t) != eos.end(); }
    int max_window() const override { return TW; }
    const std::vector<int>& tokens() const override { return toks; }
    // Going back: the keys and values stay where they are, the recurrent state cannot run backwards. It stands at sp and the updates of the last
    // window's tokens are still there, so any place from sp on is free; before it, the nearest copy of the state at or before p
    int rewind(int p) override {
        p = std::max(p, 0);
        if (p >= (int) toks.size()) return (int) toks.size();
        if (p < sp) {
            int b = -1;
            for (size_t i = 0; i < snaps.size(); ++i)
                if (snaps[i].pos >= 0 && snaps[i].pos <= p && (b < 0 || snaps[i].pos > snaps[(size_t) b].pos)) b = (int) i;
            p = b < 0 ? 0 : snaps[(size_t) b].pos;
            for (Card& d : k) {
                CU(cudaSetDevice(d.dev));
                if (b < 0) CU(cudaMemsetAsync(d.rs, 0, rs_bytes(d), d.st));
                else CU(cudaMemcpyAsync(d.rs, snaps[(size_t) b].m[d.c], rs_bytes(d), cudaMemcpyHostToDevice, d.st));
            }
            if (b >= 0) snaps[(size_t) b].use = ++clock_;
            sp = p;
        }
        for (Snap& s : snaps)
            if (s.pos > p) s.pos = -1;
        toks.resize((size_t) p), mp = std::min(mp, p);
        return p;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& done) override {
        int next = -1;
        for (int i = 0; i < n;) {
            int m = std::min(CH, n - i);
            const bool last = i + m == n;
            if (m <= TW && last) {
                int nx[TW];
                window(ids + i, m, nx);
                next = nx[m - 1], row0 = m - 1;
                toks.insert(toks.end(), ids + i, ids + i + m);
            } else {
                // a place to come back to: 8 tokens before the prompt's end (the next prompt often differs in its last words), and every 8,192
                const int pos = (int) toks.size();
                const int at = last ? (m > 8 ? m - 8 : 0) : (pos + m) / 8192 > pos / 8192 ? (pos + m) / 8192 * 8192 - pos - 1 : -1;
                next = chunk(ids + i, m, last, at);
                toks.insert(toks.end(), ids + i, ids + i + m);
                if (at >= 0) snap(pos + at);
            }
            i += m;
            if (done && !done(i) && !last) return -1;
        }
        return next;
    }
    void verify(const int* win, int n, int* next) override {
        const auto t0 = Clock::now();
        window(win, n, next);
        pend.assign(win, win + n), row0 = 0;
        const double t = ms(t0);
        t_win += t, ++n_win, w_ms = t;
        base = 0.8 * base + 0.2 * t / cost[shape(n)];
        if (shape(n) > 1) cost[shape(n)] = std::max(1., 0.95 * cost[shape(n)] + 0.05 * t / base);
    }
    void commit(int a) override {
        toks.insert(toks.end(), pend.begin(), pend.begin() + a + 1);
        r_tok = 0.95 * r_tok + a + 1, r_ms = 0.95 * r_ms + w_ms + d_ms, d_ms = 0;
        if (!chance.empty() && pend.size() == chance.size() + 1) {
            for (float c : chance) h_all = 0.98 * h_all + c;
            for (size_t i = 0; i < chance.size(); ++i) h_ok = 0.98 * h_ok + ((int) i < a ? 1. : 0.);
            hold = std::min(1.5, std::max(0.3, h_ok / h_all));
            if (dlog) {
                std::fprintf(dlog, "%d %.1f %.4f %.3f %.1f", a, w_ms, r_tok / r_ms, hold, base);
                for (float c : chance) std::fprintf(dlog, " %.3f", c);
                std::fprintf(dlog, "\n"), std::fflush(dlog);
            }
        }
        chance.clear();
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
    // up to n tokens after `last`: the draft layer reads the pairs (token, the state before it) of the text it has not seen, then goes on from
    // its own states. A draft is worth its place when the chance that it holds (the product of the probabilities so far, times how often such a
    // chance came true lately) brings more tokens than the time it adds would have brought at the present speed
    int draft(int last, int n, int* out) override {
        chance.clear();
        if (dvoc.empty() || n < 1) return 0;
        const auto t0 = Clock::now();
        const int e = (int) toks.size();
        if (e + n >= ctx) return 0;
        flush(TW - 1);
        int ids[TW], c = 0;
        for (int p = mp; p < e; ++p) ids[c++] = toks[(size_t) p];
        ids[c++] = last;
        Best b = mtp(ids, c, mp, false, true);
        mp = e + 1;
        int m = 0;
        float pr = 1.f, lastp = 1.f;
        const double rate = r_tok / r_ms, one = 1.2;   // one: another step of the draft layer, ms
        auto adds = [&](int k) { return base * (cost[shape(k + 1)] - cost[shape(k)]) * (k == 6 ? 0.5 : 1.); };   // the k-th draft's own time (7 comes with 8)
        while (true) {
            pr *= b.p, lastp = b.p;
            if (dmin > 0.f ? pr < dmin : pr * hold < rate * adds(m + 1)) break;
            chance.push_back(pr), out[m++] = b.i;
            if (m == n || (dmin <= 0.f && pr * lastp * hold < rate * (adds(m + 1) + one))) break;
            b = mtp(&out[m - 1], 1, e + m, true, true);
        }
        d_ms = ms(t0), t_draft += d_ms, n_draft += m;
        return m;
    }
    std::string info() const override { return "cards=" + std::to_string(NC); }

    // ------------------------------------------------------------------ a window of n <= TW tokens at the conversation's end
    static int shape(int n) { return n <= 6 ? n : 8; }   // (a window of 7 as one of 8)
    void window(const int* ids, int n, int* next) {
        const int pos = (int) toks.size();
        if (pos + n > ctx) throw std::runtime_error("dense: the context is full");
        flush(0);
        const int T = shape(n);
        for (int t = 0; t < T; ++t) embed(ids[std::min(t, n - 1)], emb + (size_t) t * N);
        const unsigned xc0 = xc;
        pool->run([&](int c) {
            Card& d = k[(size_t) c];
            CU(cudaSetDevice(d.dev));
            switch (T) {
                case 1: win<1>(d, pos, n, xc0); break;
                case 2: win<2>(d, pos, n, xc0); break;
                case 3: win<3>(d, pos, n, xc0); break;
                case 4: win<4>(d, pos, n, xc0); break;
                case 5: win<5>(d, pos, n, xc0); break;
                case 6: win<6>(d, pos, n, xc0); break;
                default: win<8>(d, pos, n, xc0);
            }
            CU(cudaStreamSynchronize(d.st));
            if (prof) d.marks();
        });
        xc += (unsigned) (2 * NL), sp = pos;
        for (int t = 0; t < n; ++t) next[t] = word(t, false).i;
    }
    // row t of the pieces: the best word of all cards and its probability
    Best word(int t, bool dr) const {
        Best b;
        double s = 0;
        b.v = -INFINITY;
        for (const Card& d : k) {
            const int np = ((dr ? d.dc : d.vc) + 1023) / 1024;
            for (int j = 0; j < np; ++j) {
                const Piece& x = d.best[(size_t) t * np + j];
                if (x.v > b.v) s *= std::exp((double) b.v - x.v), b.v = x.v, b.i = x.i;
                s += x.s * std::exp((double) x.v - b.v);
            }
        }
        b.p = (float) (1. / s);
        if (dr) b.i = dvoc[(size_t) b.i];
        return b;
    }
    template <int T>
    static constexpr int RW = T == 8 ? 2 : 4;   // rows a warp of the products
    template <int T, int EPI = 0>
    void prod(Card& d, const Q8& w, const float* x, int ldx, float* y, int ldy, const char* what) {
        constexpr int R = RW<T>;
        k_prod<T, R, EPI><<<(w.rows + 8 * R - 1) / (8 * R), 256, 0, d.st>>>(w.q, w.s, w.cols, w.rows, x, ldx, nullptr, y, ldy);
        if (prof) d.mark(what);
    }
    // n query tokens from pos against the keys below k1; QW NQ NG query rows (att.cuh), at least HPG n
    template <int QW, int NQ, int NR, int NG>
    void att_run(Card& d, const Att& A, const float* q, const float* p, float* o, int pos, int n, int k1, int NGr = NG) {
        const int tiles = (k1 + ATILE - 1) / ATILE, L = (tiles + NSEG - 1) / NSEG, ns = (tiles + L - 1) / L;
        k_att<HD, HPG, QW, NQ, NR><<<dim3((ns + NR - 1) / NR, NGr, d.gc), 64 * NQ * NR, 0, d.st>>>(q, d.gc, A.K, A.V, A.cap, k1, 0, L, pos, n, ns, d.seg);
        k_att_out<HD, HPG><<<dim3(d.gc * HPG, n), HD, 0, d.st>>>(d.seg, ns, QW * NQ * NGr, d.gc, nullptr, p, GROWS, o);
        if (prof) d.mark("w att");
    }
    void att(Card& d, const Att& A, const float* q, const float* p, float* o, int pos, int n, int k1) {
        switch (n) {
            case 1: att_run<6, 1, 2, 1>(d, A, q, p, o, pos, n, k1); break;
            case 2: att_run<6, 2, 2, 1>(d, A, q, p, o, pos, n, k1); break;
            case 3: att_run<6, 3, 1, 1>(d, A, q, p, o, pos, n, k1); break;
            case 4: att_run<6, 4, 1, 1>(d, A, q, p, o, pos, n, k1); break;
            case 5: att_run<10, 3, 1, 1>(d, A, q, p, o, pos, n, k1); break;
            case 6: att_run<6, 3, 1, 2>(d, A, q, p, o, pos, n, k1); break;
            default: att_run<6, 4, 1, 2>(d, A, q, p, o, pos, n, k1);
        }
    }
    void join(Card& d, int T, unsigned xk, float* x, const float* nw, float* y) {
        const int s = (int) (xk % XR);
        d.bits[s] ^= (1u << T) - 1u;
        k_join<<<T, 1024, 0, d.st>>>(d.part, d.X, s, d.bits[s], x, nw, y, eps);
    }
    template <int T>
    void win(Card& d, int pos, int n, unsigned x) {
        if (prof) d.mark("");
        k_norm<<<T, 1024, 0, d.st>>>(d_emb, d.x, d.L[0].n1, d.y, N, eps);
        if (prof) d.mark("w start");
        for (int l = 0; l < NL; ++l) {
            Layer& L = d.L[(size_t) l];
            prod<T>(d, L.in, d.y, N, d.p, L.in.rows, L.rec ? "w in, recurrent" : "w in, attention");
            if (L.rec) {
                k_gdn_in<<<dim3(d.kc, n), 128, 0, d.st>>>(L.G, d.p, n, pos, eps, d.q, d.k, d.v, d.gb);
                k_gdn_run<true><<<dim3(VPK * d.kc, 4), 256, 0, d.st>>>(L.G, d.q, d.k, d.v, d.gb, sp, pos, n, d.o, nullptr, -1);
                k_gdn_keep<<<dim3((2 + VPK) * d.kc * HS / 256, n), 256, 0, d.st>>>(L.G, d.p, 0, n, pos);
                k_gdn_out<<<dim3(VPK * d.kc, n), 128, 0, d.st>>>(L.G, d.p, d.o, eps);
                if (prof) d.mark("w state");
            } else {
                k_att_in<<<n * d.gc * (HPG + 2), 256, 0, d.st>>>(L.A, d.p, n, pos, d.cs, eps, d.q, false);
                if (prof) d.mark("w att_in");
                att(d, L.A, d.q, d.p, d.o, pos, n, pos + n);
            }
            prod<T>(d, L.out, d.o, L.out.cols, d.part, N, "w out");
            join(d, T, x++, d.x, L.n2, d.y);
            if (prof) d.mark("w join1");
            prod<T, 2>(d, L.gu, d.y, N, d.h, d.fc, "w gate up");
            prod<T>(d, L.dn, d.h, d.fc, d.part, N, "w down");
            join(d, T, x++, d.x, l + 1 < NL ? d.L[(size_t) l + 1].n1 : d.nout, d.y);
            if (prof) d.mark("w join2");
        }
        prod<T>(d, d.head, d.y, N, d.logit, d.vc, "w words");
        const int np = (d.vc + 1023) / 1024;
        k_best<<<dim3(np, n), 256, 0, d.st>>>(d.logit, d.vc, d.v0, np, d.d_best);
        if (!dvoc.empty()) k_ring<<<dim3(N / 256, n), 256, 0, d.st>>>(d.y, d.hr, pos, true);
        if (prof) d.mark("w best");
    }

    // ------------------------------------------------------------------ the draft layer. Position p's pair: the token at p and the state after p - 1
    void flush(int leave) {   // pairs of the text not read yet, all but `leave` of them: keys and values only
        if (dvoc.empty()) return;
        while ((int) toks.size() - mp > leave) {
            const int c = std::min(TW, (int) toks.size() - mp - leave);
            int ids[TW];
            for (int i = 0; i < c; ++i) ids[i] = toks[(size_t) (mp + i)];
            mtp(ids, c, mp, false, false);
            mp += c;
        }
    }
    // chain: the state before is the layer's own last one (one pair); words: the last pair's word, else keys and values only
    Best mtp(const int* ids, int n, int pos, bool chain, bool words) {
        const int T = shape(n);
        for (int t = 0; t < T; ++t) embed(ids[std::min(t, n - 1)], emb + (size_t) t * N);
        const unsigned xc0 = xc;
        pool->run([&](int c) {
            Card& d = k[(size_t) c];
            CU(cudaSetDevice(d.dev));
            switch (T) {
                case 1: mt<1>(d, n, pos, chain, words, xc0); break;
                case 2: mt<2>(d, n, pos, chain, words, xc0); break;
                case 3: mt<3>(d, n, pos, chain, words, xc0); break;
                case 4: mt<4>(d, n, pos, chain, words, xc0); break;
                case 5: mt<5>(d, n, pos, chain, words, xc0); break;
                case 6: mt<6>(d, n, pos, chain, words, xc0); break;
                default: mt<8>(d, n, pos, chain, words, xc0);
            }
            CU(cudaStreamSynchronize(d.st));   // (without words too: the embeddings' place is free after it)
            if (prof) d.marks();
        });
        xc += words ? 3 : 1;
        return words ? word(0, true) : Best{};
    }
    template <int T>
    void mt(Card& d, int n, int pos, bool chain, bool words, unsigned x) {
        Layer& L = d.L[(size_t) NL];
        if (prof) d.mark("");
        if (chain) CU(cudaMemcpyAsync(d.mh, d.my, N * 4, cudaMemcpyDeviceToDevice, d.st));
        else k_ring<<<dim3(N / 256, T), 256, 0, d.st>>>(d.mh, d.hr, pos - 1 + RING, false);
        k_norm<<<T, 1024, 0, d.st>>>(d_emb, nullptr, d.ne, d.mc, 2 * N, eps);
        k_norm<<<T, 1024, 0, d.st>>>(d.mh, nullptr, d.nh, d.mc + N, 2 * N, eps);
        CU(cudaMemsetAsync(d.part, 0, (size_t) T * N * 4, d.st));
        CU(cudaMemsetAsync(d.mx, 0, (size_t) T * N * 4, d.st));
        prod<T>(d, d.eh, d.mc, 2 * N, d.part + d.e0, N, "d joint");
        join(d, T, x++, d.mx, L.n1, d.my);
        if (!words) {
            prod<T>(d, d.mkv, d.my, N, d.p, d.mkv.rows, "d k v");
            k_att_in<<<n * d.gc * (HPG + 2), 256, 0, d.st>>>(L.A, d.p, n, pos, d.cs, eps, d.q, true);
            if (prof) d.mark("d rest");
            return;
        }
        prod<T>(d, L.in, d.my, N, d.p, L.in.rows, "d in");
        k_att_in<<<n * d.gc * (HPG + 2), 256, 0, d.st>>>(L.A, d.p, n, pos, d.cs, eps, d.q, false);
        const size_t r = (size_t) (n - 1);   // the last pair alone goes on
        att(d, L.A, d.q + r * L.out.cols, d.p + r * L.in.rows, d.o, pos + n - 1, 1, pos + n);
        prod<1>(d, L.out, d.o, L.out.cols, d.part, N, "d out");
        join(d, 1, x++, d.mx + r * N, L.n2, d.my);
        prod<1, 2>(d, L.gu, d.my, N, d.h, d.fc, "d gate up");
        prod<1>(d, L.dn, d.h, d.fc, d.part, N, "d down");
        join(d, 1, x++, d.mx + r * N, d.ns, d.my);
        prod<1>(d, d.dhead, d.my, N, d.ml, d.dc, "d words");
        const int np = (d.dc + 1023) / 1024;
        k_best<<<dim3(np, 1), 256, 0, d.st>>>(d.ml, d.dc, d.d0, np, d.d_best);
        if (prof) d.mark("d rest");
    }

    // ------------------------------------------------------------------ a chunk of T tokens, layer by layer on all cards; the last token's word when wanted.
    // at >= 0: a copy of the recurrent state as it is before token `at`, in rs2
    template <class F>
    void all(F&& f) {
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            f(d);
        }
    }
    // a chunk goes through the layers in two parts of tokens, the second half a layer behind the first: while the cards exchange one part's sums they
    // work on the other
    struct Part {
        int t0, n, i;   // tokens t0 .. t0 + n - 1 of the chunk; its number
    };
    void give(Card& d, const Part& s, int hl) {   // this card's sums of the part, in 16 bits, on their way to the others
        if (NC == 1) return;
        const size_t o = (size_t) s.t0 * N, z = (size_t) s.n * N;
        k_half<<<(int) ((z + 65535) / 65536), 256, 0, d.st>>>(d.cpart + o, d.chalf[hl] + o, z);
        CU(cudaEventRecord(d.ready[hl][s.i], d.st));
        CU(cudaStreamWaitEvent(d.xs, d.ready[hl][s.i], 0));
        for (int j = 0; j < NC; ++j)
            if (j != d.c) CU(cudaMemcpyAsync(k[(size_t) j].crecv[hl][d.c] + o, d.chalf[hl] + o, z * 2, cudaMemcpyDeviceToDevice, d.xs));
        CU(cudaEventRecord(d.sent[hl][s.i], d.xs));
        if (prof) d.mark("r half");
    }
    void take(Card& d, const Part& s, int hl, const float* nw) {   // the parts together: x += the sums, y = its norm
        const size_t o = (size_t) s.t0 * N;
        const __half* p[3] = {nullptr, nullptr, nullptr};
        if (NC > 1) {
            for (int j = 0; j < NC; ++j) {
                if (j != d.c) CU(cudaStreamWaitEvent(d.st, k[(size_t) j].sent[hl][s.i], 0));
                p[j] = (j == d.c ? d.chalf[hl] : d.crecv[hl][j]) + o;
            }
            if (prof) d.mark("r others");
        }
        k_pf_join<<<s.n, 1024, 0, d.st>>>(d.cpart + o, p[0], p[1], p[2], d.cx + o, nw, d.cy + o, eps);
        if (prof) d.mark("r join");
    }
    void i8(Card& d, const float* x, int K, int T, int8_t* q, float* s) {
        k_i8<<<dim3((K + 255) / 256, T), 256, 0, d.st>>>(x, K, K, q, s);
        if (prof) d.mark("r i8");
    }
    template <int EPI = 0>
    void mat(Card& d, const Q8& w, int T, const int8_t* xq, const float* xd, float* y, const char* what) {
        k_g8<EPI><<<dim3(4, (w.rows + 63) / 64, (T + 255) / 256), 128, 0, d.st>>>(w.q, w.s, w.cols, w.rows, T, xq, xd, y);
        if (prof) d.mark(what);
    }
    int chunk(const int* ids, int T, bool last, int at) {
        const int pos = (int) toks.size();
        if (pos + T > ctx) throw std::runtime_error("dense: the context is full");
        const auto t0 = Clock::now();
        flush(0);
        par(T, [&](int t) { embed(ids[t], cemb + (size_t) t * N); }, 8);
        const bool dr = !dvoc.empty();
        all([&](Card& d) {
            if (prof) d.mark("");
            CU(cudaMemcpyAsync(d.cx, cemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, d.st));
            if (dr) {   // the embeddings for the draft layer, kept as whole numbers till the end
                k_norm<<<T, 1024, 0, d.st>>>(d.cx, nullptr, d.ne, d.cy, N, eps);
                i8(d, d.cy, N, T, d.cei, d.ced);
            }
            k_norm<<<T, 1024, 0, d.st>>>(d.cx, nullptr, d.L[0].n1, d.cy, N, eps);
            if (at >= 0) CU(cudaMemcpyAsync(d.rs2 + (d.hr - d.rs), d.hr, (size_t) RING * N * 4, cudaMemcpyDeviceToDevice, d.st));
            if (prof) d.mark("r start");
        });
        Part P[2] = {{0, T, 0}, {T, 0, 1}};
        if (NC > 1 && T >= 256) P[0].n = P[1].t0 = (T / 2 + 63) / 64 * 64, P[1].n = T - P[0].n;
        const int np = P[1].n ? 2 : 1;
        auto first = [&](Card& d, int l, const Part& s) {   // the layer's recurrent or attention half
            Layer& L = d.L[(size_t) l];
            const int n = s.n, ps = pos + s.t0;
            i8(d, d.cy + (size_t) s.t0 * N, N, n, d.ci, d.cd);
            mat(d, L.in, n, d.ci, d.cd, d.cp, "r in");
            if (L.rec) {
                const int as = at >= s.t0 && at < s.t0 + n ? at - s.t0 : -1, blk = (2 + VPK) * d.kc * HS / 256;
                Gdn C = L.G;
                C.raw = d.rs2 + (L.G.raw - d.rs);
                if (as >= 0) CU(cudaMemcpyAsync(C.raw, L.G.raw, (size_t) RING * (2 + VPK) * d.kc * HS * 4, cudaMemcpyDeviceToDevice, d.st));   // the older tokens' rows
                k_gdn_in<<<dim3(d.kc, n), 128, 0, d.st>>>(L.G, d.cp, n, ps, eps, d.cq, d.ck, d.cv, d.cgb);
                if (prof) d.mark("r gdn in");
                k_gdn_run<false><<<dim3(VPK * d.kc, 4), 256, 0, d.st>>>(L.G, d.cq, d.ck, d.cv, d.cgb, s.i ? ps : sp, ps, n, d.co, d.rs2 + (L.G.S - d.rs), as);
                if (prof) d.mark("r gdn run");
                if (as > 0) {
                    const int a0 = std::max(0, as - 8);
                    k_gdn_keep<<<dim3(blk, as - a0), 256, 0, d.st>>>(C, d.cp, a0, as, ps);
                }
                const int a0 = std::max(0, n - 8);
                k_gdn_keep<<<dim3(blk, n - a0), 256, 0, d.st>>>(L.G, d.cp, a0, n, ps);
                k_gdn_out<<<dim3(VPK * d.kc, n), 128, 0, d.st>>>(L.G, d.cp, d.co, eps);
                if (prof) d.mark("r gdn out");
            } else {
                k_att_in<<<n * d.gc * (HPG + 2), 256, 0, d.st>>>(L.A, d.cp, n, ps, d.cs, eps, d.cq, false);
                if (prof) d.mark("r att in");
                const int k1 = ps + n, NG = (n * HPG + 23) / 24, tiles = (k1 + ATILE - 1) / ATILE;   // blocks of 4 tokens; few tokens: the keys in pieces too
                const int most = std::min((int) ((size_t) std::max(NSEG * TW, CH + 4) * HPG / (size_t) (NG * 24)), std::max(1, 240 / (NG * d.gc))), Ls = (tiles + most - 1) / most, ns = (tiles + Ls - 1) / Ls;
                k_att<HD, HPG, 6, 4, 1><<<dim3(ns, NG, d.gc), 256, 0, d.st>>>(d.cq, d.gc, L.A.K, L.A.V, L.A.cap, k1, 0, Ls, ps, n, ns, d.seg);
                k_att_out<HD, HPG><<<dim3(d.gc * HPG, n), HD, 0, d.st>>>(d.seg, ns, NG * 24, d.gc, nullptr, d.cp, GROWS, d.co);
                if (prof) d.mark("r att");
            }
            i8(d, d.co, L.out.cols, n, d.ci, d.cd);
            mat(d, L.out, n, d.ci, d.cd, d.cpart + (size_t) s.t0 * N, "r out");
            give(d, s, 0);
        };
        auto second = [&](Card& d, int l, const Part& s) {   // its hidden units
            Layer& L = d.L[(size_t) l];
            take(d, s, 0, L.n2);
            i8(d, d.cy + (size_t) s.t0 * N, N, s.n, d.ci, d.cd);
            mat<2>(d, L.gu, s.n, d.ci, d.cd, d.ch, "r gate up");
            i8(d, d.ch, d.fc, s.n, d.chi, d.chd);
            mat(d, L.dn, s.n, d.chi, d.chd, d.cpart + (size_t) s.t0 * N, "r down");
            give(d, s, 1);
        };
        for (int l = 0; l <= NL; ++l) {   // (all cards give a half layer before any takes it: the events waited for are recorded)
            for (int i = 0; i < np; ++i) all([&](Card& d) {
                if (l) take(d, P[i], 1, l < NL ? d.L[(size_t) l].n1 : d.nout);
                if (l < NL) first(d, l, P[i]);
            });
            if (l < NL) for (int i = 0; i < np; ++i) all([&](Card& d) { second(d, l, P[i]); });
        }
        if (dr)   // the draft layer's keys and values: pair j is token j and the state after the token before it
            all([&](Card& d) {
                Layer& L = d.L[(size_t) NL];
                k_ring<<<dim3(N / 256, 1), 256, 0, d.st>>>(d.mh, d.hr, pos - 1 + RING, false);
                k_norm<<<1, 1024, 0, d.st>>>(d.mh, nullptr, d.nh, d.cx, N, eps);
                if (T > 1) k_norm<<<T - 1, 1024, 0, d.st>>>(d.cy, nullptr, d.nh, d.cx + N, N, eps);
                i8(d, d.cx, N, T, d.ci, d.cd);
                mat(d, d.ea, T, d.cei, d.ced, d.cx, "r draft");
                mat<1>(d, d.eb, T, d.ci, d.cd, d.cx, "r draft");
                k_norm<<<T, 1024, 0, d.st>>>(d.cx, nullptr, L.n1, d.cpart, N, eps);
                i8(d, d.cpart, N, T, d.ci, d.cd);
                mat(d, d.mkv, T, d.ci, d.cd, d.cp, "r draft");
                k_att_in<<<T * d.gc * (HPG + 2), 256, 0, d.st>>>(L.A, d.cp, T, pos, d.cs, eps, d.cq, true);
                auto keep = [&](float* hr, int t) { CU(cudaMemcpyAsync(hr + (size_t) ((pos + t) & (RING - 1)) * N, d.cy + (size_t) t * N, N * 4, cudaMemcpyDeviceToDevice, d.st)); };
                if (at > 0) keep(d.rs2 + (d.hr - d.rs), at - 1);
                keep(d.hr, T - 1);
                if (prof) d.mark("r draft");
            });
        int next = -1;
        if (last) {
            all([&](Card& d) {
                prod<1>(d, d.head, d.cy + (size_t) (T - 1) * N, N, d.logit, d.vc, "w words");
                const int np = (d.vc + 1023) / 1024;
                k_best<<<dim3(np, 1), 256, 0, d.st>>>(d.logit, d.vc, d.v0, np, d.d_best);
            });
        }
        all([&](Card& d) { CU(cudaStreamSynchronize(d.st)); if (prof) d.marks(); });
        if (last) next = word(0, false).i, row0 = 0;
        sp = pos + T, mp = pos + T;
        if (timing) std::fprintf(stderr, "dense: chunk of %d at %d: %.1f ms (%.0f tok/s)\n", T, pos, ms(t0), T / ms(t0) * 1e3);
        return next;
    }
    int row0 = 0;

private:
    GgufMin g;
    std::unique_ptr<Pool> pool;
    float *emb = nullptr, *d_emb = nullptr, *cemb = nullptr;
    const GTensor* te = nullptr;
    std::vector<int> pend;
    // what decides how many drafts a window gets: a window's time (base: one token's; cost: times that, by tokens), the speed of late, how often drafts held
    double base = 50., cost[TW + 1] = {0., 1., 1.04, 1.10, 1.16, 1.22, 1.40, 0., 1.75}, r_tok = 40., r_ms = 1000., w_ms = 0., d_ms = 0., hold = 1., h_ok = 20., h_all = 20.;
    std::vector<float> chance;
    std::FILE* dlog = std::getenv("DN_DRAFTLOG") ? std::fopen(std::getenv("DN_DRAFTLOG"), "a") : nullptr;
    std::vector<float> host;
    unsigned xc = 0;
    int sp = 0, mp = 0;   // the recurrent state's position; the draft layer's keys and values stand below mp

    // ---- copies of the recurrent state in the machine's memory
    struct Snap {
        int pos = -1;
        long use = 0;
        char* m[3] = {};
    };
    std::vector<Snap> snaps;
    long clock_ = 0;
    static size_t rs_s(const Card& d) { return (size_t) (NL - NL / 4) * VPK * d.kc * HS * HS; }                        // the states, floats
    static size_t rs_bytes(const Card& d) { return (rs_s(d) + (size_t) (NL - NL / 4) * RING * (2 + VPK) * d.kc * HS + (size_t) RING * N) * 4; }
    void snap(int pos) {   // rs2 to a place of its own: a free one, a new one, or the one longest not used
        const int most = std::max(2, env_i("DN_SNAPS", 12));
        for (Snap& s : snaps)
            if (s.pos == pos) return;
        int b = -1;
        for (size_t i = 0; i < snaps.size(); ++i)
            if (snaps[i].pos < 0) b = (int) i;
        if (b < 0 && (int) snaps.size() < most) {
            b = (int) snaps.size();
            snaps.emplace_back();
            for (Card& d : k) CU(cudaHostAlloc(&snaps[(size_t) b].m[d.c], rs_bytes(d), cudaHostAllocPortable));
        }
        if (b < 0) {
            b = 0;
            for (size_t i = 1; i < snaps.size(); ++i)
                if (snaps[i].use < snaps[(size_t) b].use) b = (int) i;
        }
        Snap& s = snaps[(size_t) b];
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            CU(cudaMemcpyAsync(s.m[d.c], d.rs2, rs_bytes(d), cudaMemcpyDeviceToHost, d.st));
        }
        for (Card& d : k) CU(cudaStreamSynchronize(d.st));
        s.pos = pos, s.use = ++clock_;
    }

    // ------------------------------------------------------------------ loading
    const GTensor& ten(int l, const char* n) { return g.t("blk." + std::to_string(l) + "." + n); }
    template <class T>
    T* put(Card& d, const std::vector<T>& v) {
        T* p = d.get<T>(v.size());
        CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    static void want(const GTensor& t, uint32_t type) {
        if (t.type != type) throw std::runtime_error("dense: " + t.name + " has type " + std::to_string(t.type) + ", this engine wants " + std::to_string(type));
    }
    std::vector<float> f32(const GTensor& t) {
        want(t, q4e::G_F32);
        return std::vector<float>((const float*) t.data, (const float*) t.data + t.nbytes / 4);
    }
    struct Span { int a, b; };
    static uint16_t f16(float x) {   // to the nearest half, ties to even; x >= 0 and finite
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const int e = (int) (u >> 23) - 112;
        if (e >= 31) throw std::runtime_error("dense: a weight is too large for a scale of 16 bits");
        uint32_t m = (u & 0x7fffff) | 0x800000;
        const int cut = e > 0 ? 13 : 14 - e;
        if (cut > 24) return 0;
        const uint32_t half = 1u << (cut - 1), rest = m & ((1u << cut) - 1);
        m >>= cut;
        m += rest > half || (rest == half && (m & 1));
        return (uint16_t) (e > 0 ? ((uint32_t) (e - 1) << 10) + m : m);
    }
    // a small matrix the file keeps in floats (the gates of some quantizations), cut to Q8_0 as llama-quantize does
    static void block8(const float* x, uint8_t* p) {
        float top = 0;
        for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(x[i]));
        const float d = top / 127, id = d > 0 ? 1 / d : 0;
        const uint16_t h = f16(d);
        std::memcpy(p, &h, 2);
        for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) std::lround(x[i] * id);
    }
    struct Row { const GTensor* t; int r; };
    // the named rows of Q8_0 tensors, of each the columns in the spans (multiples of 32), stored up to a multiple of 64 rows
    Q8 q8(Card& d, const std::vector<Row>& rows, const std::vector<Span>& cols) {
        Q8 o;
        o.rows = (int) rows.size();
        for (auto& c : cols) o.cols += c.b - c.a;
        const size_t R = (size_t) (o.rows + 63) / 64 * 64;
        for (auto& r : rows)
            if (r.t->type != q4e::G_F32 || r.t->n_dims != 2) want(*r.t, q4e::G_Q8_0);
        std::vector<int8_t> q(R * (size_t) o.cols);
        std::vector<uint16_t> s(R * (size_t) o.cols / 32);
        par((o.rows + 255) / 256, [&](int j) {
            for (int r = j * 256; r < std::min(o.rows, j * 256 + 256); ++r) {
                const GTensor& t = *rows[(size_t) r].t;
                const uint8_t* p = t.data + (size_t) rows[(size_t) r].r * ((size_t) t.ne[0] / 32 * 34);
                std::vector<uint8_t> cut;
                if (t.type == q4e::G_F32) {
                    cut.resize((size_t) t.ne[0] / 32 * 34);
                    const float* x = (const float*) t.data + (size_t) rows[(size_t) r].r * (size_t) t.ne[0];
                    for (size_t i = 0; i < (size_t) t.ne[0] / 32; ++i) block8(x + i * 32, &cut[i * 34]);
                    p = cut.data();
                }
                size_t b = 0;
                for (auto& c : cols)
                    for (int x = c.a / 32; x < c.b / 32; ++x, ++b) {
                        std::memcpy(&s[(size_t) r * (size_t) (o.cols / 32) + b], p + (size_t) x * 34, 2);
                        std::memcpy(&q[(size_t) r * (size_t) o.cols + b * 32], p + (size_t) x * 34 + 2, 32);
                    }
            }
        });
        o.q = put(d, q), o.s = put(d, s);
        return o;
    }
    static void add(std::vector<Row>& v, const GTensor& t, int a, int b) {
        for (int r = a; r < b; ++r) v.push_back({&t, r});
    }
    void load() {
        te = &g.t("token_embd.weight");
        want(*te, q4e::G_Q8_0);
        const auto t0 = Clock::now();
        const GTensor* own = nullptr;
        try { own = &g.t("output.weight"); } catch (const std::exception&) {}
        const GTensor& out = own ? *own : *te;   // Qwen3.5-2B and 4B have no matrix of their own for the words: it is the embeddings'
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            d.nout = put(d, f32(g.t("output_norm.weight")));
            std::vector<Row> r;
            add(r, out, d.v0, d.v0 + d.vc);
            d.head = q8(d, r, {{0, N}});
            if (dvoc.empty()) continue;
            r.clear();
            for (int j = d.d0; j < d.d0 + d.dc; ++j) r.push_back({&out, dvoc[(size_t) j]});
            d.dhead = q8(d, r, {{0, N}});
            const GTensor& eh = ten(NL, "nextn.eh_proj.weight");
            r.clear(), add(r, eh, d.e0, d.e0 + d.ec);
            d.eh = q8(d, r, {{0, 2 * N}});
            r.clear(), add(r, eh, 0, N);
            d.ea = q8(d, r, {{0, N}}), d.eb = q8(d, r, {{N, 2 * N}});
            d.ne = put(d, f32(ten(NL, "nextn.enorm.weight"))), d.nh = put(d, f32(ten(NL, "nextn.hnorm.weight"))), d.ns = put(d, f32(ten(NL, "nextn.shared_head_norm.weight")));
        }
        for (Card& d : k) {   // the recurrent state in one piece
            CU(cudaSetDevice(d.dev));
            d.rs = d.get<float>(rs_bytes(d) / 4), d.rs2 = d.get<float>(rs_bytes(d) / 4);
            CU(cudaMemset(d.rs, 0, rs_bytes(d)));
            d.hr = d.rs + rs_bytes(d) / 4 - (size_t) RING * N;
        }
        for (int l = 0; l < NL + (dvoc.empty() ? 0 : 1); ++l) {
            const bool rec = l < NL && (l + 1) % 4 != 0;
            const int rl = l - l / 4;   // the recurrent layers' own count
            for (Card& d : k) {
                CU(cudaSetDevice(d.dev));
                Layer& L = d.L[(size_t) l];
                L.rec = rec;
                L.n1 = put(d, f32(ten(l, "attn_norm.weight"))), L.n2 = put(d, f32(ten(l, "post_attention_norm.weight")));
                std::vector<Row> r;
                std::vector<Span> c;
                if (rec) {
                    const GTensor &qkv = ten(l, "attn_qkv.weight"), &z = ten(l, "attn_gate.weight"), &be = ten(l, "ssm_beta.weight"), &al = ten(l, "ssm_alpha.weight");
                    const int a = d.h0, b = d.h0 + d.kc, HK = NKH * HS;
                    std::vector<int> ch;   // the convolution's channels here
                    for (int m = 0; m < 2 + VPK; ++m) add(r, qkv, m * HK + a * HS, m * HK + b * HS);
                    for (auto& x : r) ch.push_back(x.r);
                    for (int j = 0; j < VPK; ++j) add(r, z, j * HK + a * HS, j * HK + b * HS), c.push_back({j * HK + a * HS, j * HK + b * HS});
                    for (int j = 0; j < VPK; ++j) add(r, be, j * NKH + a, j * NKH + b);
                    for (int j = 0; j < VPK; ++j) add(r, al, j * NKH + a, j * NKH + b);
                    L.out = q8(d, rows_of(ten(l, "ssm_out.weight"), 0, N), c);
                    const std::vector<float> cw = f32(ten(l, "ssm_conv1d.weight")), sa = f32(ten(l, "ssm_a")), dt = f32(ten(l, "ssm_dt.bias"));
                    std::vector<float> w, wa, wd;
                    for (int x : ch) w.insert(w.end(), cw.begin() + x * 4, cw.begin() + x * 4 + 4);
                    for (int j = 0; j < VPK; ++j) wa.insert(wa.end(), sa.begin() + j * NKH + a, sa.begin() + j * NKH + b), wd.insert(wd.end(), dt.begin() + j * NKH + a, dt.begin() + j * NKH + b);
                    Gdn& G = L.G;
                    G.kc = d.kc, G.conv = put(d, w), G.a = put(d, wa), G.dt = put(d, wd), G.nrm = put(d, f32(ten(l, "ssm_norm.weight")));
                    G.S = d.rs + (size_t) rl * VPK * d.kc * HS * HS, G.raw = d.rs + rs_s(d) + (size_t) rl * RING * (2 + VPK) * d.kc * HS;
                    G.pk = d.get<float>((size_t) RING * d.kc * HS), G.pd = d.get<float>((size_t) RING * VPK * d.kc * HS), G.pg = d.get<float>((size_t) RING * VPK * d.kc);
                } else {
                    const GTensor &q = ten(l, "attn_q.weight"), &kk = ten(l, "attn_k.weight"), &v = ten(l, "attn_v.weight");
                    std::vector<Row> kv;
                    for (int j = d.g0; j < d.g0 + d.gc; ++j)
                        add(r, q, j * HPG * 2 * HD, (j + 1) * HPG * 2 * HD), add(r, kk, j * HD, (j + 1) * HD), add(r, v, j * HD, (j + 1) * HD), add(kv, kk, j * HD, (j + 1) * HD), add(kv, v, j * HD, (j + 1) * HD);
                    if (l == NL) d.mkv = q8(d, kv, {{0, N}});
                    L.out = q8(d, rows_of(ten(l, "attn_output.weight"), 0, N), {{d.g0 * HPG * HD, (d.g0 + d.gc) * HPG * HD}});
                    L.A.gc = d.gc, L.A.qn = put(d, f32(ten(l, "attn_q_norm.weight"))), L.A.kn = put(d, f32(ten(l, "attn_k_norm.weight")));
                }
                L.in = q8(d, r, {{0, N}});
                r.clear();
                const GTensor &gt = ten(l, "ffn_gate.weight"), &up = ten(l, "ffn_up.weight");
                for (int u = d.u0; u < d.u0 + d.fc; ++u) r.push_back({&gt, u}), r.push_back({&up, u});
                L.gu = q8(d, r, {{0, N}});
                L.dn = q8(d, rows_of(ten(l, "ffn_down.weight"), 0, N), {{d.u0, d.u0 + d.fc}});
            }
            if (l % 16 == 15) std::fprintf(stderr, "dense: layers 0-%d loaded (%.0f s)\n", l, ms(t0) / 1e3);
        }
    }
    static std::vector<Row> rows_of(const GTensor& t, int a, int b) {
        std::vector<Row> r;
        add(r, t, a, b);
        return r;
    }
    template <class T>
    static T* pinned(size_t n, T** dv = nullptr) {
        T* p = nullptr;
        CU(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset((void*) p, 0, n * sizeof(T));
        if (dv) *dv = p;   // (unified addressing: the same pointer on every card)
        return p;
    }
    void buffers() {
        CU(cudaSetDevice(k[0].dev));
        emb = pinned<float>((size_t) TW * N, &d_emb), cemb = pinned<float>((size_t) CH * N);
        const size_t C = (size_t) CH;
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            const size_t pw = (size_t) std::max(d.kc * RROWS, d.gc * GROWS), qw = (size_t) std::max(d.kc * HS, d.gc * HPG * HD), ow = (size_t) std::max(VPK * d.kc * HS, d.gc * HPG * HD);
            d.x = d.get<float>(TW * N), d.y = d.get<float>(TW * N), d.part = d.get<float>(TW * N), d.p = d.get<float>(TW * pw), d.q = d.get<float>(TW * qw), d.o = d.get<float>(TW * ow);
            d.k = d.get<float>((size_t) TW * d.kc * HS), d.v = d.get<float>((size_t) TW * VPK * d.kc * HS), d.gb = d.get<float>((size_t) TW * VPK * d.kc * 2);
            d.h = d.get<float>((size_t) TW * d.fc), d.logit = d.get<float>((size_t) TW * d.vc), d.seg = d.get<Seg>((size_t) d.gc * std::max(NSEG * HPG * TW, (CH + 4) * HPG));
            d.mh = d.get<float>(TW * N), d.mc = d.get<float>(TW * 2 * N), d.mx = d.get<float>(TW * N), d.my = d.get<float>(TW * N), d.ml = d.get<float>((size_t) d.dc + 1);
            d.best = pinned<Piece>((size_t) TW * (VOCAB / 1024 + 2), &d.d_best);
            d.X.c = d.c, d.X.nc = NC;
            if (NC > 1) {
                unsigned long long* b = d.get<unsigned long long>((size_t) 3 * XR * TW * N);
                CU(cudaMemset(b, 0, (size_t) 3 * XR * TW * N * 8));
                for (int j = 0; j < 3; ++j) d.inbox[j] = b + (size_t) j * XR * TW * N;
            }
            d.cx = d.get<float>(C * N), d.cy = d.get<float>(C * N), d.cpart = d.get<float>(C * N), d.cp = d.get<float>(C * pw);
            d.cq = d.get<float>(C * qw), d.ck = d.get<float>(C * d.kc * HS), d.cv = d.get<float>(C * VPK * d.kc * HS), d.cgb = d.get<float>(C * VPK * d.kc * 2), d.co = d.get<float>(C * ow);
            d.ch = d.get<float>(C * d.fc);
            const size_t ki = (size_t) std::max(N, (int) ow);
            d.ci = d.get<int8_t>(C * ki), d.cd = d.get<float>(C * ki / 32), d.chi = d.get<int8_t>(C * d.fc), d.chd = d.get<float>(C * d.fc / 32);
            if (!dvoc.empty()) d.cei = d.get<int8_t>(C * N), d.ced = d.get<float>(C * N / 32);
            for (int j = 0; j < NC; ++j)
                if (j != d.c) d.crecv[0][j] = d.get<__half>(C * N), d.crecv[1][j] = d.get<__half>(C * N);
            if (NC > 1) d.chalf[0] = d.get<__half>(C * N), d.chalf[1] = d.get<__half>(C * N);
        }
        for (Card& d : k)
            for (int j = 0; j < NC; ++j)
                if (j != d.c) d.X.send[j] = k[(size_t) j].inbox[d.c], d.X.recv[j] = d.inbox[j];
    }
    void context(int want) {
        const size_t keep = (size_t) env_i("DN_KEEP_MIB", 300) << 20;
        const int na = NL / 4 + (dvoc.empty() ? 0 : 1);
        int n = std::min(CTXMAX, std::max(want, 1024)) / ATILE * ATILE;
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            size_t fr = 0, tot = 0;
            CU(cudaMemGetInfo(&fr, &tot));
            while (n >= 1024 && (size_t) n * ((size_t) na * d.gc * HD * 4 + ROT / 2 * 8) + keep > fr) n -= ATILE;
        }
        ctx = n;
        if (ctx < 1024) throw std::runtime_error("dense: no room for a context of 1,024 positions beside the model");
        if (ctx < want) std::fprintf(stderr, "dense: %d positions asked, %d fit\n", want, ctx);
        const double base = g.f("qwen35.rope.freq_base");
        std::vector<float2> cs((size_t) ctx * (ROT / 2));
        par(ctx / 64, [&](int j) {
            for (int p = j * 64; p < j * 64 + 64; ++p)
                for (int i = 0; i < ROT / 2; ++i) {
                    const double a = p * std::pow(base, -2.0 * i / ROT);
                    cs[(size_t) p * (ROT / 2) + i] = make_float2((float) std::cos(a), (float) std::sin(a));
                }
        });
        for (Card& d : k) {
            CU(cudaSetDevice(d.dev));
            d.cs = put(d, cs);
            for (int l = 3; l <= NL; l += l == NL - 1 ? 1 : 4) {
                if (l == NL && dvoc.empty()) break;
                Att& A = d.L[(size_t) l].A;
                A.cap = ctx, A.K = d.get<__half>((size_t) d.gc * ctx * HD), A.V = d.get<__half>((size_t) d.gc * ctx * HD);
                CU(cudaMemset(A.K, 0, (size_t) d.gc * ctx * HD * 2));   // (a step reads whole tiles: what stands past the text must be numbers)
                CU(cudaMemset(A.V, 0, (size_t) d.gc * ctx * HD * 2));
            }
        }
    }
    void embed(int id, float* o) {
        const uint8_t* p = te->data + (size_t) id * (N / 32 * 34);
        for (int b = 0; b < NB; ++b) {
            uint16_t s;
            std::memcpy(&s, p + 34 * b, 2);
            const float d = h2f(s);
            const int8_t* q = (const int8_t*) p + 34 * b + 2;
            for (int i = 0; i < 32; ++i) o[32 * b + i] = d * q[i];
        }
    }
    static float h2f(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
        if (e == 0) return (s ? -1.f : 1.f) * (float) m * 5.9604644775390625e-8f;
        const uint32_t u = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | m << 13;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
};
}  // namespace dn

int main(int argc, char** argv) {
    using namespace dn;
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
    if (q4e::wants_serve(argc, argv)) {
        int code = 1;
        try {
            q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
            Engine e(a.model, a.max_ctx, a.spec > 0 ? a.draft_vocab : "");
            a.spec = std::min(a.spec, TW - 1), a.lookup = std::min(a.lookup, TW - 1);
            code = q4e::serve(e, a);
        } catch (const std::exception& x) {
            std::printf("ERR %s\n", x.what());
            std::fprintf(stderr, "dense serve: %s\n", x.what());
        }
        std::fflush(stdout);
        std::_Exit(code);
    }
    std::string model, ids, dump, dv;
    int greedy = 32, spec = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i + 1];
        else if (a == "--ids") ids = argv[i + 1];
        else if (a == "--greedy") greedy = std::atoi(argv[i + 1]);
        else if (a == "--dump") dump = argv[i + 1];
        else if (a == "--spec") spec = std::atoi(argv[i + 1]);
        else if (a == "--draft-vocab") dv = argv[i + 1];
        else return std::fprintf(stderr, "unknown option %s\n", argv[i]), 1;
    }
    try {   // one line of ids a prompt: read, then written on; the reply's ids and the speeds. --dump: the prompt's last logits, f32, a prompt after another
        Engine e(model, env_i("DN_CTX", 32768), spec > 0 ? dv : "");
        std::ifstream f(ids);
        std::ofstream df;
        if (!dump.empty()) df.open(dump, std::ios::binary);
        const int steps = env_i("DN_STEPS", 0);   // the prompt by windows of this many tokens, not by chunks: a check of one path against the other
        for (std::string line; std::getline(f, line);) {
            std::vector<int> p;
            std::stringstream ss(line);
            for (std::string s; std::getline(ss, s, ',');) p.push_back(std::stoi(s));
            if (p.empty()) continue;
            e.rewind(0);
            auto t0 = Clock::now();
            int t = -1;
            if (steps) {
                for (size_t i = 0; i < p.size(); i += (size_t) steps) {
                    int nx[TW];
                    const int m = (int) std::min(p.size() - i, (size_t) steps);
                    e.verify(p.data() + i, m, nx), e.commit(m - 1), t = nx[m - 1], e.row0 = m - 1;
                }
            } else t = e.prefill(p.data(), (int) p.size(), nullptr);
            const double tr = ms(t0);
            if (df.is_open()) df.write((const char*) e.logits(0), (size_t) VOCAB * 4);
            std::vector<int> o{t};
            e.t_win = e.t_draft = 0, e.n_win = e.n_draft = 0;
            t0 = Clock::now();
            while ((int) o.size() < greedy && !e.is_eos(o.back())) {
                int w[TW], nx[TW], a = 0;
                w[0] = o.back();
                const int n = 1 + (spec ? e.draft(w[0], std::min(spec, TW - 1), w + 1) : 0);
                e.verify(w, n, nx);
                while (a < n - 1 && nx[a] == w[a + 1]) ++a;
                e.commit(a);
                for (int i = 0; i < a; ++i) o.push_back(w[i + 1]);
                o.push_back(nx[a]);
            }
            const double tw = ms(t0);
            std::printf("%zu read %.1f tok/s, %zu written %.1f tok/s", p.size(), (double) p.size() / tr * 1e3, o.size(), (double) (o.size() - 1) / tw * 1e3);
            if (e.n_win) std::printf(" (%ld windows of %.1f ms, %.2f tokens each; drafts %.1f ms a window)", e.n_win, e.t_win / e.n_win, (double) (o.size() - 1) / e.n_win, e.t_draft / e.n_win);
            std::printf(": ");
            for (size_t i = 0; i < o.size(); ++i) std::printf("%d%s", o[i], i + 1 < o.size() ? "," : "\n");
            std::fflush(stdout);
            if (e.prof)
                for (Card& d : e.k) {
                    std::fprintf(stderr, "card %d:", d.dev);
                    for (auto& x : d.prof) std::fprintf(stderr, " %s %.2f ms / %ld = %.1f us;", x.first.c_str(), x.second.first, x.second.second, x.second.first / x.second.second * 1e3);
                    std::fprintf(stderr, "\n");
                    d.prof.clear();
                }
        }
    } catch (const std::exception& x) {
        std::fprintf(stderr, "%s\n", x.what());
        return 1;
    }
    std::fflush(stdout);
    std::_Exit(0);
}

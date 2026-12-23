// dflash_host.hpp 0.1.0: a DFlash draft model beside an engine (dflash.cuh says what it is): its file, its share on every card, its passes.
// Included by an engine's source inside its namespace, after the engine's cards. CU() is the engine's error check.
#pragma once

template <int N, int KVG, int HPG, int HD, int B, class Eng, class Card>
class DFlash {
public:
    static constexpr int GQ = HPG * HD, GR = GQ + 2 * HD, RW = B > 4 ? 2 : 4;
    struct Mat {
        int8_t* q = nullptr;
        uint16_t* s = nullptr;
        int rows = 0, cols = 0;
    };
    struct Lay {
        Mat qkv, out, gu, dn;
        float *bqkv = nullptr, *bout = nullptr, *n1 = nullptr, *n2 = nullptr, *qn = nullptr;
    };
    struct Part {
        int g0 = 0, gc = 0, u0 = 0, fc = 0;
        std::vector<Lay> L;
        std::vector<Mat> tap;   // the matrix fc by the layers it reads
        Mat kv;                 // every layer's key and value rows, for the context
        float *bkv = nullptr, *kn = nullptr, *hn = nullptr, *nout = nullptr, *zero = nullptr;
        float *acc = nullptr, *w1 = nullptr, *w2 = nullptr, *cacc = nullptr;
        float *x = nullptr, *y = nullptr, *p = nullptr, *q = nullptr, *o = nullptr, *h = nullptr, *part = nullptr, *logit = nullptr;
        ASeg<HD>* seg = nullptr;
        BestP *tmp = nullptr, *best = nullptr;   // best: in the host's memory
        __half *K = nullptr, *V = nullptr;
    };
    GgufMin g;
    Eng& e;
    int NL = 0, FF = 0, NC = 0, block = 0, mask = 0, SW = 2048, cap = 4096;
    float eps = 1e-5f;
    std::vector<int> layers;   // the big model's layers whose output it reads
    std::vector<Part> P;

    DFlash(const std::string& path, Eng& en, int cards) : g(path), e(en), NC(cards) {
        auto bad = [&](const std::string& s) { throw std::runtime_error("dflash: " + s); };
        if (g.s("general.architecture") != "dflash") bad("not a DFlash file: " + path);
        auto i = [&](const char* k) { return (int) g.i(std::string("dflash.") + k); };
        if (i("embedding_length") != N || i("attention.head_count") != KVG * HPG || i("attention.head_count_kv") != KVG || i("attention.key_length") != HD) bad("this engine wants another shape");
        if (g.find("selector_hidden.weight")) bad("a DFlash 2 file: not supported yet");
        NL = i("block_count"), FF = i("feed_forward_length"), block = i("block_size"), mask = (int) g.i("tokenizer.ggml.mask_token_id"), eps = (float) g.f("dflash.attention.layer_norm_rms_epsilon");
        for (int64_t l : g.ia("dflash.target_layers")) layers.push_back((int) l - 1);
        if (const char* v = std::getenv("DFLASH_WINDOW")) SW = std::max(128, std::atoi(v));
        cap = (SW + 1024 + 2047) / 2048 * 2048;
        P.resize((size_t) NC);
        int g0 = 0, u0 = 0;
        for (int c = 0; c < NC; ++c) {
            Part& p = P[(size_t) c];
            p.g0 = g0, p.gc = (KVG * (c + 1) + NC - 1) / NC - g0, g0 += p.gc;
            p.u0 = u0, p.fc = FF / 32 * (c + 1) / NC * 32 - u0, u0 += p.fc;
        }
    }
    size_t bytes(int CH) const {   // of a card's memory, at most
        size_t w = 0;
        for (int l = 0; l < NL; ++l)
            for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}) w += ten(l, n).nbytes;
        return w * (size_t) ((KVG + NC - 1) / NC) / KVG + layers.size() * N * N * 34 / 32 + (size_t) NL * ((KVG + NC - 1) / NC) * ((size_t) cap * HD * 4 + 2 * HD * N * 2) + (size_t) CH * N * 4 + ((size_t) 96 << 20);
    }
    void load() {
        for (int c = 0; c < NC; ++c) {
            Card& d = e.k[(size_t) c];
            Part& p = P[(size_t) c];
            CU(cudaSetDevice(d.dev));
            const int g1 = p.g0 + p.gc;
            p.L.resize((size_t) NL);
            std::vector<Row> kv;
            std::vector<float> bkv, kn;
            for (int l = 0; l < NL; ++l) {
                Lay& L = p.L[(size_t) l];
                std::vector<Row> r = rows(ten(l, "attn_q"), p.g0 * GQ, g1 * GQ), k = rows(ten(l, "attn_k"), p.g0 * HD, g1 * HD), v = rows(ten(l, "attn_v"), p.g0 * HD, g1 * HD), gu;
                r.insert(r.end(), k.begin(), k.end()), r.insert(r.end(), v.begin(), v.end());
                kv.insert(kv.end(), k.begin(), k.end()), kv.insert(kv.end(), v.begin(), v.end());
                L.qkv = mat(d, r, 0, N);
                std::vector<float> b = bias(l, "attn_q", p.g0 * GQ, g1 * GQ), bk = bias(l, "attn_k", p.g0 * HD, g1 * HD), bv = bias(l, "attn_v", p.g0 * HD, g1 * HD);
                b.insert(b.end(), bk.begin(), bk.end()), b.insert(b.end(), bv.begin(), bv.end());
                bkv.insert(bkv.end(), bk.begin(), bk.end()), bkv.insert(bkv.end(), bv.begin(), bv.end());
                L.bqkv = e.put(d, b), L.bout = e.put(d, bias(l, "attn_output", 0, N));
                L.out = mat(d, rows(ten(l, "attn_output"), 0, N), p.g0 * GQ, g1 * GQ);
                for (int u = p.u0; u < p.u0 + p.fc; ++u) gu.push_back({&ten(l, "ffn_gate"), u}), gu.push_back({&ten(l, "ffn_up"), u});
                L.gu = mat(d, gu, 0, N), L.dn = mat(d, rows(ten(l, "ffn_down"), 0, N), p.u0, p.u0 + p.fc);
                L.n1 = e.put(d, vec(ten(l, "attn_norm"))), L.n2 = e.put(d, vec(ten(l, "ffn_norm"))), L.qn = e.put(d, vec(ten(l, "attn_q_norm")));
                const std::vector<float> n = vec(ten(l, "attn_k_norm"));
                kn.insert(kn.end(), n.begin(), n.end());
            }
            p.kv = mat(d, kv, 0, N), p.bkv = e.put(d, bkv), p.kn = e.put(d, kn), p.zero = e.put(d, std::vector<float>((size_t) N));
            p.hn = e.put(d, vec(g.t("enc.output_norm.weight"))), p.nout = e.put(d, vec(g.t("output_norm.weight")));
            for (size_t j = 0; j < layers.size(); ++j) p.tap.push_back(mat(d, rows(g.t("fc.weight"), 0, N), (int) j * N, (int) (j + 1) * N));
        }
    }
    void buffers(int CH) {
        for (int c = 0; c < NC; ++c) {
            Card& d = e.k[(size_t) c];
            Part& p = P[(size_t) c];
            CU(cudaSetDevice(d.dev));
            for (float** f : {&p.acc, &p.w1, &p.w2, &p.x, &p.y, &p.part}) *f = d.template get<float>((size_t) B * N);
            p.cacc = d.template get<float>((size_t) CH * N);
            p.p = d.template get<float>((size_t) B * std::max(p.gc * GR, p.kv.rows)), p.q = d.template get<float>((size_t) B * p.gc * GQ), p.o = d.template get<float>((size_t) B * p.gc * GQ);
            p.h = d.template get<float>((size_t) B * p.fc), p.logit = d.template get<float>((size_t) B * d.vc);
            p.seg = d.template get<ASeg<HD>>((size_t) p.gc * segs(p.gc) * HPG * B), p.tmp = d.template get<BestP>((size_t) B * (d.vc / 1024 + 1));
            CU(cudaHostAlloc(&p.best, B * sizeof(BestP), cudaHostAllocPortable | cudaHostAllocMapped));
            p.K = d.template get<__half>((size_t) NL * p.gc * cap * HD), p.V = d.template get<__half>((size_t) NL * p.gc * cap * HD);
            CU(cudaMemset(p.K, 0, (size_t) NL * p.gc * cap * HD * 2));
            CU(cudaMemset(p.V, 0, (size_t) NL * p.gc * cap * HD * 2));
        }
    }
    int at(int l) const { return (int) (std::find(layers.begin(), layers.end(), l) - layers.begin()); }   // layers.size(): not read
    // ---- a window's states: after layer l, x [T][N]; then the n first rows become the context's at pos
    template <int T>
    void tap(Card& d, int l, const float* x) {
        const size_t j = (size_t) at(l);
        if (j == layers.size()) return;
        Part& p = P[(size_t) d.c];
        if (j == 0) prod<T, 0>(d, p.tap[0], x, N, nullptr, p.acc, N);
        else prod<T, 1>(d, p.tap[j], x, N, nullptr, p.acc, N);
        if (d.p_on) d.mark("d tap");
    }
    template <int T>
    void close(Card& d, int pos, int n) {
        Part& p = P[(size_t) d.c];
        k_start<<<T, 960, 0, d.st>>>(p.acc, p.w1, p.hn, p.w2, eps);
        prod<T, 0>(d, p.kv, p.w2, N, p.bkv, p.p, p.kv.rows);
        k_dfl_heads<HD><<<dim3(NL * p.gc * 2, n), HD, 0, d.st>>>(p.p, NL, p.gc, 0, pos, d.cs, nullptr, p.kn, eps, nullptr, p.K, p.V, cap);
        if (d.p_on) d.mark("d close");
    }
    // ---- the block after the token at pos (its row and the masks' are in emb): one pass; best[1 .. B - 1]: the guesses. x: the exchange's next slot
    void run(Card& d, const float* emb, int pos, unsigned x) {
        Part& p = P[(size_t) d.c];
        const int gc = p.gc, k1 = pos + B, tiles = std::min((k1 + ATILE - 1) / ATILE, (SW - 1 + B + ATILE - 1) / ATILE + 1), most = segs(gc), per = (tiles + most - 1) / most, ns = (tiles + per - 1) / per;
        if (d.p_on) d.mark("");
        k_start<<<B, 960, 0, d.st>>>(emb, p.x, p.L[0].n1, p.y, eps);
        for (int l = 0; l < NL; ++l) {
            Lay& L = p.L[(size_t) l];
            __half *K = p.K + (size_t) l * gc * cap * HD, *V = p.V + (size_t) l * gc * cap * HD;
            prod<B, 0>(d, L.qkv, p.y, N, L.bqkv, p.p, L.qkv.rows);
            k_dfl_heads<HD><<<dim3(gc * (HPG + 2), B), HD, 0, d.st>>>(p.p, 1, gc, HPG, pos, d.cs, L.qn, p.kn + l * HD, eps, p.q, K, V, cap);
            if (d.p_on) d.mark("d qkv");
            k_att<HD, HPG, 8, 2, 1><<<dim3(ns, B * HPG / 16, gc), 128, 0, d.st>>>(p.q, gc, K, V, cap, k1, SW, per, k1 - 1, B, ns, p.seg);   // (from k1 - 1: every place sees the whole block)
            k_att_out<HD, HPG><<<dim3(gc * HPG, B), HD, 0, d.st>>>(p.seg, ns, B * HPG, gc, nullptr, nullptr, 0, p.o);
            if (d.p_on) d.mark("d att");
            prod<B, 0>(d, L.out, p.o, gc * GQ, nullptr, p.part, N);
            e.template join<B>(d, p.part, x++, L.bout, p.x, L.n2, p.y, eps);
            if (d.p_on) d.mark("d out");
            prod<B, 2>(d, L.gu, p.y, N, nullptr, p.h, p.fc);
            if (d.p_on) d.mark("d gu");
            prod<B, 0>(d, L.dn, p.h, p.fc, nullptr, p.part, N);
            e.template join<B>(d, p.part, x++, p.zero, p.x, l + 1 < NL ? p.L[(size_t) l + 1].n1 : p.nout, p.y, eps);
            if (d.p_on) d.mark("d dn");
        }
        k_prod<B - 1, RW><<<(d.vc + 8 * RW - 1) / (8 * RW), 256, 0, d.st>>>(d.head.q, d.head.s, N, d.vc, p.y + N, N, nullptr, p.logit, d.vc);
        k_dfl_best<<<dim3((d.vc + 1023) / 1024, B - 1), 256, 0, d.st>>>(p.logit, d.vc, p.tmp);
        k_dfl_best_all<<<B - 1, 32, 0, d.st>>>(p.tmp, (d.vc + 1023) / 1024, d.v0, p.best + 1);
        if (d.p_on) d.mark("d head");
    }
    // guess i (1 .. B - 1) and its probability, once the cards are done
    std::pair<int, float> guess(int i) const {
        BestP b = P[0].best[i];
        double s = 0;
        for (const Part& p : P)
            if (p.best[i].v > b.v) b = p.best[i];
        for (const Part& p : P) s += p.best[i].s * std::exp((double) p.best[i].v - b.v);
        return {b.i, (float) (1. / s)};
    }
private:
    struct Row { const GTensor* t; int r; };
    static int segs(int gc) { return std::max(1, 120 / (gc * (B * HPG / 16))); }
    const GTensor& ten(int l, const char* n) const { return g.t("blk." + std::to_string(l) + "." + n + ".weight"); }
    static std::vector<Row> rows(const GTensor& t, int a, int b) {
        std::vector<Row> r;
        for (int i = a; i < b; ++i) r.push_back({&t, i});
        return r;
    }
    static std::vector<float> vec(const GTensor& t) {
        if (t.type != q4e::G_F32) throw std::runtime_error("dflash: " + t.name + " is not f32");
        return std::vector<float>((const float*) t.data, (const float*) t.data + t.nbytes / 4);
    }
    std::vector<float> bias(int l, const char* n, int a, int b) const {
        const GTensor* t = g.find("blk." + std::to_string(l) + "." + n + ".bias");
        if (!t) return std::vector<float>((size_t) (b - a));
        const std::vector<float> v = vec(*t);
        return std::vector<float>(v.begin() + a, v.begin() + b);
    }
    static Mat mat(Card& d, const std::vector<Row>& r, int c0, int c1) {   // columns [c0, c1) of these rows
        const int cols = c1 - c0, nb = cols / 32;
        std::vector<int8_t> q(r.size() * (size_t) cols);
        std::vector<uint16_t> s(r.size() * (size_t) nb);
        par((int) (r.size() + 255) / 256, [&](int j) {
            for (size_t i = (size_t) j * 256; i < std::min(r.size(), (size_t) (j + 1) * 256); ++i)
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = r[i].t->data + (size_t) r[i].r * ((size_t) r[i].t->ne[0] / 32 * 34) + (size_t) (c0 / 32 + b) * 34;
                    std::memcpy(&s[i * (size_t) nb + (size_t) b], p, 2), std::memcpy(&q[i * (size_t) cols + (size_t) b * 32], p + 2, 32);
                }
        });
        if (r[0].t->type != q4e::G_Q8_0) throw std::runtime_error("dflash: " + r[0].t->name + " is not Q8_0");
        return Mat{Eng::put(d, q), Eng::put(d, s), (int) r.size(), cols};
    }
    template <int T, int EPI>
    static void prod(Card& d, const Mat& m, const float* x, int ldx, const float* b, float* y, int ldy) {
        constexpr int R = T > 4 ? 2 : 4;
        k_prod<T, R, EPI><<<(m.rows + 8 * R - 1) / (8 * R), 256, 0, d.st>>>(m.q, m.s, m.cols, m.rows, x, ldx, b, y, ldy);
    }
};

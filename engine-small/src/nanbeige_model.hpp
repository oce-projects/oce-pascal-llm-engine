// nanbeige_model.hpp: Nanbeige4.3-3B (GGUF architecture nanbeige, the Q8_0 file) for engine-small: its file, its memory, a step of writing and a chunk of reading.
// The 22 layers are gone through twice; between the two the state goes through the model's last norm. The second time has keys and values of its own
#pragma once
#include "nb_kern.cuh"
#include "sm_core.hpp"

namespace sm {
struct Layer {
    Q8 in, out, gu, dn;   // the joined product; what goes back; gate and up in pairs, down
    float *n1 = nullptr, *n2 = nullptr;
};
class Model : public Core {
public:
    static constexpr const char *NAME = "Nanbeige4.3-3B", *ARCH = "nanbeige";
    static constexpr bool DRAFTS = false;                 // no draft layer
    static constexpr int LOOPS = 1;                       // not for a chat to choose: always twice
    static constexpr int per(int) { return 1; }           // pages for every PG positions: a page has both times
    static double guess(int, int t) { return COST[t]; }
    static constexpr bool FREE = true;                    // nothing but keys: a chat can go back to any position
    static constexpr int KEYS0 = 2048;                    // not used: reading goes over all the keys at once
    static constexpr size_t TAIL = 16;                    // floats a chat keeps: none is needed
    static constexpr double COST[MAXB + 1] = {0, 25.3, 26.1, 26.8, 27.8, 30.1, 32.0, 37.9, 44.9};   // a step of 1 .. 8 tokens, ms, measured on a P40

protected:
    using Core::Core;
    std::vector<Layer> L;
    int nrec = 0, natt = NL * TURNS, CHUNK = 0, KEYS = 0;
    size_t mjobs = 0, CST = 0;
    float* nout = nullptr;
    float2* cs = nullptr;
    float *st, *x, *y, *part, *p, *o, *qd, *hid, *xd, *sel, *ja, *jsu, *jmx;
    int8_t *q, *xi;
    int2* rg;
    int *ids, *pgs;
    Tok* tk;
    Seg* sg;
    AJob* jobs;
    float *hist = nullptr, *my = nullptr;

    bool drafts_on() const { return false; }
    float* last(int, int) const { return nullptr; }
    std::vector<Guess> pairs(const std::vector<Pair>&) { return {}; }

    void memory(int slots, int& ctx, bool back) {   // back: a step can be given back in part, which costs nothing here
        ctx = std::min(ctx, (int) g.i("nanbeige.context_length"));
        cs = get<float2>((size_t) ctx * (ROT / 2));
        k_rope<<<(ctx * (ROT / 2) + 255) / 256, 256, 0, s>>>(cs, ctx, g.f("nanbeige.rope.freq_base"));
        CST = TAIL, st = get<float>((size_t) slots * CST), hist = back ? st : nullptr;
        const size_t T = CHUNK, W = std::max(FD, DQ);
        x = get<float>(T * N), y = get<float>(T * N), part = get<float>(T * N), p = get<float>(T * RATT), q = get<int8_t>(T * DQ), qd = get<float>(T * DQ / 32), o = get<float>(T * DQ), hid = get<float>(T * FD);
        xi = get<int8_t>(T * W), xd = get<float>(T * W / 32);
        tk = get<Tok>(T), sg = get<Seg>(MAXB), ids = get<int>(T);
        logit = get<float>((size_t) MAXB * VOCAB), sel = get<float>((size_t) MAXB * N);
        top = get<unsigned long long>((size_t) MAXB * TB * TOPN), over = get<int>(1);
        pgs = get<int>(ctx / PG + 2);
        mjobs = (size_t) MAXB * ((ctx + AKEYS - 1) / AKEYS);   // every token of a step may look at a whole context
        jobs = get<AJob>(mjobs), rg = get<int2>(MAXB), ja = get<float>(mjobs * DQ), jsu = get<float>(mjobs * QH), jmx = get<float>(mjobs * QH);
    }
    // the end of a layer: x += part; y: what the next begins from
    void join(int l, int T) {
        const bool end = l + 1 == NL * TURNS, turn = !end && (l + 1) % NL == 0;
        k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, end || turn ? nout : L[(size_t) ((l + 1) % NL)].n1, y);
        if (turn) std::swap(x, y), k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);   // the state itself is what the norm gives
    }
    // ---- a step of writing: T tokens, of one chat or of several; every chat's own come one after the other
    template <int T>
    void step(const Work& W) {
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(ids, W.I.data(), W.I.size()), up(jobs, W.J.data(), W.J.size()), up(rg, W.R.data(), W.R.size());
        const int nj = (int) W.J.size();
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("w start");
        for (int l = 0; l < NL * TURNS; ++l) {
            Layer& A = L[(size_t) (l % NL)];
            few<T>(A.in, y, N, p, RATT, "w in");
            k_nq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, cs, q, qd, at(l));
            mark("w queries");
            k_nq_att<<<dim3(KVG, nj), 256, 0, s>>>(jobs, q, qd, at(l), ja, jsu, jmx);
            mark("w attention");
            k_nq_out<<<dim3(QH, T), VD, 0, s>>>(rg, ja, jsu, jmx, o);
            mark("w att. together");
            few<T>(A.out, o, DQ, part, N, "w back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("w join");
            few<T, 2>(A.gu, y, N, hid, FD, "w dense up");
            few<T>(A.dn, hid, FD, part, N, "w dense down");
            join(l, T);
            mark("w join");
        }
        words(y, T);
    }
    // ---- a chunk of reading: the segments of one chat or more
    void chunk(const Work& W) {
        const int T = (int) W.K.size(), ns = (int) W.S.size();
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(ids, W.I.data(), W.I.size());
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("r start");
        for (int l = 0; l < NL * TURNS; ++l) {
            Layer& A = L[(size_t) (l % NL)];
            i8(y, N, T, xi, xd);
            many(A.in, T, xi, xd, p, "r in");
            k_nq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, cs, q, qd, at(l));
            mark("r queries");
            for (int j = 0; j < ns; ++j) attend(l, W.S[(size_t) j], *W.pages[(size_t) j]);
            i8(o, DQ, T, xi, xd);
            many(A.out, T, xi, xd, part, "r back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("r join");
            i8(y, N, T, xi, xd);
            many<2>(A.gu, T, xi, xd, hid, "r dense up");
            i8(hid, FD, T, xi, xd);
            many(A.dn, T, xi, xd, part, "r dense down");
            join(l, T);
            mark("r join");
        }
    }
    // the attention of a segment over all the keys up to its own
    void attend(int l, const Seg& z, const std::vector<int>& pages) {
        constexpr int TL = 3, TOK = 8 * TL / HPG;   // queries a thread, tokens a block
        const int n = z.n, end = z.pos + n;
        up(pgs, pages.data(), (size_t) (end + PG - 1) / PG);
        k_gq_read<TL><<<dim3((n + TOK - 1) / TOK, KVG), 128, 0, s>>>(q + (size_t) z.t0 * DQ, qd + (size_t) z.t0 * (DQ / 32), at(l), pgs, n, z.pos, p + (size_t) z.t0 * RATT, o + (size_t) z.t0 * DQ);
        mark("r attention");
    }

    // ---- the file
    void check() {
        if (g.s("general.architecture") != ARCH) throw std::runtime_error("small: not a nanbeige file: " + g.s("general.architecture"));
        auto must = [&](const char* k, int64_t v) {
            if (g.i(std::string("nanbeige.") + k) != v) throw std::runtime_error(std::string("small: this build wants ") + k + " = " + std::to_string(v));
        };
        must("block_count", NL), must("embedding_length", N), must("feed_forward_length", FD), must("attention.head_count", QH), must("attention.head_count_kv", KVG);
        must("attention.key_length", VD), must("rope.dimension_count", ROT), must("num_loops", TURNS), must("skip_loop_final_norm", 0);
        if (g.t("output.weight").ne[1] != VOCAB) throw std::runtime_error("small: another number of words");
        if (std::fabs(g.f("nanbeige.attention.layer_norm_rms_epsilon") - EPS) > 1e-8) throw std::runtime_error("small: another least in the norms");
    }
    void load() {
        L.resize(NL);
        emb = mat({"token_embd.weight"}), head = mat({"output.weight"}), nout = floats("output_norm.weight", N);
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            A.n1 = floats(b + "attn_norm.weight", N), A.n2 = floats(b + "ffn_norm.weight", N);
            A.in = mat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}), A.out = mat({b + "attn_output.weight"});
            A.gu = mat({b + "ffn_gate.weight", b + "ffn_up.weight"}, true), A.dn = mat({b + "ffn_down.weight"});
        }
        CU(cudaFreeHost(hq)), CU(cudaFreeHost(hs));
    }
};
}  // namespace sm

// qwen_model.hpp: the small models of the Qwen3.5 family (GGUF architecture qwen35, all matrices Q8_0) for engine-small: the file, the memory, a step of
// writing, a chunk of reading, and the draft layer that the file holds
#pragma once
#include "qwen_eye.hpp"

namespace sm {
struct Layer {
    bool rec = false;
    int k = 0;   // its number among the recurrent ones, or among the others
    Q8 in, out, gu, dn;   // the joined product; what goes back; gate and up in pairs, down
    float *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr;
    Gdn G{};
};
class Model : public Eyes {
public:
#if SM_QWEN == 4
    static constexpr const char *NAME = "Qwen3.5-4B's shape", *ARCH = "qwen35";
    static constexpr double COST[MAXB + 1] = {0, 16.5, 17.4, 18.3, 19.3, 21.2, 22.9, 26.6, 30.1};   // a step of 1 .. 8 tokens, ms, to begin with
#elif SM_QWEN == 9
    static constexpr const char *NAME = "Qwen3.5-9B's shape", *ARCH = "qwen35";
    static constexpr double COST[MAXB + 1] = {0, 34., 35.5, 37., 39., 43., 47., 55., 62.};
#else
    static constexpr const char *NAME = "Qwen3.5-2B's shape", *ARCH = "qwen35";
    static constexpr double COST[MAXB + 1] = {0, 9.5, 10., 10.5, 11., 11.5, 12., 13., 14.};
#endif
    static constexpr bool FREE = false;                   // a chat can go back only to where its recurrent states were kept
    static constexpr int KEYS0 = 2048;                    // not used: reading goes over all the keys at once
    static constexpr bool DRAFTS = true;
    static constexpr int LOOPS = 1;                       // every layer once
    static constexpr int per(int) { return 1; }           // pages for every PG positions
    static double guess(int, int t) { return COST[t]; }
    static constexpr size_t TAIL = (size_t) RH * N;   // floats a chat keeps besides its recurrent layers': the last states of its last 16 tokens

protected:
    using Eyes::Eyes;
    std::vector<Layer> L;
    Layer M;                       // the draft layer
    Q8 eh, mkv, dhead;             // its joint of a pair; its rows of keys and values alone; the words it may say
    float *ne = nullptr, *nh = nullptr, *ns = nullptr;
    std::vector<int> dvoc;
    int nrec = 0, natt = 0, CHUNK = 0, KEYS = 0;
    size_t mjobs = 0, CST = 0;     // CST: floats a chat keeps
    float* nout = nullptr;
    float2 *cs = nullptr, *gb = nullptr;
    float *st, *x, *y, *part, *p, *f1, *f2, *f3, *o, *qd, *hid, *xd, *sel, *ja, *jsu, *jmx, *my = nullptr, *ml = nullptr;
    float* hist = nullptr;         // the recurrent layers' states after every token of a step
    int8_t *xi, *q;
    int2* rg;
    int *ids, *row, *pgs;
    Tok* tk;
    Seg* sg;
    AJob* jobs;
    const float** from = nullptr;
    dn::Piece *pc = nullptr, *hpc = nullptr;
    int np = 0;

    bool drafts_on() const { return !dvoc.empty(); }
    std::vector<const float*> pe;   // as Work::E, of the draft layer's pairs
    void faces(const std::vector<const float*>& E) {   // a picture's tokens: their numbers in the place of a word's
        for (size_t a = 0, b; a < E.size(); a = b) {
            for (b = a + 1; b < E.size() && E[a] && E[b] == E[b - 1] + N; ++b) {}
            if (E[a]) CU(cudaMemcpyAsync(x + a * N, E[a], (b - a) * N * 4, cudaMemcpyHostToDevice, s));
        }
    }
    // the last state of a chat's token at pos
    float* last(int chat, int pos) const { return st + (size_t) chat * CST + (size_t) nrec * LS + (size_t) ((pos + RH) % RH) * N; }

    void memory(int slots, int& ctx, bool back) {   // back: a step can be given back in part
        ctx = std::min(ctx, (int) g.i("qwen35.context_length"));
        cs = get<float2>((size_t) ctx * (ROT / 2));
        k_rope<<<(ctx + 7) / 8, 256, 0, s>>>(cs, ctx, g.f("qwen35.rope.freq_base"));
        CST = (size_t) nrec * LS + TAIL;
        st = get<float>((size_t) slots * CST);
        hist = back ? get<float>((size_t) MAXB * nrec * SS) : nullptr;
        for (Layer& l : L)
            if (l.rec) l.G.st = st + (size_t) l.k * LS, l.G.cs = CST;
        const size_t T = CHUNK, W = std::max({FD, 2 * N, DV, DQ});
        mjobs = (size_t) MAXB * ((ctx + AKEYS - 1) / AKEYS);   // every token of a step may look at a whole context
        auto share = [&](char* base) {   // what is empty between two steps: the eyes work there, too
            size_t n = 0;
            auto take = [&](auto*& t, size_t k) { t = (std::remove_reference_t<decltype(t)>) (base + n), n = up256(n + k * sizeof(*t)); };
            take(x, T * N), take(y, T * N), take(part, T * N), take(f1, T * DK), take(f2, T * DK), take(f3, T * DV), take(gb, T * NVH), take(o, T * std::max(DV, DQ));
            take(q, T * DQ), take(qd, T * DQ / 32), take(hid, T * FD), take(xi, T * W), take(xd, T * W / 32);
            const size_t a = n, R = std::max(RIN, RATT);
            take(p, T * R);
            const size_t end = n;
            n = up256(a + MAXB * R * 4);   // a step has no more than 8 rows of p: after them, what each of its jobs found
            take(ja, mjobs * DQ), take(jsu, mjobs * QH), take(jmx, mjobs * QH);
            return std::max(n, end);
        };
        arena_bytes = std::max(share(nullptr), see_most ? plan(4 * see_most).bytes : 0), arena = get<char>(arena_bytes), share(arena);
        tk = get<Tok>(T), sg = get<Seg>(MAXB), ids = get<int>(T), row = get<int>(MAXB), from = get<const float*>(T);
        logit = get<float>((size_t) MAXB * VOCAB), sel = get<float>((size_t) MAXB * N);
        top = get<unsigned long long>((size_t) MAXB * TB * TOPN), over = get<int>(1);
        pgs = get<int>((size_t) MAXB * ((ctx + PG - 1) / PG + 1));
        jobs = get<AJob>(mjobs), rg = get<int2>(MAXB);
        if (!drafts_on()) return;
        np = ((int) dvoc.size() + 1023) / 1024;
        my = get<float>((size_t) MAXB * N), ml = get<float>((size_t) MAXB * dvoc.size()), pc = get<dn::Piece>((size_t) MAXB * np);
        CU(cudaMallocHost(&hpc, (size_t) MAXB * np * sizeof(dn::Piece)));
    }
    template <int T>
    void mlp(const Layer& A, const float* nx, const char* a, const char* b) {
        few<T, 2>(A.gu, y, N, hid, FD, a);
        few<T>(A.dn, hid, FD, part, N, b);
        k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, nx, y);
        mark("w join");
    }
    // ---- a step of writing: T tokens, of one chat or of several; every chat's own come one after the other
    template <int T>
    void step(const Work& W) {
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(sg, W.S.data(), W.S.size()), up(ids, W.I.data(), W.I.size()), up(jobs, W.J.data(), W.J.size()), up(rg, W.R.data(), W.R.size());
        const int nj = (int) W.J.size(), ns_ = (int) W.S.size();
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        faces(W.E);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("w start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            if (A.rec) {
                few<T>(A.in, y, N, p, RIN, "w in, recurrent");
                k_gdn_in<<<dim3(NKH, T), 128, 0, s>>>(A.G, tk, p, true, f1, f2, f3, gb);
                mark("w conv, gates");
                k_gdn_run<<<dim3(4 * NVH, ns_), 256, 0, s>>>(A.G, sg, f1, f2, f3, gb, o, W.many && hist ? hist + (size_t) A.k * SS : nullptr, (size_t) nrec * SS);
                mark("w state");
                k_gdn_out<<<dim3(NVH, T), 128, 0, s>>>(A.G, p, o);
                mark("w norm");
            } else {
                few<T>(A.in, y, N, p, RATT, "w in, attention");
                k_gq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, A.qn, A.kn, cs, false, q, qd, at(A.k));
                mark("w queries");
                k_gq_att<<<dim3(KVG, nj), 256, 0, s>>>(jobs, q, qd, at(A.k), ja, jsu, jmx);
                mark("w attention");
                k_gq_out<<<dim3(QH, T), VD, 0, s>>>(rg, nullptr, ja, jsu, jmx, p, o);
                mark("w att. together");
            }
            few<T>(A.out, o, A.out.cols, part, N, "w back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("w join");
            mlp<T>(A, l + 1 < NL ? L[(size_t) l + 1].n1 : nout, "w dense up", "w dense down");
        }
        if (drafts_on())
            for (int t = 0; t < T; ++t) CU(cudaMemcpyAsync(last(W.K[(size_t) t].chat, W.K[(size_t) t].pos), y + (size_t) t * N, N * 4, cudaMemcpyDeviceToDevice, s));
        words(y, T);
    }
    // ---- a chunk of reading: the segments of one chat or more
    void chunk(const Work& W) {
        const int T = (int) W.K.size(), ns_ = (int) W.S.size();
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(sg, W.S.data(), W.S.size()), up(ids, W.I.data(), W.I.size());
        std::vector<int> all, from_;   // the segments' pages, one after the other
        for (const std::vector<int>* v : W.pages) from_.push_back((int) all.size()), all.insert(all.end(), v->begin(), v->end());
        up(pgs, all.data(), all.size());
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        faces(W.E);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("r start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            i8(y, N, T, xi, xd);
            if (A.rec) {
                many(A.in, T, xi, xd, p, "r in, recurrent");
                k_gdn_in<<<dim3(NKH, T), 128, 0, s>>>(A.G, tk, p, false, f1, f2, f3, gb);
                mark("r conv, gates");
                k_gdn_keep<<<dim3(CH / 256, 4, ns_), 256, 0, s>>>(A.G, sg, p);
                k_gdn_run<<<dim3(4 * NVH, ns_), 256, 0, s>>>(A.G, sg, f1, f2, f3, gb, o, nullptr, 0);
                mark("r state");
                k_gdn_out<<<dim3(NVH, T), 128, 0, s>>>(A.G, p, o);
                mark("r norm");
            } else {
                many(A.in, T, xi, xd, p, "r in, attention");
                k_gq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, A.qn, A.kn, cs, false, q, qd, at(A.k));
                mark("r queries");
                for (int j = 0; j < ns_; ++j) {
                    const Seg& z = W.S[(size_t) j];
                    const size_t t0 = (size_t) z.t0;
                    k_gq_read<2><<<dim3((z.n + 3) / 4, KVG), 128, 0, s>>>(q + t0 * DQ, qd + t0 * (DQ / 32), at(A.k), pgs + from_[(size_t) j], z.n, z.pos, p + t0 * RATT, o + t0 * DQ);
                }
                mark("r attention");
            }
            i8(o, A.out.cols, T, xi, xd);
            many(A.out, T, xi, xd, part, "r back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("r join");
            i8(y, N, T, xi, xd);
            many<2>(A.gu, T, xi, xd, hid, "r dense up");
            i8(hid, FD, T, xi, xd);
            many(A.dn, T, xi, xd, part, "r dense down");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, l + 1 < NL ? L[(size_t) l + 1].n1 : nout, y);
            mark("r join");
        }
        if (!drafts_on()) return;
        // the draft layer's keys and values of every token
        std::vector<const float*> F;
        for (const Tok& t : W.K) F.push_back(t.j ? y + (F.size() - 1) * N : last(t.chat, t.pos - 1));
        up(from, F.data(), F.size());
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        faces(W.E);
        k_pair<<<dim3(T, 2), JT, 0, s>>>(x, from, ne, nh, p);
        i8(p, 2 * N, T, xi, xd);
        many(eh, T, xi, xd, x, "r draft layer");
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, M.n1, part);
        i8(part, N, T, xi, xd);
        many(mkv, T, xi, xd, p, "r draft layer");
        k_gq_in<<<dim3(2 * KVG, T), VD, 0, s>>>(p, tk, M.qn, M.kn, cs, true, nullptr, nullptr, at(M.k));
        for (const Seg& z : W.S) CU(cudaMemcpyAsync(last(z.chat, z.pos + z.n - 1), y + (size_t) (z.t0 + z.n - 1) * N, N * 4, cudaMemcpyDeviceToDevice, s));
        mark("r draft layer");
    }

    // ---- the draft layer, up to 8 pairs: their keys and values, and the next words of those that want them (the best of its words, and its chance)
    std::vector<Guess> pairs(const std::vector<Pair>& P) {
        std::vector<Tok> K;
        std::vector<int> I, Rw;
        std::vector<const float*> F;
        std::vector<AJob> J;
        std::vector<int2> R;
        std::vector<Guess> G;
        pe.clear();
        for (const Pair& a : P) {
            const int t = (int) K.size(), j0 = (int) J.size();
            K.push_back(a.at), I.push_back(std::max(0, a.w)), F.push_back(a.from);
            if (a.e) pe.resize((size_t) t + 1, nullptr), pe[(size_t) t] = a.e;
            if (!a.want) continue;
            for (int k = 0; k <= a.pos; k += AKEYS) J.push_back(AJob{t, (*a.pages)[(size_t) (k / PG)], k % PG, std::min(AKEYS, a.pos + 1 - k)});
            R.push_back(make_int2(j0, (int) J.size())), Rw.push_back(t), G.push_back(Guess{a.chat});
        }
        hat = 0;
        up(tk, K.data(), K.size()), up(ids, I.data(), I.size()), up(from, F.data(), F.size());
        if (!G.empty()) up(jobs, J.data(), J.size()), up(rg, R.data(), R.size()), up(row, Rw.data(), Rw.size());
        mark("");
        switch (P.size()) {
            case 1: first<1>(!G.empty()); break;
            case 2: first<2>(!G.empty()); break;
            case 3: first<3>(!G.empty()); break;
            case 4: first<4>(!G.empty()); break;
            case 5: first<5>(!G.empty()); break;
            case 6: first<6>(!G.empty()); break;
            case 7: first<7>(!G.empty()); break;
            default: first<8>(!G.empty());
        }
        if (!G.empty()) {
            k_gq_att<<<dim3(KVG, (int) J.size()), 256, 0, s>>>(jobs, q, qd, at(M.k), ja, jsu, jmx);
            k_gq_out<<<dim3(QH, (int) G.size()), VD, 0, s>>>(rg, row, ja, jsu, jmx, p, o);
            for (size_t i = 0; i < G.size(); ++i)
                if ((int) i != Rw[i]) CU(cudaMemcpyAsync(x + i * N, x + (size_t) Rw[i] * N, N * 4, cudaMemcpyDeviceToDevice, s));
            mark("d attention");
            switch (G.size()) {
                case 1: second<1>(); break;
                case 2: second<2>(); break;
                case 3: second<3>(); break;
                case 4: second<4>(); break;
                case 5: second<5>(); break;
                case 6: second<6>(); break;
                case 7: second<7>(); break;
                default: second<8>();
            }
            for (size_t i = 0; i < G.size(); ++i) CU(cudaMemcpyAsync(my + (size_t) G[i].chat * N, y + i * N, N * 4, cudaMemcpyDeviceToDevice, s));
            const int dc = (int) dvoc.size();
            dn::k_best<<<dim3(np, (int) G.size()), 256, 0, s>>>(ml, dc, 0, np, pc);
            CU(cudaMemcpyAsync(hpc, pc, G.size() * (size_t) np * sizeof(dn::Piece), cudaMemcpyDeviceToHost, s));
            mark("d words");
        }
        CU(cudaStreamSynchronize(s));
        if (prof) marks();
        for (size_t i = 0; i < G.size(); ++i) {
            double z = 0;
            float v = -INFINITY;
            int w = 0;
            for (int j = 0; j < np; ++j) {
                const dn::Piece& a = hpc[i * (size_t) np + (size_t) j];
                if (a.v > v) z *= std::exp((double) v - a.v), v = a.v, w = a.i;
                z += a.s * std::exp((double) a.v - v);
            }
            G[i].w = dvoc[(size_t) w], G[i].p = (float) (1. / z);
        }
        return G;
    }
    template <int T>
    void first(bool want) {
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        faces(pe);
        k_pair<<<dim3(T, 2), JT, 0, s>>>(x, from, ne, nh, p);
        few<T>(eh, p, 2 * N, x, N, "d pair");
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, M.n1, y);
        few<T>(want ? M.in : mkv, y, N, p, want ? RATT : 2 * KVG * VD, "d in");
        k_gq_in<<<dim3(want ? QH + 2 * KVG : 2 * KVG, T), VD, 0, s>>>(p, tk, M.qn, M.kn, cs, !want, q, qd, at(M.k));
        mark("d in");
    }
    template <int T>
    void second() {
        few<T>(M.out, o, DQ, part, N, "d back");
        k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, M.n2, y);
        mlp<T>(M, ns, "d dense", "d dense");
        few<T>(dhead, y, N, ml, (int) dvoc.size(), "d words");
    }

    // ---- the file
    void check() {
        if (g.s("general.architecture") != ARCH) throw std::runtime_error("small: not a qwen35 file: " + g.s("general.architecture"));
        auto must = [&](const char* k, int64_t v) {
            if (g.i(std::string("qwen35.") + k) != v) throw std::runtime_error(std::string("small: this build wants ") + k + " = " + std::to_string(v));
        };
        const bool d = g.has("qwen35.nextn_predict_layers") && g.i("qwen35.nextn_predict_layers") == 1;
        must("block_count", NL + (d ? 1 : 0)), must("embedding_length", N), must("feed_forward_length", FD), must("attention.head_count", QH), must("attention.head_count_kv", KVG);
        must("attention.key_length", VD), must("attention.value_length", VD), must("rope.dimension_count", ROT), must("ssm.conv_kernel", 4), must("ssm.state_size", HS), must("ssm.group_count", NKH);
        must("ssm.time_step_rank", NVH), must("full_attention_interval", 4);
        const char* f = std::getenv("SM_WORDS");
        if (!d || !f || !*f) return;
        std::ifstream i(f, std::ios::binary);
        for (int32_t w; i.read((char*) &w, 4);) dvoc.push_back(w);
        if (dvoc.empty()) throw std::runtime_error(std::string("small: no words in ") + f);
    }
    void rest(Layer& A, const std::string& b) {
        A.n1 = floats(b + "attn_norm.weight", N), A.n2 = floats(b + "post_attention_norm.weight", N);
        A.gu = mat({b + "ffn_gate.weight", b + "ffn_up.weight"}, true), A.dn = mat({b + "ffn_down.weight"});
        if (A.rec) return;
        A.in = mat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}), A.out = mat({b + "attn_output.weight"});
        A.qn = floats(b + "attn_q_norm.weight", VD), A.kn = floats(b + "attn_k_norm.weight", VD);
    }
    void load() {
        L.resize(NL);
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            A.rec = (l + 1) % 4 != 0, A.k = A.rec ? nrec++ : natt++;
            rest(A, b);
            if (!A.rec) continue;
            const bool joined = g.find(b + "attn_qkv_gate.weight") != nullptr;   // newer files: the same rows in two matrices instead of four
            A.in = joined ? mat({b + "attn_qkv_gate.weight", b + "ssm_beta_alpha.weight"}) : mat({b + "attn_qkv.weight", b + "attn_gate.weight", b + "ssm_beta.weight", b + "ssm_alpha.weight"});
            A.out = mat({b + "ssm_out.weight"});
            A.G.conv = floats(b + "ssm_conv1d.weight", (size_t) CH * 4), A.G.a = floats(b + "ssm_a", NVH), A.G.dt = floats(b + "ssm_dt.bias", NVH), A.G.nrm = floats(b + "ssm_norm.weight", HS);
        }
        emb = mat({"token_embd.weight"}), head = g.find("output.weight") ? mat({"output.weight"}) : emb, nout = floats("output_norm.weight", N);
        if (drafts_on()) {
            const std::string b = "blk." + std::to_string(NL) + ".";
            M.k = natt++;
            rest(M, b);
            mkv = mat({b + "attn_k.weight", b + "attn_v.weight"}), eh = mat({b + "nextn.eh_proj.weight"});
            dhead = mat({g.find("output.weight") ? "output.weight" : "token_embd.weight"}, false, {}, &dvoc);
            ne = floats(b + "nextn.enorm.weight", N), nh = floats(b + "nextn.hnorm.weight", N), ns = floats(b + "nextn.shared_head_norm.weight", N);
        }
        CU(cudaFreeHost(hq)), CU(cudaFreeHost(hs));
    }
};
}  // namespace sm

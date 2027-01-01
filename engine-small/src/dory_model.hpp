// dory_model.hpp: NVIDIA's Nemotron-Labs-Dory2.0-4B (GGUF architecture dory2) for engine-small: the file (NVIDIA's own in 16 bits, or one in Q8_0: both are used in
// Q8_0), the memory, a step of writing, a chunk of reading. 24 of its 52 sub-layers are gone through 1 to 4 times, as often as the chat asks: more loops, better
// answers, slower words. Chats with different numbers of loops share the steps: those with the most come first, and every loop is for the first so many tokens
#pragma once
#include "dy_kern.cuh"
#include "sm_core.hpp"

namespace sm {
struct Layer {
    char kind = '-';               // M recurrent, * attention, - dense
    int k = 0;                     // its number among its kind, in its part of the model (before, in, after the loops)
    Q8 in, out, down, up;          // the joined product; what goes back; the adapter's halves
    float *sc = nullptr, *be = nullptr, *ga = nullptr, *ag = nullptr;   // [c][N]: its norm times its scale, its shift, its gate; [c][AD] the adapter's. Before the loops: sc only
    Gdp G{};
};
class Model : public Core {
public:
    static constexpr const char *NAME = "Nemotron-Labs-Dory2.0-4B", *ARCH = "dory2";
    static double guess(int loops, int t) {               // a step of 1 .. 8 tokens, ms, to begin with: measured with 1 and 2 loops, 6 ms a loop more
        static constexpr double A[2][MAXB + 1] = {{0, 14.2, 14.8, 15.4, 15.9, 17.2, 18.3, 21.6, 25.2}, {0, 20.0, 21.1, 21.8, 22.7, 24.6, 26.1, 30.9, 35.8}};
        return A[0][t] + (A[1][t] - A[0][t]) * (loops - 1);
    }
    static constexpr bool FREE = false;                   // a chat can go back only to where its recurrent states were kept
    static constexpr int KEYS0 = 2048;                    // keys a piece when reading, unless SM_KEYS says otherwise
    static constexpr bool DRAFTS = false;                 // no draft layer
    static constexpr int LOOPS = MAXL;
    static int per(int loops) { return 1 + (env_i("SM_LAST_LOOP", 0) ? 1 : loops); }   // pages for every PG positions: one for the layers outside the loops, one a loop
    static constexpr size_t TAIL = 0;                     // floats a chat keeps besides its recurrent layers'

protected:
    using Core::Core;
    std::vector<Layer> L;
    Q8 su;                         // the state's update
    float *sb = nullptr, *alpha = nullptr, *xg = nullptr, *nout = nullptr;
    Enter en_{};
    const bool last_only = env_i("SM_LAST_LOOP", 0) != 0;   // the loops share their keys and values: less memory, other words
    static constexpr int natt = 3;                        // attention layers a page holds: 2 before the loops and 1 after, or the 3 of a loop
    int nrec = 0, CHUNK = 0, KEYS = 0;
    int cnt[3][128] = {};          // layers of a kind before, in and after the loops
    size_t mjobs = 0, CST = 0;     // CST: floats a chat keeps
    float *st, *x, *y, *part, *p, *c, *o, *hid, *xd, *sel, *z, *h0, *li, *sp, *ad, *bq, *bk, *bv, *bs, *bo, *ba, *bm, *bz, *bM, *bZ, *ja, *jsu, *jmx;
    float4* gb;
    float* hist = nullptr;         // the recurrent layers' states after every token of a step
    float* my = nullptr;           // (the draft layer's)
    int8_t* xi;
    int2* rg;
    int *ids, *ci;                 // ci [5][T]: the tokens' places among the pairs (K, k): in loop 0 .. 3, and after the loops
    Tok* tk;
    Seg* sg;
    AJob* jobs;                    // tk [1 + MAXL][T], jobs [1 + MAXL][..]: the same with the pages of the layers outside the loops, then of each loop

    bool drafts_on() const { return false; }
    float* last(int, int) const { return nullptr; }
    std::vector<Guess> pairs(const std::vector<Pair>&) { return {}; }
    static int place(int K, int k) { return K * (K - 1) / 2 + k; }

    void memory(int slots, int& ctx, bool back) {   // back: a step can be given back in part
        ctx = std::min(ctx, (int) g.i("dory2.context_length"));
        CST = (size_t) nrec * LS + TAIL;
        st = get<float>((size_t) slots * CST);
        hist = back ? get<float>((size_t) MAXB * nrec * SS) : nullptr;
        const size_t T = CHUNK, W = std::max({FD, N, VT, DQ});
        x = get<float>(T * N), y = get<float>(T * N), part = get<float>(T * N), z = get<float>(T * N), h0 = get<float>(T * N), li = get<float>(T * N), sp = get<float>(T * N);
        p = get<float>(T * std::max(RIN, RATT)), c = get<float>(T * CH), gb = get<float4>(T * HV), o = get<float>(T * std::max(VT, DQ));
        hid = get<float>(T * FD), ad = get<float>(T * AD), xi = get<int8_t>(T * W), xd = get<float>(T * W / 32);
        tk = get<Tok>(T * (MAXL + 1)), sg = get<Seg>(MAXB), ids = get<int>(T), ci = get<int>(T * (MAXL + 1));
        logit = get<float>((size_t) MAXB * VOCAB), sel = get<float>((size_t) MAXB * N);
        top = get<unsigned long long>((size_t) MAXB * TB * TOPN), over = get<int>(1);
        bq = get<float>(T * DQ), bk = get<float>((size_t) KEYS * KVG * VD), bv = get<float>((size_t) KEYS * KVG * VD), bs = get<float>((size_t) KEYS * QH * T);
        bo = get<float>(T * DQ), ba = get<float>(T * DQ), bm = get<float>(T * QH), bz = get<float>(T * QH), bM = get<float>(T * QH), bZ = get<float>(T * QH);
        mjobs = (size_t) MAXB * ((ctx + AKEYS - 1) / AKEYS);
        jobs = get<AJob>(mjobs * (MAXL + 1)), rg = get<int2>(MAXB), ja = get<float>(mjobs * DQ), jsu = get<float>(mjobs * QH), jmx = get<float>(mjobs * QH);
    }
    // a recurrent layer's number among the states: those before the loops, then every loop's, then those after. An attention layer's among those of a page
    int nth(const Layer& A, int where, int loop) const {
        const int a = cnt[0][(int) A.kind], b = cnt[1][(int) A.kind];
        if (A.kind == '*') return where == 2 ? a + A.k : A.k;   // in its page
        return where == 0 ? A.k : where == 1 ? a + b * loop + A.k : a + b * MAXL + A.k;
    }
    int group(int where, int loop) const { return where != 1 ? 0 : last_only ? 1 : 1 + loop; }   // which of the pages of its positions
    Gdp mine(const Layer& A, int n) const {
        Gdp G = A.G;
        G.st = st + (size_t) n * LS, G.cs = CST;
        return G;
    }
    // what the step or chunk is about: its tokens by loops, the most first
    struct Run { int T[MAXL + 1], ns[MAXL + 1], nj[MAXL + 1], most; } R{};
    int njobs = 0, all_ = 0;       // the jobs of a step, its tokens   // tokens, segments and attention jobs that go through loop k; [MAXL]: all
    void begin(const Work& W) {
        const int T = (int) W.K.size();
        std::vector<int> C((size_t) T * (MAXL + 1), 0);
        R = Run{}, all_ = T;
        for (int t = 0; t < T; ++t) {
            const int K = W.L[(size_t) t];
            if (t && K > W.L[(size_t) t - 1]) throw std::runtime_error("small: loops out of order");
            for (int k = 0; k < K; ++k) C[(size_t) (k * T + t)] = place(K, k), R.T[k] = t + 1, R.nj[k] = W.R.empty() ? 0 : W.R[(size_t) t].y;
            C[(size_t) (MAXL * T + t)] = place(K, K - 1);
        }
        R.T[MAXL] = T, R.nj[MAXL] = (int) W.J.size(), R.ns[MAXL] = (int) W.S.size(), R.most = W.L[0];
        for (const Seg& a : W.S)
            for (int k = 0; k < W.L[(size_t) a.t0]; ++k) ++R.ns[k];
        hat = 0;
        std::vector<Tok> K;
        std::vector<AJob> J;
        const int G = last_only ? 2 : 1 + R.most;
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < T; ++t) {
                const int n = per(W.L[(size_t) t]), u = std::min(g, n - 1);   // (a token of fewer loops is not looked at in the others)
                const int* pg = W.P[(size_t) t];
                K.push_back(W.K[(size_t) t]), K.back().page = pg[K.back().pos / PG * n + u];
                if (!W.R.empty())
                    for (int j = W.R[(size_t) t].x; j < W.R[(size_t) t].y; ++j) J.push_back(W.J[(size_t) j]), J.back().page = pg[(j - W.R[(size_t) t].x) * AKEYS / PG * n + u];
            }
        njobs = (int) W.J.size();
        up(tk, K.data(), K.size()), up(sg, W.S.data(), W.S.size()), up(ids, W.I.data(), W.I.size()), up(ci, C.data(), C.size());
        if (!J.empty()) up(jobs, J.data(), J.size()), up(rg, W.R.data(), W.R.size());
        mark("");
    }
    // ---- a step of writing: T tokens, of one chat or of several; every chat's own come one after the other
    template <int T>
    void sub(const Layer& A, int n, int ns_, int nj, const int* ci_, bool many_, int g = 0) {   // y -> part
        if (A.down.q) {
            few<T>(A.down, y, N, ad, AD, "w adapter");
            k_lift<T><<<N / 32, 256, 0, s>>>(A.up.q, A.up.s, ad, A.ag, ci_, y);
            mark("w adapter");
        }
        if (A.kind == '-') {
            few<T, 3>(A.in, y, N, hid, FD, "w dense up");
            few<T>(A.out, hid, FD, part, N, "w dense down");
        } else if (A.kind == 'M') {
            const Gdp G = mine(A, n);
            few<T>(A.in, y, N, p, RIN, "w in, recurrent");
            k_dp_in<<<dim3(CH / 256 + 1, T), 256, 0, s>>>(G, tk, p, true, c, gb);
            mark("w conv, gates");
            k_dp_run<<<dim3(HV, ns_), 256, 0, s>>>(G, sg, c, gb, o, many_ && hist ? hist + (size_t) n * SS : nullptr, (size_t) nrec * SS);
            mark("w state");
            k_dp_out<<<dim3(HK, T), VT / HK, 0, s>>>(G, p, o);
            mark("w norm");
            few<T>(A.out, o, VT, part, N, "w back");
        } else {
            few<T>(A.in, y, N, p, RATT, "w in, attention");
            k_da_in<<<dim3(2 * KVG, T), VD, 0, s>>>(p, tk + (size_t) g * all_, at(n));
            k_da_att<<<dim3(KVG, nj), 256, 0, s>>>(jobs + (size_t) g * njobs, p, at(n), ja, jsu, jmx);
            k_da_out<<<dim3(QH, T), VD, 0, s>>>(rg, ja, jsu, jmx, o);
            mark("w attention");
            few<T>(A.out, o, DQ, part, N, "w back");
        }
    }
    template <int T>
    void loop(int k, int all, bool many_) {
        const int* a = ci + (size_t) k * all;
        k_enter<<<T, JT, 0, s>>>(k == 0, en_, z, h0, a, li, x, y);
        mark("w join");
        for (int i = 0; i < NRE; ++i) {
            const Layer &A = L[(size_t) (NIN + i)], *B = i + 1 < NRE ? &L[(size_t) (NIN + i + 1)] : nullptr;
            sub<T>(A, nth(A, 1, k), R.ns[k], R.nj[k], a, many_, group(1, k));
            if (B) k_dj<<<T, JT, 0, s>>>(part, A.ga, a, x, B->sc, B->be, y), mark("w join");
        }
        few<T>(su, li, N, sp, N, "w state's update");
        k_leave<<<T, JT, 0, s>>>(part, L[(size_t) (NIN + NRE - 1)].ga, sp, sb, alpha, xg, a, x, z);
        mark("w join");
    }
    template <int T>
    void step(const Work& W) {
        begin(W);
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, x, L[0].sc, nullptr, y);
        mark("w start");
        for (int i = 0; i < NIN; ++i) {
            const Layer& A = L[(size_t) i];
            sub<T>(A, nth(A, 0, 0), R.ns[MAXL], R.nj[MAXL], nullptr, W.many);
            k_dj<<<T, JT, 0, s>>>(part, nullptr, nullptr, x, i + 1 < NIN ? L[(size_t) i + 1].sc : nullptr, nullptr, y);
            mark("w join");
        }
        CU(cudaMemcpyAsync(z, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, s)), CU(cudaMemcpyAsync(h0, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, s));
        for (int k = 0; k < R.most; ++k) switch (R.T[k]) {
            case 1: loop<1>(k, T, W.many); break;
            case 2: loop<2>(k, T, W.many); break;
            case 3: loop<3>(k, T, W.many); break;
            case 4: loop<4>(k, T, W.many); break;
            case 5: loop<5>(k, T, W.many); break;
            case 6: loop<6>(k, T, W.many); break;
            case 7: loop<7>(k, T, W.many); break;
            default: loop<8>(k, T, W.many);
        }
        const int* a = ci + (size_t) MAXL * T;
        k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, a, z, L[NIN + NRE].sc, L[NIN + NRE].be, y);
        for (int i = NIN + NRE; i < NPH; ++i) {
            const Layer &A = L[(size_t) i], *B = i + 1 < NPH ? &L[(size_t) i + 1] : nullptr;
            sub<T>(A, nth(A, 2, 0), R.ns[MAXL], R.nj[MAXL], a, W.many);
            if (B) k_dj<<<T, JT, 0, s>>>(part, A.ga, a, z, B->sc, B->be, y);
            else k_dj<<<T, JT, 0, s>>>(part, A.ga, a, z, nullptr, nullptr, y), k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, z, nout, nullptr, y);
            mark("w join");
        }
        words(y, T);
    }
    // ---- a chunk of reading: the segments of one chat or more
    void sub_r(const Layer& A, int n, int T, int ns_, const int* ci_, const Work& W, int g = 0) {
        i8(y, N, T, xi, xd);
        if (A.down.q) {
            many(A.down, T, xi, xd, ad, "r adapter");
            k_dim<<<T, AD, 0, s>>>(ad, A.ag, ci_);
            i8(ad, AD, T, xi, xd);
            many<1>(A.up, T, xi, xd, y, "r adapter");
            i8(y, N, T, xi, xd);
        }
        if (A.kind == '-') {
            many<3>(A.in, T, xi, xd, hid, "r dense up");
            i8(hid, FD, T, xi, xd);
            many(A.out, T, xi, xd, part, "r dense down");
            return;
        }
        if (A.kind == 'M') {
            const Gdp G = mine(A, n);
            many(A.in, T, xi, xd, p, "r in, recurrent");
            k_dp_in<<<dim3(CH / 256 + 1, T), 256, 0, s>>>(G, tk, p, false, c, gb);
            k_dp_keep<<<dim3(CH / 256, 4, ns_), 256, 0, s>>>(G, sg, p);
            mark("r conv, gates");
            k_dp_run<<<dim3(HV, ns_), 256, 0, s>>>(G, sg, c, gb, o, nullptr, 0);
            mark("r state");
            k_dp_out<<<dim3(HK, T), VT / HK, 0, s>>>(G, p, o);
            mark("r norm");
        } else {
            many(A.in, T, xi, xd, p, "r in, attention");
            k_da_in<<<dim3(2 * KVG, T), VD, 0, s>>>(p, tk + (size_t) g * all_, at(n));
            for (int j = 0; j < ns_; ++j) attend(at(n), W.S[(size_t) j], W.pages[(size_t) j]->data() + g, per(W.L[(size_t) W.S[(size_t) j].t0]));
        }
        i8(o, A.out.cols, T, xi, xd);
        many(A.out, T, xi, xd, part, "r back");
    }
    void chunk(const Work& W) {
        const int T = (int) W.K.size();
        begin(W);
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, x, L[0].sc, nullptr, y);
        for (int i = 0; i < NIN; ++i) {
            const Layer& A = L[(size_t) i];
            sub_r(A, nth(A, 0, 0), T, R.ns[MAXL], nullptr, W);
            k_dj<<<T, JT, 0, s>>>(part, nullptr, nullptr, x, i + 1 < NIN ? L[(size_t) i + 1].sc : nullptr, nullptr, y);
            mark("r join");
        }
        CU(cudaMemcpyAsync(z, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, s)), CU(cudaMemcpyAsync(h0, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, s));
        for (int k = 0; k < R.most; ++k) {
            const int* a = ci + (size_t) k * T;
            const int n = R.T[k];
            k_enter<<<n, JT, 0, s>>>(k == 0, en_, z, h0, a, li, x, y);
            for (int i = 0; i < NRE; ++i) {
                const Layer &A = L[(size_t) (NIN + i)], *B = i + 1 < NRE ? &L[(size_t) (NIN + i + 1)] : nullptr;
                sub_r(A, nth(A, 1, k), n, R.ns[k], a, W, group(1, k));
                if (B) k_dj<<<n, JT, 0, s>>>(part, A.ga, a, x, B->sc, B->be, y), mark("r join");
            }
            i8(li, N, n, xi, xd);
            many(su, n, xi, xd, sp, "r state's update");
            k_leave<<<n, JT, 0, s>>>(part, L[(size_t) (NIN + NRE - 1)].ga, sp, sb, alpha, xg, a, x, z);
            mark("r join");
        }
        const int* a = ci + (size_t) MAXL * T;
        k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, a, z, L[NIN + NRE].sc, L[NIN + NRE].be, y);
        for (int i = NIN + NRE; i < NPH; ++i) {
            const Layer &A = L[(size_t) i], *B = i + 1 < NPH ? &L[(size_t) i + 1] : nullptr;
            sub_r(A, nth(A, 2, 0), T, R.ns[MAXL], a, W);
            if (B) k_dj<<<T, JT, 0, s>>>(part, A.ga, a, z, B->sc, B->be, y);
            else k_dj<<<T, JT, 0, s>>>(part, A.ga, a, z, nullptr, nullptr, y), k_dj<<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, z, nout, nullptr, y);
            mark("r join");
        }
    }
    // the attention of a segment over all the keys up to its own, KEYS at a time
    void attend(const __half* pl, const Seg& a, const int* pages, int every) {   // pages: its own are one in so many
        const float one = 1.f, zero = 0.f, scale = KSC;
        const int n = a.n, end = a.pos + n;
        k_da_turn<<<dim3(QH, n), VD, 0, s>>>(p + (size_t) a.t0 * RATT, n, bq);
        for (int k0 = 0; k0 < end; k0 += KEYS) {
            const int nk = std::min(KEYS, end - k0);
            k_da_open<<<dim3((nk + 31) / 32, 2 * KVG), 128, 0, s>>>(pl + pages[k0 / PG * every] * PAGE, k0 % PG, nk, bk, bv);
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, nk, HPG * n, VD, &scale, bk, VD, (long long) nk * VD, bq, VD, (long long) HPG * n * VD, &zero, bs, nk, (long long) HPG * n * nk, KVG));
            mark("r scores");
            k_soft<<<QH * n, 256, 0, s>>>(bs, n, nk, k0, a.pos, bm, bz);
            mark("r weights");
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, VD, HPG * n, nk, &one, bv, VD, (long long) nk * VD, bs, nk, (long long) HPG * n * nk, &zero, bo, VD, (long long) HPG * n * VD, KVG));
            k_acc<<<QH * n, VD, 0, s>>>(bo, bm, bz, k0 == 0, ba, bM, bZ);
            mark("r values");
        }
        k_da_done<<<dim3(QH, n), VD, 0, s>>>(ba, bZ, n, o + (size_t) a.t0 * DQ);
    }

    // ---- the file
    void check() {
        if (g.s("general.architecture") != ARCH) throw std::runtime_error("small: not a dory2 file: " + g.s("general.architecture"));
        auto must = [&](const char* k, int64_t v) {
            if (g.i(std::string("dory2.") + k) != v) throw std::runtime_error(std::string("small: this build wants ") + k + " = " + std::to_string(v));
        };
        must("block_count", NPH), must("embedding_length", N), must("feed_forward_length", FD), must("attention.head_count", QH), must("attention.head_count_kv", KVG);
        must("attention.key_length", VD), must("attention.value_length", VD), must("input_layer_count", NIN), must("recurrent_layer_count", NRE), must("output_layer_count", NOU);
        must("loop_conditioning.hidden_size", AD), must("loop_conditioning.max_loops", MAXL), must("loop_adapter_rank", AD), must("ssm.conv_kernel", 4), must("ssm.inner_size", VT);
        must("ssm.state_size", SK), must("ssm.time_step_rank", HV), must("ssm.group_count", HK), must("ssm.householder_count", MH);
        if (g.s("dory2.layer_pattern").size() != (size_t) NPH) throw std::runtime_error("small: another pattern of layers");
    }
    std::vector<float> here(const std::string& n) const {   // a tensor of the file as floats, in this computer's memory
        const GTensor& t = g.t(n);
        const size_t m = (size_t) (t.ne[0] * t.ne[1] * t.ne[2]);
        std::vector<float> v(m);
        for (size_t i = 0; i < m; i += (size_t) t.ne[0]) open_row(t, (int64_t) (i / (size_t) t.ne[0]), &v[i]);
        return v;
    }
    float* there(const std::vector<float>& v) {
        float* r = get<float>(v.size());
        CU(cudaMemcpy(r, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return r;
    }
    std::vector<float> through(const std::string& n, const std::vector<float>& v) const {   // a small layer: W v + b
        const std::vector<float> w = here(n + ".weight");
        std::vector<float> r = here(n + ".bias");
        for (size_t i = 0; i < r.size(); ++i) {
            double a = r[i];
            for (size_t j = 0; j < v.size(); ++j) a += (double) w[i * v.size() + j] * v[j];
            r[i] = (float) a;
        }
        return r;
    }
    void load() {
        // what steers the sub-layers: a vector for every pair (K, k), from how far the loops are, (k + 1) / K, and how many there are, K / 4
        std::vector<std::vector<float>> cond((size_t) NC);
        for (int K = 1; K <= MAXL; ++K)
            for (int k = 0; k < K; ++k) {
                std::vector<float> e;
                for (float v : {(float) (k + 1) / K, (float) K / MAXL})
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < AD / 2; ++i) {
                            const float a = 100.f * v * std::exp(-std::log(100.f) / (AD / 2) * i);
                            e.push_back(f ? std::sin(a) : std::cos(a));
                        }
                std::vector<float> u = through("loop_cond_up", e);
                for (float& a : u) a = a / (1.f + std::exp(-a));
                cond[(size_t) place(K, k)] = through("loop_cond_down", u);
            }
        // [c][..] of a small layer over all the pairs: (a + its result) times by
        auto table = [&](const std::string& n, float a, const std::vector<float>* by, bool first = false) {
            std::vector<float> r;
            for (int K = 1; K <= MAXL; ++K)
                for (int k = 0; k < K; ++k) {
                    std::vector<float> v = through(n, cond[(size_t) place(K, k)]);
                    for (size_t i = 0; i < v.size(); ++i) r.push_back((v[i] + a + (first && k == 0 ? 1.f : 0.f)) * (by ? (*by)[i] : 1.f));
                }
            return there(r);
        };
        const std::string& pat = g.s("dory2.layer_pattern");
        L.resize(NPH);
        for (int l = 0; l < NPH; ++l) {
            Layer& A = L[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            const int where = l < NIN ? 0 : l < NIN + NRE ? 1 : 2;
            A.kind = pat[(size_t) l], A.k = cnt[where][(int) A.kind]++;
            const std::vector<float> n = here(b + "attn_norm.weight");
            if (where) {
                A.sc = table(b + "loop_gamma", 1.f, &n), A.be = table(b + "loop_beta", 0.f, nullptr), A.ga = table(b + "loop_gate", 1.f, nullptr), A.ag = table(b + "loop_adapter_gate", 0.f, nullptr);
                A.down = mat({b + "loop_adapter_down.weight"}), A.up = mat({b + "loop_adapter_up.weight"});
            } else A.sc = there(n);
            if (A.kind == '-') A.in = mat({b + "ffn_up.weight"}), A.out = mat({b + "ffn_down.weight"});
            else if (A.kind == '*') A.in = mat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}), A.out = mat({b + "attn_output.weight"});
            else if (A.kind == 'M') {
                A.in = mat({b + "attn_v.weight", b + "attn_k.weight", b + "attn_q.weight", b + "attn_gate.weight", b + "ssm_beta.weight", b + "ssm_alpha.weight"}), A.out = mat({b + "ssm_out.weight"});
                A.G.conv = floats(b + "ssm_conv1d.weight", (size_t) CH * 4), A.G.a = floats(b + "ssm_a", HV), A.G.dt = floats(b + "ssm_dt.bias", HV), A.G.nrm = floats(b + "ssm_norm.weight", VT);
            } else throw std::runtime_error("small: a layer of an unknown kind");
        }
        if (cnt[0]['*'] + cnt[2]['*'] > natt || cnt[1]['*'] > natt) throw std::runtime_error("small: another number of attention layers");
        nrec = cnt[0]['M'] + cnt[1]['M'] * MAXL + cnt[2]['M'];
        const std::vector<float> en = here("loop_entry_norm.weight");
        en_ = Enter{table("loop_entry_gamma", 1.f, &en), table("loop_entry_beta", 0.f, nullptr), table("loop_input_mix", 0.f, nullptr), L[NIN].sc, L[NIN].be};
        xg = table("loop_exit_gate", 0.f, nullptr, true);
        std::vector<float> a = here("state_alpha.weight");
        for (float& v : a) v = v > 20.f ? v : std::log1p(std::exp(v));
        alpha = there(a), sb = there(here("state_update.bias")), su = mat({"state_update.weight"});
        emb = mat({"token_embd.weight"}), head = g.find("output.weight") ? mat({"output.weight"}) : emb, nout = floats("output_norm.weight", N);
        CU(cudaFreeHost(hq)), CU(cudaFreeHost(hs));
    }
};
}  // namespace sm

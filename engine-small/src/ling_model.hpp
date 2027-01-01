// ling_model.hpp: Ling-3.0-tiny (GGUF architecture bailingmoe3, all matrices Q8_0) for engine-small: its file, its memory, a step of writing and a chunk of reading
#pragma once
#include "lg_kern.cuh"
#include "sm_core.hpp"

namespace sm {
struct Layer {
    bool rec = false;
    int k = 0;   // its number among the recurrent ones, or among the others
    Q8 in, out, qb, kb, vb, gu, dn, eu, ed;   // the joined product; what goes back; the compressed attention's; gate and up in pairs, down; the experts'
    float *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr, *fk = nullptr, *fv = nullptr, *bias = nullptr;
    uint16_t* router = nullptr;
    Kda K{};
};
class Model : public Core {
public:
    static constexpr const char *NAME = "Ling-3.0-tiny", *ARCH = "bailingmoe3";
    static constexpr bool FREE = false;                   // a chat can go back only to where its recurrent states were kept
    static constexpr int KEYS0 = 2048;                    // keys a piece when reading, unless SM_KEYS says otherwise
    static constexpr bool DRAFTS = false;                 // no draft layer
    static constexpr int LOOPS = 1;                       // every layer once
    static constexpr int per(int) { return 1; }           // pages for every PG positions
    static double guess(int, int t) { return COST[t]; }
    static constexpr size_t TAIL = 0;                     // floats a chat keeps besides its recurrent layers'
    static constexpr double COST[MAXB + 1] = {0, 6.6, 9., 11.3, 13.6, 15.9, 18.2, 20.5, 22.8};   // a step of 1 .. 8 tokens, ms, to begin with

protected:
    using Core::Core;
    std::vector<Layer> L;
    int nrec = 0, natt = 0, ntile = 0, CHUNK = 0, KEYS = 0;
    size_t mjobs = 0, CST = 0;   // CST: floats a chat keeps
    float* nout = nullptr;
    float2* cs = nullptr;
    float *st, *x, *y, *part, *p, *f1, *f2, *f3, *f4, *f5, *o, *q, *hid, *ehid, *d, *share, *lg_, *xd, *ed, *qk, *lat, *sel, *bq, *br, *bc, *brk, *bk, *bv, *bs, *bo, *ba, *bm, *bz, *bM, *bZ,
        *jsc, *jmx, *ja, *jsu;
    int8_t *xi, *ei;
    int2 *own, *rg;
    int *tok, *where, *cnt, *off, *ids;
    Tiles* tiles;
    EJobs* ejobs;
    Tok* tk;
    Seg* sg;
    AJob* jobs;
    float* hist = nullptr;   // the recurrent layers' states after every token of a step

    // no draft layer here
    float* my = nullptr;
    bool drafts_on() const { return false; }
    float* last(int, int) const { return nullptr; }
    std::vector<Guess> pairs(const std::vector<Pair>&) { return {}; }

    void memory(int slots, int& ctx, bool back) {   // back: a step can be given back in part
        ctx = std::min(ctx, (int) g.i("bailingmoe3.context_length"));
        cs = get<float2>((size_t) ctx * (ROT / 2));
        k_rope<<<(ctx + 7) / 8, 256, 0, s>>>(cs, ctx, g.f("bailingmoe3.rope.freq_base"));
        CST = (size_t) nrec * LS + TAIL;
        st = get<float>((size_t) slots * CST);
        hist = back ? get<float>((size_t) MAXB * nrec * SS) : nullptr;
        for (Layer& l : L)
            if (l.rec) l.K.st = st + (size_t) l.k * LS, l.K.cs = CST;
        const size_t T = CHUNK, P = T * TK;
        x = get<float>(T * N), y = get<float>(T * N), part = get<float>(T * N), p = get<float>(T * RIN);
        f1 = get<float>(T * DI), f2 = get<float>(T * DI), f3 = get<float>(T * DI), f4 = get<float>(T * DI), f5 = get<float>(T * NH), o = get<float>(T * DI);
        q = get<float>(T * NH * QK), hid = get<float>(T * FD), ehid = get<float>(P * FE), d = get<float>(P * N), share = get<float>(P + 64), lg_ = get<float>(T * NE);
        own = get<int2>(P + 64), tok = get<int>(P), where = get<int>(P), cnt = get<int>(NE), off = get<int>(NE);
        tiles = (Tiles*) get<oss::ETile>(NE + P / 64 + 2);
        ntile = (int) (NE + P / 64), ejobs = (EJobs*) get<EJob>(MAXB * TK + 1);
        xi = get<int8_t>(T * FD), xd = get<float>(T * FD / 32), ei = get<int8_t>(P * FE), ed = get<float>(P * FE / 32);
        tk = get<Tok>(T), sg = get<Seg>(MAXB), ids = get<int>(T);
        qk = get<float>((size_t) MAXB * NH * KD), lat = get<float>((size_t) MAXB * NH * KVL);
        logit = get<float>((size_t) MAXB * VOCAB), sel = get<float>((size_t) MAXB * N);
        top = get<unsigned long long>((size_t) MAXB * TB * TOPN), over = get<int>(1);
        // reading: a piece of KEYS keys for a whole chunk
        bq = get<float>(T * NH * QN), br = get<float>(T * NH * ROT), bc = get<float>((size_t) KEYS * KVL), brk = get<float>((size_t) KEYS * ROT);
        bk = get<float>((size_t) KEYS * NH * QN), bv = get<float>((size_t) KEYS * NH * VD), bs = get<float>((size_t) KEYS * NH * T), bo = get<float>(T * NH * VD), ba = get<float>(T * NH * VD);
        bm = get<float>(T * NH), bz = get<float>(T * NH), bM = get<float>(T * NH), bZ = get<float>(T * NH);
        mjobs = (size_t) MAXB * ((ctx + AKEYS - 1) / AKEYS);   // every token of a step may look at a whole context
        jobs = get<AJob>(mjobs), rg = get<int2>(MAXB), jsc = get<float>(mjobs * NH * AKEYS), jmx = get<float>(mjobs * NH), ja = get<float>(mjobs * NH * KVL), jsu = get<float>(mjobs * NH);
    }
    template <int T>
    void heads(const Q8& w, const float* x_, int ldx, int xs, float* y_, int ldy, int ys, const char* what) {
        constexpr int R = T == 8 ? 2 : 4;
        k_few<T, R, 0, ByHead><<<w.rows / (8 * R), 256, 0, s>>>(ByHead{w.q, w.s, x_, y_, w.rows / NH, xs, ys}, w.cols, ldx, ldy);
        mark(what);
    }
    template <int EPI, int MOST>
    void experts(const Q8& w, const float* x_, float* y_, int ys, int pairs, int per, const char* what) {
        constexpr int COLS = EPI == 2 ? N : FE, ROWS = EPI == 2 ? 2 * FE : N, R = 2, SETS = MOST == 1 ? 1 : 2;
        k_exp<false, COLS, R, EPI, SETS, MOST><<<dim3(ROWS / (8 * R * SETS * (COLS % 1024 ? 2 : 1)), pairs), 256, 0, s>>>(EMat{Q4{}, w.q, w.s}, own, ejobs, ROWS, per, x_, y_, ys);
        mark(what);
    }
    // ---- a step of writing: T tokens, of one chat or of several; every chat's own come one after the other
    template <int T>
    void step(const Work& W) {
        constexpr int PK = T == 1 ? TK + 1 : TK;   // one token: the shared expert goes with its eight
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(sg, W.S.data(), W.S.size()), up(ids, W.I.data(), W.I.size()), up(jobs, W.J.data(), W.J.size()), up(rg, W.R.data(), W.R.size());
        const int nj = (int) W.J.size(), pairs = T * PK, ns = (int) W.S.size();
        mark("");
        k_embed<<<T, 768, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, 768, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("w start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            if (A.rec) {
                few<T>(A.in, y, N, p, RIN, "w in, recurrent");
                k_kda_in<<<dim3(NH, T), 128, 0, s>>>(A.K, tk, y, p, true, f1, f2, f3, f4, f5);
                mark("w conv, gates");
                k_kda_run<<<dim3(4 * NH, ns), 256, 0, s>>>(A.K, sg, f1, f2, f3, f4, f5, o, W.many && hist ? hist + (size_t) A.k * SS : nullptr, (size_t) nrec * SS);
                mark("w state");
                k_kda_out<<<dim3(NH, T), 128, 0, s>>>(A.K, p, o);
                mark("w norm");
            } else {
                few<T>(A.in, y, N, p, RMLA, "w in, attention");
                k_mla_in<<<T, 256, 0, s>>>(p, tk, A.qn, A.kn, cs, hid, at(A.k));
                few<T>(A.qb, hid, QL, q, NH * QK, "w queries");
                heads<T>(A.kb, q, NH * QK, QK, qk, NH * KD, KD, "w queries");
                k_q_turn<<<T, 512, 0, s>>>(q, tk, cs, qk);
                k_lat_score<<<nj, 128, 0, s>>>(jobs, qk, at(A.k), jsc, jmx);
                mark("w scores");
                k_lat_sum<<<nj, 256, 0, s>>>(jobs, rg, jsc, jmx, at(A.k), ja, jsu);
                mark("w values");
                k_lat_out<<<dim3(NH, T), 128, 0, s>>>(rg, ja, jsu, p, lat);
                heads<T>(A.vb, lat, NH * KVL, KVL, o, DI, VD, "w values out");
            }
            few<T>(A.out, o, DI, part, N, "w back");
            k_join<false><<<T, 768, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("w join");
            const float* nx = l + 1 < NL ? L[(size_t) l + 1].n1 : nout;
            const int f = A.gu.rows / 2;
            if (A.router) {
                k_route_few<PK><<<T, 1024, 0, s>>>(A.router, A.bias, y, own, share);
                constexpr int MOST = T == 1 ? 1 : 4;
                if (T > 1) k_share<<<1, NE, 0, s>>>(own, pairs, ejobs);
                mark("w router");
                experts<2, MOST>(A.eu, y, ehid, FE, pairs, PK, "w experts up");
                experts<0, MOST>(A.ed, ehid, d, N, pairs, PK, "w experts down");
            }
            if (!A.router || PK == TK) {
                few<T, 2>(A.gu, y, N, hid, f, l ? "w shared up" : "w dense up");
                few<T>(A.dn, hid, f, part, N, l ? "w shared down" : "w dense down");
            }
            if (A.router) k_join<true, PK><<<T, 768, 0, s>>>(PK == TK ? part : nullptr, d, share, nullptr, x, nx, y);
            else k_join<false><<<T, 768, 0, s>>>(part, nullptr, nullptr, nullptr, x, nx, y);
            mark("w join");
        }
        words(y, T);
    }
    // ---- a chunk of reading: the segments of one chat or more
    void chunk(const Work& W) {
        const int T = (int) W.K.size(), ns = (int) W.S.size(), pairs = T * TK;
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(sg, W.S.data(), W.S.size()), up(ids, W.I.data(), W.I.size());
        mark("");
        k_embed<<<T, 768, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, 768, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("r start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            i8(y, N, T, xi, xd);
            if (A.rec) {
                many(A.in, T, xi, xd, p, "r in, recurrent");
                k_kda_in<<<dim3(NH, T), 128, 0, s>>>(A.K, tk, y, p, false, f1, f2, f3, f4, f5);
                mark("r conv, gates");
                k_kda_keep<<<dim3(CH / 256, 4, ns), 256, 0, s>>>(A.K, sg, p);
                k_kda_run<<<dim3(4 * NH, ns), 256, 0, s>>>(A.K, sg, f1, f2, f3, f4, f5, o, nullptr, 0);
                mark("r state");
                k_kda_out<<<dim3(NH, T), 128, 0, s>>>(A.K, p, o);
                mark("r norm");
            } else {
                many(A.in, T, xi, xd, p, "r in, attention");
                k_mla_in<<<T, 256, 0, s>>>(p, tk, A.qn, A.kn, cs, hid, at(A.k));
                i8(hid, QL, T, xi, xd);
                many(A.qb, T, xi, xd, q, "r queries");
                for (int j = 0; j < ns; ++j) attend(A, W.S[(size_t) j], *W.pages[(size_t) j]);
            }
            i8(o, DI, T, xi, xd);
            many(A.out, T, xi, xd, part, "r back");
            k_join<false><<<T, 768, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("r join");
            i8(y, N, T, xi, xd);
            const float* nx = l + 1 < NL ? L[(size_t) l + 1].n1 : nout;
            const int f = A.gu.rows / 2;
            if (A.router) {
                k_route_many<<<dim3(NE / 32, (T + 31) / 32), 64, 0, s>>>(A.router, y, T, lg_);
                CU(cudaMemsetAsync(cnt, 0, NE * 4, s));
                k_choose<<<T, NE, 0, s>>>(lg_, A.bias, cnt, own, share);
                k_offsets<<<1, NE, 0, s>>>(cnt, off, tiles);
                k_place<<<(pairs + 191) / 192, 192, 0, s>>>(pairs, own, off, tok, where);
                mark("r router");
                const int nt = std::min(ntile, NE + pairs / 64);
                Exp8<true> u{A.eu.q, A.eu.s, N, 2 * FE, tiles, tok, xi, xd, ehid, true};
                oss::k_gemm8<Exp8<true>, 128, 3><<<dim3(2 * FE / 64, nt), 128, 0, s>>>(u);
                u.many = false;
                oss::k_gemm8<Exp8<true>, 64, 5><<<dim3(2 * FE / 64, nt), 64, 0, s>>>(u);
                mark("r experts up");
                i8(ehid, FE, pairs, ei, ed);
                Exp8<false> w{A.ed.q, A.ed.s, FE, N, tiles, tok, ei, ed, d, true};
                oss::k_gemm8<Exp8<false>, 128, 3><<<dim3(N / 64, nt), 128, 0, s>>>(w);
                w.many = false;
                oss::k_gemm8<Exp8<false>, 64, 5><<<dim3(N / 64, nt), 64, 0, s>>>(w);
                mark("r experts down");
            }
            many<2>(A.gu, T, xi, xd, hid, l ? "r shared up" : "r dense up");
            i8(hid, f, T, xi, xd);
            many(A.dn, T, xi, xd, part, l ? "r shared down" : "r dense down");
            if (A.router) k_join<true><<<T, 768, 0, s>>>(part, d, share, where, x, nx, y);
            else k_join<false><<<T, 768, 0, s>>>(part, nullptr, nullptr, nullptr, x, nx, y);
            mark("r join");
        }
    }
    // the attention of a segment over all the keys up to its own, KEYS at a time
    void attend(Layer& A, const Seg& z, const std::vector<int>& pages) {
        const float one = 1.f, zero = 0.f, *p_ = p + (size_t) z.t0 * RMLA;
        const int n = z.n, end = z.pos + n;
        k_q_split<<<dim3(NH, n), QK, 0, s>>>(q + (size_t) z.t0 * NH * QK, n, z.pos, cs, bq, br);
        for (int k0 = 0; k0 < end; k0 += KEYS) {
            const int nk = std::min(KEYS, end - k0);
            k_lat_open<<<(nk + 31) / 32, 256, 0, s>>>(at(A.k) + pages[(size_t) (k0 / PG)] * PAGE + at_key(k0 % PG, 0), nk, bc, brk);
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, QN, nk, KVL, &one, A.fk, QN, (long long) KVL * QN, bc, KVL, 0, &zero, bk, QN, (long long) nk * QN, NH));
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, VD, nk, KVL, &one, A.fv, KVL, (long long) VD * KVL, bc, KVL, 0, &zero, bv, VD, (long long) nk * VD, NH));
            mark("r keys, values");
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, nk, n, QN, &KSC_, bk, QN, (long long) nk * QN, bq, QN, (long long) n * QN, &zero, bs, nk, (long long) n * nk, NH));
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, nk, n, ROT, &KSC_, brk, ROT, 0, br, ROT, (long long) n * ROT, &one, bs, nk, (long long) n * nk, NH));
            mark("r scores");
            k_soft<<<NH * n, 256, 0, s>>>(bs, n, nk, k0, z.pos, bm, bz);
            mark("r weights");
            CB(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, VD, n, nk, &one, bv, VD, (long long) nk * VD, bs, nk, (long long) n * nk, &zero, bo, VD, (long long) n * VD, NH));
            k_acc<<<NH * n, VD, 0, s>>>(bo, bm, bz, k0 == 0, ba, bM, bZ);
            mark("r values");
        }
        k_acc_out<<<dim3(NH, n), VD, 0, s>>>(ba, bZ, n, p_, o + (size_t) z.t0 * DI);
    }
    const float KSC_ = KSC;

    // ---- the file
    void check() {
        if (g.s("general.architecture") != "bailingmoe3") throw std::runtime_error("small: not a bailingmoe3 file: " + g.s("general.architecture"));
        auto must = [&](const char* k, int64_t v) {
            if (g.i(std::string("bailingmoe3.") + k) != v) throw std::runtime_error(std::string("small: this build wants ") + k + " = " + std::to_string(v));
        };
        must("block_count", NL), must("embedding_length", N), must("feed_forward_length", FD), must("attention.head_count", NH), must("expert_count", NE);
        must("expert_used_count", TK), must("expert_group_count", NG), must("expert_group_used_count", TG), must("expert_feed_forward_length", FE);
        must("expert_shared_feed_forward_length", FE), must("attention.q_lora_rank", QL), must("attention.kv_lora_rank", KVL), must("rope.dimension_count", ROT);
        must("attention.key_length_mla", QK), must("attention.value_length_mla", VD), must("kda.head_dim", HS), must("ssm.conv_kernel", 4), must("leading_dense_block_count", 1);
        must("expert_gating_func", 2), must("vocab_size", VOCAB);
    }
    void load() {
        L.resize(NL);
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".", w = ".weight";
            A.rec = g.find(b + "ssm_a") != nullptr;
            A.n1 = floats(b + "attn_norm.weight", N), A.n2 = floats(b + "ffn_norm.weight", N);
            if (A.rec) {
                A.k = nrec++;
                A.in = mat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "ssm_f_a.weight", b + "ssm_g_a.weight"});
                float* cv = get<float>((size_t) CH * 4);
                int m = 0;
                for (const char* c : {"q", "k", "v"}) {
                    const GTensor& t = g.t(b + "ssm_conv1d_" + c + w);
                    if (t.type != q4e::G_F32 || t.nbytes != (size_t) DI * 16) throw std::runtime_error("small: a convolution is not as expected");
                    CU(cudaMemcpy(cv + (size_t) m++ * DI * 4, t.data, (size_t) DI * 16, cudaMemcpyHostToDevice));
                }
                A.K.conv = cv, A.K.a = floats(b + "ssm_a", NH), A.K.dt = floats(b + "ssm_dt.bias", DI), A.K.nrm = floats(b + "ssm_norm.weight", HS);
                A.K.beta = floats(b + "ssm_beta.weight", (size_t) NH * N);
            } else {
                A.k = natt++;
                A.in = mat({b + "attn_q_a.weight", b + "attn_kv_a_mqa.weight", b + "attn_gate.weight"});
                A.qb = mat({b + "attn_q_b.weight"}), A.kb = mat({b + "attn_k_b.weight"}), A.vb = mat({b + "attn_v_b.weight"});
                A.fk = opened(b + "attn_k_b.weight"), A.fv = opened(b + "attn_v_b.weight");
                A.qn = floats(b + "attn_q_a_norm.weight", QL), A.kn = floats(b + "attn_kv_a_norm.weight", KVL);
            }
            A.out = mat({b + "attn_output.weight"});
            if (l == 0) A.gu = mat({b + "ffn_gate.weight", b + "ffn_up.weight"}, true), A.dn = mat({b + "ffn_down.weight"});
            else {
                A.gu = mat({b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"}, true), A.dn = mat({b + "ffn_down_shexp.weight"});
                // the shared expert once more, as number 128
                A.eu = mat({b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"}, true, {b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"});
                A.ed = mat({b + "ffn_down_exps.weight", b + "ffn_down_shexp.weight"});
                A.bias = floats(b + "exp_probs_b.bias", NE);
                const GTensor& t = g.t(b + "ffn_gate_inp.weight");
                std::vector<uint16_t> r((size_t) NE * N);
                for (size_t i = 0; i < r.size(); ++i) {
                    uint32_t v;
                    memcpy(&v, t.data + i * 4, 4);
                    if (v & 0xffffu) throw std::runtime_error("small: a router that is not of 16-bit numbers");
                    r[i] = (uint16_t) (v >> 16);
                }
                A.router = get<uint16_t>(r.size());
                CU(cudaMemcpy(A.router, r.data(), r.size() * 2, cudaMemcpyHostToDevice));
            }
        }
        emb = mat({"token_embd.weight"}), head = mat({"output.weight"}), nout = floats("output_norm.weight", N);
        CU(cudaFreeHost(hq)), CU(cudaFreeHost(hs));
    }
};
}  // namespace sm

// minicpm_model.hpp: MiniCPM5-15B-A2.5B (GGUF architecture minicpm5_moe, the Q4_K_M file) for engine-small: its file, its memory, a step of writing and a chunk of
// reading. Attention, the dense layer, the shared experts and the words are Q8_0 in that file; of the 81 matrices of experts 68 are Q4_K, the rest in more bits.
// Gate and up are read as one matrix, so both must be of one kind: where both are Q4_K, and for the down matrices in Q4_K, the file's own 4-bit numbers are
// used (62 of the 81); the other 19 are kept in Q8_0
#pragma once
#include "mc_kern.cuh"
#include "sm_core.hpp"

namespace sm {
struct Layer {
    int k = 0;
    Q8 in, out, gu, dn, eu, ed;   // the joined product; what goes back; gate and up in pairs, down (the dense ones, or the shared expert's); the experts' in 8 bits
    Q4 fu, fd;                    // or in 4
    float *n1 = nullptr, *n2 = nullptr, *bias = nullptr;
    uint16_t* router = nullptr;
};
class Model : public Core {
public:
    static constexpr const char *NAME = "MiniCPM5-15B-A2.5B", *ARCH = "minicpm5_moe";
    static constexpr bool DRAFTS = false;                 // no draft layer
    static constexpr int LOOPS = 1;                       // every layer once
    static constexpr int per(int) { return 1; }           // pages for every PG positions
    static double guess(int, int t) { return COST[t]; }
    static constexpr bool FREE = true;                    // nothing but keys: a chat can go back to any position
    static constexpr int KEYS0 = 2048;                    // not used: reading goes over all the keys at once
    static constexpr size_t TAIL = 16;                    // floats a chat keeps: none is needed
    static constexpr double COST[MAXB + 1] = {0, 10., 12., 14., 16., 18., 20., 22., 24.};   // a step of 1 .. 8 tokens, ms, to begin with

protected:
    using Core::Core;
    std::vector<Layer> L;
    int nrec = 0, natt = 0, ntile = 0, CHUNK = 0, KEYS = 0;
    size_t mjobs = 0, CST = 0;
    float* nout = nullptr;
    float2* cs = nullptr;
    float *st, *x, *y, *part, *p, *o, *q, *hid, *ehid, *d, *share, *lg_, *xd, *xz, *ed, *ez, *sel, *kd, *vd, *ja, *jsu, *jmx;
    int8_t *xi, *ei, *k8, *v8;
    int2 *own, *rg;
    int *tok, *where, *cnt, *off, *ids, *pgs;
    size_t room8 = 0;            // keys a group has place for, as whole numbers
    Tiles* tiles;
    EJobs* ejobs;
    Tok* tk;
    Seg* sg;
    AJob* jobs;
    float *hist = nullptr, *my = nullptr;

    bool drafts_on() const { return false; }
    float* last(int, int) const { return nullptr; }
    std::vector<Guess> pairs(const std::vector<Pair>&) { return {}; }

    void memory(int slots, int& ctx, bool back) {   // back: a step can be given back in part, which costs nothing here
        ctx = std::min(ctx, (int) g.i("minicpm5_moe.context_length"));
        cs = get<float2>((size_t) ctx * (ROT / 2));
        k_rope<<<(ctx * (ROT / 2) + 255) / 256, 256, 0, s>>>(cs, ctx, g.f("minicpm5_moe.rope.freq_base"));
        CST = TAIL, st = get<float>((size_t) slots * CST), hist = back ? st : nullptr;
        const size_t T = CHUNK, P = T * TK, W = std::max(FD, DQ);
        x = get<float>(T * N), y = get<float>(T * N), part = get<float>(T * N), p = get<float>(T * RATT), q = get<float>(T * DQ), o = get<float>(T * DQ), hid = get<float>(T * FD);
        xi = get<int8_t>(T * W), xd = get<float>(T * W / 32), xz = get<float>(T * N / 32);
        ehid = get<float>(P * FE), share = get<float>(P + 64), lg_ = get<float>(T * NE), ei = get<int8_t>(P * FE), ed = get<float>(P * FE / 32), ez = get<float>(P * FE / 32);
        d = get<float>(P * N);
        own = get<int2>(P + 64), tok = get<int>(P), where = get<int>(P), cnt = get<int>(NE), off = get<int>(NE);
        tiles = (Tiles*) get<oss::ETile>(NE + P / 64 + 2);
        ntile = (int) (NE + P / 64), ejobs = (EJobs*) get<EJob>(MAXB * TK + 1);
        tk = get<Tok>(T), sg = get<Seg>(MAXB), ids = get<int>(T);
        logit = get<float>((size_t) MAXB * VOCAB), sel = get<float>((size_t) MAXB * N);
        top = get<unsigned long long>((size_t) MAXB * TB * TOPN), over = get<int>(1);
        // reading: a chat's keys and values as whole numbers
        room8 = (size_t) (ctx + PG - 1) / PG * PG;
        k8 = get<int8_t>(room8 * KVG * VD), v8 = get<int8_t>(room8 * KVG * VD), kd = get<float>(room8 * KVG * VD / 32), vd = get<float>(room8 * KVG * VD / 32), pgs = get<int>(room8 / PG + 1);
        mjobs = (size_t) MAXB * ((ctx + AKEYS - 1) / AKEYS);   // every token of a step may look at a whole context
        jobs = get<AJob>(mjobs), rg = get<int2>(MAXB), ja = get<float>(mjobs * DQ), jsu = get<float>(mjobs * QH), jmx = get<float>(mjobs * QH);
    }
    template <int EPI, int MOST>
    void experts(const Q8& w8, const Q4& w4, const float* x_, float* y_, int ys, int pairs, const char* what) {
        constexpr int COLS = EPI == 2 ? N : FE, ROWS = EPI == 2 ? 2 * FE : N, R = 2, SETS = MOST == 1 ? 2 : 4;   // measured: 4 rows a warp want more registers than there are, 8 sets give nothing more
        const dim3 G(ROWS / (8 * R * SETS * (COLS % 1024 ? 2 : 1)), pairs);
        const EMat w{w4, w8.q, w8.s};
        if (w4.q) k_exp<true, COLS, R, EPI, SETS, MOST><<<G, 256, 0, s>>>(w, own, ejobs, ROWS, TK, x_, y_, ys);
        else k_exp<false, COLS, R, EPI, SETS, MOST><<<G, 256, 0, s>>>(w, own, ejobs, ROWS, TK, x_, y_, ys);
        mark(what);
    }
    // ---- a step of writing: T tokens, of one chat or of several; every chat's own come one after the other
    template <int T>
    void step(const Work& W) {
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(ids, W.I.data(), W.I.size()), up(jobs, W.J.data(), W.J.size()), up(rg, W.R.data(), W.R.size());
        const int nj = (int) W.J.size(), pairs = T * TK;
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("w start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            few<T>(A.in, y, N, p, RATT, "w in");
            k_mq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, cs, q, at(A.k));
            mark("w queries");
            k_mq_att<<<dim3(KVG, nj), 256, 0, s>>>(jobs, q, at(A.k), ja, jsu, jmx);
            mark("w attention");
            k_mq_out<<<dim3(QH, T), VD, 0, s>>>(rg, ja, jsu, jmx, p, o);
            mark("w att. together");
            few<T>(A.out, o, DQ, part, N, "w back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("w join");
            const float* nx = l + 1 < NL ? L[(size_t) l + 1].n1 : nout;
            const int f = A.gu.rows / 2;
            if (A.router) {
                k_route_few<TK><<<T, 1024, 0, s>>>(A.router, A.bias, y, own, share);
                constexpr int MOST = T == 1 ? 1 : 4;
                if (T > 1) k_share<<<1, NE, 0, s>>>(own, pairs, ejobs);
                mark("w router");
                experts<2, MOST>(A.eu, A.fu, y, ehid, FE, pairs, "w experts up");
                experts<0, MOST>(A.ed, A.fd, ehid, d, N, pairs, "w experts down");
            }
            few<T, 2>(A.gu, y, N, hid, f, l ? "w shared up" : "w dense up");
            few<T>(A.dn, hid, f, part, N, l ? "w shared down" : "w dense down");
            if (A.router) k_join<true, TK><<<T, JT, 0, s>>>(part, d, share, nullptr, x, nx, y);
            else k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, nx, y);
            mark("w join");
        }
        words(y, T);
    }
    // ---- a chunk of reading: the segments of one chat or more
    template <bool UP>
    void tiles8(const Q8& w8, const Q4& w4, const int8_t* q_, const float* d_, const float* z_, float* y_, int nt, const char* what) {
        constexpr int ROWS = UP ? 2 * FE : N;
        if (w4.q) {
            const Four8 f{w4, ROWS, tiles, tok, q_, d_, z_, y_};
            k_four8<UP, 128, 3><<<dim3(ROWS / 64, nt), 128, 0, s>>>(f);
            k_four8<UP, 64, 5><<<dim3(ROWS / 64, nt), 64, 0, s>>>(f);
        } else {
            Exp8<UP> u{w8.q, w8.s, UP ? N : FE, ROWS, tiles, tok, q_, d_, y_, true};
            oss::k_gemm8<Exp8<UP>, 128, 3><<<dim3(ROWS / 64, nt), 128, 0, s>>>(u);
            u.many = false;
            oss::k_gemm8<Exp8<UP>, 64, 5><<<dim3(ROWS / 64, nt), 64, 0, s>>>(u);
        }
        mark(what);
    }
    void chunk(const Work& W) {
        const int T = (int) W.K.size(), ns = (int) W.S.size(), pairs = T * TK;
        hat = 0;
        up(tk, W.K.data(), W.K.size()), up(ids, W.I.data(), W.I.size());
        mark("");
        k_embed<<<T, JT, 0, s>>>(emb.q, emb.s, ids, x);
        k_join<false><<<T, JT, 0, s>>>(nullptr, nullptr, nullptr, nullptr, x, L[0].n1, y);
        mark("r start");
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            i8(y, N, T, xi, xd);
            many(A.in, T, xi, xd, p, "r in");
            k_mq_in<<<dim3(QH + 2 * KVG, T), VD, 0, s>>>(p, tk, cs, q, at(A.k));
            mark("r queries");
            for (int j = 0; j < ns; ++j) attend(A, W.S[(size_t) j], *W.pages[(size_t) j]);
            i8(o, DQ, T, xi, xd);
            many(A.out, T, xi, xd, part, "r back");
            k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, A.n2, y);
            mark("r join");
            k_i8s<<<dim3(N / 256, T), 256, 0, s>>>(y, N, xi, xd, xz);
            mark("r whole numbers");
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
                tiles8<true>(A.eu, A.fu, xi, xd, xz, ehid, nt, "r experts up");
                k_i8s<<<dim3(FE / 256, pairs), 256, 0, s>>>(ehid, FE, ei, ed, ez);
                mark("r whole numbers");
                tiles8<false>(A.ed, A.fd, ei, ed, ez, d, nt, "r experts down");
            }
            many<2>(A.gu, T, xi, xd, hid, l ? "r shared up" : "r dense up");
            i8(hid, f, T, xi, xd);
            many(A.dn, T, xi, xd, part, l ? "r shared down" : "r dense down");
            if (A.router) k_join<true, TK><<<T, JT, 0, s>>>(part, d, share, where, x, nx, y);
            else k_join<false><<<T, JT, 0, s>>>(part, nullptr, nullptr, nullptr, x, nx, y);
            mark("r join");
        }
    }
    // the attention of a segment over all the keys up to its own
    void attend(Layer& A, const Seg& z, const std::vector<int>& pages) {
        constexpr int TL = 4;   // queries a thread; with 8 the registers spill and it takes four times as long
        const int n = z.n, end = z.pos + n;
        up(pgs, pages.data(), (size_t) (end + PG - 1) / PG);
        k_mq_open<<<dim3((end + 63) / 64 * 2, KVG), 256, 0, s>>>(at(A.k), pgs, end, room8, k8, kd, v8, vd);
        mark("r keys, values");
        i8(q + (size_t) z.t0 * DQ, DQ, n, xi, xd);
        k_mq_read<TL><<<dim3((n + TL / 2 - 1) / (TL / 2), KVG), 128, 0, s>>>(xi, xd, k8, kd, v8, vd, room8, n, z.pos, p + (size_t) z.t0 * RATT, o + (size_t) z.t0 * DQ);
        mark("r attention");
    }

    // ---- the file
    void check() {
        if (g.s("general.architecture") != ARCH) throw std::runtime_error("small: not a minicpm5_moe file: " + g.s("general.architecture"));
        auto must = [&](const char* k, int64_t v) {
            if (g.i(std::string("minicpm5_moe.") + k) != v) throw std::runtime_error(std::string("small: this build wants ") + k + " = " + std::to_string(v));
        };
        must("block_count", NL), must("embedding_length", N), must("feed_forward_length", FD), must("attention.head_count", QH), must("attention.head_count_kv", KVG);
        must("attention.key_length", VD), must("rope.dimension_count", ROT), must("expert_count", NE), must("expert_used_count", TK), must("expert_feed_forward_length", FE);
        must("expert_shared_count", 1), must("leading_dense_block_count", 1), must("vocab_size", VOCAB);
        if (std::fabs(g.f("minicpm5_moe.expert_weights_scale") - ESC) > 1e-5) throw std::runtime_error("small: another factor on the experts' shares");
    }
    // the rows of Q4_K tensors, one of each in turn, experts kept together: the file's numbers, a block of 32 weights in one piece
    Q4 mat4(const std::vector<std::string>& names) {
        std::vector<const GTensor*> S;
        for (auto& n : names) S.push_back(&g.t(n));
        const int cols = (int) S[0]->ne[0], each = (int) (S[0]->ne[1] * S[0]->ne[2]), ns = (int) S.size(), nb = cols / 32;
        Q4 m;
        m.rows = each * ns, m.cols = cols;
        m.q = get<uint8_t>((size_t) m.rows * cols / 2), m.sm = get<uint16_t>((size_t) m.rows * nb), m.dd = get<uint32_t>((size_t) m.rows * (nb / 8));
        const int STEP = (32 << 20) / (cols / 2);
        uint16_t* hsm = hs;
        std::vector<uint32_t> hdd((size_t) STEP * (nb / 8));
        for (int r0 = 0; r0 < m.rows; r0 += STEP) {
            const int n = std::min(STEP, m.rows - r0);
            par((n + 255) / 256, [&](int c) {
                for (int i = c * 256; i < std::min(n, (c + 1) * 256); ++i) {
                    const int r = r0 + i;
                    const uint8_t* b = S[(size_t) (r % ns)]->data + (size_t) (r / ns) * (nb / 8) * 144;
                    uint8_t* o = (uint8_t*) hq + (size_t) i * (cols / 2);
                    for (int u = 0; u < nb / 8; ++u, b += 144) {
                        memcpy(&hdd[(size_t) i * (nb / 8) + u], b, 4);
                        for (int j = 0; j < 8; ++j, o += 16) {
                            int sc, least;
                            k_scale(b + 4, j, sc, least);
                            hsm[(size_t) i * nb + u * 8 + j] = (uint16_t) (sc | least << 8);
                            const uint8_t* a = b + 16 + 32 * (j >> 1);
                            for (int l = 0; l < 16; ++l) o[l] = (uint8_t) ((a[l] >> 4 * (j & 1) & 15) | (a[l + 16] >> 4 * (j & 1) & 15) << 4);
                        }
                    }
                }
            });
            CU(cudaMemcpy(m.q + (size_t) r0 * (cols / 2), hq, (size_t) n * (cols / 2), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(m.sm + (size_t) r0 * nb, hsm, (size_t) n * nb * 2, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(m.dd + (size_t) r0 * (nb / 8), hdd.data(), (size_t) n * (nb / 8) * 4, cudaMemcpyHostToDevice));
        }
        return m;
    }
    void load() {
        L.resize(NL);
        emb = mat({"token_embd.weight"}), head = mat({"output.weight"}), nout = floats("output_norm.weight", N);
        for (int l = 0; l < NL; ++l) {
            Layer& A = L[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            A.k = natt++;
            A.n1 = floats(b + "attn_norm.weight", N), A.n2 = floats(b + "ffn_norm.weight", N);
            A.in = mat({b + "attn_q.weight", b + "attn_gate.weight", b + "attn_k.weight", b + "attn_v.weight"}), A.out = mat({b + "attn_output.weight"});
            if (l == 0) {
                A.gu = mat({b + "ffn_gate.weight", b + "ffn_up.weight"}, true), A.dn = mat({b + "ffn_down.weight"});
                continue;
            }
            A.gu = mat({b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"}, true), A.dn = mat({b + "ffn_down_shexp.weight"});
            const std::string u1 = b + "ffn_gate_exps.weight", u2 = b + "ffn_up_exps.weight", dw = b + "ffn_down_exps.weight";
            const bool four = !env_i("SM_EIGHT", 0);
            if (four && g.t(u1).type == q4e::G_Q4_K && g.t(u2).type == q4e::G_Q4_K) A.fu = mat4({u1, u2}); else A.eu = mat({u1, u2}, true);
            if (four && g.t(dw).type == q4e::G_Q4_K) A.fd = mat4({dw}); else A.ed = mat({dw});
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
        CU(cudaFreeHost(hq)), CU(cudaFreeHost(hs));
    }
};
}  // namespace sm

// qwen_eye.hpp: a picture in, the numbers of its tokens out, for the Qwen3.5 family. The weights (the mmproj file) stay in the computer's memory and pass through the card
// a layer at a time, each while the one before it works; the rest happens in the memory that reading uses. So eyes take no memory of the card from the conversations.
#pragma once
#include "qw_eye.cuh"
#include "sm_core.hpp"

namespace sm {
class Eyes : public Core {
public:
    static constexpr bool SEES = true;
    int see_most = 0;   // tokens of the largest picture: 0, no eyes
    double see_ms = 0;
    long see_n = 0;

protected:
    using Core::Core;
    static constexpr int PC = 1024;                                                       // pieces worked on together
    struct Mat8 { size_t q, s; int rows, cols; };                                         // places in a layer's memory
    struct Part_ { Mat8 in, out, up, dn; size_t bi, bo, bu, bd, w1, b1, w2, b2, bytes; };   // a layer: products, their biases, the norms
    Part_ E{};
    struct { Mat8 a, b; size_t ba, bb, w, n, bytes; } F{};                                // the last part: a norm, two products
    std::vector<char> eye;                                                                // layers, last part
    std::vector<float> eye_w, eye_b, eye_tab;                                             // the first product, its bias, the table of places
    char* arena = nullptr;
    size_t arena_bytes = 0;
    cudaStream_t s2 = nullptr;

    static size_t up256(size_t b) { return (b + 255) & ~(size_t) 255; }
    static Mat8 put8(size_t& at, int rows, int cols) { Mat8 m{at, 0, rows, cols}; at = up256(at + (size_t) rows * cols), m.s = at, at = up256(at + (size_t) rows * (cols / 32) * 2); return m; }
    static size_t putf(size_t& at, size_t n) { const size_t r = at; return at = up256(at + n * 4), r; }
    static void split(const GTensor& t, const Mat8& m, char* to) {
        if (t.ne[0] != m.cols || t.ne[1] != m.rows) throw std::runtime_error("small: " + t.name + " has another shape");
        par((m.rows + 63) / 64, [&](int c) {
            std::vector<float> v((size_t) m.cols);
            uint8_t b[34];
            for (int r = c * 64; r < std::min(m.rows, (c + 1) * 64); ++r) {
                if (t.type != q4e::G_Q8_0) open_row(t, r, v.data());
                for (int j = 0; j < m.cols / 32; ++j) {
                    const uint8_t* p = t.type == q4e::G_Q8_0 ? t.data + ((size_t) r * (m.cols / 32) + j) * 34 : (block8(&v[(size_t) j * 32], b), b);
                    memcpy(to + m.q + (size_t) r * m.cols + j * 32, p + 2, 32), memcpy(to + m.s + ((size_t) r * (m.cols / 32) + j) * 2, p, 2);
                }
            }
        });
    }
    static void numbers_of(const GTensor& t, size_t n, char* to) {
        if ((size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]) != n) throw std::runtime_error("small: " + t.name + " has another shape");
        const size_t rows = n / (size_t) t.ne[0];
        for (size_t r = 0; r < rows; ++r) open_row(t, (int64_t) r, (float*) to + r * (size_t) t.ne[0]);
    }
    void open_eyes(const std::string& path, int most) {
        GgufMin v(path);
        auto must = [&](const char* k, int64_t x) { if (v.i(std::string("clip.vision.") + k) != x) throw std::runtime_error(std::string("small: this build wants eyes with ") + k + " = " + std::to_string(x)); };
        must("embedding_length", ED), must("block_count", EL), must("feed_forward_length", EF), must("attention.head_count", EH), must("patch_size", ECH), must("projection_dim", N), must("spatial_merge_size", 2);
        size_t a = 0;
        E.in = put8(a, 3 * ED, ED), E.out = put8(a, ED, ED), E.up = put8(a, EF, ED), E.dn = put8(a, ED, EF);
        E.bi = putf(a, 3 * ED), E.bo = putf(a, ED), E.bu = putf(a, EF), E.bd = putf(a, ED), E.w1 = putf(a, ED), E.b1 = putf(a, ED), E.w2 = putf(a, ED), E.b2 = putf(a, ED), E.bytes = a;
        a = 0;
        F.a = put8(a, 4 * ED, 4 * ED), F.b = put8(a, N, 4 * ED), F.ba = putf(a, 4 * ED), F.bb = putf(a, N), F.w = putf(a, ED), F.n = putf(a, ED), F.bytes = a;
        eye.resize(E.bytes * EL + F.bytes);
        for (int l = 0; l < EL; ++l) {
            char* to = eye.data() + E.bytes * l;
            const std::string b = "v.blk." + std::to_string(l) + ".";
            split(v.t(b + "attn_qkv.weight"), E.in, to), split(v.t(b + "attn_out.weight"), E.out, to), split(v.t(b + "ffn_up.weight"), E.up, to), split(v.t(b + "ffn_down.weight"), E.dn, to);
            numbers_of(v.t(b + "attn_qkv.bias"), 3 * ED, to + E.bi), numbers_of(v.t(b + "attn_out.bias"), ED, to + E.bo), numbers_of(v.t(b + "ffn_up.bias"), EF, to + E.bu), numbers_of(v.t(b + "ffn_down.bias"), ED, to + E.bd);
            numbers_of(v.t(b + "ln1.weight"), ED, to + E.w1), numbers_of(v.t(b + "ln1.bias"), ED, to + E.b1), numbers_of(v.t(b + "ln2.weight"), ED, to + E.w2), numbers_of(v.t(b + "ln2.bias"), ED, to + E.b2);
        }
        char* to = eye.data() + E.bytes * EL;
        split(v.t("mm.0.weight"), F.a, to), split(v.t("mm.2.weight"), F.b, to), numbers_of(v.t("mm.0.bias"), 4 * ED, to + F.ba), numbers_of(v.t("mm.2.bias"), N, to + F.bb);
        numbers_of(v.t("v.post_ln.weight"), ED, to + F.w), numbers_of(v.t("v.post_ln.bias"), ED, to + F.n);
        // a picture stands still: the two moments of the first product see the same points, so their weights are added
        std::vector<float> w2((size_t) EIN * ED);
        eye_w.resize(w2.size()), eye_b.resize(ED), eye_tab.resize((size_t) EPOS * EPOS * ED);
        numbers_of(v.t("v.patch_embd.weight"), w2.size(), (char*) eye_w.data()), numbers_of(v.t("v.patch_embd.weight.1"), w2.size(), (char*) w2.data());
        for (size_t i = 0; i < w2.size(); ++i) eye_w[i] += w2[i];
        numbers_of(v.t("v.patch_embd.bias"), ED, (char*) eye_b.data()), numbers_of(v.t("v.position_embd.weight"), eye_tab.size(), (char*) eye_tab.data());
        CU(cudaStreamCreate(&s2));
        see_most = most;
    }
    // what looking at P pieces takes of the arena, and where each thing is
    struct Plan { float *x, *y, *p, *hid, *xd, *Qd, *Kd, *Vd; float2* cs; int8_t *xi, *Q, *K, *V; char* slot; size_t bytes; int cap; };
    Plan plan(int P) const {
        Plan a{};
        a.cap = (P + 127) & ~127;
        size_t n = 0;
        auto take = [&](auto*& t, size_t k) { t = (std::remove_reference_t<decltype(t)>) (arena + n); n = up256(n + k * sizeof(*t)); };
        const size_t c = (size_t) a.cap;
        take(a.x, c * ED), take(a.y, (size_t) PC * ED), take(a.p, (size_t) PC * 3 * ED), take(a.hid, (size_t) PC * EF), take(a.xi, (size_t) PC * EF), take(a.xd, (size_t) PC * EF / 32);
        take(a.cs, (size_t) 2048 * 16);
        // the last part's weights go where the keys were, and on
        take(a.Q, c * ED), take(a.Qd, c * EH * 2), take(a.K, c * ED), take(a.Kd, c * EH * 2), take(a.V, c * ED), take(a.Vd, c * EH);
        take(a.slot, std::max({2 * E.bytes, F.bytes, (eye_w.size() + eye_b.size() + eye_tab.size()) * 4 + 1024}));
        a.bytes = n;
        return a;
    }
    Q8 in(const char* base, const Mat8& m) const { Q8 r; r.q = (int8_t*) (base + m.q), r.s = (uint16_t*) (base + m.s), r.rows = m.rows, r.cols = m.cols; return r; }

    // rgb [ph 16][pw 16][3] -> [ph pw / 4][N]
    std::vector<float> look(const uint8_t* rgb, int ph, int pw) {
        static_assert(N % 64 == 0, "small: rows in groups of 64");
        const int P = ph * pw;
        if (!see_most || P > 4 * see_most || P < 4 || ph % 2 || pw % 2 || std::max(ph, pw) > 2048) throw std::runtime_error("small: a picture of " + std::to_string(pw * ECH) + " x " + std::to_string(ph * ECH) + " points");
        CU(cudaStreamSynchronize(s));
        const auto t0 = Clock::now();
        const Plan a = plan(P);
        mark("");
        {   // the first product
            float* w = (float*) a.slot, *b = w + eye_w.size(), *tab = b + 256 / 4 * ((eye_b.size() * 4 + 255) / 256);
            uint8_t* im = (uint8_t*) a.Q;   // free until the layers begin: 3 x 256 bytes a piece, and there are 3 x ED
            CU(cudaMemcpyAsync(w, eye_w.data(), eye_w.size() * 4, cudaMemcpyHostToDevice, s)), CU(cudaMemcpyAsync(b, eye_b.data(), eye_b.size() * 4, cudaMemcpyHostToDevice, s));
            CU(cudaMemcpyAsync(tab, eye_tab.data(), eye_tab.size() * 4, cudaMemcpyHostToDevice, s)), CU(cudaMemcpyAsync(im, rgb, (size_t) P * EIN, cudaMemcpyHostToDevice, s));
            const float one = 1.f, zero = 0.f;
            for (int c = 0; c < P; c += PC) {
                const int n = std::min(PC, P - c);
                k_eye_cut<<<n, 256, 0, s>>>(im, pw, c, a.p);
                CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, ED, n, EIN, &one, w, EIN, a.p, EIN, &zero, a.x + (size_t) c * ED, ED));
                k_eye_place<<<n, 256, 0, s>>>(tab, b, ph, pw, c, a.x + (size_t) c * ED);
            }
            std::vector<float2> t((size_t) std::max(ph, pw) * 16);
            for (size_t i = 0; i < t.size(); ++i) { const double g = (double) (i / 16) * std::pow(10000., -2. * (double) (i % 16) / 32.); t[i] = make_float2((float) std::cos(g), (float) std::sin(g)); }
            CU(cudaMemcpyAsync(a.cs, t.data(), t.size() * 8, cudaMemcpyHostToDevice, s));
            CU(cudaStreamSynchronize(s));
            mark("eyes, first product");
        }
        cudaEvent_t done[2], here[2];
        for (int k = 0; k < 2; ++k) CU(cudaEventCreate(&done[k])), CU(cudaEventCreate(&here[k]));
        auto bring = [&](int l) {   // a layer's weights, when the layer that had their place is over
            CU(cudaEventSynchronize(done[l & 1]));
            CU(cudaMemcpyAsync(a.slot + (l & 1) * E.bytes, eye.data() + E.bytes * l, E.bytes, cudaMemcpyHostToDevice, s2));
            CU(cudaEventRecord(here[l & 1], s2));
        };
        bring(0);
        for (int l = 0; l < EL; ++l) {
            const char* W = a.slot + (l & 1) * E.bytes;
            auto f = [&](size_t o) { return (const float*) (W + o); };
            CU(cudaStreamWaitEvent(s, here[l & 1], 0));
            for (int c = 0; c < P; c += PC) {
                const int n = std::min(PC, P - c);
                k_eye_norm<<<n, 256, 0, s>>>(a.x + (size_t) c * ED, f(E.w1), f(E.b1), a.y);
                i8(a.y, ED, n, a.xi, a.xd);
                many(in(W, E.in), n, a.xi, a.xd, a.p, "eyes, products");
                k_eye_in<<<dim3(3 * EH, n), EV, 0, s>>>(a.p, f(E.bi), a.cs, pw, c, a.cap, a.Q, a.Qd, a.K, a.Kd, a.V, a.Vd);
                mark("eyes, keys");
            }
            for (int c = 0; c < P; c += PC) {
                const int n = std::min(PC, P - c);
                float* x = a.x + (size_t) c * ED;
                k_eye_att<8><<<dim3((n + 31) / 32, EH), 128, 0, s>>>(a.Q, a.Qd, a.K, a.Kd, a.V, a.Vd, P, a.cap, c, n, a.y);
                mark("eyes, attention");
                i8(a.y, ED, n, a.xi, a.xd);
                many(in(W, E.out), n, a.xi, a.xd, a.p, "eyes, products");
                k_eye_add<<<n, 256, 0, s>>>(a.p, f(E.bo), ED, x);
                k_eye_norm<<<n, 256, 0, s>>>(x, f(E.w2), f(E.b2), a.y);
                i8(a.y, ED, n, a.xi, a.xd);
                many(in(W, E.up), n, a.xi, a.xd, a.hid, "eyes, products");
                k_eye_gelu<0><<<n, 256, 0, s>>>(a.hid, f(E.bu), EF);
                i8(a.hid, EF, n, a.xi, a.xd);
                many(in(W, E.dn), n, a.xi, a.xd, a.p, "eyes, products");
                k_eye_add<<<n, 256, 0, s>>>(a.p, f(E.bd), ED, x);
                mark("eyes, sums");
            }
            CU(cudaEventRecord(done[l & 1], s));
            if (l + 1 < EL) bring(l + 1);
        }
        // four pieces, one token
        char* W = (char*) a.Q;
        auto f = [&](size_t o) { return (const float*) (W + o); };
        CU(cudaMemcpyAsync(W, eye.data() + E.bytes * EL, F.bytes, cudaMemcpyHostToDevice, s));
        std::vector<float> o((size_t) P / 4 * N);
        for (int c = 0; c < P; c += PC) {
            const int n = std::min(PC, P - c);
            k_eye_norm<<<n, 256, 0, s>>>(a.x + (size_t) c * ED, f(F.w), f(F.n), a.y);
            i8(a.y, 4 * ED, n / 4, a.xi, a.xd);
            many(in(W, F.a), n / 4, a.xi, a.xd, a.hid, "eyes, last products");
            k_eye_gelu<1><<<n / 4, 256, 0, s>>>(a.hid, f(F.ba), 4 * ED);
            i8(a.hid, 4 * ED, n / 4, a.xi, a.xd);
            many(in(W, F.b), n / 4, a.xi, a.xd, a.p, "eyes, last products");
            k_eye_gelu<2><<<n / 4, 256, 0, s>>>(a.p, f(F.bb), N);
            CU(cudaMemcpyAsync(o.data() + (size_t) c / 4 * N, a.p, (size_t) n / 4 * N * 4, cudaMemcpyDeviceToHost, s));
            mark("eyes, out");
        }
        CU(cudaStreamSynchronize(s));
        for (int k = 0; k < 2; ++k) CU(cudaEventDestroy(done[k])), CU(cudaEventDestroy(here[k]));
        if (prof) marks();
        see_ms += ms(t0), ++see_n;
        return o;
    }
};
}  // namespace sm

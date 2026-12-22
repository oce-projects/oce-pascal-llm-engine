// routes_dump.cpp 1.0.0: which 8 of the 256 experts every layer picks for every token of some texts, read with llama.cpp.
// routes_dump MODEL.gguf OUT.bin GPU_LAYERS THREADS CHUNK CHUNKS TEXT...
// OUT.bin: a record a chunk: int32 text index, tokens n, layers L, then L x n x 8 int32 (layer, token, pick).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "ggml-backend.h"
#include "llama.h"
constexpr int NL = 40, K = 8;
struct St { std::vector<int> v[NL]; };
static bool on_eval(ggml_tensor* t, bool ask, void* u) {
    int il = -1;
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || il < 0 || il >= NL) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_I32 || t->ne[0] != K) { std::fprintf(stderr, "unexpected picks tensor %s\n", t->name); std::exit(3); }
    auto& v = ((St*) u)->v[il];
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        int r[K]; ggml_backend_tensor_get(t, r, i * t->nb[1], sizeof r);
        v.insert(v.end(), r, r + K);
    }
    return true;
}
int main(int c, char** a) {
    if (c < 8) { std::fprintf(stderr, "usage: see the top of the source\n"); return 2; }
    const int ngl = std::atoi(a[3]), th = std::atoi(a[4]), N = std::atoi(a[5]), C = std::atoi(a[6]), B = 256;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
    llama_model* m = llama_model_load_from_file(a[1], mp);
    if (!m) return 1;
    St st;
    auto cp = llama_context_default_params();
    cp.n_ctx = N; cp.n_batch = cp.n_ubatch = B; cp.n_threads = cp.n_threads_batch = th; cp.cb_eval = on_eval; cp.cb_eval_user_data = &st;
    llama_context* x = llama_init_from_model(m, cp);
    if (!x) return 1;
    std::ofstream o(a[2], std::ios::binary);
    const llama_vocab* vo = llama_model_get_vocab(m);
    for (int f = 7; f < c; ++f) {
        std::stringstream ss; ss << std::ifstream(a[f]).rdbuf();
        const std::string s = ss.str();
        std::vector<llama_token> tk(s.size() + 8);
        const int n = llama_tokenize(vo, s.data(), (int) s.size(), tk.data(), (int) tk.size(), false, false);
        if (n < N) { std::fprintf(stderr, "%s: %d tokens, too short\n", a[f], n); return 1; }
        const int have = std::min(C, n / N);
        for (int k = 0; k < have; ++k) {
            llama_memory_clear(llama_get_memory(x), true);
            for (auto& v : st.v) v.clear();
            const int at = (int) ((long long) (n - N) * k / std::max(1, have - 1));   // chunks spread over the whole text
            for (int i = 0; i < N; i += B) {
                llama_batch b = llama_batch_init(B, 0, 1);
                b.n_tokens = B;
                for (int j = 0; j < B; ++j) b.token[j] = tk[at + i + j], b.pos[j] = i + j, b.n_seq_id[j] = 1, b.seq_id[j][0] = 0, b.logits[j] = 1;
                const int rc = llama_decode(x, b); llama_batch_free(b);
                if (rc) { std::fprintf(stderr, "decode %d\n", rc); return 1; }
            }
            const int h[3] = {f - 7, N, NL}; o.write((const char*) h, sizeof h);
            for (auto& v : st.v) {
                if (v.size() != (size_t) N * K) { std::fprintf(stderr, "picks missing: %zu\n", v.size()); return 4; }
                o.write((const char*) v.data(), v.size() * 4);
            }
            std::fprintf(stderr, "text %d chunk %d of %d\n", f - 7, k + 1, have);
        }
    }
    llama_free(x); llama_model_free(m);
}

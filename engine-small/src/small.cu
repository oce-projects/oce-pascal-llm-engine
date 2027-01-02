// small.cu: engine-small 0.7.0 (2 Jan 2027), small models on one Tesla P40 for several chats at a time: they write together, and the weights are read once for
// all of them; a prompt is read in chunks between the steps. What a chat has read is kept (its state in the computer's memory, its keys on the card), so a
// turn reads only what is new, and chats that begin with the same text share it. Built for one model: Ling-3.0-tiny, with SM_QWEN the small
// Qwen3.5 (4: the 4B and FrogNano-4B; 2: the 2B), all of them in Q8_0, with SM_MINICPM5 MiniCPM5-15B-A2.5B in Q4_K_M, or
// with SM_DORY Nemotron-Labs-Dory2.0-4B, whose middle layers are gone through 1 to 4 times, as each chat asks, or with SM_NANBEIGE Nanbeige4.3-3B.
//   small --serve --model FILE.gguf [--slots 6] [--context 131072] [--pool TOKENS]
//     with --eyes MMPROJ.gguf [--sight 2048: the tokens of the largest picture], a model of the Qwen3.5 family sees pictures; --look FILE WIDTH HEIGHT OUT: a check,
//     the numbers of a picture's tokens (raw RGB bytes in, 32-bit floats out)
//   small --model FILE.gguf --ids FILE [--greedy N] [--copies K | --together] [--top FILE] | --ids FILE --score N [--windows W] [--each FILE]: the text's
//   perplexity in windows of N, and the loss of every word.   --loops K: Dory's loops here (2)
// Settings: SM_CHUNK (2048), SM_KEYS (2048, MiniCPM5 1024: keys a piece when reading), SM_KEEP_MIB (the card's memory left free, 300), SM_SNAPS (places to come back to, in the
// computer's memory: 64 of 23 MiB for Ling, 32 of 57 MiB for the 4B), SM_LOOKUP (7: the most drafts a step a chat takes from its own text, 0 none), SM_WORDS=FILE
// (the words of the draft layer, 32-bit numbers; without it there is no draft layer), SM_BETWEEN (4: steps of writing between two chunks of reading), SM_TELL=1 (what steps cost, after every reply), SM_PROF=1
// (where the time goes), SM_EXACT=1 (a check: prompts are read by the way of writing), SM_PICS (16: pictures whose numbers are remembered)
// The protocol, a line each way (numbers as text). To the engine:
//   G id tokens max temperature top_p top_k min_p seed marks stops guided [loops [pictures]], then three lines: the tokens; the marks (places worth keeping); the stop
//     tokens; and with pictures a fourth: number rows columns of each. A picture's number is negative and its own (made from its points); each of its rows x columns
//     tokens is that number. Kept places are so found again with the same picture, and only with it
//   P number rows columns, then a line: its points, 32 rows x 32 columns x 3 bytes in base64
//   W id token                           the next token of a guided chat      C id   stop it
// From it: READY slots context pool loops sight | N id number (that picture is needed) | R id tokens kept ms (the prompt is read) | T id token | K id token:value .. (a guided chat: the 64 best, choose) |
// D id reason written ms drafted held (stop, length, cancelled, full, error) | E id text
#include <poll.h>
#include <unistd.h>

#include <fstream>
#include <list>
#include <random>
#include <sstream>

#if defined SM_QWEN
#include "qwen_model.hpp"
#elif defined SM_MINICPM5
#include "minicpm_model.hpp"
#elif defined SM_DORY
#include "dory_model.hpp"
#elif defined SM_NANBEIGE
#include "nanbeige_model.hpp"
#else
#include "ling_model.hpp"
#endif

namespace sm {
struct Snap {   // what was read up to a place: the tokens, the state (in the computer's memory), the pages of its keys
    std::vector<int> toks, pages;
    float* st = nullptr;
    long used = 0;
    int seen_by = 0, loops = 1;
};
struct Shot { int id, rows, cols; };                     // a picture of a request: its number, its size in tokens
struct Spread { int at, rows, cols, from, id; };            // and in a chat: its first token, and where it turns from
struct Sight {   // what is known of a picture: its points until it is looked at, then its tokens' numbers
    int rows = 0, cols = 0;
    std::vector<uint8_t> rgb;
    std::vector<float> e;
    long used = 0;
};
struct Ask {
    long id = 0;
    std::vector<Shot> shots;
    bool told = false;     // the picture it lacks was asked for
    std::vector<int> toks, marks, stops;
    int max = 0, top_k = 20, loops = 2;   // loops: of a model whose layers loop
    float temp = 1.f, top_p = 1.f, min_p = 0.f;
    unsigned long long seed = 0;
    bool guided = false;   // whoever asks chooses the tokens
    Clock::time_point t0;
};
struct Chat {
    bool on = false, reading = false, waiting = false;   // waiting: for the choice of a token
    Ask a;
    std::vector<int> toks, pages;   // all its tokens; the pages of its keys
    std::vector<Spread> runs;          // its pictures
    int fed = 0, wrote = 0, kept = 0, last_mark = 0, drafted = 0, held = 0;
    int seen_by = 0;                // the draft layer has the keys of the tokens before this one
    std::mt19937_64 rng;
    Clock::time_point t1;
    // where each three tokens were last seen, by their hash: what came after them is the draft of what comes now
    std::vector<int> seen;
    int noted = 0;
    static size_t at3(const int* p) { return (size_t) (((uint64_t) p[0] * 0x9E3779B97F4A7C15ull ^ (uint64_t) p[1] * 0xC2B2AE3D27D4EB4Full ^ (uint64_t) p[2] * 0x165667B19E3779F9ull) >> 47); }
    // the place after the last time the text had its present ending (0: never), and how many tokens before it agree
    int find(int& same) {
        const int n = (int) toks.size();
        if (seen.empty()) seen.assign((size_t) 1 << 17, 0);
        for (noted = std::max(noted, 3); noted < n; ++noted) seen[at3(&toks[(size_t) noted - 3])] = noted;
        if (n < 4) return 0;
        const int e = seen[at3(&toks[(size_t) n - 3])];
        for (same = 0; e && same < 32 && same < e && toks[(size_t) (e - 1 - same)] == toks[(size_t) (n - 1 - same)];) ++same;
        return same >= 3 ? e : 0;
    }
};
struct Row {   // a chat's piece of a step of writing
    int chat, n, same;              // same: how long the text before its drafts agreed with the place they come from; -1: the draft layer's
    std::vector<int> t;
    std::vector<double> chance;     // the draft layer's own, for each of its drafts
};

class Engine : public Model {
public:
    int slots, ctx;
    double t_read = 0, t_write = 0;
    long n_read = 0, n_write = 0, n_steps = 0, n_draft = 0, n_held = 0;

    Engine(const std::string& path, int slots_, int ctx_, long pool_tokens, const std::string& eyes = "", int sight = 2048) : Model(path), slots(slots_), ctx(ctx_) {
        const auto t0 = Clock::now();
        CHUNK = std::min(2048, std::max(64, env_i("SM_CHUNK", 2048))) / 64 * 64;
        KEYS = std::min(PG, std::max(256, env_i("SM_KEYS", Model::KEYS0))) / 32 * 32;
        if (slots < 1 || slots > MAXB) throw std::runtime_error("small: 1 to 8 slots");
        check();
        load();
        if (!eyes.empty()) open_eyes(eyes, sight);
        memory(slots, ctx, lookup > 0 || DRAFTS);
        for (int k = 1; k <= Model::LOOPS; ++k)
            for (int t = 0; t <= MAXB; ++t) costs[k][t] = Model::guess(k, t);
        size_t fr = 0, all = 0;
        CU(cudaStreamSynchronize(s));
        CU(cudaMemGetInfo(&fr, &all));
        const size_t keep = (size_t) env_i("SM_KEEP_MIB", 300) << 20, a_page = PAGE * 2 * natt;
        const long most = fr > keep + (64u << 20) ? (long) ((fr - keep - (64u << 20)) / a_page) : 0;
        const long want = (pool_tokens > 0 ? (pool_tokens + PG - 1) / PG : (long) slots * ((ctx + PG - 1) / PG)) * Model::per(Model::LOOPS);
        pool_pages = (int) std::min(most, want);
        if (pool_pages < 2 * Model::per(Model::LOOPS)) throw std::runtime_error("small: no room for the keys on the card");
        pool = get<__half>(PAGE * natt * pool_pages);
        CU(cudaMemset(pool, 0, PAGE * natt * pool_pages * 2));   // what was never written is looked at with weight 0: it must be a number
        ref.assign((size_t) pool_pages, 0);
        for (int i = pool_pages - 1; i >= 0; --i) freep.push_back(i);
        chats.resize((size_t) slots);
        max_snaps = std::max(2, env_i("SM_SNAPS", CST > (8u << 20) ? 32 : 64));
        fprintf(stderr, "small 0.7.0: %s, %d chats, %d positions each, room for %d in all; %.0f MiB on the card; ready in %.1f s\n", NAME, slots, ctx, positions(), used / 1048576., ms(t0) / 1000);
    }

    int positions() const { return pool_pages / Model::per(2) * PG; }   // in all; of a model that loops, with two loops

    std::vector<Chat> chats;
    std::map<int, Sight> sights;
    bool lacks = false;                                                   // the request that was not admitted waits for a picture
    std::function<void(long, int)> on_need;                               // a request needs a picture
    std::function<void(const Chat&, int)> on_token;                       // a word
    std::function<void(const Chat&, int)> on_choice;                      // a guided chat's best words are in this row
    std::function<void(const Chat&, double)> on_read;                     // the prompt is read, in ms
    std::function<void(const Chat&, const char*, double)> on_done;        // why, ms of writing

    int free_slot() const {
        for (int i = 0; i < slots; ++i)
            if (!chats[(size_t) i].on) return i;
        return -1;
    }
    bool active() const { return std::any_of(chats.begin(), chats.end(), [](const Chat& c) { return c.on && !c.waiting; }); }   // the card has something to do
    bool busy() const { return std::any_of(chats.begin(), chats.end(), [](const Chat& c) { return c.on; }); }
    // a request takes a slot. false: no slot or no room now. Throws when it can never run
    bool admit(Ask& a) {
        const int i = free_slot();
        if (i < 0) return false;
        const int n = (int) a.toks.size();
        a.loops = std::min(Model::LOOPS, std::max(1, a.loops));
        if (n < 1 || n >= ctx) throw std::runtime_error("the prompt has " + std::to_string(n) + " tokens, the context is " + std::to_string(ctx));
        std::vector<Spread> runs = pictures(a);
        const int per = Model::per(a.loops);   // pages for every PG positions
        const int all = std::min((n + PG) / PG + 1, (ctx + PG - 1) / PG);   // blocks of PG positions: for the prompt and a beginning of the reply
        if (all * per > pool_pages) throw std::runtime_error("no room for a prompt of " + std::to_string(n) + " tokens");
        Snap* b = nullptr;   // the longest thing read before that this prompt begins with; of a model that keeps nothing but keys, as much of it as agrees
        int from = 0;
        for (Snap& z : snaps) {
            if (Model::LOOPS > 1 && z.loops != a.loops) continue;   // its states are of other loops
            const int most = std::min((int) z.toks.size(), n - 1), m = (int) (std::mismatch(z.toks.begin(), z.toks.begin() + most, a.toks.begin()).first - z.toks.begin());
            if (m > from && (Model::FREE || m == (int) z.toks.size())) b = &z, from = m;
        }
        if (b) b->used = ++tick;
        lacks = false;
        for (const Spread& r : runs) {
            const auto z = sights.find(r.id);
            if (z != sights.end()) { z->second.used = ++tick; continue; }
            if (r.at + r.rows * r.cols <= from) continue;   // read before
            lacks = true;
            if (!a.told && on_need) on_need(a.id, r.id);
        }
        if (lacks) { a.told = true; return false; }
        const int whole = from / PG, need = (all - whole) * per;
        if (!room(need, b)) return false;
        Chat& c = chats[(size_t) i];
        c = Chat();
        c.a = std::move(a), c.toks = c.a.toks, c.runs = std::move(runs), c.on = c.reading = true, c.fed = c.kept = c.last_mark = from, c.seen_by = b ? b->seen_by : 0, c.rng.seed(c.a.seed), c.t1 = Clock::now();
        float* mine = st + (size_t) i * CST;
        if (b) {
            for (int j = 0; j < whole * per; ++j) c.pages.push_back(b->pages[(size_t) j]), ++ref[(size_t) c.pages.back()];
            for (int u = 0; u < per && from % PG; ++u) {   // the page it ends in goes on differently: a copy
                const int pg = page();
                c.pages.push_back(pg);
                for (int l = 0; l < natt; ++l) CU(cudaMemcpyAsync(at(l) + pg * PAGE, at(l) + b->pages[(size_t) (whole * per + u)] * PAGE, PAGE * 2, cudaMemcpyDeviceToDevice, s));
            }
            CU(cudaMemcpyAsync(mine, b->st, CST * 4, cudaMemcpyHostToDevice, s));
            CU(cudaStreamSynchronize(s));
        } else CU(cudaMemsetAsync(mine, 0, CST * 4, s));
        return true;
    }
    void finish(int i, const char* why) {
        Chat& c = chats[(size_t) i];
        if (c.fed > c.last_mark) keep(i);
        if (on_done) on_done(c, why, ms(c.t1));
        for (int pg : c.pages) drop(pg);
        c = Chat();
    }
    // one chunk of reading, if a chat has something to read
    bool read() {
        std::vector<Row> S;
        int room_ = CHUNK;
        for (int i = 0; i < slots && room_ > 0; ++i) {
            Chat& c = chats[(size_t) i];
            if (!c.on || !c.reading) continue;
            const int end = stop_at(c), n = std::min(end - c.fed, room_);
            if (n <= MAXB && !exact && end - c.fed <= MAXB) continue;   // write() takes it along
            if (!grow(c, c.fed + n)) { finish(i, "full"); continue; }
            S.push_back(Row{i, n, 0, {c.toks.begin() + c.fed, c.toks.begin() + c.fed + n}});
            room_ -= n;
        }
        if (S.empty()) return false;
        see(S);
        const auto t0 = Clock::now();
        if (exact) {   // a check: the prompt by the way of writing, whose numbers are not rounded to 8 bits
            Chat& c = chats[(size_t) S[0].chat];
            while (c.fed < (int) c.toks.size()) {
                if (!grow(c, c.fed + 1)) { finish(S[0].chat, "full"); return true; }
                step<1>(work({Row{S[0].chat, 1, 0, {c.toks[(size_t) c.fed]}}}, true)), ++c.fed;
                CU(cudaStreamSynchronize(s));
            }
            read_done(S[0].chat, 0);
            return true;
        }
        std::vector<int> last, lw;
        by_loops(S);
        catch_up(0, &S);
        chunk(work(S, false));
        int rows = 0;
        for (const Row& z : S) {
            Chat& c = chats[(size_t) z.chat];
            c.fed += z.n, rows += z.n, c.seen_by = c.fed;
            if (c.fed == (int) c.toks.size()) last.push_back(rows - 1), lw.push_back(z.chat);
        }
        if (!last.empty()) {
            for (size_t j = 0; j < last.size(); ++j) CU(cudaMemcpyAsync(sel + j * N, y + (size_t) last[j] * N, N * 4, cudaMemcpyDeviceToDevice, s));
            words(sel, (int) last.size());
        }
        CU(cudaStreamSynchronize(s));
        if (prof) marks();
        t_read += ms(t0), n_read += rows;
        for (const Row& z : S) {
            Chat& c = chats[(size_t) z.chat];
            const auto l = std::find(lw.begin(), lw.end(), z.chat);
            if (l != lw.end()) read_done(z.chat, (int) (l - lw.begin()));
            else if (std::find(c.a.marks.begin(), c.a.marks.end(), c.fed) != c.a.marks.end()) keep(z.chat);
        }
        return true;
    }
    // a step of writing: a token for every chat that writes, and drafts of its next ones; the last few tokens of a prompt come along
    bool write() {
        std::vector<Row> R;
        int left = MAXB, writers = 0;
        for (int i = 0; i < slots; ++i) {
            Chat& c = chats[(size_t) i];
            if (!c.on || c.reading || c.waiting) continue;
            if (!grow(c, c.fed + 1)) { finish(i, "full"); continue; }
            R.push_back(Row{i, 1, 0, {c.toks.back()}}), --left, ++writers;
        }
        for (int i = 0; i < slots && left > 0; ++i) {
            Chat& c = chats[(size_t) i];
            if (!c.on || !c.reading || stop_at(c) - c.fed > MAXB) continue;
            const int n = std::min(stop_at(c) - c.fed, left);
            if (!grow(c, c.fed + n)) { finish(i, "full"); continue; }
            R.push_back(Row{i, n, 0, {c.toks.begin() + c.fed, c.toks.begin() + c.fed + n}}), left -= n;
        }
        if (R.empty()) return false;
        see(R);
        catch_up(7);
        const auto t0 = Clock::now();
        if (Model::LOOPS > 1) {   // a step takes as long as its chat with the most loops
            int k = 1;
            for (const Row& r : R) k = std::max(k, chats[(size_t) r.chat].a.loops);
            cost = costs[k];
        }
        drafts(R, writers, left);
        by_loops(R);
        const auto t1 = Clock::now();
        const int T = MAXB - left;
        const Work w = work(R, true);
        switch (T) {
            case 1: step<1>(w); break;
            case 2: step<2>(w); break;
            case 3: step<3>(w); break;
            case 4: step<4>(w); break;
            case 5: step<5>(w); break;
            case 6: step<6>(w); break;
            case 7: step<7>(w); break;
            default: step<8>(w);
        }
        CU(cudaStreamSynchronize(s));
        if (prof) marks();
        const double took = ms(t1);
        t_write += ms(t0), ++n_steps;
        const double off = 0.05 * (std::min(took, 3 * cost[T]) - cost[T]);      // a pause of the computer is not the price of a step
        if (Model::LOOPS > 1) for (int t = 1; t <= MAXB; ++t) cost[t] += off;   // what a longer conversation adds, it adds to steps of every size
        else {   // each size learns its own; those not seen lately go back to the first guess, moved as this one is: one that looks dear is not tried, and would look dear forever
            cost[T] += off;
            for (int t = 1; t <= MAXB; ++t) if (t != T) cost[t] += 0.004 * (std::max(0.3 * Model::guess(1, t), Model::guess(1, t) + cost[T] - Model::guess(1, T)) - cost[t]);
        }
        int row = 0;
        for (const Row& r : R) {
            Chat& c = chats[(size_t) r.chat];
            if (c.reading) {
                c.fed += r.n, row += r.n, n_read += r.n;
                if (c.fed == (int) c.toks.size()) read_done(r.chat, row - 1);
                else if (std::find(c.a.marks.begin(), c.a.marks.end(), c.fed) != c.a.marks.end()) keep(r.chat);
                continue;
            }
            const char* end = nullptr;
            int j = 0;
            while (true) {   // the words of the rows, as long as the drafts were right
                end = take(c, row + j), ++j;
                if (end || c.waiting || j == r.n || c.toks.back() != r.t[(size_t) j]) break;
            }
            if (r.n > 1) {
                n_draft += r.n - 1, n_held += j - 1, c.drafted += r.n - 1, c.held += j - 1;
                if (r.same >= 0) {
                    double* p = chance[kind(r.same)];
                    p[0] = p[0] * 0.98 + (j - 1), p[1] = p[1] * 0.98 + std::min(j, r.n - 1);   // those tried: the first wrong one ends it
                } else for (int i = 0; i < r.n - 1; ++i) h_all = 0.98 * h_all + r.chance[(size_t) i], h_ok = 0.98 * h_ok + (i < j - 1);
                if (j < r.n && nrec) CU(cudaMemcpy2DAsync(st + (size_t) r.chat * CST, LS * 4, hist + (size_t) (row + j - 1) * nrec * SS, SS * 4, SS * 4, (size_t) nrec, cudaMemcpyDeviceToDevice, s));
            }
            c.fed += j, row += r.n, n_write += j;
            if (end) finish(r.chat, end);
            if (end && tell) {
                fprintf(stderr, "a step of 1 .. 8 tokens, ms:");
                for (int t = 1; t <= MAXB; ++t) fprintf(stderr, " %.1f", cost[t]);
                fprintf(stderr, "; drafts %ld of %ld held so far\n", n_held, n_draft);
            }
        }
        return true;
    }
    // a picture's points; the pictures that nobody reads now are forgotten, the oldest first, when there are too many
    void show(int id, Sight&& z) {
        if (sights.count(id)) return;
        const size_t most = (size_t) std::max(1, env_i("SM_PICS", 16));
        while (sights.size() >= most) {
            auto b = sights.end();
            for (auto k = sights.begin(); k != sights.end(); ++k) {
                const bool needed = std::any_of(chats.begin(), chats.end(), [&](const Chat& c) { return c.on && std::any_of(c.runs.begin(), c.runs.end(), [&](const Spread& r) { return r.id == k->first; }); });
                if (!needed && (b == sights.end() || k->second.used < b->second.used)) b = k;
            }
            if (b == sights.end()) break;
            sights.erase(b);
        }
        z.used = ++tick, sights.emplace(id, std::move(z));
    }
    // the token a guided chat was waiting for
    void choose(long id, int w) {
        for (int i = 0; i < slots; ++i) {
            Chat& c = chats[(size_t) i];
            if (!c.on || c.a.id != id || !c.waiting) continue;
            c.waiting = false;
            if (const char* end = put(c, w)) finish(i, end);
        }
    }
    // a check: how well a text is foretold, in windows of n tokens, over the second half of each, as llama.cpp's llama-perplexity counts it
    void score(const std::vector<int>& T, int n, int most, const std::string& each, int loops) {
        std::ofstream ef(each);   // a line a word: its loss
        double sum = 0;
        long cnt_ = 0;
        float out[MAXB];
        float* nll = get<float>(MAXB);
        for (int w = 0; w < most && (w + 1) * n <= (int) T.size(); ++w) {
            Ask a;
            a.toks.assign(T.begin() + w * n, T.begin() + (w + 1) * n), a.max = 1, a.loops = loops;
            if (!admit(a) || !grow(chats[0], n)) throw std::runtime_error("small: no room");
            Chat& c = chats[0];
            while (c.fed < n) {
                const int p0 = c.fed, m = exact ? 1 : std::min(CHUNK, n - p0);
                const Work v = work({Row{0, m, 0, {c.toks.begin() + p0, c.toks.begin() + p0 + m}}}, exact);
                if (exact) step<1>(v); else chunk(v);
                for (int r = 0; r < m; r += MAXB) {
                    const int k = std::min(MAXB, std::min(m - r, n - 1 - p0 - r));
                    if (k < 1 || p0 + r + k <= n / 2) continue;
                    hat = 0;
                    up(ids, &c.toks[(size_t) (p0 + r + 1)], (size_t) k);
                    words(y + (size_t) r * N, k);
                    k_nll<<<k, 256, 0, s>>>(logit, ids, nll);
                    CU(cudaMemcpyAsync(out, nll, (size_t) k * 4, cudaMemcpyDeviceToHost, s));
                    CU(cudaStreamSynchronize(s));
                    for (int i = 0; i < k; ++i)
                        if (p0 + r + i >= n / 2) {
                            sum += out[i], ++cnt_;
                            if (ef.is_open()) ef << out[i] << "\n";
                        }
                }
                CU(cudaStreamSynchronize(s));
                c.fed += m;
            }
            for (int pg : c.pages) drop(pg);
            c = Chat();
            fprintf(stderr, "window %d: perplexity so far %.4f (%ld words)\n", w + 1, std::exp(sum / cnt_), cnt_);
        }
    }
    // a check: the numbers of a picture's tokens, and how long they take
    int look_at(const std::string& file, int width, int height, const std::string& to, int times) {
        std::ifstream f(file, std::ios::binary);
        std::vector<uint8_t> v((size_t) width * (size_t) height * 3);
        if (!f.read((char*) v.data(), (std::streamsize) v.size())) throw std::runtime_error("small: " + file + " has not " + std::to_string(v.size()) + " bytes");
        std::vector<float> e;
        for (int i = 0; i < times; ++i) {
            const auto t0 = Clock::now();
            e = look(v.data(), height / 16, width / 16);
            fprintf(stderr, "looked at %d x %d: %zu tokens in %.1f ms\n", width, height, e.size() / N, ms(t0));
        }
        std::ofstream(to, std::ios::binary).write((const char*) e.data(), (std::streamsize) (e.size() * 4));
        report();
        return 0;
    }
    void report() {
        fprintf(stderr, "drafts %ld of %ld held, %ld passes of the draft layer; ", n_held, n_draft, n_pass);
        fprintf(stderr, "read %ld tokens, %.1f tok/s; wrote %ld tokens in %ld steps, %.1f tok/s, %.3f ms a step\n", n_read, n_read / std::max(1e-9, t_read) * 1e3, n_write, n_steps,
                n_write / std::max(1e-9, t_write) * 1e3, t_write / std::max(1L, n_steps));
        std::vector<std::pair<double, std::string>> v;
        double all = 0;
        for (auto& e : prof_) v.push_back({e.second.first, e.first}), all += e.second.first;
        std::sort(v.rbegin(), v.rend());
        for (auto& e : v) fprintf(stderr, "  %-22s %9.1f ms %5.1f %%  %8ld launches, %8.4f ms each\n", e.second.c_str(), e.first, 100 * e.first / all, prof_[e.second].second, e.first / prof_[e.second].second);
        prof_.clear();
        t_read = t_write = 0, n_read = n_write = n_steps = n_draft = n_held = n_pass = 0;
    }

private:
    const int lookup = std::min(MAXB - 1, std::max(0, env_i("SM_LOOKUP", MAXB - 1)));
    const bool tell = env_i("SM_TELL", 0) != 0;
    // what a step of 1 .. 8 tokens takes, in ms, and how often drafts hold, by how long the text before them agrees: both learned on the way
    double costs[Model::LOOPS + 1][MAXB + 1], *cost = costs[1], chance[5][2] = {{1.5, 3}, {1.8, 3}, {2.1, 3}, {2.4, 3}, {2.7, 3}};
    static int kind(int same) { return same < 4 ? 0 : same < 6 ? 1 : same < 10 ? 2 : same < 20 ? 3 : 4; }
    int max_snaps = 64;
    long tick = 0;
    // the draft layer: how often what it thinks likely came true lately, against what it thought; what a pass of it takes, in ms
    double h_ok = 20., h_all = 20., pass = 1.5;
    double gain[MAXB + 1] = {9., 9., 9., 9., 9., 9., 9., 9., 9.};   // the words a first pass brought lately above what they cost, by the chats that write
    int idle[MAXB + 1] = {};                                        // steps since a first pass, where it was not worth its time
    long n_pass = 0;
    std::vector<int> freep, ref;
    std::list<Snap> snaps;
    bool pinned = true;            // the states' places can still be had in locked memory
    std::vector<float*> spare;

    // ---- pictures
    std::vector<Spread> pictures(const Ask& a) const {   // where a request's pictures are
        std::vector<Spread> r;
        int less = 0;   // a picture of r x c tokens goes on by max(r, c) places
        for (size_t i = 0; i < a.toks.size();) {
            if (a.toks[i] >= 0) { ++i; continue; }
            const auto z = std::find_if(a.shots.begin(), a.shots.end(), [&](const Shot& k) { return k.id == a.toks[i]; });
            const size_t n = z == a.shots.end() ? 0 : (size_t) z->rows * (size_t) z->cols;
            if (!n || i + n > a.toks.size() || std::any_of(a.toks.begin() + (long) i, a.toks.begin() + (long) (i + n), [&](int t) { return t != a.toks[i]; }) || !SEES || (long) n > see_most)
                throw std::runtime_error("a picture that does not add up");
            r.push_back(Spread{(int) i, z->rows, z->cols, (int) i - less, z->id});
            less += (int) n - std::max(z->rows, z->cols), i += n;
        }
        return r;
    }
    static Tok turned(const Chat& c, int chat, int pos, int j, int pg) {
        int p = pos;
        for (const Spread& r : c.runs) {
            if (pos < r.at) break;
            const int n = r.rows * r.cols, i = pos - r.at;
            if (i < n) return Tok{chat, pos, j, pg, r.from, r.from + i / r.cols, r.from + i % r.cols};
            p -= n - std::max(r.rows, r.cols);
        }
        return Tok{chat, pos, j, pg, p, p, p};
    }
    const float* face(const Chat& c, int pos) const {   // the numbers of a picture's token
        for (const Spread& r : c.runs)
            if (pos >= r.at && pos < r.at + r.rows * r.cols) {
                const auto z = sights.find(r.id);
                return z == sights.end() || z->second.e.empty() ? nullptr : z->second.e.data() + (size_t) (pos - r.at) * N;
            }
        return nullptr;
    }
    void see(const std::vector<Row>& R) {   // the pictures these rows are about to read are looked at
        for (const Row& r : R)
            for (int t : r.t) {
                if (t >= 0) continue;
                Sight& z = sights.at(t);
                if (z.e.empty()) z.e = look(z.rgb.data(), z.rows * 2, z.cols * 2), std::vector<uint8_t>().swap(z.rgb);
            }
    }

    // ---- the keys' pages and the places to come back to
    int page() {
        const int r = freep.back();
        freep.pop_back(), ref[(size_t) r] = 1;
        return r;
    }
    void drop(int pg) {
        if (--ref[(size_t) pg] == 0) freep.push_back(pg);
    }
    void forget(std::list<Snap>::iterator z) {
        for (int pg : z->pages) drop(pg);
        spare.push_back(z->st), snaps.erase(z);
    }
    bool room(int n, const Snap* but = nullptr) {   // n free pages, forgetting the oldest places if it must
        while ((int) freep.size() < n) {
            auto b = snaps.end();
            for (auto z = snaps.begin(); z != snaps.end(); ++z)
                if (&*z != but && (b == snaps.end() || z->used < b->used)) b = z;
            if (b == snaps.end()) return false;
            forget(b);
        }
        return true;
    }
    bool grow(Chat& c, int n) {
        if (n > ctx) return false;
        const int per = Model::per(c.a.loops);
        while ((int) c.pages.size() / per * PG < n) {
            if (!room(per)) return false;
            for (int u = 0; u < per; ++u) c.pages.push_back(page());
        }
        return true;
    }
    void keep(int i) {
        Chat& c = chats[(size_t) i];
        c.last_mark = c.fed;
        for (Snap& z : snaps)
            if ((int) z.toks.size() == c.fed && z.loops == c.a.loops && std::equal(z.toks.begin(), z.toks.end(), c.toks.begin())) { z.used = ++tick; return; }
        while ((int) snaps.size() >= max_snaps) {
            auto b = snaps.begin();
            for (auto z = snaps.begin(); z != snaps.end(); ++z)
                if (z->used < b->used) b = z;
            forget(b);
        }
        Snap z;
        const size_t b = CST * 4;
        if (!spare.empty()) z.st = spare.back(), spare.pop_back();
        else if (!pinned || cudaMallocHost(&z.st, b) != cudaSuccess) {   // some systems lock little memory (WSL2: about 1 GB): the rest in common memory, which copies more slowly
            if (pinned) cudaGetLastError(), pinned = false, std::fprintf(stderr, "small: no more locked memory after %zu places; the next ones go in common memory\n", snaps.size());
            if (!(z.st = (float*) std::malloc(b))) throw std::runtime_error("small: no memory for the state of a chat");
        }
        CU(cudaMemcpyAsync(z.st, st + (size_t) i * CST, b, cudaMemcpyDeviceToHost, s));
        CU(cudaStreamSynchronize(s));
        z.toks.assign(c.toks.begin(), c.toks.begin() + c.fed), z.used = ++tick, z.seen_by = c.seen_by, z.loops = c.a.loops;
        z.pages.assign(c.pages.begin(), c.pages.begin() + (c.fed + PG - 1) / PG * Model::per(c.a.loops));
        for (int pg : z.pages) ++ref[(size_t) pg];
        snaps.push_back(std::move(z));
    }

    static int stop_at(const Chat& c) {   // where reading stops next: the nearest mark, or the end
        int end = (int) c.toks.size();
        if (!Model::FREE)
            for (int m : c.a.marks)
                if (m > c.fed && m < end) end = m;
        return end;
    }
    void read_done(int i, int row) {
        Chat& c = chats[(size_t) i];
        c.reading = false;
        if (c.a.marks.empty()) keep(i);
        if (on_read) on_read(c, ms(c.t1));
        c.t1 = Clock::now();
        if (const char* end = take(c, row)) finish(i, end);
    }
    // the draft layer reads the tokens it has not seen, all but the last `leave` of a chat (only: of the chats in these rows): keys and values
    void catch_up(int leave, const std::vector<Row>* only = nullptr) {
        if (!drafts_on()) return;
        std::vector<Pair> P;
        auto go = [&] { if (!P.empty()) pairs(P), P.clear(), ++n_pass; };
        for (int i = 0; i < slots; ++i) {
            Chat& c = chats[(size_t) i];
            if (!c.on || (only && std::none_of(only->begin(), only->end(), [&](const Row& r) { return r.chat == i; }))) continue;
            if (c.fed - c.seen_by <= leave) continue;
            for (; c.seen_by < c.fed; ++c.seen_by) {
                P.push_back(pair(i, c.seen_by, c.toks[(size_t) c.seen_by], last(i, c.seen_by - 1), false));
                if (P.size() == MAXB) go();
            }
        }
        go();
    }
    struct Can {   // drafts a chat could have, and the chance that each holds, those before it included
        std::vector<int> t;
        std::vector<double> p;
        int same = 0;
        bool layer = false;   // the draft layer's: it can go on
    };
    // drafts for the chats that write, where they are worth their time: the chance that one holds against what one more token adds to the step. They come from the
    // chat's own text, where its present ending was there before, or from the draft layer
    void drafts(std::vector<Row>& R, int writers, int& left) {
        if (!hist || !left || !writers) return;
        std::vector<Can> C((size_t) writers);
        const double rate = writers / cost[writers];   // words a ms without drafts
        for (int k = 0; k < writers; ++k) {
            Chat& c = chats[(size_t) R[(size_t) k].chat];
            Can& z = C[(size_t) k];
            if (c.a.guided) continue;
            const int room_ = std::min(c.a.max - c.wrote - 1, ctx - (int) c.toks.size() - 1);
            const int e = lookup > 0 ? c.find(z.same) : 0, most = std::min({lookup, (int) c.toks.size() - e, room_});
            if (e && most > 0) {
                const double* h_ = chance[kind(z.same)], p = h_[0] / h_[1];
                double q = p;
                for (int i = 0; i < most && c.toks[(size_t) (e + i)] >= 0; ++i, q *= p) z.t.push_back(c.toks[(size_t) (e + i)]), z.p.push_back(q);
            }
            if (drafts_on() && room_ > 0 && (z.t.empty() || z.p[0] < 0.8)) z = Can(), z.layer = true;
        }
        if (drafts_on()) guesses(R, C, writers, left, rate);
        std::vector<size_t> at((size_t) writers, 0);
        double words = writers;
        while (left > 0) {
            int b = -1;
            for (int k = 0; k < writers; ++k)
                if (at[(size_t) k] < C[(size_t) k].t.size() && (b < 0 || C[(size_t) k].p[at[(size_t) k]] > C[(size_t) b].p[at[(size_t) b]])) b = k;
            if (b < 0) break;
            Can& z = C[(size_t) b];
            const int T = MAXB - left;
            const double p = z.p[at[(size_t) b]];
            if (p * cost[T] <= words * std::max(0.02 * cost[1], cost[T + 1] - cost[T])) break;
            Row& r = R[(size_t) b];
            if (!grow(chats[(size_t) r.chat], chats[(size_t) r.chat].fed + r.n + 1)) break;
            r.t.push_back(z.t[at[(size_t) b]]), r.same = z.layer ? -1 : z.same, ++r.n, --left, words += p, ++at[(size_t) b];
            if (z.layer) r.chance.push_back(p);
        }
    }
    Pair pair(int i, int pos, int w, const float* from_, bool want) const {
        const Chat& c = chats[(size_t) i];
        const int pg = c.pages[(size_t) (pos / PG * Model::per(c.a.loops))];
        return Pair{i, pos, w, pg, from_, &c.pages, want, turned(c, i, pos, 0, pg), w < 0 ? face(c, pos) : nullptr};
    }
    // the draft layer's words for the chats of C that want them: a pass gives one to each; it goes on while the next are worth their time
    void guesses(const std::vector<Row>& R, std::vector<Can>& C, int writers, int left, double rate) {
        if (gain[writers] < rate * pass && ++idle[writers] < 32) return;   // tried again now and then: the text changes
        idle[writers] = 0;
        const double hold = std::min(1.5, std::max(0.3, h_ok / h_all));
        std::vector<Pair> P;
        std::vector<int> who((size_t) slots, -1);
        for (int k = 0; k < writers; ++k) {
            const int i = R[(size_t) k].chat;
            Chat& c = chats[(size_t) i];
            if (!C[(size_t) k].layer) continue;
            who[(size_t) i] = k;
            for (; c.seen_by <= c.fed; ++c.seen_by) P.push_back(pair(i, c.seen_by, c.toks[(size_t) c.seen_by], last(i, c.seen_by - 1), c.seen_by == c.fed));
        }
        for (int depth = 1; !P.empty(); ++depth) {
            const auto t0 = Clock::now();
            std::vector<Guess> G;
            int n = 0;
            for (size_t a = 0; a < P.size(); a += MAXB, ++n, ++n_pass)
                for (const Guess& u : pairs({P.begin() + (long) a, P.begin() + (long) std::min(P.size(), a + MAXB)})) G.push_back(u);
            pass += 0.05 * (ms(t0) / n - pass);
            P.clear();
            double worth = 0;
            int have = 0;
            for (const Guess& u : G) {
                Can& z = C[(size_t) who[(size_t) u.chat]];
                z.t.push_back(u.w), z.p.push_back((z.p.empty() ? hold : z.p.back()) * u.p);
            }
            for (int k = 0; k < writers; ++k) have += (int) C[(size_t) k].t.size();
            if (have >= left && writers > 1 && depth > 1) break;
            const int T = std::min(MAXB - 1, writers + have);
            const double more = std::max(0.02 * cost[1], cost[T + 1] - cost[T]);
            if (depth == 1) {
                const double m1 = std::max(0.02 * cost[1], cost[writers + 1] - cost[writers]);
                double w = 0;
                for (const Guess& u : G) w += std::max(0., C[(size_t) who[(size_t) u.chat]].p.back() - rate * m1);
                gain[writers] += 0.1 * (w - gain[writers]);
            }
            for (const Guess& u : G) {
                Can& z = C[(size_t) who[(size_t) u.chat]];
                Chat& c = chats[(size_t) u.chat];
                const double next = z.p.back() * u.p;   // what the next one's chance will be, if it is as sure as this one
                if ((int) z.t.size() >= left || next <= rate * more || c.a.max - c.wrote - 1 <= (int) z.t.size() || !grow(c, c.fed + depth + 1)) continue;
                worth += next - rate * more;
                P.push_back(pair(u.chat, c.fed + depth, u.w, my + (size_t) u.chat * N, true));
            }
            if (worth <= rate * pass) break;
        }
    }
    // ---- the next word of a chat from row j. Not null: it ends, and why
    const char* take(Chat& c, int j) {
        const Ask& a = c.a;
        if (a.guided) {
            c.waiting = true;
            if (on_choice) on_choice(c, j);
            return nullptr;
        }
        if (a.temp <= 0.f || a.top_k == 1) return put(c, best(j, 1)[0].second);
        // the order of llama.cpp: the k best, of these the first that make up top_p, of these those above min_p, then the temperature
        const auto v = best(j, a.top_k > 0 ? std::min(a.top_k, TOPN) : TOPN);
        std::vector<double> e;
        double z = 0, sum = 0;
        for (auto& b : v) e.push_back(std::exp((double) b.first - v[0].first)), z += e.back();
        size_t n = 0, t = 0;
        while (n < v.size() && (sum += e[n++] / z) < a.top_p) {}
        while (n > 1 && e[n - 1] < a.min_p) --n;
        z = 0;
        for (size_t i = 0; i < n; ++i) z += e[i] = std::exp(((double) v[i].first - v[0].first) / a.temp);
        double r = std::uniform_real_distribution<double>(0., z)(c.rng);
        while (t + 1 < n && (r -= e[t]) > 0) ++t;
        return put(c, v[t].second);
    }
    const char* put(Chat& c, int w) {
        const Ask& a = c.a;
        c.toks.push_back(w), ++c.wrote;
        if (std::find(a.stops.begin(), a.stops.end(), w) != a.stops.end()) return "stop";
        if (on_token) on_token(c, w);
        return c.wrote >= a.max || (int) c.toks.size() >= ctx ? "length" : nullptr;
    }

    // the chats with the most loops first: a loop is then for the first so many tokens
    void by_loops(std::vector<Row>& R) const {
        if (Model::LOOPS > 1) std::stable_sort(R.begin(), R.end(), [&](const Row& a, const Row& b) { return chats[(size_t) a.chat].a.loops > chats[(size_t) b.chat].a.loops; });
    }
    // what a step of writing or a chunk of reading is about
    Work work(const std::vector<Row>& W, bool jobs_) const {
        Work w;
        for (const Row& r : W) {
            const Chat& c = chats[(size_t) r.chat];
            w.S.push_back(Seg{r.chat, (int) w.K.size(), r.n, c.fed}), w.many |= r.n > 1, w.pages.push_back(&c.pages);
            for (int j = 0; j < r.n; ++j) {
                const int pos = c.fed + j, t = (int) w.K.size(), a = (int) w.J.size();
                w.K.push_back(turned(c, r.chat, pos, j, c.pages[(size_t) (pos / PG * Model::per(c.a.loops))])), w.I.push_back(std::max(0, r.t[(size_t) j]));
                if (r.t[(size_t) j] < 0) w.E.resize((size_t) t + 1, nullptr), w.E[(size_t) t] = face(c, pos);
                if (Model::LOOPS > 1) w.L.push_back(c.a.loops), w.P.push_back(c.pages.data());
                if (!jobs_) continue;
                for (int k = 0; k <= pos; k += AKEYS) w.J.push_back(AJob{t, c.pages[(size_t) (k / PG * Model::per(c.a.loops))], k % PG, std::min(AKEYS, pos + 1 - k)});
                w.R.push_back(make_int2(a, (int) w.J.size()));
            }
        }
        return w;
    }
};

// ------------------------------------------------------------------ the two ways to run it
static std::vector<int> numbers(const std::string& l) {
    std::vector<int> v;
    const char* p = l.c_str();
    for (char* e;; p = e) {
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
    }
    return v;
}
static bool points(const std::string& l, std::vector<uint8_t>& o) {   // base64; o has the size it must have
    static const std::vector<int8_t> V = [] {
        std::vector<int8_t> v(256, -1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) v[(size_t) (uint8_t) a[i]] = (int8_t) i;
        return v;
    }();
    size_t n = 0;
    uint32_t w = 0;
    int b = 0;
    for (char c : l) {
        const int v = V[(size_t) (uint8_t) c];
        if (v < 0) break;
        w = w << 6 | (uint32_t) v, b += 6;
        if (b < 8) continue;
        if (n == o.size()) return false;
        o[n++] = (uint8_t) (w >> (b -= 8));
    }
    return n == o.size();
}
static int serve(Engine& E) {
    const int between = std::max(1, env_i("SM_BETWEEN", 4));
    auto say = [](const std::string& t) {
        for (size_t o = 0; o < t.size();) {
            const ssize_t n = ::write(1, t.data() + o, t.size() - o);
            if (n <= 0) _exit(0);
            o += (size_t) n;
        }
    };
    std::string out, in;
    E.on_token = [&](const Chat& c, int w) { out += "T " + std::to_string(c.a.id) + " " + std::to_string(w) + "\n"; };
    E.on_choice = [&](const Chat& c, int j) {
        out += "K " + std::to_string(c.a.id);
        char b[48];
        for (auto& w : E.best(j)) snprintf(b, sizeof b, " %d:%.5g", w.second, w.first), out += b;
        out += "\n";
    };
    E.on_read = [&](const Chat& c, double t) { out += "R " + std::to_string(c.a.id) + " " + std::to_string(c.a.toks.size()) + " " + std::to_string(c.kept) + " " + std::to_string(t) + "\n"; };
    E.on_done = [&](const Chat& c, const char* why, double t) { out += "D " + std::to_string(c.a.id) + " " + why + " " + std::to_string(c.wrote) + " " + std::to_string(t) + " " + std::to_string(c.drafted) + " " + std::to_string(c.held) + "\n"; };
    E.on_need = [&](long id, int p) { out += "N " + std::to_string(id) + " " + std::to_string(p) + "\n"; };
    say("READY " + std::to_string(E.slots) + " " + std::to_string(E.ctx) + " " + std::to_string(E.positions()) + " " + std::to_string(Model::LOOPS) + " " + std::to_string(E.see_most) + "\n");
    std::list<Ask> wait;
    std::vector<std::string> lines;
    bool open = true;
    size_t looked = 0;   // of what came in: no end of a line before this
    while (open || E.busy() || !wait.empty()) {
        // what came in
        while (open) {
            pollfd f{0, POLLIN, 0};
            if (::poll(&f, 1, E.active() || !lines.empty() || (!wait.empty() && !E.lacks) ? 0 : 1000) <= 0) break;
            char b[65536];
            const ssize_t n = ::read(0, b, sizeof b);
            if (n <= 0) { open = false; break; }
            in.append(b, (size_t) n);
            size_t from = 0;
            for (size_t e; (e = in.find('\n', std::max(from, looked))) != std::string::npos; from = e + 1) lines.push_back(in.substr(from, e - from));
            in.erase(0, from), looked = in.size();
        }
        size_t at = 0;
        while (at < lines.size()) {
            std::istringstream z(lines[at]);
            std::string what;
            z >> what;
            if (what == "C") {
                long id;
                z >> id;
                E.lacks = false;   // the one that waited for a picture may be gone
                wait.remove_if([&](const Ask& a) { if (a.id == id) out += "D " + std::to_string(id) + " cancelled 0 0\n"; return a.id == id; });
                for (int i = 0; i < E.slots; ++i)
                    if (E.chats[(size_t) i].on && E.chats[(size_t) i].a.id == id) E.finish(i, "cancelled");
                ++at;
            } else if (what == "W") {
                long id;
                int w;
                if (z >> id >> w) E.choose(id, w);
                ++at;
            } else if (what == "P") {
                if (at + 2 > lines.size()) break;
                int id = 0;
                Sight v;
                z >> id >> v.rows >> v.cols;
                if (id < 0 && v.rows > 0 && v.cols > 0 && (long) v.rows * v.cols <= E.see_most) {
                    v.rgb.resize((size_t) v.rows * (size_t) v.cols * 32 * 32 * 3);
                    if (points(lines[at + 1], v.rgb)) E.show(id, std::move(v));
                    else if (E.lacks && !wait.empty()) out += "E " + std::to_string(wait.front().id) + " a picture without all its points\n", wait.pop_front(), E.lacks = false;
                }
                at += 2;
            } else if (what == "G") {
                if (at + 4 > lines.size()) break;
                Ask a;
                size_t n, m, k, shots = 0;
                z >> a.id >> n >> a.max >> a.temp >> a.top_p >> a.top_k >> a.min_p >> a.seed >> m >> k >> a.guided;
                if (int l; z >> l) a.loops = l;
                if (size_t l; z >> l) shots = l;
                if (shots && at + 5 > lines.size()) break;
                if (shots) {
                    const std::vector<int> v = numbers(lines[at + 4]);
                    for (size_t i = 0; i + 3 <= v.size(); i += 3) a.shots.push_back(Shot{v[i], v[i + 1], v[i + 2]});
                }
                a.toks = numbers(lines[at + 1]), a.marks = numbers(lines[at + 2]), a.stops = numbers(lines[at + 3]), a.t0 = Clock::now();
                const bool bad = a.toks.size() != n || a.marks.size() != m || a.stops.size() != k || a.shots.size() != shots ||
                                 std::any_of(a.toks.begin(), a.toks.end(), [&](int t) { return t >= VOCAB || (t < 0 && !shots); });
                if (bad) out += "E " + std::to_string(a.id) + " a request that does not add up\n"; else wait.push_back(std::move(a));
                at += shots ? 5 : 4;
            } else ++at;
        }
        lines.erase(lines.begin(), lines.begin() + (long) at);
        while (!wait.empty()) {
            const long id = wait.front().id;
            try {
                if (!E.admit(wait.front())) {
                    if (!E.busy() && !E.lacks) throw std::runtime_error("no room");
                    break;
                }
            } catch (const std::exception& e) { out += "E " + std::to_string(id) + " " + e.what() + "\n"; }
            wait.pop_front();
        }
        const bool r = E.read();
        for (int i = 0; i < (r ? between : 1); ++i)
            if (!E.write()) break;
        if (!out.empty()) say(out), out.clear();
    }
    return 0;
}
}  // namespace sm

int main(int argc, char** argv) try {
    std::string model, ids, top, each, eyes, shot, seen;
    int width = 0, height = 0, sight = 2048;
    int slots = 0, ctx = 131072, greedy = 64, copies = 1, score = 0, windows = 8, loops = 2;
    long pool = 0;
    bool srv = false, together = false;   // together: the file's prompts at once, a chat each
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto v = [&] { if (i + 1 >= argc) throw std::runtime_error("small: " + a + " wants a value"); return std::string(argv[++i]); };
        if (a == "--serve") srv = true;
        else if (a == "--model") model = v();
        else if (a == "--slots") slots = std::stoi(v());
        else if (a == "--context") ctx = std::stoi(v());
        else if (a == "--pool") pool = std::stol(v());
        else if (a == "--ids") ids = v();
        else if (a == "--greedy") greedy = std::stoi(v());
        else if (a == "--copies") copies = std::stoi(v());
        else if (a == "--together") together = true;
        else if (a == "--top") top = v();
        else if (a == "--score") score = std::stoi(v());
        else if (a == "--windows") windows = std::stoi(v());
        else if (a == "--each") each = v();
        else if (a == "--loops") loops = std::stoi(v());
        else if (a == "--eyes") eyes = v();
        else if (a == "--sight") sight = std::stoi(v());
        else if (a == "--look") shot = v(), width = std::stoi(v()), height = std::stoi(v()), seen = v();
        else throw std::runtime_error("small: what is " + a);
    }
    if (model.empty()) throw std::runtime_error("small --serve --model FILE.gguf | --model FILE.gguf --ids FILE [--greedy N]");
    std::ifstream f(ids);
    std::vector<std::vector<int>> P;   // a line a prompt
    for (std::string l; std::getline(f, l);)
        if (auto v = sm::numbers(l); !v.empty()) P.push_back(v);
    if (P.empty() && !srv && shot.empty()) throw std::runtime_error("small: no tokens in " + ids);
    if (together) copies = (int) P.size();
    if (!eyes.empty() && !sm::Engine::SEES) throw std::runtime_error("small: this model has no eyes");
    sm::Engine E(model, slots ? slots : srv ? 6 : copies, ctx, pool, eyes, sight);
    if (srv) return sm::serve(E);
    if (!shot.empty()) return E.look_at(shot, width, height, seen, copies);
    if (score) {
        E.score(P[0], score, windows, each, loops);
        return 0;
    }
    std::map<long, std::vector<int>> got;
    std::ofstream tf(top);
    E.on_read = [&](const sm::Chat& c, double t) {
        fprintf(stderr, "prompt %ld: %zu tokens (%d kept) in %.1f ms\n", c.a.id, c.a.toks.size(), c.kept, t);
    };
    for (size_t p = 0; p < (together ? 1 : P.size()); ++p) {
        for (int k = 0; k < copies; ++k) {
            sm::Ask a;
            a.id = (long) p * 100 + k, a.toks = P[p + (together ? k : 0)], a.max = greedy, a.temp = 0.f, a.loops = loops;
            if (!E.admit(a)) throw std::runtime_error("small: no room");
        }
        bool first = true;
        E.on_token = [&](const sm::Chat& c, int w) {
            got[c.a.id].push_back(w);
            if (!first || top.empty() || copies > 1) return;
            first = false;
            for (auto& b : E.best(0, 10)) tf << b.second << ":" << b.first << " ";
            tf << "\n";
        };
        while (E.busy()) E.read(), E.write();
        for (int k = 0; k < copies; ++k) {
            if (k && got[(long) p * 100 + k] == got[(long) p * 100]) { printf("same\n"); continue; }
            for (int w : got[(long) p * 100 + k]) printf("%d ", w);
            printf("\n");
        }
        fflush(stdout);
        E.report();
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}


// test_pages.cpp - q4e_pages.hpp against a plain model of it: units hold, for each position, a hash of the conversation up to there; what a
// prompt goes on from must be its own start, to the last position. g++ -O2 -std=c++17 -o /tmp/test_pages test_pages.cpp && /tmp/test_pages
#include "../src/q4e_pages.hpp"
#include <cstdio>
#include <cstdint>
#include <random>
using S = PageStore<int>;
static std::vector<uint64_t> hashes(const std::vector<int>& t) {
    std::vector<uint64_t> h(t.size() + 1, 1469598103934665603ull);
    for (size_t i = 0; i < t.size(); ++i) h[i + 1] = (h[i] ^ (uint64_t) t[i]) * 1099511628211ull + 7;
    return h;
}
int main() {
    long reused = 0, whole = 0, total = 0, copied = 0, plain = 0, checks = 0, refused = 0;
    for (int seed = 0; seed < 60; ++seed) {
        std::mt19937 rng((unsigned) seed);
        auto R = [&](int n) { return (int) (rng() % (unsigned) n); };
        S st;
        const int units = 40 + R(200), su = 1 + R(6);
        st.init(units, su);
        std::vector<std::vector<uint64_t>> mem((size_t) units, std::vector<uint64_t>(S::PG, 0));   // a page's rows
        std::vector<uint64_t> state((size_t) units, 0);                                             // a state's first unit
        std::vector<int> cur;   // slot 0's conversation
        std::vector<uint64_t> rows;   // slot 0's rows
        uint64_t live = 0;            // slot 0's state
        std::vector<std::vector<int>> pool;
        for (int op = 0; op < 400; ++op) {
            // a prompt: some earlier one's start, or its whole, and something new
            std::vector<int> p;
            if (!pool.empty() && R(10)) {
                p = pool[(size_t) R((int) pool.size())];
                if (R(2)) p.resize((size_t) (1 + R((int) p.size())));
            }
            for (int i = 0, n = 1 + R(R(4) ? 300 : 4000); i < n; ++i) p.push_back(R(50000));
            if (p.size() > 9000) p.resize(9000);
            const int n = (int) p.size();
            const auto hp = hashes(p);
            auto keep_slot0 = [&] {
                const int m = (int) cur.size();
                if (m < 16) return;
                auto ref = st.take(st.su);
                if (!ref) return;
                state[(size_t) ref->u[0]] = live;
                std::vector<S::Mark> v = st.live;
                while (!v.empty() && v.back().pos >= m) v.pop_back();
                S::Mark e;
                e.pos = m, e.used = ++st.clock, e.st = ref;
                v.push_back(e);
                const int from = st.keep(cur, v, {});
                if (from < 0) { ++refused; return; }
                S::Conv& c = st.convs.back();
                for (int g = from; g < S::pages_of(m); ++g)
                    for (int i = g * S::PG; i < std::min(m, (g + 1) * S::PG); ++i) mem[(size_t) c.pages[(size_t) g]->u[0]][(size_t) (i - g * S::PG)] = rows[(size_t) i];
                copied += S::pages_of(m) - from, plain += S::pages_of(m);
            };
            int own = S::common(cur, p.data(), n - 1), kept = own == (int) cur.size() ? own : 0;
            if (kept != own)
                for (auto& m : st.live) if (m.pos <= own) kept = m.pos;
            S::Hit h = st.find(p.data(), n - 1);
            const bool park = h.pos > kept;
            const int branch = std::max(own, st.longest(p.data(), n - 1));
            if (park) st.touch(h);
            else st.touch_live(kept);
            if (own < (int) cur.size()) keep_slot0();
            if (park) {
                h = st.find(p.data(), n - 1);
                if (h.pos > kept) {
                    const S::Conv& c = st.convs[(size_t) h.c];
                    rows.assign((size_t) h.pos, 0);
                    for (int i = 0; i < h.pos; ++i) rows[(size_t) i] = mem[(size_t) c.pages[(size_t) (i / S::PG)]->u[0]][(size_t) (i % S::PG)];
                    live = state[(size_t) c.marks[(size_t) h.m].st->u[0]];
                    st.live.assign(c.marks.begin(), c.marks.begin() + h.m + 1);
                    kept = h.pos;
                }
            } else if (kept < (int) cur.size()) {
                live = 0;
                for (auto& m : st.live) if (m.pos == kept) live = state[(size_t) m.st->u[0]];
                if (!kept) live = hp[0];
            }
            st.guard = -1;
            st.drop_live(kept);
            rows.resize((size_t) kept);
            if (!kept) live = hp[0];
            // what is there must be the prompt's own start
            for (int i = 0; i < kept; ++i) if (rows[(size_t) i] != hp[(size_t) i + 1]) return printf("seed %d op %d: row %d of %d wrong\n", seed, op, i, kept), 1;
            if (live != hp[(size_t) kept]) return printf("seed %d op %d: the state at %d wrong (parked %d)\n", seed, op, kept, park), 1;
            reused += kept, total += n, ++checks, whole += own;
            // the read, with marks
            for (int i = kept; i < n; ++i) {
                rows.push_back(hp[(size_t) i + 1]);
                live = hp[(size_t) i + 1];
                if (i + 1 == branch || (i + 1) % 1500 == 0 || i + 1 == n - 1)
                    if (auto r = st.take(st.su)) state[(size_t) r->u[0]] = live, st.mark(i + 1, r, i + 1 == branch);
            }
            S::thin(st.live, 3, 1000);
            cur = p;
            for (int i = 0, m = R(200); i < m; ++i) cur.push_back(R(50000));   // the reply
            const auto hc = hashes(cur);
            for (int i = n; i < (int) cur.size(); ++i) rows.push_back(hc[(size_t) i + 1]);
            live = hc.back();
            if (pool.size() < 30) pool.push_back(cur); else pool[(size_t) R(30)] = cur;
            if (!st.sound()) return printf("seed %d op %d: units lost or held twice\n", seed, op), 1;
        }
    }
    printf("all right: %ld prompts, %ld of %ld tokens reused; %ld pages copied where whole copies take %ld; %ld times no room\n", checks, reused, total, copied, plain, refused);
}

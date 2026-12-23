#pragma once
// Kept conversations in shared pages (23 Dec 2026). The K/V rows of PG positions are a page; conversations that start the same share the
// pages of their common start. A recurrent state (GDN's sums, the convolutions, PLE's history) belongs to one position, so a prompt can
// go on from a kept conversation only at a mark: a position whose state is kept too. Before, a conversation was one block of bytes: it
// was of use only to a prompt that started with ALL of it (in a coding agent's requests a quarter of the tokens read were a start that had
// been read before), its start was copied again for every conversation that shared it, and the gaps between blocks had to be closed by
// moving gigabytes (4.8 s at worst).
//
// This file has no card in it: it says which units of the pool hold what (bench/test_pages.cpp tries it against a plain model of it);
// Engine (q4e.cu, "kept conversations") copies the bytes. A unit is a page's bytes a card; a state takes su units.
#include <algorithm>
#include <climits>
#include <memory>
#include <vector>

template <class Geo>
struct PageStore {
    static constexpr int PG = 512;   // positions a page (a multiple of 4: QSA's pooled keys are one for 4 positions)
    struct Blob {                    // units of the pool, given back when nobody holds them
        PageStore& s;
        std::vector<int> u;
        Blob(PageStore& st, std::vector<int> v) : s(st), u(std::move(v)) {}
        ~Blob() { s.free.insert(s.free.end(), u.begin(), u.end()); }
        Blob(const Blob&) = delete;
        Blob& operator=(const Blob&) = delete;
    };
    using Ref = std::shared_ptr<Blob>;
    struct Mark {
        int pos = 0;
        long used = 0;       // the oldest goes first
        bool keep = false;   // another prompt left the conversation here
        bool pin = false;    // never thrown out
        Ref st;
    };
    struct Conv {
        std::vector<int> toks;
        std::vector<Ref> pages;
        std::vector<Mark> marks;   // by position; the last one is at toks.size()
        std::vector<Geo> geo;      // its pictures: such a conversation shares nothing and is of use whole, as before
    };
    struct Hit {
        int c = -1, m = -1, pos = 0;   // conversation, mark, its position
    };

    int units = 0, su = 1;
    long clock = 0, guard = -1;    // guard: the stamp of the mark a prompt is about to go on from
    std::vector<int> free;         // (before what gives units back to it)
    std::vector<Conv> convs;
    std::vector<Mark> live;        // the marks of the conversation in engine slot 0, by position

    static int pages_of(int n) { return (n + PG - 1) / PG; }
    static int common(const std::vector<int>& t, const int* ids, int n) {
        const int m = std::min((int) t.size(), n);
        return (int) (std::mismatch(t.begin(), t.begin() + m, ids).first - t.begin());
    }
    void init(int n, int state_units) {
        units = n, su = state_units;
        free.resize((size_t) n);
        for (int i = 0; i < n; ++i) free[(size_t) i] = n - 1 - i;
    }
    int used_units() const { return units - (int) free.size(); }

    // the mark used longest ago goes, and with a conversation's last mark the pages past the one before it; false: none may go
    bool evict() {
        long best = LONG_MAX;
        int bc = -1, bm = -1;
        for (int c = 0; c < (int) convs.size(); ++c)
            for (int m = 0; m < (int) convs[(size_t) c].marks.size(); ++m) {
                const Mark& k = convs[(size_t) c].marks[(size_t) m];
                if (!k.pin && k.used != guard && k.used < best) best = k.used, bc = c, bm = m;
            }
        for (int m = 0; m < (int) live.size(); ++m)
            if (live[(size_t) m].used != guard && live[(size_t) m].used < best) best = live[(size_t) m].used, bc = -2, bm = m;
        if (bc == -1) return false;
        if (bc == -2) {
            live.erase(live.begin() + bm);
            return true;
        }
        Conv& c = convs[(size_t) bc];
        c.marks.erase(c.marks.begin() + bm);
        if (c.marks.empty()) {
            convs.erase(convs.begin() + bc);
            return true;
        }
        const int n = c.marks.back().pos;
        if (n < (int) c.toks.size()) c.toks.resize((size_t) n), c.pages.resize((size_t) pages_of(n));
        return true;
    }
    // n units, others thrown out for them; null: no room
    Ref take(int n) {
        if (n > units) return nullptr;
        while ((int) free.size() < n)
            if (!evict()) return nullptr;
        std::vector<int> u(free.end() - n, free.end());
        free.resize(free.size() - (size_t) n);
        return std::make_shared<Blob>(*this, std::move(u));
    }

    // the furthest mark a prompt of n tokens can go on from (pos 0: none)
    Hit find(const int* ids, int n) const {
        Hit h;
        for (int c = 0; c < (int) convs.size(); ++c) {
            const Conv& v = convs[(size_t) c];
            const int s = common(v.toks, ids, n);
            if (!v.geo.empty() && s < (int) v.toks.size()) continue;
            for (int m = (int) v.marks.size() - 1; m >= 0; --m)
                if (v.marks[(size_t) m].pos <= s) {
                    if (v.marks[(size_t) m].pos > h.pos) h = {c, m, v.marks[(size_t) m].pos};
                    break;
                }
        }
        return h;
    }
    // how much of the start of ids is in some kept conversation, a mark there or not
    int longest(const int* ids, int n) const {
        int s = 0;
        for (const Conv& v : convs)
            if (v.geo.empty()) s = std::max(s, common(v.toks, ids, n));
        return s;
    }
    // slot 0 is about to go back to its own mark at pos: the parking before that does not throw it out
    void touch_live(int pos) {
        for (Mark& m : live)
            if (m.pos == pos) m.used = guard = ++clock;
    }
    void touch(const Hit& h) { convs[(size_t) h.c].marks[(size_t) h.m].used = guard = ++clock; }

    // a mark of slot 0's conversation at pos, its state in st
    void mark(int pos, Ref st, bool keep) {
        for (Mark& m : live)
            if (m.pos == pos) {
                m.keep |= keep;
                return;
            }
        Mark m;
        m.pos = pos, m.used = ++clock, m.keep = keep, m.st = std::move(st);
        live.insert(std::upper_bound(live.begin(), live.end(), m, [](const Mark& a, const Mark& b) { return a.pos < b.pos; }), m);
    }
    void drop_live(int p) {   // those past position p
        while (!live.empty() && live.back().pos > p) live.pop_back();
    }
    // a conversation of many turns leaves a mark a turn: past the last `last` ones, only marks at least `apart` positions apart stay
    static void thin(std::vector<Mark>& v, int last, int apart) {
        std::vector<Mark> o;
        for (size_t i = 0; i < v.size(); ++i)
            if (i + (size_t) last >= v.size() || v[i].keep || v[i].pin || v[i].pos - (o.empty() ? 0 : o.back().pos) >= apart) o.push_back(v[i]);
        v.swap(o);
    }

    // toks kept with these marks (the last one at toks.size()): pages [from, pages of toks) of the conversation it answers (the last of
    // convs) are new, the caller fills them; from -1: no room. Older forms of the conversation go into it, their marks too
    int keep(const std::vector<int>& toks, std::vector<Mark> marks, std::vector<Geo> geo) {
        const int n = (int) toks.size(), np = pages_of(n);
        const long g0 = guard;
        Conv nc;
        int from = 0;
        if (geo.empty()) {
            int bc = -1, bs = 0;
            for (int c = 0; c < (int) convs.size(); ++c) {
                const Conv& v = convs[(size_t) c];
                const int s = v.geo.empty() ? common(v.toks, toks.data(), n) : 0;
                if (s > bs) bc = c, bs = s;
            }
            if (bc >= 0) {   // (its last page too when it has every row of it)
                from = bs == n ? np : bs / PG;
                nc.pages.assign(convs[(size_t) bc].pages.begin(), convs[(size_t) bc].pages.begin() + from);
            }
        }
        if (np - from > units) return -1;
        for (int i = from; i < np; ++i) {
            Ref r = take(1);
            if (!r) return guard = g0, -1;
            nc.pages.push_back(std::move(r));
        }
        nc.toks = toks, nc.geo = std::move(geo);
        auto add = [&](const Mark& m) {
            for (Mark& o : marks)
                if (o.pos == m.pos) {
                    o.keep |= m.keep, o.pin |= m.pin, o.used = std::max(o.used, m.used);
                    return;
                }
            marks.push_back(m);
        };
        for (size_t c = 0; c < convs.size();) {   // older forms (the start of this one, or the same)
            Conv& v = convs[c];
            if (v.geo.empty() == nc.geo.empty() && (int) v.toks.size() <= n && common(v.toks, toks.data(), n) == (int) v.toks.size() &&
                (nc.geo.empty() || (int) v.toks.size() == n)) {
                for (const Mark& m : v.marks) add(m);
                convs.erase(convs.begin() + (long) c);
            } else {
                ++c;
            }
        }
        std::sort(marks.begin(), marks.end(), [](const Mark& a, const Mark& b) { return a.pos < b.pos; });
        nc.marks = std::move(marks);
        convs.push_back(std::move(nc));
        return from;
    }
    // every unit is free or held, once (the test's question)
    bool sound() const {
        std::vector<int> seen((size_t) units, 0);
        for (int u : free) ++seen[(size_t) u];
        std::vector<const Blob*> b;
        for (const Conv& c : convs) {
            if (c.marks.empty() || c.marks.back().pos != (int) c.toks.size() || (int) c.pages.size() != pages_of((int) c.toks.size())) return false;
            for (const Ref& r : c.pages) b.push_back(r.get());
            for (const Mark& m : c.marks) b.push_back(m.st.get());
        }
        for (const Mark& m : live) b.push_back(m.st.get());
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        for (const Blob* x : b)
            for (int u : x->u) ++seen[(size_t) u];
        return std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; });
    }
};

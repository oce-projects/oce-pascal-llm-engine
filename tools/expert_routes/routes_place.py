#!/usr/bin/env python3
"""routes_place.py 1.2.0: where to put whole experts so that the cards share the work, from routes_dump's picks.

routes_place.py ROUTES.bin [--names a,b,...]     texts read by routes_dump
routes_place.py PICKS.bin --served               the engine's own recording (Q4E_SELDUMP while serving; records())
A placement is made on one half of the chunks and judged on the other half. The number judged is the share of a window's
expert work that falls on the busiest card: 1/cards is perfect; cutting every expert gives 0.5 on two cards, 6/16 on three
(Q8_0 blocks). Two experts picked in the same window cost most on the same card, so the placement keeps them apart."""
import argparse
import numpy as np

NEXP, K = 256, 8


def load(path):
    a = np.fromfile(path, np.int32)
    o, tx, ck = 0, [], []
    while o < len(a):
        t, n, nl = a[o:o + 3]
        o += 3
        ck.append(a[o:o + nl * n * K].reshape(nl, n, K))
        tx.append(t)
        o += nl * n * K
    return np.array(tx), ck


def windows(chunks, il, T):
    """Picks as counts: (windows, NEXP)."""
    out = []
    for c in chunks:
        p = c[il][: len(c[il]) // T * T].reshape(-1, T * K)
        m = np.zeros((len(p), NEXP), np.float32)
        np.add.at(m, (np.repeat(np.arange(len(p)), T * K), p.ravel()), 1)
        out.append(m)
    return np.concatenate(out)


HEAD = np.dtype([("magic", "<i4"), ("kind", "<i4"), ("T", "<i4"), ("pos", "<i4"), ("kept", "<i4"), ("req", "<i4"),
                 ("ms", "<i8"), ("win_ms", "<f4"), ("weights", "<i4")])
MAGIC = 0x32505851
WINDOW, CHUNK, PROMPT_ROW = 0, 1, 2


def records(path, nl=40):
    """The engine's recording (Q4E_SELDUMP while serving; Engine::Picks): (head, picks [nl, T, 8], weights or None), one at a time.
    The first form of it (int32: T, then nl x T x 8 picks; tools/selstat.py's) is read too. A record cut by a stop is left out."""
    b = np.memmap(path, np.uint8, "r")
    if len(b) >= 4 and int(b[:4].view("<i4")[0]) != MAGIC:
        a, o = b[:len(b) // 4 * 4].view("<i4"), 0
        while o < len(a) and o + 1 + nl * int(a[o]) * K <= len(a):
            h = np.zeros((), HEAD)
            h["T"] = h["kept"] = a[o]
            yield h, a[o + 1:o + 1 + nl * int(a[o]) * K].reshape(nl, -1, K), None
            o += 1 + nl * int(a[o]) * K
        return
    o = 0
    while o + HEAD.itemsize <= len(b):
        h = b[o:o + HEAD.itemsize].view(HEAD)[0]
        if h["magic"] != MAGIC:
            raise SystemExit(f"{path}: no record at byte {o}")
        n = nl * int(h["T"]) * K
        o += HEAD.itemsize
        e = o + (2 * n if h["weights"] else n)
        if e > len(b):
            return
        yield h, b[o:o + n].reshape(nl, -1, K), (b[o + n:e].reshape(nl, -1, K) if h["weights"] else None)
        o = e


def load_served(path, nl=40, block=200):
    """The reply windows as counts a layer, blocks of windows in turn to the two halves: (halves -> layer -> windows x NEXP), sizes."""
    ws = [np.array(s, np.int64) for h, s, _ in records(path, nl) if h["kind"] == WINDOW]
    half = [[None] * nl for _ in (0, 1)]
    for g in (0, 1):
        w = [x for i, x in enumerate(ws) if i // block % 2 == g]
        row = np.repeat(np.arange(len(w)), [x.shape[1] * K for x in w])
        for il in range(nl):
            m = np.zeros((len(w), NEXP), np.float32)
            if w:
                np.add.at(m, (row, np.concatenate([x[il].ravel() for x in w])), 1)
            half[g][il] = m
    return half, np.array([x.shape[1] for x in ws])


def place(C, cards, start, sign=1):
    """Swaps while they lower the sum over windows of the cards' squared loads (sign -1: raise it, partners together)."""
    home = start.copy()
    C = C * sign
    C = C - np.diag(np.diag(C))
    for _ in range(4000):
        S = np.stack([C[:, home == c].sum(1) for c in range(cards)], 1)      # expert x card
        own = S[np.arange(NEXP), home]
        g = S[:, home].T                                                      # g[i, j] = S[j, home[i]]
        d = g.T + g - own[:, None] - own[None, :] - 2 * C                     # change when i and j swap cards
        d[home[:, None] == home[None, :]] = 0
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= -1e-3:
            break
        home[i], home[j] = home[j], home[i]
    return home


def busiest(M, home, cards):
    return (np.stack([M[:, home == c].sum(1) for c in range(cards)], 1).max(1) / M.sum(1)).mean()


def busiest_copies(M, home, cards, hot, second):
    """Experts of `hot` also live on card `second`: each use goes to the less busy of its two cards."""
    single = np.setdiff1d(np.arange(NEXP), hot)
    L = np.stack([M[:, single][:, home[single] == c].sum(1) for c in range(cards)], 1)
    r = np.arange(len(M))
    for e in hot:
        a, b = home[e], second[e]
        for u in range(int(M[:, e].max())):
            use = M[:, e] > u
            t = np.where(L[:, a] <= L[:, b], a, b)
            L[r[use], t[use]] += 1
    return (L.max(1) / M.sum(1)).mean()


def compare(nl, get, sizes):
    rng = np.random.default_rng(1)
    for cards, cut in ((2, .5), (3, 6 / 16)):
        for T in sizes:
            r = {k: [] for k in ("random", "partners together", "partners apart", "apart, 10 % copied", "apart, 25 % copied")}
            for il in range(nl):
                A, B = get(0, il, T), get(1, il, T)
                C = A.T @ A
                s = rng.permutation(NEXP) % cards
                h = place(C, cards, s)
                r["random"].append(busiest(B, s, cards))
                r["partners together"].append(busiest(B, place(C, cards, s, -1), cards))
                r["partners apart"].append(busiest(B, h, cards))
                S = np.stack([C[:, h == c].sum(1) for c in range(cards)], 1)
                S[np.arange(NEXP), h] = np.inf
                order = np.argsort(-A.sum(0))
                for name, n in (("apart, 10 % copied", 26), ("apart, 25 % copied", 64)):
                    r[name].append(busiest_copies(B, h, cards, order[:n], S.argmin(1)))
            print(f"\n{cards} cards, {T} token(s) a window; every expert cut: {100 * cut:.1f} %", flush=True)
            for k, v in r.items():
                print(f"  {k:22s} {100 * np.mean(v):5.1f} %   experts' time against the cut {np.mean(v) / cut:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--names", default="")
    ap.add_argument("--served", action="store_true")
    ap.add_argument("--chunks", type=int, default=0, help="chunks of each text, evenly spread (0: all)")
    o = ap.parse_args()
    if o.served:
        (tr, te), T = load_served(o.routes)
        print("windows", len(T), "rows a window %.2f" % T.mean(), "layers", len(tr))
        return compare(len(tr), lambda half, il, _: (tr, te)[half][il], ("served",))
    tx, ck = load(o.routes)
    if o.chunks:
        keep = np.concatenate([w[np.linspace(0, len(w) - 1, min(o.chunks, len(w))).astype(int)] for w in (np.where(tx == t)[0] for t in sorted(set(tx)))])
        tx, ck = tx[keep], [ck[i] for i in keep]
    names = o.names.split(",") if o.names else [str(t) for t in sorted(set(tx))]
    nl = len(ck[0])
    print("chunks", len(ck), "tokens", sum(c.shape[1] for c in ck), "layers", nl)
    half = np.zeros(len(ck), bool)
    for t in set(tx):
        half[np.where(tx == t)[0][::2]] = True
    tr = [c for c, h in zip(ck, half) if h]
    te = [c for c, h in zip(ck, half) if not h]
    rng = np.random.default_rng(1)
    # how strong pairs are, and how even the use is
    lift, top, part = [], [], []
    for il in range(nl):
        M = windows(tr, il, 1)
        f = M.mean(0)
        P = (M.T @ M) / len(M)
        np.fill_diagonal(P, 0)
        near = np.where(f > 0, P.max(1) / np.maximum(f, 1e-9), 0)             # chance that its best partner comes too
        part.append((near * f).sum() / f.sum())
        lift.append(P.max(1).max())
        top.append(np.sort(f)[::-1][:26].sum() / f.sum())
    print("an expert's most frequent partner comes with it: %.1f %% of the times (mean over layers; by chance %.1f %%)" %
          (100 * np.mean(part), 100 * 7 / 255))
    print("the 26 most used experts of a layer (10 %%) take %.1f %% of the picks" % (100 * np.mean(top)))
    compare(nl, lambda half, il, T: windows((tr, te)[half], il, T), (1, 3))
    # placed without a kind of text, judged on it
    print("\n3 cards, 3 tokens, partners apart, judged on a text left out of the placement:")
    for t in sorted(set(tx)):
        v, w = [], []
        for il in range(0, nl, 4):
            A = windows([c for c, x in zip(ck, tx) if x != t], il, 3)
            B = windows([c for c, x in zip(ck, tx) if x == t], il, 3)
            s = rng.permutation(NEXP) % 3
            v.append(busiest(B, place(A.T @ A, 3, s), 3))
            w.append(busiest(B, s, 3))
        print(f"  {names[t]:10s} {100 * np.mean(v):5.1f} %   (random {100 * np.mean(w):.1f} %)")


if __name__ == "__main__":
    main()

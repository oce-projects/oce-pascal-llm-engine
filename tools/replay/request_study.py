#!/usr/bin/env python3
"""request_study.py 1.0.0: what one conversation at a time could gain, from recorded requests, without a card.

request_study.py REQUESTS.ndjson.gz ENGINE.log PICKS.bin --strata DIR --tokenizer DIR
1. Prompt tokens read again: what the engine read (its log) against what is left when a prompt can go on from a saved point every
   G tokens of any earlier prompt (upper bound: every earlier prompt still kept).
2. Drafts from text already written: the replies seen in the next request of the same conversation (tool calls and text; the
   thinking is not in the history, so it is not judged), drafted from this conversation as today (last 65,536 tokens, a match of
   6 or more) or from the earlier conversations too. Window times by rows are the recorded ones; without a match the draft layer
   keeps its recorded mean rows. Prints numbers only: the requests are private."""
import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "expert_routes"))
import routes_place as rp  # noqa: E402


def lines(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for l in f:
                yield json.loads(l)
    except EOFError:                                     # the last member is being written
        return


def lcp(a, b):
    n = min(len(a), len(b))
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if len(d) else n


class Index:
    """Places of every n-gram of N tokens in the texts added, newest last."""
    N = 6

    def __init__(self):
        self.t, self.at = [], collections.defaultdict(list)

    def add(self, toks):
        s = len(self.t)
        self.t.extend(toks)
        self.t.append(-1)
        for e in range(s + self.N - 1, len(self.t) - 1):
            self.at[tuple(self.t[e - self.N + 1:e + 1])].append(e)

    def push(self, tok):                                  # the text being written, at the end (no separator)
        self.t.append(tok)
        if len(self.t) >= self.N:
            self.at[tuple(self.t[-self.N:])].append(len(self.t) - 1)

    def find(self, tail, k, lo=0, skip=None):
        best, d = 0, []
        for e in reversed(self.at.get(tuple(tail[-self.N:]), ())[-64:]):
            if e < lo or e == skip:
                continue
            m = self.N
            while m < 16 and m < len(tail) and e - m >= 0 and self.t[e - m] == tail[-1 - m]:
                m += 1
            if m > best:
                x = self.t[e + 1:e + 1 + k]
                x = x[:x.index(-1)] if -1 in x else x
                if x:
                    best, d = m, x
                if m == 16:
                    break
        return best, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("requests"), ap.add_argument("log"), ap.add_argument("picks")
    ap.add_argument("--strata", required=True), ap.add_argument("--tokenizer", required=True)
    o = ap.parse_args()
    sys.path.insert(0, o.strata)
    from serve.frontend import ChatTemplate
    sys.path.insert(0, str(Path(o.strata) / "tools"))
    import strata_tokenizer as st
    d = Path(o.tokenizer)
    tpl, vocab = ChatTemplate(d / "chat_template.jinja"), json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    names = [None] * len(vocab)
    for t, i in vocab.items():
        names[i] = t
    tok = st.Tokenizer(names, (d / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((d / "token_type.json").read_text()),
                       cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
    enc, end_id = st.PromptEncoder(tok), tok.encode("<|im_end|>", parse_special=True)[0]
    req, ans = [], {}
    for r in lines(o.requests):
        if r["event"] == "answer":
            ans[r["id"]] = r["metrics"]
        elif r.get("body", {}).get("messages"):
            req.append(r)
    P, ok = [], 0
    for r in req:
        b = r["body"]
        ms = []
        for m in b["messages"]:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"], "arguments":
                                    json.loads(c["function"]["arguments"] or "{}")}} for c in m["tool_calls"]]
            ms.append(m)
        tools = [t.get("function", t) for t in b.get("tools") or []] or None
        text = tpl.render(ms, tools=b.get("tools") or None, **b.get("chat_template_kwargs", {}))
        P.append(np.array(enc.encode(text), np.int32))
        n = ans.get(r["id"], {}).get("prompt_eval_count")
        ok += n is not None and abs(n - len(P[-1])) <= 2
    print(f"requests {len(P)}, prompt sizes as the engine's (2 tokens apart at most): {ok}")

    log = [tuple(map(int, m.groups())) for m in re.finditer(r"prompt (\d+) = (\d+) reused \+ (\d+) read in (\d+) ms", open(o.log, errors="replace").read())]
    now = read_ms = 0
    left = collections.Counter()
    seen, j, used = [], 0, 0
    for p in P:
        k = next((k for k in range(j, len(log)) if abs(log[k][0] - len(p)) <= 2), None)
        if k is not None:
            j, used = k + 1, used + 1
            now += log[k][2]
            read_ms += log[k][3]
            c = max((lcp(p, q) for q in seen), default=0)
            c = min(c, len(p) - 1)
            for g in (4096, 1024, 1):
                left[g] += len(p) - max(log[k][1], c // g * g)
        seen.append(p)
    print(f"\n1. prompts found in the log {used}: read {now} tokens in {read_ms / 1e3:.1f} s")
    for g, v in left.items():
        print(f"   a saved point every {g:5d} tokens, any earlier prompt: {v} tokens left ({100 * v / now:.1f} %)")

    ms, kept = collections.defaultdict(list), []
    for h, _, _ in rp.records(o.picks):
        if h["kind"] == rp.WINDOW and h["win_ms"] > 0:
            ms[int(h["T"])].append(float(h["win_ms"]))
            if h["T"] == 3:
                kept.append(int(h["kept"]))
    med = {t: float(np.median(v)) for t, v in ms.items() if len(v) >= 5}
    ts = sorted(med)
    cost = lambda t: float(np.interp(t, ts, [med[x] for x in ts]))  # noqa: E731
    mt = float(np.mean(kept))
    print("\n2. window ms by rows:", {t: round(med[t], 1) for t in ts}, f"| the draft layer's window of 3 keeps {mt:.2f} tokens")

    # replies: what the next request of the same conversation adds after this prompt's messages
    pairs = []
    for i, r in enumerate(req):
        a = r["body"]["messages"]
        for q in range(i + 1, len(req)):
            b = req[q]["body"]["messages"]
            if len(b) > len(a) and b[:len(a)] == a and b[len(a)]["role"] == "assistant":
                c = lcp(P[i], P[q])
                end = [x for x in np.nonzero(P[q][c:] == end_id)[0]]
                if end and end[0] > 0:
                    pairs.append((i, P[q][c:c + end[0] + 1].tolist()))
                break
    tot = sum(len(x) for _, x in pairs)
    gen = sum(ans.get(req[i]["id"], {}).get("eval_count", 0) for i, _ in pairs)
    print(f"   replies seen {len(pairs)}: {tot} tokens of {gen} written (the rest is thinking, not judged)")
    if not pairs:
        return
    res = {}
    names = ["no text drafts", "this conversation, as today", "this conversation, all of it", "earlier conversations too"]
    names += [f"as today, a match of {x} or more" for x in (8, 10, 12, 16)]
    for name in names:
        least = int(name.split()[-3]) if name.startswith("as today") else 6
        shared, done = Index(), 0
        W = T = L = 0.
        for i, rep in pairs:
            if name.startswith("earlier"):
                while done < i:                            # everything sent before this request
                    shared.add(P[done].tolist())
                    done += 1
            own = Index()
            ctx = P[i].tolist()
            for t in (ctx[-65536:] if "today" in name else ctx):
                own.push(t)
            t, k, acc = 0, 4, 0.
            own.push(rep[0])
            tail = ctx[-16:] + rep[:1]
            t = 1
            while t < len(rep):
                m, d = (0, [])
                if name != "no text drafts":
                    m, d = own.find(tail, k, skip=len(own.t) - 1)
                    if name.startswith("earlier") and m < 16:
                        m2, d2 = shared.find(tail, k)
                        if m2 > m:
                            m, d = m2, d2
                if d and m >= least:
                    a = 0
                    while a < len(d) and t + a < len(rep) and d[a] == rep[t + a]:
                        a += 1
                    n = a + 1
                    W += cost(len(d) + 1)
                    L += min(n, len(rep) - t)
                    k = min(15, 2 * k) if a == len(d) else max(2, k // 2)
                else:
                    acc += mt
                    n = max(1, int(acc))
                    acc -= n
                    W += cost(3)
                T += 1
                for x in rep[t:t + n]:
                    own.push(x)
                    tail = (tail + [x])[-16:]
                t += n
        res[name] = W
        print(f"   {name:32s} {T:6.0f} windows  {W / 1e3:6.2f} s  {1e3 * tot / W:6.1f} tok/s  from text {100 * L / tot:4.1f} % of the tokens")


if __name__ == "__main__":
    main()

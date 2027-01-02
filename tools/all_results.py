#!/usr/bin/env python3
"""all_results.py 1.1.0 - every measurement of this project in one page: docs/data/*.json -> docs/ALL_RESULTS.md and docs/images/all-*.svg

  all_results.py                      write the page and its charts
  all_results.py --check              say whether they are up to date (exit 1: they are not)
  all_results.py --add ID BENCH.json key=.. engine=.. version=.. cards=.. [real=REAL.json] [memory=MIB,MIB] [note=..]
                                      put a run of tools/bench_speed.py into docs/data/runs.json: its numbers, none of its texts
  all_results.py --log ID FILE SECTION key=.. engine=.. version=.. cards=.. [note=..]
                                      the same for the test an engine runs by itself (dense or oss with --ids): lines "N read .. written .."

No number is typed into the page by hand. Sources: runs.json (every run), gains.json (which run is a model's before and after),
results.json (Qwen4, the versions, the quality), optimizations.json (each change, before and after). No libraries.

Changelog
1.1.0 - 23 Dec 2026 - the only page of results: Qwen4 from the start, the ways of reading, long conversations, window times and first ports come here from RESULTS.md;
  tables of six columns at most, that fit GitHub's page: the big table and the writing one are split
1.0.1 - 23 Dec 2026 - an apostrophe in a label broke two charts (writing, real); every chart is parsed before it is written
1.0.0 - 23 Dec 2026 - first version
"""
import json
import pathlib
import re
import sys
from xml.dom.minidom import parseString
from xml.sax.saxutils import escape, quoteattr

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, IMG, PAGE = ROOT / "docs/data", ROOT / "docs/images", ROOT / "docs/ALL_RESULTS.md"
WRITE = [("python", "write python t0", "Python"), ("python_t1", "write python t1.0", "Python, temperature 1"), ("javascript", "write javascript t0", "JavaScript"),
         ("javascript_t1", "write javascript t1.0", "JavaScript, temperature 1"), ("italian", "write italian t0", "Italian"), ("italian_t1", "write italian t1.0", "Italian, temperature 1"),
         ("thinking", "write python think", "Python, thinking"), ("edit", "edit file", "Edit of a file")]
READ = [("read_12k", "read 12k", "20,000"), ("read_40k", "read 40k", "60,000"), ("read_90k", "read 90k", "130,000")]


def load(n):
    return json.loads((DATA / n).read_text())


# ---------------------------------------------------------------- taking numbers in
def from_bench(path, real):
    b, o = json.load(open(path)), {"write": {}, "read": {}}
    for k, n, _ in WRITE:
        if b.get(n, {}).get("write"):
            o["write"][k] = b[n]["write"]
    for k, n, _ in READ:
        if b.get(n, {}).get("read"):
            o["read"][k] = {"prompt": b[n]["prompt"], "tok_s": b[n]["read"], "first_s": b[n]["ttft"]}
    t = [b[f"agent turn {i}"] for i in range(2, 6) if b.get(f"agent turn {i}", {}).get("ttft")]
    if t:
        o["turn_first_s"] = round(sum(x["ttft"] for x in t) / len(t), 2)
    j = [v for k, v in b.items() if k.startswith("json ") and isinstance(v, dict)]
    if j:
        o["json_valid"] = [sum(bool(x.get("valid")) for x in j), len(j)]
    if real:
        r = [x for x in json.load(open(real)) if not x["error"]]
        o["real"] = {"requests": len(r), "total_s": round(sum(x["total_s"] for x in r), 1), "first_s": round(sorted(x["first_s"] for x in r)[len(r) // 2], 2),
                     "write": round(sum(x["gen"] for x in r) / sum(x["total_s"] - x["first_s"] for x in r), 1), "calls": sum(x["calls"] for x in r), "good_calls": sum(x["good_calls"] for x in r)}
    return o


def from_log(path, section):
    on, rows = section == "-", []
    for line in open(path, errors="replace"):
        if line.startswith("== ") and line.strip() != "== CUDA ==":
            on = line[3:].strip() == section
        if line.startswith("exit ") and rows:
            break
        m = re.match(r"(\d+) read ([\d.]+) tok/s, (\d+) written ([\d.]+) tok/s(?: \((\d+) windows of ([\d.]+) ms, ([\d.]+) tokens each)?", line) if on else None
        if m:
            rows.append({"prompt": int(m[1]), "read": float(m[2]), "written": int(m[3]), "write": float(m[4]), **({"window_ms": float(m[6]), "window_tokens": float(m[7])} if m[5] else {})})
        m = re.match(r"(\d+) tokens: read ([\d.]+) write ([\d.]+) tok/s", line) if on else None
        if m:
            rows.append({"prompt": int(m[1]), "read": float(m[2]), "write": float(m[3])})
    return {"inside": rows}


def add(kind, args):
    n = 2 if kind == "--add" else 3
    ident, path = args[:2]
    kv = dict(a.split("=", 1) for a in args[n:])
    d = load("runs.json") if (DATA / "runs.json").exists() else {"runs": []}
    r = {"id": ident, "key": kv["key"], "engine": kv["engine"], "version": kv.get("version", ""), "cards": int(kv["cards"])}
    r |= from_bench(path, kv.get("real")) if kind == "--add" else from_log(path, args[2])
    if kind == "--log" and not r["inside"]:
        sys.exit(f"{path}: no lines in section {args[2]}")
    if kv.get("memory"):
        r["memory_mib"] = [int(x) for x in kv["memory"].split(",")]
    if kv.get("note"):
        r["note"] = kv["note"]
    d["runs"] = [x for x in d["runs"] if x["id"] != ident] + [r]
    (DATA / "runs.json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(ident, "in docs/data/runs.json:", len(d["runs"]), "runs")


# ---------------------------------------------------------------- drawing
MODES = {"light": {"bg": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e4e4e4", "gray": "#b4b4b4", "s": ("#257de0", "#f47230", "#00b894"), "ramp": ("#84b9f3", "#519ced", "#2370cd", "#0f4a96"),
                   "heat": ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"), "flip": 7},
         "dark": {"bg": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#333333", "gray": "#6b6b6b", "s": ("#338ced", "#e76624", "#00a888"), "ramp": ("#1757ac", "#2370cd", "#519ced", "#b6d5f8"),
                  "heat": ("#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"), "flip": 6}}
FONT = "font-family='system-ui,-apple-system,Segoe UI,Verdana,sans-serif'"


def text(x, y, s, fill, size=12, anchor="start", weight=400):
    return f"<text x='{x:.1f}' y='{y:.1f}' fill='{fill}' font-size='{size}' text-anchor='{anchor}' font-weight='{weight}' {FONT}>{escape(str(s))}</text>"


def num(v, d=None):
    if v is None:
        return "-"
    return f"{v:,.{d}f}" if d is not None else (f"{v:,.0f}" if v >= 200 else f"{v:,.1f}")


def svg(w, h, m, parts, label):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w:.0f} {h:.0f}' width='{w:.0f}' height='{h:.0f}' role='img' aria-label={quoteattr(label)}>"
            f"<rect width='{w:.0f}' height='{h:.0f}' rx='8' fill='{m['bg']}'/>" + "".join(parts) + "</svg>\n")


def legend(m, x, y, items):
    o = []
    for n, c in items:
        o += [f"<rect x='{x}' y='{y - 10}' width='12' height='12' rx='2' fill='{c}'/>", text(x + 18, y, n, m["ink2"])]
        x += 40 + 6.6 * len(n)
    return o


def ticks(top):
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 1e4, 2e4, 5e4, 1e5, 2e5, 2.5e5, 5e5) if top / s <= 5)
    n = int(-(-top // step))
    return [i * step for i in range(n + 1)]


def columns(title, sub, groups, series, label, width=1080, high=300, unit=""):
    """groups: [(name, [value or None a series])]; series: [(name, colour of the mode)]"""
    def draw(m):
        t = ticks(max(v for _, vs in groups for v in vs if v))
        left, top, gw = 52, 88, (width - 72) / len(groups)
        bw = min(30, (gw - 14) / len(series) - 2)
        y = lambda v: top + high - high * v / t[-1]
        o = [text(20, 30, title, m["ink"], 17, weight=600), text(20, 50, sub, m["ink2"], 12)] + (legend(m, 20, 72, [(n, c(m)) for n, c in series]) if len(series) > 1 else [])
        for v in t:
            o += [f"<path d='M{left} {y(v):.1f}H{width - 20}' stroke='{m['ink2'] if v == 0 else m['grid']}'/>", text(left - 8, y(v) + 4, f"{v:,.0f}", m["ink2"], 11, "end")]
        for i, (name, vs) in enumerate(groups):
            x0 = left + gw * i + (gw - (bw + 2) * len(series)) / 2
            for j, v in enumerate(vs):
                x = x0 + j * (bw + 2)
                if v is None:
                    o.append(text(x + bw / 2, y(0) - 5, "–", m["ink2"], 11, "middle"))
                    continue
                h = max(high * v / t[-1], 4)
                o += [f"<path d='M{x:.1f} {y(0):.1f}v-{h - 4:.1f}a4 4 0 0 1 4 -4h{bw - 8:.1f}a4 4 0 0 1 4 4v{h - 4:.1f}z' fill='{series[j][1](m)}'><title>{escape(name)}, {escape(series[j][0])}: {num(v)} {unit}</title></path>",
                      text(x + bw / 2, y(0) - h - 5, num(v, 0) if v >= 100 or bw < 26 else num(v), m["ink"] if j == len(vs) - 1 else m["ink2"], 11 if bw >= 24 else 10, "middle", 600 if j == len(vs) - 1 else 400)]
            for k, part in enumerate(name.split("|")):
                o.append(text(left + gw * (i + .5), top + high + 18 + 15 * k, part, m["ink"] if k == 0 else m["ink2"], 11.5 if k == 0 else 11, "middle"))
        return svg(width, top + high + 26 + 15 * max(n.count("|") for n, _ in groups) + 8, m, o, label)
    return draw


def lines(title, sub, panels, series, label, cols=3, pw=340, ph=190, xname="", yname="", xf=lambda v: f"{v / 1000:,.0f}k"):
    """panels: [(name, [[(x, y) ..] a series])]"""
    def draw(m):
        o = [text(20, 30, title, m["ink"], 17, weight=600), text(20, 50, sub, m["ink2"], 12)] + legend(m, 20, 74, [(n, c(m)) for n, c in series])
        for i, (name, ls) in enumerate(panels):
            X, Y = 20 + (i % cols) * pw, 92 + (i // cols) * (ph + 78)
            pts = [p for l in ls for p in l]
            tx, ty = ticks(max(p[0] for p in pts)), ticks(max(p[1] for p in pts))
            x = lambda v: X + 46 + (pw - 84) * v / tx[-1]
            y = lambda v: Y + 28 + ph - ph * v / ty[-1]
            o.append(text(X, Y + 12, name, m["ink"], 13, weight=600))
            for v in ty:
                o += [f"<path d='M{x(0):.1f} {y(v):.1f}H{x(tx[-1]):.1f}' stroke='{m['ink2'] if v == 0 else m['grid']}'/>", text(x(0) - 7, y(v) + 4, f"{v:,.0f}", m["ink2"], 11, "end")]
            for v in tx:
                o.append(text(x(v), y(0) + 16, xf(v), m["ink2"], 11, "middle"))
            if xname and i // cols == (len(panels) - 1) // cols:
                o.append(text((x(0) + x(tx[-1])) / 2, y(0) + 33, xname, m["ink2"], 11, "middle"))
            ends = []
            for (sn, c), l in zip(series, ls):
                if not l:
                    continue
                o.append(f"<path d='M{'L'.join(f'{x(a):.1f} {y(b):.1f}' for a, b in l)}' fill='none' stroke='{c(m)}' stroke-width='2' stroke-linejoin='round'/>")
                for a, b in l:
                    o.append(f"<circle cx='{x(a):.1f}' cy='{y(b):.1f}' r='4' fill='{c(m)}' stroke='{m['bg']}' stroke-width='2'><title>{escape(name)}, {escape(sn)}: {num(b)} {yname} at {a:,}</title></circle>")
                ends.append([y(l[-1][1]), x(l[-1][0]), num(l[-1][1])])
            ends.sort()
            for k in range(1, len(ends)):   # the last values' labels, never one on the other
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
            o += [text(ex + 8, ey + 4, s, m["ink"], 11, weight=600) for ey, ex, s in ends]
        rows = (len(panels) + cols - 1) // cols
        return svg(20 + cols * pw + 10, 92 + rows * (ph + 78) + 2, m, o, label)
    return draw


def heat(title, sub, cols, rows, label):
    def draw(m):
        left, cw, ch, top = 210, 98, 30, 96
        big = max(v for _, vs in rows for v in vs if v)
        o = [text(20, 30, title, m["ink"], 17, weight=600), text(20, 50, sub, m["ink2"], 12)]
        for j, c in enumerate(cols):
            for k, part in enumerate(c.split("|")):
                o.append(text(left + cw * (j + .5), top - 22 + 14 * k, part, m["ink2"], 11, "middle"))
        for i, (name, vs) in enumerate(rows):
            o.append(text(left - 10, top + ch * i + 20, name, m["ink"], 12, "end"))
            for j, v in enumerate(vs):
                x, y = left + cw * j, top + ch * i
                if v is None:
                    o.append(text(x + cw / 2, y + 20, "–", m["ink2"], 12, "middle"))
                    continue
                s = min(9, max(0, int((v - 1) / (big - 1) * 9.99)))
                dark_cell = (s >= m["flip"]) if m["bg"] == "#ffffff" else (s < m["flip"] - 1)
                o += [f"<rect x='{x + 1}' y='{y + 1}' width='{cw - 2}' height='{ch - 2}' rx='3' fill='{m['heat'][s]}'><title>{escape(name)}, {escape(cols[j].replace('|', ' '))}: {v:.2f} times</title></rect>",
                      text(x + cw / 2, y + 20, f"{v:.1f}", "#ffffff" if dark_cell else "#191919", 12, "middle", 600)]
        return svg(left + cw * len(cols) + 20, top + ch * len(rows) + 18, m, o, label)
    return draw


def bars(title, sub, rows, label, width=1000):
    """rows: [(name, value, text of the value, note)] one hue"""
    def draw(m):
        left, wide, y = 430, width - 430 - 200, 70
        top = max(r[1] for r in rows)
        o = [text(20, 30, title, m["ink"], 17, weight=600), text(20, 50, sub, m["ink2"], 12)]
        for name, v, s, note in rows:
            w = max(wide * v / top, 5)
            o += [text(left - 10, y + 13, name, m["ink"], 12, "end"),
                  f"<path d='M{left} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4h-{w - 4:.1f}z' fill='{m['s'][0]}'><title>{escape(name)}: {escape(s)}, {escape(note)}</title></path>",
                  text(left + w + 8, y + 13, s, m["ink"], 12, weight=600), text(left + w + 16 + 7 * len(s), y + 13, note, m["ink2"], 11)]
            y += 25
        o.append(f"<path d='M{left - .5} 64V{y - 3}' stroke='{m['ink2']}'/>")
        return svg(width, y + 12, m, o, label)
    return draw


# ---------------------------------------------------------------- the page
def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    whole = lambda c, al: str(c).replace(" ", "\u00a0") if al == "---:" and len(str(c)) < 25 else str(c)   # a number never goes on two lines
    return ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"] + ["| " + " | ".join(whole(c, al) for c, al in zip(r, align)) + " |" for r in rows] + [""]


def ba(b, a, d=None):
    """before -> after in one cell that never goes on two lines"""
    return "-" if a is None and b is None else f"{num(b, d)}\u00a0→\u00a0" + ("-" if a is None else f"**{num(a, d)}**")


def pic(name, alt):
    return ["<picture>", f'  <source media="(prefers-color-scheme: dark)" srcset="images/all-{name}-dark.svg">', f'  <img alt="{alt}" src="images/all-{name}-light.svg">', "</picture>", ""]


def gain(a, b, bold=True):
    return "-" if not a or not b else (f"**{b / a:.1f}**" if bold else f"{b / a:.1f}")


def build():
    runs, G, R, O = load("runs.json"), load("gains.json"), load("results.json"), load("optimizations.json")
    by = {r["id"]: r for r in runs["runs"]}
    gray, blue = (lambda m: m["gray"]), (lambda m: m["s"][0])
    orange, aqua = (lambda m: m["s"][1]), (lambda m: m["s"][2])
    charts, o = {}, []
    M = [m for m in G["models"] if m.get("after")]
    M.sort(key=lambda m: -m["after"].get("python", 0))
    val = lambda m, s, k: m.get(s, {}).get(k)
    base = runs["other_programs_mib"]

    def mem(r):
        v = r.get("memory_mib")
        return "-" if not v else " + ".join(f"{(x - base[i]) / 1024:.1f}" for i, x in enumerate(v[:r["cards"]]))

    ours = len([m for m in M if "m5n" not in m["engine"]])
    done, todo = len(M), [m for m in G["models"] if not m.get("after")]
    both = [m for m in M if val(m, "before", "python")]
    g = sorted(val(m, "after", "python") / val(m, "before", "python") for m in both)
    o += ["# All results", "", "<!-- written by tools/all_results.py from docs/data/*.json: change those, not this page -->", "",
          f"Every model, every version, every test, side by side: {ours} setups on this project's engines and {done - ours} on the original project's, {len([r for r in runs['runs'] if 'write' in r])} runs of the",
          f"speed test, {len(O['changes'])} optimizations with their numbers. **In writing Python, {len(both)} setups gained between {g[0]:.1f} and {g[-1]:.1f} times over llama.cpp.**", "",
          "Contents: [at a glance](#at-a-glance) · [gains, test by test](#gains-test-by-test) · [writing](#writing) · [reading](#reading) · [real work](#real-work) ·",
          "[one, two, three cards](#one-two-and-three-cards) · [drafts](#drafts) · [long conversations](#long-conversations) · [version by version](#version-by-version) ·",
          "[every optimization](#every-optimization) · [quality](#quality) · [memory](#memory) · [what is missing](#what-is-missing)", "",
          "**How to read it.** *Before* is llama.cpp on the same cards with the same file, without drafts. *After* is this project's engine, with its drafts. Speeds are in",
          "tokens per second. One machine, 22 and 23 December 2026, 1 and 2 January 2027 for the small models, **one run each**: take differences below 5 % as none. A dash means: not measured.", "",
          "The machine: three Tesla P40 24 GB on PCIe x8, Xeon E5-2699 v4, 128 GB of RAM, driver 580, CUDA 12.6 in a container. One conversation at a time. How to repeat the tests: [BENCHMARKS](BENCHMARKS.md).", ""]
    # the columns
    charts["writing"] = columns("Writing, before and after", "Tokens per second, a Python module of 900 tokens, temperature 0", [(m["short"], [val(m, "before", "python"), val(m, "after", "python")]) for m in M],
                                [("llama.cpp", gray), ("this project", blue)], "Writing speed of every model with llama.cpp and with this project's engines", unit="tokens/s", width=1180)
    o += pic("writing", "Writing speed of every model, before and after")
    # at a glance
    o += ["## At a glance", "", "Writing a Python module, fastest first:", ""]
    o += table(["Model", "Cards", "llama.cpp", "This project", "Times"], [[m["name"], m["cards"], num(val(m, "before", "python"), 1), f"**{num(m['after'].get('python'), 1)}**", gain(val(m, "before", "python"), m["after"].get("python"), False)] for m in M])
    o += ["What each one ran on. *Positions*: the longest conversation it had room for. *Valid JSON*: answers that follow a schema.", ""]
    rows = []
    for m in M:
        r = by.get(m.get("run_after"), {})
        rows.append([m["name"], f"`{m['engine'].split(',')[0].split(' ')[0]}`", m["positions"], "{}\u00a0of\u00a0{}".format(*r["json_valid"]) if r.get("json_valid") else m.get("json", "-")])
    o += table(["Model", "Engine", "Positions", "Valid JSON"], rows, ["---", "---", "---:", "---:"])
    o += ["- Mistral 5 Nano: llama.cpp on three cards, the engine (the original project's `engine-m5n`, not in this repository) on two.",
          "- Qwen3.8-27B: llama.cpp was stopped before this test. On six short texts of another test it wrote " + f"{min(x['write'] for x in by['q38-inside-llama']['inside'])} to {max(x['write'] for x in by['q38-inside-llama']['inside'])} tokens/s on two cards ([drafts](#drafts)).",
          "- Files, shapes and what each model lets the cards divide: [GAINS](GAINS.md). How to run each: [ENGINES](ENGINES.md).", ""]
    # gains test by test
    T = [("python", "Python"), ("javascript", "JavaScript"), ("italian", "Italian"), ("thinking", "Thinking"), ("edit", "Edit"), ("read_12k", "Reading|20,000"), ("read_40k", "Reading|60,000"), ("read_90k", "Reading|130,000")]
    H = sorted(both, key=lambda m: -val(m, "after", "python") / val(m, "before", "python"))
    cell = lambda m, k: val(m, "after", k) / val(m, "before", k) if val(m, "after", k) and val(m, "before", k) else None
    charts["gains"] = heat("How many times as fast as llama.cpp", "Each cell: after divided by before. Darker is more (in dark mode, lighter)", [n for _, n in T], [(m["name"], [cell(m, k) for k, _ in T]) for m in H], "Gain of every model in every test")
    o += ["## Gains, test by test", ""] + pic("gains", "Gain of every model in every test, as a grid")
    for title, part in (("Writing, times as fast:", T[:5]), ("Reading, times as fast, by the tokens of the prompt:", T[5:])):
        o += [title, ""] + table(["Model"] + [n.split("|")[-1] for _, n in part], [[m["name"]] + ["-" if cell(m, k) is None else f"{cell(m, k):.2f}" for k, _ in part] for m in H if any(cell(m, k) for k, _ in part)])
    o += ["Qwen4's reading was measured before with a prompt of 104,611 tokens and after with one of 129,705.", ""]
    mean = lambda k, ms: (lambda v: sum(v) / len(v))([cell(m, k) for m in ms if cell(m, k)])
    q4 = [m for m in H if m["engine"].startswith("engine-q4e") and m["cards"] == 2]
    os_ = [m for m in H if m["engine"].startswith("engine-oss")]
    o += ["What the grid says:", "",
          f"- **Copying gains most.** An edit gains {mean('edit', q4):.1f} times on average on `engine-q4e` with two cards, new Italian prose {mean('italian', q4):.1f}: the text to copy is a perfect draft.",
          f"- **Writing gains more than reading**: {mean('python', q4):.1f} against {mean('read_12k', q4):.1f} times at 20,000 tokens, same models. llama.cpp reads in large batches too; it writes one token at a time.",
          f"- **Drafts make the difference.** The GPT-OSS rows, measured without a draft model, gain {mean('python', os_):.1f} times in Python; the models with a draft layer {mean('python', [m for m in q4 if m['key'] != 'coder']):.1f}.", ""]
    # writing
    full = [(m, by.get(m.get("run_before")), by.get(m.get("run_after"))) for m in M]
    o += ["## Writing", "", "All eight writing tests, llama.cpp → this project.", ""]
    for title, keys in (("At temperature 0:", ("python", "javascript", "italian", "edit")), ("At temperature 1:", ("python_t1", "javascript_t1", "italian_t1", "thinking"))):
        heads = {"python": "Python", "javascript": "JavaScript", "italian": "Italian", "edit": "Edit of a file", "thinking": "Python, thinking"}
        o += [title, ""] + table(["Model"] + [heads[k.replace("_t1", "")] for k in keys], [[m["name"]] + [ba((b or {"write": {}})["write"].get(k), a["write"].get(k), 1) for k in keys] for m, b, a in full if a])
    s = R["qwen4_from_the_start"]
    o += ["### Qwen4 from the start", "", "Qwen4 had an earlier form of the test. Two cards, 8-bit weights; 0.2.0 reads prompts in 8 bits, and later versions give the same answers:", ""]
    o += table(["Test"] + s["versions"] + ["Times llama.cpp"], [[r[0]] + [num(x, 0 if x > 500 else 1) for x in r[1:3]] + [f"**{num(r[3], 0 if r[3] > 500 else 1)}**", f"{(r[1] / r[3] if '(s)' in r[0] else r[3] / r[1]):.1f}"] for r in s["rows"]])
    o += [f"- JSON answers valid against a schema: {', '.join(f'{a} of {b}' for a, b in s['json_valid'])}.",
          "- The long prompt has 104,611 tokens in the first two columns and 129,705 in the third; the file written again changed too: the test takes both from this repository.",
          "- With drafts of its own llama.cpp went from 38.8 to 44.8 tokens/s in another test (4 December 2026, eight short answers with tools, three P40, a fine-tune of the model).", ""]
    # reading
    P = [(m, b, a) for m, b, a in full if a and a.get("read")]
    pts = lambda r: [(x["prompt"], x["tok_s"]) for x in r["read"].values()] if r else []
    charts["reading"] = lines("Reading, by the length of the prompt", "Tokens per second, a new prompt", [(m["name"], [pts(b), pts(a)]) for m, b, a in P if len(pts(a)) > 1], [("llama.cpp", gray), ("this project", blue)],
                              "Reading speed by prompt length, one panel a model", xname="tokens in the prompt", yname="tokens/s")
    o += ["## Reading", ""] + pic("reading", "Reading speed by prompt length, one small chart a model")
    o += ["The longer the prompt, the slower a token: attention looks at everything before it. The panels have their own scales.", "", "Tokens per second, llama.cpp → this project, by the tokens of the prompt:", ""]
    o += table(["Model", "About 20,000", "About 60,000", "About 130,000"], [[m["name"]] + [ba(((b or {}).get("read", {}).get(k) or {}).get("tok_s"), (a["read"].get(k) or {}).get("tok_s"), 0) for k, _, _ in READ] for m, b, a in P])
    o += ["Seconds until the first token of the answer. *Next turn*: a conversation goes on with about 2,000 new tokens.", ""]
    rows = []
    for m, b, a in P:
        rows.append([m["name"]] + [ba(((b or {}).get("read", {}).get(k) or {}).get("first_s"), (a["read"].get(k) or {}).get("first_s"), 1) for k, _, _ in READ] + [ba((b or {}).get("turn_first_s"), a.get("turn_first_s"), 2)])
    o += table(["Model", "About 20,000", "About 60,000", "About 130,000", "Next turn"], rows)
    o += ["Slower than before: the next turn on **one card** (4.36 s with llama.cpp, 5.96 s here), where both halves of the engine share one processor.", ""]
    o += ["### Three ways to read a prompt", "", "Qwen4 on two cards. While it reads, `engine-q4e` can keep its activations in floats or in whole numbers; the weights stay the same. *New prompt*: one of 22,549 tokens. *Recorded*: nine of real use.", ""]
    o += table(["Activations", "New prompt (tok/s)", "Recorded (tok/s)", "Mean -log p", "Likeliest right"],
               [[x["activations"], f"{x['new_prompt_tok_s']:,}", f"{x['recorded_tok_s']:,}", f"{x['mean_neg_log_p']:.5f}", f"{x['likeliest_right_pct']:.2f} %"] for x in R["ways_of_reading"]])
    o += ["The last two columns, how well the model foresees the next token, come from 3,456 scored tokens. The noise of the mean is about 0.02: the three cannot be told apart.", ""]
    # real work
    W = [(m, b, a) for m, b, a in full if a and a.get("real")]
    charts["real"] = columns("Real work: 24 requests of a coding agent", "Seconds for all of them, one after the other. Less is better", [(m["short"], [(b or {}).get("real", {}).get("total_s"), a["real"]["total_s"]]) for m, b, a in W], [("llama.cpp", gray), ("this project", blue)],
                             "Time of 24 real requests with llama.cpp and with this project's engines", width=900, high=240, unit="s")
    o += ["## Real work", ""] + pic("real", "Seconds for 24 real requests, before and after") + [G["real_work"], ""]
    o += ["llama.cpp → this project. *First token*: the middle value. *Right calls*: calls of a tool with valid arguments, in this project.", ""]
    rl = lambda r, k: (r or {}).get("real", {}).get(k)
    calls = lambda r: f"{rl(r, 'good_calls')}\u00a0of\u00a0{rl(r, 'calls')}"
    rows = [[m["name"], ba(rl(b, "total_s"), rl(a, "total_s"), 1), ba(rl(b, "first_s"), rl(a, "first_s"), 2), ba(rl(b, "write"), rl(a, "write"), 1), calls(a)] for m, b, a in W]
    o += table(["Model", "All 24 (s)", "First token (s)", "Writing (tok/s)", "Right calls"], rows)
    lone = [(next(x for x in G["models"] if x["key"] == k), by[f"{k}-llama"]) for k in ("coder", "coder30")]
    both_ = [(m, b) for m, b, a in W if rl(b, "calls")] + lone
    o += ["With llama.cpp the right calls were " + ", ".join(f"{calls(b)} ({m['name']})" for m, b in both_) + ". Two models did this test with llama.cpp only: " +
          "; ".join(f"{m['name']}, {num(rl(b, 'total_s'))} s in all, {num(rl(b, 'first_s'), 2)} s to the first token, {num(rl(b, 'write'))} tokens/s" for m, b in lone) + ".", ""]
    o += ["GPT-OSS thinks before it acts: it writes more and calls fewer tools, with both engines. The answers differ from engine to engine, so the times compare the work done, not the same text.", ""]
    # cards
    C = runs["by_cards"]
    pick = lambda c: [by[i]["write"]["python"] if i and "write" in by[i] else (sum(x["write"] for x in by[i]["inside"][:3]) / 3 if i else None) for i in c["runs"]]
    ramp = [(lambda m, i=i: m["ramp"][i]) for i in (0, 1, 3)]
    charts["cards"] = columns("The same model on one, two and three cards", "Tokens per second while writing", [(c["name"], pick(c)) for c in C], list(zip(("one card", "two cards", "three cards"), ramp)), "Writing speed by number of cards", width=760, high=240, unit="tokens/s")
    o += ["## One, two and three cards", ""] + pic("cards", "Writing speed of the same model on one, two and three cards")
    rows = []
    for c in C:
        v = pick(c)
        k = [x for x in v if x]
        rows.append([c["name"].replace("|", " ")] + [num(x) for x in v] + [f"{k[1] / k[0]:.2f}", c["test"]])
    q3 = R["three_cards_window_ms"]
    o += table(["Model", "One card", "Two", "Three", "Times"], [r[:5] for r in rows])
    o += ["*Times*: for one card more. The tests: " + "; ".join(f"{r[0]}, {r[5]}" for r in rows) + ".", ""]
    o += [f"- A **dense** model reads all its weights for every token, so a third card helps: without drafts Qwen3.8-27B goes from {by['q38-inside-2-plain']['inside'][0]['write']} to {by['q38-inside-3-plain']['inside'][1]['write']} tokens/s.",
          f"- With **experts** a token reads few weights. On Qwen4 a bench of the window gave {q3['two cards'][2] / q3['three cards, card to card'][2]:.2f} times for a third card, so `engine-q4e` stays at two ([why](EXPERIMENTS.md#three-cards)).",
          "- A third card also gives room: GPT-OSS 120B does not fit on two.", ""]
    # drafts
    a, b = by["oss20-inside-1-plain"]["inside"], by["oss20-inside-1-drafts"]["inside"]
    charts["drafts"] = columns("GPT-OSS 20B on one card, without and with a draft model", "Tokens per second, 200 tokens written after each of six texts, the same words", [(f"text {i + 1}|{x['prompt']:,} tokens", [x["write"], y["write"]]) for i, (x, y) in enumerate(zip(a, b))],
                               [("without drafts", gray), ("with DFlash drafts", blue)], "Writing speed of GPT-OSS 20B without and with drafts", width=760, high=220, unit="tokens/s")
    o += ["## Drafts", "", "A draft is a guess at the next tokens. One window checks several at once, and only the right ones stay, so **the text does not change**.", ""] + pic("drafts", "GPT-OSS 20B without and with drafts")
    o += table(["Text", "Without (tok/s)", "With (tok/s)", "Times", "Tokens a window", "A window (ms)"], [[f"{x['prompt']:,} tokens", num(x["write"]), f"**{num(y['write'])}**", f"{y['write'] / x['write']:.2f}", y["window_tokens"], y["window_ms"]] for x, y in zip(a, b)])
    dr = runs["draft_places"]
    o += ["The draft model is [DFlash](https://github.com/z-lab/dflash) by z-lab. One test, 23 December; not run behind the server yet, nor on GPT-OSS 120B. How often a draft was right, by its place in the window:", ""]
    o += table(["Place"] + list(dr), [[i + 1] + [f"{v[i]:.1f}\u00a0%" if i < len(v) else "-" for v in dr.values()] for i in range(7)], ["---:"] * (len(dr) + 1))
    o += ["Later places are tried only when the engine expects them to hold, so their share is high.", "", "Qwen3.8-27B, a dense model, six texts of 60 tokens inside the engine (tokens per second):", ""]
    I = [("llama.cpp, two cards", "q38-inside-llama"), ("Two cards", "q38-inside-2-plain"), ("Two, drafts", "q38-inside-2-drafts"), ("Three cards", "q38-inside-3-plain"), ("Three, drafts", "q38-inside-3-drafts")]
    I = [(n, by[i]["inside"]) for n, i in I if i in by]
    o += table(["Text"] + [n for n, _ in I], [[f"{x['prompt']:,}\u00a0tokens"] + [num(v[i]["write"]) for _, v in I] for i, x in enumerate(I[0][1])])
    # long conversations
    L1, L2 = R["qwen4_long_context_524288"], R["qwen4_long_context_1048576"]
    ser = [L1, [x for x in L2 if x["conversation"] == 1], [x for x in L2 if x["conversation"] == 2]]
    three = [("room for 524,288 tokens", blue), ("room for 1,048,576, conversation 1", orange), ("room for 1,048,576, conversation 2", aqua)]
    charts["long"] = lines("Qwen4 in very long conversations, two cards", "Tokens per second, by the tokens already in the conversation", [("Writing", [[(x["prompt"], x["write_tok_s"]) for x in l] for l in ser]), ("Reading what is new", [[(x["prompt"], x["read_tok_s"]) for x in l] for l in ser])], three,
                           "Writing and reading speed of Qwen4 up to 977,004 tokens", cols=2, pw=440, ph=220, xname="tokens in the conversation", yname="tokens/s")
    o += ["## Long conversations", ""] + pic("long", "Writing and reading speed of Qwen4 up to 977,004 tokens")
    o += [f"Qwen4 looks at 2,048 chosen positions, however long the conversation: at {L2[-1]['prompt']:,} tokens it still writes {L2[-1]['write_tok_s']} tokens/s. All the words hidden in the texts were found.", ""]
    for title, l in (("Room for 524,288 tokens, one conversation that grows:", L1), ("Room for 1,048,576, a first conversation:", ser[1]), ("and a second one beside it:", ser[2])):
        o += [title, ""] + table(["Tokens in it", "New ones", "Reading (tok/s)", "Writing (tok/s)", "Hidden words found"], [[f"{x['prompt']:,}", f"{x['new']:,}", num(x["read_tok_s"], 1), num(x["write_tok_s"], 1), f"{x['words_found']} of {x['words_hidden']}"] for x in l], ["---:"] * 5)
    o += ["- Finding a word is an easy test: how well the model reasons over a million tokens was not measured. One run each.",
          "- Reading the last 508,822 tokens took 511.9 s. The next question, with the conversation kept, was answered after 3.41 s.",
          "- The million positions take 22,061 and 24,215 MiB of the 24,576 of each card, with a part of the conversation in RAM. The container had 100 GB; the least it needs was not measured. "
          "Settings: [`p40-2x-q8-1m.json`](../configs/p40-2x-q8-1m.json).", "",
          "GPT-OSS looks at everything in half of its layers, so there the attention's own speed counts. Version 0.2.0 of `engine-oss` has a new one:", ""]
    old, new = by["oss20-inside-1-v011"]["inside"] + by["oss20-long-v011"]["inside"], by["oss20-inside-1-v020"]["inside"] + by["oss20-long-v020"]["inside"]
    charts["depth"] = lines("GPT-OSS 20B on one card: long texts slow it down less", "Tokens per second, by the length of the text, no drafts", [("Writing", [[(x["prompt"], x["write"]) for x in v[3:]] for v in (old, new)]), ("Reading", [[(x["prompt"], x["read"]) for x in v[4:]] for v in (old, new)])],
                            [("engine-oss 0.1.1", gray), ("engine-oss 0.2.0", blue)], "GPT-OSS 20B by text length, old and new attention", cols=2, pw=440, ph=200, xname="tokens in the text", yname="tokens/s")
    o += pic("depth", "GPT-OSS 20B by the length of the text, old and new attention")
    o += table(["Tokens in the text", "Writing: 0.1.1", "0.2.0", "Reading: 0.1.1", "0.2.0"], [[f"{x['prompt']:,}", num(x["write"]), f"**{num(y['write'])}**", num(x["read"]), num(y["read"])] for x, y in zip(old, new)])
    K = runs["attention_us"]
    charts["attention"] = lines("One layer of attention, one card", "Microseconds, by the tokens to look at. Less is better. GPT-OSS's shape", [(n, [[(k, v[0]) for k, v in K["keys"][w]], [(k, v[1]) for k, v in K["keys"][w]]]) for w, n in (("1", "A window of 1 token"), ("2", "A window of 2 tokens"), ("4", "A window of 4 tokens"))],
                                [("before", gray), ("after", blue)], "Time of an attention layer by the tokens to look at, before and after", xname="tokens to look at", yname="us")
    o += ["The kernel behind it, alone:", ""] + pic("attention", "Time of an attention layer, before and after")
    # versions
    o += ["## Version by version", "", "What each release brought, and the number that shows it.", ""]
    o += table(["Version", "Date", "What it brought", "In numbers"], [[f"**{v['version']}**", v["date"].replace(" ", "\u00a0"), v["what"], v["numbers"].replace(" → ", "\u00a0→\u00a0")] for v in O["versions"]], ["---"] * 4)
    v = R["window_ms_by_tokens"]
    o += ["Qwen4, from llama.cpp to 0.2.0:", "", "<picture>", '  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">', '  <img alt="Qwen4 with llama.cpp, version 0.1.0 and version 0.2.0" src="images/speed-light.svg">', "</picture>", ""]
    names = ["0.1.1 (bench)", "0.1.2 (bench)", "0.1.4 (log)", "0.1.5 (log)"]
    rs = [(lambda m, i=i: m["ramp"][i]) for i in range(4)]
    charts["window"] = lines("Qwen4: a writing window got shorter", "Milliseconds, by the tokens a window checks. Less is better", [("Two cards", [[(i + 1, x) for i, x in enumerate(v[n])] for n in names])], list(zip(names, rs)), "Time of a writing window by its tokens, version by version", cols=1, pw=720, ph=260, xname="tokens in the window", yname="ms", xf=lambda x: f"{x:g}")
    o += pic("window", "Time of a writing window by its tokens, version by version")
    o += table(["Milliseconds a window, by its tokens"] + [str(i + 1) for i in range(5)], [[k] + [f"{y:.2f}" for y in x] for k, x in v.items()])
    o += ["(bench): the engine's own bench. (log): middle values of the engine's log over the same questions.", "",
          "The same 40 recorded requests, version by version: 1,565,290 prompt tokens, about 194,000 of them read, the rest kept from earlier requests.", "", "<picture>", '  <source media="(prefers-color-scheme: dark)" srcset="images/requests-dark.svg">', '  <img alt="Time of the same forty requests, version by version" src="images/requests-light.svg">', "</picture>", ""]
    f = R["forty_requests"]
    o += table(["Version", "All (s)", "Reading (s)", "Writing (tok/s)", "Against the first"], [[x["version"], x["total_s"], x["reading_s"], x["writing_tok_s"], f"{f[0]['total_s'] / x['total_s']:.2f} times"] for x in f])
    o += ["0.1.4 and 0.1.5 with f32 reading give the same 40 answers. With 16-bit and 8-bit reading the answers, and how many tokens they have, differ.", "",
          "### First ports", "", "How a model ran the day it was ported, and in the version that released it. Tokens per second.", ""]
    for n, k in (("Qwen3.6-35B-A3B, two cards", "qwen3.6-35b-a3b_q8_0"), ("Qwen3-Next-80B-A3B, two cards", "qwen3-next-80b-a3b_iq3_s_q4_k")):
        x = R[k]
        o += table([n] + [c[0].upper() + c[1:] if c == "first port" else c for c in x["versions"]] + ["Times llama.cpp"],
                   [[a] + [num(y, 1) for y in b[:2]] + [f"**{num(b[2], 1)}**", f"{b[2] / b[0]:.2f}"] for a, b in list(x["writing_tok_s"].items()) + [(f"Reading {int(t):,} tokens", b) for t, b in x["reading_tok_s"].items()]])
    o += ["Between the two columns: for Qwen3.6 [attention as a matrix product](EXPERIMENTS.md#attention-over-the-whole-context), for Qwen3-Next [whole-number reading](EXPERIMENTS.md#experts-of-3-and-4-bits-read-in-whole-numbers).", ""]
    # optimizations
    ch = O["changes"]
    fac = lambda c: c["after"] / c["before"] if c["better"] == "more" else c["before"] / c["after"]
    kept = sorted([c for c in ch if c["kept"]], key=lambda c: -fac(c))
    charts["changes"] = bars("Every optimization in the engines", "How many times as fast that part became", [(c["what"], fac(c), f"{fac(c):.2f}", f"{c['engine']} {c['version']}") for c in kept], "Gain of every optimization on its own part")
    o += ["## Every optimization", "", "Each number is for **the part named**, not for the whole engine.", ""] + pic("changes", "Gain of every optimization on its own part")
    unit = lambda c: {"tok/s": "tok/s"}.get(c["unit"], c["unit"])
    step = lambda c: f"{num(c['before'], c.get('d'))}\u00a0→\u00a0{num(c['after'], c.get('d'))}\u00a0{unit(c)}"
    for title, same in (("**The answers stay the same, bit by bit or word by word:**", True), ("**The rounding changes**, so an answer can differ here and there:", False)):
        o += [title, ""] + table(["Optimization", "Version", "Measured on", "Before → after", "Times"], [[c["what"], f"{c['engine'].replace('engine-', '')}\u00a0{c['version']}", c["on"], step(c), f"**{fac(c):.2f}**"] for c in kept if c["bits"].startswith("yes") == same], ["---", "---", "---", "---:", "---:"])
    o += ["Reading in 8 and in 16 bits went through the 270 questions: [quality](#quality).", "", "**Tried and left out:**", ""]
    o += table(["Idea", "Measured on", "Before → after", "Times"], [[c["what"], c["on"], step(c), f"{fac(c):.2f}"] for c in ch if not c["kept"]], ["---", "---", "---:", "---:"])
    o += ["The stories behind them: [EXPERIMENTS](EXPERIMENTS.md).", ""]
    e = R["expert_kernels_us_0.1.0"]
    o += ["What 8-bit weights cost against 6-bit ones, version 0.1.0, microseconds a launch on one card, gate and up / down:", ""]
    o += table(["Tokens in the window", "Q6_K", "Q8_0"], [[t] + [f"{a:.1f} / {b:.1f}" for a, b in (e["Q6_K"][i], e["Q8_0"][i])] for i, t in enumerate(e["tokens"])])
    # quality
    o += ["## Quality", "", "Speed is worth nothing if the answers get worse. 270 questions with known answers, tools on, thinking on. Qwen4:", ""]
    o += table(["Setup", "Right, temperature 0", "Right, temperature 0.6"], [[k, "-" if x["t0"] is None else f"{x['t0']} of 270", "-" if x["t0.6"] is None else f"{x['t0.6']} of 270"] for k, x in R["quality_270_questions"].items()])
    o += ["One run each. A few answers of difference say nothing: over both temperatures the three ways of reading give 523, 525 and 522 right of 540. The UD-Q6_K_XL file had the experts of its draft layer at Q5_K.", ""]
    q = runs["quality_partial"]
    o += [f"Qwen3.6-35B-A3B: {q['right']} right of the first {q['asked']} questions; the other {270 - q['asked']} were not asked yet, so it has no score. **No other model was put through the questions.** For the others there are only word-by-word comparisons:", ""]
    o += table(["Model", "Texts compared", "Same words", "Where they differ"], [[x["model"], x["texts"], x["same"], x["differ"]] for x in runs["same_words"]], ["---", "---:", "---:", "---"])
    # memory
    o += ["## Memory", "", "GiB used on each card once the model is loaded, other programs of the machine taken off. A Tesla P40 has 24.", ""]
    o += table(["Model", "This project", "llama.cpp"], [[m["name"], mem(a), mem(b) if b else "-"] for m, b, a in full if a and a.get("memory_mib")])
    o += ["The engines fill the cards on purpose: what the model leaves is kept for conversations.", ""]
    # missing
    o += ["## What is missing", "", f"- **Quality** of every model but Qwen4.", "- **More than one run** of each test, and any other machine: [send yours](../benchmarks/README.md).",
          f"- These models were measured with llama.cpp only, or not at all. They have no engine here yet:", ""]
    o += table(["Model", "Cards", "llama.cpp: Python", "Edit", "20,000 tokens read"], [[m["name"], m["cards"], num(val(m, "before", "python")), num(val(m, "before", "edit")), num(val(m, "before", "read_12k"), 0)] for m in todo])
    o += ["The numbers for programs: [`runs.json`](data/runs.json), [`gains.json`](data/gains.json), [`results.json`](data/results.json), [`optimizations.json`](data/optimizations.json)."]
    out = {PAGE: "\n".join(o).rstrip() + "\n"}
    for n, draw in charts.items():
        for mode, m in MODES.items():
            out[IMG / f"all-{n}-{mode}.svg"] = draw(m)
    return out


def main():
    a = sys.argv[1:]
    if a and a[0] in ("--add", "--log"):
        return add(a[0], a[1:])
    if a and a[0] != "--check":
        sys.exit(__doc__)
    out = build()
    for p, t in out.items():
        if p.suffix == ".svg":
            parseString(t.encode())   # a browser shows nothing at all of a file that is not XML
    if a:
        old = [str(p.relative_to(ROOT)) for p, t in out.items() if not p.exists() or p.read_text() != t]
        print("not up to date: " + ", ".join(old) if old else "docs/ALL_RESULTS.md and its charts are up to date")
        sys.exit(1 if old else 0)
    for p, t in out.items():
        p.write_text(t)
    print(f"{PAGE.relative_to(ROOT)} and {len(out) - 1} pictures")


if __name__ == "__main__":
    main()

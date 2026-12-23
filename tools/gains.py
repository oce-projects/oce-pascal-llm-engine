#!/usr/bin/env python3
"""gains.py 1.0.0 - every model measured with this engine and with llama.cpp on the same cards: docs/data/gains.json -> docs/GAINS.md

  gains.py                                             write docs/GAINS.md from docs/data/gains.json
  gains.py --check                                     say whether docs/GAINS.md is up to date (exit 1: it is not)
  gains.py --add KEY before|after BENCH.json [REAL.json]   put the numbers of a bench (tools/bench_speed.py) in gains.json

No number is typed by hand: they come from the bench files, and the page comes from the numbers.

Changelog
1.0.0 - 23 Dec 2026 - first version
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA, PAGE = os.path.join(ROOT, "docs/data/gains.json"), os.path.join(ROOT, "docs/GAINS.md")
WRITE = [("python", "write python t0", "Python module"), ("javascript", "write javascript t0", "JavaScript"), ("italian", "write italian t0", "Italian text"),
         ("thinking", "write python think", "Python, thinking first"), ("edit", "edit file", "Edit of a file")]
READ = [("read_12k", "read 12k", "Prompt of 20,000 tokens"), ("read_40k", "read 40k", "Prompt of 60,000 tokens"), ("read_90k", "read 90k", "Prompt of 130,000 tokens")]


def numbers(bench, real=None):
    b, o = json.load(open(bench)), {}
    for key, name, _ in WRITE:
        if b.get(name, {}).get("write"):
            o[key] = b[name]["write"]
    for key, name, _ in READ:
        if b.get(name, {}).get("read"):
            o[key] = b[name]["read"]
            if "ZANZIBAR" not in b[name].get("text", ""):   # the word hidden in the prompt, asked for at its end
                o["word_not_back"] = True
    if real:
        r = [x for x in json.load(open(real)) if not x["error"]]
        o["real"] = {"requests": len(r), "total_s": round(sum(x["total_s"] for x in r), 1), "first_token_s": round(sorted(x["first_s"] for x in r)[len(r) // 2], 2),
                     "writing": round(sum(x["gen"] for x in r) / sum(x["total_s"] - x["first_s"] for x in r), 1), "calls": sum(x["calls"] for x in r), "good_calls": sum(x["good_calls"] for x in r)}
    return o


def f(x, d=1):
    return "-" if x is None else f"{x:,.{d}f}"


def times(a, b):
    return f"**{b / a:.1f} times**" if a and b else "-"


def bold(x, d=1):
    return "-" if x is None else f"**{f(x, d)}**"


def cards(m):   # "3, then 2": the two engines on different cards
    b, a = (m.get(s, {}).get("cards", m["cards"]) for s in ("before", "after"))
    return str(a) if a == b else f"{b}, then {a}"


def page(d):
    ms = d["models"]
    done = [m for m in ms if m.get("after")]
    todo = [m for m in ms if not m.get("after")]
    done.sort(key=lambda m: -(m["after"].get("python", 0) / m["before"]["python"] if m.get("before", {}).get("python") else 0))
    o = ["# Gains: every model, before and after", "",
         "<!-- written by tools/gains.py from docs/data/gains.json: change those, not this page -->", "",
         "What runs better with this project's engines, model by model. **Before** is llama.cpp on the same cards, with the same file unless a note",
         "says otherwise. **After** is this project's engine. All speeds are in tokens per second.", "", d["method"], "",
         "## Writing", "", "A Python module of 900 tokens, temperature 0.", "",
         "| Model | Cards | Before | After | Gain |", "|---|---:|---:|---:|---:|"]
    for m in done:
        b, a = m.get("before", {}), m["after"]
        o.append(f"| {m['name']} | {cards(m)} | {f(b.get('python'))} | {bold(a.get('python'))} | {times(b.get('python'), a.get('python'))} |")
    o += ["", "## Reading", "", "A new prompt, none of it in the cache.", "",
          "| Model | 20,000 tokens: before | after | 60,000 tokens: before | after |", "|---|---:|---:|---:|---:|"]
    for m in done:
        b, a = m.get("before", {}), m["after"]
        o.append(f"| {m['name']} | {f(b.get('read_12k'), 0)} | {bold(a.get('read_12k'), 0)} | {f(b.get('read_40k'), 0)} | {bold(a.get('read_40k'), 0)} |")
    real = [m for m in done if m["after"].get("real") and m.get("before", {}).get("real")]
    if real:
        o += ["", "## Real work", "", d["real_work"], "", "| Model | Time for all, before | after | First token, before | after |", "|---|---:|---:|---:|---:|"]
        for m in real:
            b, a = m["before"]["real"], m["after"]["real"]
            o.append(f"| {m['name']} | {f(b['total_s'])} s | **{f(a['total_s'])} s** | {f(b['first_token_s'], 2)} s | **{f(a['first_token_s'], 2)} s** |")
        o += ["", "Tool calls with valid arguments, of those made:", "", "| Model | Before | After |", "|---|---:|---:|"]
        for m in real:
            b, a = m["before"]["real"], m["after"]["real"]
            o.append(f"| {m['name']} | {b['good_calls']} of {b['calls']} | {a['good_calls']} of {a['calls']} |")
    o += ["", "## What each model lets the cards divide", "",
          "A card can only help where the work splits into parts that do not wait for each other. This is what was found, model by model.", ""]
    for m in done:
        b, a = m.get("before", {}), m["after"]
        o += [f"### {m['name']}", "", f"{m['file']}. {m['kind']}. Engine: {m['engine']}. State: {m['state']}.", ""]
        o += [m["divided"], ""]
        rows = [(n, b.get(k), a.get(k)) for k, _, n in WRITE + READ if b.get(k) or a.get(k)]
        o += ["| | Before | After | Gain |", "|---|---:|---:|---:|"] + [f"| {n} | {f(x)} | {f(y)} | {times(x, y)} |" for n, x, y in rows]
        late = [n for n, x in (("before", b), ("after", a)) if x.get("word_not_back")]
        if late:
            o += ["", f"The word hidden in the long prompts did not come back within the test's few tokens ({' and '.join(late)}): the model thinks before it answers."]
        for n in m.get("notes", []):
            o += ["", n]
        o.append("")
    if todo:
        o += ["## Not done yet", "", "Models measured with llama.cpp only. **The last column is a hypothesis**, not a measure.", "",
              "| Model | Cards | Before: writing | Before: reading 20,000 | What could be divided |", "|---|---:|---:|---:|---|"]
        for m in todo:
            b = m.get("before", {})
            o.append(f"| {m['name']} | {cards(m)} | {f(b.get('python'))} | {f(b.get('read_12k'), 0)} | {m['divided']} |")
        o.append("")
        for m in todo:
            for n in m.get("notes", []):
                o += [f"- {m['name']}: {n}"]
        if o[-1] != "":
            o.append("")
    return "\n".join(o).rstrip() + "\n"


def main():
    d = json.load(open(DATA))
    if len(sys.argv) > 1 and sys.argv[1] == "--add":
        key, side, bench = sys.argv[2:5]
        m = next(x for x in d["models"] if x["key"] == key)
        keep = {k: v for k, v in m.get(side, {}).items() if k in ("cards", "with")}
        m[side] = {**keep, **numbers(bench, sys.argv[5] if len(sys.argv) > 5 else None)}
        json.dump(d, open(DATA, "w"), indent=1, ensure_ascii=False)
        open(DATA, "a").write("\n")
    p = page(d)
    if "--check" in sys.argv:
        same = os.path.exists(PAGE) and open(PAGE).read() == p
        print("docs/GAINS.md is up to date" if same else "docs/GAINS.md is not what docs/data/gains.json gives: run tools/gains.py")
        sys.exit(0 if same else 1)
    open(PAGE, "w").write(p)
    print(f"docs/GAINS.md: {len(d['models'])} models")


if __name__ == "__main__":
    main()

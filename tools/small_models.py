#!/usr/bin/env python3
"""small_models.py 1.0.0 - the small models tried as helpers of a bigger one, on one card: docs/data/small_models.json -> docs/SMALL_MODELS.md

  small_models.py                                  write docs/SMALL_MODELS.md
  small_models.py --check                          say whether it is up to date (exit 1: it is not)
  small_models.py --take RUN model=.. engine=.. version=.. file=.. [memory=MIB] [positions=N] [chats=N] [pool=N] [note=..] PART=FILE.json ..
      put a run into the data: its numbers, none of its texts. PART: speed, together, agents, tasks, explore, explore_think, needle
      (files of the test program of this project) or bench (tools/bench_speed.py)

No number is typed by hand. No libraries.

Changelog
1.0.0 - 1 Jan 2027 - first version
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, PAGE = ROOT / "docs/data/small_models.json", ROOT / "docs/SMALL_MODELS.md"
TASKS = [("extract", "Fields of an invoice"), ("classify", "Sort messages"), ("rename", "Rename in code"), ("tools", "Right tool call"), ("translate", "Translate")]


def n(v, d=1):
    return "-" if v is None else f"{v:,.{d}f}"


# ---------------------------------------------------------------- taking numbers in
def take(part, d):
    if part == "speed":
        return {"write": {k[6:]: v["write"] for k, v in d.items() if k.startswith("write ") and v.get("write")},
                "read": [[v["prompt"], v["read"], v["s"]] for k, v in d.items() if k.startswith("read ") and v.get("read")]}
    if part == "bench":
        g = lambda k, f: (d.get(k) or {}).get(f)
        t = [d[f"agent turn {i}"]["ttft"] for i in range(2, 6) if g(f"agent turn {i}", "ttft")]
        j = [v for k, v in d.items() if k.startswith("json ") and isinstance(v, dict)]
        o = {"write": {a: g(b, "write") for a, b in (("python", "write python t0"), ("italian", "write italian t0"), ("javascript", "write javascript t0"), ("thinking", "write python think"),
                                                      ("edit", "edit file")) if g(b, "write")},
             "read": [[g(k, "prompt"), g(k, "read"), g(k, "ttft"), "ZANZIBAR" in (g(k, "text") or "")] for k in ("read 12k", "read 40k", "read 90k") if g(k, "read")]}
        if t:
            o["turn_first_s"] = round(sum(t) / len(t), 2)
        if j:
            o["json_valid"] = [sum(bool(x.get("valid")) for x in j), len(j)]
        return o
    if part == "together":
        return {str(v["agents"]): v["total"] for v in d.values()}
    if part == "agents":
        return {str(v["agents"]): v["wall"] for v in d.values()}
    if part == "tasks":
        return {k: [sum(bool(r[0]) for r in d[k]["rows"]), len(d[k]["rows"]), d[k]["wall"]] for k, _ in TASKS if k in d}
    if part.startswith("explore"):
        e = d["explore"]
        return {"right": e["ok"], "value": sum(bool(r.get("value")) for r in e["rows"]), "of": e["of"], "s": e["wall"]}
    if part == "needle":
        return [[v["prompt"], bool(v["ok"]), v["s"]] for v in d.values() if v.get("prompt")]
    raise SystemExit(f"unknown part {part}")


def add(a):
    d = json.loads(DATA.read_text())
    r = {"id": a[0]}
    for x in a[1:]:
        k, v = x.split("=", 1)
        if k in ("model", "engine", "version", "file", "note"):
            r[k] = v
        elif k in ("memory", "positions", "chats", "pool"):
            r[k] = int(v)
        else:
            r[k] = take(k, json.load(open(v)))
    if r["model"] not in d["models"]:
        raise SystemExit(f"{r['model']}: not among the models of {DATA.name}")
    d["runs"] = [x for x in d["runs"] if x["id"] != r["id"]] + [r]
    DATA.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- the page
def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)] + ["| " + " | ".join(r) + " |" for r in rows] + [""] if rows else []


def page(d):
    M, o = d["models"], []
    order = list(M)
    R = sorted(d["runs"], key=lambda r: (order.index(r["model"]), r["engine"] != "llama.cpp", r["id"]))
    name = lambda r: f"{M[r['model']]['name']}, {r['file']}" + ("" if r["engine"] == "llama.cpp" else f", **{r['engine']}**")
    o += ["# Small models on one card", "", "<!-- written by tools/small_models.py from docs/data/small_models.json: do not edit by hand -->", ""] + d["intro"] + [""]
    o += ["## The models", ""]
    o += table(["Model", "Kind", "File, GB", "Read for a token, GB", "Licence"],
               [[f"[{m['name']}]({m['url']})", m["kind"], n(m.get("gb"), 2), n(m.get("active_gb"), 2), m["licence"]] for m in M.values()])
    o += ["\"Read for a token\" counts the weights one word passes over. Without drafts a card cannot write faster than its memory divided by that number.", ""]
    w = lambda r, k: ((r.get("bench") or {}).get("write") or (r.get("speed") or {}).get("write") or {}).get(k)
    o += ["## Writing, one chat", "", "Tokens a second, temperature 0.", ""]
    o += table(["Model and engine", "Python", "JavaScript", "Italian", "Edit of a file"], [[name(r)] + [n(w(r, k)) for k in ("python", "javascript", "italian", "edit")] for r in R if w(r, "python")])
    B = [r for r in R if (r.get("bench") or {}).get("read")]
    o += ["## Reading", "", "Tokens a second; between brackets the seconds before the first word. The same texts for all: each model cuts them into its own tokens.", ""]
    cell = lambda r, i: "-" if len(r["bench"]["read"]) <= i else f"{n(r['bench']['read'][i][1], 0)} ({n(r['bench']['read'][i][2])} s){'' if r['bench']['read'][i][3] else ' *'}"
    o += table(["Model and engine", "about 17,000 tokens", "about 60,000", "about 130,000", "next turn of an agent, s"], [[name(r)] + [cell(r, i) for i in range(3)] + [n(r["bench"].get("turn_first_s"), 2)] for r in B])
    o += ["\\* the word hidden in the text was not given back.", ""] if any(not x[3] for r in B for x in r["bench"]["read"]) else []
    T = [r for r in R if r.get("together")]
    o += ["## Several chats at the same time", "", "Writing only, 400 tokens each: tokens a second of all the chats together.", ""]
    o += table(["Model and engine", "1", "2", "4", "6"], [[name(r)] + [n(r["together"].get(k)) for k in "1246"] for r in T])
    G = [r for r in R if r.get("agents")]
    o += ["Each chat with about 7,000 tokens of its own to read and 300 to write: seconds until the last one ends.", ""]
    o += table(["Model and engine", "1", "2", "4", "6"], [[name(r)] + [n(r["agents"].get(k)) for k in "1246"] for r in G])
    K = [r for r in R if r.get("tasks")]
    o += ["## Small jobs", "", "Right answers, checked by a program.", ""]
    o += table(["Model and engine"] + [b for _, b in TASKS], [[name(r)] + [f"{r['tasks'][k][0]} of {r['tasks'][k][1]}" if k in r["tasks"] else "-" for k, _ in TASKS] for r in K])
    o += ["## Looking for things in code, alone", "", d["explore"], ""]
    rows = []
    for r in R:
        for k, t in (("explore", ""), ("explore_think", ", thinking")):
            if k in r:
                rows.append([name(r) + t, f"{r[k]['right']} of {r[k]['of']}", f"{r[k]['value']} of {r[k]['of']}", n(r[k]["s"], 0)])
    o += table(["Model and engine", "Value and file right", "Value right", "Seconds for all"], rows)
    P = [r for r in R if r.get("memory")]
    o += ["## Memory", ""]
    o += table(["Model and engine", "Positions", "Chats", "MiB"], [[name(r), n(r.get("positions"), 0), n(r.get("chats"), 0), n(r["memory"], 0)] for r in P])
    N = [r for r in R if r.get("note")]
    if N:
        o += ["## Notes", ""] + [f"- **{name(r).replace('**', '')}:** {r['note']}" for r in N] + [""]
    return "\n".join(o + d["end"]) + "\n"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--take"]:
        add(sys.argv[2:])
    t = page(json.loads(DATA.read_text()))
    if sys.argv[1:2] == ["--check"]:
        ok = PAGE.exists() and PAGE.read_text() == t
        print("docs/SMALL_MODELS.md:", "up to date" if ok else "NOT up to date")
        sys.exit(not ok)
    PAGE.write_text(t)
    print(PAGE)

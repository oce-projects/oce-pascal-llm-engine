#!/usr/bin/env python3
"""community_table.py 1.0.0 - checks the reports of benchmarks/community and rewrites the table of benchmarks/README.md
community_table.py [--check]   --check: only says whether the table is up to date (exit 1 if not)"""
import json, pathlib, sys

B = pathlib.Path(__file__).resolve().parent.parent / "benchmarks"
A, Z = "<!-- table: tools/community_table.py -->", "<!-- end of table -->"
rows = []
for f in sorted((B / "community").glob("*.json")):
    r = json.loads(f.read_text()); miss = [k for k in ("date", "name", "model", "engine", "cards", "runs") if not r.get(k)]
    if miss: sys.exit(f"{f.name}: missing {', '.join(miss)}")
    if any(k in x for x in r["runs"].values() for k in ("text", "think", "tools")): sys.exit(f"{f.name}: holds texts, make it again with share_benchmark.py")
    c = {}
    for x in r["cards"]: c[x.get("name", "?")] = c.get(x.get("name", "?"), 0) + 1
    v = lambda k, w: f"{r['runs'][k][w]:,.1f}" if r["runs"].get(k, {}).get(w) else "-"
    esc = lambda s: str(s).replace("|", "/").replace("\n", " ")
    rows.append(f"| {esc(r['name'])} | {esc(', '.join(f'{n} x {k}' for k, n in c.items()))} | {esc(r['model'])} | {v('write python t0', 'write')} | {v('read 40k', 'read')} | [{r['date']}](community/{f.name}) |")
t = "\n".join([A, "", "| Who | Cards | Model | Writing Python, tok/s | Reading a long prompt, tok/s | Report |", "|---|---|---|---:|---:|---|", *rows, "", Z])
p = B / "README.md"; s = p.read_text(); n = s[:s.index(A)] + t + s[s.index(Z) + len(Z):]
if "--check" in sys.argv: sys.exit(0 if n == s else "benchmarks/README.md: run tools/community_table.py")
p.write_text(n); print(len(rows), "reports")

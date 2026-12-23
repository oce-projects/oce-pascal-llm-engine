#!/usr/bin/env python3
"""window_times.py 1.0.0 - the time of the writing windows by their size, from the file of Q4E_DRAFTLOG: window_times.py FILE [FROM_MS [TO_MS]]
A line of it: time_ms conversation - rows kept kind window_ms draft_ms chances... (kind m: the draft layer's drafts, l: copied ones)"""
import statistics, sys

if len(sys.argv) < 2: sys.exit(__doc__)
since = int(sys.argv[2]) if len(sys.argv) > 2 else 0
until = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 62
rows = {}
for line in open(sys.argv[1], errors="ignore"):
    p = line.split()
    try:
        if len(p) >= 8 and since <= int(p[0]) < until: rows.setdefault((p[5], int(p[3])), []).append((float(p[6]), int(p[4])))
    except ValueError: continue
total = sum(map(len, rows.values()))
for (kind, t), v in sorted(rows.items()):
    ms = [x[0] for x in v]
    print(f"{kind} {t:2d} rows: {len(v):7d} windows ({len(v) / total:5.1%}), median {statistics.median(ms):6.3f} ms, mean {statistics.fmean(ms):6.3f} ms, "
          f"{statistics.fmean(x[1] for x in v):.2f} tokens kept")
print(total, "windows")

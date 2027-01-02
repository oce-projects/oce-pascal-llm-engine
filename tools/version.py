#!/usr/bin/env python3
"""version.py 1.0.0 - writes the version of the project in the files that hold it, or checks that they all say the same
version.py 0.9.2    writes it in VERSION, CITATION.cff and the badge of README.md; the entry of CHANGELOG.md is written by hand
version.py --check  exit 1 if one of the four says another version. share_benchmark.py copies VERSION into every report"""
import pathlib, re, sys

R = pathlib.Path(__file__).resolve().parent.parent
WHERE = {"VERSION": r"^()(\d+\.\d+\.\d+)()\s*$", "CITATION.cff": r"^(version: )(\d+\.\d+\.\d+)()$", "README.md": r"(badge/version-)(\d+\.\d+\.\d+)(-)", "CHANGELOG.md": r"^(## )(\d+\.\d+\.\d+)( - \d{4}-\d\d-\d\d)$"}


def find(f):
    m = re.search(WHERE[f], (R / f).read_text(), re.M)
    return m or sys.exit(f"{f}: no version found")


a = sys.argv[1] if len(sys.argv) == 2 else sys.exit(__doc__)
if a != "--check":
    if not re.fullmatch(r"\d+\.\d+\.\d+", a): sys.exit(__doc__)
    for f in ("VERSION", "CITATION.cff", "README.md"):
        m, s = find(f), (R / f).read_text(); (R / f).write_text(s[:m.start(2)] + a + s[m.end(2):])
v = {f: find(f)[2] for f in WHERE}
print(", ".join(f"{f} {x}" for f, x in v.items())); sys.exit(len(set(v.values())) > 1)

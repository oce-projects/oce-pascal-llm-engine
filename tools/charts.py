#!/usr/bin/env python3
"""charts.py 1.0.1 - draws docs/images/*.svg from docs/data/results.json, light and dark. No libraries: python3 tools/charts.py"""
import json, pathlib
from xml.sax.saxutils import escape, quoteattr

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "docs/data/results.json").read_text())
# old to new is an order: one hue from faint to strong. Surface, ink, second ink, grid, the three steps
MODES = {"light": ("#ffffff", "#191919", "#666666", "#e4e4e4", ("#84b9f3", "#338ced", "#0f4a96")),
         "dark": ("#191919", "#efefef", "#9c9c9c", "#333333", ("#1757ac", "#338ced", "#b6d5f8"))}
FONT = "font-family='system-ui,-apple-system,Segoe UI,Verdana,sans-serif'"


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return f"<text x='{x:.1f}' y='{y:.1f}' fill='{fill}' font-size='{size}' text-anchor='{anchor}' font-weight='{weight}' {FONT}>{escape(s)}</text>"


def bar(x, y, w, h, fill, tip):   # square at the axis, round at the value
    r = min(4, w)
    return (f"<path d='M{x} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z' fill='{fill}'>"
            f"<title>{escape(tip)}</title></path>")


def number(v): return f"{v:,.0f}" if v >= 1000 else f"{v:g}"


def speed(mode):
    bg, ink, ink2, grid, steps = MODES[mode]
    s, names = D["speed_tok_s"], D["speed_tok_s"]["versions"]
    out, W, left, wide, y = [], 760, 140, 520, 78
    out += [text(20, 30, "Tokens per second on two Tesla P40", ink, 17, weight=600)]
    x = 20
    for n, c in zip(names, steps):
        out += [f"<rect x='{x}' y='44' width='12' height='12' rx='2' fill='{c}'/>", text(x + 18, 55, n, ink2)]
        x += 34 + 8 * len(n)
    for title, rows in (("Writing", [k for k in s if k not in ("versions", "Reading")]), ("Reading a prompt of over 100,000 tokens", ["Reading"])):
        top = max(max(s[k]) for k in rows)
        out += [text(20, y + 14, title, ink, 14, weight=600)]
        y += 28
        start = y
        for k in rows:
            if title == "Writing": out += [text(left - 12, y + 31, k, ink, 13, "end")]
            for v, n, c in zip(s[k], names, steps):
                w = wide * v / top
                out += [bar(left, y, w, 14, c, f"{k}, {n}: {number(v)} tokens/s"), text(left + w + 8, y + 11.5, number(v), ink if n == names[-1] else ink2, 12, weight=600 if n == names[-1] else 400)]
                y += 16
            y += 12
        out += [f"<path d='M{left - .5} {start - 4}V{y - 8}' stroke='{ink2}' stroke-width='1'/>"]
        y += 14
    return svg(W, y, bg, out, "Writing and reading speed of llama.cpp, version 0.1.0 and version 0.2.0")


def requests(mode):
    bg, ink, ink2, grid, steps = MODES[mode]
    rows, W, left, wide, y = D["forty_requests"], 760, 190, 470, 78
    top = max(r["total_s"] for r in rows)
    out = [text(20, 30, "Forty recorded requests of a coding agent, seconds", ink, 17, weight=600)]
    x = 20
    for n, c in (("reading prompts", steps[1]), ("everything else, writing most of all", steps[0])):
        out += [f"<rect x='{x}' y='44' width='12' height='12' rx='2' fill='{c}'/>", text(x + 18, 55, n, ink2)]
        x += 34 + 8 * len(n)
    start = y
    for r in rows:
        a, b = wide * r["reading_s"] / top, wide * r["total_s"] / top
        last = r is rows[-1]
        out += [text(left - 12, y + 14, r["version"], ink, 13, "end", 600 if last else 400),
                f"<rect x='{left}' y='{y}' width='{a:.1f}' height='18' fill='{steps[1]}'><title>{escape(r['version'])}: reading {r['reading_s']} s</title></rect>",
                bar(round(left + a + 2, 1), y, b - a - 2, 18, steps[0], f"{r['version']}: the rest {r['total_s'] - r['reading_s']:.1f} s"),
                text(left + b + 8, y + 14, f"{r['total_s']:.1f}", ink if last else ink2, 13, weight=600 if last else 400)]
        y += 28
    out += [f"<path d='M{left - .5} {start - 4}V{y - 6}' stroke='{ink2}' stroke-width='1'/>"]
    return svg(W, y + 8, bg, out, "Time of the same forty requests, version by version")


def svg(w, h, bg, parts, label):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img' aria-label={quoteattr(label)}>"
            f"<rect width='{w}' height='{h}' rx='8' fill='{bg}'/>" + "".join(parts) + "</svg>\n")


for mode in MODES:
    for name, draw in (("speed", speed), ("requests", requests)):
        p = ROOT / f"docs/images/{name}-{mode}.svg"
        p.write_text(draw(mode))
        print(p.relative_to(ROOT))

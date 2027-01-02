#!/usr/bin/env python3
"""pascal_cards.py 1.0.0 - writes the list of every NVIDIA Pascal card, tested or still to test, from docs/data/pascal_cards.json
pascal_cards.py [--check | --issue]   no option: writes docs/PASCAL_CARDS.md and the counts in README.md and benchmarks/README.md
  --check: only says whether they are up to date (exit 1 if not)   --issue: prints the list for the GitHub issue that asks for benchmarks
A card becomes tested by giving it "tested": "what ran, with a link" in the JSON file."""
import json, pathlib, re, sys

R = pathlib.Path(__file__).resolve().parent.parent
WEB, ISSUE = "https://github.com/oce-projects/oce-pascal-llm-engine", "https://github.com/oce-projects/oce-pascal-llm-engine/issues/3"
G = json.loads((R / "docs/data/pascal_cards.json").read_text())["groups"]
ALL = [c for g in G for c in g["cards"]]
names = [c["name"] for c in ALL]
if len(set(names)) != len(names): sys.exit("a card is there twice")
DONE, COUNT = sum("tested" in c for c in ALL), f"{sum('tested' in c for c in ALL)} of {len(ALL)}"


def line(c, web=False):
    """One card of the check list."""
    s = f"- [{'x' if 'tested' in c else ' '}] **{c['name']}**, {c['memory']}, {c['chip']}"
    if "note" in c: s += f" ({c['note']})"
    if "tested" in c: s += f". **Tested**: {c['tested']}"
    return re.sub(r"\]\((?!http)([^)]+)\)", lambda m: f"]({WEB}/blob/main/docs/{m.group(1)})", s) if web else s


def lists(web=False, level="##"):
    o = []
    for g in G:
        n = sum("tested" in c for c in g["cards"])
        o += [f"{level} {g['family']}, {g['about']}: {n} of {len(g['cards'])}", "", *(line(c, web) for c in g["cards"]), ""]
    return o


PAGE = "\n".join([
    "# Pascal cards: tested, and still to test", "",
    f"**{COUNT} cards tested.** The goal is the whole Pascal series, each card as fast as it can go. We own two kinds of card: for all the others **we need your benchmark**.",
    f"If yours has no tick, [write its numbers in this issue]({ISSUE}): a few lines are enough, and a failure is useful too. How to measure: [benchmarks](../benchmarks/README.md).", "",
    "A tick means: an engine of this project ran on that card, and its speed was measured.", "",
    *lists(),
    "## What to try first", "",
    "The memory of each model was measured on a Tesla P40. **Nothing in this table was tried on the cards without a tick.**", "",
    "| Memory of the card | Try first | Good to know |", "|---|---|---|",
    "| 24 GB | [every setup for one P40](HARDWARE.md#what-runs-on-what) | a Quadro P6000 is the closest to a P40 |",
    "| 16 GB | GPT-OSS 20B or Ling-3.0-tiny, 14.6 GiB each; Qwen3.5-4B | |",
    "| 11 and 12 GB | Qwen3.5-4B or FrogNano-4B on `engine-small`, with fewer chats | two cards of 12 GB have the memory of one P40 |",
    "| 8 GB | Qwen3.5-4B on `engine-small`, one chat | runs on a Quadro P4200, with 65,536 tokens of conversation |",
    "| 5 and 6 GB | Qwen3.5-2B on `engine-small`, a file of 2.0 GB | |",
    "| 4 GB or less | the same, with one short chat and `SM_CHUNK=512` | with 2 GB the file alone almost fills the card |", "",
    "**Tesla P100 and Quadro GP100** are the only two with the GP100 chip (`ARCH=sm_60`). It lacks the `dp4a` instruction, which the other engines use: only `engine-q4e` is built for",
    "it, and it has never run on the card. All the others are built with `ARCH=sm_61`.", "",
    "## How the list was made", "",
    "- The names are those in the list of supported products of NVIDIA's Linux driver 580.95.05, checked against the public register of PCI cards (`pci.ids`), which adds two. Memory comes from NVIDIA's documents,",
    "  Wikipedia and the makers' pages; where sources give two sizes, both are written.",
    "- A Max-Q version counts with its card. Boards of other makers with the same chip, such as Matrox D1450 and D1480, and samples never sold are left out.",
    "- **Left out on purpose**: Jetson TX2 and DRIVE PX 2. They have a Pascal chip too (GP10B), but they are whole small computers with an ARM processor and their own system.",
    f"- Is a card missing, or wrong? [Tell us]({ISSUE}).", "",
    "This page is written by `tools/pascal_cards.py` from [`docs/data/pascal_cards.json`](data/pascal_cards.json).", ""])


def marked(s, name):
    """The count between <!-- CARDS --> marks."""
    n, k = re.subn(r"(<!-- CARDS -->).*?(<!-- /CARDS -->)", rf"\g<1>{COUNT}\g<2>", s)
    if not k: sys.exit(f"{name}: no <!-- CARDS --> mark")
    return n


if "--issue" in sys.argv:
    print("\n".join(lists(True, "###")).rstrip())
    sys.exit()
out = {"docs/PASCAL_CARDS.md": PAGE}
for f in ("README.md", "benchmarks/README.md"): out[f] = marked((R / f).read_text(), f)
old = [f for f, s in out.items() if not (R / f).exists() or (R / f).read_text() != s]
if "--check" in sys.argv: sys.exit(f"{', '.join(old)}: run tools/pascal_cards.py" if old else 0)
for f in old: (R / f).write_text(out[f])
print(COUNT, "cards tested; written:", ", ".join(old) or "nothing new")

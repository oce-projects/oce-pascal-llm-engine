#!/usr/bin/env python3
"""draft_vocab.py 1.0.0 - the list of tokens the draft layer may propose, for a model with another vocabulary.

    python3 tools/draft_vocab.py engine/data/draft_vocab_sl.bin OLD/vocab.json NEW/vocab.json OUT.bin

The list holds token ids, so it fits one vocabulary only. This keeps the same words: each token of the old list by its text, then
the new vocabulary's special tokens and its first Latin-script tokens until the list is as long as the old one. A word that is not
on the list is never drafted, only written by the model itself: the list changes the speed, never the text. Standard library only."""
import json, struct, sys

if len(sys.argv) != 5:
    sys.exit(__doc__)
raw = open(sys.argv[1], "rb").read()
old_ids = struct.unpack("<%dI" % (len(raw) // 4), raw)
old = {i: t for t, i in json.load(open(sys.argv[2], encoding="utf-8")).items()}
new = json.load(open(sys.argv[3], encoding="utf-8"))
# the byte alphabet of GPT-2 vocabularies: printable bytes stand for themselves, the others for characters from 256 on
keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
byte = {chr(b): b for b in keep}
byte.update({chr(256 + n): b for n, b in enumerate(b for b in range(256) if b not in keep)})
def latin(token):
    try:
        text = bytes(byte[c] for c in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return False
    return all(ord(c) < 0x250 or 0x2000 <= ord(c) < 0x2200 for c in text)
ids = [new[old[i]] for i in old_ids if old.get(i) in new]
same, have = len(ids), set(ids)
special = [i for t, i in new.items() if t.startswith("<") and t.endswith(">") and len(t) > 4 and i >= len(new) - 1000]
for i in special + [i for t, i in sorted(new.items(), key=lambda x: x[1]) if latin(t)]:
    if len(ids) >= len(old_ids):
        break
    if i not in have:
        ids.append(i), have.add(i)
open(sys.argv[4], "wb").write(struct.pack("<%dI" % len(ids), *ids))
print("%d tokens: %d of the old list's %d by their text, %d more" % (len(ids), same, len(old_ids), len(ids) - same))

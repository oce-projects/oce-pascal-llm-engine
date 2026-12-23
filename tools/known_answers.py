#!/usr/bin/env python3
"""known_answers.py 1.0.0 - does an engine still give the same answers? Fixed questions at temperature 0, one hash each.

known_answers.py URL MODEL FILE --save     write the hashes of the engine that is trusted
known_answers.py URL MODEL FILE            compare: exit 0 all the same, 1 something differs, 2 no answer

URL: http://host:port of an OpenAI-compatible server. Keep one FILE for each way of reading prompts (Q4E_PF_INT): their answers differ.
The questions are read after a text of this repository, so that the prompt reader is checked too, not only the writing."""
import argparse, hashlib, json, pathlib, sys, time, urllib.request

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("url"), a.add_argument("model"), a.add_argument("file"), a.add_argument("--save", action="store_true")
a = a.parse_args()
LICENCE = (pathlib.Path(__file__).resolve().parent.parent / "LICENSE").read_text()   # a text that does not change between versions
QUESTIONS = [("short", "Write a Python function that merges two sorted lists, with a docstring and three examples.", 400),
             ("prose", "Explain in about 200 words why the sky is blue.", 350),
             ("reading", LICENCE + "\n\nList the conditions of section 4 in your own words.", 350),
             ("copy", "Return this text again with every line numbered:\n" + "\n".join(LICENCE.splitlines()[:60]), 900)]
now = {}
for name, q, n in QUESTIONS:
    body = {"model": a.model, "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
        text = r["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"{name}: no answer ({e})")
        sys.exit(2)
    now[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
    print(f"{name:8} {now[name]} {r.get('usage', {}).get('completion_tokens', 0):5} tokens {time.time() - t:6.1f} s")
if a.save:
    pathlib.Path(a.file).write_text(json.dumps(now, indent=1) + "\n")
    print("saved")
else:
    old = json.loads(pathlib.Path(a.file).read_text())
    bad = [k for k in now if now[k] != old.get(k)]
    print("all the same" if not bad else "different: " + ", ".join(bad))
    sys.exit(bool(bad))

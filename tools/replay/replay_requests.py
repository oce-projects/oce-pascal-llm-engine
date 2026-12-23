#!/usr/bin/env python3
"""replay_requests.py 1.0.0 - recorded chat requests sent again in their order, each with the same seed every time, to compare engines on
real work. Start the engine anew before each run: its kept conversations change the result. Prints numbers and hashes, no text.

replay_requests.py REQUESTS.ndjson.gz ENGINE.log URL [--first N] [--count N] [--limit TOKENS] [--seed N]
REQUESTS: a line {"event": "request", "body": {...}} a request, as the server's recorder writes them. URL: http://host:port
--seed: one seed for all (Q4E_PF_SEEDS can give it a way of reading of its own); without it request i gets 5000 + i"""
import argparse, gzip, hashlib, json, re, time, urllib.request

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("requests"), a.add_argument("log"), a.add_argument("url")
a.add_argument("--first", type=int, default=0), a.add_argument("--count", type=int, default=40)
a.add_argument("--limit", type=int, default=800), a.add_argument("--seed", type=int, default=0)
a = a.parse_args()
bodies = []
try:
    with gzip.open(a.requests, "rt") as f:
        for line in f:
            try: d = json.loads(line)
            except ValueError: continue
            if d.get("event") == "request" and "messages" in d.get("body", {}): bodies.append(d["body"])
except EOFError: pass   # still being written
n = prompt = kept = read = out = 0
read_ms = out_ms = 0.0
every, short, t0 = hashlib.sha256(), [], time.time()
for i, b in enumerate(bodies[a.first:a.first + a.count]):
    b = dict(b, stream=False, max_tokens=a.limit, seed=a.seed or 5000 + i)
    b.pop("stream_options", None)
    with open(a.log, "rb") as f: at = f.seek(0, 2)
    r = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(r, timeout=900))["choices"][0]["message"]
    h = hashlib.sha256(json.dumps([m.get("content"), m.get("reasoning_content"), [t.get("function") for t in m.get("tool_calls") or []]]).encode()).hexdigest()
    every.update(h.encode()), short.append(h[:6])
    with open(a.log, "rb") as f:
        f.seek(at)
        new = f.read().decode(errors="ignore")
    for x in re.finditer(r"prompt (\d+) = (\d+) reused \+ (\d+) read in ([\d.]+) ms .*?, (\d+) generated in ([\d.]+) ms", new):
        n += 1
        prompt += int(x[1]); kept += int(x[2]); read += int(x[3]); read_ms += float(x[4]); out += int(x[5]); out_ms += float(x[6])
print(f"{n} requests in {time.time() - t0:.1f} s | prompts {prompt} tokens, kept {kept}, read {read} in {read_ms / 1e3:.1f} s "
      f"({1e3 * read / max(read_ms, 1):.0f} tok/s) | written {out} in {out_ms / 1e3:.1f} s ({1e3 * out / max(out_ms, 1):.1f} tok/s) | "
      f"answers {every.hexdigest()[:12]}")
print(" ".join(short))

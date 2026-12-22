"""bench_speed.py 1.0.0 - the same requests to two OpenAI-compatible servers: speed, long reads, agent turns, JSON schema.
Usage: bench_speed.py URL OUT.json [--idle SLOTS_URL]   Speeds are measured by the client: first token, then the rest."""
import json, pathlib, sys, time, urllib.error, urllib.request
U, OUT = sys.argv[1].rstrip("/"), sys.argv[2]; SL = sys.argv[4] if len(sys.argv) > 4 else None
HERE = pathlib.Path(__file__).resolve().parent.parent / "engine-q4e/src"
code = "\n\n".join(p.read_text() for p in sorted(HERE.glob("q4e_*.cuh")))   # this repository's own sources are the long text
def idle():
    q = 0
    while SL and q < 3:
        q = 0 if json.loads(urllib.request.urlopen(SL, timeout=5).read())[0]["is_processing"] else q + 1; time.sleep(1)
def ask(msgs, n=700, think=False, temp=0, **kw):
    idle(); b = {"model": "x", "messages": msgs, "max_tokens": n, "temperature": temp, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}, **kw}
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; txt = th = ""; us = {}; tc = {}
    try:
        for l in urllib.request.urlopen(r, timeout=1500):
            if not l.startswith(b"data:") or b"[DONE]" in l: continue
            d = json.loads(l[5:]); us = d.get("usage") or us
            for c in d.get("choices") or []:
                x = c.get("delta") or {}
                if first is None and (x.get("content") or x.get("reasoning_content") or x.get("tool_calls")): first = time.perf_counter()
                txt += x.get("content") or ""; th += x.get("reasoning_content") or ""
                for t in x.get("tool_calls") or []:
                    a = tc.setdefault(t.get("index", 0), ["", ""]); f = t.get("function") or {}; a[0] += f.get("name") or ""; a[1] += f.get("arguments") or ""
    except urllib.error.HTTPError as e: return {"error": f"{e.code} {e.read()[:300]}"}
    t1 = time.perf_counter(); first = first or t1; g = us.get("completion_tokens") or 0; p = us.get("prompt_tokens") or 0
    return {"text": txt, "think": th, "tools": list(tc.values()), "prompt": p, "gen": g, "ttft": round(first - t0, 2), "write": round((g - 1) / max(t1 - first, 1e-6), 1) if g > 20 else None, "read": round(p / (first - t0), 1)}
class Saved(dict):
    def __setitem__(self, k, r):
        super().__setitem__(k, r); json.dump(self, open(OUT, "w"), ensure_ascii=False, indent=1)
        print(f"{k:24}", r.get("error") or f"prompt {r['prompt']:6} gen {r['gen']:5} first token {r['ttft']:7.2f} s  read {r['read']:7.1f} tok/s  write {r['write']} tok/s" + (f"  -> {r['text'][:30]!r}" if k.startswith("read") else "") + (f"  valid {r['valid']}" if "valid" in r else ""), flush=True)
res = Saved()
u = lambda s: [{"role": "user", "content": s}]
W = {"python": "Write a complete Python module with an LRU cache class with TTL, thread safety and unit tests.", "italian": "Scrivi un articolo di 600 parole sulla storia di Verona.", "javascript": "Write a complete vanilla JavaScript carousel component with keyboard support, with HTML and CSS."}
ask(u("Say hi."), 10)
for k, s in W.items():
    for temp in (0, 1.0):
        res[f"write {k} t{temp}"] = ask(u(s), 900, temp=temp)
res["write python think"] = ask(u(W["python"]), 1500, think=True, temp=1.0)
edit = (HERE / "q4e_top.cuh").read_text()
res["edit file"] = ask(u("Return the whole file again, with a comment line added above every function and nothing else changed.\n" + edit), 2600)
for n, ch in (("12k", 42000), ("40k", 140000), ("90k", 330000)):
    s = (code * 3)[:ch]; cut = len(s) // 3; s = s[:cut] + "\n# SECRET MARKER: the code word is ZANZIBAR-7741\n" + s[cut:]
    res[f"read {n}"] = ask(u(f"[{time.time()}] Read this code. What is the code word in the SECRET MARKER comment? Answer with the word only.\n" + s), 30)
m = u("You are a coding agent. I will send files one at a time. Reply with one sentence each time.\n" + code[:60000])
for i in range(5):
    r = ask(m, 80); res[f"agent turn {i + 1}"] = r; m += [{"role": "assistant", "content": r.get("text", "")}, {"role": "user", "content": code[60000 + i * 6000:66000 + i * 6000]}]
SCH = {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]}, "files": {"type": "array", "items": {"type": "object", "properties": {"path": {"type": "string"}, "reason": {"type": "string"}}, "required": ["path", "reason"], "additionalProperties": False}}, "steps": {"type": "integer"}}, "required": ["title", "priority", "files", "steps"], "additionalProperties": False}
okj = 0
for i in range(12):
    r = ask(u(f"Plan number {i}: write the plan of a bug fix in a web app, quoting the user's words \"it doesn't \\\"save\\\"\" and a Windows path like C:\\new\\temp. Give 3 files."), 900, temp=0.7, response_format={"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": SCH}})
    try:
        d = json.loads(r["text"]); good = set(d) == set(SCH["required"]) and d["priority"] in ("low", "medium", "high") and isinstance(d["steps"], int) and all(set(f) == {"path", "reason"} for f in d["files"])
    except Exception: good = False
    okj += good; res[f"json {i}"] = {**r, "valid": good}
print("json schema valid", okj, "of 12")

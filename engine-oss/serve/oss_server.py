#!/usr/bin/env python3
"""oss_server.py 0.1.1 - the OpenAI chat API of engine-oss (GPT-OSS): the official chat template, the harmony reply taken apart
(reasoning, text, tool calls), streaming. One conversation at a time; the others wait.

  oss_server.py --engine ENGINE --model MODEL.gguf --tok DIR [--ctx N] [--host H] [--port P] [--alias NAME]
      DIR: tokenizer.json and chat_template.jinja of openai/gpt-oss-20b or -120b (the same files)
  Settings: OSS_EFFORT (medium: low, medium, high), OSS_NO_THINK (what a request with thinking off gets: medium), OSS_LOOKUP (drafts a
  window from the conversation itself, 3; 0: none), OSS_TEMP (1.0) and OSS_TOP_P (1.0) for requests that name none

The HTTP side follows engine-m5n's m5n_server.py (JahadTK/Project-Neo, MIT)."""
import argparse
import ctypes
import datetime
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

P = argparse.ArgumentParser()
P.add_argument("--engine", required=True)
P.add_argument("--model", required=True)
P.add_argument("--tok", required=True)
P.add_argument("--ctx", type=int, default=131072)
P.add_argument("--host", default="127.0.0.1")
P.add_argument("--port", type=int, default=8080)
P.add_argument("--alias", default="gpt-oss")
A = P.parse_args()

EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
EFFORT = os.environ.get("OSS_EFFORT", "medium")
NO_THINK = os.environ.get("OSS_NO_THINK", "medium")
LOOKUP = int(os.environ.get("OSS_LOOKUP", "3"))
TEMP, TOP_P = float(os.environ.get("OSS_TEMP", "1.0")), float(os.environ.get("OSS_TOP_P", "1.0"))
KEEPALIVE_SECONDS, QUEUE_SECONDS = 15, 3600
ENGINE_SPARE = 8   # positions the engine's windows may want past the reply

# ------------------------------------------------------------------ tokens
TOK = Tokenizer.from_file(os.path.join(A.tok, "tokenizer.json"))
NEW = hasattr(TOK, "compile")   # tokenizers 1.0: an object of its own cuts the text, and how to treat special names is said at every call
TOK = TOK.compile() if NEW else TOK
WORDS_ADDED = TOK.added_tokens if NEW else TOK.get_added_tokens_decoder()
SPECIAL = {t.content: i for i, t in WORDS_ADDED.items() if t.special}
RETURN, CONSTRAIN, CHANNEL, START, END, MESSAGE, CALL = (
    SPECIAL[f"<|{x}|>"] for x in ("return", "constrain", "channel", "start", "end", "message", "call"))
SPLIT = re.compile("(" + "|".join(re.escape(s) for s in sorted(SPECIAL, key=len, reverse=True)) + ")")
MARK = ""   # put inside a special token's name that a message's own text holds: there it is only text


def cut(text, names=False):   # names: a special token's name becomes that token; without it, it is only text
    if NEW:
        return TOK.encode(text, add_special_tokens=False, encode_special_tokens=not names).ids
    TOK.encode_special_tokens = not names
    return TOK.encode(text, add_special_tokens=False).ids


def ids_of(text):
    out = []
    for p in SPLIT.split(text):
        if p in SPECIAL:
            out.append(SPECIAL[p])
        elif p:
            out += cut(p.replace(MARK, ""))
    return out


_bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_cs, _n = _bs[:], 0
for _b in range(256):
    if _b not in _bs:
        _bs.append(_b)
        _cs.append(256 + _n)
        _n += 1
BYTEDEC = {chr(c): b for b, c in zip(_bs, _cs)}


def token_bytes(i):
    t = TOK.id_to_token(i)
    if t is None:
        return b""
    if t in SPECIAL:
        return t.encode()
    return bytes(BYTEDEC[c] for c in t)


# ------------------------------------------------------------------ the prompt
def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
_env.globals["raise_exception"] = _raise
_env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
TEMPLATE = open(os.path.join(A.tok, "chat_template.jinja"), encoding="utf-8").read()
TMPL = _env.from_string(TEMPLATE)


def text_of(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return SPLIT.sub(lambda m: m.group(0)[:2] + MARK + m.group(0)[2:], c)
    if not isinstance(c, list):
        raise ValueError("a message's content must be text")
    parts = []
    for p in c:
        if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
            parts.append(text_of(p.get("text")))
        else:
            raise ValueError("this model reads text only")
    return "\n".join(parts)


def clean(messages):
    """the messages as the template wants them: one system text, one tool call a message (each with its own answers after it)"""
    head, out, answers = [], [], {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            answers.setdefault(m["tool_call_id"], []).append(m)
    placed = set()
    for m in messages:
        r = m.get("role")
        if r in ("system", "developer"):
            if out:
                out.append({"role": "user", "content": text_of(m.get("content"))})
            else:
                head.append(text_of(m.get("content")))
        elif r == "user":
            out.append({"role": "user", "content": text_of(m.get("content"))})
        elif r == "tool":
            if id(m) not in placed:
                out.append({"role": "tool", "content": text_of(m.get("content"))})
        elif r == "assistant":
            think = text_of(m.get("reasoning_content") or m.get("reasoning") or m.get("thinking"))
            said = text_of(m.get("content"))
            calls = m.get("tool_calls") or []
            for i, c in enumerate(calls):
                f = c.get("function") or c
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        pass
                x = {"role": "assistant", "tool_calls": [{"function": {"name": f.get("name"), "arguments": a if a is not None else {}}}]}
                if i == 0 and (think or said):
                    x["thinking"] = think or said
                out.append(x)
                for t in answers.get(c.get("id"), []):
                    placed.add(id(t))
                    out.append({"role": "tool", "content": text_of(t.get("content"))})
            if not calls:
                out.append({"role": "assistant", "content": said})
        else:
            raise ValueError(f"unknown role {r!r}")
    return "\n\n".join(h for h in head if h), out


def effort_of(body):
    kw = body.get("chat_template_kwargs") or {}
    e = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort") or kw.get("reasoning_effort")
    if e in EFFORTS:
        return EFFORTS[e]
    return NO_THINK if e in ("none", "off") or kw.get("enable_thinking") is False or body.get("think") is False else EFFORT


def response_format(body):
    """harmony's way to ask for a JSON shape: a section at the developer message's end"""
    f = body.get("response_format") or {}
    if f.get("type") == "json_schema":
        s = f.get("json_schema") or {}
        return "# Response Formats\n\n## " + (s.get("name") or "reply") + "\n\n" + json.dumps(s.get("schema") or {}, ensure_ascii=False, separators=(",", ":"))
    if f.get("type") == "json_object":
        return "# Response Formats\n\nThe final channel holds one JSON object and nothing else."
    return ""


def render(body):
    tools = [t for t in body.get("tools") or [] if t.get("type", "function") == "function"] if body.get("tool_choice") != "none" else []
    head, msgs = clean(body.get("messages") or [])
    head = "\n\n".join(x for x in (head, response_format(body)) if x)
    kw = {k: v for k, v in (body.get("chat_template_kwargs") or {}).items() if k in ("model_identity", "builtin_tools")}
    return TMPL.render(messages=([{"role": "developer", "content": head}] if head else []) + msgs or [{"role": "user", "content": ""}],
                       tools=tools or None, reasoning_effort=effort_of(body), add_generation_prompt=True, **kw)


# ------------------------------------------------------------------ the reply: harmony's messages
class Parts:
    """tokens in, ("r", text) reasoning, ("c", text) the answer, ("tool", {name, arguments}) out"""

    def __init__(self):
        self.head, self.body, self.kind = b"", None, None   # the prompt ends in <|start|>assistant: the reply starts inside a header
        self.name, self.args = "", b""
        self.held = b""

    def _text(self, b, out, last=False):
        """whole UTF-8 characters only"""
        self.held += b
        try:
            s, self.held = self.held.decode("utf-8"), b""
        except UnicodeDecodeError as ex:
            if ex.end == len(self.held) and len(self.held) - ex.start < 4 and not last:
                s, self.held = self.held[:ex.start].decode("utf-8"), self.held[ex.start:]
            else:
                s, self.held = self.held.decode("utf-8", "replace"), b""
        if s:
            out.append((self.kind, s))

    def _open(self):
        h = self.head.decode("utf-8", "replace")
        to = re.search(r"to=([\w.\-:/]+)", h)
        ch = re.search(r"<\|channel\|>\s*(\w+)", h)
        self.name = to.group(1).removeprefix("functions.") if to and to.group(1) != "assistant" else ""
        self.kind = "tool" if self.name else "r" if ch and ch.group(1) == "analysis" else "c"
        self.body, self.args = True, b""

    def _close(self, out, whole=True):
        if self.kind == "tool":
            if whole:
                a = self.args.decode("utf-8", "replace").strip()
                out.append(("tool", {"name": self.name, "arguments": a or "{}"}))
        elif self.body:
            self._text(b"", out, last=True)
        self.head, self.body, self.kind, self.args = b"", None, None, b""

    def feed(self, tok):
        out = []
        if tok == MESSAGE and self.body is None:
            self._open()
        elif tok in (END, RETURN, CALL):
            if self.body:
                self._close(out)
        elif tok == START:
            if self.body:
                self._close(out)
            self.head = b""
        elif self.body is None:
            self.head += token_bytes(tok)
        elif self.kind == "tool":
            self.args += token_bytes(tok)
        else:
            self._text(token_bytes(tok), out)
        return out

    def finish(self, whole):
        out = []
        if self.body:
            self._close(out, whole)
        return out


# ------------------------------------------------------------------ the engine
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "ctx": A.ctx, "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()


def log(s):
    print("oss_server: " + s, file=sys.stderr, flush=True)


def _pdeath():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)] + (["--lookup", str(LOOKUP)] if LOOKUP > 0 else [])
        log("starting " + " ".join(cmd))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                n = s.split()
                if len(n) > 1 and n[1].isdigit():
                    STATE["ctx"] = min(STATE["ctx"], int(n[1]))
                STATE["ready"] = True
                log(f"the engine is ready ({s}; {STATE['info']})")
            else:
                self.q.put(s)
        rc = self.p.wait()
        log(f"the engine ended (exit {rc}); the server ends too")
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body):
    kv = []
    for key, name, conv in (("temperature", "temperature", float), ("top_p", "top_p", float), ("top_k", "top_k", int), ("min_p", "min_p", float),
                            ("repeat_penalty", "penalty_repeat", float), ("frequency_penalty", "penalty_freq", float),
                            ("presence_penalty", "penalty_present", float), ("repeat_last_n", "penalty_last_n", int), ("seed", "seed", int)):
        v = body.get(key)
        if v is None and key in ("temperature", "top_p"):
            v = TEMP if key == "temperature" else TOP_P
        if v is not None:
            kv.append(f"{name}={conv(v)}")
    b = body.get("logit_bias")
    if b:
        kv.append("logit_bias=" + ",".join(f"{int(k)}:{float(v)}" for k, v in sorted(b.items(), key=lambda x: int(x[0]))))
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}"


# ------------------------------------------------------------------ HTTP
class Left(Exception):
    pass


class Stream:
    def __init__(self, handler, cid, created):
        self.h, self.calls, self.last = handler, 0, time.monotonic()
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Connection", "close")):
                h.send_header(k, v)
            h.end_headers()
        except OSError as ex:
            raise Left from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise Left from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            return self.event({"reasoning_content" if kind == "r" else "content": val})
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": val}]})
        self.calls += 1


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except OSError:
            self.close_connection = True

    def _error(self, code, msg, kind="invalid_request_error"):
        self._send(code, {"error": {"message": msg, "type": kind, "code": code}})

    def _gone(self, streaming):
        p = select.poll()
        p.register(self.connection, 0 if streaming else select.POLLIN)
        for _, ev in p.poll(0):
            if ev & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if ev & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def do_GET(self):
        path, s = self.path.split("?")[0], STATE
        if path == "/health":
            return self._send(200, {"status": "ok"}) if s["ready"] else self._send(503, {"status": "loading"})
        if path == "/slots":
            return self._send(200, [{"id": 0, "id_task": s["requests"], "n_ctx": s["ctx"], "is_processing": s["busy"], "n_prompt_tokens": s["n_total"],
                                     "n_prompt_tokens_processed": s["n_done"], "n_prompt_tokens_cache": s["n_cache"],
                                     "next_token": [{"n_decoded": s["n_decoded"], "has_next_token": s["busy"]}]}])
        if path == "/metrics":
            m = [("requests_processing", "gauge", int(s["busy"])), ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]),
                 ("prompt_seconds_total", "counter", round(TOTALS["prompt_seconds"], 6)), ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"]), ("tokens_predicted_seconds_total", "counter", round(TOTALS["predicted_seconds"], 6))]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "openai", "meta": {"n_ctx": s["ctx"]}}]})
        self._error(404, "not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/tokenize":
                return self._send(200, {"tokens": ids_of(body.get("content") or "")})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body).replace(MARK, "")})
        except (ValueError, TypeError, jinja2.exceptions.TemplateError) as ex:
            return self._error(400, str(ex))
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        self._error(404, "not found")

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._error(503, "loading the model", "unavailable_error")
        try:
            ids = ids_of(render(body))
            room = STATE["ctx"] - len(ids) - 1 - ENGINE_SPARE
            if room < 1:
                return self._error(400, f"the prompt has {len(ids)} tokens, the context {STATE['ctx']}", "exceed_context_size_error")
            mx = max(1, min(int(body.get("max_tokens") or body.get("max_completion_tokens") or room), room))
            line = gen_line(ids, mx, body)
        except (ValueError, TypeError, KeyError, AttributeError, jinja2.exceptions.TemplateError) as ex:
            return self._error(400, str(ex))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        st = Stream(self, cid, int(t0)) if body.get("stream") else None
        mine = stopped = False
        done = None

        def stop():
            nonlocal stopped
            if not stopped:
                ENGINE.send("STOP")
                stopped = True

        def alive():
            if self._gone(st is not None):
                raise Left
            if st:
                st.keepalive()

        try:
            if st:
                st.start()
            limit = time.monotonic() + QUEUE_SECONDS
            while not (mine := LOCK.acquire(timeout=1)):
                if time.monotonic() > limit:
                    raise TimeoutError("the engine stayed busy")
                alive()
            STATE.update(busy=True, n_total=len(ids), n_cache=0, n_done=0, n_decoded=0)
            STATE["requests"] += 1
            ENGINE.send(line)
            pp, got = Parts(), {"r": [], "c": [], "tool": []}

            def emit(parts):
                for kind, val in parts:
                    got[kind].append(val)
                    if st and not stopped:
                        try:
                            st.part(kind, val)
                        except Left:
                            stop()

            while done is None:
                s = ENGINE.line(1.0)
                if s is None or s.startswith("PP "):
                    if s:
                        STATE["n_done"] = int(s.split()[1]) - STATE["n_cache"]
                    if not stopped:
                        try:
                            alive()
                        except Left:
                            stop()
                elif s.startswith("T "):
                    STATE["n_decoded"] += 1
                    emit(pp.feed(int(s[2:])))
                elif s.startswith("RESUME "):
                    STATE["n_cache"] = int(s.split()[1])
                elif s.startswith("DONE "):
                    done = s.split()
                elif s.startswith("ERR "):
                    done = []
                    raise RuntimeError("engine: " + s[4:])
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts accepted> <offered> <reused>
            n, pms, dms, fin, acc, off, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[6]), int(done[7]), int(done[8])
            emit(pp.finish(fin == "stop"))
            if stopped:
                raise Left
            read = len(ids) - reused
            finish = "tool_calls" if got["tool"] else "length" if fin == "length" else "stop"
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": pms, "prompt_per_second": read / max(pms / 1e3, 1e-9), "predicted_n": n,
                       "predicted_ms": dms, "predicted_per_second": n / max(dms / 1e3, 1e-9), "draft_n": off, "draft_n_accepted": acc}
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n, "prompt_tokens_details": {"cached_tokens": reused}}
            for k, v in (("prompt_tokens", read), ("prompt_seconds", pms / 1e3), ("cached_tokens", reused), ("predicted", n), ("predicted_seconds", dms / 1e3)):
                TOTALS[k] += v
            log(f"prompt {len(ids)} tokens ({reused} kept, {read} read in {pms / 1e3:.2f} s), {n} written in {dms / 1e3:.2f} s "
                f"({timings['predicted_per_second']:.1f} tok/s, drafts {acc} of {off}), {len(got['tool'])} tool calls, {fin}")
            if st:
                st.event({}, finish, usage=usage, timings=timings)
                return st.write(b"data: [DONE]\n\n")
            msg = {"role": "assistant", "content": "".join(got["c"]).strip() or (None if got["tool"] else ""), "reasoning_content": "".join(got["r"]).strip()}
            if got["tool"]:
                msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in got["tool"]]
            self._send(200, {"id": cid, "object": "chat.completion", "created": int(t0), "model": A.alias, "usage": usage, "timings": timings,
                             "choices": [{"index": 0, "finish_reason": finish, "message": msg}]})
        except Left:
            self.close_connection = True
            log("the client left")
            if mine and done is None:   # the engine's answer to the STOP, so the next request starts clean
                stop()
                end = time.monotonic() + 600
                while time.monotonic() < end:
                    s = ENGINE.line(1.0)
                    if s and s.startswith(("DONE ", "ERR ")):
                        break
        except Exception as ex:   # noqa: BLE001 - told to the client, the server goes on
            log(f"failed: {ex}")
            if st:
                try:
                    st.data({"error": {"message": str(ex)}})
                except Left:
                    pass
            else:
                self._error(500, str(ex), "server_error")
        finally:
            if mine:
                STATE.update(busy=False)
                LOCK.release()


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ENGINE = Engine()
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    log(f"{A.alias} on {A.host}:{A.port}")
    srv.serve_forever()

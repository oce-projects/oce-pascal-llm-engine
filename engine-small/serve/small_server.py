#!/usr/bin/env python3
"""small_server.py 0.8.0 - the OpenAI chat API of engine-small, for several conversations at a time: the model's own chat template, the reply taken apart
(reasoning, text, tool calls), streaming, replies held to a JSON Schema, pictures.

  small_server.py --engine ENGINE --model MODEL.gguf --tok DIR [--ctx N] [--slots K] [--pool TOKENS] [--words FILE] [--eyes MMPROJ.gguf [--sight TOKENS]] [--host H] [--port P] [--alias NAME]
      DIR: tokenizer.json and chat_template.jinja of the model, from its page on Hugging Face. The template says which family it is: Ling-3.0-tiny,
      the small models of Qwen3.5 (Qwen3.5-2B and 4B, FrogNano-4B), MiniCPM5-15B-A2.5B, Nemotron-Labs-Dory2.0-4B, or Nanbeige4.3-3B
      --words: the words the draft layer may say (Qwen3.5 family; engine/data/draft_vocab_sl.bin when it is there; "" for none)
      --eyes: the part that sees pictures (Qwen3.5 family, its mmproj file): an image_url with data:image/...;base64,... in a message. --sight: the tokens of the largest one
      (2048, as 1920 x 1088 points; larger ones are made smaller). Needs Pillow
  small_server.py --check --tok DIR      no card needed: are the tokens of a rendered conversation those of the tokenizer, and do a message's own words stay words?
  Settings: SM_THINK (1: a request that does not say gets reasoning, if its reply may have 256 tokens; 0: it does not), SM_TEMP, SM_TOP_P, SM_TOP_K (the advice of the model's authors),
  SM_THINK_BUDGET (65536: the tokens of reasoning after which it is asked to answer; 0: no end; a request's own: thinking_budget or reasoning.max_tokens),
  SM_LOOPS (auto: a request that does not say gets 4 loops for hard work and 2 for easy work; 1 to 4: always so many; a request's own: loops. Dory 2.0 only),
  SM_TELL_SCHEMA (0; 1: a JSON Schema is also added to the question)

The HTTP side is engine-oss's oss_server.py, after engine-m5n's m5n_server.py (JahadTK/Project-Neo, MIT)."""
import argparse
import base64
import collections
import ctypes
import hashlib
import io
import json
import math
import os
import queue
import random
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
from tokenizers import Tokenizer, pre_tokenizers

from shape import Shape, text_of as whole_text

P = argparse.ArgumentParser()
P.add_argument("--engine", required="--check" not in sys.argv)
P.add_argument("--model", required="--check" not in sys.argv, default="")
P.add_argument("--tok", required=True)
P.add_argument("--ctx", type=int, default=131072)
P.add_argument("--slots", type=int, default=6)
P.add_argument("--pool", type=int, default=0)
P.add_argument("--words", default=None)
P.add_argument("--eyes", default="")
P.add_argument("--sight", type=int, default=2048)
P.add_argument("--host", default="127.0.0.1")
P.add_argument("--port", type=int, default=8080)
P.add_argument("--alias", default="")
P.add_argument("--check", action="store_true")
A = P.parse_args()
TEMPLATE = open(os.path.join(A.tok, "chat_template.jinja"), encoding="utf-8").read()
MINI = '<function name=' in TEMPLATE             # MiniCPM5: <function name="f"><param name="k">value</param></function>
QWEN = "<|im_start|>" in TEMPLATE and not MINI   # and Nemotron and Nanbeige, which write their calls the same way
NEMO = QWEN and "truncate_history_thinking" in TEMPLATE
A.alias = A.alias or re.sub(r"-Q\d.*$|\.gguf$", "", os.path.basename(A.model)).lower()
ENV = lambda k, d: os.environ.get("SM_" + k, d)
THINK, TELL = ENV("THINK", "1") == "1", ENV("TELL_SCHEMA", "0") == "1"


def taste(think):   # how words are drawn when a request does not say: the advice of the models' authors, which for Qwen3.5 depends on reasoning
    t, p, k = ("1.0", "0.95", "0") if NEMO else ("0.6", "0.95", "20") if QWEN and think else ("0.7", "0.8", "20") if QWEN else ("1.0", "0.95", "0" if MINI else "20")
    return {"temperature": float(ENV("TEMP", t)), "top_p": float(ENV("TOP_P", p)), "top_k": int(ENV("TOP_K", k))}


KEEPALIVE_SECONDS = 15
BUDGET = int(ENV("THINK_BUDGET", "65536"))
LOOPS = ENV("LOOPS", "auto")
ENOUGH = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now." + (
    "\n</think>\n\n" if (QWEN or MINI) and not NEMO else "</think>")   # the words Qwen trained its models to end their reasoning with

# ------------------------------------------------------------------ tokens
TOK = Tokenizer.from_file(os.path.join(A.tok, "tokenizer.json"))
PIECES = TOK.token_to_id("<0x0A>") is not None   # SentencePiece's kind (Nanbeige): a space is a "▁", a byte without a token of its own is <0xHH>
if PIECES:   # no space put before a text: what ids_of cuts is never the start of one
    TOK.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False)
NEW = hasattr(TOK, "compile")   # tokenizers 1.0: an object of its own cuts the text, and how to treat special names is said at every call
TOK = TOK.compile() if NEW else TOK
WORDS_ADDED = TOK.added_tokens if NEW else TOK.get_added_tokens_decoder()
ADDED = {t.content: i for i, t in WORDS_ADDED.items()}
SPECIAL = {t.content: i for i, t in WORDS_ADDED.items() if t.special}
END, EOT, CALL, CALL_END, THINK_ON, THINK_OFF = (ADDED[x] for x in (("<|im_end|>", "</s>", "<function", "</function>") if MINI else
    ("<|im_end|>" if QWEN else "<|role_end|>", "</s>" if NEMO else "<|endoftext|>", "<tool_call>", "</tool_call>")) + ("<think>", "</think>"))
NAMES = {i: t for t, i in ADDED.items()}
SPLIT = re.compile("(" + "|".join(re.escape(s) for s in sorted(SPECIAL, key=len, reverse=True)) + ")")
# the tokens of their own, special or not: a tokenizer told to leave the special ones alone may also cut the others (MiniCPM5's </think>, which holds /think)
WHOLE = re.compile("(" + "|".join(re.escape(s) for s in sorted(ADDED, key=len, reverse=True)) + ")")
MARK = "\ue000"   # put inside a special token's name that a message's own text holds: there it is only text


def cut(text, names=False):   # names: a special token's name becomes that token; without it, it is only text
    if NEW:
        return TOK.encode(text, add_special_tokens=False, encode_special_tokens=not names).ids
    TOK.encode_special_tokens = not names
    return TOK.encode(text, add_special_tokens=False).ids


def ids_of(text):
    out = []
    for p in WHOLE.split(text):
        if p in ADDED:
            out.append(ADDED[p])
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
    if i < 0:   # a picture's
        return b"<|image_pad|>"
    if i in NAMES:
        return NAMES[i].encode()
    t = TOK.id_to_token(i)
    if PIECES and t is not None:
        return bytes([int(t[3:5], 16)]) if re.fullmatch(r"<0x[0-9A-F]{2}>", t) else t.replace("▁", " ").encode()
    return b"" if t is None else bytes(BYTEDEC[c] for c in t)


ONE = [i for i in (TOK.token_to_id(c) for c in '{}[]",:0123456789-.truefalsn' + "abcdefghijklmnopqrstuvwxyz_") if i is not None] + cut(" \n")

# ------------------------------------------------------------------ the prompt
_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _no(why):
    raise ValueError(why)


_env.globals["raise_exception"] = _no
TMPL = _env.from_string(TEMPLATE)
ASSISTANT = "<|im_start|>assistant\n" if QWEN or MINI else "<role>ASSISTANT</role>"


Shot = collections.namedtuple("Shot", "id rows cols rgb")   # a picture as the engine wants it: its number, its size in tokens, its points
SHOTS, SHOTS_LOCK = collections.OrderedDict(), threading.Lock()   # the last ones, by what they came from: every turn of a conversation brings them again


def shot_of(url):
    """a picture: its size made a multiple of 32 points, as the model's authors do it (the nearest, and smaller when it is too large)"""
    if not A.eyes:
        raise ValueError("this model reads text only")
    if not isinstance(url, str) or not re.match(r"data:image/[\w.+-]+;base64,", url):
        raise ValueError("a picture comes inside the request: data:image/png;base64,...")
    key = hashlib.blake2b(url.encode(), digest_size=16).digest()
    with SHOTS_LOCK:
        if key in SHOTS:
            SHOTS.move_to_end(key)
            return SHOTS[key]
    from PIL import Image, ImageOps
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        im = im.convert("RGB")
    except Exception as ex:   # noqa: BLE001 - whatever is wrong with it, it is the request's
        raise ValueError(f"a picture that cannot be read: {ex}") from ex
    w, h = im.size
    if max(w, h) > 200 * min(w, h):
        raise ValueError(f"a picture of {w} x {h} points is too narrow")
    W, H_ = (max(32, round(x / 32) * 32) for x in (w, h))
    most, least = A.sight * 1024, 8192
    if W * H_ > most:
        k = math.sqrt(w * h / most)
        W, H_ = (max(32, math.floor(x / k / 32) * 32) for x in (w, h))
    elif W * H_ < least:
        k = math.sqrt(least / (w * h))
        W, H_ = (math.ceil(x * k / 32) * 32 for x in (w, h))
    rgb = im.resize((W, H_), Image.BICUBIC).tobytes() if (W, H_) != (w, h) else im.tobytes()
    n = int.from_bytes(hashlib.blake2b(rgb, digest_size=4, key=f"{W}x{H_}".encode()).digest(), "big")
    shot = Shot(-1 - (n & 0x7FFFFFF0), H_ // 32, W // 32, rgb)
    with SHOTS_LOCK:
        SHOTS[key] = shot
        while len(SHOTS) > 32:
            SHOTS.popitem(last=False)
    return shot


def text_of(c, shots=None):
    """a message's words; its pictures go into shots, and where each one was the template's own three tokens stay"""
    if c is None:
        return ""
    if isinstance(c, str):
        return SPLIT.sub(lambda m: m.group(0)[:2] + MARK + m.group(0)[2:], c)
    if not isinstance(c, list):
        raise ValueError("a message's content must be text")
    out, words = "", False
    for p in c:
        kind = p.get("type") if isinstance(p, dict) else None
        if kind in ("text", "input_text", "output_text"):
            out, words = out + ("\n" if words else "") + text_of(p.get("text")), True
        elif kind in ("image_url", "input_image", "image") and shots is not None:
            u = p.get("image_url") or p.get("image")
            shots.append(shot_of(u.get("url") if isinstance(u, dict) else u))
            out, words = out + "<|vision_start|><|image_pad|><|vision_end|>", False
        else:
            raise ValueError("this model reads text" + (" and pictures, and pictures not in a system message" if A.eyes else " only"))
    return out


def with_shots(ids, shots):
    """every picture's one token becomes as many as it has, which are its number"""
    if not shots:
        return ids
    pad, left, out = ADDED["<|image_pad|>"], iter(shots), []
    for i in ids:
        if i == pad:
            z = next(left)
            out += [z.id] * (z.rows * z.cols)
        else:
            out.append(i)
    return out


def clean(messages, shots=None):
    """the messages as the template wants them: one system text first, tool calls' arguments as objects; the pictures go into shots, in their order"""
    head, out = [], []
    for m in messages:
        r = m.get("role")
        said = text_of(m.get("content"), shots if r in ("user", "tool") else None)
        if r in ("system", "developer"):
            if out:
                out.append({"role": "user" if QWEN else "system", "content": said})   # Qwen's template has one system text only, at the start
            else:
                head.append(said)
        elif r in ("user", "tool"):
            out.append({"role": r, "content": said})
        elif r == "assistant":
            x = {"role": "assistant", "content": said, "reasoning_content": text_of(m.get("reasoning_content") or m.get("reasoning"))}
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or c
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a or "{}")
                    except ValueError:
                        a = {"arguments": a}
                calls.append({"name": f.get("name"), "arguments": {k: text_of(v) if isinstance(v, str) else v for k, v in (a if isinstance(a, dict) else {}).items()}})
            if calls:
                x["tool_calls"] = calls
            out.append(x)
        else:
            raise ValueError(f"unknown role {r!r}")
    return ([{"role": "system", "content": "\n\n".join(h for h in head if h)}] if any(head) else []) + out


def thinks(body):
    kw = body.get("chat_template_kwargs") or {}
    if kw.get("enable_thinking") is not None:
        return bool(kw["enable_thinking"])
    e = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")
    if e is not None:
        return e not in ("none", "off", "minimal")
    return THINK and int(body.get("max_tokens") or body.get("max_completion_tokens") or 256) >= 256   # a shorter reply has no room for it


def budget(body, mx):
    """how many tokens of a reply of mx it may reason for, so that some are left for the answer; 0: as many as it likes"""
    kw, r = body.get("chat_template_kwargs") or {}, body.get("reasoning") or {}
    for x in (body.get("thinking_budget"), kw.get("thinking_budget"), r.get("max_tokens")):
        if x is not None:
            break
    b = BUDGET if x is None else max(0, int(x))
    return min(b, mx - max(128, min(4096, mx // 4))) if b and mx >= 256 else b


def loops_of(body, think, tools):
    """Dory 2.0: how many times the middle of the model is gone through. A request says it (loops, or as vLLM wants it: vllm_xargs.num_loops), or how hard it is
    (reasoning_effort), or the work itself does: tools in hand, or a model that reasons, is hard work"""
    most = STATE.get("loops") or 1
    kw, x = body.get("chat_template_kwargs") or {}, body.get("vllm_xargs") or {}
    for n in (body.get("loops"), body.get("num_loops"), kw.get("num_loops"), x.get("num_loops")):
        if n is not None:
            return max(1, min(most, int(n)))
    if LOOPS != "auto":
        return max(1, min(most, int(LOOPS)))
    e = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")
    return min(most, {"none": 1, "off": 1, "minimal": 1, "low": 2, "medium": 3}.get(e, 4) if e else 4 if tools else 2)


def schema_of(body):
    f = body.get("response_format") or {}
    if f.get("type") == "json_schema":
        return (f.get("json_schema") or {}).get("schema") or {"type": "object"}
    return {"type": "object"} if f.get("type") == "json_object" else None


def prompt(body):
    """the tokens; the places worth keeping (the end of the system text, which other chats may share; the end of the conversation before the reply
    begins, which the next turn goes on from); whether it thinks; the text the reply is already begun with; the tools; the schema; the pictures"""
    choice = body.get("tool_choice")
    tools = [t for t in body.get("tools") or [] if t.get("type", "function") == "function"] if choice != "none" else []
    shots = []
    msgs, th, sch = clean(body.get("messages") or [], shots) or [{"role": "user", "content": ""}], thinks(body), schema_of(body)
    if sch is not None and TELL:   # the model reads the schema too, where the last question ends; else only its words are held to it, as in llama.cpp
        say = "\n\nReply with one JSON value of this JSON Schema and nothing else:\n" + json.dumps(sch, ensure_ascii=False, separators=(",", ":"))
        for m in reversed(msgs):
            if m["role"] == "user":
                m["content"] += say
                break
    forced = ""
    if tools and (choice == "required" or isinstance(choice, dict)):
        name = (choice.get("function") or {}).get("name", "") if isinstance(choice, dict) else ""
        forced, th = '<function name="' + (name + '">' if name else "") if MINI else "<tool_call>" + ("\n<function=" + (name + ">\n" if name else "") if QWEN else name), False
    text = TMPL.render(bos_token="<s>", messages=msgs, tools=tools or None, enable_thinking=th, add_generation_prompt=True) + forced
    cut = text.rindex(ASSISTANT)
    a, b = with_shots(ids_of(text[:cut]), shots), ids_of(text[cut:])
    marks = {a.index(END) + 1, len(a)} if END in a else {len(a)}
    return a + b, sorted(m for m in marks if 0 < m < len(a) + len(b)), th, forced, tools, sch, shots


# ------------------------------------------------------------------ the reply
class Parts:
    """tokens in, ("r", text) reasoning, ("c", text) the answer, ("tool", {name, arguments}) out"""

    def __init__(self, think, forced, tools):
        self.kind, self.held, self.call, self.started = "r" if think else "c", b"", None, False
        self.types = {(t.get("function") or {}).get("name"): ((t["function"].get("parameters") or {}).get("properties") or {}) for t in tools}
        if forced:
            self.call = forced.removeprefix("<function" if MINI else "<tool_call>").encode()

    def _text(self, b, out, last=False):   # whole UTF-8 characters only; no empty lines before the first word
        self.held += b
        try:
            s, self.held = self.held.decode("utf-8"), b""
        except UnicodeDecodeError as ex:
            if ex.end == len(self.held) and len(self.held) - ex.start < 4 and not last:
                s, self.held = self.held[:ex.start].decode("utf-8"), self.held[ex.start:]
            else:
                s, self.held = self.held.decode("utf-8", "replace"), b""
        if not self.started:
            s = s.lstrip("\n")
        if s:
            self.started = True
            out.append((self.kind, s))

    def _value(self, name, key, v):
        """an argument's text as the tool's schema wants it: words stay words, the rest is read as JSON"""
        s = self.types.get(name, {}).get(key)
        t = s.get("type") if isinstance(s, dict) else None
        if t == "string" or isinstance(t, list) and "string" in t and v != "null":
            return v
        try:
            return json.loads({"True": "true", "False": "false", "None": "null"}.get(v.strip(), v))
        except ValueError:
            return v

    def _call(self, out):
        s = self.call.decode("utf-8", "replace")
        self.call = None
        args = {}
        if MINI:   # name="f"><param name="k">value</param> ..., a value with < & or more lines in <![CDATA[ ]]>
            m = re.match(r"\s*name=\"([^\">\n]*)\"?\s*>?(.*)", s, re.S)
            name, rest = (m.group(1), m.group(2)) if m else ("", "")
            for k, d, v in re.findall(r"<param\s+name=\"([^\">\n]*)\"\s*>(?:\s*<!\[CDATA\[(.*?)(?:\]\]>\s*(?:</param>|(?=<param\s)|$)|$)|(.*?)(?:</param>|(?=<param\s)|$))", rest, re.S):
                args[k.strip()] = self._value(name, k.strip(), d or v)
        elif QWEN:   # <function=name> <parameter=key> value </parameter> ... </function>
            m = re.search(r"<function=([^>\n]*)>?(.*)", s, re.S)
            name, rest = (m.group(1).strip(), m.group(2)) if m else ("", "")
            for k, v in re.findall(r"<parameter=([^>\n]*)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", rest, re.S):
                args[k.strip()] = self._value(name, k.strip(), v.removeprefix("\n").removesuffix("\n"))
            if not m and "{" in s:   # a call written as JSON
                try:
                    x = json.loads(s)
                    name, args = x.get("name") or "", x.get("arguments") or {}
                except (ValueError, AttributeError):
                    pass
        else:      # name <arg_key> key </arg_key> <arg_value> value </arg_value> ...
            name, _, rest = s.partition("<arg_key>")
            name = name.strip()
            for m in re.finditer(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", "<arg_key>" + rest, re.S):
                args[m.group(1).strip()] = self._value(name, m.group(1).strip(), m.group(2))
            if not rest and "{" in name:
                name, _, a = name.partition("{")
                try:
                    args = json.loads("{" + a)
                except ValueError:
                    pass
        if name.strip():
            out.append(("tool", {"name": name.strip(), "arguments": json.dumps(args, ensure_ascii=False)}))

    def _turn(self, kind, out):
        self._text(b"", out, last=True)
        self.kind, self.started = kind, False

    def feed(self, tok):
        out = []
        if self.call is not None:
            if tok == CALL_END and not (MINI and self.call.count(b"<![CDATA[") > self.call.count(b"]]>")):   # inside CDATA it is only text
                self._call(out)
            else:
                self.call += token_bytes(tok)
        elif tok == THINK_OFF:
            self._turn("c", out)
        elif tok == THINK_ON:
            self._turn("r", out)
        elif tok == CALL and (self.kind == "c" or self.types):   # a call written before the reasoning is closed ends it: small models often forget to
            self._turn("c", out)
            self.call = b""
        else:
            self._text(token_bytes(tok), out)
        return out

    def finish(self, whole):
        out = []
        if self.call is not None:
            if whole:
                self._call(out)
        else:
            self._text(b"", out, last=True)
        return out


class Guide:
    """chooses the tokens of a reply that must be JSON of a schema: the sampler's word if it fits, else the best that does"""

    def __init__(self, schema, think, temp, top_p, top_k, seed):
        self.shape, self.free, self.b, self.r = Shape(schema), think, b"", random.Random(seed)
        self.temp, self.top_p, self.top_k = temp, top_p, top_k or 64

    def _fits(self, tok):
        t = whole_text(self.b + token_bytes(tok)) if tok not in NAMES else None
        return bool(t) and self.shape.state(t) > 0

    def _draw(self, c):
        if self.temp <= 0:
            return c[0][0]
        c = c[:self.top_k]
        w = [math.exp(v - c[0][1]) for _, v in c]
        z, s, n = sum(w), 0.0, 0
        while n < len(c):
            s += w[n] / z
            n += 1
            if s >= self.top_p:
                break
        return self.r.choices([t for t, _ in c[:n]], [math.exp((v - c[0][1]) / self.temp) for _, v in c[:n]])[0]

    def pick(self, c):
        if self.free:
            t = self._draw(c)
            self.free = t not in (THINK_OFF, END, EOT)
            return t if t not in (END, EOT) else THINK_OFF
        if self.b and self.shape.state(whole_text(self.b)) == 2:
            return END
        t = self._draw(c)
        if not self._fits(t):
            good = [x for x in c if self._fits(x[0])]
            t = self._draw(good) if good else next((x for x in ONE if self._fits(x)), END)
        self.b += b"" if t == END else token_bytes(t)
        return t


# ------------------------------------------------------------------ the engine
STATE = {"ready": False, "ctx": A.ctx, "slots": A.slots, "requests": 0}
TOTALS = {"prompt_tokens": 0, "cached_tokens": 0, "predicted": 0}
BUSY = {}   # id: what it is doing


def log(s):
    print("small_server: " + s, file=sys.stderr, flush=True)


def _pdeath():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--model", A.model, "--slots", str(A.slots), "--context", str(A.ctx)] + (["--pool", str(A.pool)] if A.pool else []) + (["--eyes", A.eyes, "--sight", str(A.sight)] if A.eyes else [])
        w = A.words if A.words is not None else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../engine/data/draft_vocab_sl.bin")
        env = {**os.environ, **({"SM_WORDS": w} if QWEN and not NEMO and w and os.path.exists(w) else {})}
        log("starting " + " ".join(cmd) + (" with the draft layer" if "SM_WORDS" in env else ""))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath, env=env)
        self.q, self.shots, self.lock, self.n = {}, {}, threading.Lock(), 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").split(None, 2)
            if s[0] == "READY":
                n = line.split()
                STATE.update(slots=int(n[1]), ctx=int(n[2]), loops=int(n[4]) if len(n) > 4 else 1, ready=True)
                log(f"the engine is ready: {STATE['slots']} chats of {STATE['ctx']} tokens, room for {int(n[3])} in all")
                continue
            if s[0] == "N":   # a picture it has not, or has forgotten; sent from a thread of its own, for this one must go on reading
                z = next((z for z in self.shots.get(int(s[1]), ()) if z.id == int(s[2])), None)
                threading.Thread(target=lambda z=z, i=s[1]: self.send(f"P {z.id} {z.rows} {z.cols}\n" + base64.b64encode(z.rgb).decode() if z else f"C {i}"), daemon=True).start()
                continue
            q = self.q.get(int(s[1]))
            if q:
                q.put((s[0], s[2].strip() if len(s) > 2 else ""))
        log(f"the engine ended (exit {self.p.wait()}); the server ends too")
        os._exit(1)

    def send(self, s):
        with self.lock:
            self.p.stdin.write((s + "\n").encode())
            self.p.stdin.flush()

    def ask(self, ids, marks, mx, body, guided, shots=()):
        with self.lock:
            self.n += 1
            i = self.n
            self.q[i], self.shots[i] = queue.Queue(), shots
        num = lambda k, d, f=float: f(body[k]) if body.get(k) is not None else d
        seed = num("seed", random.getrandbits(62), int) & (1 << 62) - 1
        stops = (END, EOT)
        self.send(f"G {i} {len(ids)} {mx} {num('temperature', 0.0)} {num('top_p', 1.0)} {num('top_k', 0, int)} {num('min_p', 0.0)} {seed} {len(marks)} {len(stops)} {int(guided)} {body.get('loops') or 1} {len(shots)}\n"
                  + " ".join(map(str, ids)) + "\n" + " ".join(map(str, marks)) + "\n" + " ".join(map(str, stops)) + ("\n" + " ".join(f"{z.id} {z.rows} {z.cols}" for z in shots) if shots else ""))
        return i, self.q[i]

    def over(self, i):
        self.q.pop(i, None)
        self.shots.pop(i, None)


ENGINE = None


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
            b = list(BUSY.items())[:s["slots"]]
            return self._send(200, [{"id": k, "id_task": b[k][0] if k < len(b) else 0, "n_ctx": s["ctx"], "is_processing": k < len(b), "n_prompt_tokens": b[k][1][0] if k < len(b) else 0,
                                     "next_token": [{"n_decoded": b[k][1][1] if k < len(b) else 0, "has_next_token": k < len(b)}]} for k in range(s["slots"])])
        if path == "/metrics":
            m = [("requests_processing", "gauge", len(BUSY)), ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]), ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"])]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "engine-small", "capabilities": ["completion"] + (["multimodal"] if A.eyes else []), "meta": {"n_ctx": s["ctx"]}}]})
        self._error(404, "not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/tokenize":
                return self._send(200, {"tokens": ids_of(body.get("content") or "")})
            if path == "/apply-template":
                return self._send(200, {"prompt": "".join(token_bytes(t).decode("utf-8", "replace") for t in prompt(body)[0])})
        except (ValueError, TypeError, AttributeError, jinja2.exceptions.TemplateError) as ex:
            return self._error(400, str(ex))
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        self._error(404, "not found")

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._error(503, "loading the model", "unavailable_error")
        try:
            ids, marks, think, forced, tools, sch, shots = prompt(body)
            body = {**taste(think), **{k: v for k, v in body.items() if v is not None}}
            body["loops"] = loops_of(body, think, tools)
            room = STATE["ctx"] - len(ids) - 1
            if room < 1:
                return self._error(400, f"the prompt has {len(ids)} tokens, the context {STATE['ctx']}", "exceed_context_size_error")
            mx = max(1, min(int(body.get("max_tokens") or body.get("max_completion_tokens") or room), room))
            g = Guide(sch, think, float(body["temperature"]), float(body["top_p"] or 1.0), int(body["top_k"]),
                      body.get("seed")) if sch is not None else None
            strings = body.get("stop") or []
            strings = [strings] if isinstance(strings, str) else [x for x in strings if x]
            most = budget(body, mx) if think else 0
            rid, q = ENGINE.ask(ids, marks, mx, body, g is not None, shots)
        except (ValueError, TypeError, KeyError, AttributeError, jinja2.exceptions.TemplateError) as ex:
            return self._error(400, str(ex))
        st = Stream(self, "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)) if body.get("stream") else None
        BUSY[rid] = [len(ids), 0]
        STATE["requests"] += 1
        pp, got, kept, done, cut = Parts(think, forced, tools), {"r": [], "c": [], "tool": []}, 0, None, False
        said, ending, before, reads, drafts = [], False, None, [], (0, 0)   # the reply's tokens; its reasoning is being ended; its first part (tokens, written, ms); what was read (tokens, ms); drafts of the first part: tried, right

        def emit(parts):
            nonlocal cut
            for kind, val in parts:
                if cut:
                    return
                if kind == "c" and strings:   # the client's own words to stop at
                    whole = "".join(got["c"]) + val
                    at = min((whole.find(x) for x in strings if x in whole), default=-1)
                    if at >= 0:
                        val, cut = whole[:at][len("".join(got["c"])):], True
                        ENGINE.send(f"C {rid}")
                got[kind].append(val)
                if st and val:
                    st.part(kind, val)

        try:
            if st:
                st.start()
            while done is None:
                try:
                    k, v = q.get(timeout=1.0)
                except queue.Empty:
                    k = ""
                if k == "T":
                    BUSY[rid][1] += 1
                    said.append(int(v))
                    emit(pp.feed(int(v)))
                    if most and not ending and not before and pp.kind == "r" and pp.call is None and len(said) >= most and len(said) + 64 < mx:
                        ending = True   # enough: stop here, then go on from the same words with the reasoning closed
                        ENGINE.send(f"C {rid}")
                elif k == "K":
                    ENGINE.send(f"W {rid} {g.pick([(int(a), float(b)) for a, b in (x.split(':') for x in v.split())])}")
                elif k == "R":
                    _, was, rms = v.split()
                    kept = kept if before else int(was)
                    reads.append((len(ids) + (before[0] if before else 0) - int(was), float(rms)))
                elif k == "D":
                    done = v.split()
                    if ending and not cut and done[0] == "cancelled":
                        more = ids_of(ENOUGH) if pp.kind == "r" and pp.call is None else []
                        for x in more:
                            emit(pp.feed(x))
                        if g is not None and more:
                            g.free = False
                        said += more
                        ending, before, drafts, done = False, (len(said), int(done[1]), float(done[2])), tuple(map(int, done[3:5])) or (0, 0), None
                        ENGINE.over(rid)
                        doing = BUSY.pop(rid)
                        rid, q = ENGINE.ask(ids + said, marks, max(1, mx - len(said)), body, g is not None, shots)
                        BUSY[rid] = doing
                elif k == "E":
                    raise RuntimeError("engine: " + v)
                if k in ("", "R") or BUSY[rid][1] % 32 == 0:
                    if self._gone(st is not None):
                        raise Left
                    if st:
                        st.keepalive()
            fin, n, dms = done[0], int(done[1]), float(done[2])
            tried, held = (sum(d) for d in zip(drafts, map(int, done[3:5] or (0, 0))))
            emit(pp.finish(fin == "stop"))
            total = n + (before[0] if before else 0)
            if before:
                n, dms = n + before[1], dms + before[2]
            read, rms = sum(a for a, _ in reads), sum(b for _, b in reads)
            finish = "tool_calls" if got["tool"] else "length" if fin in ("length", "full") else "stop"
            timings = {"prompt_n": read, "cache_n": kept, "prompt_ms": rms, "prompt_per_second": read / max(rms / 1e3, 1e-9), "predicted_n": n, "predicted_ms": dms,
                       "predicted_per_second": n / max(dms / 1e3, 1e-9), "draft_n": tried, "draft_n_accepted": held}
            usage = {"prompt_tokens": len(ids), "completion_tokens": total, "total_tokens": len(ids) + total, "prompt_tokens_details": {"cached_tokens": kept}}
            for k, v in (("prompt_tokens", read), ("cached_tokens", kept), ("predicted", n)):
                TOTALS[k] += v
            log(f"{rid}: prompt {len(ids)} tokens ({kept} kept, {read} read in {rms / 1e3:.2f} s), {n} written in {dms / 1e3:.2f} s ({timings['predicted_per_second']:.1f} tok/s), "
                f"{len(got['tool'])} tool calls, {fin}" + (f", {body['loops']} loops" if STATE.get("loops", 1) > 1 else "") + (f", reasoning ended at {before[0]} tokens" if before else ""))
            if st:
                st.event({}, finish, usage=usage, timings=timings)
                return st.write(b"data: [DONE]\n\n")
            msg = {"role": "assistant", "content": "".join(got["c"]).strip() or (None if got["tool"] else ""), "reasoning_content": "".join(got["r"]).strip()}
            if got["tool"]:
                msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in got["tool"]]
            self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(t0), "model": A.alias, "usage": usage, "timings": timings,
                             "choices": [{"index": 0, "finish_reason": finish, "message": msg}]})
        except Left:
            self.close_connection = True
            log(f"{rid}: the client left")
            ENGINE.send(f"C {rid}")
        except Exception as ex:   # noqa: BLE001 - told to the client, the server goes on
            log(f"{rid}: failed: {ex!r}")
            ENGINE.send(f"C {rid}")
            if st:
                try:
                    st.data({"error": {"message": str(ex)}})
                except Left:
                    pass
            else:
                self._error(500, str(ex), "server_error")
        finally:
            BUSY.pop(rid, None)
            ENGINE.over(rid)


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
    finally:
        os._exit(0)


def check():
    """a conversation with tools, as tokens: cut by ids_of, and by the tokenizer itself on the whole text"""
    tools = [{"type": "function", "function": {"name": "read", "description": "d", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    talk = clean([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello,\n  two  spaces"},
                  {"role": "assistant", "content": "I look", "tool_calls": [{"function": {"name": "read", "arguments": '{"path": "a"}'}}]}, {"role": "tool", "content": "one\n\ntwo"}])
    good = True
    for think in (False, True):
        text = TMPL.render(bos_token="<s>", messages=talk, tools=tools, enable_thinking=think, add_generation_prompt=True)
        mine = ids_of(text)
        whole = cut(text, True)
        good &= mine == whole
        print(f"reasoning {'on' if think else 'off'}: {len(mine)} tokens, {'the same' if mine == whole else 'NOT the same: ' + str(len(whole))} as the tokenizer's")
    bad = [NAMES[i] for i in ids_of(text_of(" ".join(SPECIAL))) if NAMES.get(i) in SPECIAL]
    print("special tokens made by a message's own text:", bad or "none")
    if A.eyes:   # a picture's tokens: where they are, how many, and none made by a message's words
        from PIL import Image
        b = io.BytesIO()
        Image.new("RGB", (1920, 1080), (200, 30, 30)).save(b, "PNG")
        u = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
        ids, _, _, _, _, _, z = prompt({"messages": [{"role": "user", "content": [u, {"type": "text", "text": "a <|image_pad|> b"}]}]})
        at = [i for i, x in enumerate(ids) if x < 0]
        fine = len(z) == 1 and len(at) == z[0].rows * z[0].cols == 2040 and at[-1] - at[0] == 2039 and ids[at[0] - 1] == ADDED["<|vision_start|>"] and ids[at[-1] + 1] == ADDED["<|vision_end|>"]
        fine &= ADDED["<|image_pad|>"] not in ids
        print(f"a picture of 1920 x 1080 points: {len(at)} tokens, {'as it should be' if fine else 'WRONG'}")
        good &= fine
    return 0 if good and not bad else 1


if __name__ == "__main__":
    if A.check:
        sys.exit(check())
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ENGINE = Engine()
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    srv.request_queue_size = 64
    log(f"{A.alias} on {A.host}:{A.port}")
    srv.serve_forever()

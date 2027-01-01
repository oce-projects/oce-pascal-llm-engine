#!/usr/bin/env python3
"""ocr_server.py: pictures and PDFs in, text out, over HTTP, with engine-ocr behind. Version 0.1.1 - 2027-01-01

  python3 ocr_server.py --engine build/ocr --model <folder of Unlimited-OCR-2> [--port 8090] [--slots 64] [--tiles 3200]

Needs numpy, Pillow and tokenizers; pypdfium2 too, for PDFs. No PyTorch.

  GET  /health                 {"status": "ok"}, or 503 while the model loads
  GET  /v1/models
  POST /v1/chat/completions    the usual message with "image_url" parts, each a data: URI (picture or PDF); "stream" works. Every picture is a page. The words
                               of the message are not used: the model has one job. Text comes back as Markdown, tables as HTML.
  POST /v1/ocr                 {"document": "<base64 or data: URI>" or "images": [...], "pages": [0, 2], "mode": "detail", "raw": false}
                               -> a list of pages: text, blocks with their boxes, how sure the engine was, and for a PDF with a text of its own the numbers
                               that were read but are not in it, and those in it that were not read.

Modes ("mode" in the body, or the model's name): "detail" (default) sees a page in up to 16 tiles of 640 x 640 and once whole, in 1024 x 1024; "base" only
whole: about twice as fast, enough for clean print of normal size. A picture that cannot be read is tried turned, unless "turn" is false; a PDF's page is
turned by the way its own text runs. "cut": true reads apart the two halves of a sheet that has two pages side by side.
"""
import argparse
import base64
import binascii
import collections
import hmac
import html
import io
import itertools
import json
import queue
import re
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

NAME = "unlimited-ocr-2"
PAGE, PICTURE, GREY = 128827, 128815, (127, 127, 127)
WHY = {0: "stop", 1: "length", 2: "loop", 3: "refused"}
SHAPES = sorted({(i, j) for i in range(1, 17) for j in range(1, 17) if 2 <= i * j <= 16}, key=lambda s: s[0] * s[1])
Image.MAX_IMAGE_PIXELS = 200_000_000


class BadRequest(Exception):
    pass


# ---- pages as the engine wants them
def tiles_of(w, h):
    """how many tiles across and down: the shape nearest to the page's, as the official code picks it"""
    best, near = (1, 1), 1e9
    for s in SHAPES:
        d = abs(w / h - s[0] / s[1])
        if d < near:
            near, best = d, s
        elif d == near and w * h > 0.5 * 640 * 640 * s[0] * s[1]:
            best = s
    return best


def views(im, detail):
    """a picture -> tiles across, tiles down, the bytes of its views"""
    w, h, parts = 1, 1, []
    if detail and (im.width > 640 or im.height > 640):
        w, h = tiles_of(im.width, im.height)
        big = im.resize((640 * w, 640 * h))
        parts = [np.asarray(big.crop((640 * x, 640 * y, 640 * x + 640, 640 * y + 640))) for y in range(h) for x in range(w)]
    parts.append(np.asarray(ImageOps.pad(im, (1024, 1024), color=GREY)))
    return w, h, b"".join(p.tobytes() for p in parts)


class Engine:
    """the engine's process: many pages at once, each with a queue of its own"""

    def __init__(self, a):
        tk = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
        tk = tk.compile() if hasattr(tk, "compile") else tk   # tokenizers 1.0 cuts text with the compiled object only
        self.decode = lambda ids: tk.decode(ids, skip_special_tokens=False)
        self.tail = tk.encode("Multi page parsing.", add_special_tokens=False).ids
        self.p = subprocess.Popen([a.engine, a.model, "serve", f"slots={a.slots}", f"tiles={a.tiles}", f"max={a.max}", *a.option],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready, self.dead, self.lock, self.open, self.ids = False, False, threading.Lock(), {}, itertools.count()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        r = self.p.stdout
        while len(h := r.read(16)) == 16:
            i, k, why, total = struct.unpack("4i", h)
            t, p = np.frombuffer(r.read(4 * k), np.int32), np.frombuffer(r.read(4 * k), np.float32)
            if i < 0:
                self.ready = True
            elif q := self.open.get(i):
                q.put((t.tolist(), p.tolist(), why, total))
        self.dead, self.ready = True, False
        for q in list(self.open.values()):
            q.put(None)

    def read(self, im, detail, most=0, enough=None):
        """one page: (tokens, how likely each, how it ended). enough(how likely each, so far) is asked as they come: true, and the page is left there (None)"""
        w, h, b = views(im, detail)
        n = 273 + (10 * h * (10 * w + 1) if w * h > 1 else 0)
        ids = [0, PAGE] + [PICTURE] * n + self.tail
        i, q = next(self.ids), queue.SimpleQueue()
        self.open[i] = q
        ended = False
        try:
            with self.lock:
                self.p.stdin.write(struct.pack(f"4i{len(ids)}i", i, len(ids), -(100 * w + h), most, *ids))
                self.p.stdin.write(b)
                self.p.stdin.flush()
            out, sure = [], []
            while True:
                m = q.get()
                if m is None:
                    raise RuntimeError("the engine has stopped")
                out += m[0]
                sure += m[1]
                if m[2] >= 0:
                    ended = True
                    if m[2] == 3:
                        raise BadRequest("a page that does not fit in the engine's memory: give it more tiles")
                    return out[:m[3]], sure[:m[3]], m[2]
                if enough and enough(sure):
                    return None
        finally:
            self.open.pop(i, None)
            if not ended and not self.dead:
                with self.lock:
                    self.p.stdin.write(struct.pack("4i", i, 0, 0, 0))
                    self.p.stdin.flush()


# ---- what the model writes: <PAGE><BLOCK>kind[x0, y0, x1, y1]<FORK>text ...; boxes in thousandths of the page's width and height
BLOCK = re.compile(r"<BLOCK>(\w+)(?:<LEVEL(\d)>)?(?:\[([\d, ]*)\])?<FORK>(.*?)(?=<BLOCK>|<PAGE>|$)", re.S)


def blocks_of(raw):
    out = []
    for kind, level, box, text in BLOCK.findall(raw):
        b = {"kind": kind, "text": text.strip()}
        if level:
            b["level"] = int(level)
        v = [int(x) for x in box.split(",") if x.strip()]
        if len(v) == 4:
            b["box"] = [x / 1000 for x in v]
        out.append(b)
    return out


def markdown(blocks):
    out = []
    for b in blocks:
        if b["text"]:
            out.append("#" * b.get("level", 1) + " " + b["text"] if b["kind"] == "title" else b["text"])
    return "\n\n".join(out)


# ---- numbers against the PDF's own text
SAME = str.maketrans("–—−×·’‘“”", "---x.''\"\"")


def numbers(s):
    return collections.Counter(re.findall(r"\d+(?:[.,]\d+)*", s.translate(SAME)))


def plain(blocks):
    return html.unescape(re.sub(r"<[^>]+>", " ", "\n".join(b["text"] for b in blocks)))


def missing(blocks, own):
    a, b = numbers(own), numbers(plain(blocks))
    return list((a - b).elements()), list((b - a).elements())


CODE = re.compile(r"(?=[\w./-]*\d)[A-Za-z0-9][\w./-]*[A-Za-z0-9]|\d")


class Reader:
    """documents -> pages -> text, many at a time"""

    def __init__(self, engine, workers):
        self.e, self.pool, self.pdf = engine, ThreadPoolExecutor(workers), threading.Lock()

    # -- what comes in
    def load(self, doc, pages=None):
        """a picture or a PDF, base64 or data: URI -> [(number, what gives its picture and the PDF's own text, or None)]"""
        if not isinstance(doc, str):
            raise BadRequest("a document is a string: base64 or a data: URI")
        if re.match(r"(?i)[a-z]+://", doc):
            raise BadRequest("this server fetches nothing: send the document itself, as base64 or a data: URI")
        if doc.startswith("data:"):
            doc = doc.partition(",")[2]
        try:
            raw = base64.b64decode(doc, validate=False)
        except (binascii.Error, ValueError):
            raise BadRequest("not base64") from None
        if raw[:1024].lstrip()[:5] == b"%PDF-":
            return self._pdf(raw, pages)
        try:
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
            if im.mode in ("RGBA", "LA", "P"):   # on white, not on black
                im = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
            im = im.convert("RGB")
            return [(0, lambda: (im, None))]
        except Exception as x:
            raise BadRequest(f"not a picture nor a PDF: {type(x).__name__}") from None

    def _pdf(self, raw, pages):
        try:
            import pypdfium2 as pdfium
        except ImportError:
            raise BadRequest("PDFs need the package pypdfium2") from None
        with self.pdf:   # pdfium is not for many threads
            try:
                d = pdfium.PdfDocument(raw)
            except pdfium.PdfiumError as x:
                raise BadRequest(f"PDF: {x}") from None
            n = len(d)
        pages = list(range(n)) if pages is None else pages
        if not isinstance(pages, list) or not all(isinstance(i, int) and 0 <= i < n for i in pages):
            raise BadRequest(f"pages: a list of numbers from 0 to {n - 1}")
        left = [len(pages)]

        def draw(i):   # when its turn comes: a page as a picture takes about 20 MB
            with self.pdf:
                try:
                    return self._draw(d[i])
                finally:
                    left[0] -= 1
                    if not left[0]:
                        d.close()

        return [(i, lambda i=i: draw(i)) for i in pages]

    @staticmethod
    def _draw(p):
        """a PDF's page upright, by the way its own text runs, and that text"""
        import pypdfium2.raw as c
        t = p.get_textpage()
        n = t.count_chars()
        way = collections.Counter(round(c.FPDFText_GetCharAngle(t, k) / (np.pi / 2)) % 4 for k in range(0, n, max(1, n // 2000)))
        text = shown(t, n)
        w, h = p.get_size()
        im = p.render(scale=min(2560 / max(w, h), 6)).to_pil().convert("RGB")
        turn = (way.most_common(1)[0][0] + p.get_rotation() // 90) % 4 if n > 20 else 0
        return im.rotate(90 * turn, expand=True) if turn else im, text if len(text.strip()) > 20 else None

    # -- one page
    def once(self, im, detail, turned=0, most=0, enough=None):
        t0 = time.time()
        got = self.e.read(im, detail, most, enough)
        return got and Reading(self.e.decode(got[0]), got[0], np.asarray(got[1], np.float32), got[2], im, detail, turned, time.time() - t0)

    def page(self, im, mode, turn, cut):
        """the readings that make up a sheet: one, or two when two pages stand side by side"""
        x = gutter(im) if cut else None
        halves = [im] if x is None else [im.crop((0, 0, x, im.height)), im.crop((x, 0, im.width, im.height))]
        if len(halves) == 1:
            return [self._half(im, mode, turn)], None
        right = later(self._half, halves[1], mode, turn)
        return [self._half(halves[0], mode, turn), right.result()], x

    def _half(self, im, mode, turn):
        detail, trials, here = mode == "detail", [], []

        def look():   # sideways, or upside down? The start of the page, read the other three ways, tells
            trials.extend(later(self.once, im.rotate(a, expand=True), detail, a, Reading.START) for a in (90, 180, 270))

        def best():
            return min((t.result() for t in trials if t.done() and not t.exception()), key=lambda x: x.doubt, default=None)

        def enough(sure):
            if not here and len(sure) >= Reading.START:
                here.append(doubt(sure))
                if here[0] > Reading.LOST:
                    look()
            if trials and all(t.done() for t in trials):
                b = best()
                return b is not None and b.doubt < here[0]
            return False

        r = self.once(im, detail, enough=enough if turn else None)
        if not turn or (r and r.doubt <= Reading.LOST):
            return r
        if not here:   # a short page
            here.append(r.doubt)
            look()
        wait(trials)
        b = best()
        if b is None or b.doubt >= here[0]:
            return r
        return b if b.why == 0 else self.once(b.im, detail, b.turned)


def shown(t, n):
    """the text of a PDF's page without what a clipping path hides: a sheet cut from a larger one keeps the words of its neighbour"""
    import ctypes

    import pypdfium2.raw as c
    clips, out, v, f = {}, [], [ctypes.c_double() for _ in range(4)], [ctypes.c_float() for _ in range(2)]

    def clip(o):
        """the box all its clipping paths leave open: left, right, bottom, top"""
        box, k = [-1e9, 1e9, -1e9, 1e9], c.FPDFPageObj_GetClipPath(o)
        for i in range(max(0, c.FPDFClipPath_CountPaths(k)) if k else 0):
            at = []
            for j in range(c.FPDFClipPath_CountPathSegments(k, i)):
                c.FPDFPathSegment_GetPoint(c.FPDFClipPath_GetPathSegment(k, i, j), *f)
                at.append((f[0].value, f[1].value))
            if at:
                x, y = zip(*at)
                box = [max(box[0], min(x)), min(box[1], max(x)), max(box[2], min(y)), min(box[3], max(y))]
        return box

    for i in range(n):
        o = c.FPDFText_GetTextObject(t, i)
        if o and c.FPDFText_GetCharBox(t, i, *v):
            at = ctypes.addressof(o.contents)
            if at not in clips:
                clips[at] = clip(o)
            b, x, y = clips[at], (v[0].value + v[1].value) / 2, (v[2].value + v[3].value) / 2
            if not (b[0] <= x <= b[1] and b[2] <= y <= b[3]):
                out.append(" ")
                continue
        out.append(chr(c.FPDFText_GetUnicode(t, i)))
    return "".join(out)


def later(f, *a):
    """f(*a) in a thread of its own -> its Future"""
    out = Future()

    def run():
        try:
            out.set_result(f(*a))
        except BaseException as x:
            out.set_exception(x)
    threading.Thread(target=run, daemon=True).start()
    return out


def doubt(sure):
    """the share of tokens the engine was not sure of, at the start of the page"""
    s = np.asarray(sure[:Reading.START], np.float32)
    return float((s < 0.9).mean()) if len(s) else 1.0


class Reading:
    # Of 30 pages of three kinds read in the four ways, the least doubtful start was the right way 29 times. Every turned page had a doubt over 0.06; so had 6
    # of the upright ones, which cost three short readings more and stay as they are.
    START, LOST = 500, 0.06

    def __init__(self, raw, ids, sure, why, im, detail, turned, seconds):
        self.raw, self.ids, self.sure, self.why, self.im, self.detail, self.turned, self.seconds = raw, ids, sure, why, im, detail, turned, seconds
        self.doubt = doubt(sure)


def gutter(im):
    """where two pages on one sheet meet, or None: a strip near the middle with nothing on it but for 5 % of its height"""
    if im.width < 0.95 * im.height:
        return None
    g = np.asarray(im.convert("L"), np.int16)
    s, a, b = max(4, im.width // 100), int(im.width * .47), int(im.width * .53)
    marks = (np.abs(np.diff(g[:, a:b], axis=0)) > 40).sum(0) + (np.abs(np.diff(g[:, a:b + 1], axis=1)) > 40).sum(0)
    c = np.convolve(marks, np.ones(s, int), "valid")
    if c.min() > 0.05 * im.height:
        return None
    i = np.flatnonzero(c == c.min())
    return a + int(i[np.abs(i + s / 2 - (b - a) / 2).argmin()]) + s // 2


def unsure(reader, r):
    """the codes and numbers with a token the engine gave less than even odds"""
    ends, text = [], ""
    for i in r.ids:
        text += reader.e.decode([i])
        ends.append(len(text))
    out, k = [], 0
    for m in CODE.finditer(re.sub(r"<BLOCK>.*?<FORK>|<[^>]*>", lambda x: " " * len(x[0]), text)):
        while ends[k] <= m.start():
            k += 1
        j = k
        low = r.sure[k]
        while ends[j] < m.end():
            j += 1
            low = min(low, r.sure[j])
        if low < 0.5:
            out.append(m[0])
    return out


def report(reader, number, own, readings, cut, raw=False):
    """a sheet as /v1/ocr gives it"""
    blocks = []
    for k, r in enumerate(readings):
        b = blocks_of(r.raw)
        if cut is not None:   # boxes of a half -> of the sheet
            w = sum(x.im.width for x in readings)
            for x in b:
                if "box" in x:
                    x["box"] = [round((v * r.im.width + (cut if k else 0)) / w, 4) if j % 2 == 0 else v for j, v in enumerate(x["box"])]
        blocks += b
    n = sum(len(r.sure) for r in readings) or 1
    out = {"page": number, "text": markdown(blocks), "blocks": blocks, "mode": "detail" if any(r.detail for r in readings) else "base",
           "ended": next((WHY[r.why] for r in readings if r.why), "stop"), "doubt": round(max(r.doubt for r in readings), 4),
           "unsure": [c for r in readings for c in unsure(reader, r)], "tokens": n, "seconds": round(max(r.seconds for r in readings), 3)}
    if any(r.turned for r in readings):   # the boxes are those of the page once turned
        out["turned"] = [r.turned for r in readings]
    if own is not None:
        out["numbers_not_read"], out["numbers_not_in_pdf"] = missing(blocks, own)
    if raw:
        out["raw"] = [r.raw for r in readings]
    return out


# ---- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, timeout = "HTTP/1.1", "engine-ocr", 600

    def log_message(self, *a):
        pass

    def _send(self, code, body, kind="application/json"):
        b = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(b)

    def _error(self, code, text):
        self._send(code, {"error": {"message": text, "type": "invalid_request_error" if code < 500 else "server_error", "code": code}})

    def do_GET(self):
        path = self.path.split("?")[0]
        e = self.server.reader.e
        if path == "/health":
            return self._send(200, {"status": "ok", "pages": len(e.open)}) if e.ready else self._send(503, {"status": "stopped" if e.dead else "loading"})
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": NAME + x, "object": "model", "owned_by": "baidu"} for x in ("", "-base", "-detail")]})
        self._error(404, "not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            if self.server.key and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {self.server.key}".encode()):
                return self._error(401, "wrong or missing key")
            n = int(self.headers.get("Content-Length") or -1)
            if n < 0:
                return self._error(411, "a Content-Length is needed")
            if n > self.server.most:
                for _ in range(min(n, 8 * self.server.most) >> 20):   # let the client finish, or it never reads the answer
                    self.rfile.read(1 << 20)
                return self._error(413, f"{n} bytes: more than the {self.server.most} this server takes")
            if path not in ("/v1/ocr", "/v1/chat/completions"):
                return self._error(404, "not found")
            if not self.server.reader.e.ready:
                return self._error(503, "the model is loading, or has stopped")
            try:
                body = json.loads(self.rfile.read(n))
            except ValueError:
                return self._error(400, "not JSON")
            if not isinstance(body, dict):
                return self._error(400, "a JSON object is needed")
            return self._ocr(body) if path == "/v1/ocr" else self._chat(body)
        except BadRequest as x:
            self._error(400, str(x))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as x:
            print(f"ocr_server: {type(x).__name__}: {x}", file=sys.stderr, flush=True)
            self._error(500, "internal error")

    def _start(self, docs, body, pages=None):
        """every page of every document set to be read: futures of reports, in order"""
        mode = body.get("mode") or next((m for m in ("base", "detail") if str(body.get("model", "")).endswith("-" + m)), "detail")
        if mode not in ("base", "detail"):
            raise BadRequest("mode: base or detail")
        R = self.server.reader
        sheets = [(d, *s) for d, doc in enumerate(docs) for s in R.load(doc, pages)]
        if not sheets:
            raise BadRequest("no pages")

        def one(d, number, draw):
            im, own = draw()
            r = report(R, number, own, *R.page(im, mode, body.get("turn", True) and own is None, bool(body.get("cut", False))), raw=bool(body.get("raw", False)))
            return dict(r, document=d) if len(docs) > 1 else r

        return [R.pool.submit(one, *s) for s in sheets]

    def _ocr(self, body):
        docs = body.get("images") or ([body["document"]] if body.get("document") else [])
        if not isinstance(docs, list) or not docs:
            raise BadRequest('"document" or "images" is needed')
        t0 = time.time()
        jobs = self._start(docs, body, body.get("pages"))
        out = [j.result() for j in jobs]
        self._send(200, {"model": NAME, "pages": out, "seconds": round(time.time() - t0, 3)})

    def _chat(self, body):
        docs = []
        for m in body.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list):
                now = [(p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]) for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url" and p.get("image_url")]
                docs = now or docs   # the last message that has pictures
        if not docs:
            raise BadRequest("this model reads pictures: send at least one image_url part")
        jobs = self._start(docs, body)
        head = {"id": f"chatcmpl-{time.time_ns():x}", "created": int(time.time()), "model": NAME}
        usage = lambda out, n: {"prompt_tokens": 0, "completion_tokens": n, "total_tokens": n}
        if not body.get("stream"):
            out = [j.result() for j in jobs]
            n = sum(p["tokens"] for p in out)
            why = "length" if any(p["ended"] != "stop" for p in out) else "stop"
            return self._send(200, {**head, "object": "chat.completion", "usage": usage(out, n),
                                    "choices": [{"index": 0, "finish_reason": why, "message": {"role": "assistant", "content": "\n\n".join(p["text"] for p in out)}}]})
        first = jobs[0].result()   # an error of the first page can still be an HTTP error
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        def event(delta, why=None, **more):
            c = {**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": why}], **more}
            self.wfile.write(f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        n, why = 0, "stop"
        try:
            for k, j in enumerate(jobs):
                p = first if k == 0 else j.result()
                event({"role": "assistant", "content": p["text"]} if k == 0 else {"content": "\n\n" + p["text"]})
                n, why = n + p["tokens"], why if p["ended"] == "stop" else "length"
            event({}, why, usage=usage(None, n))
        except (BrokenPipeError, ConnectionResetError):
            for j in jobs:
                j.cancel()
            return
        except Exception as x:
            event({"content": f"\n\n[{x}]"}, "error")
        self.wfile.write(b"data: [DONE]\n\n")


class Server(ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 128


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", required=True, help="the program engine-ocr/build.sh makes")
    p.add_argument("--model", required=True, help="the folder of Unlimited-OCR-2")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--slots", type=int, default=64, help="pages at once")
    p.add_argument("--tiles", type=int, default=3200, help="picture memory: about 2 MB a tile, 13 tiles a page in base, up to 52 in detail")
    p.add_argument("--max", type=int, default=8192, help="most tokens a page")
    p.add_argument("--key", default="", help="ask for this key (Authorization: Bearer ...)")
    p.add_argument("--most-mb", type=int, default=256, help="the largest request")
    p.add_argument("--option", action="append", default=[], help="passed on to the engine, as eyebits=32")
    a = p.parse_args()
    s = Server((a.host, a.port), Handler)
    s.reader, s.key, s.most = Reader(Engine(a), 2 * a.slots), a.key, a.most_mb << 20

    def watch():   # the engine gone, the server goes: whoever keeps it alive starts both again
        c = s.reader.e.p.wait()
        print(f"ocr_server: the engine ended with {c}", file=sys.stderr, flush=True)
        s.shutdown()

    threading.Thread(target=watch, daemon=True).start()
    print(f"ocr_server: http://{a.host}:{a.port}", file=sys.stderr, flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    s.reader.e.p.terminate()
    sys.exit(1 if s.reader.e.dead else 0)


if __name__ == "__main__":
    main()

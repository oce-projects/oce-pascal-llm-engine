#!/usr/bin/env python3
"""Tests of ocr_server.py without a card: a small program speaks the engine's protocol. python3 test_ocr_server.py"""
import base64
import http.client
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer, decoders, models

HERE = Path(__file__).resolve().parent
TEXT = ["<PAGE>", "<BLOCK>", "title<LEVEL2>", "[10, 20, 300, 40]", "<FORK>", "Spare ", "parts\n", "<BLOCK>", "text", "[10, 50, 900, 90]", "<FORK>", "Code ", "A-51", "49286", " and 7.\n"] + ["."] * 5
WORDS = ["<unk>"] + TEXT
IDS = [WORDS.index(w, 1) for w in TEXT]
# answers every page with TEXT; the pixel in the middle of the whole view decides: red -> goes round in circles, green -> never ends, blue -> the program dies
FAKE = r'''
import json, struct, sys
r, w = sys.stdin.buffer, sys.stdout.buffer
log = open(sys.argv[1] + "/log", "a", buffering=1)
def say(i, t, p, why, total): w.write(struct.pack(f"4i{len(t)}i{len(p)}f", i, len(t), why, total, *t, *p)); w.flush()
say(-1, [], [], 0, 0)
IDS = json.load(open(sys.argv[1] + "/ids")); N = len(IDS)
while len(h := r.read(16)) == 16:
    i, S, n, most = struct.unpack("4i", h)
    if S == 0: log.write(f"dropped {i}\n"); continue
    ids = struct.unpack(f"{S}i", r.read(4 * S)); x, y = -n // 100, -n % 100
    size = (x * y * 640 * 640 * 3 if x * y > 1 else 0) + 1024 * 1024 * 3; b = r.read(size)
    at = size - 1024 * 1024 * 3 + (512 * 1024 + 512) * 3; c = tuple(b[at:at + 3])
    log.write(f"page {i} tiles {x}x{y} prompt {S} pictures {ids.count(128815)} most {most}\n")
    if c == (0, 0, 255): sys.exit(3)
    t = list(IDS); p = [1.0] * N; p[12] = 0.3
    say(i, t[:5], p[:5], -1, 5)
    if c == (0, 255, 0): continue
    if c == (255, 0, 0): say(i, t[5:], [0.2] * (N - 5), 2, 11); continue
    say(i, t[5:], p[5:], 0, N)
'''


def picture(colour="white", size=(700, 990), kind="PNG"):
    f = io.BytesIO()
    Image.new("RGB", size, colour).save(f, kind)
    return base64.b64encode(f.getvalue()).decode()


class Server(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        t = Tokenizer(models.WordLevel({w if WORDS.index(w) == i else f"<{i}>": i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
        t.decoder = decoders.Fuse()
        t.save(str(d / "tokenizer.json"))
        (d / "fake.py").write_text(FAKE)
        (d / "ids").write_text(json.dumps(IDS))
        (d / "engine").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{d}/fake.py" "$@"\n')
        os.chmod(d / "engine", 0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.p = subprocess.Popen([sys.executable, "-B", str(HERE / "ocr_server.py"), "--engine", str(d / "engine"), "--model", str(d), "--port", str(self.port), "--key", "k", "--most-mb", "4"], stderr=subprocess.DEVNULL)
        for _ in range(200):
            try:
                if self.ask("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.05)
        self.fail("the server did not start")

    def tearDown(self):
        self.p.kill()
        self.p.wait()
        self.dir.cleanup()

    def ask(self, how, path, body=None, key="k"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(how, path, None if body is None else body if isinstance(body, bytes) else json.dumps(body), {"Authorization": f"Bearer {key}"})
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, json.loads(b) if r.getheader("Content-Type") == "application/json" else b.decode()

    def log(self):
        return (Path(self.dir.name) / "log").read_text()

    def test_a_page(self):
        s, r = self.ask("POST", "/v1/ocr", {"document": picture()})
        self.assertEqual(s, 200)
        p = r["pages"][0]
        self.assertEqual(p["text"], "## Spare parts\n\nCode A-5149286 and 7.\n.....")
        self.assertEqual(p["blocks"][0], {"kind": "title", "level": 2, "text": "Spare parts", "box": [0.01, 0.02, 0.3, 0.04]})
        self.assertEqual((p["mode"], p["ended"], p["unsure"]), ("detail", "stop", ["A-5149286"]))
        self.assertIn("tiles 2x3", self.log())
        self.assertIn(f"pictures {273 + 10 * 3 * 21}", self.log())

    def test_base_mode_and_model_names(self):
        self.ask("POST", "/v1/ocr", {"document": "data:image/png;base64," + picture(), "mode": "base"})
        self.ask("POST", "/v1/chat/completions", {"model": "unlimited-ocr-2-base", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture()}}]}]})
        self.assertEqual(self.log().count("tiles 1x1 prompt 276"), 2)

    def test_chat_many_pages_and_stream(self):
        m = {"messages": [{"role": "user", "content": [{"type": "text", "text": "read"}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + picture(kind="JPEG")}}] * 2}]}
        s, r = self.ask("POST", "/v1/chat/completions", m)
        self.assertEqual((s, r["choices"][0]["message"]["content"].count("Spare parts"), r["choices"][0]["finish_reason"]), (200, 2, "stop"))
        s, r = self.ask("POST", "/v1/chat/completions", dict(m, stream=True))
        self.assertTrue(r.endswith("data: [DONE]\n\n"))
        parts = [json.loads(x[6:]) for x in r.split("\n\n") if x.startswith("data: {")]
        self.assertEqual("".join(p["choices"][0]["delta"].get("content", "") for p in parts).count("Spare parts"), 2)

    def test_a_page_in_circles_is_cut_and_tried_turned(self):
        s, r = self.ask("POST", "/v1/ocr", {"document": picture("red")})
        self.assertEqual((s, r["pages"][0]["ended"], r["pages"][0]["tokens"]), (200, "loop", 11))
        self.assertEqual((self.log().count("page"), self.log().count("most 500")), (4, 3))
        self.ask("POST", "/v1/ocr", {"document": picture("red"), "turn": False})
        self.assertEqual(self.log().count("page"), 5)

    def test_two_pages_on_a_sheet(self):
        im = Image.new("RGB", (1000, 700), "white")
        for y in range(0, 700, 7):
            im.paste("black", (50, y, 450, y + 3))
            im.paste("black", (550, y, 950, y + 3))
        f = io.BytesIO()
        im.save(f, "PNG")
        d = base64.b64encode(f.getvalue()).decode()
        s, r = self.ask("POST", "/v1/ocr", {"document": d, "cut": True})
        b = [x["box"] for x in r["pages"][0]["blocks"]]
        self.assertEqual((s, len(b)), (200, 4))
        self.assertAlmostEqual(b[2][0] - b[0][0], 0.5, delta=0.03)
        self.assertEqual(len(self.ask("POST", "/v1/ocr", {"document": d})[1]["pages"][0]["blocks"]), 2)

    def test_refusals(self):
        for body in ({}, [], b"{", {"document": "not base64 at all!"}, {"document": base64.b64encode(b"hello").decode()}, {"document": "http://example.com/a.png"}, {"document": picture(), "mode": "x"}, {"images": []},
                     {"document": base64.b64encode(b"%PDF-1.4 broken").decode()}):
            self.assertEqual(self.ask("POST", "/v1/ocr", body)[0], 400, body)
        self.assertEqual(self.ask("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})[0], 400)
        self.assertEqual(self.ask("POST", "/v1/ocr", {"document": picture()}, key="wrong")[0], 401)
        self.assertEqual(self.ask("POST", "/v1/ocr", {"document": "A" * (5 << 20)})[0], 413)
        self.assertEqual(self.ask("GET", "/nothing")[0], 404)

    def test_the_engine_dies(self):
        s, r = self.ask("POST", "/v1/ocr", {"document": picture("blue")})
        self.assertEqual(s, 500)
        self.assertEqual(self.p.wait(10), 1)

    def test_words_hidden_by_a_clipping_path_do_not_count(self):
        import pypdfium2 as pdfium

        import ocr_server
        text = b"q 0 0 200 200 re W n BT /F 12 Tf 20 100 Td (111) Tj ET BT /F 12 Tf 300 100 Td (222) Tj ET Q BT /F 12 Tf 300 50 Td (333) Tj ET"
        pdf = b"".join([b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n",
                        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>endobj\n",
                        b"4 0 obj<</Length %d>>stream\n%s\nendstream endobj\n" % (len(text), text),
                        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF"])
        t = pdfium.PdfDocument(pdf)[0].get_textpage()
        self.assertEqual(sorted(ocr_server.numbers(t.get_text_range())), ["111", "222", "333"])
        self.assertEqual(sorted(ocr_server.numbers(ocr_server.shown(t, t.count_chars()))), ["111", "333"])


if __name__ == "__main__":
    unittest.main()

"""shape.py 1.1.1 (2027-01-01): is a text the beginning of a JSON value of a given JSON Schema? Small and strict: the server asks it about every
token the model would like to write, so that a reply with response_format json_schema cannot be anything else.

  Shape(schema).state(text) -> 0 no, 1 so far, 2 whole (and nothing more may follow)
  text_of(bytes) -> the text, with the sign U+FFFD for a last character still cut in two; None when the bytes cannot be text

An object's keys come in the order of the schema, as in llama.cpp: who writes a schema puts what must be thought of first before the rest.

Known: type (also a list), properties, required, additionalProperties, items, prefixItems, minItems, maxItems, enum, const, anyOf, oneOf, allOf
(objects put together), $ref inside the document, minLength, maxLength, minimum and maximum when a number is whole. Others (pattern, format) are left to the model."""
import json
import re

WS = re.compile(r"(?:\n{1,2}[ \t]{0,20}| )?")   # as much space as llama.cpp's grammars allow: a model that hesitates writes empty lines for ever
STR = re.compile(r'"(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*')
ESC = re.compile(r'\\(?:u[0-9a-fA-F]{0,3})?$')
NUM = re.compile(r"-?(?:0|[1-9]\d{0,20})(?:\.\d{1,20})?(?:[eE][+-]?\d{1,3})?")
INT = re.compile(r"-?(?:0|[1-9]\d{0,20})")
NUM_PART = re.compile(r"-?(?:(?:0|[1-9]\d{0,20})(?:\.\d{0,20})?(?:(?<=\d)[eE][+-]?\d{0,3})?)?\Z")
INT_PART = re.compile(r"-?(?:0|[1-9]\d{0,20})?\Z")   # \Z and not $, which also holds before a last new line
ANY = {}


def text_of(b):
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError as ex:
        return b[:ex.start].decode("utf-8") + "\ufffd" if ex.end == len(b) and len(b) - ex.start < 4 and ex.reason == "unexpected end of data" else None


class Shape:
    def __init__(self, schema):
        self.root = schema if isinstance(schema, dict) else ANY

    def state(self, text):
        ends, more = self.value(self.root, text, WS.match(text).end(), 0)
        if any(e == len(text) for e in ends):
            return 2
        return 1 if more else 0

    def _open(self, s):
        for _ in range(32):
            if not isinstance(s, dict) or "$ref" not in s:
                break
            t = self.root
            for p in s["$ref"].lstrip("#/").split("/"):
                t = t.get(p.replace("~1", "/").replace("~0", "~"), {}) if isinstance(t, dict) and p else t
            s = t
        if not isinstance(s, dict):
            return ANY
        if "allOf" in s:
            o = {k: v for k, v in s.items() if k != "allOf"}
            for x in s["allOf"]:
                x = self._open(x)
                o = {**x, **o, "properties": {**x.get("properties", {}), **o.get("properties", {})}, "required": [*x.get("required", []), *o.get("required", [])]}
                if not o["properties"]:
                    del o["properties"]
            s = o
        return s

    # each: (the places where a value that starts at i may end, whether the text ends inside one)
    def value(self, s, t, i, deep):
        s = self._open(s)
        if deep > 60:
            return [], False
        if i >= len(t):
            return [], True
        for k in ("anyOf", "oneOf"):
            if k in s:
                rest = {a: b for a, b in s.items() if a != k}
                r = [self.value({**rest, **self._open(x)} if rest else x, t, i, deep + 1) for x in s[k]]
                return sorted({e for a, _ in r for e in a}), any(m for _, m in r)
        if "const" in s or "enum" in s:
            return self.words([s["const"]] if "const" in s else s["enum"], t, i)
        ty = s.get("type")
        if ty is None:
            ty = "object" if "properties" in s else "array" if "items" in s else ["object", "array", "string", "number", "boolean", "null"]
        ends, more = set(), False
        for x in ty if isinstance(ty, list) else [ty]:
            e, m = self.one(x, s, t, i, deep)
            ends.update(e)
            more |= m
        return sorted(ends), more

    @staticmethod
    def words(values, t, i):
        ends, more = [], False
        for v in values:
            for w in {json.dumps(v, ensure_ascii=False), json.dumps(v)}:
                if t.startswith(w, i):
                    ends.append(i + len(w))
                elif w.startswith(t[i:]):
                    more = True
        return ends, more

    def one(self, ty, s, t, i, deep):
        c = t[i]
        if ty == "string":
            return self.string(s, t, i)
        if ty == "object":
            return self.object(s, t, i, deep) if c == "{" else ([], False)
        if ty == "array":
            return self.array(s, t, i, deep) if c == "[" else ([], False)
        if ty == "boolean":
            return self.words([True, False], t, i)
        if ty == "null":
            return self.words([None], t, i)
        if c not in "-0123456789":
            return [], False
        whole, part = (INT, INT_PART) if ty == "integer" else (NUM, NUM_PART)
        m, more = whole.match(t, i), bool(part.match(t, i))
        if not m:
            return [], more
        v = float(m.group(0))
        lo, hi = s.get("minimum"), s.get("maximum")
        good = (lo is None or v >= lo) and (hi is None or v <= hi)
        if more and hi is not None and v > hi >= 0:
            more = False
        return [m.end()] if good else [], more

    @staticmethod
    def string(s, t, i):
        if t[i] != '"':
            return [], False
        m = STR.match(t, i)
        e, most = m.end(), s.get("maxLength")
        n = e - i - 1
        if most is not None and n > most and len(json.loads(m.group(0) + '"')) > most:
            return [], False
        if e == len(t):
            return [], True
        if t[e] == '"':
            least = s.get("minLength", 0)
            return ([e + 1], False) if not least or len(json.loads(m.group(0) + '"')) >= least else ([], False)
        return [], bool(ESC.fullmatch(t, e))

    def object(self, s, t, i, deep):
        props, need, extra = s.get("properties") or {}, set(s.get("required") or []), s.get("additionalProperties", "properties" not in s)
        n, used, last, i = len(t), set(), 0, WS.match(t, i + 1).end()
        if i >= n:
            return [], True
        if t[i] == "}":
            return ([i + 1], False) if not need else ([], False)
        while True:
            left = []   # the keys that may come now: after the last one written, not past one that must be there
            for k in list(props)[last:]:
                left.append(k)
                if k in need:
                    break
            ends, more = self.words(left, t, i)
            k = None
            if ends:
                k = json.loads(t[i:ends[0]])
            elif extra:
                ends, m = self.string({}, t, i)
                more |= m
                if ends:
                    k = json.loads(t[i:ends[0]])
                    if k in used:
                        return [], False
            if k is None:
                return [], more
            used.add(k)
            last = list(props).index(k) + 1 if k in props else last
            i = WS.match(t, ends[0]).end()
            if i >= n:
                return [], True
            if t[i] != ":":
                return [], False
            ends, more = self.value(props.get(k, extra if isinstance(extra, dict) else ANY), t, WS.match(t, i + 1).end(), deep + 1)
            # a number may go on or stop here: what follows says which
            e = ends[-1] if ends else None
            if e is None:
                return [], more
            i = WS.match(t, e).end()
            if i >= n:
                return [], True
            if t[i] == "}":
                return ([i + 1], False) if need <= used else ([], False)
            if t[i] != "," or (not extra and last == len(props)):
                return [], more
            i = WS.match(t, i + 1).end()
            if i >= n:
                return [], True

    def array(self, s, t, i, deep):
        first, item = s.get("prefixItems") or [], s.get("items", ANY)
        least, most = s.get("minItems", 0), s.get("maxItems")
        n, k, i = len(t), 0, WS.match(t, i + 1).end()
        if i >= n:
            return [], True
        if t[i] == "]":
            return ([i + 1], False) if not least else ([], False)
        while True:
            if most is not None and k >= most:
                return [], False
            ends, more = self.value(first[k] if k < len(first) else item if isinstance(item, dict) else ANY, t, i, deep + 1)
            if not ends:
                return [], more
            k, i = k + 1, WS.match(t, ends[-1]).end()
            if i >= n:
                return [], True
            if t[i] == "]":
                return ([i + 1], False) if k >= least else ([], False)
            if t[i] != ",":
                return [], more
            i = WS.match(t, i + 1).end()
            if i >= n:
                return [], most is None or k < most


def _test():
    sch = {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]}, 
                                            "files": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "object", "properties": {"path": {"type": "string"}, "ok": {"type": ["boolean", "null"]}}, "required": ["path"], "additionalProperties": False}}, "steps": {"type": "integer", "minimum": 1, "maximum": 20}},
           "required": ["title", "priority", "files", "steps"], "additionalProperties": False}
    good = json.dumps({"title": 'it doesn\'t "save" C:\\new\\temp \u00e8 \U0001F600', "priority": "high", "files": [{"path": "a/b.py", "ok": None}, {"path": "c"}], "steps": 12}, ensure_ascii=False, indent=2)
    s = Shape(sch)
    for n in range(len(good)):
        assert s.state(good[:n]) == 1, (n, good[:n])
    assert s.state(good) == 2 and s.state(good + "x") == 0
    p = '{"title": "a", "priority": "low", "files": [{"path": "b"}], "steps": '
    assert s.state(p + "2") == 1 and s.state(p + "20}") == 2
    for bad in ('{"titel"', '{"title": 3', '{"title": "a", "title"', '{"priority"', '{"title": "a", "priority": "hi"', p + "1.", p + "-\n", p + "21", p[:42] + "[]", p[:42] + '[{"ok"', '{"title": "a"}', "[", '{"title": "a\nb"',
                '{"title": "\\x', '{ \n', '{\n\n\n', '{\ufffd', p + "\ufffd"):
        assert s.state(bad) == 0, bad
    a = Shape({"$defs": {"n": {"type": "object", "properties": {"v": {"type": "number"}, "next": {"anyOf": [{"$ref": "#/$defs/n"}, {"type": "null"}]}}, "required": ["v", "next"]}}, "$ref": "#/$defs/n"})
    t = '{"v": -1.5e3, "next": {"v": 0, "next": null}}'
    assert all(a.state(t[:n]) == 1 for n in range(len(t))) and a.state(t) == 2, [a.state(t[:n]) for n in range(len(t) + 1)]
    assert text_of("è".encode()) == "è" and text_of("è".encode()[:1]) == "\ufffd" and text_of(b"\xa8a") is None and text_of(b"\xe2\x28") is None
    f = Shape({"type": "object"})
    t = '{"a": [1, 2.5, {"b": "c"}], "d": {"e": true}}'
    assert all(f.state(t[:n]) == 1 for n in range(len(t))) and f.state(t) == 2
    print("shape.py: all as expected")


if __name__ == "__main__":
    _test()

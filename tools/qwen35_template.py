#!/usr/bin/env python3
"""qwen35_template.py 1.0.0 - makes the chat template of Qwen3.5-2B and 4B work behind Strata's server

  qwen35_template.py TOKENIZER_FOLDER        changes TOKENIZER_FOLDER/chat_template.jinja, keeps the first one as chat_template.jinja.orig

Two things differ from Qwen4's template:
  tools      the server hands over each tool without its {"type": "function", "function": ...} envelope. Qwen4's template puts it back, this one
             does not, and the model calls its tools badly: the 2B went from 2 to 4 right searches of 12 with the envelope
  thinking   the server says enable_thinking only when it is false; the 2B's template thinks only when it is told true, so it never would

Changelog
1.0.0 - 1 Jan 2027 - first version
"""
import pathlib
import re
import sys

p = pathlib.Path(sys.argv[1]) / "chat_template.jinja"
old = t = p.read_text()
t = t.replace("{{- tool | tojson }}", "{{- (tool if 'function' in tool else {'type': 'function', 'function': tool}) | tojson }}")
t = re.sub(r"enable_thinking is defined and enable_thinking is true", "enable_thinking is not defined or enable_thinking is true", t)
if t == old:
    sys.exit("nothing to change: already done, or another template")
p.with_suffix(".jinja.orig").write_text(old)
p.write_text(t)
print("changed", p)

[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-d9342b?logo=buymeacoffee&logoColor=white)](https://buymeacoffee.com/oscarcontatoengineering)
[![Donate via PayPal](https://img.shields.io/badge/Donate%20via%20PayPal-0070ba?logo=paypal&logoColor=white)](https://www.paypal.biz/OSCARCONTATO94)

# oce-pascal-llm-engine

![Version](https://img.shields.io/badge/version-0.1.0-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.x-76b900)
![License](https://img.shields.io/badge/license-MIT-green)

An LLM engine for NVIDIA **Pascal** cards with 24 GB (Tesla P40, `sm_61`). It runs **Qwen4-35B-A3B** and aims at three things: 8-bit
weights, one card, and three cards.

It starts from **q4e**, written by Megla123 in [Scream-P100](https://github.com/Megla123/Scream-P100), and goes its own way from there.
If this engine is useful to you, that author's work is the reason: see [NOTICE.md](NOTICE.md) and their
[Ko-fi](https://ko-fi.com/megla123).

**Status: experimental, version 0.1.0.** Measured on one machine.

| | State |
|---|---|
| Two cards, 4-bit and 6-bit experts | works (from q4e) |
| Two cards, **8-bit experts (Q8_0)** | works, added here |
| One card | planned |
| Three cards | planned |

## Numbers

Two Tesla P40 24 GB, one conversation, one run each, speeds seen by the client. Tokens per second:

| | llama.cpp, Q8_0 | this engine, UD-Q6_K_XL | this engine, Q8_0 |
|---|---:|---:|---:|
| Python module, temperature 0 | 39.8 | 135.5 | **124.7** |
| Italian prose, temperature 0 | 38.3 | 95.0 | **88.9** |
| Python with thinking, temperature 1 | 33.4 | 115.3 | **99.5** |
| A file written again with small changes | 35.6 | 247.2 | **238.1** |
| Reading a prompt of 104,611 tokens | 503 | 1,091 | **1,112** |

llama.cpp ran without speculative drafts; this engine uses them. The method, the limits and the quality checks are in
[docs/RESULTS.md](docs/RESULTS.md).

## Where the speed comes from

- **Both cards work on every layer.** Each holds half of every expert, instead of waiting for the other card's layers.
- **Drafts.** The model's own MTP layer and a look-up in the prompt propose the next tokens; the engine checks several at once.
- **Kernels for one model on one family of cards**, in 32-bit floats: a P40 has almost no 16-bit float speed.
- **The cards talk to each other directly** (P2P), and each step runs as one prepared CUDA graph.

## Use

See [docs/SETUP.md](docs/SETUP.md). What comes next is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Licence

MIT, see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

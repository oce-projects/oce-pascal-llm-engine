# Roadmap

What comes next, in order. Rule: a change goes in only with its speed measured and its answers checked against the version before it.

**Done so far:** eleven setups on this project's three engines, from one to three cards. All of them, with their numbers: [ALL_RESULTS](ALL_RESULTS.md).

## To do first: what 0.5.0 left open

Version 0.5.0 joins changes that were measured one by one. Built together, it gives the same answers as before with Qwen4, Qwen3.8-27B and
GPT-OSS 20B. These were **not started again** in the joined version:

- [ ] **Qwen3.6-35B-A3B** on two cards: its answers against 0.4.0's. The same program runs it on one card, and Ornith 1.5 35B.
- [ ] **Qwen3-Next-80B** on two cards: its answers against 0.4.0's. The same program runs Qwen3-Coder-Next.
- [ ] **Groot-19B-A3B** on two cards: its answers against the build that was measured.
- [ ] **GPT-OSS 120B** with `engine-oss` 0.2.0: speed and answers. Its numbers are of 0.1.1.
- [ ] **GPT-OSS 20B** writes the Python test at 88.0 tokens/s with 0.2.0 and at 94.7 with 0.1.1: find out why.

Until then, [version 0.4.0](https://github.com/oce-projects/oce-pascal-llm-engine/releases/tag/v0.4.0) is the one Qwen3.6 on two cards and Qwen3-Next were
measured with.

## Models to optimize

Each one gets the same work: measured with llama.cpp first, ported, answers checked, measured again with the same script, a line in
[GAINS](GAINS.md). **Original weights**: no fine-tunes, unless they are listed as models of their own.

| Order | Model | Cards | llama.cpp today (writing, tok/s) | What it takes | Draft model published |
|---:|---|---:|---:|---|---|
| 1 | Qwen3-Coder-30B-A3B, Q8_0 | 2 | 53.9 | `engine-oss` with other shapes: experts and attention only, no recurrent layers | yes, DFlash |
| 2 | Gemma 4 26B-A4B, Q8_0 | 2 | 46.7 | `engine-oss`, and a dense part beside the experts | yes, DFlash |
| 3 | Devstral Small 2 24B, Q8_0, dense | 2 | not measured | `engine-dense` without the recurrent layers | not looked for |
| 4 | Gemma 4 31B, Q8_0, dense | 2 | not measured | the same, with two kinds of attention | yes, DFlash |
| 5 | Nemotron 3.5 Lightning 30B-A3B, Q8_0 | 2 | not measured | new kernels for its recurrent layers (Mamba) | not looked for |
| 6 | Qwen3.5-122B-A10B, 3 or 4 bits | 3 | 27.0, a fine-tune at 3 bits | `engine-q4e` with another width, and a split in three | not looked for |
| 7 | Mistral 5 Nano 95B-A7B, MXFP4 | 2 | 33.7, on three cards | runs today on the original project's engine at 76.3; to bring here, with JSON schemas | not looked for |

**On one card**, for those who have a single P40:

| Order | Model | llama.cpp today (writing, tok/s) | What it takes |
|---:|---|---:|---|
| 1 | Gemma 4 26B-A4B, UD-Q4_K_XL | 52.7 | comes with the two-card port |
| 2 | GLM-4.7-Flash, UD-Q4_K_XL | 53.9 | new kernels: its attention is compressed (MLA) |
| 3 | MiniCPM5-15B-A2.5B, Q8_0 | 67.7 | `engine-oss` with 16 experts a token |
| 4 | LFM2.5-24B-A2B, UD-Q5_K_XL | 74.2 | new kernels: short convolutions. Read its licence first |

What the port takes is **a judgement from the files' headers, not a test**. No speed is promised. With one card there is nothing to divide:
expect less than with two. A model you would like to see here: [ask for it](../.github/ISSUE_TEMPLATE/model.yml).

## Models that run already, to finish

| Model | What is missing |
|---|---|
| Qwen3.6-35B-A3B | 169 of the 270 questions (98 of the first 101 were right) |
| Qwen3-Next-80B, Qwen3-Coder-Next, Ornith, Groot | the 270 questions |
| GPT-OSS 120B | version 0.2.0 of the engine and the DFlash drafts, tested on the 20B only; the 270 questions |
| GPT-OSS 20B | drafts behind the server; two cards behind the server; words compared with llama.cpp's; the 270 questions |
| Qwen3.8-27B | llama.cpp on the same test; a fairer split on three cards (one card has 2 of the 4 groups of heads); the 270 questions |
| Qwen3-Coder-Next | the DFlash draft model published for it; today it borrows the draft layer of Qwen3-Next |
| Qwen4, Qwen3.6, Qwen3.8 | the DFlash 2 draft models published for them, against the draft layers in their files |

## Models that read documents (OCR)

To make as fast as possible, in this order. What was measured, how, and what makes them slow: [OCR](OCR.md).

| Model | Today on a P40 | What to do | State |
|---|---|---|---|
| **Unlimited-OCR-2** (3B) | 102 s a page with the official code, **1.45 s** with 144 synthetic pages at the same time, 7.7 s on a real catalogue | an engine of its own: kernels for its experts, 8-bit weights, pages that enter and leave the batch | a prototype in PyTorch gives the numbers on the left |
| Its picture encoder | 0.27 s a page with 32-bit floats | its own kernels, beside the writing of the previous pages | not started |
| Unlimited-OCR (3B), the first version | 55 s a page with the official code | same shape: it should run on the same engine | not started |
| MiniCPM-V 4.5 (8B) | 40 tok/s, 36 s a page with Ollama | llama.cpp against Ollama first; then `engine-dense` | not started |
| Mistral Small 3.2 (24B) | with Ollama | `engine-dense`, two or three cards | not started |
| DeepSeek-OCR, GLM-OCR, Nanonets-OCR-s | tried in 2026 and left for their errors in Italian | nothing, unless a new version reads Italian | left out |

## The engines

| Next | Why | State |
|---|---|---|
| One card: the next turn of a conversation | 5.96 s against llama.cpp's 4.36: the only test where this project is slower | cause known, not worked on |
| One engine with a part a model | today a model's shape is chosen when the engine is built | `engine-common` holds the shared kernels: a start |
| Tesla P100 | the other large Pascal card | `engine-q4e` builds; needs the card |
| Numbers from other machines | everything was measured on one | [testers wanted](../benchmarks/README.md) |
| Several conversations at once | an agent often runs more than one | not measured with 8-bit weights |
| Images | Qwen4 and Qwen3.6 can look at them. `engine-q4e` has the path (`--vision`), inherited and off | the picture encoder runs on a P40: 1.33 s for an A4 page (36.3 s on the CPU); the engine itself not tried yet |
| PCIe x16 | the two main cards sit on x8 here | not tested |
| Tesla V100 32 GB | about 2.6 times the memory bandwidth of a P40 | idea; needs the cards, and kernels of its own |
| An installer | to do what [SETUP](SETUP.md) says | idea |

**Left out:** a third card for Qwen4, about 1.07 times on a bench ([why](EXPERIMENTS.md#three-cards)). For dense models a third card is in
use: they read all their weights for every token.

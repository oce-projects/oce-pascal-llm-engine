# Roadmap

What comes next, in order. Rule: a change goes in only with its speed measured and its answers checked against the version before it.

**Done so far:** eighteen setups that write text, from one to three cards, all with their numbers in [ALL_RESULTS](ALL_RESULTS.md), and one that reads pages: [OCR](OCR.md).
The last six are [small models for several conversations at once](SMALL_ENGINE.md), 0.7.0.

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
| done | Nemotron-Labs-Dory2.0-4B, 2 loops | 30.0 | 0.7.0, [`engine-small`](SMALL_ENGINE.md#dory-20-more-loops-for-hard-work-fewer-for-easy-work): loops chosen by each request |
| done | Nanbeige4.3-3B, Q8_0 | 33.3 | 0.9.0, [`engine-small`](SMALL_ENGINE.md#nanbeige43-the-same-layers-twice): six chats at a time, where llama.cpp runs out of memory |
| done | MiniCPM5-15B-A2.5B, Q4_K_M | 71.3 | 0.7.0, [`engine-small`](SMALL_ENGINE.md): several chats at a time |
| 3 | LFM2.5-24B-A2B, UD-Q5_K_XL | 74.2 | new kernels: short convolutions. Read its licence first |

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

The first one is done. What was measured and how: [OCR](OCR.md).

| Model | Today on a P40 | What to do | State |
|---|---|---|---|
| **Unlimited-OCR-2** (3B) | `engine-ocr`: 0.44 to 3.3 s a page; 102 s with the official code | see the next table | **runs**, 0.6.0 |
| Unlimited-OCR (3B), the first version | 55 s a page with the official code | same shape: it should run on the same engine | not started |
| MiniCPM-V 4.5 (8B) | 40 tok/s, 36 s a page with Ollama | llama.cpp against Ollama first; then `engine-dense` | not started |
| Mistral Small 3.2 (24B) | with Ollama | `engine-dense`, two or three cards | not started |
| DeepSeek-OCR, GLM-OCR, Nanonets-OCR-s | tried in 2026 and left for their errors in Italian | nothing, unless a new version reads Italian | left out |

What `engine-ocr` still needs:

| Next | Why |
|---|---|
| Fewer errors on crowded tables | one number in seven is missing or wrong on double pages with merged cells |
| A second reader | Qwen4 made up no code on 12 pages: it could read again only the pages that `engine-ocr` marks |
| Scans, photographs, handwriting | not tried: the documents of the tests come from clean PDFs |
| Faster attention | the largest part left of a step after the experts |
| More than one card | each could take its own pages |

## The engines

| Next | Why | State |
|---|---|---|
| One card: the next turn of a conversation | 5.96 s against llama.cpp's 4.36: the only test where this project is slower | cause known, not worked on |
| One card: reading Qwen4 faster, and longer conversations | asked by Riposte82 in [#1](https://github.com/oce-projects/oce-pascal-llm-engine/issues/1): with `Q4E_PF_INT=8` one P40 read 8,000 tokens at 474.7 tokens/s, Strata at 644.5 with another file | not started. First a ready configuration for Qwen4 on one card: today there is one for Qwen3.6 only |
| One engine with a part a model | today a model's shape is chosen when the engine is built | `engine-common` holds the shared kernels: a start |
| Tesla P100 | the other large Pascal card | `engine-q4e` builds; needs the card |
| Every Pascal card | each one as fast as it can go: [the list](PASCAL_CARDS.md) | [the first ones](../benchmarks/README.md#numbers-written-in-the-issues); [send yours](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3) |
| Several conversations at once | an agent often runs more than one | **done for small models** on one card, [`engine-small`](SMALL_ENGINE.md) |
| Several conversations at once on Qwen4 | the same, on the model in daily use | the base engine has it (`--batch N`), this project runs it with 1. To do: measure 2 and 4 on two P40, write its short kernels for several rows, find the memory: today the long context and the picture encoder take it |
| `engine-small`: experts asked for by two chats | reading them once, not once a chat | **done**, Ling-3.0-tiny and MiniCPM5-15B |
| `engine-small`: MiniCPM5's experts in the file's 5 and 6 bits | they go to 8 bits today: about 0.95 GB more on the card, computed from the sizes | not worked on |
| `engine-small`: Mellum2.1-12B, LFM2.5-8B, LFM3-1.7B, Minico-M2.1-1.7B, Spark-X2.6-4B, gemma-4-E4B | measured with llama.cpp only ([small models](SMALL_MODELS.md)) | none of them beat the models that run |
| Ajax-9B, Nemotron Cascade-3-30B-A3B | looked at on 2 January 2027 | not tried: the first is made from weights with the refusals taken out, and we try original weights only; the smallest file of the second, 18.09 GB, leaves no room for six chats beside the speech programs on our card |
| `engine-small`: Dory 2.0 drafting for itself with one loop | NVIDIA does it; here one loop takes 45% of the time of four, so the gain is small: an estimate, not tried | not worked on |
| `engine-small`: pictures | the Qwen3.5 models can see | **done** in 0.8.0 for the 2B and the 4B ([how](SMALL_ENGINE.md#pictures)); the eyes of the 9B are wider |
| `engine-small`: Nanbeige4.3-3B | 12 of 12 searches with llama.cpp, but one at a time: six together do not fit | **done** in 0.9.0, with keys in 8 bits: six at a time, 32 right of 36 in three rounds ([how](SMALL_ENGINE.md#nanbeige43-the-same-layers-twice)) |
| `engine-small`: Nanbeige4.3-3B reading faster | half of the reading time is attention over its 44 sets of keys: 42.8 ms a chunk and layer with 17,000 tokens | not worked on |
| `engine-small`: Inkling-2-Mini (26 billion parameters, experts) | tried on one P40 with [Scream-P100](https://github.com/Megla123/Scream-P100)'s engine for it: Python 33.7 tokens/s, one chat at a time, 32,768 positions, 17.1 GiB. With reasoning 44 of 50 small jobs, 7 of 8 renames in code among them, and 11 of 12 searches in 417 s | no port planned: the 4B models here are quicker and serve six chats |
| `engine-small`: keys in 8 bits for Ling-3.0-tiny and Dory 2.0 | half the memory for what was read, as the others have | not worked on |
| `engine-small`: MiniCPM5-15B reads long prompts as fast as with keys in 16 bits | 130,000 tokens at 352 tokens/s, they were 422 in 0.7.0 | not solved |
| Pictures for Qwen4 | an A4 page stops the other requests for about 6 s while the encoder looks at it | in daily use with Strata's encoder ([OCR](OCR.md#pictures-for-qwen4)); not tried with Qwen3.6 |
| PCIe x16 | the two main cards sit on x8 here | not tested |
| Tesla V100 32 GB | about 2.6 times the memory bandwidth of a P40 | idea; needs the cards, and kernels of its own |
| An installer | to do what [SETUP](SETUP.md) says | idea |

**Left out:** a third card for Qwen4, about 1.07 times on a bench ([why](EXPERIMENTS.md#three-cards)). For dense models a third card is in
use: they read all their weights for every token.

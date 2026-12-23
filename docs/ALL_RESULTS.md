# All results

<!-- written by tools/all_results.py from docs/data/*.json: change those, not this page -->

Every model, every version, every test, side by side: 11 setups on this project's engines and 1 on the original project's, 32 runs of the
speed test, 31 optimizations with their numbers. **In writing Python, 10 setups gained between 1.2 and 4.2 times over llama.cpp.**

Contents: [the big table](#the-big-table) · [gains, test by test](#gains-test-by-test) · [writing](#writing) · [reading](#reading) · [real work](#real-work) ·
[one, two, three cards](#one-two-and-three-cards) · [drafts](#drafts) · [long conversations](#long-conversations) · [version by version](#version-by-version) ·
[every optimization](#every-optimization) · [quality](#quality) · [memory](#memory) · [what is missing](#what-is-missing)

**How to read it.** *Before* is llama.cpp on the same cards with the same file, without drafts. *After* is this project's engine, with its drafts. Speeds are in
tokens per second. One machine (three Tesla P40), 22 and 23 December 2026, **one run each**: take differences below 5 % as none. A dash means: not measured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-writing-dark.svg">
  <img alt="Writing speed of every model, before and after" src="images/all-writing-light.svg">
</picture>

## The big table

One line a setup, fastest first. *Python* and *Edit* are writing speeds, *20k* and *60k* the speed of reading prompts of about 20,000 and 60,000 tokens.

| Model | Cards | Engine | Positions | Python: before | after | times | Edit: before | after | 20k: before | after | 60k: before | after | 24 real requests (s) | Valid JSON, after |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** | 2 | engine-q4e | 204,800 | 55.0 | **225** | **4.1** | 54.2 | 278 | 1,560 | 2,663 | 995 | 1,732 | - | 12 of 12 |
| **Groot-19B-A3B** | 2 | engine-q4e | 204,800 | 56.6 | **196.4** | **3.5** | 56.0 | 288 | 1,690 | 2,755 | 1,058 | 1,768 | 78.6 | 12 of 12 |
| **Ornith 1.5 35B** | 2 | engine-q4e | 204,800 | 53.6 | **195.2** | **3.6** | 53.7 | 270 | 1,527 | 2,658 | 992 | 1,727 | 80.4 | 12 of 12 |
| **Qwen4-35B-A3B** | 2 | engine-q4e | 204,800 | 39.8 | **168.8** | **4.2** | - | - | - | - | - | - | - | 12 of 12 |
| **Qwen3-Next-80B-A3B** | 2 | engine-q4e | 65,536 | 45.8 | **149.3** | **3.3** | 45.2 | 183.8 | 1,245 | 1,571 | 825 | 1,105 | - | 12 of 12 |
| **Qwen3.6-35B-A3B, one card** | 1 | engine-q4e | 131,072 | 57.6 | **147.7** | **2.6** | 56.2 | 189.8 | 881 | 1,343 | - | 862 | 158.2 | 12 of 12 |
| **Qwen3-Coder-Next** | 2 | engine-q4e | 65,536 | 43.8 | **143.6** | **3.3** | 44.7 | 182.8 | 1,210 | 1,493 | 807 | 1,068 | - | 12 of 12 |
| **GPT-OSS 120B** | 3 | engine-oss | 131,072 | 53.0 | **98.9** | **1.9** | 50.2 | 125.8 | 1,024 | 1,177 | 741 | 777 | 331 | 12 of 12 |
| **GPT-OSS 20B, one card** | 1 | engine-oss | 131,072 | 75.4 | **88.0** | **1.2** | 72.7 | 134.3 | 925 | 1,429 | - | 788 | 253 | 8 of 12 |
| **Mistral 5 Nano 95B-A7B** | 2 | engine-m5n of the original project | 131,072 | 33.7 | **76.3** | **2.3** | 32.1 | 105.8 | 512 | 1,075 | 384 | 1,049 | - | 0 of 12 |
| **Qwen3.8-27B, three cards** | 3 | engine-dense | 262,144 | - | **66.5** | - | - | 96.2 | - | 696 | - | 496 | 278 | 12 of 12 |
| **Qwen3.8-27B** | 2 | engine-dense | 131,072 | - | **57.4** | - | - | 79.5 | - | 580 | - | 433 | 323 | 11 of 12 |

- Mistral 5 Nano: llama.cpp on three cards, the engine (the original project's `engine-m5n`, not in this repository) on two.
- Qwen3.8-27B: llama.cpp was stopped before this test. On six short texts of another test it wrote 9.0 to 9.4 tokens/s on two cards ([drafts](#drafts)).
- Files, shapes and what each model lets the cards divide: [GAINS](GAINS.md). How to run each: [ENGINES](ENGINES.md).

## Gains, test by test

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-gains-dark.svg">
  <img alt="Gain of every model in every test, as a grid" src="images/all-gains-light.svg">
</picture>

| Model | Python | JavaScript | Italian | Thinking | Edit | Reading 20,000 | Reading 60,000 | Reading 130,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 4.24 | 5.31 | 2.77 | 3.71 | - | - | - | 4.66 |
| Qwen3.6-35B-A3B | 4.10 | 4.09 | 2.73 | 3.19 | 5.13 | 1.71 | 1.74 | 1.73 |
| Ornith 1.5 35B | 3.64 | 3.69 | 2.49 | 2.79 | 5.03 | 1.74 | 1.74 | 1.73 |
| Groot-19B-A3B | 3.47 | 3.93 | 3.38 | 2.63 | 5.15 | 1.63 | 1.67 | 1.68 |
| Qwen3-Coder-Next | 3.28 | 3.05 | 2.52 | 2.91 | 4.09 | 1.23 | 1.32 | - |
| Qwen3-Next-80B-A3B | 3.26 | 3.69 | 2.63 | 3.16 | 4.07 | 1.26 | 1.34 | - |
| Qwen3.6-35B-A3B, one card | 2.56 | 2.49 | 1.64 | 2.01 | 3.38 | 1.52 | - | - |
| Mistral 5 Nano 95B-A7B | 2.26 | 2.30 | 2.30 | 2.31 | 3.30 | 2.10 | 2.73 | - |
| GPT-OSS 120B | 1.87 | 2.07 | 1.96 | 1.85 | 2.51 | 1.15 | 1.05 | - |
| GPT-OSS 20B, one card | 1.17 | 1.25 | 1.15 | 1.11 | 1.85 | 1.54 | - | - |

Qwen4's reading was measured before with a prompt of 104,611 tokens and after with one of 129,705.

What the grid says:

- **Copying gains most.** An edit gains 4.7 times on average on `engine-q4e` with two cards, new Italian prose 2.8: the text to copy is a perfect draft.
- **Writing gains more than reading**: 3.7 against 1.5 times at 20,000 tokens, same models. llama.cpp reads in large batches too; it writes one token at a time.
- **Drafts make the difference.** The GPT-OSS rows, measured without a draft model, gain 1.5 times in Python; the models with a draft layer 3.7.

## Writing

All eight writing tests. Each cell: before → after. Temperature 0 unless the column says 1.

| Model | Python | Python, temperature 1 | JavaScript | JavaScript, temperature 1 | Italian | Italian, temperature 1 | Python, thinking | Edit of a file |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 55.0 → **225** | 56.2 → **204** | 55.0 → **225** | 56.4 → **213** | 55.1 → **150.5** | 56.3 → **141.2** | 55.9 → **178.2** | 54.2 → **278** |
| Groot-19B-A3B | 56.6 → **196.4** | 57.3 → **181.4** | 57.4 → **226** | 56.7 → **202** | 56.7 → **191.4** | 57.4 → **132.0** | 57.1 → **150.0** | 56.0 → **288** |
| Ornith 1.5 35B | 53.6 → **195.2** | 56.0 → **173.6** | 55.5 → **205** | 56.5 → **209** | 56.2 → **140.0** | 54.9 → **134.7** | 54.0 → **150.5** | 53.7 → **270** |
| Qwen3-Next-80B-A3B | 45.8 → **149.3** | 45.9 → **131.0** | 45.9 → **169.3** | 46.0 → **155.8** | 45.9 → **120.6** | 45.9 → **112.3** | 45.9 → **145.1** | 45.2 → **183.8** |
| Qwen3.6-35B-A3B, one card | 57.6 → **147.7** | 57.5 → **140.9** | 57.3 → **142.8** | 57.7 → **144.1** | 57.1 → **93.8** | 57.4 → **87.9** | 57.3 → **115.0** | 56.2 → **189.8** |
| Qwen3-Coder-Next | 43.8 → **143.6** | 43.4 → **120.0** | 45.5 → **138.9** | 46.0 → **135.4** | 45.6 → **115.0** | 45.5 → **102.7** | 45.5 → **132.2** | 44.7 → **182.8** |
| GPT-OSS 120B | 53.0 → **98.9** | 51.1 → **93.8** | 50.6 → **104.6** | 50.8 → **102.5** | 50.5 → **99.0** | 50.7 → **96.1** | 50.6 → **93.4** | 50.2 → **125.8** |
| GPT-OSS 20B, one card | 75.4 → **88.0** | 75.3 → **83.1** | 75.1 → **93.6** | 75.0 → **85.0** | 74.9 → **86.4** | 75.0 → **82.8** | 74.2 → **82.3** | 72.7 → **134.3** |
| Mistral 5 Nano 95B-A7B | 33.7 → **76.3** | 33.7 → **77.6** | 33.8 → **77.6** | 33.7 → **77.3** | 33.8 → **77.8** | 33.6 → **76.3** | 33.6 → **77.6** | 32.1 → **105.8** |
| Qwen3.8-27B, three cards | - → **66.5** | - → **61.0** | - → **74.3** | - → **73.9** | - → **39.7** | - → **37.0** | - → **58.2** | - → **96.2** |
| Qwen3.8-27B | - → **57.4** | - → **50.2** | - → **61.1** | - → **50.4** | - → **31.5** | - → **28.6** | - → **47.3** | - → **79.5** |

Qwen4's test is an earlier one with other names for its rows: [RESULTS](RESULTS.md#where-it-started-where-it-is).

## Reading

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-reading-dark.svg">
  <img alt="Reading speed by prompt length, one small chart a model" src="images/all-reading-light.svg">
</picture>

The longer the prompt, the slower a token: attention looks at everything before it. The panels have their own scales.

Seconds until the first token of the answer, before → after:

| Model | About 20,000 tokens | About 60,000 | About 130,000 | Next turn of a conversation, about 2,000 new tokens |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 12.1 → **7.6** | 60.0 → **34.4** | 215 → **124.0** | 3.56 → **3.11** |
| Groot-19B-A3B | 12.0 → **7.4** | 56.3 → **33.7** | 207 → **122.6** | 3.31 → **2.98** |
| Ornith 1.5 35B | 13.3 → **7.7** | 60.1 → **34.5** | 215 → **124.2** | 3.50 → **1.52** |
| Qwen3-Next-80B-A3B | 15.8 → **12.5** | 69.3 → **51.8** | 243 → **-** | 4.09 → **2.31** |
| Qwen3.6-35B-A3B, one card | 23.1 → **15.1** | - → **69.1** | - → **247** | 4.36 → **5.96** |
| Qwen3-Coder-Next | 16.2 → **13.1** | 70.9 → **53.5** | - → **-** | 4.19 → **2.45** |
| GPT-OSS 120B | 16.8 → **14.6** | 72.2 → **68.8** | - → **246** | 5.46 → **2.97** |
| GPT-OSS 20B, one card | 18.6 → **12.0** | - → **67.9** | - → **275** | 4.28 → **2.86** |
| Mistral 5 Nano 95B-A7B | 33.7 → **16.1** | 140.5 → **51.5** | - → **114.9** | - → **4.04** |
| Qwen3.8-27B, three cards | - → **29.2** | - → **120.1** | - → **395** | - → **4.81** |
| Qwen3.8-27B | - → **35.1** | - → **137.6** | - → **431** | - → **5.45** |

Slower than before: the next turn on **one card** (4.36 s with llama.cpp, 5.96 s here), where both halves of the engine share one processor.

## Real work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-real-dark.svg">
  <img alt="Seconds for 24 real requests, before and after" src="images/all-real-light.svg">
</picture>

24 requests that a coding agent made in earnest, with prompts from 8,000 to 58,000 tokens, asked again one after the other at temperature 0.
Most of each prompt is the one before, so the cache counts. The requests are private: only the times are published.

| Model | All requests (s) | First token, middle value (s) | Writing (tok/s) | Tool calls with valid arguments |
|---|---:|---:|---:|---:|
| Groot-19B-A3B | 174.8 → **78.6** | 1.55 → **0.67** | 51.1 → **210** | 25 of 26 → 25 of 26 |
| Ornith 1.5 35B | 192.7 → **80.4** | 1.66 → **0.74** | 49.8 → **204** | 28 of 31 → 31 of 32 |
| Qwen3.6-35B-A3B, one card | - → **158.2** | - → **1.24** | - → **131.7** | - → 28 of 30 |
| GPT-OSS 120B | 372 → **331** | 2.71 → **1.23** | 43.9 → **45.0** | 14 of 15 → 9 of 9 |
| GPT-OSS 20B, one card | - → **253** | - → **1.07** | - → **79.6** | - → 7 of 7 |
| Qwen3.8-27B, three cards | - → **278** | - → **1.71** | - → **74.7** | - → 38 of 41 |
| Qwen3.8-27B | - → **323** | - → **1.90** | - → **62.1** | - → 38 of 40 |
| Qwen3-Coder-Next | 210 → - | 2.24 → - | 43.1 → - | 29 of 29 → - |
| Qwen3-Coder-30B-A3B | 355 → - | 3.22 → - | 37.9 → - | 34 of 34 → - |

GPT-OSS thinks before it acts: it writes more and calls fewer tools, with both engines. The answers differ from engine to engine, so the times compare the work done, not the same text.

## One, two and three cards

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-cards-dark.svg">
  <img alt="Writing speed of the same model on one, two and three cards" src="images/all-cards-light.svg">
</picture>

| Model | One card | Two cards | Three cards | Times, for one card more | Test |
|---|---:|---:|---:|---:|---|
| GPT-OSS 20B inside the engine | 89.7 | 140.9 | - | 1.57 | three short texts, 60 tokens each, no drafts |
| Qwen3.6, 3-4 bits behind the server | 147.7 | 223 | - | 1.51 | Python module, drafts on |
| Qwen3.8-27B behind the server | - | 57.4 | 66.5 | 1.16 | Python module, drafts on |
| Qwen3.8-27B inside, no drafts | - | 19.9 | 25.9 | 1.30 | three short texts, 60 tokens each, no drafts |

- A **dense** model reads all its weights for every token, so a third card helps: without drafts Qwen3.8-27B goes from 19.9 to 26.0 tokens/s.
- With **experts** a token reads few weights. On Qwen4 a bench of the window gave 1.07 times for a third card, so `engine-q4e` stays at two ([why](EXPERIMENTS.md#three-cards)).
- A third card also gives room: GPT-OSS 120B does not fit on two.

## Drafts

A draft is a guess at the next tokens. One window checks several at once, and only the right ones stay, so **the text does not change**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-drafts-dark.svg">
  <img alt="GPT-OSS 20B without and with drafts" src="images/all-drafts-light.svg">
</picture>

| Text | Without (tok/s) | With (tok/s) | Times | Tokens a window | A window (ms) |
|---|---:|---:|---:|---:|---:|
| 5 tokens | 87.9 | **114.5** | 1.30 | 3.72 | 23.3 |
| 15 tokens | 87.9 | **125.5** | 1.43 | 4.32 | 25.2 |
| 10 tokens | 87.9 | **109.7** | 1.25 | 3.7 | 24.5 |
| 82 tokens | 87.6 | **117.7** | 1.34 | 4.19 | 26.4 |
| 4,163 tokens | 84.6 | **97.9** | 1.16 | 3.0 | 20.8 |
| 9,797 tokens | 81.2 | **115.4** | 1.42 | 4.23 | 26.7 |

The draft model is [DFlash](https://github.com/z-lab/dflash) by z-lab. One test, 23 December; not run behind the server yet, nor on GPT-OSS 120B. How often a draft was right, by its place in the window:

| Place | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS 20B, DFlash (277 windows) | 86.3 % | 90.8 % | 82.2 % | 97.8 % | 94.6 % | 89.2 % | 80.6 % |
| Qwen3.8-27B, two cards, draft layer (3,533 windows) | 74.1 % | 62.1 % | 54.7 % | 59.5 % | 77.5 % | 77.7 % | 67.0 % |
| Qwen3.8-27B, three cards, draft layer (3,573 windows) | 74.3 % | 64.3 % | 60.7 % | 62.6 % | 75.7 % | 77.8 % | 66.9 % |

Later places are tried only when the engine expects them to hold, so their share is high.

Qwen3.8-27B, a dense model, six texts of 60 tokens inside the engine (tokens per second):

| Setup | 6 tokens | 17 tokens | 11 tokens | 98 tokens | 4,553 tokens | 10,534 tokens |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp, two cards | 9.3 | 9.3 | 9.3 | 9.4 | 9.2 | 9.0 |
| engine-dense, two cards, no drafts | 19.9 | 19.9 | 19.9 | 19.9 | 19.7 | 19.4 |
| engine-dense, two cards, drafts | 54.2 | 77.3 | 52.7 | 54.4 | 51.5 | 50.6 |
| engine-dense, three cards, no drafts | 25.8 | 26.0 | 26.0 | 26.0 | 25.7 | 25.1 |
| engine-dense, three cards, drafts | 62.7 | 83.7 | 61.6 | 67.1 | 59.1 | 48.1 |

## Long conversations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-long-dark.svg">
  <img alt="Writing and reading speed of Qwen4 up to 977,004 tokens" src="images/all-long-light.svg">
</picture>

Qwen4 looks at 2,048 chosen positions, however long the conversation: at 977,004 tokens it still writes 127.3 tokens/s. All the words hidden in the texts were found ([RESULTS](RESULTS.md#qwen4-at-a-long-context)).

GPT-OSS looks at everything in half of its layers, so there the attention's own speed counts. Version 0.2.0 of `engine-oss` has a new one:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-depth-dark.svg">
  <img alt="GPT-OSS 20B by the length of the text, old and new attention" src="images/all-depth-light.svg">
</picture>

| Tokens in the text | Writing: 0.1.1 | 0.2.0 | Reading: 0.1.1 | 0.2.0 |
|---|---:|---:|---:|---:|
| 5 | 89.7 | **88.5** | 73.6 | 107.6 |
| 15 | 89.6 | **88.5** | 142.9 | 227 |
| 10 | 89.7 | **88.5** | 103.5 | 158.4 |
| 82 | 89.1 | **88.4** | 528 | 758 |
| 4,163 | 76.3 | **83.8** | 1,657 | 2,011 |
| 9,797 | 64.2 | **81.0** | 1,489 | 1,751 |
| 52,000 | 31.3 | **61.8** | 752 | 810 |

The kernel behind it, alone:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-attention-dark.svg">
  <img alt="Time of an attention layer, before and after" src="images/all-attention-light.svg">
</picture>

## Version by version

What each release brought, and the number that shows it.

| Version | Date | What it brought | In numbers |
|---|---|---|---|
| **0.1.0** | 22 Dec | Qwen4-35B-A3B with 8-bit weights on two Tesla P40, from q4e | Python 39.8 (llama.cpp) → 124.7 tok/s |
| **0.1.1** | 22 Dec | a record of the experts each token picks | no change of speed |
| **0.1.2** | 23 Dec | shorter kernels, exchange and sum in one launch | a window of 3 tokens: 19.46 → 16.05 ms |
| **0.1.3** | 23 Dec | conversations in shared pages, 8-bit reading | reading 22,549 tokens: 1,149 → 2,489 tok/s |
| **0.1.4** | 23 Dec | short reads, drafts chosen by measured chances | 40 requests: 238.1 → 231.1 s |
| **0.1.5** | 23 Dec | 16-bit reading, two rows a warp | 40 requests with 8-bit reading: 140.7 s |
| **0.1.6** | 23 Dec | results and experiments written down | no change of speed |
| **0.2.0** | 23 Dec | Apache 2.0, full documents, builds for the Tesla P100 | Python 168.8 tok/s, 4.2 times llama.cpp |
| **0.3.0** | 23 Dec | Qwen3.6-35B-A3B | Python 55.0 → 225.6 tok/s |
| **0.4.0** | 23 Dec | Qwen3-Next-80B-A3B, a million positions | Python 45.8 → 149.3 tok/s; 977,004 tokens held |
| **0.5.0** | not released | one card; two new engines: GPT-OSS and dense models; three cards; draft models; Ornith, Groot, Coder-Next | GPT-OSS 120B 53.0 → 98.9 tok/s; Qwen3.8-27B 66.5 on three cards |

Qwen4, from llama.cpp to 0.2.0:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img alt="Qwen4 with llama.cpp, version 0.1.0 and version 0.2.0" src="images/speed-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-window-dark.svg">
  <img alt="Time of a writing window by its tokens, version by version" src="images/all-window-light.svg">
</picture>

The same 40 recorded requests, version by version:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/requests-dark.svg">
  <img alt="Time of the same forty requests, version by version" src="images/requests-light.svg">
</picture>

| Version | All (s) | Reading (s) | Writing (tok/s) | Against the first |
|---|---:|---:|---:|---:|
| 0.1.3, first form | 245.8 | 179.0 | 126.1 | 1.00 times |
| 0.1.3 | 238.1 | 179.1 | 125.9 | 1.03 times |
| 0.1.4, first form | 232.3 | 177.6 | 134.9 | 1.06 times |
| 0.1.4 | 231.1 | 176.6 | 137.3 | 1.06 times |
| 0.1.5, f32 reading | 231.7 | 176.7 | 139.5 | 1.06 times |
| 0.1.5, 16-bit reading | 185.2 | 117.7 | 136.9 | 1.33 times |
| 0.1.5, 8-bit reading | 140.7 | 83.8 | 141.2 | 1.75 times |

## Every optimization

Each number is for **the part named**, not for the whole engine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-changes-dark.svg">
  <img alt="Gain of every optimization on its own part" src="images/all-changes-light.svg">
</picture>

| Optimization | Engine | Version | Measured on | Before | After | Times | Same bits |
|---|---|---|---|---:|---:|---:|---|
| Kept conversations in shared pages | engine-q4e | 0.1.3 | keeping them, over 40 requests | 9.40 s | 1.20 s | **7.83** | yes |
| New attention kernel, a window of 4 | engine-oss | 0.2.0 | one layer, 50,000 tokens to look at | 6,395 us | 949 us | **6.74** | no: rounding |
| The 64 best tokens found on the card | engine-q4e | 0.1.3 | 5 rows | 238 us | 49 us | **4.86** | yes |
| Attention over the whole context as a matrix product | engine-q4e | 0.3.0 | Qwen3.6 reading 129,667 tokens | 306 tok/s | 1,045 tok/s | **3.42** | no: rounding |
| Experts of 3 and 4 bits read in whole numbers | engine-q4e | 0.4.0 | Qwen3-Next reading 19,619 tokens | 480 tok/s | 1,571 tok/s | **3.27** | no: rounding |
| New attention kernel, a window of 1 | engine-oss | 0.2.0 | one layer, 10,534 tokens to look at | 391 us | 131.0 us | **2.98** | no: rounding |
| Drafts from the model's own draft layer | engine-dense | 0.3.0 | Qwen3.8-27B, mean of six texts, 2 cards | 19.8 tok/s | 56.8 tok/s | **2.87** | yes: the same words |
| Prompts read in 8-bit whole numbers | engine-q4e | 0.1.3 | 22,549 tokens | 1,149 tok/s | 2,489 tok/s | **2.17** | no: quality checked |
| Exchange and sum in one launch | engine-q4e | 0.1.2 | 3 tokens, one card | 9.10 us | 4.38 us | **2.08** | yes |
| The two together: writing deep in a text | engine-oss | 0.2.0 | GPT-OSS 20B after 52,000 tokens | 31.3 tok/s | 61.8 tok/s | **1.97** | no: rounding |
| Prompts read in 16-bit whole numbers | engine-q4e | 0.1.5 | 22,549 tokens | 1,149 tok/s | 1,870 tok/s | **1.63** | no: quality checked |
| The same behind the server: 24 real requests of an agent | engine-oss | 0.2.0 | GPT-OSS 20B, prompts of 15,801 to 44,908 tokens | 392 s | 253 s | **1.55** | no: rounding |
| Sums exchanged in 16 bits while reading | engine-oss | 0.1.1 | GPT-OSS 120B, 4,163 tokens, 3 cards | 900 tok/s | 1,365 tok/s | **1.52** | no: rounding |
| Reading in two halves, new product and attention | engine-dense | 0.2.0 | Qwen3.8-27B, 10,534 tokens, 2 cards | 439 tok/s | 640 tok/s | **1.46** | no: rounding |
| Shorter expert products in reading | engine-oss | 0.2.0 | GPT-OSS 20B, 52,000 tokens, gate and up | 13.41 s | 10.06 s | **1.33** | no: rounding |
| Drafts from a DFlash model | engine-oss | 0.2.0 | GPT-OSS 20B, mean of six texts | 86.2 tok/s | 113.4 tok/s | **1.32** | yes: the same words |
| A third card | engine-dense | 0.2.0 | Qwen3.8-27B, mean of six texts, no drafts | 19.8 tok/s | 25.8 tok/s | **1.30** | no: rounding |
| Short reads over the cards' own rows | engine-q4e | 0.1.4 | 114 tokens | 309 ms | 246 ms | **1.26** | yes |
| Copies in windows of 5, not of 16 | engine-q4e | 0.1.4 | a long copy | 205 tok/s | 250 tok/s | **1.22** | yes |
| Window kernels with less code | engine-q4e | 0.1.2 | a window of 3 tokens | 19.46 ms | 16.05 ms | **1.21** | yes |
| Both cards load at the same time | engine-q4e | 0.1.3 | loading Qwen4 | 200 s | 167 s | **1.20** | yes |
| An expert picked by several tokens read once | engine-q4e | 0.1.3 | a window of 5 tokens, one card | 19.52 ms | 18.53 ms | **1.05** | yes |
| No draft where the sampler would refuse it | engine-q4e | 0.1.4 | writing, recorded requests | 125.7 tok/s | 130.4 tok/s | **1.04** | yes |
| Two rows a warp in windows of 4 and 5 | engine-q4e | 0.1.5 | a window of 5 tokens | 20.94 ms | 20.39 ms | **1.03** | yes |
| The engine weighs each draft against its cost | engine-dense | 0.3.0 | Qwen3.8-27B, mean of the eight writing tests | 50.2 tok/s | 50.8 tok/s | **1.01** | yes: the same words |

**Tried and left out:**

| Idea | Measured on | Before | After | Times |
|---|---:|---:|---:|---:|
| The experts' down product read once too | a window of 5 tokens, one card | 18.53 ms | 20.07 ms | 0.92 |
| 16-bit whole numbers while writing | experts' down, 5 tokens | 57.3 us | 66.8 us | 0.86 |
| A third card for Qwen4 | a window of 3 tokens, bench | 18.73 ms | 17.56 ms | 1.07 |
| The recurrence four columns at a time (other bits) | one launch | 2,302 us | 2,143 us | 1.07 |
| Drafts from other conversations (simulated) | writing, recorded requests | 132.1 tok/s | 131.3 tok/s | 0.99 |
| The new attention kernel in reading | 2,048 tokens, 50,000 to look at | 263 ms | 310 ms | 0.85 |

The stories behind them: [EXPERIMENTS](EXPERIMENTS.md).

## Quality

Speed is worth nothing if the answers get worse. 270 questions with known answers, tools on, thinking on. Qwen4:

| Setup | Right, temperature 0 | Right, temperature 0.6 |
|---|---:|---:|
| llama.cpp Q8_0 | 264 of 270 | - |
| UD-Q6_K_XL | 260 of 270 | - |
| Q8_0, f32 reading | 262 of 270 | 261 of 270 |
| Q8_0, 16-bit reading | 260 of 270 | 265 of 270 |
| Q8_0, 8-bit reading | 260 of 270 | 262 of 270 |

Qwen3.6-35B-A3B: 98 right of the first 101 questions; the other 169 were not asked yet, so it has no score. **No other model was put through the questions.** For the others there are only word-by-word comparisons:

| Model | Texts compared | Same words | Where they differ |
|---|---:|---:|---|
| Qwen3.8-27B, two cards, 0.3.0 | 6 | 4 of 6, 60 words each | in two texts, once, where the two best words were nearly equal (0.04 apart or less in log-probability) |
| GPT-OSS 20B with drafts against without | 6 | 6 of 6, 200 words each | nowhere |
| GPT-OSS 20B against llama.cpp | - | not compared word by word | - |
| Qwen3.6-35B-A3B, 0.4.0 against 0.3.0 | 7 | 7 of 7 answers | nowhere |
| Qwen4-35B-A3B, two cards, 0.5.0 against 0.4.0 | 4 | 4 of 4 answers | nowhere |
| Qwen3.8-27B, two cards, built from 0.5.0 against the measured build | 6 | 6 of 6, with and without drafts | nowhere |
| GPT-OSS 20B, one card, built from 0.5.0 against the measured build | 6 | 6 of 6, 200 words each, with and without drafts | nowhere |

## Memory

GiB used on each card once the model is loaded, other programs of the machine taken off. A Tesla P40 has 24.

| Model | This project | llama.cpp |
|---|---:|---:|
| Qwen3.6-35B-A3B | 21.5 + 21.5 | - |
| Groot-19B-A3B | 13.2 + 13.2 | 12.7 + 11.4 |
| Ornith 1.5 35B | 21.5 + 21.5 | 21.5 + 18.6 |
| Qwen3-Next-80B-A3B | 21.5 + 21.5 | 21.9 + 19.2 |
| Qwen3.6-35B-A3B, one card | 22.9 | - |
| Qwen3-Coder-Next | 21.5 + 21.5 | 20.9 + 18.2 |
| GPT-OSS 20B, one card | 14.6 | - |
| Mistral 5 Nano 95B-A7B | 23.0 + 20.9 | 18.8 + 20.3 + 14.4 |
| Qwen3.8-27B, three cards | 19.1 + 13.9 + 13.9 | - |
| Qwen3.8-27B | 18.9 + 18.9 | - |

The engines fill the cards on purpose: what the model leaves is kept for conversations.

## What is missing

- **Quality** of every model but Qwen4.
- **More than one run** of each test, and any other machine: [send yours](../benchmarks/README.md).
- These models were measured with llama.cpp only, or not at all. They have no engine here yet:

| Model | Cards | llama.cpp: Python | Edit | 20,000 tokens read |
|---|---:|---:|---:|---:|
| GPT-OSS 20B, two cards | 2 | - | - | - |
| Qwen3-Coder-30B-A3B | 2 | 53.9 | 49.6 | 795 |
| Gemma 4 26B-A4B | 2 | 46.7 | - | - |
| Nemotron 3.5 Lightning 30B-A3B | 2 | - | - | - |
| Gemma 4 26B-A4B, one card | 1 | 52.7 | 49.9 | 644 |
| GLM-4.7-Flash, one card | 1 | 53.9 | 46.5 | - |
| LFM2.5-24B-A2B, one card | 1 | 74.2 | 73.3 | 1,368 |
| MiniCPM5-15B-A2.5B, one card | 1 | 67.7 | 65.4 | 776 |
| Gemma 4 31B | 2 | - | - | - |
| Devstral Small 2 24B | 2 | - | - | - |

The numbers for programs: [`runs.json`](data/runs.json), [`gains.json`](data/gains.json), [`results.json`](data/results.json), [`optimizations.json`](data/optimizations.json).

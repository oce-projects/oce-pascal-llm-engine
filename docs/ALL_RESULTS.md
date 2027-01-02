# All results

<!-- written by tools/all_results.py from docs/data/*.json: change those, not this page -->

Every model, every version, every test, side by side: 17 setups on this project's engines and 1 on the original project's, 48 runs of the
speed test, 44 optimizations with their numbers. **In writing Python, 16 setups gained between 1.2 and 4.2 times over llama.cpp.**

Contents: [at a glance](#at-a-glance) · [gains, test by test](#gains-test-by-test) · [writing](#writing) · [reading](#reading) · [real work](#real-work) ·
[one, two, three cards](#one-two-and-three-cards) · [drafts](#drafts) · [long conversations](#long-conversations) · [version by version](#version-by-version) ·
[every optimization](#every-optimization) · [quality](#quality) · [memory](#memory) · [what is missing](#what-is-missing)

**How to read it.** *Before* is llama.cpp on the same cards with the same file, without drafts. *After* is this project's engine, with its drafts. Speeds are in
tokens per second. One machine, 22 and 23 December 2026, 1 and 2 January 2027 for the small models, **one run each**: take differences below 5 % as none. A dash means: not measured.

The machine: three Tesla P40 24 GB on PCIe x8, Xeon E5-2699 v4, 128 GB of RAM, driver 580, CUDA 12.6 in a container. One conversation at a time. How to repeat the tests: [BENCHMARKS](BENCHMARKS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-writing-dark.svg">
  <img alt="Writing speed of every model, before and after" src="images/all-writing-light.svg">
</picture>

## At a glance

Writing a Python module, fastest first:

| Model | Cards | llama.cpp | This project | Times |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, one card | 1 | 98.3 | **244.9** | 2.5 |
| Qwen3.6-35B-A3B | 2 | 55.0 | **225.4** | 4.1 |
| Groot-19B-A3B | 2 | 56.6 | **196.4** | 3.5 |
| Ornith 1.5 35B | 2 | 53.6 | **195.2** | 3.6 |
| Qwen4-35B-A3B | 2 | 39.8 | **168.8** | 4.2 |
| Ling-3.0-tiny, one card | 1 | 95.5 | **168.1** | 1.8 |
| Qwen3-Next-80B-A3B | 2 | 45.8 | **149.3** | 3.3 |
| Qwen3.6-35B-A3B, one card | 1 | 57.6 | **147.7** | 2.6 |
| Qwen3-Coder-Next | 2 | 43.8 | **143.6** | 3.3 |
| Qwen3.5-4B, one card | 1 | 49.6 | **141.4** | 2.9 |
| FrogNano-4B, one card | 1 | 49.4 | **137.0** | 2.8 |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 1 | 72.3 | **102.3** | 1.4 |
| GPT-OSS 120B | 3 | 53.0 | **98.9** | 1.9 |
| GPT-OSS 20B, one card | 1 | 75.4 | **88.0** | 1.2 |
| Mistral 5 Nano 95B-A7B | 2 | 33.7 | **76.3** | 2.3 |
| Qwen3.8-27B, three cards | 3 | - | **66.5** | - |
| Qwen3.8-27B | 2 | - | **57.4** | - |
| Dory 2.0-4B, 2 loops, one card | 1 | 30.0 | **54.4** | 1.8 |

What each one ran on. *Positions*: the longest conversation it had room for. *Valid JSON*: answers that follow a schema.

| Model | Engine | Positions | Valid JSON |
|---|---|---:|---:|
| Qwen3.5-2B, one card | `engine-small` | 131,072 | 12 of 12 |
| Qwen3.6-35B-A3B | `engine-q4e` | 204,800 | 12 of 12 |
| Groot-19B-A3B | `engine-q4e` | 204,800 | 12 of 12 |
| Ornith 1.5 35B | `engine-q4e` | 204,800 | 12 of 12 |
| Qwen4-35B-A3B | `engine-q4e` | 204,800 | 12 of 12 |
| Ling-3.0-tiny, one card | `engine-small` | 131,072 | 12 of 12 |
| Qwen3-Next-80B-A3B | `engine-q4e` | 65,536 | 12 of 12 |
| Qwen3.6-35B-A3B, one card | `engine-q4e` | 131,072 | 12 of 12 |
| Qwen3-Coder-Next | `engine-q4e` | 65,536 | 12 of 12 |
| Qwen3.5-4B, one card | `engine-small` | 131,072 | 11 of 12 |
| FrogNano-4B, one card | `engine-small` | 131,072 | 12 of 12 |
| MiniCPM5-15B-A2.5B, 4 bits, one card | `engine-small` | 131,072 | 12 of 12 |
| GPT-OSS 120B | `engine-oss` | 131,072 | 12 of 12 |
| GPT-OSS 20B, one card | `engine-oss` | 131,072 | 8 of 12 |
| Mistral 5 Nano 95B-A7B | `engine-m5n` | 131,072 | 0 of 12 |
| Qwen3.8-27B, three cards | `engine-dense` | 262,144 | 12 of 12 |
| Qwen3.8-27B | `engine-dense` | 131,072 | 11 of 12 |
| Dory 2.0-4B, 2 loops, one card | `engine-small` | 131,072 | 12 of 12 |

- Mistral 5 Nano: llama.cpp on three cards, the engine (the original project's `engine-m5n`, not in this repository) on two.
- Qwen3.8-27B: llama.cpp was stopped before this test. On six short texts of another test it wrote 9.0 to 9.4 tokens/s on two cards ([drafts](#drafts)).
- Files, shapes and what each model lets the cards divide: [GAINS](GAINS.md). How to run each: [ENGINES](ENGINES.md).

## Gains, test by test

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-gains-dark.svg">
  <img alt="Gain of every model in every test, as a grid" src="images/all-gains-light.svg">
</picture>

Writing, times as fast:

| Model | Python | JavaScript | Italian | Thinking | Edit |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 4.24 | 5.31 | 2.77 | 3.71 | - |
| Qwen3.6-35B-A3B | 4.10 | 4.09 | 2.73 | 3.19 | 5.13 |
| Ornith 1.5 35B | 3.64 | 3.69 | 2.49 | 2.79 | 5.03 |
| Groot-19B-A3B | 3.47 | 3.93 | 3.38 | 2.63 | 5.15 |
| Qwen3-Coder-Next | 3.28 | 3.05 | 2.52 | 2.91 | 4.09 |
| Qwen3-Next-80B-A3B | 3.26 | 3.69 | 2.63 | 3.16 | 4.07 |
| Qwen3.5-4B, one card | 2.85 | 3.36 | 1.72 | 2.21 | 4.57 |
| FrogNano-4B, one card | 2.77 | 3.26 | 1.68 | 2.76 | 4.41 |
| Qwen3.6-35B-A3B, one card | 2.56 | 2.49 | 1.64 | 2.01 | 3.38 |
| Qwen3.5-2B, one card | 2.49 | 3.32 | 1.73 | 2.48 | 4.46 |
| Mistral 5 Nano 95B-A7B | 2.26 | 2.30 | 2.30 | 2.31 | 3.30 |
| GPT-OSS 120B | 1.87 | 2.07 | 1.96 | 1.85 | 2.51 |
| Dory 2.0-4B, 2 loops, one card | 1.81 | 1.88 | 1.70 | 1.87 | 5.04 |
| Ling-3.0-tiny, one card | 1.76 | 1.74 | 1.69 | 1.61 | 2.83 |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 1.41 | 1.52 | 1.40 | 1.47 | 3.12 |
| GPT-OSS 20B, one card | 1.17 | 1.25 | 1.15 | 1.11 | 1.85 |

Reading, times as fast, by the tokens of the prompt:

| Model | 20,000 | 60,000 | 130,000 |
|---|---:|---:|---:|
| Qwen4-35B-A3B | - | - | 4.66 |
| Qwen3.6-35B-A3B | 1.71 | 1.74 | 1.73 |
| Ornith 1.5 35B | 1.74 | 1.74 | 1.73 |
| Groot-19B-A3B | 1.63 | 1.67 | 1.68 |
| Qwen3-Coder-Next | 1.23 | 1.32 | - |
| Qwen3-Next-80B-A3B | 1.26 | 1.34 | - |
| Qwen3.5-4B, one card | 1.26 | 1.48 | 1.61 |
| FrogNano-4B, one card | 1.26 | 1.47 | 1.60 |
| Qwen3.6-35B-A3B, one card | 1.52 | - | - |
| Qwen3.5-2B, one card | 1.23 | 1.44 | 1.57 |
| Mistral 5 Nano 95B-A7B | 2.10 | 2.73 | - |
| GPT-OSS 120B | 1.15 | 1.05 | - |
| Dory 2.0-4B, 2 loops, one card | 1.24 | 1.19 | 1.16 |
| Ling-3.0-tiny, one card | 3.20 | 4.72 | - |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 1.78 | 2.01 | - |
| GPT-OSS 20B, one card | 1.54 | - | - |

Qwen4's reading was measured before with a prompt of 104,611 tokens and after with one of 129,705.

What the grid says:

- **Copying gains most.** An edit gains 4.7 times on average on `engine-q4e` with two cards, new Italian prose 2.8: the text to copy is a perfect draft.
- **Writing gains more than reading**: 3.7 against 1.5 times at 20,000 tokens, same models. llama.cpp reads in large batches too; it writes one token at a time.
- **Drafts make the difference.** The GPT-OSS rows, measured without a draft model, gain 1.5 times in Python; the models with a draft layer 3.7.

## Writing

All eight writing tests, llama.cpp → this project.

At temperature 0:

| Model | Python | JavaScript | Italian | Edit of a file |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, one card | 98.3 → **244.9** | 95.2 → **316.3** | 93.4 → **161.6** | 95.1 → **424.3** |
| Qwen3.6-35B-A3B | 55.0 → **225.4** | 55.0 → **225.1** | 55.1 → **150.5** | 54.2 → **278.0** |
| Groot-19B-A3B | 56.6 → **196.4** | 57.4 → **225.6** | 56.7 → **191.4** | 56.0 → **288.4** |
| Ornith 1.5 35B | 53.6 → **195.2** | 55.5 → **204.6** | 56.2 → **140.0** | 53.7 → **270.2** |
| Ling-3.0-tiny, one card | 95.5 → **168.1** | 102.2 → **177.5** | 91.3 → **154.1** | 99.4 → **281.4** |
| Qwen3-Next-80B-A3B | 45.8 → **149.3** | 45.9 → **169.3** | 45.9 → **120.6** | 45.2 → **183.8** |
| Qwen3.6-35B-A3B, one card | 57.6 → **147.7** | 57.3 → **142.8** | 57.1 → **93.8** | 56.2 → **189.8** |
| Qwen3-Coder-Next | 43.8 → **143.6** | 45.5 → **138.9** | 45.6 → **115.0** | 44.7 → **182.8** |
| Qwen3.5-4B, one card | 49.6 → **141.4** | 49.2 → **165.2** | 49.1 → **84.6** | 48.1 → **220.0** |
| FrogNano-4B, one card | 49.4 → **137.0** | 49.1 → **160.3** | 49.4 → **83.2** | 48.8 → **215.3** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 72.3 → **102.3** | 72.3 → **110.2** | 72.3 → **101.4** | 69.2 → **215.8** |
| GPT-OSS 120B | 53.0 → **98.9** | 50.6 → **104.6** | 50.5 → **99.0** | 50.2 → **125.8** |
| GPT-OSS 20B, one card | 75.4 → **88.0** | 75.1 → **93.6** | 74.9 → **86.4** | 72.7 → **134.3** |
| Mistral 5 Nano 95B-A7B | 33.7 → **76.3** | 33.8 → **77.6** | 33.8 → **77.8** | 32.1 → **105.8** |
| Qwen3.8-27B, three cards | - → **66.5** | - → **74.3** | - → **39.7** | - → **96.2** |
| Qwen3.8-27B | - → **57.4** | - → **61.1** | - → **31.5** | - → **79.5** |
| Dory 2.0-4B, 2 loops, one card | 30.0 → **54.4** | 30.9 → **58.0** | 29.0 → **49.3** | 30.4 → **153.1** |

At temperature 1:

| Model | Python | JavaScript | Italian | Python, thinking |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, one card | 98.0 → **226.7** | 97.3 → **321.8** | 95.3 → **156.9** | 97.8 → **242.8** |
| Qwen3.6-35B-A3B | 56.2 → **204.1** | 56.4 → **212.8** | 56.3 → **141.2** | 55.9 → **178.2** |
| Groot-19B-A3B | 57.3 → **181.4** | 56.7 → **201.9** | 57.4 → **132.0** | 57.1 → **150.0** |
| Ornith 1.5 35B | 56.0 → **173.6** | 56.5 → **209.1** | 54.9 → **134.7** | 54.0 → **150.5** |
| Ling-3.0-tiny, one card | 99.8 → **161.1** | 102.3 → **176.0** | 99.2 → **159.4** | 102.1 → **164.5** |
| Qwen3-Next-80B-A3B | 45.9 → **131.0** | 46.0 → **155.8** | 45.9 → **112.3** | 45.9 → **145.1** |
| Qwen3.6-35B-A3B, one card | 57.5 → **140.9** | 57.7 → **144.1** | 57.4 → **87.9** | 57.3 → **115.0** |
| Qwen3-Coder-Next | 43.4 → **120.0** | 46.0 → **135.4** | 45.5 → **102.7** | 45.5 → **132.2** |
| Qwen3.5-4B, one card | 49.7 → **131.4** | 49.5 → **158.2** | 49.0 → **83.3** | 49.3 → **108.9** |
| FrogNano-4B, one card | 49.2 → **135.3** | 49.5 → **151.6** | 49.5 → **80.7** | 49.3 → **136.0** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 71.2 → **101.7** | 72.5 → **114.7** | 72.3 → **100.0** | 71.7 → **105.7** |
| GPT-OSS 120B | 51.1 → **93.8** | 50.8 → **102.5** | 50.7 → **96.1** | 50.6 → **93.4** |
| GPT-OSS 20B, one card | 75.3 → **83.1** | 75.0 → **85.0** | 75.0 → **82.8** | 74.2 → **82.3** |
| Mistral 5 Nano 95B-A7B | 33.7 → **77.6** | 33.7 → **77.3** | 33.6 → **76.3** | 33.6 → **77.6** |
| Qwen3.8-27B, three cards | - → **61.0** | - → **73.9** | - → **37.0** | - → **58.2** |
| Qwen3.8-27B | - → **50.2** | - → **50.4** | - → **28.6** | - → **47.3** |
| Dory 2.0-4B, 2 loops, one card | 30.0 → **53.0** | 30.7 → **58.0** | 30.3 → **49.2** | 30.8 → **57.5** |

### Qwen4 from the start

Qwen4 had an earlier form of the test. Two cards, 8-bit weights; 0.2.0 reads prompts in 8 bits, and later versions give the same answers:

| Test | llama.cpp | 0.1.0 | 0.2.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| Python, temperature 0 (tok/s) | 39.8 | 124.7 | **168.8** | 4.2 |
| Python, temperature 1 | 39.2 | 118.7 | **156.9** | 4.0 |
| Italian, temperature 0 | 38.3 | 88.9 | **105.9** | 2.8 |
| Italian, temperature 1 | 31.7 | 90.6 | **103.0** | 3.2 |
| JavaScript, temperature 0 | 35.3 | 142.1 | **187.6** | 5.3 |
| JavaScript, temperature 1 | 34.1 | 128.5 | **184.3** | 5.4 |
| Python with thinking, temperature 1 | 33.4 | 99.5 | **123.8** | 3.7 |
| A file written again with small changes | 35.6 | 238.1 | **216.1** | 6.1 |
| Reading a long new prompt (tok/s) | 503 | 1,112 | **2,345** | 4.7 |
| Agent turn, about 2,000 new tokens (s) | 3.2 | 2.0 | **1.2** | 2.7 |

- JSON answers valid against a schema: 12 of 12, 12 of 12, 12 of 12.
- The long prompt has 104,611 tokens in the first two columns and 129,705 in the third; the file written again changed too: the test takes both from this repository.
- With drafts of its own llama.cpp went from 38.8 to 44.8 tokens/s in another test (4 December 2026, eight short answers with tools, three P40, a fine-tune of the model).

## Reading

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-reading-dark.svg">
  <img alt="Reading speed by prompt length, one small chart a model" src="images/all-reading-light.svg">
</picture>

The longer the prompt, the slower a token: attention looks at everything before it. The panels have their own scales.

Tokens per second, llama.cpp → this project, by the tokens of the prompt:

| Model | About 20,000 | About 60,000 | About 130,000 |
|---|---:|---:|---:|
| Qwen3.5-2B, one card | 3,362 → **4,120** | 1,838 → **2,648** | 1,050 → **1,652** |
| Qwen3.6-35B-A3B | 1,560 → **2,663** | 995 → **1,732** | 604 → **1,045** |
| Groot-19B-A3B | 1,690 → **2,755** | 1,058 → **1,768** | 628 → **1,058** |
| Ornith 1.5 35B | 1,527 → **2,658** | 992 → **1,727** | 603 → **1,044** |
| Ling-3.0-tiny, one card | 1,084 → **3,473** | 369 → **1,741** | - |
| Qwen3-Next-80B-A3B | 1,245 → **1,571** | 825 → **1,105** | 511 → - |
| Qwen3.6-35B-A3B, one card | 881 → **1,343** | - → **862** | - → **525** |
| Qwen3-Coder-Next | 1,210 → **1,493** | 807 → **1,068** | - |
| Qwen3.5-4B, one card | 1,360 → **1,719** | 717 → **1,058** | 403 → **648** |
| FrogNano-4B, one card | 1,366 → **1,725** | 720 → **1,059** | 403 → **647** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 880 → **1,567** | 348 → **699** | - → **352** |
| GPT-OSS 120B | 1,024 → **1,177** | 741 → **777** | - → **485** |
| GPT-OSS 20B, one card | 925 → **1,429** | - → **788** | - → **434** |
| Mistral 5 Nano 95B-A7B | 512 → **1,075** | 384 → **1,049** | - → **1,052** |
| Qwen3.8-27B, three cards | - → **696** | - → **496** | - → **328** |
| Qwen3.8-27B | - → **580** | - → **433** | - → **301** |
| Dory 2.0-4B, 2 loops, one card | 1,020 → **1,261** | 677 → **802** | 431 → **502** |

Seconds until the first token of the answer. *Next turn*: a conversation goes on with about 2,000 new tokens.

| Model | About 20,000 | About 60,000 | About 130,000 | Next turn |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, one card | 4.9 → **4.0** | 32.6 → **22.6** | 124.0 → **78.8** | 1.65 → **1.10** |
| Qwen3.6-35B-A3B | 12.1 → **7.6** | 60.0 → **34.4** | 215.0 → **124.0** | 3.56 → **3.11** |
| Groot-19B-A3B | 12.0 → **7.4** | 56.3 → **33.7** | 206.5 → **122.6** | 3.31 → **2.98** |
| Ornith 1.5 35B | 13.3 → **7.7** | 60.1 → **34.5** | 215.0 → **124.2** | 3.50 → **1.52** |
| Ling-3.0-tiny, one card | 15.5 → **4.8** | 164.5 → **34.9** | - | 7.22 → **1.75** |
| Qwen3-Next-80B-A3B | 15.8 → **12.5** | 69.3 → **51.8** | 243.4 → - | 4.09 → **2.31** |
| Qwen3.6-35B-A3B, one card | 23.1 → **15.1** | - → **69.1** | - → **246.8** | 4.36 → **5.96** |
| Qwen3-Coder-Next | 16.2 → **13.1** | 70.9 → **53.5** | - | 4.19 → **2.45** |
| Qwen3.5-4B, one card | 12.2 → **9.6** | 83.5 → **56.6** | 323.0 → **200.7** | 3.94 → **2.63** |
| FrogNano-4B, one card | 12.1 → **9.6** | 83.2 → **56.6** | 322.6 → **201.2** | 3.85 → **2.97** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 18.0 → **10.1** | 157.9 → **78.5** | - → **349.8** | 6.98 → **3.73** |
| GPT-OSS 120B | 16.8 → **14.6** | 72.2 → **68.8** | - → **246.0** | 5.46 → **2.97** |
| GPT-OSS 20B, one card | 18.6 → **12.0** | - → **67.9** | - → **274.6** | 4.28 → **2.86** |
| Mistral 5 Nano 95B-A7B | 33.7 → **16.1** | 140.5 → **51.5** | - → **114.9** | - → **4.04** |
| Qwen3.8-27B, three cards | - → **29.2** | - → **120.1** | - → **394.7** | - → **4.81** |
| Qwen3.8-27B | - → **35.1** | - → **137.6** | - → **430.8** | - → **5.45** |
| Dory 2.0-4B, 2 loops, one card | 16.0 → **12.9** | 87.3 → **73.6** | 298.8 → **256.5** | 4.01 → **3.43** |

Slower than before: the next turn on **one card** (4.36 s with llama.cpp, 5.96 s here), where both halves of the engine share one processor.

### Three ways to read a prompt

Qwen4 on two cards. While it reads, `engine-q4e` can keep its activations in floats or in whole numbers; the weights stay the same. *New prompt*: one of 22,549 tokens. *Recorded*: nine of real use.

| Activations | New prompt (tok/s) | Recorded (tok/s) | Mean -log p | Likeliest right |
|---|---:|---:|---:|---:|
| 32-bit floats | 1,149 | 1,162 | 2.60198 | 66.58 % |
| 16 bits (`dp2a`) | 1,870 | 1,786 | 2.60093 | 66.49 % |
| 8 bits (`dp4a`) | 2,489 | 2,236 | 2.61022 | 66.49 % |

The last two columns, how well the model foresees the next token, come from 3,456 scored tokens. The noise of the mean is about 0.02: the three cannot be told apart.

## Real work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-real-dark.svg">
  <img alt="Seconds for 24 real requests, before and after" src="images/all-real-light.svg">
</picture>

24 requests that a coding agent made in earnest, with prompts from 8,000 to 58,000 tokens, asked again one after the other at temperature 0.
Most of each prompt is the one before, so the cache counts. The requests are private: only the times are published.

llama.cpp → this project. *First token*: the middle value. *Right calls*: calls of a tool with valid arguments, in this project.

| Model | All 24 (s) | First token (s) | Writing (tok/s) | Right calls |
|---|---:|---:|---:|---:|
| Groot-19B-A3B | 174.8 → **78.6** | 1.55 → **0.67** | 51.1 → **210.2** | 25 of 26 |
| Ornith 1.5 35B | 192.7 → **80.4** | 1.66 → **0.74** | 49.8 → **203.5** | 31 of 32 |
| Qwen3.6-35B-A3B, one card | - → **158.2** | - → **1.24** | - → **131.7** | 28 of 30 |
| GPT-OSS 120B | 371.6 → **331.3** | 2.71 → **1.23** | 43.9 → **45.0** | 9 of 9 |
| GPT-OSS 20B, one card | - → **253.0** | - → **1.07** | - → **79.6** | 7 of 7 |
| Qwen3.8-27B, three cards | - → **277.5** | - → **1.71** | - → **74.7** | 38 of 41 |
| Qwen3.8-27B | - → **323.3** | - → **1.90** | - → **62.1** | 38 of 40 |

With llama.cpp the right calls were 25 of 26 (Groot-19B-A3B), 28 of 31 (Ornith 1.5 35B), 14 of 15 (GPT-OSS 120B), 29 of 29 (Qwen3-Coder-Next), 34 of 34 (Qwen3-Coder-30B-A3B). Two models did this test with llama.cpp only: Qwen3-Coder-Next, 210 s in all, 2.24 s to the first token, 43.1 tokens/s; Qwen3-Coder-30B-A3B, 355 s in all, 3.22 s to the first token, 37.9 tokens/s.

GPT-OSS thinks before it acts: it writes more and calls fewer tools, with both engines. The answers differ from engine to engine, so the times compare the work done, not the same text.

## One, two and three cards

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-cards-dark.svg">
  <img alt="Writing speed of the same model on one, two and three cards" src="images/all-cards-light.svg">
</picture>

| Model | One card | Two | Three | Times |
|---|---:|---:|---:|---:|
| GPT-OSS 20B inside the engine | 89.7 | 140.9 | - | 1.57 |
| Qwen3.6, 3-4 bits behind the server | 147.7 | 223 | - | 1.51 |
| Qwen3.8-27B behind the server | - | 57.4 | 66.5 | 1.16 |
| Qwen3.8-27B inside, no drafts | - | 19.9 | 25.9 | 1.30 |

*Times*: for one card more. The tests: GPT-OSS 20B inside the engine, three short texts, 60 tokens each, no drafts; Qwen3.6, 3-4 bits behind the server, Python module, drafts on; Qwen3.8-27B behind the server, Python module, drafts on; Qwen3.8-27B inside, no drafts, three short texts, 60 tokens each, no drafts.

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

| Place | GPT-OSS 20B, DFlash (277 windows) | Qwen3.8-27B, two cards, draft layer (3,533 windows) | Qwen3.8-27B, three cards, draft layer (3,573 windows) |
|---:|---:|---:|---:|
| 1 | 86.3 % | 74.1 % | 74.3 % |
| 2 | 90.8 % | 62.1 % | 64.3 % |
| 3 | 82.2 % | 54.7 % | 60.7 % |
| 4 | 97.8 % | 59.5 % | 62.6 % |
| 5 | 94.6 % | 77.5 % | 75.7 % |
| 6 | 89.2 % | 77.7 % | 77.8 % |
| 7 | 80.6 % | 67.0 % | 66.9 % |

Later places are tried only when the engine expects them to hold, so their share is high.

Qwen3.8-27B, a dense model, six texts of 60 tokens inside the engine (tokens per second):

| Text | llama.cpp, two cards | Two cards | Two, drafts | Three cards | Three, drafts |
|---|---:|---:|---:|---:|---:|
| 6 tokens | 9.3 | 19.9 | 54.2 | 25.8 | 62.7 |
| 17 tokens | 9.3 | 19.9 | 77.3 | 26.0 | 83.7 |
| 11 tokens | 9.3 | 19.9 | 52.7 | 26.0 | 61.6 |
| 98 tokens | 9.4 | 19.9 | 54.4 | 26.0 | 67.1 |
| 4,553 tokens | 9.2 | 19.7 | 51.5 | 25.7 | 59.1 |
| 10,534 tokens | 9.0 | 19.4 | 50.6 | 25.1 | 48.1 |

## Long conversations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-long-dark.svg">
  <img alt="Writing and reading speed of Qwen4 up to 977,004 tokens" src="images/all-long-light.svg">
</picture>

Qwen4 looks at 2,048 chosen positions, however long the conversation: at 977,004 tokens it still writes 127.3 tokens/s. All the words hidden in the texts were found.

Room for 524,288 tokens, one conversation that grows:

| Tokens in it | New ones | Reading (tok/s) | Writing (tok/s) | Hidden words found |
|---:|---:|---:|---:|---:|
| 42,936 | 42,936 | 2,510.7 | 161.0 | 1 of 1 |
| 228,540 | 185,058 | 2,178.4 | 156.8 | 2 of 2 |
| 334,437 | 105,342 | 1,757.9 | 151.8 | 3 of 3 |

Room for 1,048,576, a first conversation:

| Tokens in it | New ones | Reading (tok/s) | Writing (tok/s) | Hidden words found |
|---:|---:|---:|---:|---:|
| 233,635 | 233,635 | 2,222.2 | 147.1 | 1 of 1 |
| 483,116 | 248,935 | 1,591.4 | 156.3 | 2 of 2 |

and a second one beside it:

| Tokens in it | New ones | Reading (tok/s) | Writing (tok/s) | Hidden words found |
|---:|---:|---:|---:|---:|
| 467,636 | 467,636 | 1,874.3 | 135.4 | 1 of 1 |
| 977,004 | 508,822 | 994.1 | 127.3 | 2 of 2 |

- Finding a word is an easy test: how well the model reasons over a million tokens was not measured. One run each.
- Reading the last 508,822 tokens took 511.9 s. The next question, with the conversation kept, was answered after 3.41 s.
- The million positions take 22,061 and 24,215 MiB of the 24,576 of each card, with a part of the conversation in RAM. The container had 100 GB; the least it needs was not measured. Settings: [`p40-2x-q8-1m.json`](../configs/p40-2x-q8-1m.json).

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
| **0.1.0** | 22 Dec | Qwen4-35B-A3B with 8-bit weights on two Tesla P40, from q4e | Python 39.8 (llama.cpp) → 124.7 tok/s |
| **0.1.1** | 22 Dec | a record of the experts each token picks | no change of speed |
| **0.1.2** | 23 Dec | shorter kernels, exchange and sum in one launch | a window of 3 tokens: 19.46 → 16.05 ms |
| **0.1.3** | 23 Dec | conversations in shared pages, 8-bit reading | reading 22,549 tokens: 1,149 → 2,489 tok/s |
| **0.1.4** | 23 Dec | short reads, drafts chosen by measured chances | 40 requests: 238.1 → 231.1 s |
| **0.1.5** | 23 Dec | 16-bit reading, two rows a warp | 40 requests with 8-bit reading: 140.7 s |
| **0.1.6** | 23 Dec | results and experiments written down | no change of speed |
| **0.2.0** | 23 Dec | Apache 2.0, full documents, builds for the Tesla P100 | Python 168.8 tok/s, 4.2 times llama.cpp |
| **0.3.0** | 23 Dec | Qwen3.6-35B-A3B | Python 55.0 → 225.6 tok/s |
| **0.4.0** | 23 Dec | Qwen3-Next-80B-A3B, a million positions | Python 45.8 → 149.3 tok/s; 977,004 tokens held |
| **0.5.0** | 23 Dec | one card; two new engines: GPT-OSS and dense models; three cards; draft models; Ornith, Groot, Coder-Next | GPT-OSS 120B 53.0 → 98.9 tok/s; Qwen3.8-27B 66.5 on three cards |
| **0.5.1** | 23 Dec | one page of results, tables that fit the page | no change of speed |
| **0.5.2** | 30 Dec | the models that read documents, measured and listed ([OCR](OCR.md)) | no change of speed |
| **0.6.0** | 30 Dec | a new engine that reads pages, `engine-ocr`: Unlimited-OCR-2 on one card ([OCR](OCR.md)) | 0.93 s a page in detailed mode, 0.44 in base mode, 144 pages together; 102 with the official code |
| **0.7.0** | 1 Jan | small models on one card for several chats at a time: a new engine, `engine-small`, and eleven models measured ([small models](SMALL_MODELS.md)) | FrogNano-4B, six chats: 172.6 (llama.cpp) → 249.2 tok/s in all |
| **0.8.0** | 1 Jan | `engine-small` sees pictures, and keeps keys in 8 bits ([more](SMALL_ENGINE.md#pictures)) | Qwen3.5-4B, six chats: room for 268,288 → 542,720 positions in the same memory |
| **0.8.1** | 1 Jan | three more small models on `engine-small`; drafts that do not stop any more ([more](SMALL_ENGINE.md#the-price-of-a-step)) | OpenFrogNano-4B, six chats: 250.8 tok/s in all |
| **0.8.2** | 2 Jan | the last small models measured; one engine for two levels of helpers ([more](SMALL_ENGINE.md#two-levels-of-helpers-from-one-engine)) | MiniCPM5-15B without reasoning: 83 of 83 quick jobs (no renames in code), 1.30 s each, six at a time |
| **0.8.3** | 2 Jan | Q5_K and Q6_K experts read in whole numbers, by Martinedo ([more](EXPERIMENTS.md#q5_k-and-q6_k)) | 64,000 tokens read at 1,139 → 2,340 tok/s, on their two P40 |
| **0.8.4** | 2 Jan | every Pascal card in one list, tested or not ([more](PASCAL_CARDS.md)); a Quadro P4200 measured | Qwen3.5-4B on the Quadro P4200: Python 55.3 (llama.cpp) → 79.4 tok/s |
| **0.9.0** | 2 Jan | Nanbeige4.3-3B on `engine-small`, six chats at a time ([more](SMALL_ENGINE.md#nanbeige43-the-same-layers-twice)) | six chats in all: 132.4 (llama.cpp) → 184.1 tok/s; six agents reading: 317.7 → 70.2 s |
| **0.9.1** | 2 Jan | SmolSwarm-9B and Marlin-4B measured ([more](SMALL_MODELS.md)); `graft_draft.py` corrected | quick jobs right: 83 and 82 of 83; searches 5 and 3 of 24 |
| **0.9.2** | 2 Jan | The first full report from another machine ([table](../benchmarks/README.md)); reports leave out host names; `VERSION` corrected | two other P40, Qwen4 in 4 bits: Python 125.2 tok/s |
| **0.9.3** | 2 Jan | Lumine2-EN and Minico-M2.1-1.7B measured; SmolSwarm-9B and Marlin-4B against llama.cpp ([more](SMALL_MODELS.md)) | Marlin-4B, Python: 49.8 (llama.cpp) → 154.9 tok/s; SmolSwarm-9B: 29.5 → 40.2 |

Qwen4, from llama.cpp to 0.2.0:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img alt="Qwen4 with llama.cpp, version 0.1.0 and version 0.2.0" src="images/speed-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-window-dark.svg">
  <img alt="Time of a writing window by its tokens, version by version" src="images/all-window-light.svg">
</picture>

| Milliseconds a window, by its tokens | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| 0.1.1 (bench) | 12.85 | 16.31 | 19.46 | 23.15 | 26.42 |
| 0.1.2 (bench) | 11.25 | 13.54 | 16.05 | 19.11 | 22.20 |
| 0.1.3 (log) | 11.70 | 13.91 | 16.11 | 18.47 | 21.08 |
| 0.1.4 (log) | 11.53 | 13.73 | 15.91 | 18.22 | 20.94 |
| 0.1.5 (log) | 11.51 | 13.70 | 15.89 | 18.19 | 20.39 |

(bench): the engine's own bench. (log): middle values of the engine's log over the same questions.

The same 40 recorded requests, version by version: 1,565,290 prompt tokens, about 194,000 of them read, the rest kept from earlier requests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/requests-dark.svg">
  <img alt="Time of the same forty requests, version by version" src="images/requests-light.svg">
</picture>

| Version | All (s) | Reading (s) | Writing (tok/s) | Against the first |
|---|---:|---:|---:|---:|
| 0.1.3, first form | 245.8 | 179.0 | 126.1 | 1.00 times |
| 0.1.3 | 238.1 | 179.1 | 125.9 | 1.03 times |
| 0.1.4, first form | 232.3 | 177.6 | 134.9 | 1.06 times |
| 0.1.4 | 231.1 | 176.6 | 137.3 | 1.06 times |
| 0.1.5, f32 reading | 231.7 | 176.7 | 139.5 | 1.06 times |
| 0.1.5, 16-bit reading | 185.2 | 117.7 | 136.9 | 1.33 times |
| 0.1.5, 8-bit reading | 140.7 | 83.8 | 141.2 | 1.75 times |

0.1.4 and 0.1.5 with f32 reading give the same 40 answers. With 16-bit and 8-bit reading the answers, and how many tokens they have, differ.

### First ports

How a model ran the day it was ported, and in the version that released it. Tokens per second.

| Qwen3.6-35B-A3B, two cards | llama.cpp | First port | 0.3.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| Python, temperature 0 | 55.0 | 224.5 | **225.6** | 4.10 |
| Python, temperature 1 | 56.2 | 215.6 | **215.8** | 3.84 |
| Italian, temperature 0 | 55.1 | 149.5 | **150.4** | 2.73 |
| Italian, temperature 1 | 56.3 | 138.8 | **137.9** | 2.45 |
| JavaScript, temperature 0 | 55.0 | 223.9 | **225.9** | 4.11 |
| JavaScript, temperature 1 | 56.4 | 219.6 | **215.5** | 3.82 |
| Python with thinking | 55.9 | 161.4 | **175.4** | 3.14 |
| A file written again with small changes | 54.2 | 272.4 | **279.6** | 5.16 |
| Reading 20,328 tokens | 1,560.4 | 1,368.7 | **2,662.1** | 1.71 |
| Reading 27,680 tokens | 1,290.2 | 1,100.6 | **2,336.0** | 1.81 |
| Reading 59,611 tokens | 994.9 | 616.5 | **1,730.7** | 1.74 |
| Reading 129,667 tokens | 603.9 | 305.6 | **1,044.9** | 1.73 |

| Qwen3-Next-80B-A3B, two cards | llama.cpp | First port | 0.4.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| Python, temperature 0 | 45.8 | 150.9 | **149.3** | 3.26 |
| Python, temperature 1 | 45.9 | 142.3 | **131.0** | 2.85 |
| Italian, temperature 0 | 45.9 | 122.0 | **120.6** | 2.63 |
| Italian, temperature 1 | 45.9 | 116.1 | **112.3** | 2.45 |
| JavaScript, temperature 0 | 45.9 | 168.8 | **169.3** | 3.69 |
| JavaScript, temperature 1 | 46.0 | 161.3 | **155.8** | 3.39 |
| Python with thinking | 45.9 | 123.2 | **145.1** | 3.16 |
| A file written again with small changes | 45.2 | 183.7 | **183.8** | 4.07 |
| Reading 19,619 tokens | 1,245.0 | 479.9 | **1,571.1** | 1.26 |
| Reading 26,658 tokens | 1,063.1 | 464.6 | **1,430.5** | 1.35 |
| Reading 57,207 tokens | 825.2 | 423.1 | **1,104.6** | 1.34 |

Between the two columns: for Qwen3.6 [attention as a matrix product](EXPERIMENTS.md#attention-over-the-whole-context), for Qwen3-Next [whole-number reading](EXPERIMENTS.md#experts-of-3-and-4-bits-read-in-whole-numbers).

## Every optimization

Each number is for **the part named**, not for the whole engine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/all-changes-dark.svg">
  <img alt="Gain of every optimization on its own part" src="images/all-changes-light.svg">
</picture>

**The answers stay the same, bit by bit or word by word:**

| Optimization | Version | Measured on | Before → after | Times |
|---|---|---|---:|---:|
| Kept conversations in shared pages | q4e 0.1.3 | keeping them, over 40 requests | 9.40 → 1.20 s | **7.83** |
| The 64 best tokens found on the card | q4e 0.1.3 | 5 rows | 238 → 49 us | **4.86** |
| Drafts from the model's own draft layer | dense 0.3.0 | Qwen3.8-27B, mean of six texts, 2 cards | 19.8 → 56.8 tok/s | **2.87** |
| Exchange and sum in one launch | q4e 0.1.2 | 3 tokens, one card | 9.10 → 4.38 us | **2.08** |
| Four sums with 6 shuffles, not 20 | small 0.7.0 | a recurrent layer, reading 2,048 tokens | 4.21 → 2.66 ms | **1.58** |
| An expert read once for up to 4 chats, 2 rows a warp | small 0.7.0 | six chats with MiniCPM5-15B | 217.7 → 294.2 tok/s | **1.35** |
| Drafts from a DFlash model | oss 0.2.0 | GPT-OSS 20B, mean of six texts | 86.2 → 113.4 tok/s | **1.32** |
| Weights first, then a vector at a time: no numbers kept in the card's memory | small 0.7.0 | a step of six chats | 29.8 → 22.9 ms | **1.30** |
| Short reads over the cards' own rows | q4e 0.1.4 | 114 tokens | 309 → 246 ms | **1.26** |
| Copies in windows of 5, not of 16 | q4e 0.1.4 | a long copy | 205 → 250 tok/s | **1.22** |
| Window kernels with less code | q4e 0.1.2 | a window of 3 tokens | 19.46 → 16.05 ms | **1.21** |
| Both cards load at the same time | q4e 0.1.3 | loading Qwen4 | 200 → 167 s | **1.20** |
| The same for Ling-3.0-tiny | small 0.7.0 | six different chats | 367.1 → 401.8 tok/s | **1.09** |
| Seven vectors asked for late | small 0.7.0 | a step of 7 tokens | 28.5 → 26.6 ms | **1.07** |
| An expert picked by several tokens read once | q4e 0.1.3 | a window of 5 tokens, one card | 19.52 → 18.53 ms | **1.05** |
| No pass of the draft layer where it does not pay | small 0.7.0 | six chats, all together | 248 → 259 tok/s | **1.04** |
| No draft where the sampler would refuse it | q4e 0.1.4 | writing, recorded requests | 125.7 → 130.4 tok/s | **1.04** |
| Two rows a warp in windows of 4 and 5 | q4e 0.1.5 | a window of 5 tokens | 20.94 → 20.39 ms | **1.03** |
| The engine weighs each draft against its cost | dense 0.3.0 | Qwen3.8-27B, mean of the eight writing tests | 50.2 → 50.8 tok/s | **1.01** |

**The rounding changes**, so an answer can differ here and there:

| Optimization | Version | Measured on | Before → after | Times |
|---|---|---|---:|---:|
| New attention kernel, a window of 4 | oss 0.2.0 | one layer, 50,000 tokens to look at | 6,395 → 949 us | **6.74** |
| Attention of Unlimited-OCR-2, and the choice of its blocks | ocr 0.1.0 | a step of 144 pages, against PyTorch | 59.0 → 13.2 ms | **4.48** |
| Attention over the whole context as a matrix product | q4e 0.3.0 | Qwen3.6 reading 129,667 tokens | 306 → 1,045 tok/s | **3.42** |
| Experts of 3 and 4 bits read in whole numbers | q4e 0.4.0 | Qwen3-Next reading 19,619 tokens | 480 → 1,571 tok/s | **3.27** |
| New attention kernel, a window of 1 | oss 0.2.0 | one layer, 10,534 tokens to look at | 391 → 131.0 us | **2.98** |
| Kernels of their own for the experts of Unlimited-OCR-2 | ocr 0.1.0 | a step of 144 pages, against PyTorch | 62.0 → 24.8 ms | **2.50** |
| Prompts read in 8-bit whole numbers | q4e 0.1.3 | 22,549 tokens | 1,149 → 2,489 tok/s | **2.17** |
| The two together: writing deep in a text | oss 0.2.0 | GPT-OSS 20B after 52,000 tokens | 31.3 → 61.8 tok/s | **1.97** |
| Attention in whole numbers while reading | small 0.7.0 | 17,000 tokens, MiniCPM5-15B | 885 → 1,662 tok/s | **1.88** |
| Prompts read in 16-bit whole numbers | q4e 0.1.5 | 22,549 tokens | 1,149 → 1,870 tok/s | **1.63** |
| The same behind the server: 24 real requests of an agent | oss 0.2.0 | GPT-OSS 20B, prompts of 15,801 to 44,908 tokens | 392 → 253 s | **1.55** |
| The experts of Unlimited-OCR-2 with 8-bit weights | ocr 0.2.0 | a step of 144 pages | 24.8 → 16.3 ms | **1.53** |
| Sums exchanged in 16 bits while reading | oss 0.1.1 | GPT-OSS 120B, 4,163 tokens, 3 cards | 900 → 1,365 tok/s | **1.52** |
| Reading in two halves, new product and attention | dense 0.2.0 | Qwen3.8-27B, 10,534 tokens, 2 cards | 439 → 640 tok/s | **1.46** |
| Shorter expert products in reading | oss 0.2.0 | GPT-OSS 20B, 52,000 tokens, gate and up | 13.41 → 10.06 s | **1.33** |
| The eyes of Unlimited-OCR-2 with 8-bit weights | ocr 0.2.0 | a whole view, both encoders | 175.7 → 133.6 ms | **1.32** |
| A third card | dense 0.2.0 | Qwen3.8-27B, mean of six texts, no drafts | 19.8 → 25.8 tok/s | **1.30** |

Reading in 8 and in 16 bits went through the 270 questions: [quality](#quality).

**Tried and left out:**

| Idea | Measured on | Before → after | Times |
|---|---|---:|---:|
| The experts' down product read once too | a window of 5 tokens, one card | 18.53 → 20.07 ms | 0.92 |
| 16-bit whole numbers while writing | experts' down, 5 tokens | 57.3 → 66.8 us | 0.86 |
| A third card for Qwen4 | a window of 3 tokens, bench | 18.73 → 17.56 ms | 1.07 |
| The recurrence four columns at a time (other bits) | one launch | 2,302 → 2,143 us | 1.07 |
| Drafts from other conversations (simulated) | writing, recorded requests | 132.1 → 131.3 tok/s | 0.99 |
| The new attention kernel in reading | 2,048 tokens, 50,000 to look at | 263 → 310 ms | 0.85 |
| Eight vectors by four rows | a step of 8 tokens | 30.1 → 32.5 ms | 0.93 |
| The same with 4 rows a warp | a step of six chats, MiniCPM5-15B | 23.1 → 26.9 ms | 0.86 |

The stories behind them: [EXPERIMENTS](EXPERIMENTS.md).

What 8-bit weights cost against 6-bit ones, version 0.1.0, microseconds a launch on one card, gate and up / down:

| Tokens in the window | Q6_K | Q8_0 |
|---|---:|---:|
| 1 | 29.5 / 14.3 | 38.0 / 28.7 |
| 3 | 71.2 / 40.7 | 96.7 / 70.2 |
| 16 | 349.9 / 160.3 | 463.2 / 247.2 |

## Quality

Speed is worth nothing if the answers get worse. 270 questions with known answers, tools on, thinking on. Qwen4:

| Setup | Right, temperature 0 | Right, temperature 0.6 |
|---|---:|---:|
| llama.cpp Q8_0 | 264 of 270 | - |
| UD-Q6_K_XL | 260 of 270 | - |
| Q8_0, f32 reading | 262 of 270 | 261 of 270 |
| Q8_0, 16-bit reading | 260 of 270 | 265 of 270 |
| Q8_0, 8-bit reading | 260 of 270 | 262 of 270 |

One run each. A few answers of difference say nothing: over both temperatures the three ways of reading give 523, 525 and 522 right of 540. The UD-Q6_K_XL file had the experts of its draft layer at Q5_K.

Qwen3.6-35B-A3B: 98 right of the first 101 questions; the other 169 were not asked yet, so it has no score. **No other model was put through the questions.** For the others there are only word-by-word comparisons:

| Model | Texts compared | Same words | Where they differ |
|---|---:|---:|---|
| Qwen3.8-27B, two cards, 0.3.0 | 6 | 4 of 6, 60 words each | in two texts, once, where the two best words were nearly equal (0.04 apart or less in log-probability) |
| GPT-OSS 20B with drafts against without | 6 | 6 of 6, 200 words each | nowhere |
| GPT-OSS 20B against llama.cpp | - | not compared word by word | - |
| Qwen3.6-35B-A3B, 0.4.0 against 0.3.0 | 7 | 7 of 7 answers | nowhere |
| Qwen4-35B-A3B, two cards, 0.5.0 against 0.4.0 | 4 | 4 of 4 answers | nowhere |
| Qwen3.8-27B, two cards, built from 0.5.0 against the measured build | 6 | 6 of 6, with and without drafts | nowhere |
| GPT-OSS 20B, one card, built from 0.5.0 against the measured build | 6 | 6 of 6, 200 words each, with and without drafts | nowhere |

## Memory

GiB used on each card once the model is loaded, other programs of the machine taken off. A Tesla P40 has 24.

| Model | This project | llama.cpp |
|---|---:|---:|
| Qwen3.6-35B-A3B | 21.5 + 21.5 | - |
| Groot-19B-A3B | 13.2 + 13.2 | 12.7 + 11.4 |
| Ornith 1.5 35B | 21.5 + 21.5 | 21.5 + 18.6 |
| Qwen3-Next-80B-A3B | 21.5 + 21.5 | 21.9 + 19.2 |
| Qwen3.6-35B-A3B, one card | 22.9 | - |
| Qwen3-Coder-Next | 21.5 + 21.5 | 20.9 + 18.2 |
| GPT-OSS 20B, one card | 14.6 | - |
| Mistral 5 Nano 95B-A7B | 23.0 + 20.9 | 18.8 + 20.3 + 14.4 |
| Qwen3.8-27B, three cards | 19.1 + 13.9 + 13.9 | - |
| Qwen3.8-27B | 18.9 + 18.9 | - |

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

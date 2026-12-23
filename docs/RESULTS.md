# Results

One machine: Xeon E5-2699 v4, 128 GB RAM, two of three Tesla P40 24 GB on PCIe x8, driver 580, CUDA 12.6 in a container. Model:
Qwen4-35B-A3B. One conversation at a time. 22 and 23 December 2026. Each number is one run unless it says otherwise. What was tried on
the way, and what did not work, is in [EXPERIMENTS.md](EXPERIMENTS.md). How to repeat it: [BENCHMARKS.md](BENCHMARKS.md). The same numbers
for programs: [`data/results.json`](data/results.json).

Version 0.2.0 has the engine of 0.1.5: only documents, tools and the licence changed.

## Where it started, where it is

Speeds seen by the client (`tools/bench_speed.py`). llama.cpp ran without speculative drafts; this engine uses them. With its own drafts
llama.cpp went from 38.8 to 44.8 tok/s in another test (4 December 2026, eight short answers with tools, three P40, a fine-tune of the model).

| | llama.cpp, Q8_0 | 0.1.0, Q8_0 | 0.1.5, Q8_0, 8-bit reading |
|---|---:|---:|---:|
| Python, temperature 0 / 1 (tok/s) | 39.8 / 39.2 | 124.7 / 118.7 | 168.8 / 156.9 |
| Italian, temperature 0 / 1 | 38.3 / 31.7 | 88.9 / 90.6 | 105.9 / 103.0 |
| JavaScript, temperature 0 / 1 | 35.3 / 34.1 | 142.1 / 128.5 | 187.6 / 184.3 |
| Python with thinking, temperature 1 | 33.4 | 99.5 | 123.8 |
| A file written again with small changes | 35.6 | 238.1 | 216.1 |
| Reading a long new prompt (tok/s) | 503 | 1,112 | 2,345 |
| Agent turn, about 2,000 new tokens (s) | 3.2 | 2.0 | 1.2 |
| Answers valid against a JSON schema | 12 of 12 | 12 of 12 | 12 of 12 |

- The long prompt has 104,611 tokens in the first two columns and 129,705 in the third: the bench's long texts are this repository's
  sources now, which changed. The file written again changed too, so that line compares two different files.
- The 0.1.0 run had 131,072 positions, the 0.1.5 run 204,800.
- The third column is not the same arithmetic as the second: 8-bit activations while a prompt is read (see Quality).

## Forty recorded requests of a coding agent

The most telling test: the same 40 requests of real work, in their order, up to 800 tokens a reply, on an engine just started
(`tools/replay/replay_requests.py`). 1,565,290 prompt tokens, about 194,000 of them read, the rest kept from earlier requests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/requests-dark.svg">
  <img alt="Time of the same forty requests, version by version" src="images/requests-light.svg">
</picture>

| Version | Whole (s) | Reading (s) | Writing (tok/s) |
|---|---:|---:|---:|
| 0.1.3, first form | 245.8 | 179.0 | 126.1 |
| + conversations in shared pages | 238.1 | 179.1 | 125.9 |
| + short reads over the cards' rows, `--lookup 4` | 232.3 | 177.6 | 134.9 |
| 0.1.4: measured draft chances, chunks of 6144 | 231.1 | 176.6 | 137.3 |
| 0.1.5, f32 reading | 231.7 | 176.7 | 139.5 |
| 0.1.5, 16-bit reading (an earlier build) | 185.2 | 117.7 | 136.9 |
| **0.1.5, 8-bit reading** | **140.7** | **83.8** | **141.2** |

0.1.4 and 0.1.5 with f32 reading give the same 40 answers. The 16-bit and 8-bit rows read with other arithmetic, so their answers, and the
number of tokens they write, differ. Versions before 0.1.3 were not put through this test.

## A writing window

Milliseconds a window on the two cards, by the tokens it checks at once. First two rows: the engine's bench, production stopped. Others:
medians of the engine's own log over the same questions.

| Version | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| 0.1.1 (bench) | 12.85 | 16.31 | 19.46 | 23.15 | 26.42 |
| 0.1.2, short kernels (bench) | 11.25 | 13.54 | 16.05 | 19.11 | 22.20 |
| 0.1.3 (log) | 11.70 | 13.91 | 16.11 | 18.47 | 21.08 |
| 0.1.4 (log) | 11.53 | 13.73 | 15.91 | 18.22 | 20.94 |
| 0.1.5 (log) | 11.51 | 13.70 | 15.89 | 18.19 | 20.39 |

The same greedy question of 600 tokens: 128 tokens/s in 0.1.1, 179 in 0.1.5.

## Three ways to read a prompt

| Activations | A new prompt of 22,549 tokens (tok/s) | 9 recorded prompts (tok/s) | mean -log p | Likeliest token right |
|---|---:|---:|---:|---:|
| f32 | 1,149 | 1,162 | 2.60198 | 66.58 % |
| 16 bits (`dp2a`) | 1,870 | 1,786 | 2.60093 | 66.49 % |
| 8 bits (`dp4a`) | 2,489 | 2,236 | 2.61022 | 66.49 % |

The last three columns: 3,456 scored tokens, engine stopped for the bench. The noise of the mean is about 0.02.

## Quality

270 calculation questions with checked answers, tools and thinking on. Right answers:

| | Temperature 0 | Temperature 0.6 |
|---|---:|---:|
| llama.cpp, Q8_0 | 264 | - |
| This engine, UD-Q6_K_XL | 260 | - |
| This engine, Q8_0, f32 reading | 262 | 261 |
| This engine, Q8_0, 16-bit reading | 260 | 265 |
| This engine, Q8_0, 8-bit reading | 260 | 262 |

One run each. Differences of a few answers say nothing about which is better: the three ways of reading give 523, 525 and 522 of 540.
One question of the 8-bit run at temperature 0 fell into a loop up to the context limit.

## The 8-bit weights' kernels

`engine-q4e/bench/mb_q8x.cu` compares each kernel with a CPU reference in double precision: 12 of 12 agree. Microseconds a launch
on one P40 in 0.1.0, gate and up / down:

| Tokens in the window | Q6_K | Q8_0 |
|---:|---:|---:|
| 1 | 29.5 / 14.3 | 38.0 / 28.7 |
| 3 | 71.2 / 40.7 | 96.7 / 70.2 |
| 16 | 349.9 / 160.3 | 463.2 / 247.2 |

The UD-Q6_K_XL runs used a file whose draft-layer experts (`blk.40`) were replaced with Q5_K ones.

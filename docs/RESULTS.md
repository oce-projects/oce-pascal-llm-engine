# Results

One machine: Xeon E5-2699 v4, 128 GB RAM, two of three Tesla P40 24 GB on PCIe x8, driver 580, CUDA 12.6 in a container. This
page goes deep into three models: Qwen4-35B-A3B, [Qwen3.6-35B-A3B](#qwen36-35b-a3b) and [Qwen3-Next-80B-A3B](#qwen3-next-80b-a3b). **All
models side by side: [ALL_RESULTS](ALL_RESULTS.md).** One conversation at a time. 22 and 23 December 2026. Each number is one run unless it says otherwise. What was tried on
the way, and what did not work, is in [EXPERIMENTS.md](EXPERIMENTS.md). How to repeat it: [BENCHMARKS.md](BENCHMARKS.md). The same numbers
for programs: [`data/results.json`](data/results.json).

Version 0.2.0 has the engine of 0.1.5: only documents, tools and the licence changed. Version 0.3.0 adds Qwen3.6, 0.4.0 adds
Qwen3-Next-80B and a million positions; for Qwen4 the engine gives the same answers in all three. Version 0.5.0 adds one card, two engines and
five models; Qwen4's numbers were not taken again.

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

## Qwen4 at a long context

Room for 524,288 positions on two cards (`--max-context 524288`, engine of 0.1.5, 8-bit reading). A growing conversation of code and prose
with secret words hidden in it; at each step the model has to name them. One run.

| Tokens in the conversation | New ones read | Reading (tok/s) | Writing (tok/s) | Secret words found |
|---:|---:|---:|---:|---:|
| 42,936 | 42,936 | 2,510.7 | 161.0 | 1 of 1 |
| 228,540 | 185,058 | 2,178.4 | 156.8 | 2 of 2 |
| 334,437 | 105,342 | 1,757.9 | 151.8 | 3 of 3 |

At this size the conversation's memory lies in RAM, with a part of it on the cards. A step to 590,276 tokens was refused: it did not fit.

**A million positions** fit on the same two cards, 22,061 and 24,215 MiB of 24,576: `--max-context 1048576` and
`Q4E_KV_KEEP_TIER_MIB=1500` ([`configs/p40-2x-q8-1m.json`](../configs/p40-2x-q8-1m.json)). Two conversations, one run each:

| Conversation | Tokens in it | New ones read | Reading (tok/s) | Writing (tok/s) | Secret words found |
|---:|---:|---:|---:|---:|---:|
| 1 | 233,635 | 233,635 | 2,222.2 | 147.1 | 1 of 1 |
| 1 | 483,116 | 248,935 | 1,591.4 | 156.3 | 2 of 2 |
| 2 | 467,636 | 467,636 | 1,874.3 | 135.4 | 1 of 1 |
| 2 | 977,004 | 508,822 | 994.1 | 127.3 | 2 of 2 |

- Reading the last 508,822 tokens took 511.9 s. The next question, with the conversation kept, was answered after 3.41 s.
- The text comes from code and documents of the machine. Finding a word is an easy test: how well the model reasons over a million tokens was not measured.
- The container had 100 GB of RAM. How much it needs at least was not measured.

## Qwen3.6-35B-A3B

The original weights, Q8_0, two cards, room for 204,800 positions ([`configs/p40-2x-qwen36-q8.json`](../configs/p40-2x-qwen36-q8.json)).
llama.cpp ran the same file on the same cards, with flash attention and without drafts. One run each, tokens per second.

"First port" is the engine with the attention it had for Qwen4. "0.3.0" has the attention over the whole context as a matrix product
([EXPERIMENTS](EXPERIMENTS.md#attention-over-the-whole-context)).

| Writing | llama.cpp | First port | 0.3.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| Python, temperature 0 | 55.0 | 224.5 | **225.6** | 4.10 |
| Python, temperature 1 | 56.2 | 215.6 | **215.8** | 3.84 |
| Italian, temperature 0 | 55.1 | 149.5 | **150.4** | 2.73 |
| Italian, temperature 1 | 56.3 | 138.8 | **137.9** | 2.45 |
| JavaScript, temperature 0 | 55.0 | 223.9 | **225.9** | 4.11 |
| JavaScript, temperature 1 | 56.4 | 219.6 | **215.5** | 3.82 |
| Python with thinking | 55.9 | 161.4 | **175.4** | 3.14 |
| A file written again with small changes | 54.2 | 272.4 | **279.6** | 5.16 |

| Reading | llama.cpp | First port | 0.3.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| 20,328 tokens | 1,560.4 | 1,368.7 | **2,662.1** | 1.71 |
| 27,680 tokens | 1,290.2 | 1,100.6 | **2,336.0** | 1.81 |
| 59,611 tokens | 994.9 | 616.5 | **1,730.7** | 1.74 |
| 129,667 tokens | 603.9 | 305.6 | **1,044.9** | 1.73 |

- The first word of the answer to 129,667 tokens came after 124.1 s; 424.2 s with the first port, 215.0 s with llama.cpp.
- 12 answers of 12 were valid against a JSON schema, with each of the three.
- llama.cpp counts some of the texts a little differently (18,919 tokens for the first one).
- **The 270 questions were not run** on this model with this engine. Four checks with a known
  answer (a capital, a product, a word hidden in 1,372 and in 20,310 tokens) were right, as with llama.cpp.

## Qwen3-Next-80B-A3B

The original weights of Qwen3-Next-80B-A3B-Instruct on two cards. They do not fit at 8 bits, so the experts have 3 bits (IQ3_S, gate and up)
and 4 bits (Q4_K, down); all the rest is Q8_0. Room for 65,536 positions
([`configs/p40-2x-qwen3-next-iq3s.json`](../configs/p40-2x-qwen3-next-iq3s.json)). llama.cpp ran the same file on the same two cards, with
flash attention and without drafts. One run each, tokens per second.

"First port" reads prompts in 32-bit floats. "0.4.0" reads them in whole numbers
([EXPERIMENTS](EXPERIMENTS.md#experts-of-3-and-4-bits-read-in-whole-numbers)).

| Writing | llama.cpp | First port | 0.4.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| Python, temperature 0 | 45.8 | 150.9 | **149.3** | 3.26 |
| Python, temperature 1 | 45.9 | 142.3 | **131.0** | 2.85 |
| Italian, temperature 0 | 45.9 | 122.0 | **120.6** | 2.63 |
| Italian, temperature 1 | 45.9 | 116.1 | **112.3** | 2.45 |
| JavaScript, temperature 0 | 45.9 | 168.8 | **169.3** | 3.69 |
| JavaScript, temperature 1 | 46.0 | 161.3 | **155.8** | 3.39 |
| Python with thinking | 45.9 | 123.2 | **145.1** | 3.16 |
| A file written again with small changes | 45.2 | 183.7 | **183.8** | 4.07 |

| Reading | llama.cpp | First port | 0.4.0 | Times llama.cpp |
|---|---:|---:|---:|---:|
| 19,619 tokens | 1,245.0 | 479.9 | **1,571.1** | 1.26 |
| 26,658 tokens | 1,063.1 | 464.6 | **1,430.5** | 1.35 |
| 57,207 tokens | 825.2 | 423.1 | **1,104.6** | 1.34 |

- 12 answers of 12 were valid against a JSON schema; 12 of 12 with llama.cpp.
- The four checks with a known answer (a capital, a product, a word hidden in 1,313 and in 15,807 tokens) were right, as with llama.cpp.
- **The 270 questions were not run** on this model. 3 bits an expert may cost quality: not measured.
- The cards are full: 0.25 GB free on the tighter one, where other programs of this machine hold 2.2 GB.

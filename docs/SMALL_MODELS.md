# Small models on one card

<!-- written by tools/small_models.py from docs/data/small_models.json: do not edit by hand -->

Which small model can help a bigger one from a single Tesla P40: read code, call tools, do small text jobs, for several chats at a time? Twenty were measured on 1 and 2 January 2027,
on one machine, with four speech programs asleep on the same card. The rows without a name in bold are llama.cpp, commit `7a7142b`; `engine-small` and `engine-dense` are this project's.

- **The most reliable is MiniCPM5-15B-A2.5B.** Thinking, it found 11 of 12 values in a large repository; all its small jobs were right, but for the renames in code.
- **The quickest with experts is Ling-3.0-tiny**, the quickest of all Qwen3.5-2B, which sorts messages and fills in fields less well.
- **FrogNano-4B, OpenFrogNano-4B, OCC-4B and Qwen3.5-4B** stand between: almost every small job right, half of the searches or more. FrogNano searches best: 8 to 11 right of 12 in four rounds, thinking.
- **Nanbeige4.3-3B searches as well as MiniCPM5-15B, and takes longer**: 32 right of 36 in three rounds on `engine-small`, 12 of 12 in one with llama.cpp. It renames best, 10 of 16; it calls two tools where one is asked for.
- **SmolSwarm-9B and Marlin-4B do quick jobs, and cannot search.** Renames left out, SmolSwarm got 83 of 83 right without reasoning, like MiniCPM5-15B but in 3.20 s a job instead of 1.30; Marlin 82 of 83 in 5.00 s, with a little reasoning. Of 24 searches with reasoning they found 5 and 3.
- **Minico-M2.1-1.7B does a lot for 1.85 GB**: 76 of 83 quick jobs right, renames left out, and 14 of 24 searches, with reasoning. At 11.41 s a job it is small, not quick. LFM3-1.7B, which it is made from, got 43 of 80 without reasoning, and 3 of 12 searches with it.
- **Lumine2-EN is not for this work.** It is made to play video games: 47 of 83 right, renames left out, 2 of 20 tool calls, 0 of 36 searches. Its quick jobs go the same on llama.cpp: 48 of 83.
- **None of them can rename safely in code**: 10 right of 16 at best.
- **A bigger model still does better.** Qwen4-35B-A3B on two cards found 12 of 12 in 59 seconds, in the same test.

How `engine-small` works and how to start it: [its page](SMALL_ENGINE.md).

## The models

| Model | Kind | File, GB | Read for a token, GB | Licence |
|---|---:|---:|---:|---:|
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | dense | 2.00 | 2.00 | Apache 2.0 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | dense | 4.47 | 4.47 | Apache 2.0 |
| [FrogNano-4B-2609](https://huggingface.co/microsoft/FrogNano-4B-2609) | dense, from Qwen3.5-4B | 4.61 | 4.48 | Apache 2.0 |
| [OpenFrogNano-4B](https://huggingface.co/Tiiny/OpenFrogNano-4B) | dense, from Qwen3.5-4B | 4.61 | 4.48 | Apache 2.0 |
| [OCC-4B](https://huggingface.co/occ-ai/OCC-4B) | dense, from Qwen3.5-4B | 4.61 | 4.48 | Apache 2.0 |
| [Holo-3.1-9B](https://huggingface.co/Hcompany/Holo-3.1-9B) | dense, from Qwen3.5-9B | 9.53 | 9.53 | Apache 2.0 |
| [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | experts | 8.40 | 1.23 | MIT |
| [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) | experts | 9.00 | 1.80 | LFM 1.0 |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | dense | 1.84 | 1.84 | LFM 1.0 |
| [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | dense | 8.18 | 5.18 | Apache 2.0 |
| [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) | dense | 4.37 | 4.37 | Apache 2.0 |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | dense, 22 layers run twice | 4.43 | 7.23 | Apache 2.0 |
| [Mellum2.1-12B-A2.5B-Instruct](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct) | experts | 12.92 | 2.36 | Apache 2.0 |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | experts | 9.77 | 2.07 | Apache 2.0 |
| [Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) | dense, 24 of 52 sub-layers run 1 to 4 times (2 here) | 4.38 | 5.59 | OpenMDW 1.1 |
| [Villanova2-15B-A3B](https://huggingface.co/VillanovaAI/Villanova2-15B-A3B-GGUF) | experts, for European languages | 13.83 | 3.14 | Apache 2.0 |
| [Marlin-4B](https://huggingface.co/SimeronAI/Marlin-4B) | dense | 4.49 | 4.49 | Apache 2.0 |
| [SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B) | dense | 9.53 | 9.53 | Apache 2.0 |
| [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) | dense | 9.79 | 9.79 | Apache 2.0 |
| [Minico-M2.1-1.7B](https://huggingface.co/Mincofficial/Minico-M2.1-1.7B) | dense | 1.85 | 1.85 | LFM 1.0 |

"Read for a token" counts the weights one word passes over. Without drafts a card cannot write faster than its memory divided by that number.

## Writing, one chat

Tokens a second, temperature 0.

| Model and engine | Python | JavaScript | Italian | Edit of a file |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 98.3 | 95.2 | 93.4 | 95.1 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 239.9 | 283.8 | 150.8 | 430.8 |
| Qwen3.5-2B, Q8_0, **engine-small** | 244.9 | 316.3 | 161.6 | 424.3 |
| Qwen3.5-4B, Q8_0 | 49.6 | 49.2 | 49.1 | 48.1 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 132.7 | 149.9 | 81.7 | 216.8 |
| Qwen3.5-4B, Q8_0, **engine-small** | 141.4 | 165.2 | 84.6 | 220.0 |
| FrogNano-4B-2609, Q8_0 | 49.4 | 49.1 | 49.4 | 48.8 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 138.8 | 151.2 | 82.9 | 222.0 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 137.0 | 160.3 | 83.2 | 215.3 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 133.0 | 168.3 | 83.8 | 202.6 |
| OCC-4B, Q8_0, **engine-small** | 129.6 | 135.5 | 81.9 | 148.9 |
| Holo-3.1-9B, Q8_0 | 29.6 | 29.7 | 29.7 | 29.3 |
| Holo-3.1-9B, Q8_0, **engine-small** | 38.3 | 42.4 | 38.0 | 113.8 |
| Ling-3.0-tiny, Q8_0 | 95.5 | 102.2 | 91.3 | 99.4 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 168.1 | 177.5 | 154.1 | 281.4 |
| LFM2.5-8B-A1B, Q8_0 | 115.7 | 115.7 | 115.5 | 113.6 |
| LFM3-1.7B, Q8_0 | 93.7 | 90.6 | 93.8 | 91.6 |
| gemma-4-E4B-it, Q8_0 | 41.1 | 41.2 | 41.3 | 39.7 |
| Spark-X2.6-4B, Q8_0 | 47.2 | 45.4 | 43.7 | 44.2 |
| Nanbeige4.3-3B, Q8_0 | 33.3 | 33.4 | 33.0 | 30.3 |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 43.0 | 46.2 | 40.1 | 89.9 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 77.0 | 77.1 | 76.1 | 72.2 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 72.3 | 72.3 | 72.3 | 69.2 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 102.3 | 110.2 | 101.4 | 215.8 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **llama.cpp, NVIDIA's branch** | 30.0 | 30.9 | 29.0 | 30.4 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 54.4 | 58.0 | 49.3 | 153.1 |
| Villanova2-15B-A3B, Q6_K | 56.5 | 56.0 | 56.4 | 55.8 |
| Marlin-4B, Q8_0 | 49.8 | 49.8 | 50.0 | 48.5 |
| Marlin-4B, Q8_0, **engine-small** | 154.9 | 173.4 | 84.0 | 227.0 |
| SmolSwarm-9B, Q8_0 | 29.5 | 29.5 | 29.5 | 29.0 |
| SmolSwarm-9B, Q8_0, **engine-small** | 40.2 | 43.3 | 34.1 | 117.4 |
| Lumine2-EN, Q8_0 | 29.8 | 29.8 | 29.7 | 29.5 |
| Lumine2-EN, Q8_0, **engine-small** | 64.6 | 64.4 | 51.6 | 71.9 |
| Minico-M2.1-1.7B, Q8_0 | 91.8 | 93.3 | 86.0 | 90.1 |

## Reading

Tokens a second; between brackets the seconds before the first word. The same texts for all: each model cuts them into its own tokens.

| Model and engine | about 17,000 tokens | about 60,000 | about 130,000 | next turn of an agent, s |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 3,362 (4.9 s) | 1,838 (32.6 s) | 1,050 (124.0 s) | 1.65 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 4,072 (4.1 s) | 2,416 (24.8 s) | 1,443 (90.2 s) | 1.11 |
| Qwen3.5-2B, Q8_0, **engine-small** | 4,120 (4.0 s) | 2,648 (22.6 s) | 1,652 (78.8 s) | 1.10 |
| Qwen3.5-4B, Q8_0 | 1,360 (12.2 s) | 717 (83.5 s) | 403 (323.0 s) | 3.94 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 1,594 (10.4 s) | 932 (64.3 s) | 557 (233.8 s) | 2.82 |
| Qwen3.5-4B, Q8_0, **engine-small** | 1,719 (9.6 s) | 1,058 (56.6 s) | 648 (200.7 s) | 2.63 |
| FrogNano-4B-2609, Q8_0 | 1,366 (12.1 s) | 720 (83.2 s) | 403 (322.6 s) | 3.85 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 1,725 (9.6 s) | 1,059 (56.6 s) | 647 (201.2 s) | 2.97 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 1,711 (9.7 s) | 1,056 (56.7 s) | 648 (200.7 s) | 2.63 |
| OCC-4B, Q8_0, **engine-small** | 1,621 (10.2 s) | 974 (61.5 s) | 589 (220.8 s) | 2.96 |
| Holo-3.1-9B, Q8_0 | 950 (17.4 s) | 585 (102.5 s) | 358 (363.7 s) | 4.80 |
| Holo-3.1-9B, Q8_0, **engine-small** | 1,069 (15.5 s) | 745 (80.4 s) | 498 (261.4 s) | 3.74 |
| Ling-3.0-tiny, Q8_0 | 1,084 (15.5 s) | 369 (164.5 s) | - | 7.22 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 3,473 (4.8 s) | 1,741 (34.9 s) | - | 1.75 |
| LFM2.5-8B-A1B, Q8_0 | 3,449 (4.6 s) * | 1,880 (29.3 s) * | 1,027 (120.5 s) * | 1.42 |
| LFM3-1.7B, Q8_0 | 3,693 (4.3 s) | 2,171 (25.4 s) | 1,244 (99.5 s) * | 1.25 |
| gemma-4-E4B-it, Q8_0 | 1,676 (10.5 s) | 833 (76.5 s) | - | 3.53 |
| Spark-X2.6-4B, Q8_0 | 1,079 (15.9 s) | 595 (103.6 s) | 339 (397.3 s) | 4.95 |
| Nanbeige4.3-3B, Q8_0 | 389 (45.5 s) | - | - | 20.54 |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 587 (30.2 s) | 226 (284.0 s) | - | 12.61 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 1,522 (11.7 s) | - | - | 3.53 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 880 (18.0 s) | 348 (157.9 s) | - | 6.98 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 1,567 (10.1 s) | 699 (78.5 s) | 352 (349.8 s) | 3.73 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **llama.cpp, NVIDIA's branch** | 1,020 (16.0 s) | 677 (87.3 s) | 431 (298.8 s) | 4.01 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 1,261 (12.9 s) | 802 (73.6 s) | 502 (256.5 s) | 3.43 |
| Marlin-4B, Q8_0 | 1,358 (12.2 s) | 716 (83.6 s) | 402 (325.2 s) | 3.96 |
| Marlin-4B, Q8_0, **engine-small** | 1,730 (9.6 s) | 1,059 (56.6 s) | 647 (201.9 s) | 2.68 |
| SmolSwarm-9B, Q8_0 | 946 (17.5 s) | 584 (102.7 s) | 356 (366.2 s) | 4.81 |
| SmolSwarm-9B, Q8_0, **engine-small** | 1,112 (14.9 s) | 792 (75.6 s) | 536 (243.4 s) | 3.50 |
| Lumine2-EN, Q8_0 | 952 (17.4 s) | 585 (102.4 s) | 357 (365.9 s) * | 4.71 |
| Lumine2-EN, Q8_0, **engine-small** | 1,106 (14.9 s) | 788 (76.1 s) | 534 (244.4 s) * | 3.47 |
| Minico-M2.1-1.7B, Q8_0 | 3,595 (4.4 s) * | 2,145 (25.7 s) * | 1,228 (101.0 s) * | 1.31 |

\* the word hidden in the text was not given back.

## Several chats at the same time

Writing only, 400 tokens each: tokens a second of all the chats together.

| Model and engine | 1 | 2 | 4 | 6 |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 95.0 | 170.4 | 268.3 | 320.4 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 149.3 | 156.9 | 153.3 | 155.1 |
| Qwen3.5-2B, Q8_0, **engine-small** | 161.2 | 264.5 | 415.9 | 503.5 |
| Qwen3.5-4B, Q8_0 | 48.9 | 89.2 | 134.2 | 180.6 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 79.5 | 79.6 | 79.5 | 79.9 |
| Qwen3.5-4B, Q8_0, **engine-small** | 77.3 | 135.2 | 213.1 | 249.6 |
| FrogNano-4B-2609, Q8_0 | 48.1 | 88.7 | 142.7 | 172.6 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 75.5 | 78.3 | 80.7 | 80.6 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 78.3 | 137.7 | 211.3 | 250.4 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 81.2 | 139.1 | 211.2 | 250.8 |
| OCC-4B, Q8_0, **engine-small** | 75.6 | 131.9 | 202.6 | 245.9 |
| Holo-3.1-9B, Q8_0 | 28.7 | 55.6 | 96.2 | 112.4 |
| Holo-3.1-9B, Q8_0, **engine-small** | 38.0 | 71.2 | 117.6 | 156.1 |
| Ling-3.0-tiny, Q8_0 | 76.3 | 128.5 | 192.8 | 178.3 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 155.9 | 232.0 | 346.8 | 421.2 |
| LFM2.5-8B-A1B, Q8_0 | 84.8 | 164.6 | 205.3 | 250.5 |
| LFM3-1.7B, Q8_0 | 84.4 | 132.0 | 181.2 | 203.3 |
| gemma-4-E4B-it, Q8_0 | 40.2 | 73.5 | 120.5 | 146.9 |
| Spark-X2.6-4B, Q8_0 | 51.7 | 97.4 | 165.3 | 214.5 |
| Nanbeige4.3-3B, Q8_0 | 31.8 | 64.1 | 106.9 | 132.4 |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 39.9 | 76.8 | 141.5 | 184.1 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 74.7 | 110.3 | 138.6 | 185.7 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 67.6 | 117.7 | 159.5 | 187.4 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 100.0 | 154.9 | 234.8 | 286.9 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **llama.cpp, NVIDIA's branch** | 32.0 | 63.2 | 108.9 | 141.4 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 49.2 | 93.8 | 170.3 | 221.6 |
| Villanova2-15B-A3B, Q6_K | 53.3 | 78.7 | 98.8 | 107.0 |
| Marlin-4B, Q8_0 | 48.3 | 88.5 | 145.5 | 180.9 |
| Marlin-4B, Q8_0, **engine-small** | 77.8 | 136.6 | 210.1 | 250.1 |
| SmolSwarm-9B, Q8_0 | 29.1 | 55.3 | 95.4 | 112.7 |
| SmolSwarm-9B, Q8_0, **engine-small** | 33.3 | 64.0 | 116.9 | 156.5 |
| Lumine2-EN, Q8_0 | 29.0 | 55.6 | 95.8 | 113.5 |
| Lumine2-EN, Q8_0, **engine-small** | 45.6 | 82.3 | 133.8 | 156.0 |
| Minico-M2.1-1.7B, Q8_0 | 104.5 | 193.4 | 329.7 | 398.0 |

Each chat with about 7,000 tokens of its own to read and 300 to write: seconds until the last one ends.

| Model and engine | 1 | 2 | 4 | 6 |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 5.2 | 8.9 | 17.6 | 26.8 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 3.5 | 7.0 | 13.8 | 20.2 |
| Qwen3.5-2B, Q8_0, **engine-small** | 3.3 | 5.4 | 9.7 | 12.8 |
| Qwen3.5-4B, Q8_0 | 10.7 | 19.1 | 40.4 | 63.1 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 7.6 | 15.5 | 30.4 | 44.9 |
| Qwen3.5-4B, Q8_0, **engine-small** | 7.6 | 13.3 | 22.9 | 32.9 |
| FrogNano-4B-2609, Q8_0 | 10.9 | 18.2 | 40.4 | 68.9 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 7.8 | 15.0 | 31.9 | 45.9 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 7.4 | 12.1 | 22.2 | 28.9 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 7.4 | 13.4 | 21.9 | 28.9 |
| OCC-4B, Q8_0, **engine-small** | 7.7 | 12.9 | 23.3 | 30.9 |
| Holo-3.1-9B, Q8_0 | 17.1 | 27.6 | 50.6 | 78.4 |
| Holo-3.1-9B, Q8_0, **engine-small** | 14.4 | 23.0 | 31.9 | 47.5 |
| Ling-3.0-tiny, Q8_0 | 7.9 | 17.7 | 54.1 | 106.5 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 3.6 | 6.3 | 10.9 | 14.7 |
| LFM2.5-8B-A1B, Q8_0 | 4.6 | 8.3 | 17.9 | 28.9 |
| LFM3-1.7B, Q8_0 | 5.4 | 9.0 | 18.0 | 29.1 |
| gemma-4-E4B-it, Q8_0 | 14.9 | 21.4 | 42.4 | 66.5 |
| Spark-X2.6-4B, Q8_0 | 15.5 | 24.9 | 53.1 | 81.8 |
| Nanbeige4.3-3B, Q8_0 | 24.1 | 57.7 | 167.0 | 317.7 |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 17.6 | 29.6 | 51.8 | 70.2 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 10.2 | 21.0 | 45.5 | 72.2 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 10.3 | 22.4 | 60.7 | 113.2 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 6.4 | 11.2 | 19.5 | 26.8 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **llama.cpp, NVIDIA's branch** | 15.8 | 33.7 | 57.2 | 54.3 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 11.0 | 17.5 | 29.2 | 39.2 |
| Villanova2-15B-A3B, Q6_K | 12.0 | 21.5 | 42.6 | 54.4 |
| Marlin-4B, Q8_0 | 8.3 | 17.9 | 39.0 | 60.5 |
| Marlin-4B, Q8_0, **engine-small** | 6.8 | 11.3 | 21.3 | 28.4 |
| SmolSwarm-9B, Q8_0 | 17.1 | 27.6 | 53.5 | 80.7 |
| SmolSwarm-9B, Q8_0, **engine-small** | 14.9 | 22.1 | 36.0 | 47.4 |
| Lumine2-EN, Q8_0 | 17.0 | 27.7 | 60.8 | 88.3 |
| Lumine2-EN, Q8_0, **engine-small** | 12.0 | 19.7 | 35.0 | 47.2 |
| Minico-M2.1-1.7B, Q8_0 | 4.7 | 7.6 | 15.1 | 23.8 |

## Small jobs

Right answers, checked by a program.

| Model and engine | Fields of an invoice | Sort messages | Rename in code | Right tool call | Translate |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 15 of 24 | 17 of 24 | 0 of 16 | 17 of 20 | 12 of 12 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 1 of 24 | 17 of 24 | 0 of 16 | 17 of 20 | 12 of 12 |
| Qwen3.5-2B, Q8_0, **engine-small** | 15 of 24 | 17 of 24 | 0 of 16 | 17 of 20 | 12 of 12 |
| Qwen3.5-4B, Q8_0 | 24 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 13 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| Qwen3.5-4B, Q8_0, **engine-small** | 23 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| FrogNano-4B-2609, Q8_0 | 22 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 13 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 22 of 24 | 23 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 23 of 24 | 24 of 24 | 8 of 16 | 20 of 20 | 12 of 12 |
| OCC-4B, Q8_0, **engine-small** | 22 of 24 | 24 of 24 | 6 of 16 | 20 of 20 | 12 of 12 |
| Holo-3.1-9B, Q8_0 | 21 of 24 | 24 of 24 | 7 of 16 | 18 of 20 | 12 of 12 |
| Holo-3.1-9B, Q8_0, **engine-small** | 18 of 24 | 24 of 24 | 7 of 16 | 18 of 20 | 12 of 12 |
| Ling-3.0-tiny, Q8_0 | 21 of 24 | 21 of 24 | 1 of 16 | 20 of 20 | 12 of 12 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 21 of 24 | 21 of 24 | 1 of 16 | 20 of 20 | 12 of 12 |
| LFM2.5-8B-A1B, Q8_0 | 17 of 24 | 21 of 24 | 1 of 16 | 17 of 20 | 11 of 12 |
| LFM3-1.7B, Q8_0 | 2 of 24 | 13 of 24 | 0 of 16 | 18 of 20 | 10 of 12 |
| gemma-4-E4B-it, Q8_0 | 24 of 24 | 23 of 24 | 7 of 16 | 19 of 20 | 12 of 12 |
| Spark-X2.6-4B, Q8_0 | 0 of 24 | 18 of 24 | 4 of 16 | 11 of 20 | 12 of 12 |
| Nanbeige4.3-3B, Q8_0 | 8 of 12 | 12 of 12 | - | - | - |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 19 of 24 | 24 of 24 | 10 of 16 | 14 of 20 | 12 of 12 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 4 of 24 | 22 of 24 | 4 of 16 | 18 of 20 | 12 of 12 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 24 of 24 | 24 of 24 | 3 of 16 | 20 of 20 | 12 of 12 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 24 of 24 | 24 of 24 | 3 of 16 | 20 of 20 | 12 of 12 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 20 of 24 | 24 of 24 | 5 of 16 | 20 of 20 | 12 of 12 |
| Villanova2-15B-A3B, Q6_K | 9 of 24 | 23 of 24 | 0 of 16 | 17 of 20 | 12 of 12 |
| Marlin-4B, Q8_0, **engine-small** | 23 of 24 | 24 of 24 | 6 of 16 | 20 of 20 | 12 of 12 |
| SmolSwarm-9B, Q8_0, **engine-small** | 24 of 24 | 24 of 24 | 7 of 16 | 20 of 20 | 12 of 12 |
| Lumine2-EN, Q8_0 | 8 of 24 | 23 of 24 | 1 of 16 | 2 of 20 | 12 of 12 |
| Lumine2-EN, Q8_0, **engine-small** | 7 of 24 | 23 of 24 | 1 of 16 | 2 of 20 | 12 of 12 |
| Minico-M2.1-1.7B, Q8_0 | 17 of 24 | 24 of 24 | 3 of 16 | 20 of 20 | 12 of 12 |

## Looking for things in code, alone

Twelve questions whose answer is one value in one file (a limit, a default, a name) of a TypeScript repository of several thousand files. The model has three tools: search the text, list files by name, read a part of a file. It gets no hint, and at most 14 turns. One round each at temperature 0: a round differs from the next by two or three answers (see [below](#the-same-searches-again)).

| Model and engine | Value and file right | Value right | Seconds for all |
|---|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 6 of 12 | 7 of 12 | 37 |
| Qwen3.5-2B, Q8_0, thinking | 5 of 12 | 6 of 12 | 54 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 4 of 12 | 6 of 12 | 89 |
| Qwen3.5-2B, Q8_0, **engine-dense**, thinking | 4 of 12 | 5 of 12 | 82 |
| Qwen3.5-2B, Q8_0, **engine-small** | 5 of 12 | 6 of 12 | 22 |
| Qwen3.5-2B, Q8_0, **engine-small**, thinking | 5 of 12 | 6 of 12 | 33 |
| Qwen3.5-4B, Q8_0 | 7 of 12 | 8 of 12 | 180 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 6 of 12 | 7 of 12 | 233 |
| Qwen3.5-4B, Q8_0, **engine-dense**, thinking | 5 of 12 | 8 of 12 | 411 |
| Qwen3.5-4B, Q8_0, **engine-small** | 6 of 12 | 7 of 12 | 78 |
| Qwen3.5-4B, Q8_0, **engine-small**, thinking | 5 of 12 | 9 of 12 | 185 |
| FrogNano-4B-2609, Q8_0 | 6 of 12 | 6 of 12 | 184 |
| FrogNano-4B-2609, Q8_0, thinking | 10 of 12 | 11 of 12 | 311 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 6 of 12 | 7 of 12 | 280 |
| FrogNano-4B-2609, Q8_0, **engine-dense**, thinking | 9 of 12 | 10 of 12 | 328 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 6 of 12 | 6 of 12 | 78 |
| FrogNano-4B-2609, Q8_0, **engine-small**, thinking | 8 of 12 | 10 of 12 | 108 |
| OpenFrogNano-4B, Q8_0, **engine-small**, thinking | 8 of 12 | 10 of 12 | 161 |
| OCC-4B, Q8_0, **engine-small**, thinking | 7 of 12 | 7 of 12 | 163 |
| Holo-3.1-9B, Q8_0, thinking | 4 of 12 | 6 of 12 | 354 |
| Holo-3.1-9B, Q8_0, **engine-small**, thinking | 4 of 12 | 6 of 12 | 153 |
| Ling-3.0-tiny, Q8_0 | 8 of 12 | 8 of 12 | 291 |
| Ling-3.0-tiny, Q8_0, thinking | 5 of 12 | 5 of 12 | 850 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 7 of 12 | 8 of 12 | 50 |
| Ling-3.0-tiny, Q8_0, **engine-small**, thinking | 7 of 12 | 8 of 12 | 61 |
| LFM2.5-8B-A1B, Q8_0, thinking | 3 of 12 | 5 of 12 | 360 |
| LFM3-1.7B, Q8_0 | 5 of 12 | 5 of 12 | 178 |
| LFM3-1.7B, Q8_0, thinking | 3 of 12 | 3 of 12 | 392 |
| gemma-4-E4B-it, Q8_0 | 0 of 12 | 2 of 12 | 27 |
| gemma-4-E4B-it, Q8_0, thinking | 3 of 12 | 8 of 12 | 214 |
| Spark-X2.6-4B, Q8_0 | 1 of 12 | 3 of 12 | 176 |
| Spark-X2.6-4B, Q8_0, thinking | 7 of 12 | 8 of 12 | 1,005 |
| Nanbeige4.3-3B, Q8_0, thinking | 12 of 12 | 12 of 12 | 1,359 |
| Nanbeige4.3-3B, Q8_0, **engine-small**, thinking | 10 of 12 | 10 of 12 | 711 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 3 of 12 | 5 of 12 | 123 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0, thinking | 3 of 12 | 4 of 12 | 151 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 10 of 12 | 10 of 12 | 312 |
| MiniCPM5-15B-A2.5B, Q4_K_M, thinking | 10 of 12 | 10 of 12 | 687 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 7 of 12 | 8 of 12 | 143 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small**, thinking | 11 of 12 | 11 of 12 | 261 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small**, thinking | 9 of 12 | 10 of 12 | 336 |
| Villanova2-15B-A3B, Q6_K, thinking | 1 of 12 | 2 of 12 | 173 |
| Marlin-4B, Q8_0, **engine-small**, thinking | 1 of 12 | 3 of 12 | 46 |
| SmolSwarm-9B, Q8_0, **engine-small** | 6 of 12 | 7 of 12 | 147 |
| SmolSwarm-9B, Q8_0, **engine-small**, thinking | 4 of 12 | 5 of 12 | 268 |
| Lumine2-EN, Q8_0, **engine-small** | 0 of 12 | 0 of 12 | 10 |
| Lumine2-EN, Q8_0, **engine-small**, thinking | 0 of 12 | 0 of 12 | 310 |
| Minico-M2.1-1.7B, Q8_0, thinking | 7 of 12 | 7 of 12 | 269 |

## Memory

| Model and engine | Positions | Chats | MiB |
|---|---:|---:|---:|
| Qwen3.5-2B, Q8_0 | 262,144 | 1 | 5,732 |
| Qwen3.5-2B, Q8_0, **engine-dense** | 262,144 | 1 | 5,716 |
| Qwen3.5-2B, Q8_0, **engine-small** | 131,072 | 6 | 8,428 |
| Qwen3.5-4B, Q8_0 | 262,144 | 1 | 13,328 |
| Qwen3.5-4B, Q8_0, **engine-dense** | 262,144 | 1 | 14,800 |
| Qwen3.5-4B, Q8_0, **engine-small** | 131,072 | 6 | 15,896 |
| FrogNano-4B-2609, Q8_0 | 131,072 | 6 | 9,708 |
| FrogNano-4B-2609, Q8_0, **engine-dense** | 131,072 | 1 | 10,160 |
| FrogNano-4B-2609, Q8_0, **engine-small** | 131,072 | 6 | 15,896 |
| OpenFrogNano-4B, Q8_0, **engine-small** | 131,072 | 6 | 15,896 |
| OCC-4B, Q8_0, **engine-small** | 131,072 | 6 | 15,908 |
| Holo-3.1-9B, Q8_0 | 131,072 | 6 | 13,664 |
| Holo-3.1-9B, Q8_0, **engine-small** | 131,072 | 6 | 15,870 |
| Ling-3.0-tiny, Q8_0 | 131,072 | 6 | 9,824 |
| Ling-3.0-tiny, Q8_0, **engine-small** | 131,072 | 6 | 14,914 |
| LFM2.5-8B-A1B, Q8_0 | 131,072 | 6 | 11,094 |
| LFM3-1.7B, Q8_0 | 131,072 | 6 | 4,326 |
| gemma-4-E4B-it, Q8_0 | 131,072 | 6 | 8,384 |
| Spark-X2.6-4B, Q8_0 | 131,072 | 6 | 10,414 |
| Nanbeige4.3-3B, Q8_0 | 57,344 | 6 | 14,366 |
| Nanbeige4.3-3B, Q8_0, **engine-small** | 131,072 | 6 | 16,219 |
| Mellum2.1-12B-A2.5B-Instruct, Q8_0 | 65,536 | 6 | 14,224 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 131,072 | 6 | 13,900 |
| MiniCPM5-15B-A2.5B, Q4_K_M, **engine-small** | 131,072 | 6 | 15,898 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **llama.cpp, NVIDIA's branch** | 98,304 | 6 | 8,244 |
| Nemotron-Labs-Dory2.0-4B, Q8_0, **engine-small** | 131,072 | 6 | 15,573 |
| Villanova2-15B-A3B, Q6_K | 98,304 | 6 | 16,764 |
| Marlin-4B, Q8_0 | 131,072 | 6 | 9,722 |
| Marlin-4B, Q8_0, **engine-small** | 131,072 | 6 | 16,076 |
| SmolSwarm-9B, Q8_0 | 131,072 | 6 | 13,600 |
| SmolSwarm-9B, Q8_0, **engine-small** | 131,072 | 6 | 16,193 |
| Lumine2-EN, Q8_0 | 131,072 | 6 | 13,600 |
| Lumine2-EN, Q8_0, **engine-small** | 131,072 | 6 | 16,166 |
| Minico-M2.1-1.7B, Q8_0 | 131,072 | 6 | 4,328 |

## Notes

- **Qwen3.5-2B, Q8_0, engine-small:** speeds of 0.6.0; its small jobs and its searches were done with 0.3.0. Again with 0.6.0, all with reasoning: 68 of 99 small jobs, 5 of 12 searches.
- **Qwen3.5-4B, Q8_0, engine-small:** speeds of 0.6.0; its small jobs and its searches were done with 0.3.0. Again with 0.6.0, all with reasoning: 88 of 99 small jobs, 4 of 12 searches.
- **FrogNano-4B-2609, Q8_0, engine-small:** speeds of 0.6.0; its small jobs and its searches were done with 0.3.0. Again with 0.6.0, all with reasoning: 88 of 99 small jobs, 11 of 12 searches.
- **OpenFrogNano-4B, Q8_0, engine-small:** its small jobs were done with reasoning, at most 4,096 tokens of it. Its file has no draft layer: it drafts with the one of Qwen3.5-4B. The speed test for one chat is that of 0.6.2.
- **OCC-4B, Q8_0, engine-small:** its small jobs were done with reasoning, at most 4,096 tokens of it.
- **Holo-3.1-9B, Q8_0:** its small jobs were done with reasoning, at most 4,096 tokens of it.
- **Holo-3.1-9B, Q8_0, engine-small:** its small jobs were done with reasoning, at most 4,096 tokens of it. It puts Chinese, Korean and Russian words in Italian answers, on llama.cpp too.
- **LFM2.5-8B-A1B, Q8_0:** it reasons before every answer: all its small jobs and searches were done with reasoning on, at most 4,096 tokens of it.
- **Spark-X2.6-4B, Q8_0:** its reasoning, where it was on, was set to low effort.
- **Nanbeige4.3-3B, Q8_0:** its small jobs and searches were done with reasoning, at most 4,096 tokens of it, one at a time: six searches together filled the 57,344 positions that fit on the card, and all stopped with an error. Of the small jobs only the first two kinds were done, one in two.
- **Nanbeige4.3-3B, Q8_0, engine-small:** its small jobs were done with reasoning, at most 4,096 tokens of it. One rename in code of the sixteen never ended: its reply filled all the room it had, 27,000 tokens. Five of the six wrong tool answers hold two calls or more, where one was asked for.
- **MiniCPM5-15B-A2.5B, Q4_K_M:** a file of 4 bits: with 8 it does not fit beside the other programs on the card. Its searches were done one at a time: six together, in one shared context, wrote less than a word a second each.
- **MiniCPM5-15B-A2.5B, Q4_K_M, engine-small:** speeds of 0.6.0; its small jobs and its searches were done with 0.4.0. 62 of its 81 expert matrices stay in the file's 4-bit numbers, the rest goes to 8 bits; the speech programs were on the card.
- **Nemotron-Labs-Dory2.0-4B, Q8_0, llama.cpp, NVIDIA's branch:** with 2 loops; NVIDIA's branch of llama.cpp: the main one does not know this model yet.
- **Nemotron-Labs-Dory2.0-4B, Q8_0, engine-small:** with 2 loops; its small jobs were done with reasoning, at most 4,096 tokens of it. With 1 and 4 loops: [its section](SMALL_ENGINE.md#dory-20-more-loops-for-hard-work-fewer-for-easy-work).
- **Villanova2-15B-A3B, Q6_K:** with reasoning its small jobs go much better: 79 of 99 right, and 20 of the 24 invoices; but it gives up early when it searches.
- **Marlin-4B, Q8_0:** speeds only.
- **Marlin-4B, Q8_0, engine-small:** with at most 512 tokens of reasoning and temperature 0, as its authors advise. Its file has no draft layer: it drafts with the one of Qwen3.5-4B.
- **SmolSwarm-9B, Q8_0:** speeds only.
- **SmolSwarm-9B, Q8_0, engine-small:** its small jobs were done without reasoning, as its authors advise; with reasoning 84 of 99. Its file has no draft layer. Trained on mathematics only, says its page.
- **Lumine2-EN, Q8_0:** no searches.
- **Lumine2-EN, Q8_0, engine-small:** its small jobs were done without reasoning: with it 19 of 99. It answers the searches without calling a tool. llama.cpp gives the same picture, so it is the model and not the engine.
- **Minico-M2.1-1.7B, Q8_0:** it reasons before every answer, asked or not: its small jobs and searches had room for at most 4,096 tokens of it.

## The same searches again

Twelve questions are few. MiniCPM5-15B, without reasoning, did them again with words drawn at temperature 0.5:

| Engine | Right of 12, each round | Mean |
|---|---:|---:|
| llama.cpp | 8, 10, 9 | 9.0 |
| `engine-small` | 6, 9, 10, 8 | 8.3 |

The difference is within chance (Fisher's exact test, p = 0.63). **Read a distance of two or three answers in the table as none.**

With reasoning, on `engine-small` unless it is said, two rounds or more:

| Model | Searches | Right | Wrong | No answer |
|---|---:|---:|---:|---:|
| MiniCPM5-15B | 24 | 21 | 0 | 3 |
| Nanbeige4.3-3B | 36 | 32 | 2 | 2 |
| FrogNano-4B | 48 | 38 | 9 | 1 |
| SmolSwarm-9B | 24 | 5 | 5 | 14 |
| Marlin-4B | 24 | 3 | 8 | 13 |
| Minico-M2.1-1.7B, llama.cpp | 24 | 14 | 3 | 7 |
| Lumine2-EN | 24 | 0 | 15 | 9 |

In the number of right answers the first three differ by chance (Nanbeige against MiniCPM5 p = 1.00, against FrogNano p = 0.38). **No answer is better than a wrong one**: it can be seen.

## How they were tested

- **Small jobs**, in Italian: 24 messages about invoices whose six fields go into JSON, held to a schema; 24 error messages to sort into six kinds; 16 renames of a word in a piece of
  code, all the rest untouched; 20 requests that want one tool of six, or none. The 12 translations are short texts of a program: what is checked is that `{count}` and the like
  survive, **not how good the translation is**.
- **The searches** are on a private repository, so the questions are not here. The speeds can be repeated with `tools/bench_speed.py`.
- **Files of 8 bits**, but for MiniCPM5-15B. Reasoning is off unless it is said. SmolSwarm searched better without it: 6 of 12.
- **Not measured:** long work of an agent from start to end, other cards, other files of the same models.

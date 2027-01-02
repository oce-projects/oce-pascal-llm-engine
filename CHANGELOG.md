# Changelog

## 0.9.3 - 2027-01-02

**The last two small models measured, and two comparisons completed.** No engine and no server changes.

- **Minico-M2.1-1.7B, with llama.cpp**: 1.85 GB, 76 of 83 quick jobs right, renames left out, and 14 of 24 searches through code. It always reasons: 11.41 s a job, six at a time. MiniCPM5-15B takes 1.30 s and gets 83 of 83.
- **Lumine2-EN runs on `engine-small`** as it is: it has the shape of Qwen3.5-9B. Same perplexity as llama.cpp, 3.6427 against 3.6396. It is made to play video games, and is not for this work: 47 of 83 quick jobs, 0 of 36 searches.
- **SmolSwarm-9B and Marlin-4B against llama.cpp**, which 0.9.1 left out. SmolSwarm: Python 29.5 → 40.2 tokens/s, a file edited 29.0 → 117.4, six agents that read 80.7 → 47.4 s. Marlin, with the draft layer of Qwen3.5-4B:
  49.8 → 154.9, 48.5 → 227.0, 60.5 → 28.4 s. [All the tables](docs/SMALL_MODELS.md).
- **The advice does not change**: MiniCPM5-15B for reliable helpers, Ling-3.0-tiny and Qwen3.5-2B for speed.
- **Known limits:** one machine. Minico was not ported to `engine-small`, so it is measured without drafts. Its two rounds of searches are few: against MiniCPM5-15B's 21 of 24 the difference is at the edge of chance (Fisher's exact test, p = 0.049).

## 0.9.2 - 2027-01-02

**The first full report from another machine, and two corrections it brought.** No engine and no server changes. All three are thanks to [Martinedo](https://github.com/Martinedo).

- **Qwen4-35B-A3B on two other Tesla P40**, a file of 4 bits, `engine-q4e` of 0.9.0: Python 125.2 tokens/s, a prompt of 59,936 tokens read at 2,347.5 tokens/s, one of 130,577 at 2,225.5, JSON 12 of 12.
  It is the first row of [the table](benchmarks/README.md).
- **`tools/share_benchmark.py` leaves out host names and IP addresses**: `allowed_hosts` and any other setting with `host` in its name, and IPv4 addresses anywhere in the configuration. Before, they
  went into the report ([#4](https://github.com/oce-projects/oce-pascal-llm-engine/pull/4)). If you sent a report made before, look for your host names in it.
- **`VERSION` was still 0.8.0** in the releases from 0.8.1 to 0.9.1, so their reports name the wrong version. The new `tools/version.py --check` compares it with the other three places that hold the version.
- **Known limits:** the numbers of that report are its author's, we have not repeated them. A host name written as a value in `args`, and an IPv6 address, still go into a report: read it before you send it.

## 0.9.1 - 2027-01-02

**Two more small models measured, and a tool corrected.** Every engine and server is that of 0.9.0.

- **SmolSwarm-9B and Marlin-4B run on `engine-small`** as it is: they have the shapes of Qwen3.5-9B and 4B. Same perplexity as llama.cpp: 3.0578 against 3.0664, and 3.0742 against 3.0816.
- **Good at quick jobs, not at searches.** Renames left out, SmolSwarm got 83 of 83 right, Marlin 82 of 83. Of 24 searches through code, with reasoning, they found 5 and 3: MiniCPM5-15B found 21.
  So the advice does not change: [small models](docs/SMALL_MODELS.md).
- **`tools/graft_draft.py` corrected**: llama.cpp refused the files it made from newer GGUFs, those that list the recurrent layers one by one. Ours read them all the same. Files made before with such a model: make them again.
- **Known limits:** neither model was run through the speed tests with llama.cpp.

## 0.9.0 - 2027-01-02

**A tenth small model, ported because llama.cpp could not run it for several chats.** `engine-small` 0.7.0, its server 0.8.0; the other engines are those of 0.8.4.

- **Nanbeige4.3-3B on `engine-small`**: six chats at a time on one P40, 184.1 tokens/s in all (llama.cpp 132.4). Python at 43.0 tokens/s instead of 33.3, a file edited at 89.9 instead of 30.3, and six agents
  that read 7,500 tokens each are served in 70.2 s instead of 317.7. Six searches through code at once ran out of memory with llama.cpp: here they run. [More](docs/SMALL_ENGINE.md#nanbeige43-the-same-layers-twice)
- **Its searches, three rounds: 10, 12 and 10 right of 12.** The 12 of 12 of 0.8.2, one round with llama.cpp, was luck in part. It is as good as MiniCPM5-15B, within chance, and takes longer.
- **The same model as llama.cpp's**: perplexity 5.5882 against 5.5748, and 11.0340 against 11.0242 in longer windows. Keys and values are in 8 bits: about half the memory.
- **The server reads tokenizers of SentencePiece's kind** too, with the same tokens as the original on the 7 texts tried.
- **Error found before it came out**: the new kernel for writing missed an exchange between threads and wrote nonsense, while reading was right. The check that shows it is now done for every new model. [More](docs/SMALL_ENGINE.md#errors-made-on-the-way)
- **The older models**: the code for the card is the same, kernel by kernel, 441 of 441. Qwen3.5-2B, FrogNano-4B, Ling-3.0-tiny, MiniCPM5-15B and Dory 2.0 were run again
  with the new server: the same words as before, at the same speed within 2% or faster.
- **Known limits:** tried on one Tesla P40, with files in Q8_0. Five of its six wrong tool answers hold two calls or more where one was asked for, and one rename in code never ended.

## 0.8.4 - 2027-01-02

**Every Pascal card in one list, with a tick on those tested.** Pages only: every engine and server is that of 0.8.3.

- **[The list](docs/PASCAL_CARDS.md)**: 57 cards, Tesla, Quadro, GeForce, TITAN and the mining ones, with their memory, their chip and what to try first. Two are tested: **[we need your benchmark for the others](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3)**.
- **Quadro P4200, 8 GB, in a laptop**: the second card we measured. Qwen3.5-4B writes Python at 79.4 tokens/s, llama.cpp at 55.3, and a conversation of 65,536 tokens fits. [More](docs/HARDWARE.md#quadro-p4200-8-gb-in-a-laptop)
- **`tools/pascal_cards.py`** writes the list and its counts from one file of data.

## 0.8.3 - 2027-01-02

**The first change from someone else, and a request: benchmarks from your cards.** `engine-q4e` reads more files in whole numbers; the other engines and servers are those of 0.8.1.

- **`Q4E_PF_INT=8` reads Q5_K and Q6_K experts too**, each layer its own type, so files that mix types, such as Qwen4's UD-Q4_K_XL, can be read in whole numbers. Before, the engine refused
  them. On [Martinedo](https://github.com/Martinedo)'s two Tesla P40 a prompt of 64,000 tokens is read at 2,340 tokens/s instead of 1,139. Not the same bits as `0`, which stays what the engine does without the switch.
  Written by Martinedo ([#2](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2)), tried on a single P40 by [Riposte82](https://github.com/Riposte82) too. [More](docs/EXPERIMENTS.md#q5_k-and-q6_k)
- **Support this project with a benchmark.** Everything here was measured on one machine: [send the numbers of your cards](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3), good or bad. A comment of a few lines is enough.
- **The first numbers from other machines** are on the [benchmarks page](benchmarks/README.md#numbers-written-in-the-issues).
- **Known limits:** we tried the new types with the bench of the products, not with a whole model: that was done by Martinedo, on two cards.

## 0.8.2 - 2027-01-02

**The last small models measured, and how to use one engine for two levels of helpers.** Pages and numbers only: every engine and server is that of 0.8.1.

- **Two levels of helpers from one engine**: one that reasons, one that answers at once, by a setting of each request. Tried with an agent program: 12 answers right of 12. [How](docs/SMALL_ENGINE.md#two-levels-of-helpers-from-one-engine)
- **Without reasoning MiniCPM5-15B beats Qwen3.5-2B at quick jobs**: 83 right of 83 against 64, at 1.30 s a job against 0.96, renames in code left out: both fail them.
- **Nanbeige4.3-3B finds the most: 12 of 12 searches**, the only small model to do so, in one round. With llama.cpp it does them one at a time, 113 s each: it runs its 22 layers twice and keeps keys each time, so six searches together run out of memory. It is less good at filling in fields, 8 of 12; messages sorted, 12 of 12. The other small jobs are not done yet. Its port to `engine-small` is under way.
- **LFM2.5-8B done again with reasoning limited to 4,096 tokens**, and the speed tests of LFM3-1.7B, gemma-4-E4B and Mellum2.1-12B that were missing. None of these four is a better helper than the models that run here.
- **Inkling-2-Mini's jobs**, on Scream-P100's engine: 44 of 50 small jobs and 11 of 12 searches. Good, but one chat at a time. [More](docs/ROADMAP.md)

## 0.8.1 - 2027-01-01

**Three more small models, and drafts that no longer stop.** `engine-small` 0.6.2; its server and the other engines are those of 0.8.0.

- **OpenFrogNano-4B, OCC-4B and Holo-3.1-9B** run on `engine-small` and were measured with the others: [small models](docs/SMALL_MODELS.md). OpenFrogNano is as quick as FrogNano and as good
  at small jobs. Holo puts Chinese, Korean and Russian words in Italian answers, on llama.cpp too: it is not advised as a helper.
- **Error corrected: a chat alone could fall to the speed without drafts, and stay there.** Seen once: OpenFrogNano wrote Python at 87.8 tokens/s, after 132.4 at the start of the same run.
  The engine learns what a step of 1 to 8 tokens costs; a size that once looked dear was not tried again, and its price never changed. [More](docs/SMALL_ENGINE.md#the-price-of-a-step)
- **Newer GGUF files of the Qwen3.5 family** are read: those that join `attn_qkv` with `attn_gate`, and `ssm_beta` with `ssm_alpha`. Before, the engine closed with "no tensor".
- **`tools/graft_draft.py`** puts the draft layer of one file into another file of the same shape: OpenFrogNano's file has none, and drafts with Qwen3.5-4B's.
- **Dory 2.0: the twelve searches done three times.** 17, 24 and 20 right of 36 with 1, 2 and 4 loops; four loops take longest. [More](docs/SMALL_ENGINE.md#dory-20-more-loops-for-hard-work-fewer-for-easy-work)
- **A limit of 1,024 tokens of reasoning** is enough for the small jobs: with FrogNano-4B, MiniCPM5-15B and Ling-3.0-tiny as many right as with 65,536, give or take one.
- **The other models were run again** with this version: Qwen3.5-2B, FrogNano-4B, Ling-3.0-tiny, MiniCPM5-15B and Dory 2.0 write the same words as before, at the same speed within 2% or faster.
- **Known limits:** those of 0.8.0. The stop of the drafts was not made to happen again by itself: the correction was proved by giving the engine wrong prices.

## 0.8.0 - 2027-01-01

**The small engine sees pictures, and remembers twice as much.** `engine-small` 0.6.0 and its server 0.7.0; the other engines are those of 0.7.0.

- **Pictures for Qwen3.5-2B and 4B** (`--eyes`): screenshots in, text or places to click out. On 24 things to click in six screenshots of 1920 points: 20 right, llama.cpp 20; an answer in
  2.49 s instead of 4.38. The eyes' weights stay in the computer's memory. [More](docs/SMALL_ENGINE.md#pictures)
- **Keys in 8 bits** for the Qwen3.5 family and MiniCPM5: about half the memory for what was read, the same perplexity. [More](docs/SMALL_ENGINE.md#keys-in-8-bits)
  Six chats of Qwen3.5-4B share 542,720 positions instead of 268,288 in the same 15.5 GiB; those of Qwen3.5-2B take 8,428 MiB instead of 13,842.
- **Long prompts read faster** by the Qwen3.5 family: 130,000 tokens at 648 tokens/s instead of 591 with the 4B, at 1,652 instead of 1,486 with the 2B.
- **Errors corrected:** old numbers in memory after the last key of a page; a second of waiting before a request that had already come.
- **Known limits:** MiniCPM5-15B reads long prompts 8 to 17% slower than in 0.7.0; the eyes of Qwen3.5-9B are wider and are refused; no video; pictures were tried on one machine, one run each.

## 0.7.0 - 2027-01-01

**Small helpers, several at a time, on one card.** A new engine, `engine-small` 0.5.0, writes for up to 8 conversations together on one Tesla P40. Six models run on it, and twelve
small models were measured. The engines of 0.6.0 for larger models are unchanged, except `engine-dense` (below).

llama.cpp → **`engine-small`**:

| Model | One chat, tok/s | Six chats, in all | Six agents reading 7,500 tokens each | Searches in code right |
|---|---:|---:|---:|---:|
| **FrogNano-4B** | 49.4 → **139.2** | 172.6 → **249.2** | 68.9 s → **32.8 s** | 8 of 12, thinking |
| **Qwen3.5-4B** | 49.6 → **136.1** | 180.6 → **248.4** | 63.1 s → **32.8 s** | 6 of 12 |
| **Qwen3.5-2B** | 98.3 → **254.3** | 320.4 → **499.3** | 26.8 s → **13.4 s** | 5 of 12, thinking |
| **Ling-3.0-tiny** | 95.5 → **168.1** | 178.3 → **421.2** | 106.5 s → **14.7 s** | 7 of 12, thinking |
| **MiniCPM5-15B** | 72.3 → **102.9** | 187.4 → **289.0** | 113.2 s → **26.9 s** | 11 of 12, thinking |
| **Dory 2.0-4B, 2 loops** | 30.0 → **54.4** | 141.4 → **221.6** | 54.3 s → **39.2 s** | 9 of 12, thinking |

- **One step for all the chats.** The weights are read once for up to 8 tokens, of one chat or of eight. FrogNano-4B: 16.4 ms a step with one chat, 22.8 ms with six.
- **Nothing is read twice.** The state of every chat is kept in the computer's memory, its keys on the card in pages that chats can share. llama.cpp often read these models'
  conversations again from the start.
- **Drafts where they pay:** from the conversation, and from the draft layer of the Qwen3.5 files. With six chats they mostly stay off.
- **Experts read once.** In Ling-3.0-tiny and MiniCPM5-15B several chats often choose the same expert in the same step: its weights are read once for up to four of them. Six chats with
  MiniCPM5-15B: 217.7 to 294.2 tokens/s in all.
- **MiniCPM5-15B-A2.5B, 15 billion parameters on part of a card.** 62 of its 81 expert matrices are used in the 4-bit numbers of the file.
- **NVIDIA's Dory 2.0-4B, with the loops each request wants.** 24 of its 52 sub-layers can be gone through 1 to 4 times: more for hard work, fewer for easy work. Here every request says
  how many, or the server chooses: 4 when the request has tools, 2 otherwise. Chats with different numbers share the same steps, and a chat takes only the memory of its own loops.
  NVIDIA's branch of llama.cpp fixes the number when it starts. Its 16-bit file is read as it is. [More](docs/SMALL_ENGINE.md#dory-20-more-loops-for-hard-work-fewer-for-easy-work)
- **The same answers:** perplexity as llama.cpp's on FrogNano-4B, Ling-3.0-tiny, MiniCPM5-15B and Dory 2.0-4B; and word by word as far from a reading without rounding as llama.cpp is.
- **A server** (`engine-small/serve/small_server.py` 0.6.0): OpenAI's API with streaming, tools, reasoning apart, JSON Schemas held to, token by token.
  It reasons unless a request says not to, for 65,536 tokens at most: then it is asked to answer, without reading the conversation again. When a request names no
  sampling, the authors' advice for each model is used.
- **Two new documents:** [engine-small](docs/SMALL_ENGINE.md), with the errors made on the way, and [small models](docs/SMALL_MODELS.md): twelve models, their speeds, what each gets
  right. `tools/small_models.py` writes the second from `docs/data/small_models.json`.
- **`engine-dense` 0.4.0** runs Qwen3.5-2B, Qwen3.5-4B and FrogNano-4B too, one conversation at a time. Tables that a file keeps in F32 are cut to 8 bits when it is loaded.
- **Known limits:** in twelve searches through a large repository no small model found every answer. One machine, one run each. Images are not read.

## 0.6.0 - 2026-12-30

**A new engine that reads pages.** `engine-ocr` 0.2.0 runs Unlimited-OCR-2 on one Tesla P40, from the picture to the words, without PyTorch. The other engines are those of 0.5.0.

| 144 clean pages | Seconds a page | Pages with every number right |
|---|---:|---:|
| official code (4 pages) | 102.0 | - |
| prototype of 0.5.2, base mode | 1.45 | 142 |
| `engine-ocr`, base mode | 0.44 | 140 |
| `engine-ocr`, detailed mode, behind its server | 0.98 | 144 |

- **Kernels of its own** for the experts, the attention and the two picture encoders, with 8-bit weights and 16-bit vectors. The errors did not rise.
- **Pages enter when others end**, and a page that goes round in circles is stopped: three signs, none of them seen in the 1,024 pages that ended by themselves.
- **A detailed mode**, the default: up to 16 tiles and the whole view. On a real catalogue 1,234 part numbers of 1,234 are right.
- **A server** (`engine-ocr/serve/ocr_server.py` 0.1.0): PDFs and pictures in, Markdown and HTML tables out. It turns sideways pages, marks what it doubts, and compares the numbers with
  the PDF's own text. Its 8 tests need no card.
- **[OCR](docs/OCR.md) is rewritten**: speeds, errors on two real manuals, a PDF of 2,200 pages, how to start, what was tried and left out.
- **Qwen4 looks at pictures** in daily use, with Strata's encoder on the second card.
- **Known limits:** on sheets of two pages with merged cells 85.5 % of the numbers are right, 89.9 % with `cut`. Scans, photographs and handwriting were not tried.

## 0.5.2 - 2026-12-30

Documents only: the engines are those of 0.5.0.

- **Models that read documents** are on the [roadmap](docs/ROADMAP.md#models-that-read-documents-ocr), with a new page, [OCR](docs/OCR.md): what was tried, where the
  time goes, a prototype for Unlimited-OCR-2 (102 s a page to 1.45 with 144 synthetic pages at the same time, 7.7 on a real catalogue), the picture encoder of Qwen4 on a P40.
- **Corrected:** README and MODELS said that `engine-q4e` has no part for pictures. It has one, off and not tested.

## 0.5.1 - 2026-12-23

Documents only: the engines are those of 0.5.0.

- **One page of results.** `docs/RESULTS.md` is gone. What only it had is now in [ALL_RESULTS](docs/ALL_RESULTS.md): Qwen4 from the start, the three
  ways of reading a prompt, the long conversations, the times of a window, the first ports.
- **Tables that fit the page.** The tables of 15 and 9 columns are split into narrow ones; no number goes on two lines any more.

## 0.5.0 - 2026-12-23

One card, three cards, two new engines and five more models. Qwen4's numbers are those of before.

**Answers of the joined version.** The changes were measured each in its own build, then put together. The programs built from this tree were
compared with the earlier ones on 23 December, at temperature 0:

| Engine | Model | The same as before? |
|---|---|---|
| `engine-q4e` | Qwen4-35B-A3B, two cards | yes, 4 answers of 4 |
| `engine-dense` | Qwen3.8-27B, two cards | yes, 6 texts of 6, with and without drafts |
| `engine-oss` | GPT-OSS 20B, one card | yes, 6 texts of 6, with and without drafts |
| `engine-q4e` | Qwen3.6-35B-A3B, Groot-19B, Qwen3-Next-80B | **not checked yet**: they build, they were not started |

Ornith and Qwen3.6 on one card use the program of Qwen3.6, Qwen3-Coder-Next that of Qwen3-Next: not started in this version either. GPT-OSS
120B was measured with `engine-oss` 0.1.1; with 0.2.0 it was not started yet. All of this is in the [to-do list](docs/ROADMAP.md#to-do-first-what-050-left-open).

- **One card** (`Q4E_ONE_CARD=1`): both halves of `engine-q4e` in one graph. Qwen3.6-35B-A3B with experts of 3 and 4 bits writes Python at
  147.7 tokens/s (llama.cpp 57.6), with 131,072 positions. The next turn of a conversation is slower than llama.cpp's: 5.96 s against 4.36.
- **`engine-oss` 0.2.0**, new: GPT-OSS on one to three cards, with its own server. 120B on three cards, measured with version 0.1.1: 98.9
  tokens/s (llama.cpp 53.0). 20B on one card, with 0.2.0: 88.0 (75.4). What 0.2.0 adds: an attention kernel, 31.3 to 61.8 tokens/s after
  52,000 tokens and 392 to 253 s on 24 real requests; and drafts from a DFlash model, 86.2 to 113.4 tokens/s on six texts with the same
  words. **Both were tested on the 20B on one card only**, the drafts not behind the server.
- **`engine-dense` 0.3.0**, new: Qwen3.8-27B, a dense model, 57.4 tokens/s on two cards and 66.5 on three, drafts from its own draft layer.
- `engine-common`: the kernels that the two share.
- **Ornith 1.5 35B** (195.2 tokens/s), **Groot-19B-A3B** (196.4, `-DQ4E_NEXP=128`) and **Qwen3-Coder-Next** (143.6) on `engine-q4e`.
- The base of the rotary positions comes from the model's file. It was fixed in the code, and Qwen3-Coder-Next gave wrong answers.
- `tools/dflash_gguf.py`: a DFlash draft model as a GGUF file. `tools/all_results.py`, `tools/gains.py`: the pages with every number.
- **Documents**: ALL_RESULTS, GAINS, ENGINES, PORTING, HARDWARE, TROUBLESHOOTING, GLOSSARY, LEGAL, a security page, a citation file, forms for
  problems and for models. ROADMAP has the list of the models to optimize. Six new configurations.
- `NOTICE` names Project Neo's server, llama.cpp's model files, DFlash, and two forks of the first project whose work is in `engine-q4e`.
- **Not measured**: the quality of any model but Qwen4; more than one run of each test; any other machine.

## 0.4.0 - 2026-12-23

A third model, and a million positions. Qwen4 and Qwen3.6 gave the same text as with 0.3.0 in every answer compared (temperature 0: 4 for
Qwen4, 7 for Qwen3.6).

- **Qwen3-Next-80B-A3B**, original weights, experts of 3 and 4 bits, two P40: writes Python at 149.3 tokens/s (llama.cpp 45.8), reads
  19,619 tokens at 1,571.1 tokens/s (llama.cpp 1,245.0). A build of its own, `-DQ4E_QWEN3NEXT`. Its answers were not measured on the
  270 questions yet.
- **Reading in whole numbers for experts of 3 and 4 bits** (`Q4E_PF_INT=8` with IQ3_S, IQ4_XS and Q4_K): 479.9 to 1,571.1 tokens/s on
  this model. Bench `mb_pf8q.cu`.
- **Qwen4 with 1,048,576 positions on two cards**, measured to 977,004 tokens: `configs/p40-2x-q8-1m.json`.
- `tools/draft_vocab.py`: the list of draft tokens for a model with another vocabulary.
- Mistral 5 Nano measured on the original project's engine: [MODELS](docs/MODELS.md).

## 0.3.0 - 2026-12-23

A second model. For Qwen4 nothing changes: the new build gives the same four answers as the one before (`tools/known_answers.py`).

- **Qwen3.6-35B-A3B**, original weights, Q8_0, two P40: writes Python at 225.6 tokens/s (llama.cpp 55.0), reads 129,667 tokens at
  1,044.9 tokens/s (llama.cpp 603.9). A build of its own, `-DQ4E_QWEN36`. Its answers were not measured on the 270 questions yet.
- `src/q4e_dense.cuh`: attention over the whole context as a matrix product, in the reader and in windows; bench `mb_dense.cu`.
- `configs/p40-2x-qwen36-q8.json`; `tools/qwen36_gguf.py` turns Ollama's file into one that llama.cpp reads.
- Qwen4 measured with a conversation of 334,437 tokens.
- `Q4E_EXTRA_GGUF`: a draft layer in a file of its own. The log says when the conversation does not fit on the cards.
- Community benchmarks: `benchmarks/`, `tools/share_benchmark.py`, `tools/community_table.py`. The documents say that the engine is text only.

## 0.2.0 - 2026-12-23

The first release after 0.1.0. The engine is the one of 0.1.5, compared with 0.1.0 it writes 1.2 to 1.35 times as fast and reads long
prompts 2.1 times as fast.

- **Licence: Apache 2.0** for this project. The parts under the MIT licence keep it; `NOTICE` lists them, their texts are in `third_party/`.
- New documents: models, settings, architecture, notes on Pascal cards, how to repeat the measurements, daily running, short answers,
  contributing. README, setup and roadmap written again, with charts.
- `docs/data/results.json` and `tools/charts.py`: the results for programs, and the charts drawn from them.
- `tools/known_answers.py`: does an engine still give the same answers?
- Tesla P100: this version builds for `sm_60`. The writing kernels built that way were run on a P40 (`bench/mb_small.cu`): all the same bits.
  Never run on a P100.
- Gone: the base engine's long document, its profiles and its bench, replaced by the ones above; `tools/expert_routes/switch_when_idle.sh`.

## 0.1.6 - 2026-12-23

No change to the engine.

- `docs/RESULTS.md`: every version side by side: llama.cpp, 0.1.0, now; 40 recorded requests; window times; ways of reading; quality.
- `docs/EXPERIMENTS.md`: everything tried between 0.1.0 and 0.1.5, kept or not, the three-card bench included.
- `tools/replay/replay_requests.py`, `tools/replay/cache_sim.py`, `tools/window_times.py`: the tests behind those numbers.
- `engine-q4e/bench/discarded/`: the kernels that were left out, with their benches.
- `configs/p40-2x-q8.json`: the settings measured best (204,800 positions, windows of up to 5, chunks of 6144, 8-bit reading:
  `Q4E_PF_INT=0` for f32). `Q4E_PARK_PROMPT_MAX` is gone from both configurations.

## 0.1.5 - 2026-12-23

- Prompt reading with 16-bit activations (`src/q4e_pf8.cuh`, `dp2a`, sm_61 and later), off by default: the weights stay Q8_0, the
  activations are whole numbers with a scale a block of 32 values, a block's products are summed exactly. The sums are 1e-4 of their
  size away from the f32 path's (8 bits: 1e-2), so not the same bits. On two Tesla P40, 9 recorded prompts, 3,456 scored tokens:

  | Reading | tokens/s | mean -log p | likeliest token right |
  |---|---|---|---|
  | f32 | 1,162 | 2.60198 | 66.58 % |
  | 16 bits | 1,786 | 2.60093 | 66.49 % |
  | 8 bits | 2,236 | 2.61022 | 66.49 % |

  A new prompt of 22,549 tokens through the server: 1,149 / 1,870 / 2,489 tokens/s. 270 questions with checked answers, right ones: f32 262, 16 bits 260, 8 bits 260 at temperature 0; f32 261, 16 bits 265,
  8 bits 262 at 0.6.
- One switch for the three ways: `Q4E_PF_INT=0|8|16` (every read), `Q4E_PF_INT_FILE=FILE` (what the file says while it is there: no
  restart), `Q4E_PF_SEEDS=SEED:BITS,...` (requests with that seed alone), `Q4E_ON=pfi8|pfi16` (a bench's set). Gone:
  `Q4E_PF_I8_FILE`, `Q4E_PF_I8_SEED`.
- In both whole-number modes the experts' outputs wait for their sum as f16: 342 against 567 us for 2,048 tokens of a layer.
- The 8-bit products write the hidden values as whole numbers directly, without a conversion of their own.
- Benches: `mb_pf8` for both sizes, `mb_pf16` (a dense product three ways against exact sums), `mb_route` (router, choice, grouping, sums).
- Windows of 4 and 5 tokens: the dense products and the mixers' first one take two rows a warp and read every staged input once for both
  (`k_gq8_s`, `k_hcA_s`: `RW`). With 5 tokens those shared-memory reads were what a product waited for: 6176 rows 66.9 to 55.9 us. The
  same sums, the same bits (`bench/mb_warps.cu`: 46 comparisons, each repeated 2,000 times). A window of 5 in the engine: 20.94 to
  20.39 ms; 40 recorded requests give the same 40 answers, 139.5 against 137.3 tokens/s.
- `bench/mb_small.cu` waits for the clearing of the results before a kernel runs: it could clear them afterwards and report a difference.
- Tried and left out: 16-bit activations for the writing windows (a gain with 5 tokens alone, no more than the change above gives with the
  same bits; the experts' second product 57.3 to 66.8 us); two rows a warp for the experts and the mixers' second product; 16 warps a block.

## 0.1.4 - 2026-12-23

- A short prompt read after a long kept start uses the K/V rows in the cards' cache instead of bringing the whole conversation over the
  bus again (`Q4E_PF_KID`: 1 always, 0 never; by itself when the read is shorter than an eighth of what is before it): 114 tokens after
  a start of about 40,000 take 246 ms instead of 309.
- Drafts of sampled replies are weighed by measured chances (4,889 drafts of recorded requests at temperature 0.6): when the sampler's
  number does not fall on the draft layer's likeliest token, neither that token (28 % right) nor the drawn one (25 %) is worth a row.
  `Q4E_GUESS_P="first/product"` (0.30/0.42): 130.4 against 125.7 tokens/s over the same recorded replies.
- `Q4E_GUESSLOG=FILE`: numbers to choose drafts by (no tokens).
- Chunks of 6144 tokens for prompt reading where the memory is there. Windows of more than 5 tokens cost more a token than windows of 5
  on the P40: `--lookup 4` for long copies.

## 0.1.3 - 2026-12-23

- Kept conversations in shared pages (`src/q4e_pages.hpp`, `bench/test_pages.cpp`), in place of the parked ones. Conversations that start
  the same share the pages (512 positions) of their common start, and a prompt goes on from any mark (a kept recurrent state) up to where
  it differs: every `Q4E_CKP_EVERY` positions (8192, it was 65536), before a prompt's last token, and where an earlier prompt left the
  conversation. Before, a kept conversation was of use only to a prompt that started with all of it. Nothing is moved to close gaps (it
  took up to 4.8 s) and only new pages are copied: over 40 recorded requests the time spent keeping conversations goes from 9.40 to
  1.20 s. Gone: `Q4E_PARK_SWAP`, `Q4E_PARK_PROMPT_MAX`, `Q4E_PARK_PROMPT_EVICT`; without a conversation cache there are no marks.
- Prompt reading with 8-bit activations (`src/q4e_pf8.cuh`, `__dp4a`), off by default: about twice the speed (2,280 against 1,124 tokens/s
  for a prompt of 17,024 tokens on two P40), not the same bits. `Q4E_ON=pfi8`: always; `Q4E_PF_I8_FILE=FILE`: while the file exists;
  `Q4E_PF_I8_SEED=N`: for requests with that seed alone. In that mode the cards exchange f16 sums (`Q4E_OFF=pfh`: f32).
- Sampled replies: the 64 best tokens are found on the card right behind the window (`k_top_few`), and the draft layer picks its drafts
  with the random numbers the sampler will use (`Guess`, `Q4E_GUESS=0`: off): the same text, more drafts right.
- Experts picked by several rows of a window are read once for their gate and up products (from 3 rows on, `Q4E_OFF=smonce`).
- The draft layer launched right behind the window also with a Q8_0 token table.
- Both cards load at the same time (`Q4E_LOAD=turns`: one after the other): 167 s against 200 s for the Q8_0 file.
- `Q4E_BENCH_NLL=N`: the bench prints the mean -log p of the last N tokens of each text. `bench/mb_pf8.cu`, `bench/mb_top.cu`.

## 0.1.2 - 2026-12-23

- Shorter window kernels (`src/q4e_small.cuh`): Pascal keeps about 32 KB of code an SM and a window ran about 111 KB of it, read again
  from memory at every change of kernel. Loops instead of long unrolls, the same sums in the same order: the same bits. On two Tesla P40
  a window of 1 / 2 / 3 / 5 tokens goes from 12.85 / 16.31 / 19.46 / 26.42 ms to 11.25 / 13.54 / 16.05 / 22.20 ms.
- The exchange between the cards and the layer's combine in one launch, with 4-byte slots and a sentinel (half the PCIe bytes).
- The shared expert's gate and up rows in the experts' launch; the mixers' grids for the P40's 30 SMs.
- `Q4E_OFF=small` (or `smdense`, `smhc`, `smroute`, `smgu`, `smdown`, `smgdn`, `smx`, `xcs`, `gush`): back to the long kernels, whole or
  in part. `Q4E_BENCH_SETS="-small;;-xcs"`: the bench runs each set of options after one load and prints a hash of the residuals.
- `Q4E_ARMS`: draft policies taken in turn, one a request; `Q4E_DRAFTLOG=FILE`: rows, times and draft probabilities of every round.
- `bench/mb_small.cu` (old against short kernels, bit by bit), `mb_tune.cu` (grids and reads ahead), `mb_state.cu` (the recurrent state's
  least time), `mb_switch.cu` (what changing kernels costs), `mb_dp4a.cu` (the prompt reader's products with 8-bit activations).

## 0.1.1 - 2026-12-22

- `Q4E_SELDUMP=FILE` works while serving: the experts every token picked, for reply windows (with weights, window time and the rows
  kept) and prompt chunks. Numbers only, no text; off by default; it stops at `Q4E_SELDUMP_MIB` (512).
- `tools/expert_routes`: `routes_dump.cpp` records the picks of texts through llama.cpp, `routes_place.py` judges placements of whole
  experts on two and three cards from either recording.
- `tools/replay/request_study.py`: what saved points and drafts from written text could give, from recorded requests, without a card.
- `bench/mb_win3.cu`: a whole window with the model's sizes and the real exchanges on two or three cards, whole and part by part.
- `bench/mb_split3.cu`: a window's parts timed at a half and at the largest share of three cards, on one card.
- `bench/mb_q8x.cu`: the gate and up products of an expert cut for three and four cards.

## 0.1.0 - 2026-12-22

- Import of q4e from Scream-P100 `b202038` (MIT, Megla123), unchanged, as the first commit.
- Q8_0 routed experts for the decode windows, the one-token graph and the prompt path, with a check against the CPU
  (`engine-q4e/bench/mb_q8x.cu`).
- Container launcher, configurations for two Tesla P40 (8 bit and 6 bit), speed bench, results, setup steps and roadmap.

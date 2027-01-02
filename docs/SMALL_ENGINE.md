# engine-small: several helpers on one card

`engine-small` runs a small model on **one** Tesla P40, for up to **8 conversations at the same time**. It was written for one job: quick helpers that read code,
call tools and answer a bigger model. Measured on 1 and 2 January 2027 on one machine, one run each, with four speech programs asleep on the same card.

| Model | Licence | Kind | Program |
|---|---|---|---|
| [FrogNano-4B](https://huggingface.co/microsoft/FrogNano-4B-2609) | Apache 2.0 | dense, 3 layers of 4 recurrent | `build/qwen4b` |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache 2.0 | the same shape | `build/qwen4b` |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Apache 2.0 | the same shape, smaller | `build/qwen2b` |
| [OpenFrogNano-4B](https://huggingface.co/Tiiny/OpenFrogNano-4B) | Apache 2.0 | the same shape; its file has no draft layer | `build/qwen4b` |
| [OCC-4B](https://huggingface.co/occ-ai/OCC-4B) | Apache 2.0 | the same shape | `build/qwen4b` |
| [Marlin-4B](https://huggingface.co/SimeronAI/Marlin-4B) | Apache 2.0 | the same shape; its file has no draft layer | `build/qwen4b` |
| [Holo-3.1-9B](https://huggingface.co/Hcompany/Holo-3.1-9B) | Apache 2.0 | the shape of Qwen3.5-9B; no draft layer; not advised, [why](SMALL_MODELS.md#notes) | `build/qwen9b` |
| [SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B) | Apache 2.0 | the shape of Qwen3.5-9B; no draft layer in its file | `build/qwen9b` |
| [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) | Apache 2.0 | the shape of Qwen3.5-9B; made to play video games; not advised, [why](SMALL_MODELS.md#notes) | `build/qwen9b` |
| [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | MIT | experts, 3 layers of 4 recurrent | `build/ling` |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Apache 2.0 | experts, attention in every layer; a file of 4 bits | `build/minicpm5` |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | Apache 2.0 | dense, attention in every layer; its 22 layers are gone through twice | `build/nanbeige` |
| [Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) | OpenMDW 1.1 | dense, 23 recurrent layers and 6 of attention; 24 of its 52 sub-layers can be gone through up to 4 times | `build/dory` |

<!-- SPEED -->
llama.cpp → **this engine**. Writing, tokens a second:

| Model | Python, one chat | Italian, one chat | Edit of a file | six chats, in all |
|---|---:|---:|---:|---:|
| FrogNano-4B | 49.4 → **137.0** | 49.4 → **83.2** | 48.8 → **215.3** | 172.6 → **250.4** |
| Qwen3.5-4B | 49.6 → **141.4** | 49.1 → **84.6** | 48.1 → **220.0** | 180.6 → **249.6** |
| Qwen3.5-2B | 98.3 → **244.9** | 93.4 → **161.6** | 95.1 → **424.3** | 320.4 → **503.5** |
| Ling-3.0-tiny | 95.5 → **168.1** | 91.3 → **154.1** | 99.4 → **281.4** | 178.3 → **421.2** |
| MiniCPM5-15B | 72.3 → **102.3** | 72.3 → **101.4** | 69.2 → **215.8** | 187.4 → **286.9** |
| Nanbeige4.3-3B | 33.3 → **43.0** | 33.0 → **40.1** | 30.3 → **89.9** | 132.4 → **184.1** |
| Dory 2.0-4B, 2 loops | 30.0 → **54.4** | 29.0 → **49.3** | 30.4 → **153.1** | 141.4 → **221.6** |

Reading, and the work of agents:

| Model | Reading 17,000 tokens, tok/s | Next turn of an agent, s | Six agents, 7,500 tokens each, s | 12 searches in code, s |
|---|---:|---:|---:|---:|
| FrogNano-4B | 1,366 → **1,725** | 3.85 → **2.97** | 68.9 → **28.9** | 184.0 → **77.5** |
| Qwen3.5-4B | 1,360 → **1,719** | 3.94 → **2.63** | 63.1 → **32.9** | 179.7 → **78.3** |
| Qwen3.5-2B | 3,362 → **4,120** | 1.65 → **1.10** | 26.8 → **12.8** | 37.3 → **22.2** |
| Ling-3.0-tiny | 1,084 → **3,473** | 7.22 → **1.75** | 106.5 → **14.7** | 290.8 → **49.7** |
| MiniCPM5-15B | 880 → **1,567** | 6.98 → **3.73** | 113.2 → **26.8** | 312.0 → **142.7** |
| Nanbeige4.3-3B | 389 → **587** | 20.54 → **12.61** | 317.7 → **70.2** | - → **-** |
| Dory 2.0-4B, 2 loops | 1,020 → **1,261** | 4.01 → **3.43** | 54.3 → **39.2** | - → **-** |
<!-- /SPEED -->

OpenFrogNano-4B, OCC-4B, Marlin-4B, Holo-3.1-9B, SmolSwarm-9B and Lumine2-EN are in the tables of [small models](SMALL_MODELS.md).

Which of them to trust for what: [small models](SMALL_MODELS.md).

- **Why such a distance with several agents.** In the first four models most layers carry a state that cannot be wound back. llama.cpp keeps few of those states, so a chat that
  goes on was often read again from its first word. `engine-small` keeps the state of every chat, and reads only what is new.
- **`engine-dense` runs the Qwen3.5 models too**, for one conversation at a time. With several, `engine-small` is the one to use.

## Are the answers the same?

The perplexity of one text (this repository's own documents and sources), counted as llama.cpp's `llama-perplexity` counts it. Lower is better; equal means the same model.

| Model | Windows | llama.cpp | `engine-small` |
|---|---|---:|---:|
| FrogNano-4B | 8 of 2,048 tokens | 3.1045 ± 0.0692 | 3.1003 |
| FrogNano-4B | 6 of 8,192 tokens | 4.2760 ± 0.0637 | 4.2852 |
| OpenFrogNano-4B | 8 of 2,048 tokens | 3.1043 ± 0.0694 | 3.1113 |
| Holo-3.1-9B | 8 of 2,048 tokens | 3.1484 ± 0.0722 | 3.1439 |
| Holo-3.1-9B | 6 of 8,192 tokens | 3.9193 ± 0.0553 | 3.9104 |
| Marlin-4B | 8 of 2,048 tokens | 3.0816 ± 0.0699 | 3.0742 |
| SmolSwarm-9B | 8 of 2,048 tokens | 3.0664 ± 0.0706 | 3.0578 |
| Lumine2-EN | 8 of 2,048 tokens | 3.6396 ± 0.0930 | 3.6427 |
| Ling-3.0-tiny | 8 of 2,048 tokens | 3.5999 ± 0.0866 | 3.6014 |
| Ling-3.0-tiny | 6 of 8,192 tokens | 4.9318 ± 0.0778 | 4.9622 |
| MiniCPM5-15B | 8 of 2,048 tokens | 4.2426 ± 0.1113 | 4.2453 |
| MiniCPM5-15B | 6 of 8,192 tokens | 5.7650 ± 0.0905 | 5.7613 |
| Nanbeige4.3-3B | 8 of 2,048 tokens | 5.5748 ± 0.1790 | 5.5882 |
| Nanbeige4.3-3B | 6 of 8,192 tokens | 11.0242 ± 0.2510 | 11.0340 |

**Word by word.** One window of 8,192 tokens, 4,095 words: how far the loss of each word is from that of a prompt read without rounding (`SM_EXACT=1`).

| Model | llama.cpp, mean distance | `engine-small`, mean distance |
|---|---:|---:|
| FrogNano-4B | 0.0190 | 0.0170 |
| Ling-3.0-tiny | 0.0265 | 0.0287 |
| MiniCPM5-15B | 0.0433 | 0.0483 |
| Nanbeige4.3-3B | 0.2285 | 0.1797 |

Both engines round while they read, by about the same amount. MiniCPM5 feels it more than the others: a small change can pick other experts. Nanbeige feels it most, with llama.cpp too:
half of its words move by less than 0.0163 (llama.cpp 0.0228), a few by a great deal. The way without rounding is ours, and has keys in 8 bits as well.

**Its words do not depend on company.** Six different chats together gave the words that each gives alone, 150 of 150, with FrogNano-4B, Qwen3.5-2B, Holo-3.1-9B, Ling-3.0-tiny and Nanbeige4.3-3B; drafts change nothing either.
With MiniCPM5 company changes nothing (3 chats, 60 words of 60), but a chat that is taken up again from words already read may go on with other words, because the rounding of a
piece of text depends on what was read with it. Nanbeige does the same: chats that began with a few words already read for another one went on with other words after 33 to 142 of them.

## Start it

```bash
bash engine-small/build.sh        # in the image of SETUP; no card is needed to build. One model only: build.sh qwen4b
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 engine-small/serve/small_server.py --engine engine-small/build/qwen4b \
  --model /data/models/FrogNano-4B-2609-Q8_0.gguf --tok /data/prep-frognano --slots 6 --ctx 131072 --host 0.0.0.0 --port 8080
```

- **The model file:** a GGUF with every matrix at 8 bits (Q8_0); for MiniCPM5 the `Q4_K_M` file. Matrices in Q4_K, Q5_K and Q6_K are turned into 8 bits while loading, which was
  tried with MiniCPM5 only. For drafts, a file that holds the draft layer: FrogNano's has it. `tools/graft_draft.py` puts that of Qwen3.5-4B into a file without one, as was done for OpenFrogNano and Marlin.
- **`--tok`:** a folder with `tokenizer.json` and `chat_template.jinja` from the model's own page. The server sees from the template which family it is.
- **Python** needs `tokenizers` (0.22 and 1.0.1 tried: the same tokens) and `jinja2`.
- **The API** is OpenAI's: `/v1/chat/completions` with streaming, tools, `tool_choice`, `response_format` and `stop`; reasoning comes apart from the text.
  Penalties for repetition and presence are not there.

| Option or setting | Value | What it does |
|---|---|---|
| `--slots` | `6` | conversations at the same time, 1 to 8; the others wait |
| `--ctx` | `131072` | positions a conversation, at most |
| `--pool` | what fits | positions in all, shared by the chats and by what is kept |
| `--words` | the file in `engine/data` | the words the draft layer may say; `""`: no draft layer. Qwen3.5 family only |
| `--eyes` | none | the `mmproj` file of Qwen3.5-2B or 4B: [pictures](#pictures). The server then needs `Pillow` |
| `--sight` | `2048` | tokens of the largest picture; 32 x 32 points a token. Larger ones are made smaller |
| `SM_PICS` | `16` | pictures kept in the computer's memory |
| `SM_KEEP_MIB` | `300` | memory of the card left free |
| `SM_SNAPS` | `64` (Ling), `32` | places it can come back to, in the computer's memory: 23 MiB each for Ling, 57 MiB for a 4B. MiniCPM5 and Nanbeige need none |
| `SM_LOOKUP` | `7` | tokens copied from the conversation as drafts, at most; `0`: none |
| `SM_BETWEEN` | `4` | steps of writing between two chunks of reading |
| `SM_CHUNK`, `SM_KEYS` | `2048` (MiniCPM5: `1024` keys) | tokens read at once; keys looked at in one piece |
| `SM_TELL=1` | - | after every reply, what the engine believes a step of 1 to 8 tokens costs |
| `SM_PROF=1`, `SM_EXACT=1` | - | where the time goes; prompts read without rounding, slowly, as a check |
| `SM_THINK` | `1` | reasoning, when a request does not say and its reply may have 256 tokens or more. Small models need it; `reasoning_effort: none` or `enable_thinking: false` in a request turns it off |
| `SM_THINK_BUDGET` | `65536` | the most tokens of reasoning; then it is asked to answer, and there is always room left for the answer. A request can set its own: `thinking_budget`, or `reasoning.max_tokens`. `0`: no end |
| `SM_EIGHT=1` | - | MiniCPM5: all its experts in 8 bits. Slower, and more memory: a check |
| `SM_TEMP`, `SM_TOP_P`, `SM_TOP_K` | Ling `1.0`, `0.95`, `20`; MiniCPM5 `1.0`, `0.95`, `0`; Qwen3.5, FrogNano and Nanbeige `0.6`, `0.95`, `20` with reasoning, `0.7`, `0.8`, `20` without | for requests that name none: the advice of the models' authors (Nanbeige's give none without reasoning) |
| `SM_LOOPS` | `auto` | Dory 2.0: the loops of a request that names none. `auto`: [by the work](#dory-20-more-loops-for-hard-work-fewer-for-easy-work); `1` to `4`: always so many |
| `SM_LAST_LOOP=1` | - | Dory 2.0: one set of keys for all the loops |
| `SM_TELL_SCHEMA` | `0` | `1`: a JSON Schema is also added to the question. It made Ling's answers worse on invoices |

<!-- MEMORY -->
**Memory** of the card, with six chats of up to 131,072 positions:

| Model | MiB | Positions in all |
|---|---:|---:|
| FrogNano-4B | 15,896 | 542,720 |
| Qwen3.5-4B | 15,896 | 542,720 |
| Qwen3.5-2B | 8,428 | 786,432 |
| Ling-3.0-tiny | 14,914 | 786,432 |
| MiniCPM5-15B | 15,898 | 317,440 |
| Nanbeige4.3-3B | 16,219 | 129,024 |
| Dory 2.0-4B, 2 loops | 15,573 | 274,432 |
<!-- /MEMORY -->

## Pictures

The Qwen3.5 models can see. With `--eyes` and the `mmproj` file of Qwen3.5-2B or 4B, `engine-small` reads PNG, JPEG and whatever else Pillow opens, sent as OpenAI's API wants them:
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. Addresses on the network are refused.

Qwen3.5-4B, 8 bits, on one P40. Six screenshots of a program, 24 things to click named in words; the same files, questions and sizes for both:

| | llama.cpp | `engine-small` |
|---|---:|---:|
| Right clicks, pictures of 1920 points | 20 of 24 | 20 of 24 |
| Right clicks, pictures of 1280 points | 11 of 24 | 13 of 24 |
| Time of an answer, 1920 points, median | 4.38 s | **2.49 s** |
| Time of an answer, 1280 points, median | 1.90 s | **1.12 s** |
| A screenshot described in 160 tokens, median of 6 | 6.87 s | **3.65 s** |
| A question about two pictures | 7.96 s | **2.53 s** |
| Three questions on three pictures, all at once | 11.35 s | **7.18 s** |
| A second question on the same picture | 0.41 s | 0.21 s |

One run each; two or three clicks of difference are chance. The screenshots are private, so they are not here.

- **The eyes cost the card almost nothing.** Their weights stay in the computer's memory and go through the card a layer at a time, while the next layer is already on its way; the room they
  work in is the one that reading uses. 1920 x 1088 points, 2,040 tokens: 1.06 s on the card.
- **A picture is looked at once.** Its tokens have a name made from its points, so the next turn finds the conversation where it was.
- **Where things are:** each token turns to its time, row and column, as Qwen trained it.
- **Against llama.cpp's own vectors**, made on a processor: mean cosine 0.997 on a large picture, 0.987 on a small one. A check in plain floating point stands as far from llama.cpp (0.992).
- **Only these eyes:** 24 layers, 1,024 numbers wide. Those of Qwen3.5-9B are wider and are refused. Holo-3.1-9B, of that shape and made for screens, was tried with llama.cpp:
  21 of 24 at 1920 points in 6.85 s, 17 of 24 at 1280 in 2.56 s. No video.

## Reasoning, with an end

The server lets a model reason first, unless a request says not to. In the twelve searches through code it took MiniCPM5-15B from 7 right to 11, and FrogNano-4B from 6 to 8;
Ling-3.0-tiny and Qwen3.5-2B gained nothing, Qwen3.5-4B went from 6 to 5. But a small model may not stop: FrogNano-4B at temperature 0, six jobs at a time, wrote 2,427 to 6,300
tokens about a single invoice, and one reply reached the 6,300 it was allowed without an answer. Two things keep this in check.

- **A limit** (`SM_THINK_BUDGET`, 65,536 tokens; a request may set its own). At the limit the server stops the writing, adds the sentence Qwen trained its models to end their
  reasoning with, and lets the model go on from there. The conversation is not read again: only those 26 tokens. It works with JSON Schemas and tools too.
- **The sampling the authors advise** for reasoning, when a request names none. At temperature 0 reasoning repeats itself.

The small jobs of [SMALL_MODELS.md](SMALL_MODELS.md), one in two, six at a time, with reasoning and the authors' temperature:

<!-- BUDGET -->
| Model | Limit, tokens | Jobs right | Tokens a reply, mean | Longest reply | Time a job, six at once |
|---|---:|---:|---:|---:|---:|
| FrogNano-4B | 1,024 | 44 of 50 | 920 | 3,001 | 24.6 s |
| FrogNano-4B | 65,536 | 44 of 50 | 3,249 | 24,729 | 83.8 s |
| MiniCPM5-15B | 1,024 | 45 of 50 | 859 | 2,908 | 20.5 s |
| MiniCPM5-15B | 65,536 | 46 of 50 | 1,592 | 6,822 | 39.1 s |
| Ling-3.0-tiny | 1,024 | 43 of 50 | 674 | 2,873 | 10.1 s |
| Ling-3.0-tiny | 65,536 | 43 of 50 | 1,657 | 20,540 | 20.3 s |
<!-- /BUDGET -->

**For small jobs 1,024 tokens are enough**: as many right as with 65,536, give or take one, and for the 4B in less than a third of the time. Searches and long work were not tried with so low a limit.

## Two levels of helpers from one engine

A bigger model that gives work to helpers can use one engine for two kinds of them, because reasoning is a choice of each request. With MiniCPM5-15B:

| Level | Request | Work |
|---|---|---|
| Careful | `"chat_template_kwargs": {"enable_thinking": true}` | searches through code, long files, long summaries |
| Quick | `"chat_template_kwargs": {"enable_thinking": false}`, `"temperature": 0` | sorting, taking data out of texts, translating |

In the agent program the two are two entries with the same address and different settings. **The quick level does not need a smaller model:**

| Job, six at a time, no reasoning | Qwen3.5-2B | MiniCPM5-15B |
|---|---:|---:|
| Invoices to JSON | 15 of 24 | 24 of 24 |
| Messages sorted into kinds | 17 of 24 | 24 of 24 |
| The right tool called | 17 of 20 | 20 of 20 |
| Translations | 12 of 12 | 12 of 12 |
| Summaries | 3 of 3 | 3 of 3 |
| **In all** | **64 of 83** | **83 of 83** |
| Mean time a job | 0.96 s | 1.30 s |

Renaming a function through a file is not in the table: both fail it (0 and 3 of 16), so a helper should not edit code. Reasoning does not save the 2B: 66 of 83, at 27.96 s a job.

Tried for real on 2 January 2027: an agent program of ours, in a container without the internet, started four helpers at once, two of each level, three times. The helpers were MiniCPM5-15B on one card;
the model that gives the orders was a script, so this shows that the pieces fit, not how well a model picks the level. All 12 answers were right, and the two kinds of request arrived as meant.

- **The first quick helper is not quick.** Its instructions and tools are about 9,100 tokens: the first time they took 15 s to read, with three other helpers reading too. They stay in memory: after that the
  first reply took 0.3 to 1.5 s. The two quick jobs ended after 25.7, 11.5 and 5.4 s; all four after 51.2, 51.7 and 78.3 s.
- **Cap the helpers at the engine's chats** (`--slots`). More than that wait their turn in the server. If the program counts a limit for each entry, the two entries add up: give each half.
- **Do not trust a helper.** Have it name the file and the line, and have the bigger model open that line. In 24 searches with reasoning MiniCPM5-15B gave 21 right answers, no wrong one and 3 times none; FrogNano-4B, in 48, 38 right,
  9 wrong and one none; Nanbeige4.3-3B, in 36, 32 right, 2 wrong and 2 none.

## Dory 2.0: more loops for hard work, fewer for easy work

NVIDIA's [Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) has 52 sub-layers. The 24 in the middle can be gone through 1, 2, 3 or 4 times before a word comes out. More loops
cost time and give better answers; the file is the same. NVIDIA advises 2 to begin with, 4 for agents' work, 1 when time matters most.

`engine-small` takes the number of loops **from each request**, and chats with different numbers share the same steps: in a step, the first loop is done for all of them, the
fourth only for those that asked for four.

| In the request | Loops |
|---|---|
| `"loops": 1` to `4` (or `num_loops`, `chat_template_kwargs.num_loops`, `vllm_xargs.num_loops`) | that many |
| `reasoning_effort`: `none` or `minimal`, `low`, `medium`, `high` | 1, 2, 3, 4 |
| nothing, and it has tools | 4: hard work |
| nothing, and no tools | 2: easy work |

`SM_LOOPS=2` in the environment gives every request without a number of its own two loops, whatever it asks.

<!-- DORY SPEED -->
| llama.cpp → **this engine** | 1 loop | 2 loops | 4 loops |
|---|---:|---:|---:|
| One chat, Python, tok/s | 46.9 → **76.0** | 32.8 → **54.6** | 20.3 → **33.6** |
| One chat, Italian, tok/s | 47.1 → **71.6** | 32.9 → **49.6** | 20.3 → **31.4** |
| Edit of a file, tok/s | 46.4 → **274.0** | 32.1 → **193.3** | 19.9 → **120.9** |
| Two chats, in all, tok/s | 90.9 → **132.6** | 63.2 → **93.8** | 39.5 → **58.9** |
| Six chats, in all, tok/s | 200.7 → **311.6** | 141.4 → **221.6** | 89.6 → **138.8** |
| Reading 10,000 tokens, tok/s | 1,626 → **2,032** | 1,104 → **1,388** | 671 → **847** |
| Six agents, 7,000 tokens each and 300 to write, s | 36.9 → **26.9** | 54.3 → **39.2** | 87.6 → **64.0** |
<!-- /DORY SPEED -->

Other prompts than those of the first table of this page, where llama.cpp had one chat of 131,072 positions and not six in 98,304: so its numbers differ a little.

The same model as NVIDIA's own branch of llama.cpp: perplexity of 4 windows of 2,048 tokens of this repository's text.

<!-- DORY SAME -->
| Loops | llama.cpp, 16 bits | llama.cpp, 8 bits | `engine-small`, 8 bits |
|---:|---:|---:|---:|
| 1 | 2.5069 ± 0.0696 | 2.5062 | 2.5068 |
| 2 | 2.4038 ± 0.0642 | 2.4054 | 2.4044 |
| 4 | 2.3608 ± 0.0625 | 2.3606 | 2.3582 |
<!-- /DORY SAME -->

What the loops are worth on our own work, with reasoning, temperature 1.0 as NVIDIA advises, and a limit of 4,096 tokens of reasoning:

<!-- DORY WORK -->
| Loops | Small jobs right | Tokens a job | Time a job, six at once | Searches right | Tokens a search | Time for the twelve |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 of 50 | 2,421 | 54.8 s | 7 of 12 | 2,136 | 221.9 s |
| 2 | 39 of 50 | 2,362 | 79.4 s | 9 of 12 | 2,745 | 336.5 s |
| 4 | 42 of 50 | 2,369 | 125.3 s | 6 of 12 | 2,586 | 461.6 s |
<!-- /DORY WORK -->

The twelve searches were done twice more: **one round says little.**

| Loops | Searches right, three rounds | In all | Time for the twelve, mean |
|---:|---:|---:|---:|
| 1 | 7, 6, 4 | 17 of 36 | 204.4 s |
| 2 | 9, 7, 8 | 24 of 36 | 326.7 s |
| 4 | 6, 6, 8 | 20 of 36 | 420.1 s |

These differences can still be chance (Fisher's test, 2 loops against 4: p = 0.47; against 1: p = 0.15). What is sure is the time: four loops take longer and did not find more.
In the small jobs they got 42 of 50 right, two loops 39. The server's own choice for requests with tools, 4 loops, follows NVIDIA's advice for hard work, not these searches: `SM_LOOPS=2` changes it.

- **NVIDIA's file as it is.** The matrices of its 16-bit file are cut to 8 bits while loading, as `llama-quantize` does. A Q8_0 file works too.
- **Keys as many as the loops.** Every loop has keys of its own: 12 KiB a token for the layers outside the loops and 12 more a loop. A chat with two loops takes 36 KiB a token, one with
  four 60. `SM_LAST_LOOP=1` keeps only the last loop's, as NVIDIA describes: less memory, slightly other words.
  Perplexity over four windows of 8,192 tokens, all the loops' keys and the last loop's only: 3.4634 and 3.4465 with two loops, 3.3290 and 3.3540 with four.
- **No draft layer.** Drafts come from the conversation only. NVIDIA also drafts with the model itself at one loop; here a word with one loop takes 45% of the time of one with four, so there is little to win. Not tried.
- **Its languages.** NVIDIA's page names English only.

## Nanbeige4.3: the same layers twice

Nanbeige4.3-3B has 22 layers and goes through all of them twice for every word. The file is small, 4.43 GB, but a word costs what 44 layers cost, and each time has keys and values of its own.

| | llama.cpp | `engine-small` |
|---|---:|---:|
| Bytes a position | 180,224 | 93,632 |
| Positions in all, six chats, beside four speech programs | 57,344 | 129,024 |
| Twelve searches in code, one at a time | 12 right, 1,359 s | not run |
| Twelve searches in code, six at a time | out of memory | 10, 12 and 10 right in three rounds; 710 s a round, mean |

- **Why it was ported.** With llama.cpp it was the only small model to find 12 of 12, but one search at a time. Here six run together, and twelve take about half the time.
- **Twelve of twelve was luck in part.** In three rounds it found 32 of 36: 2 answers were wrong, both to the same question, and 2 were missing after 14 turns. MiniCPM5-15B found 21 of 24, and
  the difference is chance (Fisher's test, p = 1.00). MiniCPM5 did its twelve in 261 s.
- **What it is good at:** 10 renames in code right of 16, the most of all the small models here, and every message sorted, 24 of 24. Still too few to let it edit code alone.
- **What it is bad at:** calling one tool, 14 of 20: it likes to call two at once. And it reasons at length: 3,214 tokens for an invoice, 192 s with six at a time. One rename never ended, and filled its 27,000 tokens.
- **A step** takes 25.3 ms for one chat and 32.0 for six. It has no draft layer: drafts come from the conversation only.
- **Its languages.** Its page names English and Chinese. Our jobs are in Italian: no strange word in 252 answers, one Chinese word in the 27 texts of the speed test.
- **For agents** its authors advise temperature 1.0, for the rest 0.6. The server takes 0.6 when a request names none; the searches were done at 0 and, twice, at 0.6.
- **Its tokenizer** is of another kind (SentencePiece). The server's tokens were compared with the original's on 7 texts: the same.

## Keys in 8 bits

The keys and values of what was read are whole numbers of 8 bits for the Qwen3.5 family, MiniCPM5 and Nanbeige: a scale every 32 numbers of a key, a scale for each value. They were 16-bit floats in 0.7.0.

| | 16 bits (0.7.0) | 8 bits |
|---|---:|---:|
| Bytes a position, Qwen3.5-4B, without the draft layer | 32,768 | 16,960 |
| Bytes a position, MiniCPM5-15B, all layers | 28,672 | 14,896 |
| Perplexity, FrogNano-4B, 6 windows of 8,192 tokens | 4.2852 | 4.2712 |
| Perplexity, Qwen3.5-4B, 6 windows of 8,192 tokens | 4.3246 | 4.3146 |
| Perplexity, Qwen3.5-2B, 6 windows of 8,192 tokens | 4.6223 | 4.6208 |
| Perplexity, MiniCPM5-15B, 6 windows of 8,192 tokens | 5.7613 | 5.7603 |
| Mean distance, word by word, from a reading without rounding: FrogNano-4B | 0.0170 | 0.0182 |
| the same, Qwen3.5-4B | 0.0152 | 0.0189 |
| the same, Qwen3.5-2B | 0.0116 | 0.0125 |
| the same, MiniCPM5-15B | 0.0476 | 0.0494 |

- **Written as they are used.** Keys lie in tiles of 32, sixteen numbers of a key together; values lie number by number. A prompt is read straight from the pages: before, every piece
  of a prompt copied all the keys again.
- **MiniCPM5-15B: steps faster, reading slower.** After 17,000 tokens a step takes 12.5 ms instead of 14.6, but the prompt is read at 1,522 tokens/s instead of 1,664;
  one of 130,000 tokens at 352 instead of 422. Its room for what was read doubles; the slower reading is not solved.
- **The words are not those of 16 bits, letter by letter.** At temperature 0 the two went apart after 12 to 200 words: the distance above, seen from near.

## Two models on one card

Two programs, one for each model, 3 chats of up to 65,536 positions each, four speech programs asleep on the same card (6,665 MiB of its 24 GB).

<!-- PAIRS -->
| Pair | MiB, the two models | One chat each, tok/s: alone → together | Two chats each, in all: alone → together |
|---|---:|---:|---:|
| MiniCPM5-15B + Qwen3.5-2B | 13,802 + 3,105 | 100.9 → 53.5; 157.2 → 62.0 | 155.4 → 81.2; 255.6 → 106.3 |
| Ling-3.0-tiny + FrogNano-4B | 10,057 + 6,598 | 158.4 → 71.7; 79.4 → 38.1 | 229.7 → 109.3; 136.3 → 63.9 |
| MiniCPM5-15B + Ling-3.0-tiny | they do not fit | - | - |
| Ling-3.0-tiny + Qwen3.5-2B | 10,489 + 5,457 | 159.2 → 80.0; 157.2 → 65.3 | 230.0 → 121.1; 255.4 → 110.9 |
| FrogNano-4B + Qwen3.5-2B | 9,334 + 4,561 | 79.3 → 41.0; 157.3 → 62.9 | 136.6 → 69.0; 255.4 → 109.0 |
<!-- /PAIRS -->

**The card is shared, not doubled.** When both write, each goes at 39 to 53% of its own speed. Two models are worth it when one of them is mostly idle, or when they do different jobs;
for more chats of one kind, one model with more `--slots` writes more in all.

## How it works

```mermaid
flowchart LR
  A[Chats] --> B{Something to read?}
  B -- a long piece --> C[A chunk of up to 2,048 tokens]
  B -- a few tokens --> D
  C --> D[A step: one token a chat, and drafts]
  D --> E[Right drafts stay, the state goes back to the last right one]
  E --> D
  C --> F[(States kept in the computer's memory)]
  F --> B
```

- **A step reads the weights once for all the chats.** Memory is what a P40 lacks, not arithmetic. On FrogNano a step takes 16.5 ms for one chat and 22.9 ms for six.
- **Drafts only where they pay.** The engine measures what one more token adds to a step and how often drafts hold. Alone, a chat writes up to three times as fast with them; with
  six chats they mostly stay off.
- **The price of a step is learned while it writes**: [below](#the-price-of-a-step).
- **A wrong draft costs nothing later.** The recurrent state after every token of a step is written aside; the right one is copied back.
- **Keys in pages** of 2,048 or 4,096 positions, shared between chats that begin the same way.
- **Reading** goes in whole numbers of 8 bits (`dp4a`), like the other engines here.
- **An expert is read once.** In the two models with experts, chats often choose the same one in the same step. A step of six different chats with MiniCPM5 asks 96 times for an
  expert and reads 54. The card first lists who wants what, then multiplies each expert by up to four vectors together.

### The price of a step

A draft is worth writing if what it may bring is more than what one more token adds to the step. So the engine keeps the time of a step of 1, 2, ... 8 tokens, and corrects it at every step.

Until 0.6.1 it corrected only the size just used. A size that once looked dear was never used again, so its price never came down, and a chat alone wrote without drafts from then on.
Since 0.6.2 a pause counts three times the usual step at most, and the sizes not used go slowly back to the first guess, moved by as much as the one in use.

OpenFrogNano-4B, one chat, tokens/s. Both rules were told at the start that steps of 2 to 8 tokens cost four times what they do:

| | Python | JavaScript | Edit of a file |
|---|---:|---:|---:|
| old rule, first replies | 59.9 | 60.2 | 60.1 |
| old rule, again | 60.5 | 60.2 | 60.3 |
| **new rule**, first replies | 84.0 | 164.2 | 186.7 |
| **new rule**, again | 132.7 | 166.9 | 195.1 |
| 0.6.2 with the right prices | 132.1 | 166.9 | 194.1 |

The words are the same with both. The stop seen in a real run was not made to happen again without the wrong prices.

### MiniCPM5: a model of 15 billion parameters beside other programs

- **Four bits stay four bits.** At 8 bits its experts alone would fill the room that the other programs leave. 62 of the 81 expert matrices are used in the file's own numbers (Q4_K), put
  in another order; the 19 that the file keeps in more bits go to 8.
- **A multiply-add opens a weight.** Half a byte is placed inside a floating-point number, and one operation gives the weight with its scale and its lowest value.
- **Attention in whole numbers while reading.** Keys, values and questions go to 8 bits a piece at a time, and a single kernel does scores, maxima and sums.
- **A chat can come back to any word**, not only to marked places: there is no recurrent state to keep.

| File in `engine-small/` | What it holds |
|---|---|
| `src/small.cu` | the engine: chats, steps, chunks, drafts, what is kept, the protocol |
| `src/sm_core.hpp`, `src/sm_kern.cuh` | what every model uses: the card, the matrices, the choice of the words |
| `src/ling_model.hpp`, `src/lg_kern.cuh` | Ling: recurrent layers, compressed attention |
| `src/minicpm_model.hpp`, `src/mc_kern.cuh` | MiniCPM5: attention, reading with experts in 4 bits |
| `src/nanbeige_model.hpp`, `src/nb_kern.cuh` | Nanbeige4.3: the layers gone through twice, attention while writing |
| `src/sm_att.cuh` | reading over keys in 8 bits, for the Qwen3.5 family, MiniCPM5 and Nanbeige |
| `src/sm_exp.cuh` | the experts of both: who takes a token, products, sharing |
| `src/qwen_model.hpp`, `src/qw_kern.cuh` | the Qwen3.5 family: recurrent layers, attention, the draft layer |
| `src/qwen_eye.hpp`, `src/qw_eye.cuh` | the eyes of Qwen3.5: cutting the picture, 24 layers, the joining of 4 pieces |
| `src/dory_model.hpp`, `src/dy_kern.cuh` | Dory 2.0: the loops, its recurrent layers, attention without positions |
| `serve/small_server.py` | the OpenAI API and the four chat formats |
| `serve/shape.py` | holds a reply to a JSON Schema; its test needs no card: `python3 engine-small/serve/shape.py` |

It uses kernels of `engine-common`, `engine-dense`, `engine-oss` and `engine-ocr`, and the GGUF reader of `engine-q4e`.

## Errors made on the way

| What was seen | Why |
|---|---|
| other numbers at every reading | a sum over a block was called twice in a row: some threads still read the first result while others wrote the second. One barrier |
| six chats slower than five | with 6 or 7 vectors the product kernel did not fit in 128 registers and kept numbers in the card's memory. The same sums in another order: 29.8 → 22.9 ms a step |
| one word a second with a JSON Schema | the engine waited for news before looking at the line it already had |
| empty lines without end inside JSON | the rules allowed any amount of space; now as much as llama.cpp's grammars |
| empty answers while thinking, 5 of 12 with Qwen3.5-4B | the model wrote a tool call without closing its reasoning, and the server took the call for a thought. Now a call ends the reasoning |
| MiniCPM5 reasoned although reasoning was off; 2 messages of 24 sorted wrong, a tool not called | `/think` is a word of its own in this model, and the tokenizer found it inside `</think>`: the end of the reasoning arrived in three pieces. Now the server cuts at every word of this kind, and a test compares its tokens with the tokenizer's |
| MiniCPM5 reading four to five times slower with a better kernel | 8 questions a thread did not fit in the registers. With 4 they do |
| Dory 2.0 copied a file slower than it wrote a new one, 56.9 against 70.2 tokens/s, all with one loop | the engine believed a step with drafts to cost what it costs with two loops. Now every number of loops has its own times, learned while it writes: 274.0 |
| inside WSL2 the engine closed at the fifth request | every place to come back to is kept in locked memory, and WSL2 gives about 1 GB of it. Now the others go in common memory |
| the server did not start with the newest `tokenizers` | 1.0 cuts text with another object than 0.x. Now both work |
| a prompt almost as long as the context refused, with one chat | one page too many was asked for |
| a check of "last loop's keys only" that gave the very same number | the text was read in one piece, and a piece does not look at keys of another one. Done again over 8,192 tokens |
| the eyes right at the first look and wrong at the second (cosine 0.197) | the places after the last piece of a picture held old memory, and its scales were not numbers. Now they are zero, and so are the scales of keys past the last |
| a second lost twice in every request with a picture | the engine waited for news although lines were already there: the "one word a second" of above, by another door |
| a chat alone at 87.8 tokens/s, it had written at 132.4 | a step with drafts once looked too dear, and was not tried again: [the price of a step](#the-price-of-a-step) |
| "no tensor blk.0.attn_qkv.weight" with a new file | newer files join four matrices in two. Now both forms are read |
| a JSON reply cut short after `"steps": -` | in a Python pattern `$` also holds before a last new line: "-" and a new line passed for the beginning of a number |
| Nanbeige wrote nonsense, although it read well: perplexity 87.4 by the way of writing, 3.5 by the way of reading | the greatest of 32 numbers, looked for 8 at a time, missed the last exchange between threads; for 16 at a time, MiniCPM5, the same code was right. Reading one text by the way of writing (`SM_EXACT=1`) shows it at once: now every new model does it |
| llama.cpp refused a file made by `graft_draft.py`: "wrong array length" | newer files list which layers are recurrent, an entry a layer, and the added draft layer had none. Our engine does not read that list, so it did not notice. Now both read the file, and give the same numbers as without the added layer |

## Not done

- Other cards, more than one card: not tried. Other file formats: see [above](#start-it).
- MiniCPM5's experts in Q5_K and Q6_K in the file's own bits: they are read at 8 bits. It would save about 0.95 GB, computed from the sizes, not tried.
- Sound and video. Pictures for the other models: MiniCPM5, Nanbeige, Ling and Dory 2.0 read text only.
- Ling and Dory 2.0 keep their keys in 16 bits.

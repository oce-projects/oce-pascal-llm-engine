# Gains: every model, before and after

<!-- written by tools/gains.py from docs/data/gains.json: change those, not this page -->

What runs better with this project's engines, model by model. **Before** is llama.cpp on the same cards, with the same file unless a note
says otherwise. **After** is this project's engine. All speeds are in tokens per second.

Machine: three Tesla P40 24 GB (PCIe 3.0, x8, x8 and x16), Xeon E5-2699 v4, 128 GB of RAM. The same requests, in the same order, went to both
engines ([`tools/bench_speed.py`](../tools/bench_speed.py)). Single runs of 23 December 2026: read differences below 5% as none.

## Writing

A Python module of 900 tokens, temperature 0.

| Model | Cards | Before | After | Gain |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 2 | 39.8 | **168.8** | **4.2 times** |
| Qwen3.6-35B-A3B | 2 | 55.0 | **225.4** | **4.1 times** |
| Ornith 1.5 35B | 2 | 53.6 | **195.2** | **3.6 times** |
| Qwen3-Coder-Next | 2 | 43.8 | **143.6** | **3.3 times** |
| Qwen3-Next-80B-A3B | 2 | 45.8 | **149.3** | **3.3 times** |
| Qwen3.6-35B-A3B, one card | 1 | 57.6 | **147.7** | **2.6 times** |
| Mistral 5 Nano 95B-A7B | 3, then 2 | 33.7 | **76.3** | **2.3 times** |
| Groot-19B-A3B | 2 | - | **196.4** | - |

## Reading

A new prompt, none of it in the cache.

| Model | 20,000 tokens: before | after | 60,000 tokens: before | after |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | - | - | - | - |
| Qwen3.6-35B-A3B | 1,560 | **2,663** | 995 | **1,732** |
| Ornith 1.5 35B | 1,527 | **2,658** | 992 | **1,727** |
| Qwen3-Coder-Next | 1,210 | **1,493** | 807 | **1,068** |
| Qwen3-Next-80B-A3B | 1,245 | **1,571** | 825 | **1,105** |
| Qwen3.6-35B-A3B, one card | 881 | **1,343** | - | **862** |
| Mistral 5 Nano 95B-A7B | 512 | **1,075** | 384 | **1,049** |
| Groot-19B-A3B | - | **2,755** | - | **1,768** |

## Real work

24 requests that a coding agent made in earnest, with prompts from 8,000 to 58,000 tokens, asked again one after the other at temperature 0.
Most of each prompt is the one before, so the cache counts. The requests are private: only the times are published.

| Model | Time for all, before | after | First token, before | after |
|---|---:|---:|---:|---:|
| Ornith 1.5 35B | 192.7 s | **80.4 s** | 1.66 s | **0.74 s** |

Tool calls with valid arguments, of those made:

| Model | Before | After |
|---|---:|---:|
| Ornith 1.5 35B | 28 of 31 | 31 of 32 |

## What each model lets the cards divide

A card can only help where the work splits into parts that do not wait for each other. This is what was found, model by model.

### Qwen4-35B-A3B

Q8_0, 60.0 GB with 21.8 GB of it in RAM. 256 experts, 8 a token; 30 recurrent layers, 10 of attention over 2,048 chosen positions. Engine: engine-q4e. State: **optimized**: speed and answers measured.

Recurrent layers, attention heads, rows of every expert and output words are all cut in half. The cards add their two halves twice a layer. The attention looks at 2,048 chosen positions at most, so writing does not slow down in long conversations. The draft layer in the file gives 1 to 4 tokens to check together.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 39.8 | 168.8 | **4.2 times** |
| JavaScript | 35.3 | 187.6 | **5.3 times** |
| Italian text | 38.3 | 105.9 | **2.8 times** |
| Python, thinking first | 33.4 | 123.8 | **3.7 times** |
| Prompt of 130,000 tokens | 503.0 | 2,345.0 | **4.7 times** |

The reading row at 130,000 tokens was taken before with 104,611 tokens and after with 129,705.

### Qwen3.6-35B-A3B

Q8_0, 37.8 GB. 256 experts, 8 a token; 30 recurrent layers, 10 of attention over all positions. Engine: engine-q4e, build `Q4E_QWEN36`. State: works, answers being checked.

Recurrent layers, attention heads, rows of every expert and output words are all cut in half. The cards add their two halves twice a layer. The attention sees every position, so the positions are shared out between groups of processors and the partial results are joined. The draft layer in the file gives 1 to 4 tokens to check together.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 55.0 | 225.4 | **4.1 times** |
| JavaScript | 55.0 | 225.1 | **4.1 times** |
| Italian text | 55.1 | 150.5 | **2.7 times** |
| Python, thinking first | 55.9 | 178.2 | **3.2 times** |
| Edit of a file | 54.2 | 278.0 | **5.1 times** |
| Prompt of 20,000 tokens | 1,560.4 | 2,663.0 | **1.7 times** |
| Prompt of 60,000 tokens | 994.9 | 1,732.0 | **1.7 times** |
| Prompt of 130,000 tokens | 603.9 | 1,045.3 | **1.7 times** |

### Ornith 1.5 35B

Q8_0. a model trained on the shape of Qwen3.6-35B-A3B. Engine: engine-q4e, build `Q4E_QWEN36`. State: works, answers not checked with the 270 questions.

The same as Qwen3.6-35B-A3B: no line of code was needed. **Any model with the shape of Qwen3.6 can run this way.**

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 53.6 | 195.2 | **3.6 times** |
| JavaScript | 55.5 | 204.6 | **3.7 times** |
| Italian text | 56.2 | 140.0 | **2.5 times** |
| Python, thinking first | 54.0 | 150.5 | **2.8 times** |
| Edit of a file | 53.7 | 270.2 | **5.0 times** |
| Prompt of 20,000 tokens | 1,527.3 | 2,658.1 | **1.7 times** |
| Prompt of 60,000 tokens | 992.3 | 1,727.1 | **1.7 times** |
| Prompt of 130,000 tokens | 603.0 | 1,044.0 | **1.7 times** |

### Qwen3-Coder-Next

experts in IQ3_S and Q4_K, the rest Q8_0, 39.3 GB. the shape of Qwen3-Next-80B; no draft layer published. Engine: engine-q4e, build `Q4E_QWEN3NEXT`. State: works, answers not checked with the 270 questions.

Recurrent layers, attention heads, rows of every expert and output words are all cut in half. The cards add their two halves twice a layer. Its only drafts are copies from the text before, which is why it gains more in edits than in new text.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 43.8 | 143.6 | **3.3 times** |
| JavaScript | 45.5 | 138.9 | **3.1 times** |
| Italian text | 45.6 | 115.0 | **2.5 times** |
| Python, thinking first | 45.5 | 132.2 | **2.9 times** |
| Edit of a file | 44.7 | 182.8 | **4.1 times** |
| Prompt of 20,000 tokens | 1,209.5 | 1,492.9 | **1.2 times** |
| Prompt of 60,000 tokens | 807.1 | 1,068.4 | **1.3 times** |

### Qwen3-Next-80B-A3B

experts in IQ3_S and Q4_K, the rest Q8_0; draft layer in a file of its own, 39.3 GB. 512 experts, 10 a token; 36 recurrent layers, 12 of attention. Engine: engine-q4e, build `Q4E_QWEN3NEXT`. State: works, answers not checked with the 270 questions.

Recurrent layers, attention heads, rows of every expert and output words are all cut in half. The cards add their two halves twice a layer. With 512 experts the reading of a prompt meets fewer tokens an expert, so the experts are read in whole numbers of 3 and 4 bits as they are in the file.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 45.8 | 149.3 | **3.3 times** |
| JavaScript | 45.9 | 169.3 | **3.7 times** |
| Italian text | 45.9 | 120.6 | **2.6 times** |
| Python, thinking first | 45.9 | 145.1 | **3.2 times** |
| Edit of a file | 45.2 | 183.8 | **4.1 times** |
| Prompt of 20,000 tokens | 1,245.0 | 1,571.1 | **1.3 times** |
| Prompt of 60,000 tokens | 825.2 | 1,104.6 | **1.3 times** |
| Prompt of 130,000 tokens | 510.6 | - | - |

### Qwen3.6-35B-A3B, one card

experts in IQ3_S and Q4_K, the rest Q8_0, 18.4 GB. the same model in a file that fits one card. Engine: engine-q4e, build `Q4E_QWEN36`, `Q4E_ONE_CARD=1`. State: works, answers being checked.

Nothing to divide between cards. Both halves of the engine run on one card, in one graph: the card works on one half while the other waits for its sum. The gain comes from kernels written for the model and from the draft layer.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 57.6 | 147.7 | **2.6 times** |
| JavaScript | 57.3 | 142.8 | **2.5 times** |
| Italian text | 57.1 | 93.8 | **1.6 times** |
| Python, thinking first | 57.3 | 115.0 | **2.0 times** |
| Edit of a file | 56.2 | 189.8 | **3.4 times** |
| Prompt of 20,000 tokens | 880.8 | 1,343.0 | **1.5 times** |
| Prompt of 60,000 tokens | - | 862.3 | - |
| Prompt of 130,000 tokens | - | 525.3 | - |

### Mistral 5 Nano 95B-A7B

MXFP4, 53.4 GB. 512 experts, 10 a token. Engine: engine-m5n of the original project, built for Pascal. State: runs, not in this repository.

The original engine keeps every layer on two cards and the experts that do not fit in the machine's memory, close to the cards when they are asked for. llama.cpp needs three cards for the same file. This project only built the engine for Pascal and measured it.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 33.7 | 76.3 | **2.3 times** |
| JavaScript | 33.8 | 77.6 | **2.3 times** |
| Italian text | 33.8 | 77.8 | **2.3 times** |
| Python, thinking first | 33.6 | 77.6 | **2.3 times** |
| Edit of a file | 32.1 | 105.8 | **3.3 times** |
| Prompt of 20,000 tokens | 512.4 | 1,075.2 | **2.1 times** |
| Prompt of 60,000 tokens | 384.3 | 1,049.1 | **2.7 times** |

### Groot-19B-A3B

Q8_0, 20.2 GB. the shape of Qwen3.6 with 128 experts in place of 256. Engine: engine-q4e, builds `Q4E_QWEN36` and `Q4E_NEXP=128`. State: works, answers not checked with the 270 questions.

The same as Qwen3.6-35B-A3B, with one constant changed. Fewer experts make a window of several tokens share more of them.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | - | 196.4 | - |
| JavaScript | - | 225.6 | - |
| Italian text | - | 191.4 | - |
| Python, thinking first | - | 150.0 | - |
| Edit of a file | - | 288.4 | - |
| Prompt of 20,000 tokens | - | 2,755.4 | - |
| Prompt of 60,000 tokens | - | 1,768.5 | - |
| Prompt of 130,000 tokens | - | 1,057.7 | - |

Its Italian is broken on both engines (Italian, Spanish and English mixed in one sentence): that is the model, not the engine.

## Not done yet

Models measured with llama.cpp only. **The last column is a hypothesis**, not a measure.

| Model | Cards | Before: writing | Before: reading 20,000 | What could be divided |
|---|---:|---:|---:|---|
| GPT-OSS 120B | 3 | - | - | The 8 groups of attention heads, the 2,880 hidden units of every expert and the output words are shared out by what each card has free, so the split is not even. The even layers keep the last 8,192 positions only: that is what makes room for 131,072 positions beside the model. |
| GPT-OSS 20B, two cards | 2 | - | - | As in the 120B, in two equal halves. The words are those of one card. |
| GPT-OSS 20B, one card | 1 | 75.4 | 925 | Nothing to divide: the gain is only in the kernels. The memory of the card is already the limit in writing, so there is little left to win. |
| Qwen3-Coder-30B-A3B | 2 | - | - | Heads by group, rows of the experts, output words: all three, as in GPT-OSS. No recurrent layers. No draft layer in the file. |
| Gemma 4 26B-A4B | 2 | - | - | Experts and dense part by rows, output words. The heads come in 8 groups in most layers and 2 in the others. |
| Nemotron 3.5 Lightning 30B-A3B | 2 | - | - | Experts by rows, output words. The recurrent layers need kernels of their own. |
| Gemma 4 26B-A4B, one card | 1 | 52.7 | 644 | Only the kernels, as with GPT-OSS 20B. |
| GLM-4.7-Flash, one card | 1 | 53.9 | - | Only the kernels. |
| LFM2.5-24B-A2B, one card | 1 | 74.2 | 1,368 | Only the kernels. |
| MiniCPM5-15B-A2.5B, one card | 1 | 67.7 | 776 | Only the kernels. |
| Qwen3.8-27B | 2 | - | - | All of it, by rows: a dense model reads every weight for every token, so each card added takes its whole share. The draft layer would help more than with experts, because a window of 4 tokens reads the weights once. |
| Gemma 4 31B | 2 | - | - | All of it, by rows. |
| Devstral Small 2 24B | 2 | - | - | All of it, by rows. |

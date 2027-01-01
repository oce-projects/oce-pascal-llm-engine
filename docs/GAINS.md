# Gains: every model, before and after

<!-- written by tools/gains.py from docs/data/gains.json: change those, not this page -->

What runs better with this project's engines, model by model. **Before** is llama.cpp on the same cards, with the same file unless a note
says otherwise. **After** is this project's engine. All speeds are in tokens per second.

Machine: three Tesla P40 24 GB (PCIe 3.0, x8, x8 and x16), Xeon E5-2699 v4, 128 GB of RAM. The same requests, in the same order, went to both
engines ([`tools/bench_speed.py`](../tools/bench_speed.py)). Single runs of 23 December 2026, of 1 January 2027 for those of `engine-small`: read differences below 5% as none.

## Writing

A Python module of 900 tokens, temperature 0.

| Model | Cards | Before | After | Gain |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 2 | 39.8 | **168.8** | **4.2 times** |
| Qwen3.6-35B-A3B | 2 | 55.0 | **225.4** | **4.1 times** |
| Ornith 1.5 35B | 2 | 53.6 | **195.2** | **3.6 times** |
| Groot-19B-A3B | 2 | 56.6 | **196.4** | **3.5 times** |
| Qwen3-Coder-Next | 2 | 43.8 | **143.6** | **3.3 times** |
| Qwen3-Next-80B-A3B | 2 | 45.8 | **149.3** | **3.3 times** |
| Qwen3.5-4B, one card | 1 | 49.6 | **141.4** | **2.9 times** |
| FrogNano-4B, one card | 1 | 49.4 | **137.0** | **2.8 times** |
| Qwen3.6-35B-A3B, one card | 1 | 57.6 | **147.7** | **2.6 times** |
| Qwen3.5-2B, one card | 1 | 98.3 | **244.9** | **2.5 times** |
| Mistral 5 Nano 95B-A7B | 3, then 2 | 33.7 | **76.3** | **2.3 times** |
| GPT-OSS 120B | 3 | 53.0 | **98.9** | **1.9 times** |
| Dory 2.0-4B, 2 loops, one card | 1 | 30.0 | **54.4** | **1.8 times** |
| Ling-3.0-tiny, one card | 1 | 95.5 | **168.1** | **1.8 times** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 1 | 72.3 | **102.3** | **1.4 times** |
| GPT-OSS 20B, one card | 1 | 75.4 | **88.0** | **1.2 times** |
| Qwen3.8-27B | 2 | - | **57.4** | - |
| Qwen3.8-27B, three cards | 3 | - | **66.5** | - |

## Reading

A new prompt, none of it in the cache.

| Model | 20,000 tokens: before | after | 60,000 tokens: before | after |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | - | - | - | - |
| Qwen3.6-35B-A3B | 1,560 | **2,663** | 995 | **1,732** |
| Ornith 1.5 35B | 1,527 | **2,658** | 992 | **1,727** |
| Groot-19B-A3B | 1,690 | **2,755** | 1,058 | **1,768** |
| Qwen3-Coder-Next | 1,210 | **1,493** | 807 | **1,068** |
| Qwen3-Next-80B-A3B | 1,245 | **1,571** | 825 | **1,105** |
| Qwen3.5-4B, one card | 1,360 | **1,719** | 717 | **1,058** |
| FrogNano-4B, one card | 1,366 | **1,725** | 720 | **1,059** |
| Qwen3.6-35B-A3B, one card | 881 | **1,343** | - | **862** |
| Qwen3.5-2B, one card | 3,362 | **4,120** | 1,838 | **2,648** |
| Mistral 5 Nano 95B-A7B | 512 | **1,075** | 384 | **1,049** |
| GPT-OSS 120B | 1,024 | **1,177** | 741 | **777** |
| Dory 2.0-4B, 2 loops, one card | 1,020 | **1,261** | 677 | **802** |
| Ling-3.0-tiny, one card | 1,084 | **3,473** | 369 | **1,741** |
| MiniCPM5-15B-A2.5B, 4 bits, one card | 880 | **1,567** | 348 | **699** |
| GPT-OSS 20B, one card | 925 | **1,429** | - | **788** |
| Qwen3.8-27B | - | **580** | - | **433** |
| Qwen3.8-27B, three cards | - | **696** | - | **496** |

## Real work

24 requests that a coding agent made in earnest, with prompts from 8,000 to 58,000 tokens, asked again one after the other at temperature 0.
Most of each prompt is the one before, so the cache counts. The requests are private: only the times are published.

| Model | Time for all, before | after | First token, before | after |
|---|---:|---:|---:|---:|
| Ornith 1.5 35B | 192.7 s | **80.4 s** | 1.66 s | **0.74 s** |
| Groot-19B-A3B | 174.8 s | **78.6 s** | 1.55 s | **0.67 s** |
| GPT-OSS 120B | 371.6 s | **331.3 s** | 2.71 s | **1.23 s** |

Tool calls with valid arguments, of those made:

| Model | Before | After |
|---|---:|---:|
| Ornith 1.5 35B | 28 of 31 | 31 of 32 |
| Groot-19B-A3B | 25 of 26 | 25 of 26 |
| GPT-OSS 120B | 14 of 15 | 9 of 9 |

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

### Groot-19B-A3B

Q8_0, 20.2 GB. the shape of Qwen3.6 with 128 experts in place of 256. Engine: engine-q4e, builds `Q4E_QWEN36` and `Q4E_NEXP=128`. State: works, answers not checked with the 270 questions.

The same as Qwen3.6-35B-A3B, with one constant changed. Fewer experts make a window of several tokens share more of them.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 56.6 | 196.4 | **3.5 times** |
| JavaScript | 57.4 | 225.6 | **3.9 times** |
| Italian text | 56.7 | 191.4 | **3.4 times** |
| Python, thinking first | 57.1 | 150.0 | **2.6 times** |
| Edit of a file | 56.0 | 288.4 | **5.1 times** |
| Prompt of 20,000 tokens | 1,689.6 | 2,755.4 | **1.6 times** |
| Prompt of 60,000 tokens | 1,058.1 | 1,768.5 | **1.7 times** |
| Prompt of 130,000 tokens | 627.9 | 1,057.7 | **1.7 times** |

Its Italian is broken on both engines (Italian, Spanish and English mixed in one sentence): that is the model, not the engine.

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

### Qwen3.5-4B, one card

Q8_0, 4.5 GB. dense; 24 recurrent layers, 8 of attention. Engine: engine-small. State: works; [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

The same program as FrogNano-4B.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 49.6 | 141.4 | **2.9 times** |
| JavaScript | 49.2 | 165.2 | **3.4 times** |
| Italian text | 49.1 | 84.6 | **1.7 times** |
| Python, thinking first | 49.3 | 108.9 | **2.2 times** |
| Edit of a file | 48.1 | 220.0 | **4.6 times** |
| Prompt of 20,000 tokens | 1,360.3 | 1,718.9 | **1.3 times** |
| Prompt of 60,000 tokens | 717.4 | 1,058.5 | **1.5 times** |
| Prompt of 130,000 tokens | 402.9 | 648.4 | **1.6 times** |

### FrogNano-4B, one card

Q8_0, 4.6 GB. dense; 24 recurrent layers, 8 of attention; a fine-tune of Qwen3.5-4B by Microsoft, listed as a model of its own. Engine: engine-small. State: works; perplexity as llama.cpp, [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

Nothing to divide. Alone, the gain comes from the draft layer in the file; with several chats, from reading the weights once for all of them: six chats write 250 tokens/s together, 173 with llama.cpp ([small models](SMALL_MODELS.md)).

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 49.4 | 137.0 | **2.8 times** |
| JavaScript | 49.1 | 160.3 | **3.3 times** |
| Italian text | 49.4 | 83.2 | **1.7 times** |
| Python, thinking first | 49.3 | 136.0 | **2.8 times** |
| Edit of a file | 48.8 | 215.3 | **4.4 times** |
| Prompt of 20,000 tokens | 1,366.5 | 1,724.8 | **1.3 times** |
| Prompt of 60,000 tokens | 719.8 | 1,059.4 | **1.5 times** |
| Prompt of 130,000 tokens | 403.4 | 646.9 | **1.6 times** |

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

### Qwen3.5-2B, one card

Q8_0, 2.0 GB. dense; 18 recurrent layers, 6 of attention. Engine: engine-small. State: works; [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

The same engine with a smaller shape.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 98.3 | 244.9 | **2.5 times** |
| JavaScript | 95.2 | 316.3 | **3.3 times** |
| Italian text | 93.4 | 161.6 | **1.7 times** |
| Python, thinking first | 97.8 | 242.8 | **2.5 times** |
| Edit of a file | 95.1 | 424.3 | **4.5 times** |
| Prompt of 20,000 tokens | 3,361.7 | 4,119.5 | **1.2 times** |
| Prompt of 60,000 tokens | 1,838.5 | 2,647.7 | **1.4 times** |
| Prompt of 130,000 tokens | 1,049.8 | 1,652.3 | **1.6 times** |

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

### GPT-OSS 120B

MXFP4 experts, Q8_0 the rest, 63.4 GB. 128 experts, 4 a token; attention over 128 positions and over all, layer by layer in turn. Engine: engine-oss. State: works, answers not checked with the 270 questions.

The 8 groups of attention heads, the 2,880 hidden units of every expert and the output words are shared out by what each card has free, so the split is not even. The even layers keep the last 8,192 positions only: that is what makes room for 131,072 positions beside the model.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 53.0 | 98.9 | **1.9 times** |
| JavaScript | 50.6 | 104.6 | **2.1 times** |
| Italian text | 50.5 | 99.0 | **2.0 times** |
| Python, thinking first | 50.6 | 93.4 | **1.8 times** |
| Edit of a file | 50.2 | 125.8 | **2.5 times** |
| Prompt of 20,000 tokens | 1,023.7 | 1,177.1 | **1.1 times** |
| Prompt of 60,000 tokens | 740.6 | 777.2 | **1.0 times** |
| Prompt of 130,000 tokens | - | 484.6 | - |

The word hidden in the long prompts did not come back within the test's few tokens (before and after): the model thinks before it answers.

Measured with version 0.1.1 of the engine. 0.2.0, faster in long texts, was tested on the 20B only.

### Dory 2.0-4B, 2 loops, one card

NVIDIA's BF16, 8.2 GB, cut to 8 bits while loading. dense; 23 recurrent layers, 6 of attention; the 24 sub-layers in the middle are gone through 1 to 4 times. Engine: engine-small. State: works; perplexity as llama.cpp, [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

Nothing to divide. Two loops read 76 sub-layers of weights a word instead of 52. With several chats the weights are read once for all of them, whatever the number of loops of each. No draft layer in the file.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 30.0 | 54.4 | **1.8 times** |
| JavaScript | 30.9 | 58.0 | **1.9 times** |
| Italian text | 29.0 | 49.3 | **1.7 times** |
| Python, thinking first | 30.8 | 57.5 | **1.9 times** |
| Edit of a file | 30.4 | 153.1 | **5.0 times** |
| Prompt of 20,000 tokens | 1,019.5 | 1,260.8 | **1.2 times** |
| Prompt of 60,000 tokens | 676.6 | 802.2 | **1.2 times** |
| Prompt of 130,000 tokens | 431.1 | 502.2 | **1.2 times** |

### Ling-3.0-tiny, one card

Q8_0, 8.4 GB. 128 experts, 8 a token; 18 recurrent layers, 6 of compressed attention. Engine: engine-small. State: works; perplexity as llama.cpp, [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

Nothing to divide. A token needs 1.2 GB of the 8.4, and 0.7 GB of that are shared by all the chats of a step. No draft layer in the file: drafts are copied from the conversation.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 95.5 | 168.1 | **1.8 times** |
| JavaScript | 102.2 | 177.5 | **1.7 times** |
| Italian text | 91.3 | 154.1 | **1.7 times** |
| Python, thinking first | 102.1 | 164.5 | **1.6 times** |
| Edit of a file | 99.4 | 281.4 | **2.8 times** |
| Prompt of 20,000 tokens | 1,084.5 | 3,472.8 | **3.2 times** |
| Prompt of 60,000 tokens | 369.0 | 1,741.1 | **4.7 times** |

### MiniCPM5-15B-A2.5B, 4 bits, one card

Q4_K_M, 9.8 GB. 160 experts, 16 a token. Engine: engine-small. State: works; perplexity as llama.cpp, [small jobs](SMALL_MODELS.md) checked, the 270 questions not run.

Nothing to divide. 62 of its 81 expert matrices are used in the 4-bit numbers of the file, the others at 8 bits. With several chats, an expert that two of them choose is read once. No draft layer in the file.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 72.3 | 102.3 | **1.4 times** |
| JavaScript | 72.3 | 110.2 | **1.5 times** |
| Italian text | 72.3 | 101.4 | **1.4 times** |
| Python, thinking first | 71.7 | 105.7 | **1.5 times** |
| Edit of a file | 69.2 | 215.8 | **3.1 times** |
| Prompt of 20,000 tokens | 880.1 | 1,566.8 | **1.8 times** |
| Prompt of 60,000 tokens | 347.6 | 699.1 | **2.0 times** |
| Prompt of 130,000 tokens | - | 352.2 | - |

### GPT-OSS 20B, one card

MXFP4 experts, Q8_0 the rest, 12.1 GB. 32 experts, 4 a token. Engine: engine-oss. State: works, answers not checked with the 270 questions.

Nothing to divide: the gain is in the kernels. Version 0.2.0, without drafts. Against 0.1.1, texts of a few hundred tokens go at about the same speed, and 24 real requests of an agent take 253 s in place of 392. With a DFlash draft model it wrote 98 to 126 tokens a second in a test of its own ([all results](ALL_RESULTS.md#drafts)).

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | 75.4 | 88.0 | **1.2 times** |
| JavaScript | 75.1 | 93.6 | **1.2 times** |
| Italian text | 74.9 | 86.4 | **1.2 times** |
| Python, thinking first | 74.2 | 82.3 | **1.1 times** |
| Edit of a file | 72.7 | 134.3 | **1.8 times** |
| Prompt of 20,000 tokens | 925.2 | 1,428.8 | **1.5 times** |
| Prompt of 60,000 tokens | - | 788.3 | - |
| Prompt of 130,000 tokens | - | 434.1 | - |

The word hidden in the long prompts did not come back within the test's few tokens (before and after): the model thinks before it answers.

### Qwen3.8-27B

Q8_0, 29.0 GB. dense, 48 recurrent layers and 16 of attention; draft layer in the file. Engine: engine-dense. State: works, answers not checked with the 270 questions.

All of it, by rows: a dense model reads every weight for every token, so each card takes its share and reads it while the others read theirs. The exchange between the cards is small beside the weights. A window of 5 tokens reads the weights once, so drafts are worth more than with experts.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | - | 57.4 | - |
| JavaScript | - | 61.1 | - |
| Italian text | - | 31.5 | - |
| Python, thinking first | - | 47.3 | - |
| Edit of a file | - | 79.5 | - |
| Prompt of 20,000 tokens | - | 579.5 | - |
| Prompt of 60,000 tokens | - | 433.2 | - |
| Prompt of 130,000 tokens | - | 301.0 | - |

llama.cpp was not put through this test. On six short texts, in another test of the same day, it wrote 9.0 to 9.4 tokens a second on the same two cards; this engine 50.6 to 77.3 on the same texts ([all results](ALL_RESULTS.md#drafts)).

### Qwen3.8-27B, three cards

Q8_0, 29.0 GB. dense, 48 recurrent layers and 16 of attention; draft layer in the file. Engine: engine-dense. State: works, answers not checked with the 270 questions.

The same in three. The attention has 4 groups of heads, so one card has 2 of them and the others wait for it while reading: a better balance is still to be done.

| | Before | After | Gain |
|---|---:|---:|---:|
| Python module | - | 66.5 | - |
| JavaScript | - | 74.3 | - |
| Italian text | - | 39.7 | - |
| Python, thinking first | - | 58.2 | - |
| Edit of a file | - | 96.2 | - |
| Prompt of 20,000 tokens | - | 695.8 | - |
| Prompt of 60,000 tokens | - | 496.3 | - |
| Prompt of 130,000 tokens | - | 328.5 | - |

llama.cpp was not run on three cards.

## Not done yet

Models measured with llama.cpp only. **The last column is a hypothesis**, not a measure.

| Model | Cards | Before: writing | Before: reading 20,000 | What could be divided |
|---|---:|---:|---:|---|
| GPT-OSS 20B, two cards | 2 | - | - | As in the 120B, in two equal halves. The words are those of one card. |
| Qwen3-Coder-30B-A3B | 2 | 53.9 | 795 | Heads by group, rows of the experts, output words: all three, as in GPT-OSS. No recurrent layers. No draft layer in the file. |
| Gemma 4 26B-A4B | 2 | 46.7 | - | Experts and dense part by rows, output words. The heads come in 8 groups in most layers and 2 in the others. |
| Nemotron 3.5 Lightning 30B-A3B | 2 | - | - | Experts by rows, output words. The recurrent layers need kernels of their own. |
| Gemma 4 26B-A4B, one card | 1 | 52.7 | 644 | Only the kernels, as with GPT-OSS 20B. |
| GLM-4.7-Flash, one card | 1 | 53.9 | - | Only the kernels. |
| LFM2.5-24B-A2B, one card | 1 | 74.2 | 1,368 | Only the kernels. |
| MiniCPM5-15B-A2.5B, one card | 1 | 67.7 | 776 | Only the kernels. |
| Gemma 4 31B | 2 | - | - | All of it, by rows. |
| Devstral Small 2 24B | 2 | - | - | All of it, by rows. |

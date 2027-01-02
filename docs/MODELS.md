# Models

The engines are not general: their kernels are written for the exact shape of a model. This page describes the models that are done. What a new
one takes is in [PORTING](PORTING.md), how to build and start each in [ENGINES](ENGINES.md).

**Pictures.** Unlimited-OCR-2 reads pages and nothing else: it has [its own document](OCR.md) and is not in the tables below. Qwen4 can look at pictures too, with Strata's
encoder on the second card ([how](OCR.md#pictures-for-qwen4)). All the others read and write text only.

| Model | Kind | Engine | Before (tok/s) | Now (tok/s) | Right answers of 270 |
|---|---|---|---:|---:|---:|
| **Qwen4-35B-A3B**, Q8_0 | experts | `engine-q4e` | 39.8 | **168.8** | 260 and 262 |
| Qwen4-35B-A3B, UD-Q6_K_XL | experts | `engine-q4e` | - | 135.5 (0.1.0) | 260 |
| Qwen4-35B-A3B, UD-Q4_K_XL | experts | `engine-q4e` | - | 132.2 (0.1.0) | not run |
| **Qwen3.6-35B-A3B**, Q8_0 | experts | `engine-q4e` | 55.0 | **225.4** | 98 of the first 101 |
| Qwen3.6-35B-A3B, 3 and 4 bits, one card | experts | `engine-q4e` | 57.6 | **147.7** | not run |
| **Ornith 1.5 35B**, Q8_0 | experts | `engine-q4e` | 53.6 | **195.2** | not run |
| **Groot-19B-A3B**, Q8_0 | experts | `engine-q4e` | 56.6 | **196.4** | not run |
| **Qwen3-Next-80B-A3B**, 3 and 4 bits | experts | `engine-q4e` | 45.8 | **149.3** | not run |
| **Qwen3-Coder-Next**, 3 and 4 bits | experts | `engine-q4e` | 43.8 | **143.6** | not run |
| **GPT-OSS 120B**, MXFP4, three cards | experts | `engine-oss` | 53.0 | **98.9** | not run |
| **GPT-OSS 20B**, MXFP4, one card | experts | `engine-oss` | 75.4 | **88.0** | not run |
| **Qwen3.5-2B**, Q8_0, one card | dense | `engine-small` | 98.3 | **244.9** | not run |
| **Ling-3.0-tiny**, Q8_0, one card | experts | `engine-small` | 95.5 | **168.1** | not run |
| **MiniCPM5-15B**, Q4_K_M, one card | experts | `engine-small` | 72.3 | **102.3** | not run |
| **FrogNano-4B**, Q8_0, one card | dense | `engine-small` | 49.4 | **137.0** | not run |
| **Nanbeige4.3-3B**, Q8_0, one card | dense, its layers run twice | `engine-small` | 33.3 | **43.0** | not run |
| **Dory 2.0-4B, 2 loops**, NVIDIA's 16 bits cut to 8, one card | dense, looped | `engine-small` | 30.0 | **54.4** | not run |
| **Qwen3.5-4B**, Q8_0, one card | dense | `engine-small` | 49.6 | **141.4** | not run |
| **Qwen3.8-27B**, Q8_0, two cards | dense | `engine-dense` | - | **57.4** | not run |
| Qwen3.8-27B, Q8_0, three cards | dense | `engine-dense` | - | **66.5** | not run |
| Mistral 5 Nano 95B-A7B, MXFP4 | experts | another one, [below](#mistral-5-nano-the-original-projects-engine) | 33.7 | 76.3 | not run |

Only **Qwen4 counts as optimized**: speed and answers were both measured. The small models were compared with llama.cpp on a text and on 99 [small jobs](SMALL_MODELS.md).
The others work and are fast; how good their answers are was not measured here. "Before" is llama.cpp on the same cards with the same Python module, 23 December 2026, 1 and 2 January 2027 for the small models (Mistral 5 Nano: on three cards, because
the file does not fit on two). The next models: [ROADMAP](ROADMAP.md#models-to-optimize).

## Best configuration

| Model | File | Context | Memory used on each card |
|---|---|---:|---:|
| Qwen4-35B-A3B, Q8_0 | [`configs/p40-2x-q8.json`](../configs/p40-2x-q8.json) | 204,800 | 21.1 and 23.2 GiB of 24 |
| Qwen4-35B-A3B, UD-Q6_K_XL | [`configs/p40-2x-q6.json`](../configs/p40-2x-q6.json) | 204,800 | not noted |
| Qwen4-35B-A3B, Q8_0, longest | [`configs/p40-2x-q8-1m.json`](../configs/p40-2x-q8-1m.json) | 1,048,576 | 21.5 and 23.6 GiB, and RAM |
| Qwen3.6-35B-A3B, Q8_0 | [`configs/p40-2x-qwen36-q8.json`](../configs/p40-2x-qwen36-q8.json) | 204,800 | 21.5 and 21.5 GiB |
| Qwen3-Next-80B-A3B, 3 and 4 bits | [`configs/p40-2x-qwen3-next-iq3s.json`](../configs/p40-2x-qwen3-next-iq3s.json) | 65,536 | 21.5 and 23.7 GiB, 2.1 of them other programs' |
| Qwen3-Coder-Next, 3 and 4 bits | [`configs/p40-2x-qwen3-coder-next-iq3s.json`](../configs/p40-2x-qwen3-coder-next-iq3s.json) | 65,536 | 21.5 and 21.5 GiB |
| Qwen3.6-35B-A3B, one card | [`configs/p40-1x-qwen36-iq3s.json`](../configs/p40-1x-qwen36-iq3s.json) | 131,072 | 22.9 GiB |
| Ornith 1.5 35B, Q8_0 | [`configs/p40-2x-ornith35-q8.json`](../configs/p40-2x-ornith35-q8.json) | 204,800 | 21.5 and 21.5 GiB |
| Groot-19B-A3B, Q8_0 | [`configs/p40-2x-groot19-q8.json`](../configs/p40-2x-groot19-q8.json) | 204,800 | 13.2 and 13.2 GiB |
| Qwen3.8-27B, Q8_0, two cards | [`configs/p40-2x-qwen38-q8.json`](../configs/p40-2x-qwen38-q8.json) | 131,072 | 18.9 and 18.9 GiB |
| Qwen3.8-27B, Q8_0, three cards | [`configs/p40-3x-qwen38-q8.json`](../configs/p40-3x-qwen38-q8.json) | 262,144 | 19.1, 13.9 and 13.9 GiB |

For Qwen4 and Qwen3-Next the second number includes about 2.1 GiB of other programs; the others do not.

The Q8_0 model file is 60.0 GB in two parts: 38.2 GB of weights for the cards and 21.8 GB of n-gram embeddings that stay in RAM.

GPT-OSS has no configuration file: its server takes options ([ENGINES](ENGINES.md#gpt-oss-and-its-server)). Nor have the small models on `engine-small`: see
[its page](SMALL_ENGINE.md#start-it). `configs/p40-1x-qwen35-2b-q8.json` and `p40-1x-qwen35-4b-q8.json` start them on `engine-dense`, for one conversation with drafts.

## The shapes, side by side

From the headers of the GGUF files:

| | Qwen4-35B-A3B | Qwen3.6-35B-A3B | Qwen3.8-27B |
|---|---:|---:|---:|
| Width | 2,048 | 2,048 | 5,120 |
| Layers | 40 | 40 | 64 |
| Recurrent / attention layers | 30 / 10 | 30 / 10 | 48 / 16 |
| Attention heads, key-value heads | 16, 2 | 16, 2 | 24, 4 |
| Experts, picked by a token | 256, 8 | 256, 8 | none |
| Rows of an expert, or of the dense part | 512 | 512 | 17,408 |
| Hyper-connections | 4 lanes | none | none |
| Sparse attention with an indexer | yes | no | no |
| N-gram embeddings | yes | no | no |
| Draft layer in the file | yes | yes | yes |

### Qwen3.6-35B-A3B: the first port

Same width, same experts, same recurrent layers, same heads. It is **a build of its own**, because the kernels know the model's shape:

```bash
Q4E_NVFLAGS=-DQ4E_QWEN36 ARCH=sm_61 B=$PWD/engine-q4e/build-qwen36 bash engine-q4e/build.sh
```

What it took:

1. The loader: other tensor names, and two pairs of matrices that Qwen4 stores joined.
2. A layer without hyper-connections: a plain sum with its two norms, in place of the mixers.
3. Attention over the whole context. Qwen4 looks at 2,048 chosen positions at most, Qwen3.6 at all of them. This was the real work
   ([EXPERIMENTS](EXPERIMENTS.md#attention-over-the-whole-context)).
4. The draft layer, which has the same parts under other names. The list of draft tokens is Qwen4's: the two vocabularies are the same.

Files: a GGUF with the draft layer inside, as Unsloth's. Ollama's file opens too; `tools/qwen36_gguf.py` turns it into one that llama.cpp also
reads. **Original weights only** are tested here, no fine-tunes.

### Qwen3-Next-80B-A3B: the second port

The same width, recurrent layers and heads as Qwen3.6. It has 48 layers, 512 experts of which a token picks 10, and another vocabulary. Its
draft layer comes in a file of its own. Also **a build of its own**:

```bash
Q4E_NVFLAGS=-DQ4E_QWEN3NEXT ARCH=sm_61 B=$PWD/engine-q4e/build-qwen3-next bash engine-q4e/build.sh
```

At 8 bits its experts take more than two cards have. They were cut from the Q8_0 file with llama.cpp and Unsloth's importance matrix:

```bash
llama-quantize --imatrix imatrix_unsloth.gguf_file --allow-requantize \
  --tensor-type ffn_gate_exps=iq3_s --tensor-type ffn_up_exps=iq3_s --tensor-type ffn_down_exps=q4_k \
  Qwen3-Next-80B-A3B-Instruct-Q8_0-00001-of-00002.gguf Qwen3-Next-80B-A3B-IQ3S.gguf Q8_0
```

- The result is 39.3 GB. `Q4E_EXTRA_GGUF` names the draft layer's file, with its experts at 4 bits too.
- `tools/draft_vocab.py` makes the list of draft tokens for the new vocabulary from Qwen4's list.
- **Tight.** 131,072 positions did not fit here, 65,536 do.
- **Qwen3-Coder-Next** has the same shape and uses the same build. It has no draft layer of its own: it borrows Qwen3-Next's, and its drafts
  hold often enough to write 3.3 times as fast as llama.cpp.

### Ornith 1.5 35B and Groot-19B-A3B

- **Ornith** has the exact shape of Qwen3.6: not one line of code changed. Same build, its own tokenizer.
- **Groot** has 128 experts in place of 256: one constant, `-DQ4E_NEXP=128`. Its Italian mixes languages, with llama.cpp too: it is the model.

### GPT-OSS 20B and 120B

A family of its own: 4 experts a token, no recurrent layers, and attention that looks at 128 positions in one layer and at all in the next.
`engine-oss` was written for it.

- **Shared out**: the 8 groups of attention heads, the units inside every expert, the output words. Each card's share follows its free memory.
- **131,072 positions beside the 120B** on three cards, because half of the layers keep their last 8,192 positions only.
- **Drafts**: none in the file. A [DFlash](ENGINES.md#drafts-for-gpt-oss) model makes them, tested on the 20B.
- The 20B on one card was measured with version 0.2.0 of the engine, the 120B with 0.1.1. On the 20B, 0.2.0 writes twice as fast after 52,000
  tokens, and 24 real requests of an agent take 253 s in place of 392.

### Mistral 5 Nano: the original project's engine

[Scream-P100](https://github.com/Megla123/Scream-P100) has an engine for this model, `engine-m5n`, written for the Tesla P100. It is not part of this
repository. Built for the P40 (`ARCH=sm_61`) it runs without changes. Two P40, 131,072 positions, 32-bit reading, tokens per second:

| Work | llama.cpp, 3 cards | engine-m5n, 2 cards | Times |
|---|---:|---:|---:|
| Python, temperature 0 | 33.7 | **76.3** | 2.26 |
| Python, temperature 1 | 33.7 | **77.6** | 2.30 |
| Italian, temperature 0 | 33.8 | **77.8** | 2.30 |
| Italian, temperature 1 | 33.6 | **76.3** | 2.27 |
| JavaScript, temperature 0 | 33.8 | **77.6** | 2.30 |
| JavaScript, temperature 1 | 33.7 | **77.3** | 2.29 |
| Python with thinking | 33.6 | **77.6** | 2.31 |
| A file written again with small changes | 32.1 | **105.8** | 3.30 |
| Reading 17,280 tokens | 512.4 | **1,075.2** | 2.10 |

- The file is 53.4 GB: about a fifth of the experts stays in RAM.
- Its server does not follow a JSON schema: 0 answers of 12 were valid.
- The model's licence is Mistral's own, not Apache: read it before using the model in a product.

### Qwen3.8-27B: a dense model

Every token reads all the weights: 27.2 GB, against a few GB for a model with experts. The memory of the cards sets a ceiling that no kernel
can pass without drafts. `engine-dense` was written for it. With 347 GB/s a card:

| Without drafts | Ceiling, calculated | Measured |
|---|---:|---:|
| One card after the other, as general engines split it | 12.8 tok/s | 9.0 to 9.4 (llama.cpp) |
| Two cards at the same time | 25.5 tok/s | 19.9 |
| Three cards at the same time | 38.3 tok/s | 26.0 |

Drafts go past the ceiling, because one window reads the weights once for several tokens: 50.6 to 77.3 tokens a second on two cards, on six
short texts. The layers' widths differ from Qwen3.6's, so the kernels are its own; the recurrent layers work the same way.

## Adding a model

The questions to ask, the steps and our mistakes are in [PORTING](PORTING.md).

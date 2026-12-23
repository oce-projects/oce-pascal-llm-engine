# Models

The engine is not general: its kernels are written for the exact shape of a model. This page says which models are done, which were studied,
and what a new one takes. A model counts as **optimized** only when its speed and its answers were both measured.

**Text only.** The engine reads and writes text. The vision part that some of these models have (Qwen4, Qwen3.6) is not in the engine: it is
not loaded and has never been tested here. It may come later ([ROADMAP](ROADMAP.md)).

| Model | Kind | State | Before (tok/s) | With this engine (tok/s) | Right answers of 270 |
|---|---|---|---:|---:|---:|
| **Qwen4-35B-A3B**, Q8_0 | experts | **optimized** | 39.8 | **168.8** | 260 and 262 |
| Qwen4-35B-A3B, UD-Q6_K_XL | experts | works | - | 135.5 (0.1.0) | 260 |
| Qwen4-35B-A3B, UD-Q4_K_XL | experts | works | - | 132.2 (0.1.0) | not run |
| **Qwen3.6-35B-A3B**, Q8_0 | experts | works | 55.0 | **225.6** | not run |
| **Qwen3-Next-80B-A3B**, 3 and 4 bits | experts | works | 45.8 | **149.3** | not run |
| Mistral 5 Nano 95B-A7B, MXFP4 | experts | runs on another engine, [below](#mistral-5-nano-the-original-projects-engine) | 33.7 | 76.3 | not run |
| Qwen3.8-27B, Q8_0 | dense | studied | 7.3 | - | - |

How the "before" numbers were taken, all on Tesla P40 cards of the same machine:

- Qwen4: llama.cpp, two cards, a Python module of 900 tokens.
- Qwen3.6: llama.cpp, two cards, the original weights, the same Python module (23 December 2026).
- Qwen3-Next-80B: llama.cpp, two cards, the same file and Python module (23 December 2026).
- Mistral 5 Nano: llama.cpp on **three** cards, because the file does not fit on two (23 December 2026).
- Qwen3.8-27B: Ollama, chat in real use, on a fine-tune of the model (29 November 2026).

They say where each model starts. They were not taken with one method, so they do not rank the models.

## Best configuration

| Model | File | Context | Memory used on the two cards |
|---|---|---:|---:|
| Qwen4-35B-A3B, Q8_0 | [`configs/p40-2x-q8.json`](../configs/p40-2x-q8.json) | 204,800 | 21.1 and 23.2 GiB of 24 |
| Qwen4-35B-A3B, UD-Q6_K_XL | [`configs/p40-2x-q6.json`](../configs/p40-2x-q6.json) | 204,800 | not noted |
| Qwen4-35B-A3B, Q8_0, longest | [`configs/p40-2x-q8-1m.json`](../configs/p40-2x-q8-1m.json) | 1,048,576 | 21.5 and 23.6 GiB, and RAM |
| Qwen3.6-35B-A3B, Q8_0 | [`configs/p40-2x-qwen36-q8.json`](../configs/p40-2x-qwen36-q8.json) | 204,800 | not noted |
| Qwen3-Next-80B-A3B, 3 and 4 bits | [`configs/p40-2x-qwen3-next-iq3s.json`](../configs/p40-2x-qwen3-next-iq3s.json) | 65,536 | 21.5 and 23.7 GiB, 2.1 of them other programs' |

The Q8_0 model file is 60.0 GB in two parts: 38.2 GB of weights for the cards and 21.8 GB of n-gram embeddings that stay in RAM.

## How far the studied models are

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
| Draft layer in the file | yes | yes | not in the file studied |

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
- Qwen3-Coder-Next has the same shape. Not tested yet.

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
can pass. With 347 GB/s a card:

| | Ceiling without drafts |
|---|---:|
| One card after the other, as general engines split it | 12.8 tok/s |
| Both cards at the same time, as this engine works | 25.5 tok/s |

Those are calculations, not measurements. Drafts can go past the ceiling, because one window reads the weights once for several tokens. The
width is another one, so the kernels have to be written for it. **Not tested.**

## Adding a model

1. Compare its header with the table above. Same width and same experts: a port. Another width: new kernels.
2. Measure it first with llama.cpp on the same cards, with `tools/bench_speed.py`. Without a "before" there is no result.
3. Check every new kernel against a reference in double precision, as `engine-q4e/bench/mb_q8x.cu` does.
4. Compare the first tokens and a set of questions with known answers against llama.cpp.
5. Only then tune it, and add a line to the tables of this page.

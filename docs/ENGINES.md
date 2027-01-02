# Which engine for which model

There are five engines. Four write text, one reads pages. Each is written for a family of models, and the shape of the model is fixed when it is built.

```mermaid
flowchart TD
  M{Your model} -->|Qwen4, Qwen3.6, Qwen3-Next, Coder-Next, Ornith, Groot| Q[engine-q4e]
  M -->|GPT-OSS 20B, 120B| O[engine-oss]
  M -->|Qwen3.8-27B, dense| D[engine-dense]
  M -->|FrogNano-4B, OpenFrogNano, OCC, Marlin, SmolSwarm, Lumine2-EN, Qwen3.5 2B and 4B, Ling-3.0-tiny, MiniCPM5-15B, Nanbeige4.3-3B, Dory 2.0-4B| L[engine-small]
  M -->|Unlimited-OCR-2, pages| R[engine-ocr]
  C[engine-common: shared kernels] --> O
  C --> D
  C --> L
  Q --> S[Strata server]
  D --> S
  O --> P[its own server]
  R --> H[its own server]
  L --> T[its own server]
```

| Engine | Version | Models | Cards | Drafts from |
|---|---|---|---:|---|
| `engine-q4e` | 0.5.0 | Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3-Next-80B and models of the same shapes | 1 or 2 | the draft layer in the file, copies |
| `engine-oss` | 0.2.0 | GPT-OSS 20B and 120B | 1 to 3 | a DFlash model, copies |
| `engine-dense` | 0.4.0 | Qwen3.8-27B; Qwen3.5-2B and 4B, FrogNano-4B, one conversation at a time | 1 to 3 | the draft layer in the file, copies |
| `engine-small` | 0.7.0 | FrogNano-4B, OpenFrogNano-4B, OCC-4B, Marlin-4B, Qwen3.5-2B and 4B (with pictures), Holo-3.1-9B, SmolSwarm-9B, Lumine2-EN, Ling-3.0-tiny, MiniCPM5-15B-A2.5B, Nanbeige4.3-3B, Dory 2.0-4B, **up to 8 conversations together** | 1 | the draft layer in the file, copies |
| `engine-ocr` | 0.2.0 | Unlimited-OCR-2 | 1 | none: many pages advance together |

`engine-common` holds the kernels that `engine-oss` and `engine-dense` share: attention, products, exchange, DFlash. It is not a program.

## Build

One command each, in the image of [SETUP](SETUP.md), with `ARCH=sm_61` for a P40. No card is needed to build.

| For | Command | Configuration |
|---|---|---|
| Qwen4-35B-A3B | `bash engine-q4e/build.sh` | `p40-2x-q8.json` |
| Qwen3.6-35B-A3B, two cards | `Q4E_NVFLAGS=-DQ4E_QWEN36 B=$PWD/engine-q4e/build-qwen36 bash engine-q4e/build.sh` | `p40-2x-qwen36-q8.json` |
| the same on one card | the same build | `p40-1x-qwen36-iq3s.json` |
| Ornith 1.5 35B | the same build | `p40-2x-ornith35-q8.json` |
| Groot-19B-A3B | `Q4E_NVFLAGS="-DQ4E_QWEN36 -DQ4E_NEXP=128" B=$PWD/engine-q4e/build-groot bash engine-q4e/build.sh` | `p40-2x-groot19-q8.json` |
| Qwen3-Next-80B-A3B | `Q4E_NVFLAGS=-DQ4E_QWEN3NEXT B=$PWD/engine-q4e/build-qwen3-next bash engine-q4e/build.sh` | `p40-2x-qwen3-next-iq3s.json` |
| Qwen3-Coder-Next | the same build | `p40-2x-qwen3-coder-next-iq3s.json` |
| Qwen3.8-27B | `bash engine-dense/build.sh` | `p40-2x-qwen38-q8.json`, `p40-3x-qwen38-q8.json` |
| FrogNano-4B, OpenFrogNano-4B, OCC-4B, Marlin-4B, Qwen3.5-2B and 4B, Holo-3.1-9B, SmolSwarm-9B, Lumine2-EN, Ling-3.0-tiny, MiniCPM5-15B-A2.5B, Nanbeige4.3-3B, Dory 2.0-4B | `bash engine-small/build.sh` | options of its server: [engine-small](SMALL_ENGINE.md#start-it) |
| Qwen3.5-4B with `engine-dense` | `DN_NVFLAGS="-DDN_N=2560 -DDN_FF=9216 -DDN_NVH=32 -DDN_QH=16 -DDN_KVG=4 -DDN_NL=32 -DDN_VOCAB=248320" B=$PWD/engine-dense/build-qwen35-4b bash engine-dense/build.sh` | `p40-1x-qwen35-4b-q8.json` |
| Qwen3.5-2B with `engine-dense` | `DN_NVFLAGS="-DDN_N=2048 -DDN_FF=6144 -DDN_NVH=16 -DDN_QH=8 -DDN_KVG=2 -DDN_NL=24 -DDN_VOCAB=248320" B=$PWD/engine-dense/build-qwen35-2b bash engine-dense/build.sh` | `p40-1x-qwen35-2b-q8.json` |
| GPT-OSS 20B and 120B | `bash engine-oss/build.sh` | options of its server, below |
| Unlimited-OCR-2 | `bash engine-ocr/build.sh` | options of its server: [OCR](OCR.md#start-it) |

The configurations hold the settings that were measured, with the folders of [SETUP](SETUP.md) in place of ours. They were not started again
after that change of names. Each model needs its own tokenizer folder: step 8 of SETUP, with that model's file.

## The model files

| Model | How the file was made |
|---|---|
| Qwen4, Ornith, Groot, Qwen3.8 | published GGUF files at 8 bits (Q8_0) |
| Qwen3.6 | published Q8_0, with the draft layer inside |
| Qwen3.6 for one card, Qwen3-Next, Coder-Next | cut from the Q8_0 file: experts at 3 and 4 bits, the rest stays at 8 |
| GPT-OSS | the experts as published by OpenAI (MXFP4), the rest Q8_0 |
| FrogNano-4B, Qwen3.5-2B and 4B, Ling-3.0-tiny | published GGUF files at 8 bits (Q8_0). FrogNano's holds the draft layer; of the other two take the file whose name says MTP |
| Unlimited-OCR-2 | the published `.safetensors`, as they are; cut to 8 bits while loading |

The command that cuts a file, with llama.cpp's tool and the importance matrix that Unsloth publishes for the model:

```bash
llama-quantize --imatrix imatrix_unsloth.gguf_file --allow-requantize \
  --tensor-type ffn_gate_exps=iq3_s --tensor-type ffn_up_exps=iq3_s --tensor-type ffn_down_exps=q4_k \
  Qwen3.6-35B-A3B-Q8_0.gguf Qwen3.6-35B-A3B-IQ3S.gguf Q8_0
```

That is 37.8 GB down to 18.4. **Three bits may cost quality: it was not measured.**

## One card

`Q4E_ONE_CARD=1` puts both halves of `engine-q4e` on one card, in one graph. It is also chosen when `CUDA_VISIBLE_DEVICES` names one card only.
Qwen3.6 with experts at 3 and 4 bits fits, with 131,072 positions, and writes 147.7 tokens a second.

`engine-oss` takes the cards it finds: GPT-OSS 20B on one or two, GPT-OSS 120B on three.

`engine-small` is for one card only, and leaves room on it: four chats and the keys of a long conversation take 10 to 16 GiB with a model of 4 billion parameters. MiniCPM5-15B, with 15 billion in a file of 4 bits, takes 15.5 GiB with six chats.

## GPT-OSS and its server

GPT-OSS has its own chat format, harmony, so `engine-oss` comes with its own server. It speaks the OpenAI chat API with streaming, tools and
reasoning kept apart from the text.

1. Put `tokenizer.json` and `chat_template.jinja` of `openai/gpt-oss-20b` in `$DATA/prep-gpt-oss`. The 120B uses the same two files.
2. Make a Python environment with `tokenizers` and `jinja2`.
3. Start it inside the container:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python3 engine-oss/serve/oss_server.py --engine engine-oss/build/oss \
  --model /data/models/gpt-oss-120b-MXFP4.gguf --tok /data/prep-gpt-oss --ctx 131072 --host 0.0.0.0 --port 8080
```

| Setting | Value | What it does |
|---|---|---|
| `OSS_EFFORT` | `medium` | how much it thinks when a request does not say: `low`, `medium`, `high` |
| `OSS_NO_THINK` | `medium` | what a request with thinking off gets: the model always thinks |
| `OSS_LOOKUP` | `3` | tokens copied from the conversation as drafts; `0`: none |
| `OSS_TEMP`, `OSS_TOP_P` | `1.0` | for requests that name none |
| `OSS_CARDS` | all | `0,1,2`: which of the visible cards |
| `OSS_SPLIT` | by free memory | the split by hand: `3,3,2/1024,960,896` is groups of heads, then units of each expert |
| `OSS_CHUNK` | `2048` | tokens read at once |
| `OSS_KEEP_MIB` | `300` | memory of a card left free |
| `OSS_RING` | `8192` | positions kept by the layers that look at 128 only |
| `OSS_DFLASH` | - | a draft model (below) |

### Drafts for GPT-OSS

GPT-OSS has no draft layer. [DFlash](https://github.com/z-lab/dflash) publishes draft models for it, under the MIT licence:

```bash
python3 tools/dflash_gguf.py gpt-oss-20b-DFlash/ gpt-oss-20b-MXFP4.gguf gpt-oss-20b-DFlash-Q8_0.gguf
```

Then `OSS_DFLASH=FILE` and `--spec 7` on the engine. On the 20B with one card it wrote 98 to 126 tokens a second in place of 81 to 88, with the
same words. **Tested once, inside the engine**: not behind the server, not on the 120B, not on more than one card.

## Settings of engine-dense

| Setting | Value | What it does |
|---|---|---|
| `--spec N` | `7` | drafts from the draft layer, at most. The engine stops earlier when a draft is not worth its time |
| `--lookup N` | `5` | drafts copied from the text, at most |
| `DN_CARDS` | all | which of the visible cards |
| `DN_CHUNK` | `2048` | tokens read at once |
| `DN_KEEP_MIB` | `300` | memory of a card left free |
| `DN_SNAPS` | `12` | places of the conversation it can come back to |
| `DN_DRAFT_MIN` | `0` | above 0: a fixed threshold in place of the engine's own count |
| `DN_TIME=1`, `DN_PROF=1` | - | times of a request, and of each part |

Settings of `engine-q4e`: [SETTINGS](SETTINGS.md). Why the engines are made this way: [ARCHITECTURE](ARCHITECTURE.md).

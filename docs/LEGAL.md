# Licences and legal notes

Written by the author, who is **not a lawyer**. It says what was checked, when and where, so that you can check it again. Last check: 23
December 2026.

## In short

- This project is under the [Apache License 2.0](../LICENSE). You may use it, change it and sell what you make with it. Keep `LICENSE`,
  `NOTICE` and the texts in `third_party/`.
- **No warranty.** Sections 7 and 8 of the licence apply: the software comes as it is, and the risk of using it is yours.
- **No model is included**, and no part of CUDA. Each has its own terms.
- **Not affiliated** with NVIDIA, OpenAI, Alibaba, Mistral, Google or any other company named here.

## Code from others

[NOTICE](../NOTICE) lists every part that comes from someone else: what it is, whose it is, and where the text of its licence is, in
`third_party/`. All of them are under the MIT licence. The texts are identical to the ones in their repositories.

All of them allow use, change and sale, and ask that their notice stays with the copies. MIT code can be part of a work under Apache 2.0.

## The models

The licence of each model, **as its page on Hugging Face said on 23 December 2026**. Read it again before you use a model: pages change.

| Model | Licence |
|---|---|
| Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3-Next-80B, Qwen3-Coder-Next, Qwen3-Coder-30B, Qwen3.8-27B | Apache 2.0 |
| GPT-OSS 20B and 120B | Apache 2.0 |
| Gemma 4 26B and 31B, Devstral Small 2, MiniCPM5-15B, Groot-19B | Apache 2.0 |
| Ornith 1.5 35B, GLM-4.7-Flash | MIT |
| Unlimited-OCR-2 (read on 30 December 2026) | MIT |
| Ling-3.0-tiny (1 January 2027) | MIT |
| OpenFrogNano-4B, OCC-4B, Holo-3.1-9B, Inkling-2-Mini (1 January 2027) | Apache 2.0 |
| FrogNano-4B, Qwen3.5-2B and 4B, gemma-4-E4B, Spark-X2.6-4B, Nanbeige4.3-3B, Mellum2.1-12B (1 January 2027) | Apache 2.0. The file of FrogNano says MIT, its page Apache 2.0 |
| SmolSwarm-9B, Marlin-4B, Lumine2-EN (2 January 2027) | Apache 2.0 |
| **LFM2.5-8B, LFM3-1.7B** (1 January 2027), **Minico-M2.1-1.7B** (2 January 2027) | their own, `lfm1.0` |
| **LFM2.5-24B** | its own, `lfm1.0` |
| **Mistral 5 Nano, Nemotron 3.5 Lightning** | their own: read them before any use in a product |
| DFlash draft models of z-lab | MIT |
| DFlash 2 draft models of incoai | Apache 2.0 |

A file cut to fewer bits is still the model: its licence goes with it.

## CUDA and the container

- `docker/Dockerfile` starts from NVIDIA's image `nvidia/cuda`. Who builds it accepts NVIDIA's terms for that image and for the CUDA Toolkit.
- **This project publishes no built image and no built program**, so it hands out nothing of NVIDIA's.
- If you want to publish an image of yours, read NVIDIA's container licence first: it sets conditions.

## Names

NVIDIA, Tesla, Quadro, GeForce and CUDA are trademarks of NVIDIA Corporation. The names of models and companies belong to their owners. They
are used here only to say which card or model is meant. No logo of theirs is used.

The project is called "Pascal" after the name of the card generation. It has nothing to do with the Pascal programming language.

## Privacy

- The engines and tools send nothing anywhere: no telemetry, no update check.
- The logs hold numbers, not texts. Two options write more numbers, none writes text ([SETTINGS](SETTINGS.md#logs)).
- `tools/share_benchmark.py` writes a file with cards, settings and speeds. You read it, and you decide whether to send it.
- The 24 and 40 real requests behind some tables are private. Only times and counts are published.

## Donations

The two buttons in the README are for free gifts. **Nothing is given in exchange**: no feature, no support, no earlier access. Everything in
this project is public for everybody.

This matters under the European Cyber Resilience Act, Regulation (EU) 2024/2847. The Commission's guidance says that a link for donations is
not by itself a sign of business, and that a program supported only by donations is unlikely to count as placed on the market. It says the
opposite when a donation buys access, updates or advantages ([C/2026/6013](https://eur-lex.europa.eu/eli/C/2026/6013), paragraphs 61 and 62).
The guidance is not binding.

## Something is wrong here?

If a notice is missing or a credit is not right, [open an issue](https://github.com/oce-projects/oce-pascal-llm-engine/issues): it will be fixed.

# oce-pascal-llm-engine

[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-d9342b?logo=buymeacoffee&logoColor=white)](https://buymeacoffee.com/oscarcontatoengineering)
[![Donate via PayPal](https://img.shields.io/badge/Donate%20via%20PayPal-0070ba?logo=paypal&logoColor=white)](https://www.paypal.biz/OSCARCONTATO94)

![Version](https://img.shields.io/badge/version-0.9.1-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.x-76b900)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

LLM inference engines for NVIDIA **Pascal** cards. They give old Tesla P40 cards the speed that general engines leave on the table: **1.2 to 4.2 times
llama.cpp** while writing code, on the same cards. Eighteen setups run, from one card to three, behind an OpenAI-compatible API. Seven of them are
**small helpers, up to eight conversations at the same time on one card**. One more **reads PDFs and pictures of pages**.

> **Help wanted: <!-- CARDS -->2 of 57<!-- /CARDS --> Pascal cards are tested.** Is yours missing? [See the list](docs/PASCAL_CARDS.md) and [send a benchmark](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/all-writing-dark.svg">
  <img alt="Writing speed of every model on Tesla P40 cards, with llama.cpp and with this project" src="docs/images/all-writing-light.svg">
</picture>

## Models

| Model | Kind | P40 | llama.cpp | This project | Times |
|---|---|---:|---:|---:|---:|
| **Qwen3.5-2B**, 8 bits | dense | **1** | 98.3 | **244.9** | 2.5 |
| **Qwen3.6-35B-A3B**, 8 bits | experts | 2 | 55.0 | **225.4** | 4.1 |
| **Groot-19B-A3B**, 8 bits | experts | 2 | 56.6 | **196.4** | 3.5 |
| **Ornith 1.5 35B**, 8 bits | experts | 2 | 53.6 | **195.2** | 3.6 |
| **Qwen4-35B-A3B**, 8 bits | experts | 2 | 39.8 | **168.8** | 4.2 |
| **Ling-3.0-tiny**, 8 bits | experts | **1** | 95.5 | **168.1** | 1.8 |
| **Qwen3-Next-80B-A3B**, 3 and 4 bits | experts | 2 | 45.8 | **149.3** | 3.3 |
| **Qwen3.6-35B-A3B**, 3 and 4 bits | experts | **1** | 57.6 | **147.7** | 2.6 |
| **Qwen3-Coder-Next**, 3 and 4 bits | experts | 2 | 43.8 | **143.6** | 3.3 |
| **Qwen3.5-4B**, 8 bits | dense | **1** | 49.6 | **141.4** | 2.9 |
| **FrogNano-4B**, 8 bits | dense | **1** | 49.4 | **137.0** | 2.8 |
| **MiniCPM5-15B**, 4 bits | experts | **1** | 72.3 | **102.3** | 1.4 |
| **GPT-OSS 120B**, MXFP4 | experts | 3 | 53.0 | **98.9** | 1.9 |
| **GPT-OSS 20B**, MXFP4 | experts | **1** | 75.4 | **88.0** | 1.2 |
| **Qwen3.8-27B**, 8 bits | dense | 3 | - | **66.5** | - |
| **Qwen3.8-27B**, 8 bits | dense | 2 | 9.0 to 9.4 in another test | **57.4** | - |
| **Dory 2.0-4B, 2 loops**, 8 bits | dense | **1** | 30.0 | **54.4** | 1.8 |
| **Nanbeige4.3-3B**, 8 bits | dense | **1** | 33.3 | **43.0** | 1.3 |

Tokens per second while writing a Python module, temperature 0, one conversation, **one run each, one machine**. llama.cpp ran without
speculative drafts, these engines use them where the model has any.

- **[All results](docs/ALL_RESULTS.md)**: every model, version, test and optimization in one page, with charts.
- **What is next**: the [models to optimize](docs/ROADMAP.md#models-to-optimize), in order.

**A million tokens of context.** With Qwen4, two P40 held a conversation of 977,004 tokens and still wrote 127 tokens a second
([how](docs/ALL_RESULTS.md#long-conversations)).

**Status: experimental.** In version 0.5.0 some models were not checked again after the last changes were joined: Qwen3.6, Groot, Qwen3-Next and those that share their programs ([to-do list](docs/ROADMAP.md#to-do-first-what-050-left-open)). Qwen4 is in daily use on the machine it was measured on, and its answers were checked with 270 questions. **The
other large models have their speed measured, not their quality**; the small ones were compared with llama.cpp on 99 small jobs and 12 searches. Two other people have run `engine-q4e` on their P40 ([their numbers](benchmarks/README.md#numbers-written-in-the-issues)).

**Several helpers on one card.** `engine-small` runs a small model for up to 8 conversations at the same time: quick agents that read code and call tools for a bigger model.
Qwen3.5-2B and 4B **see pictures** too: in six screenshots the 4B found 20 of 24 things to click, in 2.49 s each instead of 4.38 ([how](docs/SMALL_ENGINE.md#pictures)).
llama.cpp → **this project**:

<!-- HELPERS -->
| Model | One chat, tok/s | Six chats, in all | Six agents reading 7,500 tokens each | Searches in code right |
|---|---:|---:|---:|---:|
| **FrogNano-4B** | 49.4 → **137.0** | 172.6 → **250.4** | 68.9 s → **28.9 s** | 8 of 12, thinking |
| **Qwen3.5-4B** | 49.6 → **141.4** | 180.6 → **249.6** | 63.1 s → **32.9 s** | 6 of 12 |
| **Qwen3.5-2B** | 98.3 → **244.9** | 320.4 → **503.5** | 26.8 s → **12.8 s** | 5 of 12, thinking |
| **Ling-3.0-tiny** | 95.5 → **168.1** | 178.3 → **421.2** | 106.5 s → **14.7 s** | 7 of 12, thinking |
| **MiniCPM5-15B** | 72.3 → **102.3** | 187.4 → **286.9** | 113.2 s → **26.8 s** | 11 of 12, thinking |
| **Nanbeige4.3-3B** | 33.3 → **43.0** | 132.4 → **184.1** | 317.7 s → **70.2 s** | 10 of 12, thinking |
| **Dory 2.0-4B, 2 loops** | 30.0 → **54.4** | 141.4 → **221.6** | 54.3 s → **39.2 s** | 9 of 12, thinking |
<!-- /HELPERS -->

The searches are twelve questions whose answer is one value in one file of a large repository: a model of this size still needs to be checked. Eighteen small models were
measured, with the jobs they get right and wrong: [small models](docs/SMALL_MODELS.md). How the engine works and how to start it: [engine-small](docs/SMALL_ENGINE.md).

**Reads documents.** `engine-ocr` runs Unlimited-OCR-2 on **one** P40: PDFs and pictures in, text and tables out.

| Pages read together, detailed mode | Seconds a page | What came out right |
|---|---:|---|
| 144 clean pages, synthetic | **0.98** | every number, every row |
| a parts catalogue, 52 pages of tables | **2.20** | 1,234 part numbers of 1,234; 95.5 % of all codes |
| a manual of 121 double pages | **2.84** | 85.5 % of the numbers: check before you trust |

The official code takes 102 seconds a page on the same card. For a PDF of 2,200 clean pages that is 62 hours against 36 minutes, computed from these speeds.
How to start it, and where it fails: [OCR](docs/OCR.md). Qwen4 can look at pictures too.

## Support this project

**The best support is a benchmark from your hardware.** The goal is the whole Pascal series, Tesla, Quadro and GeForce, each card as fast as it can go. So far <!-- CARDS -->2 of 57<!-- /CARDS --> cards are tested:
**[see the list, and whether yours is missing](docs/PASCAL_CARDS.md)**. Run the engine on your card and send the numbers, good or bad:

- **quick**: [write a comment here](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3) with your cards, the model and the tokens per second;
- **complete**: one command measures and writes a report to attach ([how](benchmarks/README.md)). Nothing is sent by itself.

**Most wanted**: Tesla P100, Quadro P6000 and P5000, TITAN X and Xp, GTX 1080 Ti and 1080, a P40 alone with a large model, or four P40.

## Cards

| Cards | State |
|---|---|
| One Tesla P40 24 GB | Qwen3.6-35B-A3B, GPT-OSS 20B, Unlimited-OCR-2, and twelve small models for several chats at a time, measured |
| Two Tesla P40 | most models; Qwen4 in daily use. Runs on [another machine](benchmarks/README.md#numbers-written-in-the-issues) too |
| Three Tesla P40 | GPT-OSS 120B and Qwen3.8-27B, measured. Qwen4 gains too little from a third card ([why](docs/EXPERIMENTS.md#three-cards)) |
| Quadro P4200 8 GB, a laptop | Qwen3.5-4B with `engine-small`, [measured](docs/HARDWARE.md#quadro-p4200-8-gb-in-a-laptop) |
| Tesla P100 16 GB | `engine-q4e` builds, never run on the card |
| Every other Pascal card | [tested or not](docs/PASCAL_CARDS.md) |

More: [docs/HARDWARE.md](docs/HARDWARE.md).

## Start

```bash
export DATA=/data/oce-pascal            # a folder with 100 GB free
git clone https://github.com/oce-projects/oce-pascal-llm-engine $DATA/repo
docker build -t oce-pascal:cuda12.6 $DATA/repo/docker
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ARCH=sm_61 -v $DATA:/data -w /data/repo \
  oce-pascal:cuda12.6 bash engine-q4e/build.sh
```

Then the server, the model and the first request: [docs/SETUP.md](docs/SETUP.md). That builds Qwen4's engine. For another model:
[docs/ENGINES.md](docs/ENGINES.md).

## Where the speed comes from

```mermaid
flowchart LR
  P[Prompt] --> K{Start already kept?}
  K -- yes --> R2[Read only what is new]
  K -- no --> R1[Read it all, in chunks]
  R1 --> W[Window of several tokens]
  R2 --> W
  W --> C[Keep the drafts that are right]
  C --> D[Draft the next tokens]
  D --> W
  C --> T[Text]
```

- **All cards work on every layer.** Each holds a share of every part, instead of waiting for the other card's layers.
- **Drafts.** The model's own draft layer, a draft model or a look-up in the text propose tokens; one window checks them all. The text does
  not change.
- **Whole numbers for reading.** The P40 multiplies bytes four at a time (`dp4a`), an instruction the P100 lacks.
- **Short kernels.** A Pascal processor keeps about 32 KB of code at hand: less code, the same sums, faster windows.
- **Shared pages.** A prompt that starts like an earlier one is read only from where it differs.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PASCAL_NOTES.md](docs/PASCAL_NOTES.md).

## Documents

**Numbers**

| Read | For |
|---|---|
| [ALL_RESULTS](docs/ALL_RESULTS.md) | everything side by side, with charts: models, cards, drafts, versions, optimizations |
| [GAINS](docs/GAINS.md) | each model before and after, and what the cards could divide |
| [EXPERIMENTS](docs/EXPERIMENTS.md) | everything that was tried, the failures too |
| [Community benchmarks](benchmarks/README.md) | numbers from other machines, and how to send yours |

**Using it**

| Read | For |
|---|---|
| [SETUP](docs/SETUP.md) | installing, the first request |
| [ENGINES](docs/ENGINES.md) | which engine for which model, how to build and start each |
| [MODELS](docs/MODELS.md) | the models in detail |
| [SMALL_MODELS](docs/SMALL_MODELS.md) | eighteen small models on one card: speeds, and what each gets right |
| [SMALL_ENGINE](docs/SMALL_ENGINE.md) | several conversations at once on one card: how to start it, how it works |
| [OCR](docs/OCR.md) | reading PDFs and pictures: speeds, errors, how to start |
| [PASCAL_CARDS](docs/PASCAL_CARDS.md) | every Pascal card, tested or still to test |
| [HARDWARE](docs/HARDWARE.md) | what runs on one, two and three cards |
| [SETTINGS](docs/SETTINGS.md) | every option that matters, and the values measured best |
| [OPERATIONS](docs/OPERATIONS.md) | daily running, changing engine without surprises |
| [TROUBLESHOOTING](docs/TROUBLESHOOTING.md) and [FAQ](docs/FAQ.md) | when something is wrong; short answers |

**Understanding and changing it**

| Read | For |
|---|---|
| [ARCHITECTURE](docs/ARCHITECTURE.md) | how the engines work |
| [PORTING](docs/PORTING.md) | bringing a new model: the questions and the steps |
| [PASCAL_NOTES](docs/PASCAL_NOTES.md) | what we learnt about programming these cards |
| [BENCHMARKS](docs/BENCHMARKS.md) | how to repeat each measurement |
| [GLOSSARY](docs/GLOSSARY.md) | the words used here |
| [ROADMAP](docs/ROADMAP.md) | the models to optimize, and what else comes next |
| [CONTRIBUTING](CONTRIBUTING.md), [SECURITY](SECURITY.md) | taking part; the servers have no API key |

## Licence and credits

[Apache 2.0](LICENSE). The first engine grew from q4e, by Megla123 (MIT). [NOTICE](NOTICE) lists the parts that stay under their own licence,
[docs/LEGAL.md](docs/LEGAL.md) the licences of the models and the rest. The donation buttons are for free gifts: nothing is given in exchange.
Not affiliated with NVIDIA or with the makers of the models.

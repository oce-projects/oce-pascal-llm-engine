# oce-pascal-llm-engine

[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-d9342b?logo=buymeacoffee&logoColor=white)](https://buymeacoffee.com/oscarcontatoengineering)
[![Donate via PayPal](https://img.shields.io/badge/Donate%20via%20PayPal-0070ba?logo=paypal&logoColor=white)](https://www.paypal.biz/OSCARCONTATO94)

![Version](https://img.shields.io/badge/version-0.4.0-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.x-76b900)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

An LLM engine for NVIDIA **Pascal** cards, made to give old Tesla P40 cards the speed that general engines leave on the table. It runs
**Qwen4-35B-A3B with 8-bit weights on two P40**, writes code at about 170 tokens per second and reads long prompts at about 2,300, behind
an OpenAI-compatible API. **Qwen3.6-35B-A3B** runs too, and writes code at about 225. So does **Qwen3-Next-80B-A3B**, an 80-billion model on
two cards, at about 150.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img alt="Tokens per second on two Tesla P40: llama.cpp, version 0.1.0 and version 0.2.0" src="docs/images/speed-light.svg">
</picture>

| Qwen4 on two Tesla P40, Q8_0, tokens per second | llama.cpp | This engine | Times |
|---|---:|---:|---:|
| Writing Python | 39.8 | **168.8** | 4.2 |
| Writing JavaScript | 35.3 | **187.6** | 5.3 |
| Writing Italian prose | 38.3 | **105.9** | 2.8 |
| Python with thinking | 33.4 | **123.8** | 3.7 |
| Reading a prompt of over 100,000 tokens | 503 | **2,345** | 4.7 |

One conversation, one run each, one machine. llama.cpp ran without speculative drafts, this engine uses them. The two long prompts are not
the same text. Everything about how it was measured, and the quality of the answers, is in [docs/RESULTS.md](docs/RESULTS.md).

**A million tokens of context.** With Qwen4, two P40 held a conversation of 977,004 tokens and still wrote 127 tokens a second
([how](docs/RESULTS.md#qwen4-at-a-long-context)).

**Status: experimental.** It is in daily use on the machine it was measured on, and has not been tried on another.

**Text only.** The engine reads and writes text. Some of these models can also look at images (Qwen4 is one): that part is not in the
engine and has not been tested with it.

**Testers wanted.** Do you have a Tesla P100, a Quadro P6000 or P5000, a Titan X or Xp, a GTX 1080 Ti, or more P40? Try the engine and
[send your numbers](benchmarks/README.md), the bad ones too. One command measures and writes the report; nothing is sent by itself.

## Models

| Model | Kind | State | Before | With this engine |
|---|---|---|---:|---:|
| **Qwen4-35B-A3B**, Q8_0 | experts | **optimized** | 39.8 | **168.8** |
| Qwen4-35B-A3B, UD-Q6_K_XL | experts | works, last measured with 0.1.0 | - | 135.5 |
| Qwen4-35B-A3B, UD-Q4_K_XL | experts | works, last measured with 0.1.0 | - | 132.2 |
| **Qwen3.6-35B-A3B**, Q8_0 | experts | works, speed measured, quality not yet | 55.0 | **225.6** |
| **Qwen3-Next-80B-A3B**, 3 and 4 bits | experts | works, speed measured, quality not yet | 45.8 | **149.3** |
| Qwen3.8-27B, Q8_0 | dense | studied, not supported yet | 7.3 | - |

Tokens per second while writing. What each model needs, and how its "before" was measured: [docs/MODELS.md](docs/MODELS.md).

## Cards

| Cards | State |
|---|---|
| Two Tesla P40 24 GB | measured, in daily use |
| Two Tesla P100 16 GB | builds, never run on the card. The Q8_0 file does not fit in 2 x 16 GB: a 4-bit one is needed |
| One card | not supported: the engine needs two |
| Three cards | measured on a bench, about 1.07 times as fast: not built ([why](docs/EXPERIMENTS.md#three-cards)) |

## Start

```bash
export DATA=/data/oce-pascal            # a folder with 100 GB free
git clone https://github.com/oce-projects/oce-pascal-llm-engine $DATA/repo
docker build -t oce-pascal:cuda12.6 $DATA/repo/docker
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ARCH=sm_61 -v $DATA:/data -w /data/repo \
  oce-pascal:cuda12.6 bash engine-q4e/build.sh
```

Then the server, the model and the first request: [docs/SETUP.md](docs/SETUP.md).

## Where the speed comes from

```mermaid
flowchart LR
  P[Prompt] --> K{Start already kept?}
  K -- yes --> R2[Read only what is new]
  K -- no --> R1[Read it all, 8-bit whole numbers]
  R1 --> W[Window of up to 5 tokens]
  R2 --> W
  W --> C[Keep the drafts that are right]
  C --> D[Draft the next tokens]
  D --> W
  C --> T[Text]
```

- **Both cards work on every layer.** Each holds half of every expert, instead of waiting for the other card's layers.
- **Drafts.** The model's own draft layer and a look-up in the text propose up to 4 tokens; one window checks them all.
- **Whole numbers for reading.** The P40 multiplies bytes four at a time (`dp4a`), an instruction the P100 lacks.
- **Short kernels.** A Pascal processor keeps about 32 KB of code at hand: less code, the same sums, faster windows.
- **Shared pages.** A prompt that starts like an earlier one is read only from where it differs.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PASCAL_NOTES.md](docs/PASCAL_NOTES.md).

## Documents

| Read | For |
|---|---|
| [SETUP](docs/SETUP.md) | installing, the first request, what can go wrong |
| [SETTINGS](docs/SETTINGS.md) | every option that matters, and the values measured best |
| [MODELS](docs/MODELS.md) | models done, models studied, what a new one takes |
| [RESULTS](docs/RESULTS.md) | speed, quality and window times, version by version |
| [EXPERIMENTS](docs/EXPERIMENTS.md) | everything that was tried, the failures too |
| [BENCHMARKS](docs/BENCHMARKS.md) | how to repeat each measurement |
| [Community benchmarks](benchmarks/README.md) | numbers from other machines, and how to send yours |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | how the engine works |
| [PASCAL_NOTES](docs/PASCAL_NOTES.md) | what we learnt about programming these cards |
| [OPERATIONS](docs/OPERATIONS.md) | changing engine without surprises, logs, going back |
| [FAQ](docs/FAQ.md) and [ROADMAP](docs/ROADMAP.md) | short answers, what comes next |

## Licence and credits

[Apache 2.0](LICENSE). The engine grew from q4e, by Megla123 (MIT); [NOTICE](NOTICE) lists the parts that stay under their own licence.

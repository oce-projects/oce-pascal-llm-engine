# Roadmap

Rule: a change goes in only with its speed measured and its answers checked against the version before it.

**Done:** 8-bit weights, 204,800 positions, then a million, short kernels, tuned drafts, conversations in shared pages, 8-bit and 16-bit
reading, Qwen3.6, Qwen3-Next-80B. See [EXPERIMENTS.md](EXPERIMENTS.md).

| Next | Why | State |
|---|---|---|
| Quality of Qwen3.6 and Qwen3-Next-80B | their speed is measured, their answers are not | the 270 questions, to be run |
| Other models | the list below, one at a time | Qwen3-Coder-Next is next: the shape of Qwen3-Next-80B |
| Tesla P100 | the other large Pascal card | builds, kernels right on a P40; needs the card |
| Numbers from other machines | the engine was measured on one | [testers wanted](../benchmarks/README.md) |
| Images | Qwen4 and Qwen3.6 can look at them; the engine only does text | not started, not tested |
| Tesla V100 32 GB | about 2.6 times the memory bandwidth of a P40 | idea; needs the cards, and kernels of its own |
| PCIe x16 | the two cards sit on x8 here | not tested |
| One card | needs a smaller quantisation, or experts in RAM | idea |
| An installer | to do what [SETUP.md](SETUP.md) says | idea |

**Left out:** three cards, for speed (about 1.07 times). They could still give room for a longer context or a second conversation.

## Models to run on this engine

The author already ran these on Tesla P40 cards with other engines. Each one gets the same work: port, answers checked, speed measured with
the same script, a line in [MODELS](MODELS.md). Original weights only, no fine-tunes.

| Order | Model | Cards | Speed today (write, tok/s) | What the port takes |
|---|---|---:|---:|---|
| done | Qwen3.6-35B-A3B, Q8_0 | 2 | 55.0 (llama.cpp), **225.6 here** | done in 0.3.0 |
| done | Qwen3-Next-80B-A3B, 3 and 4 bits | 2, tight | 45.8 (llama.cpp), **149.3 here** | done in 0.4.0 |
| 2 | Qwen3-Coder-Next, 3 and 4 bits | 2, tight | not measured | small: the same shape |
| 3 | Qwen3.8-27B, Q8_0, dense | 2 | 7.3 (Ollama, a fine-tune) | medium: another width, no experts |
| 4 | GPT-OSS 120B, Q8_0 | 3 | 48.2 (llama.cpp) | large: another architecture, and a split in three |
| 5 | Qwen3.5-122B-A10B, 3 or 4 bits | 3 | 27.0 (llama.cpp, a fine-tune at 3 bits) | large: width 3,072, and a split in three |

The speeds come from different prompts and dates: they say where a model starts, they do not rank the models. Two cards come first. "Tight":
0.25 GB were left on a card with 65,536 positions.

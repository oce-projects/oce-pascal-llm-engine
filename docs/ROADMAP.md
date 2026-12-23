# Roadmap

Rule: a change goes in only with its speed measured and its answers checked against the version before it.

**Done:** 8-bit weights, 204,800 positions, short kernels, tuned drafts, conversations in shared pages, 8-bit and 16-bit reading, Qwen3.6. See
[EXPERIMENTS.md](EXPERIMENTS.md).

| Next | Why | State |
|---|---|---|
| Quality of Qwen3.6 | its speed is measured, its answers are not | the 270 questions, to be run |
| Other models | the list below, one at a time | Qwen3-Next-80B-A3B is being ported |
| Tesla P100 | the other large Pascal card | builds, kernels right on a P40; needs the card |
| Numbers from other machines | the engine was measured on one | [testers wanted](../benchmarks/README.md) |
| One million positions | a third card, or RAM, for the conversation's memory | to be tested with Qwen4 |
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
| 2 | Qwen3-Next-80B-A3B, 4 bits | 2, tight | not measured | medium: same width and attention, 48 layers, 512 experts, 10 a token |
| 3 | Qwen3.8-27B, Q8_0, dense | 2 | 7.3 (Ollama, a fine-tune) | medium: another width, no experts |
| 4 | GPT-OSS 120B, Q8_0 | 3 | 48.2 (llama.cpp) | large: another architecture, and a split in three |
| 5 | Qwen3.5-122B-A10B, 3 or 4 bits | 3 | 27.0 (llama.cpp, a fine-tune at 3 bits) | large: width 3,072, and a split in three |

The speeds come from different prompts and dates: they say where a model starts, they do not rank the models. Two cards come first. "Tight"
is a calculation: the experts of the 80B at 4.5 bits a weight take 21.7 GB of the 25.8 GB of each card.

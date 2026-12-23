# Roadmap

Rule: a change goes in only with its speed measured and its answers checked against the version before it.

**Done:** 8-bit weights, 204,800 positions, short kernels, tuned drafts, conversations in shared pages, 8-bit and 16-bit reading. See
[EXPERIMENTS.md](EXPERIMENTS.md).

| Next | Why | State |
|---|---|---|
| Qwen3.6-35B-A3B | same width, experts and recurrence as Qwen4: the closest model | studied ([MODELS](MODELS.md)) |
| A dense model, Qwen3.8-27B | to see how far two cards at the same time bring it | studied; needs its own kernels |
| Tesla P100 | the other large Pascal card | builds, kernels right on a P40; needs the card |
| PCIe x16 | the two cards sit on x8 here | not tested |
| One card | needs a smaller quantisation, or experts in RAM | idea |
| An installer | to do what [SETUP.md](SETUP.md) says | idea |

**Left out:** three cards, for speed (about 1.07 times). They could still give room for a longer context or a second conversation.

# Short answers

**Why only two cards?** Every layer is cut in two halves. Three cards were measured on a bench: about 1.07 times as fast, because the extra
exchanges take most of the gain. See [EXPERIMENTS](EXPERIMENTS.md#three-cards).

**Can it run on one card?** No. One P40 cannot hold the 8-bit experts, and the engine expects two halves.

**Does it work on the Tesla P100?** Not known: we have none. This version builds for it (`sm_60`), and its writing kernels, built that way and run on a
P40, give the same bits. Its speed was not measured. Two things are certain. The Q8_0 file has 38.2 GB of weights and two P100 have 32 GB, so
it takes a 4-bit file. And 8-bit reading is not there, because the P100 has no `dp4a`; it has fast 16-bit floats instead, which the engine
uses. If you have two, please [tell us](../CONTRIBUTING.md) what you see.

**On newer cards?** Not tried. They have faster ways to do the same sums, and engines that use them.

**How long can a conversation be?** With Qwen4, a million positions on two cards: 977,004 tokens were held, and words hidden in them
found. Reading them takes minutes. The default is 204,800. Qwen3.6 was tested to 204,800 too, Qwen3-Next-80B to 65,536.

**Which models?** Qwen4-35B-A3B, Qwen3.6-35B-A3B and Qwen3-Next-80B-A3B, each with its own build. See [MODELS](MODELS.md) for the ones studied and for what a
new one takes.

**Is 8-bit reading worse?** On 270 questions we saw no difference beyond noise: 260 and 262 right answers against 262 and 261. Set
`Q4E_PF_INT=0` if you want the exact sums and half the speed.

**Do drafts change the text?** No. A draft is kept only when it is the token the model would have written.

**Why is prose slower than code?** Drafts are right less often. Each window then yields fewer tokens.

**Why compare with llama.cpp without drafts?** That is how it ran on this machine before. With its own drafts it is a little faster: 44.8
against 38.8 tokens per second on eight short answers with tools (4 December 2026, three P40, a fine-tune of the model).

**Can I use it in a product?** Yes, under [Apache 2.0](../LICENSE). Keep the `NOTICE` file and the licences in `third_party/`. The model has a
licence of its own.

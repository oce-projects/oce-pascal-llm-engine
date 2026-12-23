# Short answers

**How many cards do I need?** One is enough for GPT-OSS 20B and for Qwen3.6-35B-A3B with experts at 3 and 4 bits. Two run most models at 8
bits. Three run GPT-OSS 120B, and make the dense Qwen3.8-27B faster. The list: [HARDWARE](HARDWARE.md#what-runs-on-what).

**Why does Qwen4 not use a third card?** On a bench it was about 1.07 times as fast: a model with experts reads few weights for a token, so
the extra exchanges take most of the gain. A dense model reads them all, and there a third card gives 1.30 times without drafts. See
[EXPERIMENTS](EXPERIMENTS.md#three-cards).

**Which model should I take?** We cannot say which answers best: only Qwen4 was put through the 270 questions with every setting. For speed,
look at [ALL_RESULTS](ALL_RESULTS.md).

**Does it work on the Tesla P100?** Not known: we have none. This version builds for it (`sm_60`), and its writing kernels, built that way and run on a
P40, give the same bits. Its speed was not measured. Two things are certain. The Q8_0 file has 38.2 GB of weights and two P100 have 32 GB, so
it takes a 4-bit file. And 8-bit reading is not there, because the P100 has no `dp4a`; it has fast 16-bit floats instead, which the engine
uses. If you have two, please [tell us](../CONTRIBUTING.md) what you see.

**On newer cards?** Not tried. They have faster ways to do the same sums, and engines that use them.

**How long can a conversation be?** With Qwen4, a million positions on two cards: 977,004 tokens were held, and words hidden in them
found. Reading them takes minutes. The default is 204,800. The other models: 65,536 to 262,144 positions, in
[ALL_RESULTS](ALL_RESULTS.md#the-big-table).

**Which models?** Qwen4, Qwen3.6, Qwen3-Next, Qwen3-Coder-Next, Ornith, Groot, GPT-OSS and Qwen3.8-27B: [ENGINES](ENGINES.md). The next ones
are in the [ROADMAP](ROADMAP.md#models-to-optimize).

**Is 8-bit reading worse?** On 270 questions we saw no difference beyond noise: 260 and 262 right answers against 262 and 261. Set
`Q4E_PF_INT=0` if you want the exact sums and half the speed.

**Do drafts change the text?** No. A draft is kept only when it is the token the model would have written.

**Why is prose slower than code?** Drafts are right less often. Each window then yields fewer tokens.

**Why compare with llama.cpp without drafts?** That is how it ran on this machine before. With its own drafts it is a little faster: 44.8
against 38.8 tokens per second on eight short answers with tools (4 December 2026, three P40, a fine-tune of the model).

**Can I use it in a product?** Yes, under [Apache 2.0](../LICENSE). Keep the `NOTICE` file and the licences in `third_party/`. The model has a
licence of its own: [LEGAL](LEGAL.md#the-models).

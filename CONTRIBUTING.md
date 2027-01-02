# Contributing

Reports from other machines are the most useful thing right now: few kinds of card are tested. **The quick way is [a comment here](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3)** with your cards, the model and the tokens per second.

**We are looking for testers with every other Pascal card**, Tesla, Quadro and GeForce: [the list, with a tick on those done](docs/PASCAL_CARDS.md).

**A report** is one file: `tools/share_benchmark.py` measures the engine and writes it, with the cards, the settings and the speeds and
without any text. How to make it and send it: [benchmarks/README.md](benchmarks/README.md). Please do not paste private prompts.

**A change** should have:

1. one idea, with the number before and after, on the same requests;
2. the answer to "same bits?": a bench that compares every value, or `tools/known_answers.py`;
3. if the bits change, a switch that is off by default and a quality test;
4. a line in `CHANGELOG.md`, and one in `docs/EXPERIMENTS.md` even if it did not work.

[#2](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2) is a good example: one idea, the numbers before and after, a bench, a switch, and what was not tried.

A new model: start from [docs/PORTING.md](docs/PORTING.md). The next ones on our list are in the [roadmap](docs/ROADMAP.md#models-to-optimize).
Code that comes from elsewhere is named in `NOTICE`, with its licence. How we treat each other: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Code, comments and documents are in English. Contributions are taken under the [Apache 2.0](LICENSE) licence.

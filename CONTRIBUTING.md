# Contributing

Reports from other machines are the most useful thing right now: the engine was measured on one.

**A report** should have the cards, their PCIe width, the driver, the version, the configuration, and the output of
`tools/bench_speed.py`. Please do not paste private prompts.

**A change** should have:

1. one idea, with the number before and after, on the same requests;
2. the answer to "same bits?": a bench that compares every value, or `tools/known_answers.py`;
3. if the bits change, a switch that is off by default and a quality test;
4. a line in `CHANGELOG.md`, and one in `docs/EXPERIMENTS.md` even if it did not work.

Code, comments and documents are in English. Contributions are taken under the [Apache 2.0](LICENSE) licence.

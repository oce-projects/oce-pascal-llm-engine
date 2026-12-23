# What is whose

This project starts from **q4e**, the Qwen4-35B-A3B engine written by **Megla123** in
[Scream-P100](https://github.com/Megla123/Scream-P100) (MIT). The import is commit `b202038` of that repository, kept unchanged in
this repository's first commit. The speed of this engine comes from that work. This is a separate project, not maintained or
endorsed by its author.

| Part | Origin | Licence |
|---|---|---|
| `engine-q4e/` | Scream-P100, written from scratch by Megla123; the changes since the first commit are ours | MIT |
| `engine-q4e/src/q4e_iq.cuh` | the IQ3_S grid and the IQ4 table look-up are ggml's | MIT, [third_party/ggml](third_party/ggml/LICENSE) |
| the thread layout of `k_pf_qsa2` | idea from JahadTK's [Project Neo](https://github.com/JahadTK/Project-Neo), written anew by Megla123 | MIT |
| `engine-q35/` | Scream-P100: teaches Strata's server Qwen4's template and tool calls | MIT |
| `engine/data/draft_vocab_sl.bin` | sFNX's `draft_vocab_en.bin` by John Fink plus token ids chosen by Megla123 | MIT, [third_party/sfnx](third_party/sfnx/NOTICE.md) |
| `scripts/`, `profile/`, `bench/`, `docs/UPSTREAM_Q4E.md` | Scream-P100 | MIT |
| `docker/`, `configs/`, `tools/`, the other files in `docs/`, `engine-q4e/src/q4e_small.cuh`, `q4e_pf8.cuh`, `q4e_pages.hpp`, `engine-q4e/bench/discarded/`, `engine-q4e/bench/mb_q8x.cu` | ours | MIT |

Not included: the model files (their licences are their owners'), and [Strata](https://github.com/Niko1221/Strata)'s server v0.2.9
(MIT, [third_party/strata](third_party/strata/LICENSE)), which this engine runs behind.

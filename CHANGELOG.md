# Changelog

## 0.1.0 - 2026-12-22

- Import of q4e from Scream-P100 `b202038` (MIT, Megla123), unchanged, as the first commit.
- Q8_0 routed experts for the decode windows, the one-token graph and the prompt path, with a check against the CPU
  (`engine-q4e/bench/mb_q8x.cu`).
- Container launcher, configurations for two Tesla P40 (8 bit and 6 bit), speed bench, results, setup steps and roadmap.

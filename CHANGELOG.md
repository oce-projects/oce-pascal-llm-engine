# Changelog

## 0.1.1 - 2026-12-22

- `Q4E_SELDUMP=FILE` works while serving: the experts every token picked, for reply windows (with weights, window time and the rows
  kept) and prompt chunks. Numbers only, no text; off by default; it stops at `Q4E_SELDUMP_MIB` (512).
- `tools/expert_routes`: `routes_dump.cpp` records the picks of texts through llama.cpp, `routes_place.py` judges placements of whole
  experts on two and three cards from either recording.
- `tools/replay/request_study.py`: what saved points and drafts from written text could give, from recorded requests, without a card.
- `bench/mb_win3.cu`: a whole window with the model's sizes and the real exchanges on two or three cards, whole and part by part.
- `bench/mb_split3.cu`: a window's parts timed at a half and at the largest share of three cards, on one card.
- `bench/mb_q8x.cu`: the gate and up products of an expert cut for three and four cards.

## 0.1.0 - 2026-12-22

- Import of q4e from Scream-P100 `b202038` (MIT, Megla123), unchanged, as the first commit.
- Q8_0 routed experts for the decode windows, the one-token graph and the prompt path, with a check against the CPU
  (`engine-q4e/bench/mb_q8x.cu`).
- Container launcher, configurations for two Tesla P40 (8 bit and 6 bit), speed bench, results, setup steps and roadmap.

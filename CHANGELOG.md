# Changelog

## 0.1.2 - 2026-12-23

- Shorter window kernels (`src/q4e_small.cuh`): Pascal keeps about 32 KB of code an SM and a window ran about 111 KB of it, read again
  from memory at every change of kernel. Loops instead of long unrolls, the same sums in the same order: the same bits. On two Tesla P40
  a window of 1 / 2 / 3 / 5 tokens goes from 12.85 / 16.31 / 19.46 / 26.42 ms to 11.25 / 13.54 / 16.05 / 22.20 ms.
- The exchange between the cards and the layer's combine in one launch, with 4-byte slots and a sentinel (half the PCIe bytes).
- The shared expert's gate and up rows in the experts' launch; the mixers' grids for the P40's 30 SMs.
- `Q4E_OFF=small` (or `smdense`, `smhc`, `smroute`, `smgu`, `smdown`, `smgdn`, `smx`, `xcs`, `gush`): back to the long kernels, whole or
  in part. `Q4E_BENCH_SETS="-small;;-xcs"`: the bench runs each set of options after one load and prints a hash of the residuals.
- `Q4E_ARMS`: draft policies taken in turn, one a request; `Q4E_DRAFTLOG=FILE`: rows, times and draft probabilities of every round.
- `bench/mb_small.cu` (old against short kernels, bit by bit), `mb_tune.cu` (grids and reads ahead), `mb_state.cu` (the recurrent state's
  least time), `mb_switch.cu` (what changing kernels costs), `mb_dp4a.cu` (the prompt reader's products with 8-bit activations).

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

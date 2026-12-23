# Discarded ideas

Kernels that were measured and left out of the engine, kept with their benches so that nobody has to write them twice. The numbers are in
[docs/EXPERIMENTS.md](../../../docs/EXPERIMENTS.md).

| File | Idea |
|---|---|
| `q4e_gdn.cuh`, `mb_gdn.cu` | the recurrence with 4 columns a lane |
| `q4e_int.cuh`, `mb_int.cu` | 16-bit activations for writing windows (`mb_int` wants recorded picks: 64 windows x 40 layers x 5 tokens x 8 experts, int32) |
| `mb_peak.cu` | the card's plain speed in `dp2a`, `dp4a`, multiply-add and conversions |

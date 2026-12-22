# Results

Machine: Xeon E5-2699 v4, 128 GB RAM, Tesla P40 24 GB (two of three used), driver 580, CUDA 12.6 in a container. 22 December 2026.
Every number is a single run. `tools/bench_speed.py` makes the same kinds of requests; its long texts are now this repository's
sources, so its numbers can differ a little from these.

| | llama.cpp Q8_0 | UD-Q6_K_XL | Q8_0 |
|---|---:|---:|---:|
| Context of the run | 262,144 | 204,800 | 131,072 |
| Python, temperature 0 / 1 (tok/s) | 39.8 / 39.2 | 135.5 / 129.5 | 124.7 / 118.7 |
| Italian, temperature 0 / 1 | 38.3 / 31.7 | 95.0 / 87.6 | 88.9 / 90.6 |
| JavaScript, temperature 0 / 1 | 35.3 / 34.1 | 133.9 / 142.4 | 142.1 / 128.5 |
| First token after 45,522 tokens (s) | 78.6 | 41.0 | 40.2 |
| First token after 104,611 tokens (s) | 208.0 | 95.9 | 94.0 |
| Agent turn, about 2,000 new tokens (s) | 3.2 | 2.0 | 2.0 |
| Answers valid against a JSON schema | 12 of 12 | 12 of 12 | 12 of 12 |
| Free on the fuller card when serving (MB) | - | 3,484 | 1,049 |

- The UD-Q6_K_XL run used a file whose draft-layer experts (`blk.40`) were replaced with Q5_K ones, because q4e could not read
  them in Q8_0. With the Q8_0 kernels this should not be needed any more: not tested.
- At 131,072 positions the Q8_0 run keeps the K/V in host memory, with a cache of 63,732 positions on the cards.
- Another program used 2,152 MiB of the fuller card.

## Quality

A bench of 270 calculation questions answered with tools, thinking on: UD-Q6_K_XL on this engine 260 right, Q8_0 on llama.cpp 264.
Q8_0 on this engine: **not run yet**.

## The 8-bit kernels

`engine-q4e/bench/mb_q8x.cu` compares each kernel with a CPU reference in double precision: 12 of 12 agree. Microseconds a launch
on one P40, gate and up / down:

| Tokens in the window | Q6_K | Q8_0 |
|---:|---:|---:|
| 1 | 29.5 / 14.3 | 38.0 / 28.7 |
| 3 | 71.2 / 40.7 | 96.7 / 70.2 |
| 16 | 349.9 / 160.3 | 463.2 / 247.2 |

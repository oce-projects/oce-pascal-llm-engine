# Experiments

What was tried since 0.1.0 (22 December 2026 to 1 January 2027) on Tesla P40 cards, with the numbers, kept or not. Final numbers:
[ALL_RESULTS](ALL_RESULTS.md). What was tried for the page reader is in [OCR](OCR.md#tried-and-left-out). Benches are in `engine-q4e/bench/`, those of discarded ideas in `engine-q4e/bench/discarded/`.

**Same bits** means: the same answers to the control questions and, for a kernel, no different value against the one it replaces.

## All in one table

| Idea | Measured | Same bits | In the engine |
|---|---|---|---|
| Window kernels with less code | a window of 3: 19.46 to 16.05 ms | yes | 0.1.2 |
| Exchange between the cards and combine in one launch | 9.10 to 4.38 us (3 tokens, one card) | yes | 0.1.2 |
| An expert picked by several tokens read once (gate, up) | a window of 5: 19.52 to 18.53 ms (one card) | yes | 0.1.3 |
| The same for the experts' down product | 18.53 to 20.07 ms | yes | no, slower |
| Conversations in shared pages | keeping them: 9.40 to 1.20 s over 40 requests | yes | 0.1.3 |
| Both cards load at the same time | 200 to 167 s | yes | 0.1.3 |
| The 64 best tokens found on the card | 238 to 49 us (5 rows) | yes | 0.1.3 |
| Short reads over the cards' own rows | 114 tokens: 309 to 246 ms | yes | 0.1.4 |
| No draft where the sampler leaves the likeliest token | 125.7 to 130.4 tokens/s | yes | 0.1.4 |
| Copies in windows of 5, not of 16 | 205 to 250 tokens/s | yes | `--lookup 4` |
| 8-bit activations for prompt reading | 1,149 to 2,489 tokens/s | **no** | 0.1.3, a switch |
| 16-bit activations for prompt reading | 1,149 to 1,870 tokens/s | **no** | 0.1.5, a switch |
| Two rows a warp in windows of 4 and 5 | a window of 5: 20.94 to 20.39 ms | yes | 0.1.5 |
| 16-bit activations for writing windows | experts' down 57.3 to 66.8 us (5 tokens) | no | no, slower |
| Attention over the whole context as a matrix product (Qwen3.6) | reading 129,667 tokens: 305.6 to 1,044.9 tokens/s | no, rounding | 0.3.0 |
| Experts of 3 and 4 bits read in whole numbers (Qwen3-Next) | reading 19,619 tokens: 479.9 to 1,571.1 tokens/s | no, rounding | 0.4.0 |
| Experts of Q5_K and Q6_K read in whole numbers (Qwen4 UD-Q4_K_XL), by Martinedo | reading 64,000 tokens on their two P40: 1,139 to 2,340 tokens/s | no, rounding | 0.8.3, a switch: `Q4E_PF_INT=8` |
| A million positions on two cards (Qwen4) | 977,004 tokens held, 127.3 tokens/s written | - | 0.4.0, a setting |
| One card, both halves in one graph (Qwen3.6, 3 and 4 bits) | 147.7 tokens/s; the next turn is slower than llama.cpp's | - | 0.5.0 |
| **Three cards for Qwen4** | **about 1.07 times (window bench)** | - | **no** |
| `engine-oss`: sums exchanged in 16 bits while reading | GPT-OSS 120B, 4,163 tokens: 900 to 1,364.7 tokens/s | no, rounding | 0.5.0 |
| `engine-oss`: new attention kernel | one layer, window of 4, 50,000 keys: 6,394.9 to 948.8 us | no, rounding | 0.5.0 |
| The same kernel for reading | 2,048 tokens, 50,000 keys: 263.3 to 310.5 ms | no | no, slower |
| `engine-oss`: drafts from a DFlash model | GPT-OSS 20B, six texts, mean: 86.2 to 113.4 tokens/s | same words | 0.5.0, a switch |
| `engine-dense`: reading in two halves, new product | Qwen3.8-27B, 10,534 tokens: 439.1 to 639.7 tokens/s | no, rounding | 0.5.0 |
| `engine-dense`: a third card | without drafts 19.8 to 25.8 tokens/s, mean of six texts | no, rounding | 0.5.0 |
| `engine-dense`: drafts by their cost, not by a threshold | mean of eight tests: 50.2 to 50.8 tokens/s | same words | 0.5.0 |
| `engine-small`: several chats in one step | FrogNano-4B, six chats: 80.6 tokens/s in all with `engine-dense`, 249.2 with `engine-small` | not compared | 0.7.0 |
| `engine-small`: weights first, then a vector at a time | a step of 6 chats: 29.8 to 22.9 ms | yes | 0.7.0 |
| `engine-small`: 7 vectors asked for late | a step of 7 tokens: 28.5 to 26.6 ms | yes | 0.7.0 |
| the same with 8 vectors by 4 rows | a step of 8 tokens: 30.1 to 32.5 ms | yes | no, slower |
| `engine-small`: four sums with 6 shuffles, not 20 | a recurrent layer while reading: 4.21 to 2.66 ms | yes | 0.7.0 |
| `engine-small`: no pass of the draft layer where it does not pay | six chats: 248 to 259 tokens/s | same words | 0.7.0 |
| `engine-small`: an expert read once for up to 4 chats, 2 rows a warp, the next weights asked for while these are summed | MiniCPM5-15B, six chats: 217.7 to 294.2 tokens/s | same words | 0.7.0 |
| the same with 4 rows a warp | MiniCPM5-15B, a step of six chats: 23.1 to 26.9 ms; the registers do not suffice | same words | no, slower |
| the same for Ling-3.0-tiny | six different chats: 367.1 to 401.8 tokens/s | same words | 0.7.0 |
| `engine-small`: attention in whole numbers while reading | MiniCPM5-15B, 17,000 tokens: 885 to 1,662 tokens/s; 60,000: 334 to 762 | no, rounding | 0.7.0 |
| the same with 8 questions a thread, not 4 | about 4.5 times slower: the registers do not suffice | not compared | no, slower |
| `engine-small`: keys and values in 8 bits | Qwen3.5-4B, a prompt of 20,000 tokens: 1,579 to 1,685 tokens/s; a step there 23.8 to 20.2 ms; 48% less memory for them | no, rounding | 0.8.0 |
| `engine-small`: the price of a step goes back to the first guess when it is not used | told wrong prices, OpenFrogNano-4B, one chat: 60.5 to 132.7 tokens/s | same words | 0.8.1 |
| `engine-small`: the eyes' weights in the computer's memory, a layer at a time | 1920 x 1088 points in 1.06 s | as llama.cpp's, cosine 0.997 | 0.8.0 |

## Three cards

**`engine-q4e` runs on one or two cards. There is no three-card version of it**: the gain was measured first, on a bench, and was too small.
The other two engines do run on three: GPT-OSS 120B needs the room, and Qwen3.8-27B is dense, so every card has weights to read.

`mb_win3.cu` runs a whole window of 40 layers with the engine's kernels, weights of the real sizes (random values), experts recorded from
real work and the real exchanges between the cards. Left out: the attention's own kernel, PLE, drafts, the host's work. Every expert is cut
in 192 / 160 / 160 rows, the value heads in 12 / 10 / 10. Milliseconds a window, with the kernels of 0.1.1:

| Tokens | Two cards | Three, card to card | Three, through host memory | Times |
|---:|---:|---:|---:|---:|
| 1 | 12.43 | 10.87 | 11.26 | 1.14 |
| 2 | 15.40 | 14.17 | 14.48 | 1.09 |
| 3 | 18.73 | 17.56 | 17.98 | 1.07 |
| 5 | 25.97 | 24.50 | 24.80 | 1.06 |

The exchanges take what the third card gives: 1.11 to 2.45 ms in a window of 3; without them it would be 1.23 times. The bench was not run
again after the kernels got shorter. On this machine the third card also has other work.

How to place the experts was studied on recorded picks (8,517 windows of real work). Share of the work on the busiest card, less is better:

| Placement | Two cards | Three cards |
|---|---:|---:|
| Every expert cut (two cards: in use) | 50.0 % | 37.5 % |
| Whole experts, at random | 61.0 % | 47.2 % |
| Whole, usual companions together | 90.6 % | 82.5 % |
| Whole, usual companions apart | 56.7 % | 42.0 % |
| Apart, the 25 % most used on two cards | 50.0 % | 36.3 % |

Companions belong on different cards, and cutting every expert is as good as anything simpler. `tools/expert_routes/`.

## Why a window was slow: the code itself

Alone, the parts of a window of 3 took 15.20 ms; one after the other, 18.62 ms. Pascal keeps about 32 KB of code an SM, a window ran about
111 KB of it, and the code was read again from memory at every change of kernel (`mb_switch.cu`):

| Code of a kernel | Extra time when 8 of them take turns, 16 MB read in between |
|---:|---:|
| 1.6 KB | 0.01 us |
| 2.9 KB | 1.27 us |
| 5.6 KB | 3.32 us |
| 10.9 KB | 6.85 us |

Loops instead of long unrolls, with the same sums in the same order (`q4e_small.cuh`), brought most of it back. This was the largest gain
in writing.

## Windows of 5 tokens

Half of the windows of real work have 5 tokens. There a product waits for its reads of shared memory: every staged input is now read once
for two rows. Microseconds, 5 tokens (`mb_warps.cu`; 46 comparisons, each repeated 2,000 times, no different value):

| Product | One row a warp | Two rows | 16-bit activations (discarded) |
|---|---:|---:|---:|
| 6176 x 2048 | 66.9 | 55.9 | 55.0 |
| 2048 x 2048 | 27.9 | 25.9 | 25.6 |
| 512 x 2048 | 12.3 | 10.2 | 11.1 |
| Mixer, first product | 17.9 | 16.6 | 18.1 |
| Mixer, second product | 20.7 | 29.4 (not used) | 17.5 |
| Experts, gate and up | 108.4 | 107.9 (not used) | 104.8 |
| Experts, down | 57.3 | 70.9 (not used) | 66.8 |

With 1 to 3 tokens there is nothing to gain this way.

## Prompt reading in whole numbers

The weights stay Q8_0; the activations become whole numbers with a scale a block of 32 values. Microseconds on one card (`mb_pf8.cu`,
`mb_pf16.cu`):

| Product | f32 | 16 bits | 8 bits |
|---|---:|---:|---:|
| 6176 x 2048, 3,072 tokens | 13,028 | 6,875 | 4,239 |
| A layer's experts, gate and up, 2,048 tokens | 9,097 | 5,028 | 3,006 |
| A layer's experts, down | 4,987 | 3,303 | 1,803 |
| Sum of the 8 experts | 567 | 342 | 342 |

Two things cost the 16-bit version half of its gain at first: lanes that read the same bank of shared memory (9,141 to 6,875 us when the
even groups are stored before the odd ones), and three blocks an SM, which spilled registers.

## Experts of 3 and 4 bits read in whole numbers

Reading in whole numbers wanted Q8_0 experts. The weights of IQ3_S and IQ4_XS are whole numbers of a byte too, once taken out of their
tables, with a scale a block of 32. Q4_K adds an offset a block: it costs one more sum, of the block's activations. So the same product
works for all of them: each weight is unpacked once, on its way to shared memory, and serves the 64 tokens of a tile.

A layer's experts of Qwen3-Next-80B, half of each, 2,048 tokens, microseconds on one card (`mb_pf8q.cu`):

| Product | f32 | Whole numbers, 8 bits | Times |
|---|---:|---:|---:|
| Gate and up, IQ3_S | 34,257 | 6,403 | 5.35 |
| Down, Q4_K | 6,968 | 3,350 | 2.08 |

The products are 1.0 % of their size away from the f32 ones, as with Q8_0: that is the rounding of the activations. The weights are not
rounded. On the whole model: 19,619 tokens at 479.9 tokens/s before, 1,571.1 after.

A mistake on the way: the code took a token's row as `slot >> 3`, right for models that pick 8 experts and wrong for this one, which picks
10. The bench showed it at once (results 5.6 times their size away); the speed did not.

### Q5_K and Q6_K

Written and measured by [Martinedo](https://github.com/Martinedo) on two Tesla P40 ([#2](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2)).

Files that mix types by layer (Qwen4 UD-Q4_K_XL: gate and up Q4_K or Q5_K, down Q5_K or Q6_K) were refused. Q5_K has Q4_K's offset a block.
Q6_K has a scale for 16 weights, not 32: its product sums the two halves of a block apart. A layer's experts, 2,048 tokens, microseconds on one
card (`mb_pf8q.cu`):

| Product | f32 | Whole numbers, 8 bits | Times |
|---|---:|---:|---:|
| Gate and up, Q5_K | 9,300 | 3,900 | 2.38 |
| Down, Q5_K | 5,183 | 2,291 | 2.26 |
| Down, Q6_K | 5,293 | 2,274 | 2.33 |

The products are 0.09 to 0.34 % of their size away from f32's. With `EXACT=1` the bench gives activations that 8 bits hold as they are, so only the
decoding of the weights is left: down agrees to 2e-4 of its size, gate and up to about half a step.

Qwen4-35B-A3B UD-Q4_K_XL on two P40s, one run each: first token after 8,000 tokens 7.24 to 3.56 s, after 64,000 56.9 to 27.7 s. With the
switch off the four known answers are the same as before; with it all four differ in their words. 72 coding problems (four runs of 18 each way): 63 solved with it, 52 without; we read that as no
loss, not as a gain.

**The bench on our own card**, one Tesla P40, 2 January 2027, microseconds:

| Product | f32 | Whole numbers, 8 bits | Times |
|---|---:|---:|---:|
| Gate and up, Q5_K | 9,604 | 3,876 | 2.48 |
| Down, Q5_K | 5,226 | 2,239 | 2.33 |
| Down, Q6_K | 5,502 | 2,192 | 2.51 |

All sixteen runs pass, those with `EXACT=1` too. The types that worked before (IQ3_S, IQ4_XS, Q4_K) are as far from f32 as they were and take the same time.
[Riposte82](https://github.com/oce-projects/oce-pascal-llm-engine/issues/1#issuecomment-8196909672) ran it on another P40, held to 125 W: 2.46 to 2.65 times. Not tried: a whole model with these types on one card.

## Attention over the whole context

Qwen4 chooses at most 2,048 positions to look at. Qwen3.6 looks at all of them, so its attention grows with the conversation. The kernels
made for a few chosen positions still gave the right answers, but reading fell from 1,368.7 tokens/s at 20,328 tokens to 305.6 at 129,667.

`q4e_dense.cuh` does it as a product of matrices, 256 positions at a time, and adds up the weights as it goes. On the bench
(`mb_dense.cu`, one card): reading 3.80 times as fast at 40,000 positions; a window of 5 tokens from 1,307.8 to 337.0 us. The results differ
from the old kernel's by rounding only. Under 2,560 positions the old kernel is faster, so the engine changes over by itself.

**A trap.** The first whole test showed no gain at all: 611.8 against 616.5 tokens/s at about 59,800 tokens. The conversation's memory did
not all fit on the cards (134,664 of 204,800 positions), and then the engine keeps it in RAM and uses the old kernels. Leaving 1,200 MiB free
instead of 1,500 made it fit. The engine now writes a line in its log when this happens.

## Conversations kept

The recurrent layers can go on only from a saved state, so a prompt that shares only its start with an earlier one was read again whole:
691,864 of 2,663,539 tokens. Pages of 512 positions shared by prompts with the same start, and states saved every 8,192 positions and where
prompts part (`q4e_pages.hpp`). Simulated over 734 recorded requests, millions of tokens read (`tools/replay/cache_sim.py`):

| Memory a card | Whole starts only | A state every 8,192 | And where prompts part |
|---:|---:|---:|---:|
| 4 GB | 2.772 | 2.733 | 2.614 |
| 8.6 GB (in use) | 2.772 | 2.584 | 2.435 |
| 16 GB | 2.772 | 2.543 | 2.407 |

A further store in host memory is not worth its code: over 3,889 requests, 4.837 million tokens read with 8.6 GB a card against 4.589
million with memory without end. `test_pages.cpp` runs 24,000 random requests against the store without a card.

## Tried and left out

| Idea | Why |
|---|---|
| Recurrence with 4 columns a lane (`mb_gdn.cu`) | 2,302 to 2,143 us, other bits |
| 16-bit activations as two 8-bit planes with `dp4a` | 7,537 to 12,108 us against 6,875 |
| 8 x 8 tiles, 256 threads, 11-bit activations | slower, or the same speed with less precision |
| 16 warps a block in writing windows | 67.0 to 63.9 us for one matrix, nothing for the experts |
| Drafts from other conversations | 131.3 against 132.1 tokens/s (simulated) |
| Drafts drawn with the sampler's number | 70.5 % right against 71.0 % |
| Windows of 16 for long copies | 205 against 250 tokens/s |
| Higher clocks or power limit | already at 1,531 MHz; at most 182 W of the 200 W and 250 W limits |
| Priority for the engine on a busy processor | no clear difference |
| Placing whole experts on cards | no better than cutting them, see above |

Not tried: two conversations at once; cards on PCIe x16; splitting the mixers between the two cards.

## Where the time goes now

Writing, 119 requests, 129.5 s: windows 118.8 s, drafts 8.4 s, everything else 2.3 s. What is left is inside the windows, where the experts
and the dense products are bound by the cards' memory. Reading, by the tokens left to read (4,945 prompts, 5,948 s, mostly f32; benches
included):

| Tokens to read | Prompts | Share of the time | tokens/s |
|---|---:|---:|---:|
| 1 - 64 | 801 | 1.0 % | 158 |
| 65 - 256 | 2,338 | 11.2 % | 505 |
| 257 - 1,024 | 1,092 | 10.2 % | 919 |
| 1,025 - 4,096 | 506 | 11.3 % | 1,293 |
| 4,097 - 16,384 | 106 | 14.1 % | 1,162 |
| more | 102 | 52.2 % | 1,242 |

## Building for the Tesla P100

The engine of 0.1.5 builds for `sm_60` with CUDA 12.6 and gcc 13. `mb_small.cu`, built for `sm_60` and run on a P40, compared the short
writing kernels with the long ones for windows of 1, 2, 3 and 5 tokens: no different value. That says the kernels are right, not how fast a
P100 runs them. The whole engine was not started that way.

## Two mistakes worth knowing

- A bench reported a difference that was not there: `cudaMemset` runs in the null stream, a non-blocking stream does not wait for it, and
  once it cleared the results after the kernel had written them. Wait for the card between the two.
- A new build that did not start kept the server down for 12 minutes: the script that changes engines was run under a time limit that
  killed it before it could go back. It now sees that the engine has ended and goes back by itself.

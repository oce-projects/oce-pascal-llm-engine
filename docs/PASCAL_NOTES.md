# Notes on programming Pascal cards

What the work on this engine taught us about the Tesla P40 (GP102, `sm_61`). Each number was measured on that card unless the line says
otherwise.

## What the card has, and has not

| | Tesla P40 | What it means |
|---|---|---|
| 32-bit floats | fast | the working format |
| 16-bit float arithmetic | 1/64 of the 32-bit speed (GP104, same family) | a format to store in, never to compute in |
| `dp4a`, `dp2a` | present | four products of bytes, or two of 16-bit numbers, in one instruction |
| Memory | 24 GB at 347 GB/s, from its clock | the limit of every large product |
| Clock at work | 1,529-1,531 MHz | already at its highest |
| Power at work | 127 W writing, 161 W reading | the power limit does not hold it back |

The Tesla P100 (`sm_60`) is the other way round: fast 16-bit floats, no `dp4a`.

## Code has a size

About 32 KB of code stay close to a processor. A writing window ran about 111 KB of kernels, one after the other, and read them again from
memory each time. What a kernel loses when eight of them take turns:

| Code of the kernel | Extra time |
|---:|---:|
| 1.6 KB | 0.01 us |
| 2.9 KB | 1.27 us |
| 5.6 KB | 3.32 us |
| 10.9 KB | 6.85 us |

With kernels of 10 to 100 us, launched hundreds of times a window, this is a lot. Long unrolls win in a bench that runs one kernel, and lose
in the engine. **Time a kernel among its neighbours.**

## Shared memory has lanes

A block has 48 KB of shared memory, read in banks. Two threads of a warp that want the same bank wait for each other.

- Storing the even groups before the odd ones took a 16-bit product from 9,141 to 6,875 us.
- With 5 tokens, a product waited for its staged inputs more than for the weights. Two rows a warp read each input once: 66.9 to 55.9 us.
- With 1 to 3 tokens the same trick gains nothing: there the weights are the limit.

## More blocks, fewer registers

Three blocks on a processor instead of two hide more waiting. They also leave fewer registers to each thread, and values spill to memory.
The compiler does not warn: look at the spill count, then time it.

A case of 1 January 2027: one kernel, a matrix by T vectors, limited to 128 registers a thread so that two blocks fit a processor.

| Vectors | All the vectors' values at hand | The weights first, then a vector at a time |
|---:|---:|---:|
| 5 | 21.7 ms a step | 21.2 |
| 6 | 29.8, 56 bytes spilled | **22.9**, none |
| 7 | 37.2, 96 bytes spilled | **26.6**, 16 bytes |

The same products in the same order, so the same bits. `-Xptxas -v` names the spill as "stack size".

A second case of the same day: an expert's matrix by the vectors of up to four chats, MiniCPM5-15B, a step of six different chats (with the profiler on).

| Rows a warp | Sets of rows a block | ms a step |
|---:|---:|---:|
| 4 | 1 | 27.5 |
| 4 | 2 | 26.1 |
| 4 | 4 | 25.4 |
| 2 | 4 | 24.1 |
| 2, three blocks a processor | 4 | **23.8** |
| 2, three blocks a processor | 8 | 23.9 |

A block that goes on to the next set of rows asks for its weights before it sums those at hand, so the wait for the memory is hidden. Fewer rows a warp do more of that.

## Opening four-bit weights

A file in Q4_K gives a weight as `scale x number - lowest value`. Put the half byte inside a floating-point number, at bits 16 to 19 of 2^23: the card then reads it as
`2^16 x (128 + number)`, and **one multiply-add gives the weight itself**, with its scale and its lowest value. No conversion from whole numbers, which is slow on Pascal.

## Fewer exchanges between lanes

Four sums over a warp, each on its own, take 20 shuffles. Halving the lanes and the sums together takes 6, with the same bits. In a recurrent layer of
Qwen3.5-4B that was 4.21 → 2.66 ms for 2,048 tokens.

## The link between two cards

- Card-to-card writes work over PCIe between two P40.
- Many small values: 4-byte slots with a sentinel instead of separate flags halve the bytes. One launch that writes, waits and adds takes
  4.38 us, against 9.10 us for three steps.
- For long reads the cards exchange 16-bit sums, which halves the bytes again. This changes the bits.

## Attention over many keys

A layer of attention with 50,000 keys and a window of 4 tokens went from 6,394.9 to 948.8 us (`engine-common/src/att.cuh`). What did it:

- **Threads in pairs.** One makes the scores, the other adds the values. Neither waits for its own data.
- **Keys in tiles of 32**, so that a warp reads them with one access of 512 bytes.
- **Under about 130 registers a thread**, so that more warps stay ready.
- **At least 16 products for each 16-byte read** of shared memory: a rule of the maxas project for the same family of cards.

It does not win everywhere: while reading 2,048 tokens at once the older kernel took 263.3 ms and this one 310.5. Each stayed where it wins.

## Two kernels that wait for each other

Between two cards, a kernel may turn in circles until the other card has written. **On one card it may not**: the card can leave the second
kernel waiting outside for ever. Put both in one graph and let its edges give the order.

## Waiting for the card

`cudaMemset` runs in the default stream. A kernel in a non-blocking stream does not wait for it. A bench cleared its results after the kernel
had written them, and reported a difference that was not there. Call `cudaDeviceSynchronize` between the two.

## Same bits

Sums of floats depend on their order. To change a kernel and keep every bit:

1. keep the order of the sums, whatever the loops look like;
2. compare all the output, not a sample;
3. repeat, thousands of times: a race shows up once in a while.

In whole numbers the order does not matter, and the sum of a block is exact. The rounding happens once, when the values become whole numbers.

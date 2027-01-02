# Hardware

## The machine where almost everything was measured

| Part | What it is |
|---|---|
| Cards | three Tesla P40 24 GB, PCIe 3.0: two on 8 lanes, one on 16 |
| Processor | Xeon E5-2699 v4, 22 cores |
| RAM | 128 GB |
| Driver, CUDA | 580, 12.6 in a container |

While writing, a card took at most 182 W. Its limit was set to 200 W: raising it to 250 W changed nothing.

## What runs on what

Memory is what the engine took on each card, other programs taken off. It includes the room for conversations.

| You have | You can run | Writing (tok/s) | Memory (GiB) |
|---|---|---:|---:|
| one P40 | Qwen3.6-35B-A3B, 3 and 4 bits | 147.7 | 22.9 |
| one P40 | GPT-OSS 20B | 88.0 | 14.6 |
| one P40 | Qwen3.5-2B, 8 bits, six chats at a time | 244.9 | 8.2 |
| one P40 | Ling-3.0-tiny, 8 bits, six chats at a time | 168.1 | 14.6 |
| one P40 | Qwen3.5-4B, 8 bits, six chats at a time | 141.4 | 15.5 |
| one P40 | FrogNano-4B, 8 bits, six chats at a time | 137.0 | 15.5 |
| one P40 | MiniCPM5-15B, 4 bits, six chats at a time | 102.3 | 15.5 |
| one P40 | Dory 2.0-4B, 2 loops, 8 bits, six chats at a time | 54.4 | 15.2 |
| one P40 | Nanbeige4.3-3B, 8 bits, six chats at a time | 43.0 | 15.8 |
| one P40 | Unlimited-OCR-2, reading pages | [0.44 to 3.3 s a page](OCR.md) | 12.3 |
| two P40 | Qwen3.6-35B-A3B, 8 bits | 225 | 21.5 + 21.5 |
| two P40 | Groot-19B-A3B, 8 bits | 196.4 | 13.2 + 13.2 |
| two P40 | Ornith 1.5 35B, 8 bits | 195.2 | 21.5 + 21.5 |
| two P40 | **Qwen4-35B-A3B, 8 bits** | 168.8 | 21.1 + 21.1, and 22.3 GB of RAM |
| two P40 | Qwen3-Next-80B, Qwen3-Coder-Next, 3 and 4 bits | 149.3, 143.6 | 21.5 + 21.5 |
| two P40 | Qwen3.8-27B, dense, 8 bits | 57.4 | 18.9 + 18.9 |
| three P40 | Qwen3.8-27B, dense, 8 bits | 66.5 | 19.1 + 13.9 + 13.9 |
| three P40 | GPT-OSS 120B | 98.9 | not noted |

Every number with its test: [ALL_RESULTS](ALL_RESULTS.md).

## Quadro P4200, 8 GB, in a laptop

Measured on 1 January 2027 with Qwen3.5-4B in 8 bits on `engine-small`, one chat of 24,576 tokens, in Linux inside Windows (WSL2), driver 573.22, CUDA 12.6. It is the Max-Q version, with less power.
llama.cpp drafts too, with the same draft layer, 3 tokens at a time. Ours is the mean of two runs, llama.cpp's is one. Tokens per second:

| Test | llama.cpp | `engine-small` | Times |
|---|---:|---:|---:|
| Writing Python | 55.3 | 79.4 | 1.44 |
| Writing Italian | 50.9 | 64.8 | 1.27 |
| Editing a file | 62.9 | 96.9 | 1.54 |
| Reading 2,000 tokens | 854.1 | 1,039.5 | 1.22 |
| Reading 10,000 tokens | 647.9 | 904.8 | 1.40 |

- **Same quality**: perplexity 7.7027, llama.cpp 7.7039.
- **With keys in 8 bits** (0.8.0) a conversation of 65,536 tokens fits, pictures included. Read for real: 59,303 tokens in 124.7 s, and both facts hidden in them were found.
- **Screenshots**: 21 of 24 things to click found, 4.92 s each; llama.cpp 20 of 24, 11.13 s.
- **Not tried**: long work without a pause, which heats a laptop, and the other models.

## Other Pascal cards

Every card, with a tick on those tested: **[the list](PASCAL_CARDS.md)**. These are the largest still to test.

**None of these was tried.** The build target comes from NVIDIA's documentation.

| Card | Memory | Build with | What to expect |
|---|---:|---|---|
| Tesla P100 | 16 GB | `ARCH=sm_60` | faster memory, less of it. No `dp4a`: no reading in 8-bit whole numbers. Only `engine-q4e` was built for it |
| Quadro P6000 | 24 GB | `ARCH=sm_61` | the closest to a P40 |
| Quadro P5000 | 16 GB | `ARCH=sm_61` | smaller files only |
| Titan X (Pascal), Titan Xp | 12 GB | `ARCH=sm_61` | two hold what one P40 holds |
| GTX 1080 Ti | 11 GB | `ARCH=sm_61` | the same, a little tighter |

If you own one, [your numbers](../benchmarks/README.md) are worth more than this table.

## Things that matter

- **The cards should reach each other over PCIe.** The engine checks at the start. If they cannot, the sums go through RAM: slower, still right.
- **The driver** must still support Pascal. **CUDA 13 does not**: use 12.x.
- **Other programs on the cards** take memory and time. Close them, or leave room with the engine's "keep" settings.
- **Cooling.** The P40 has no fan of its own: it needs the air of a server case or a fan added to it.

## A fourth P40

Not tested. By what was measured: a dense model would gain, because every card reads its share. A model with experts would not, because the
exchanges already take what the third card gives. Four cards also hold two models of two cards each.

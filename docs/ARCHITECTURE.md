# How the engines work

Three engines for large models, one idea: **all cards work on every layer at the same time**. `engine-q4e` came first and this page describes it. What the two
newer ones do differently is [at the end](#the-other-two-engines). Which one runs your model: [ENGINES](ENGINES.md).

`engine-q4e` is about 22,000 lines of C++ and CUDA, without libraries. One process drives two cards and serves one conversation at a time
(several at once are possible, see below).

```mermaid
flowchart TB
  A[Client] -->|OpenAI or Anthropic API| S[Strata server, Python]
  S -->|lines on a pipe| E[q4e engine]
  E --> C0[Card 0: half of every layer]
  E --> C1[Card 1: half of every layer]
  C0 <-->|sums, card to card| C1
  E --> H[RAM: n-gram embeddings]
```

## The model

Qwen4-35B-A3B has 40 layers. Three of four mix the tokens with a recurrence (gated delta net), one of four with attention. After it, each
layer sends every token to 8 of 256 experts. Four parallel lanes, the hyper-connections, carry the values from layer to layer through two
small mixers.

Qwen3.6-35B-A3B is the same without the lanes, the n-gram part and the chosen positions of the attention: it looks at the whole
conversation. Its engine is built with `-DQ4E_QWEN36`.

## Both cards on every layer

General engines give each card some of the layers, so one card waits while the other works. Here each card holds half of each part:

| Part | On each card |
|---|---|
| Recurrence | half of the value heads, half of the key heads |
| Attention | half of the query heads, one of the two key-value heads |
| Experts | half of the rows of **every** expert |
| Output | half of the vocabulary |
| Mixers, router, n-gram part | the whole, on both |

The mixer's output and the experts' output are then two partial sums. The cards exchange them directly over PCIe, twice a layer, and both add
them in the same order. The two cards hold the same bits after every layer.

Splitting every expert was compared with placing whole experts on cards, on recorded real work: nothing simpler is better
([EXPERIMENTS](EXPERIMENTS.md#three-cards)).

## Writing: windows

A window computes the next token and checks up to 4 drafts at once.

1. The draft layer of the model, or a look-up in the text so far, proposes tokens.
2. The window runs them through the 40 layers together. The weights are read from memory once for all of them: this is the gain.
3. Drafts are kept up to the first wrong one. The text is the same as without drafts.
4. The draft layer runs right behind the window, on the cards, so the next drafts are ready.

Each window size has its own kernels, prepared as a CUDA graph. A draft is proposed only when its measured chance pays for its row.

## Reading: chunks

A prompt goes through in chunks of 6,144 tokens, each in two halves: while one half waits for the exchange, the other works. Three kinds of
arithmetic for the big products, with the same Q8_0 weights:

| `Q4E_PF_INT` | Activations | Speed, 22,549 tokens | Same answers as f32 |
|---|---|---:|---|
| `0` | 32-bit floats | 1,149 tok/s | - |
| `16` | 16-bit whole numbers | 1,870 tok/s | no, very close |
| `8` | 8-bit whole numbers | 2,489 tok/s | no, close |

## Memory of conversations

The recurrent layers cannot go back: their state after 10,000 tokens does not contain the state after 9,000. So the engine keeps:

- **Pages** of 512 positions of keys and values. Prompts with the same start share them.
- **Marks**: copies of the recurrent state (33 MB a card) every 8,192 positions, before a prompt's last token, and where an earlier prompt
  left the conversation.

A new prompt starts from the last mark before the point where it differs. With 8 GB a card, forty recorded requests of a coding agent read
about 194,000 tokens of 1,565,290.

## Same bits, and when not

Every change of speed is judged by one question: does it give the same bits? Same-bit changes need only a speed test. The others, such as
reading in whole numbers, need a quality test and a decision. [ALL_RESULTS](ALL_RESULTS.md#every-optimization) says which is which.

## Source files

| File in `engine-q4e/src/` | What it holds |
|---|---|
| `q4e.cu` | loading, memory, window graphs, the round of drafts |
| `q4e_win.cuh`, `q4e_small.cuh` | kernels of the writing windows; the short ones are in the second |
| `q4e_pf.cuh`, `q4e_pf_read.cuh` | kernels and steps of prompt reading |
| `q4e_pf8.cuh` | reading with 8-bit and 16-bit whole numbers |
| `q4e_dense.cuh` | attention over the whole context, for Qwen3.6 |
| `q4e_pages.hpp` | the kept conversations; no CUDA inside, tested without a card |
| `q4e_serve.cpp` | the conversation with the server, sampling, draft policies |
| `q4e_top.cuh` | the 64 best tokens, found on the card |
| `gguf_min.cpp` | the reader of GGUF files |

`engine-q35/serve_qwen4.py` teaches Strata's server the chat template and the tool calls of the model.

## Several conversations

`--batch 4` lets up to four conversations share a window. It comes from the base engine, was not measured here with 8-bit weights, and the
short kernels were written for one conversation. The configurations use `--batch 1`.

## One card

Both halves of the engine can live on one card. As two programs they waited for each other for ever: a kernel that turns in circles until
another has written works only if the card runs both, and nothing promises that. Now a window is **one graph** with both halves in it, and the
graph's edges say what comes first.

## The other two engines

| | `engine-q4e` | `engine-oss` | `engine-dense` |
|---|---|---|---|
| Models | Qwen4, Qwen3.6, Qwen3-Next and their like | GPT-OSS 20B, 120B | Qwen3.8-27B |
| Source | `engine-q4e/src/` | `engine-oss/src/`, `engine-common/src/` | `engine-dense/src/`, `engine-common/src/` |
| Cards | 1 or 2, equal halves | 1 to 3, shares by free memory | 2 or 3, shares by groups of heads |
| What is shared out | heads, rows of every expert, output words | the same | heads, rows of the dense part, output words |
| Layers | recurrence, attention | attention over 128 positions, attention over all | recurrence, attention |
| Drafts | draft layer, copies | DFlash model, copies | draft layer, copies |
| Reading | whole numbers, 8 or 16 bits | whole numbers, 8 bits | whole numbers, 8 bits |
| Server | Strata's | its own | Strata's |

**Kept from q4e.** The reader of GGUF files and the serving side are the same files, so all three speak the same language to a server.

**One for small models.** `engine-small` turns the idea round: one card, one small model, up to 8 conversations. A step gives a token, or more with drafts, to every chat and reads the
shared weights once. The chats share their keys in pages and their recurrent states are kept in the computer's memory: [engine-small](SMALL_ENGINE.md).

**And one for pages.** `engine-ocr` shares no file with these three. It works on one card, reads pictures, and moves many pages at a time instead of one conversation:
[how it works](OCR.md#how-it-works).

**Shared kernels**, in `engine-common/src/`:

| File | What it holds |
|---|---|
| `att.cuh` | attention over any number of keys, for one token or a window |
| `prod.cuh` | the product of a big 8-bit matrix with one or more tokens |
| `dflash.cuh`, `dflash_host.hpp` | the DFlash draft model: it writes several drafts in one pass |

**Memory of GPT-OSS.** Half of its layers look at 128 positions only. They keep the last 8,192 in a ring, and that is what makes room for
131,072 positions beside the 120B.

**How many drafts.** `engine-dense` measures how long a window of each size takes and how often each draft holds. It adds a draft when the
words it should bring are worth more than its time. No threshold to choose.

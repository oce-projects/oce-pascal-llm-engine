# Bringing a new model here

General engines run any model, and give each card some of its layers. These engines are fast because they do the opposite: they look at one
model and ask what the cards can do **at the same time**. This page is the list of questions we ask, and what the answers were so far.

## First, measure

1. Run the model with llama.cpp on the same cards: `tools/bench_speed.py`. Without a "before" there is no result.
2. Read the header of the file: width, layers, heads and their groups, experts, how many a token picks, recurrent layers, draft layer.
3. Write down how many bytes a token reads. A P40 reads 347 GB/s at most. That is the ceiling without drafts.

## The questions

| Question | If yes | Example |
|---|---|---|
| Does a token read **all** the weights? | dense: every card more helps, and so does every draft | Qwen3.8-27B: 19.9 tok/s on two cards, 26.0 on three, without drafts |
| Does it pick a few **experts**? | cut every expert by rows, not by whole experts | Qwen4: each card has half of all 256 |
| In how many **groups** do the attention heads come? | a group is the smallest piece a card can take | GPT-OSS: 8 groups on 3 cards. Qwen3.8: 4, so one card has 2 |
| Are there **recurrent** layers? | their heads can be cut too, but they cannot go back | marks of their state are kept along the conversation |
| Does attention look at **everything**? | long texts are slow: this kernel counts most | GPT-OSS 20B at 52,000 tokens: 31.3 to 61.8 tok/s |
| Does a layer look at a few positions only? | keep only those: room for longer conversations | GPT-OSS keeps 8,192 positions in half of its layers |
| Is there a **draft layer** in the file? | use it | Qwen3.8: 19.8 to 56.8 tok/s |
| If not, is a **draft model** published? | DFlash has some | GPT-OSS 20B: 86.2 to 113.4 tok/s |
| How many **different** experts does a window of 4 tokens want? | many of few: drafts pay less | GPT-OSS 20B: 9.1 of the 16 picks are different |
| Do the weights fit at 8 bits? | if not, 3 and 4 bits for the experts, 8 for the rest | Qwen3-Next: 39.3 GB on two cards |

## What an exchange costs

Two partial sums a layer must cross PCIe. They weigh little beside a dense model's weights and a lot beside a model with experts:

- Qwen4 on three cards: the exchanges take what the third card gives, 1.07 times.
- GPT-OSS 120B while reading: 47 MB a card, twice a layer. In 16 bits instead of 32 the reading went from 900 to 1,365 tokens a second.

## The steps

1. **The same shape as one of ours?** Then it is a configuration (Ornith), a constant (Groot) or a build (Qwen3-Next). Start there.
2. **The loader.** Tensor names, joined or split matrices, order of the heads. Read every constant from the file: Qwen3-Coder-Next gave wrong
   answers until the base of its positions came from the file and not from the code.
3. **One token at a time, one kernel at a time**, each against a reference in double precision.
4. **The first words against llama.cpp's**, at temperature 0, on short and long texts. Differences are fine only where the two best words
   were nearly equal.
5. **Windows**: 1, 4 and 8 tokens at once must give the same words as one at a time.
6. **Reading in chunks**, compared with step 4.
7. **The cards**: one, two, three must agree.
8. **Drafts** last. With them and without, the words are the same: if not, something is broken.
9. **The server**: tools, JSON schemas, a conversation of five turns.
10. **Speed and quality**: `tools/bench_speed.py`, the 270 questions. A line in [GAINS](GAINS.md), one in [ALL_RESULTS](ALL_RESULTS.md).

## Mistakes we made

- **Two kernels that wait for each other on one card.** One turned in circles until the other had written. The card does not promise to run
  both, and some answers stopped for ever. A graph now decides the order.
- **A sum written over before the other card had read it.** Two places and two flags, used in turn.
- **Two tests on one card at once.** The times were worthless. One test at a time, in a queue.
- **A threshold chosen by eye** for the drafts. Counting what a draft costs and what it brings needs no threshold. On one test it gained
  little: 50.2 to 50.8 tokens a second.

Kernels for Pascal: [PASCAL_NOTES](PASCAL_NOTES.md). What is next: [ROADMAP](ROADMAP.md).

# Benchmarks from the community

The goal is the whole Pascal series, each card as fast as it can go. So far <!-- CARDS -->2 of 57<!-- /CARDS --> cards are tested, on a server with Tesla P40 and a laptop with a
Quadro P4200. **We need your numbers for all the others**: [the list of every card](../docs/PASCAL_CARDS.md). A failure is a useful report too.

**A machine with four Tesla P40 would help most.** 96 GB hold models that three cards do not, at better precision, or two conversations at
the same time, each on its own pair of cards. For one conversation with a small model we expect little: from the bench of
[three cards](../docs/EXPERIMENTS.md#three-cards) we calculate about 1.1 to 1.3 times the speed of two, because every card added also adds
exchanges between the cards. It is a calculation, nobody has measured it.

Full reports, sent by their authors and not repeated by us:

<!-- table: tools/community_table.py -->

| Who | Cards | Model | Writing Python, tok/s | Reading a long prompt, tok/s | Report |
|---|---|---|---:|---:|---|
| Martinedo | 2 x Tesla P40 | Qwen4-35B-A3B UD-Q4_K_XL | 125.2 | 2,347.5 | [2027-01-02](community/2027-01-02-martinedo-qwen4-35b-a3b-ud-q4-k-xl.json) |

<!-- end of table -->

## Numbers written in the issues

Sent by their authors in their own words, not checked by us. All with Qwen4-35B-A3B and `engine-q4e` 0.5.1, or that version with [#2](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2). The last row names neither its file nor its version.

| Who | Cards | File | What | Tokens/s |
|---|---|---|---|---:|
| [Martinedo](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2) | 2 x Tesla P40 | UD-Q4_K_XL | reading 64,000 tokens, `Q4E_PF_INT=0` | 1,139 |
| [Martinedo](https://github.com/oce-projects/oce-pascal-llm-engine/pull/2) | 2 x Tesla P40 | UD-Q4_K_XL | reading 64,000 tokens, `Q4E_PF_INT=8` with #2 | 2,340 |
| [Riposte82](https://github.com/oce-projects/oce-pascal-llm-engine/issues/1#issuecomment-8196909672) | 1 x Tesla P40, 125 W | UD-Q3_K_XL | reading 8,000 tokens, `Q4E_PF_INT=0` | 158.7 |
| [Riposte82](https://github.com/oce-projects/oce-pascal-llm-engine/issues/1#issuecomment-8196909672) | 1 x Tesla P40, 125 W | UD-Q3_K_XL | reading 8,000 tokens, `Q4E_PF_INT=8` | 474.7 |
| [Riposte82](https://github.com/oce-projects/oce-pascal-llm-engine/issues/1) | 1 x Tesla P40 | not named | writing | 73.7 |

Riposte82 also measured Strata on the same card, with another file (UD-IQ4_XS): it reads 8,000 tokens at 644.5 tokens/s and writes at 36.3.

## Send yours

**The quick way**: [a comment in this issue](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3) with your cards, the model file and the tokens per second. A few lines are enough.

**The complete way**, a report with every test:

1. Start the engine ([docs/SETUP.md](../docs/SETUP.md)).
2. Run the measurement. It takes 5 to 15 minutes:

   ```bash
   python3 tools/share_benchmark.py http://127.0.0.1:8080 --name "Your name" --model "Qwen4-35B-A3B Q8_0" --config my-config.json
   ```

3. Read the file it writes in `benchmarks/community/`.
4. Attach it to [the same issue](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3), or open a pull request with it.

The tool sends nothing by itself. The file holds the cards, the settings without folders, host names and addresses, the speeds, and the name you choose. It never
holds the text of a prompt or an answer.

## Share which experts were used (optional)

Off unless you ask for it. Start the engine with `Q4E_SELDUMP=picks.bin`, use it, then add `--experts picks.bin`. The report gets one total
for each expert of each layer.

**What it is good for.** On two equal cards nothing changes: half of every expert is on each card, so the work is even whatever is picked.
The totals matter in two other cases: three or more cards, where whole experts could be placed, and models that do not fit, where the
experts used most should stay on the cards.

**What it reveals.** No text and no order. The totals still hint at the kind of use, such as code or a language. Record a session you are
happy to share.

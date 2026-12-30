# Models that read documents

What was tried on the Tesla P40, where the time goes, and how to make it shorter. **None of this is in the engines yet**: the numbers come from the official
code and from a prototype in PyTorch. Measured on 30 December 2026 on one P40 (24 GB) of a machine that was also doing other work.

**In one line:** Unlimited-OCR-2 goes from about 100 seconds a page to **1.45** when 144 synthetic pages are read at the same time.
A real catalogue is harder: 7.7 seconds a page, and 4 pages of 52 went wrong.

## Unlimited-OCR-2 on one P40

Pages: synthetic A4 at 200 dpi, seen as one picture of 1024 x 1024 ("base" mode). One page means 660 to 1,030 tokens to write.

| How | Pages at the same time | Seconds a page | Tokens a second |
|---|---:|---:|---:|
| Unlimited-OCR (first version), official code | 1 | 55.1 | 14.1 |
| MiniCPM-V 4.5, Ollama | 1 | 36.2 (mean of 4) | 40.5 |
| Unlimited-OCR-2, official code | 1 | 102.0 (mean of 4) | 6.9 |
| Unlimited-OCR-2, prototype | 1 | 55.7 | 13.3 |
| Unlimited-OCR-2, prototype | 24 | 2.83 | 303 |
| Unlimited-OCR-2, prototype | 144 | 1.77 | 683 |
| The same, picture encoders in 32 bits | 144 | **1.45** | **743** |

The rows with 1 and 24 pages use the four test pages, repeated; the last one 144 pages all different (Italian text, tables, half of them spoiled like bad
scans). The seconds include the picture encoder.

**The same words as the official code:** on the four test pages (text, table, invoice, and the invoice spoiled like a scan) the prototype writes the same
text. Some corners of the boxes around it move by a point.

**Errors on the 144 pages:** 142 have every number right; 1,686 rows of tables out of 1,689 are exact; 2 numbers are not on the page. They are clean,
printed, synthetic pages: photographs, handwriting and real scans were not tried.

## A real catalogue

A parts catalogue of 52 pages, nearly all tables, checked against the digital text of its PDF. Pages printed sideways were turned first.

| | Result |
|---|---:|
| Seconds a page | 7.7 |
| Tokens a page | 1,623 |
| Part numbers right, 48 pages | 98.7 % (1,645 of 1,667) |
| Pages that failed | 4 |

- **Two or three pages held up all the others.** They wrote until the limit of 4,096 tokens: only 39.6 % of the places in the batch were in use.
- **Why the 4 failed:** a line of vertical text left in the margin, very small tables, empty rows repeated without end. The official code makes up text on
  such a page too, in "base" mode. In its detailed mode (12 more tiles) the page tried had 95 part numbers of 95 right.
- **Sideways tables** give nothing until the page is turned: 0 part numbers of 90 before, 88 after, with 8 that are not on the page.

## Where the time went

- **Writing, not looking.** The first version spends 1 second on the picture and 51 on the text.
- **The card was idle.** 18.4% busy on average with the first version. The official code calls the 64 experts of a layer one by one from Python and waits
  for the card at every layer.
- **The number format is not the reason.** Pascal has no 16-bit "bfloat" of its own, yet plain 16-bit gave the same speed, and broke the text.
- **Version 2 hides, it does not skip.** Its attention picks 12 blocks of 32 tokens, but the official Python code computes all of them and masks the rest. For
  a page alone every block of the picture is kept: 9 blocks and the last 128 tokens, always 416 keys.
- **Version 2 does not start on Pascal as it is.** Its Triton kernel cannot be compiled for these cards; the masked path has to be chosen.

**A step of the prototype, 144 pages, 150 ms:**

| Part | ms | Share |
|---|---:|---:|
| Experts | 62.0 | 41.2 % |
| Attention | 30.0 | 19.9 % |
| Choice of the blocks | 29.0 | 19.3 % |
| Output words | 13.2 | 8.7 % |
| Shared experts | 12.5 | 8.3 % |
| Python | 3.8 | 2.5 % |

## What the prototype does

1. The experts of a layer are one tensor, computed in one call.
2. A token reads its 416 keys from a small fixed memory.
3. Many pages advance together. A step reads almost all the experts whatever the number of pages, so 24 pages cost as much as one.

## What is left to gain

Reading the weights allows about 300 tokens a second for one page with 16-bit weights and about 570 with 8-bit ones: **computed, not measured**. The rest are ideas:

- **Kernels for the experts.** The prototype pads every expert to the busiest one: 41 % of the rows it computes are real. Doing them one by one from Python is
  slower still (65.5 ms a step against 46.5), so this needs kernels of its own.
- **8-bit weights.** Half the bytes to read. The words have to be compared again.
- **Pages that enter when others end.** With the 144 pages 73 % of the places are in use, with the real catalogue 39.6 %.
- **Launching less.** The part that chooses the blocks takes 26 to 29 ms a step with 1 page or 144: it is the price of many small launches.
- **A guard against loops**, and the detailed mode for the pages that need it.
- **The encoder.** The start (picture and prompt) takes 0.43 s of the 1.45. The large encoder does one page in 232 ms with 32-bit floats, 357 with bfloat16 and
  1,240 with 16-bit floats; more pages in one call do not help.
- **Guessing with the text layer.** A PDF made by a program already holds its words: they can be used as a draft that the model only confirms.
- **Three cards.** The model fits on one, so each card can take its own pages.

## Pictures for Qwen4

The encoder of Strata 0.2.9, built with CUDA for Pascal, on one P40:

| Picture | Tokens | On the P40 | On the CPU (8 threads) |
|---|---:|---:|---:|
| A4 page | 988 | 1.33 s | 36.3 s |
| Screen of 1920 x 1080 | 2,040 | 4.1 s | not measured |
| A4 page, finer | 2,520 | 6.3 s | not measured |
| A4 page, finest | 3,796 | 13.0 s | not measured |

It takes 1.2 GB of the card at 1,024 tokens. The engine has not been started with pictures yet.

## Every model tried for this work

| Model | When | What came out |
|---|---|---|
| **Unlimited-OCR-2** (3B) | Dec 2026 | the one to make fast |
| Unlimited-OCR (3B) | Jun - Dec 2026 | exact words, good tables; 40 to 92 s a page in real use |
| MiniCPM-V 4.5 (8B) | Apr - Dec 2026 | 40 tok/s; reads Italian. On the spoiled invoice 11 rows of 14 right; Unlimited-OCR-2 14 of 14 |
| Mistral Small 3.2 (24B) | Nov 2026 | in use to look at screenshots |
| DeepSeek-OCR (3B) | Apr 2026 | 21% of the Italian pages failed |
| GLM-OCR (0.9B) | Apr - May 2026 | 130 tok/s; 2 of 3 Italian documents unusable |
| Nanonets-OCR-s (3B) | Apr 2026 | Italian unusable |
| Gemma 4 (four sizes) | May 2026 | no answer to pictures with Ollama |
| Qwen3.6-35B | Oct 2026 | screenshots: 5 defects of 8 found, 28 made up |

**Named, never run here:** PaddleOCR-VL, dots.ocr, olmOCR-2, Chandra 2, Surya, MinerU, Nougat, GOT-OCR2, Florence-2, Qwen2.5-VL, MiniCPM-OCR 1.0, MiniCPM-V 4.7.

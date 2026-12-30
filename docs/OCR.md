# Reading documents

`engine-ocr` reads pages with **Unlimited-OCR-2** on **one** Tesla P40: a picture or a PDF goes in, text comes out, tables as HTML. It replaces the model's
official program, which on this card takes 102 seconds a page. Measured on 30 December 2026 on one machine, one run each.

| 144 clean pages, read together | Seconds a page | Pages with every number right | Rows of tables right | Numbers made up |
|---|---:|---:|---:|---:|
| official code, one page at a time (4 pages) | 102.0 | - | - | - |
| prototype in PyTorch, base mode | 1.45 | 142 | 1,686 of 1,689 | 2 |
| `engine-ocr`, base mode | **0.44** | 140 | 1,684 of 1,689 | 5 |
| `engine-ocr`, detailed mode | 0.93 | **144** | **1,689 of 1,689** | **0** |
| the same behind its server, 64 pages at a time | 0.98 | **144** | **1,689 of 1,689** | **0** |

They are synthetic A4 pages in Italian: text, tables and invoices, half of them spoiled like a bad scan. Real documents are harder, and come next.

## How long for a long document

A PDF of 2,200 pages, one card. **Computed** from the seconds a page measured here: a document that long was not read.

| Kind of page | Official code | `engine-ocr`, detailed | Times as fast |
|---|---:|---:|---:|
| clean pages | 62 h | **36 min** | 104 |
| a parts catalogue, full of tables | about 149 h | **1 h 21 min** | about 110 |
| a manual with two pages a sheet | about 170 h | **1 h 44 min** | about 98 |

The official code was timed on 4 clean pages only. Its two other rows are an estimate: the tokens of those pages at the 6.9 tokens a second it wrote there.

## Real documents

Two manuals, sent as PDFs and checked against the digital text inside them. They are not in this repository.

| Parts catalogue, 52 pages of tables | Base | Detailed |
|---|---:|---:|
| Seconds a page | 1.10 | 2.20 |
| Part numbers right (first column, 1,234) | 98.7 % | **100 %** |
| All codes right (2,459) | 73.8 % | **95.5 %** |
| Codes made up | 125 | 28 |
| Pages stopped because they went round in circles | 2 | 0 |

| Technical manual, 121 sheets of two pages | Base | Detailed | Detailed, `cut` |
|---|---:|---:|---:|
| Seconds a sheet | 1.57 | 2.84 | 3.31 |
| Numbers right (37,481) | 85.1 % | 85.5 % | **89.9 %** |
| Numbers made up | 5,087 | **3,021** | 3,501 |
| Sheets stopped before the end | 11 | 14 | **8** |

- **Use the detailed mode**, the default. The base mode is for clean print of normal size.
- **The second manual is the honest warning.** Its tables have merged cells and more than 300 numbers a sheet. In detailed mode one number in seven is missing or wrong.
- **Two readings of the same page differ.** Drawn larger or smaller, or with 9 tiles instead of 16, the same manual gave 82.7 to 86.5 %.
- Handwriting, photographs and real scans were not tried.

**Against Qwen4**, which can look at pictures too, on the same 12 pages of the catalogue:

| | Seconds a page | Part numbers right (229) | Codes right (1,089) | Codes made up |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, two cards, one page at a time | 22.8 | 229 | **1,023** | **0** |
| `engine-ocr` detailed, one card, 52 pages together | **2.2** | 229 | 979 | 27 |

Qwen4 is ten times slower and more careful: a good second reader for the few pages that matter.

## Start it

```bash
bash engine-ocr/build.sh
python3 -m venv ocr-env && ocr-env/bin/pip install numpy pillow tokenizers pypdfium2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ocr-env/bin/python engine-ocr/serve/ocr_server.py --engine engine-ocr/build/ocr --model /models/Unlimited-OCR-2 --port 8090
```

The model is the folder of the official weights (`.safetensors` and `tokenizer.json`). It is ready in 3 to 30 seconds and takes 12.3 GiB with 64 pages at a time. No PyTorch.
The server listens on this machine only: `--host` changes that, and `--key` asks for a key. A request may hold 256 MB, a PDF of about 190 MB: `--most-mb` for more.

```bash
python3 - <<'PY'
import base64, json, urllib.request
body = {"document": base64.b64encode(open("manual.pdf", "rb").read()).decode()}
r = urllib.request.Request("http://127.0.0.1:8090/v1/ocr", json.dumps(body).encode(), {"Content-Type": "application/json"})
for p in json.load(urllib.request.urlopen(r))["pages"]:
    print("== page", p["page"], p["ended"], "to check:", p["unsure"])
    print(p["text"])
PY
```

| In the request | What it does |
|---|---|
| `document`, or `images` | one PDF or picture, or a list: base64 or a `data:` URI. The server fetches nothing by itself |
| `pages` | which pages of a PDF, from 0 |
| `mode` | `detail` (default) or `base` |
| `turn` | `false`: do not try a page the other ways round |
| `cut` | `true`: read apart the two halves of a sheet with two pages. More numbers right, but a table that runs across both loses its rows |

| In the answer, for each page | What it is |
|---|---|
| `text` | Markdown; tables as HTML |
| `blocks` | title, text, table, picture, footer..., each with its box, from 0 to 1 of the page |
| `ended` | `stop`: finished. `loop` or `length`: stopped, **the page is not complete** |
| `unsure` | codes and numbers the engine doubts |
| `numbers_not_in_pdf`, `numbers_not_read` | only for a PDF with a text of its own: the differences |

**`unsure` is worth reading, and is not enough.** On the catalogue it marked 58 numbers of 9,084, and 40 of them were wrong; the wrong ones were 76 in all.

The text of the PDF is what a reader sees: words that a clipping path hides, as in a sheet cut from a larger one, do not count.

`POST /v1/chat/completions` works too, with `image_url` parts, for programs that speak OpenAI's language. The words of the message are not used: the model does one thing.

**Sideways pages.** A PDF with text of its own is turned by that text. A picture is tried the other ways when its first 500 tokens are doubtful: 116 pictures of
120 came out upright; the 4 wrong ones are one cover with a drawing. A page alone takes 6.6 to 14.9 seconds upright and 19.6 to 29.2 turned.

## How it works

```mermaid
flowchart LR
  A[Page] --> B[Whole view]
  A --> C[Up to 16 tiles]
  B --> D[Eyes: two encoders]
  C --> D
  D --> E[Prompt]
  E --> F[All pages write together]
  F --> G[Text]
  G -. a place is free .-> E
```

- **Many pages at a time.** Every step writes one token of every page. A step reads nearly all the experts whatever the number of pages.
- **Pages enter when others end.** The slowest page no longer holds up the others.
- **A page keeps little.** The text model looks at 384 tokens of the picture and at the last 128 it wrote, never more. So a long page costs no more than a short one.
- **Whole numbers.** The experts and the eyes have weights of 8 bits and vectors of 16. The errors did not rise: see below.
- **A guard against circles.** A page is stopped and cut back when its last 256 tokens are 16 different ones or fewer, its last 1,024 are 35 or fewer, or it has written more than 1,000 tokens
  again, all the same. Chosen on 1,101 readings: none of the 1,024 that ended by themselves shows any of these signs.

| File in `engine-ocr/src/` | What it holds |
|---|---|
| `ocr.cu` | loading, pages in and out, the step, the standard-input service |
| `ocr_see.cuh` | the eyes: SAM ViT-B, then CLIP-L |
| `ocr_dense8.cuh` | a matrix of 8 bits by thousands of vectors |
| `ocr_moe8.cuh`, `ocr_moe.cuh` | the experts, with weights of 8 and of 16 bits |
| `ocr_kern.cuh`, `ocr_prod.cuh` | attention, choice of the picture's blocks, output words, prompt |

`engine-ocr/serve/ocr_server.py` cuts the pages, talks to the engine and answers over HTTP. Its tests need no card: `python3 engine-ocr/serve/test_ocr_server.py`.

## Where the time goes

A step that writes one token for each of 144 pages, milliseconds:

| Part | Prototype | 16-bit weights | 8-bit weights |
|---|---:|---:|---:|
| Experts | 62.0 | 24.8 | **16.3** |
| Attention, with the choice of the blocks | 59.0 | 13.2 | 13.2 |
| Output words | 13.2 | 6.9 | 6.8 |
| Shared experts and dense layer | 12.5 | 5.4 | 5.4 |

The eyes, one whole view, milliseconds:

| Part | Official code | 32-bit floats | 8-bit weights |
|---|---:|---:|---:|
| Feed-forward layers | | 75.5 | **47.5** |
| Queries, keys, values and output | | 41.0 | **27.3** |
| Attention of the 4 layers that see the whole page | | 35.4 | 35.4 |
| Attention of the other layers | | 11.8 | 11.8 |
| All the rest | | 12.1 | 11.7 |
| **All** | **268** | **176** | **134** |

A detailed page of the catalogue has 13 views: 0.66 seconds of eyes in 2.20.

**One page alone** takes 5.8 seconds in base mode (122 tokens a second): the engine is made for many.

## Do 8 bits cost words?

No, in these tests. The experts, the same pages with the eyes in 8 bits:

| | 16-bit weights | 8-bit weights |
|---|---:|---:|
| 144 clean pages, base: rows right of 1,689 | 1,684 | 1,684 |
| Catalogue, detailed: numbers right of 9,163 | 9,007 | 9,008 |
| Manual, detailed: numbers right of 37,481 | 31,737 | 32,033 |
| Manual, detailed: numbers made up | 4,470 | 3,065 |

The eyes, distance of what they see from the official code in 32-bit floats, on whole views:

| | Distance |
|---|---:|
| the official code in its own 16-bit format | 1.6 to 3.4 % |
| this engine, 32-bit floats | 0.8 % |
| **this engine, 8-bit weights, 16-bit vectors** | **2.7 %** |
| 8-bit weights and 8-bit vectors, simulated | 5.0 to 7.0 % |

So the default moves the picture no more than the model's own format does. A scale for a whole row was not enough: a row has 32 in the experts, and one every
128 columns in the eyes.

## Tried and left out

| Idea | What came out |
|---|---|
| A page that repeats is given another word, instead of being stopped | 277 numbers more right, 1,640 more made up |
| Read in base mode, then again in detail only the doubtful pages | the doubt of a page says little about its errors (rank correlation 0.17 to 0.28); on hard documents two readings cost more than one in detail |
| At most 9 tiles on square sheets, instead of 16 | from the same PDF, 82.7 % of the numbers instead of 85.5 % |
| Cutting every double page in two | more numbers right, but the rows of a table across both pages come apart: a switch |
| Eyes with vectors of 8 bits | twice the distance |

## What is left to gain

- **Attention**, 13.2 ms of a step; 8.5 of them read keys and values in 16 bits.
- **Output words** and shared experts still use 32-bit weights.
- **A second reader.** Qwen4 could read again only the pages marked `loop`, `length` or `unsure`.
- **Three cards.** The model fits on one, so each card can take its own pages. Not tried.
- **Unlimited-OCR**, the first version, has the same shape. Not tried.

## Pictures for Qwen4

Since 30 December 2026 Qwen4 looks at pictures in daily use on the machine of these tests, with `engine-q4e` 0.1.5 (`--vision`) and the picture encoder of Strata 0.2.9 built with
CUDA for Pascal. The encoder shares the second card.

| | |
|---|---:|
| Memory of the encoder | 1,238 MiB at 1,024 tokens a picture, 1,422 at 2,560 (in use), 1,664 at 4,096 |
| An A4 page, question to answer | 10.3 to 14.5 s |
| The four test pages (text, table, invoice, spoiled invoice) | every number right, every row right |
| Writing speed without pictures | not changed: 173 to 177 tokens/s before, 175 to 176 after |

The encoder alone, on a free card:

| Picture | Tokens | On the P40 | On the CPU (8 threads) |
|---|---:|---:|---:|
| A4 page | 988 | 1.33 s | 36.3 s |
| Screen of 1920 x 1080 | 2,040 | 4.1 s | not measured |
| A4 page, finer | 2,520 | 6.3 s | not measured |
| A4 page, finest | 3,796 | 13.0 s | not measured |

## Every model tried for this work

| Model | When | What came out |
|---|---|---|
| **Unlimited-OCR-2** (3B) | Dec 2026 | the one `engine-ocr` runs |
| Qwen4-35B-A3B, with its picture encoder | Dec 2026 | 22.8 s a page of the catalogue, no code made up |
| Unlimited-OCR (3B) | Jun - Dec 2026 | exact words, good tables; 40 to 92 s a page in real use |
| MiniCPM-V 4.5 (8B) | Apr - Dec 2026 | 40 tok/s; reads Italian. On the spoiled invoice 11 rows of 14 right; Unlimited-OCR-2 14 of 14 |
| Mistral Small 3.2 (24B) | Nov 2026 | in use to look at screenshots |
| DeepSeek-OCR (3B) | Apr 2026 | 21% of the Italian pages failed |
| GLM-OCR (0.9B) | Apr - May 2026 | 130 tok/s; 2 of 3 Italian documents unusable |
| Nanonets-OCR-s (3B) | Apr 2026 | Italian unusable |
| Gemma 4 (four sizes) | May 2026 | no answer to pictures with Ollama |
| Qwen3.6-35B | Oct 2026 | screenshots: 5 defects of 8 found, 28 made up |

**Named, never run here:** PaddleOCR-VL, dots.ocr, olmOCR-2, Chandra 2, Surya, MinerU, Nougat, GOT-OCR2, Florence-2, Qwen2.5-VL, MiniCPM-OCR 1.0, MiniCPM-V 4.7.

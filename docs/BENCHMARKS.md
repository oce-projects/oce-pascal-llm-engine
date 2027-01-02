# How to repeat the measurements

| To measure | Tool | Needs |
|---|---|---|
| speeds seen by a client | `tools/bench_speed.py` | a running server |
| real work, in its order | `tools/replay/replay_requests.py` | a server just started, your own recorded requests |
| the time of a window by its size | `tools/window_times.py` | the file of `Q4E_DRAFTLOG` |
| what keeping conversations saves | `tools/replay/cache_sim.py`, `request_study.py` | recorded requests, no card |
| how experts could be placed | `tools/expert_routes/routes_place.py` | the file of `Q4E_SELDUMP`, no card |
| the same answers as before | `tools/known_answers.py` | a running server |
| which Pascal cards are tested | `tools/pascal_cards.py` | nothing: it writes [the list](PASCAL_CARDS.md) |
| small models as helpers, one table | `tools/small_models.py` | the results of the tests, no card. The questions of those tests are about private files and are not here |
| reading pages | `engine-ocr/build/ocr MODEL pages.bin out.bin prof=1` | a free card; prints seconds a page and the time of each part |
| a single kernel | `engine-q4e/bench/mb_*.cu`, `engine-oss/bench/`, `engine-dense/bench/` | a free card |
| a table and charts of all runs | `tools/all_results.py`, `tools/gains.py` | the results of `bench_speed.py`, no card |

## Speeds

```bash
python3 tools/bench_speed.py http://HOST:PORT out.json
```

The same requests work with any OpenAI-compatible server, llama.cpp included. The long prompts are made of this repository's sources. They
change with the version, so compare two engines from the same checkout.

## Real work

```bash
python3 tools/replay/replay_requests.py requests.ndjson.gz engine.log http://HOST:PORT --first 200 --count 40 --limit 800
```

`requests.ndjson.gz` has one JSON a line: `{"event": "request", "body": {...}}`, with the body of a chat request. Ours are private and are not
in this repository. Start the engine anew before each run, because kept conversations change the result.

## A kernel

Each bench names its build command in its first lines. Most compare the new kernel with the one it replaces, value by value:

| Bench | Question |
|---|---|
| `mb_q8x.cu` | are the 8-bit experts right against double precision? |
| `mb_small.cu` | do the short kernels give the same bits as the long ones? |
| `mb_warps.cu` | one or two rows a warp? |
| `mb_pf8.cu`, `mb_pf16.cu` | how fast and how exact is reading in whole numbers? |
| `mb_pf8q.cu` | the same for experts of 3 and 4 bits |
| `mb_switch.cu` | what does a change of kernel cost? |
| `mb_win3.cu` | how long does a window take on two and on three cards? |
| `mb_dense.cu` | is the attention over the whole context right, and how fast? |
| `test_pages.cpp` | does the store of conversations hold up? (no card) |
| `mb_att.cu`, `mb_group.cu` in `engine-oss/bench` | attention by the number of keys; groups of experts while reading |
| `mb_gemm.cu` in `engine-dense/bench` | the dense part's product while reading |
| `mb_moe.cu` in `engine-ocr/bench` | the experts of the page reader, against double precision; with `OCR_NVFLAGS=-DB8` the 8-bit weights against the 16-bit ones |

## Rules we follow

1. **One change at a time**, on the same requests, on an engine just started.
2. **The bits first.** If the answers must be the same, a hash says so. If they may differ, 270 questions with known answers decide.
3. **Clean waits.** Wait for the card between clearing a result and writing it (see [PASCAL_NOTES](PASCAL_NOTES.md#waiting-for-the-card)).
4. **Say how many runs.** One run is one run. Differences of a few answers or of 1 % are noise.
5. **Failures are written down** in [EXPERIMENTS.md](EXPERIMENTS.md), with their numbers.

## The pages that write themselves

| Page | Written by | From |
|---|---|---|
| [ALL_RESULTS](ALL_RESULTS.md) and its charts | `tools/all_results.py` | all the files in `docs/data/` |
| [GAINS](GAINS.md) | `tools/gains.py` | `docs/data/gains.json` |
| its charts of Qwen4: `speed-*.svg` and `requests-*.svg` | `tools/charts.py` | `docs/data/results.json` |

To add a run: `python3 tools/all_results.py --add ID bench.json key=MODEL engine=NAME version=N cards=N`, then `python3 tools/all_results.py`.
With `--check` the first two say whether a page is behind its data.

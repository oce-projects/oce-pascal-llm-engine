# Settings of engine-q4e

The other two engines have fewer: [ENGINES](ENGINES.md#gpt-oss-and-its-server). The values to start from are in [`configs/p40-2x-q8.json`](../configs/p40-2x-q8.json). They are the ones measured best on two Tesla P40.
A configuration has `args`, given to the engine, and `env`, its environment. Qwen3.6 has [its own](../configs/p40-2x-qwen36-q8.json).

## Arguments

| Argument | Value | What it does |
|---|---|---|
| `--native FILE` | first GGUF part | the model |
| `--mtp nextn` | | drafts from the model's own draft layer |
| `--draft-vocab FILE` | `engine/data/draft_vocab_sl.bin` | the tokens the draft layer may propose |
| `--max-context N` | `204800` | positions of a conversation; what does not fit on the cards goes to RAM (Qwen4 only) |
| `--spec N` | `4` | drafts from the draft layer, at most |
| `--lookup N` | `4` | drafts copied from the text, at most |
| `--conversation-cache-mib N` | `8192` | memory a card for kept conversations |
| `--batch N` | `1` | conversations at once |

Windows of more than 5 tokens cost more a token on the P40, so `--spec` and `--lookup` stop at 4. With `--lookup 15`, long copies ran at
205 tokens per second instead of 250.

## Reading prompts

| Variable | Value | Without it | What it does |
|---|---|---|---|
| `Q4E_PF_INT` | `8` | `0` | arithmetic: `0` floats, `16` or `8` bits. **Not the same bits** as `0`. The experts have to be Q8_0; with `8` also IQ3_S, IQ4_XS, Q4_K, Q5_K or Q6_K, a layer its own |
| `Q4E_PF_INT_FILE` | - | - | a file that holds `0`, `8` or `16`: changes the mode while the engine runs |
| `Q4E_PF_SEEDS` | - | - | `SEED:BITS,...`: a mode for requests with that seed, to compare modes on one engine |
| `Q4E_PF_CHUNK` | `6144` | by free memory | tokens read at once |
| `Q4E_PF_KID` | - | automatic | short reads after a long kept start use the cards' own rows: `1` always, `0` never |

These switches keep the same bits. The engine leaves them off, so a configuration written by hand has to name them:

| Variable | Value | What it does |
|---|---|---|
| `Q4E_PF` | `1` | reads in chunks |
| `Q4E_KEEP_Q6K` | `1` | does not reduce 6-bit experts to 5 bits |
| `Q4E_PF32_MOE` | `1` | the experts' products in 32-bit floats |
| `Q4E_PF_HCSPLIT` | `1` | each card runs the mixers over half of the rows |
| `Q4E_PF_TSKIP` | `1` | skips groups of tokens that no expert wants |
| `Q4E_PF_GDNSIDE` | `2` | the recurrence runs beside the next half's work |
| `Q4E_SELR` | `2` | a faster choice of the attention's positions |
| `Q4E_PF_QSA2` | `1` | a faster attention kernel |

## Drafts

| Variable | Value | Without it | What it does |
|---|---|---|---|
| `Q4E_ARMS` | `4/0.5/0.65/6/4` | - | a draft policy, or several taken in turn (below) |
| `Q4E_GUESS` | - | on | `0`: drafts ignore the sampler's random number |
| `Q4E_GUESS_P` | - | `0.30/0.42` | least chance of the first draft / of all together, for sampled replies |
| `Q4E_DRAFT_MIN_P` | - | `0.6` | least probability of a draft, when no policy is given |

`Q4E_ARMS` has five numbers a policy: most drafts from the draft layer, least probability of the first, least product of all, shortest match
for a copy, most copied tokens. With several policies separated by commas, each request takes the next one. With `Q4E_DRAFTLOG` this compares
policies on real work.

## Kept conversations

| Variable | Without it | What it does |
|---|---|---|
| `Q4E_CKP_EVERY` | `8192` | positions between two marks of the recurrent state |
| `Q4E_PARK_MIN` | `256` | shorter conversations are not kept |
| `Q4E_PARK_MIB` | from `--conversation-cache-mib` | the same memory, given directly; it wins over the argument |

The room for the running conversation is what the weights leave. These say how much stays free for the rest:

| Variable | Without it | What it does |
|---|---|---|
| `Q4E_KV_KEEP_MIB` | `1500` | when the whole conversation fits on the cards |
| `Q4E_KV_KEEP_TIER_MIB` | `2000` | when a part of it lies in RAM. `1500` makes room for 1,048,576 positions with Qwen4 Q8_0 |
| `Q4E_EXTRA_GGUF` | - | a file with the draft layer, for models that ship it apart |

## Loading and the link between the cards

| Variable | Without it | What it does |
|---|---|---|
| `Q4E_ONE_CARD` | by the cards it sees | `1`: both halves of the engine on one card |
| `Q4E_LOAD` | both together | `turns`: one card after the other |
| `Q4E_XCHG` | card to card, checked at start | `host`: through RAM, for cards that cannot reach each other |
| `Q4E_KV_KEEP_MIB` | `1500` | memory a card left free beside the conversation. **Qwen3.6 wants `1200`**: all 204,800 positions must fit on the cards, or the fast attention stays off (the log says so) |
| `Q4E_EXTRA_GGUF` | - | a second GGUF, for a draft layer that is not in the model's file |

## Logs

None of them holds text. All are off by default.

| Variable | What it writes |
|---|---|
| `Q4E_SERVE_PROF=1` | the time of each part of a request |
| `Q4E_MEMLOG=1` | the free memory of the cards at a few points of a request |
| `Q4E_DRAFTLOG=FILE` | a line a window: rows, drafts kept, time, chances. Read it with `tools/window_times.py` |
| `Q4E_GUESSLOG=FILE` | numbers to choose drafts by |
| `Q4E_SELDUMP=FILE` | the experts each token picked, up to `Q4E_SELDUMP_MIB` (512) |

## Switching improvements off

`Q4E_OFF=name,name` turns single improvements off, `Q4E_ON=name` turns some on. To compare with the kernels from before 0.1.2:
`Q4E_OFF=small`. `Q4E_DENSE=0` and `Q4E_OFF=dnwin`: Qwen3.6's
attention from before 0.3.0, in reading and in writing. Names: `smdense`, `smhc`, `smroute`, `smgu`, `smdown`, `smgdn`, `smx`, `xcs`, `gush`, `smonce`, `pfh`.

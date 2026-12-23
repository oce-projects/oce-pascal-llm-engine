# When something is wrong

Almost everything here happened to us. If your problem is not on the list, [tell us](https://github.com/oce-projects/oce-pascal-llm-engine/issues).

## It does not start

| What you see | Likely reason |
|---|---|
| the engine speaks of fewer than two cards | look at `CARDS` in `docker/run.sh`; for one card set `Q4E_ONE_CARD=1` |
| no `/dev/nvidia-uvm` after a boot | run `nvidia-modprobe -u` once |
| `unsupported gpu architecture` while building | the CUDA version is 13: Pascal needs 12.x |
| out of memory while loading | another program on the cards, or a lower `--max-context` is needed |
| nothing happens for three minutes | it is loading: 150 to 170 s from a SATA disk |
| the model is refused, or a tensor is missing | each build knows one shape: see [ENGINES](ENGINES.md#build) |

## It is slow

| What you see | Likely reason |
|---|---|
| reading at about 1,100 tokens/s, not 2,300 (Qwen4) | `Q4E_PF_INT` is not `8` |
| Qwen3.6 reads long prompts at 300 tokens/s, not 1,000 | the conversation does not fit on the cards, so the fast attention is off. Set `Q4E_KV_KEEP_MIB=1200`; the log says which it is |
| the log says the sums go through host memory | the cards cannot reach each other |
| prose slower than code | normal: drafts are right less often |
| hardly any draft is right | the list of draft tokens belongs to another vocabulary: `tools/draft_vocab.py` |
| the first answer after a long prompt takes minutes | it is reading. The next turns read only what is new |
| everything slower than in our tables | another program on the same cards. Measure alone |

## The answers look wrong

| What you see | Likely reason |
|---|---|
| an answer changed after a new build | compare in the same reading mode: each has its own answers |
| two engines agree for 40 words, then part | two words were nearly equal. Look at their probabilities before you look for a bug |
| nonsense from the first word | wrong tokenizer folder, or a shape that is not the build's |
| GPT-OSS gives an empty text | it thinks first: raise `max_tokens`, or set `OSS_EFFORT=low` |
| JSON that does not follow the schema | Mistral 5 Nano on `engine-m5n` ignores schemas. GPT-OSS 20B got 8 of 12 right, 9 with llama.cpp: it often runs out of tokens while thinking |
| Groot mixes languages in Italian | it does so with llama.cpp as well: it is the model |

## It stops

| What you see | Likely reason |
|---|---|
| the server is down after a change of engine | a script under a time limit was killed before it could go back. See [OPERATIONS](OPERATIONS.md#changing-it) |
| the container is killed while loading | give it more RAM: Qwen4 needs 64 GB |

## How to ask for help

Send four things: the cards, the model file, the configuration, the last 30 lines of the engine's log. The log has numbers only, but **read it
before you send it**, and never paste private prompts.

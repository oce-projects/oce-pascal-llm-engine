# Running it every day

How the measured machine is run. None of this is needed for a first try.

## Before changing the engine

1. Save the answers of the engine you trust: `tools/known_answers.py URL MODEL answers-8.json --save`. One file for each reading mode.
2. Keep the old binary and its configuration under their own names. A binary in use is never overwritten.
3. Write down the command that goes back, and try it once when nothing is wrong.

## Changing it

1. Wait until no request is running, and hold the new ones in a queue.
2. Point the configuration to the new binary and restart. Expect about three minutes without service.
3. Compare the answers. The same: let the queue go. Different, or no answer: go back at once.

**Do this with a script that goes back by itself, and never run the script under a time limit.** A build that did not start, plus a time limit
that killed the script before its return, cost 12 minutes of service on 23 December 2026.

## Changing how prompts are read, without a restart

Set `Q4E_PF_INT_FILE=/path/mode` in the configuration. Then:

| | |
|---|---|
| 8-bit reading | `echo 8 > /path/mode` |
| 16-bit reading | `echo 16 > /path/mode` |
| 32-bit floats | `rm /path/mode` |

The next prompt follows. The answers at temperature 0 change with the mode, which is expected.

## Watching it

- The engine's log has a line a request: tokens kept, tokens read, tokens written and their times.
- A slow request is most often a long prompt that starts differently from the earlier ones. The line says how many tokens were kept.
- `Q4E_DRAFTLOG` takes about 70 bytes a window. `Q4E_SELDUMP` stops at the size you give it.

## Recording requests

Recorded requests are the best benchmark, and they are private. Keep them out of the repository, readable by one user, and delete them when
the study is over. The engine's own logs hold numbers only.

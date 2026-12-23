# Roadmap

Rule: a change goes in only with its speed measured and its answers checked against the version before it.

Done: 8-bit weights with the 270-question bench and 204,800 positions; drafts, chunk size and conversation cache set by measurements;
8-bit and 16-bit prompt reading. See [EXPERIMENTS.md](EXPERIMENTS.md).

1. **One card.** The engine stops with fewer than two cards. One P40 cannot hold the 8-bit or 6-bit experts: this needs a smaller
   quantisation, or part of the experts in RAM.
2. **Three cards.** Measured at about 1.07 times for one conversation: not worth it for speed. Still open as room: a longer context, or a
   second conversation.
3. **PCIe x16.** The two cards sit on x8 here. A reading in whole numbers waits for the exchanges: not tested on x16.
4. **An installer** that does docs/SETUP.md.

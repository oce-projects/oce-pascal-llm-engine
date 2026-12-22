# Roadmap

Rule: a change goes in only with its speed measured and its answers checked against the version before it.

1. **8 bit, finished.** The 270-question bench and tool-call arguments on Q8_0; 204,800 positions.
2. **One card.** The engine now stops with fewer than two cards. One P40 cannot hold the 8-bit or 6-bit experts: this needs a smaller
   quantisation, or part of the experts in RAM.
3. **Three cards.** Decide first, with measurements, between splitting every expert in three and giving the third card other work
   (K/V, drafts, a second conversation). The aim is room for 8 bit with a long context; more speed for one conversation is not proven.
4. **The best configuration.** Drafts, chunk size, power limit and conversation cache, one setting at a time.
5. **An installer** that does docs/SETUP.md.

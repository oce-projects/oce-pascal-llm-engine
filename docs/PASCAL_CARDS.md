# Pascal cards: tested, and still to test

**2 of 57 cards tested.** The goal is the whole Pascal series, each card as fast as it can go. We own two kinds of card: for all the others **we need your benchmark**.
If yours has no tick, [write its numbers in this issue](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3): a few lines are enough, and a failure is useful too. How to measure: [benchmarks](../benchmarks/README.md).

A tick means: an engine of this project ran on that card, and its speed was measured.

## Tesla, servers: 1 of 7

- [x] **Tesla P40**, 24 GB, GP102. **Tested**: one, two and three cards together: [all results](ALL_RESULTS.md)
- [ ] **Tesla P100 SXM2**, 16 GB, GP100
- [ ] **Tesla P100 PCIe 16 GB**, 16 GB, GP100
- [ ] **Tesla P100 PCIe 12 GB**, 12 GB, GP100
- [ ] **Tesla P10**, 24 GB, GP102 (in the public register of cards, not in the list of NVIDIA's driver)
- [ ] **Tesla P6**, 16 GB, GP104
- [ ] **Tesla P4**, 8 GB, GP104

## Quadro, workstations: 0 of 10

- [ ] **Quadro GP100**, 16 GB, GP100
- [ ] **Quadro P6000**, 24 GB, GP102
- [ ] **Quadro P5000**, 16 GB, GP104
- [ ] **Quadro P4000**, 8 GB, GP104
- [ ] **Quadro P2200**, 5 GB, GP106
- [ ] **Quadro P2000**, 5 GB, GP106
- [ ] **Quadro P1000**, 4 GB, GP107
- [ ] **Quadro P620**, 2 GB, GP107
- [ ] **Quadro P600**, 2 GB, GP107
- [ ] **Quadro P400**, 2 GB, GP107

## Quadro, laptops: 1 of 12

- [ ] **Quadro P5200**, 16 GB, GP104
- [ ] **Quadro P5000, laptop**, 16 GB, GP104
- [x] **Quadro P4200**, 8 GB, GP104. **Tested**: the Max-Q version, with Qwen3.5-4B on `engine-small`: [its numbers](HARDWARE.md#quadro-p4200-8-gb-in-a-laptop)
- [ ] **Quadro P4000, laptop**, 8 GB, GP104
- [ ] **Quadro P3200**, 6 GB, GP104
- [ ] **Quadro P3000**, 6 GB, GP104
- [ ] **Quadro P2000, laptop**, 4 GB, GP107
- [ ] **Quadro P1000, laptop**, 4 GB, GP107
- [ ] **Quadro P620, laptop**, 4 GB, GP107
- [ ] **Quadro P600, laptop**, 2 or 4 GB, GP107
- [ ] **Quadro P520**, 2 GB, GP108
- [ ] **Quadro P500**, 2 GB, GP108

## TITAN and GeForce, gaming, desktop: 0 of 13

- [ ] **TITAN Xp**, 12 GB, GP102
- [ ] **TITAN X (Pascal)**, 12 GB, GP102 (not the TITAN X of 2015, which is Maxwell)
- [ ] **GeForce GTX 1080 Ti**, 11 GB, GP102
- [ ] **GeForce GTX 1080**, 8 GB, GP104
- [ ] **GeForce GTX 1070 Ti**, 8 GB, GP104
- [ ] **GeForce GTX 1070**, 8 GB, GP104
- [ ] **GeForce GTX 1060 6 GB**, 6 GB, GP106 or GP104
- [ ] **GeForce GTX 1060 5 GB**, 5 GB, GP106
- [ ] **GeForce GTX 1060 3 GB**, 3 GB, GP106 or GP104
- [ ] **GeForce GTX 1050 Ti**, 4 GB, GP107
- [ ] **GeForce GTX 1050**, 2 or 3 GB, GP107
- [ ] **GeForce GT 1030**, 2 GB, GP108
- [ ] **GeForce GT 1010**, 2 GB, GP108

## GeForce, gaming, laptops: 0 of 10

- [ ] **GeForce GTX 1080, laptop**, 8 GB, GP104
- [ ] **GeForce GTX 1070, laptop**, 8 GB, GP104
- [ ] **GeForce GTX 1060, laptop**, 6 GB, GP106
- [ ] **GeForce GTX 1050 Ti, laptop**, 4 GB, GP107 or GP106
- [ ] **GeForce GTX 1050, laptop**, 3 or 4 GB, GP107 or GP106
- [ ] **GeForce MX350**, 2 or 4 GB, GP107
- [ ] **GeForce MX330**, 2 or 4 GB, GP108
- [ ] **GeForce MX250**, 2 or 4 GB, GP108
- [ ] **GeForce MX230**, 2 or 4 GB, GP108
- [ ] **GeForce MX150**, 2 or 4 GB, GP108 or GP107

## Mining, the P series without a screen output: 0 of 5

- [ ] **P102-100**, 5 GB, GP102 (in the public register of cards, not in the list of NVIDIA's driver)
- [ ] **P104-100**, 4 GB, GP104
- [ ] **P104-101**, 4 GB, GP104
- [ ] **P106-100**, 6 GB, GP106
- [ ] **P106-090**, 3 GB, GP106

## What to try first

The memory of each model was measured on a Tesla P40. **Nothing in this table was tried on the cards without a tick.**

| Memory of the card | Try first | Good to know |
|---|---|---|
| 24 GB | [every setup for one P40](HARDWARE.md#what-runs-on-what) | a Quadro P6000 is the closest to a P40 |
| 16 GB | GPT-OSS 20B or Ling-3.0-tiny, 14.6 GiB each; Qwen3.5-4B | |
| 11 and 12 GB | Qwen3.5-4B or FrogNano-4B on `engine-small`, with fewer chats | two cards of 12 GB have the memory of one P40 |
| 8 GB | Qwen3.5-4B on `engine-small`, one chat | runs on a Quadro P4200, with 65,536 tokens of conversation |
| 5 and 6 GB | Qwen3.5-2B on `engine-small`, a file of 2.0 GB | |
| 4 GB or less | the same, with one short chat and `SM_CHUNK=512` | with 2 GB the file alone almost fills the card |

**Tesla P100 and Quadro GP100** are the only two with the GP100 chip (`ARCH=sm_60`). It lacks the `dp4a` instruction, which the other engines use: only `engine-q4e` is built for
it, and it has never run on the card. All the others are built with `ARCH=sm_61`.

## How the list was made

- The names are those in the list of supported products of NVIDIA's Linux driver 580.95.05, checked against the public register of PCI cards (`pci.ids`), which adds two. Memory comes from NVIDIA's documents,
  Wikipedia and the makers' pages; where sources give two sizes, both are written.
- A Max-Q version counts with its card. Boards of other makers with the same chip, such as Matrox D1450 and D1480, and samples never sold are left out.
- **Left out on purpose**: Jetson TX2 and DRIVE PX 2. They have a Pascal chip too (GP10B), but they are whole small computers with an ARM processor and their own system.
- Is a card missing, or wrong? [Tell us](https://github.com/oce-projects/oce-pascal-llm-engine/issues/3).

This page is written by `tools/pascal_cards.py` from [`docs/data/pascal_cards.json`](data/pascal_cards.json).

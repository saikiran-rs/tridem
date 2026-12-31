# Hardware

What was measured is marked **measured**. Everything else is reasoning from how the engine works, not a test result.

## Cards

| Series | State | [gpu-unlock](https://github.com/Zagitta/gpu-unlock) |
|---|---|---|
| RTX 30 | **measured** on the RTX 3060 and RTX 3080 | stable |
| RTX 40 | should work, never tried: these cards run the RTX 30 code as it is | experimental |
| RTX 50 | should work, never tried: the driver translates the code at every start, about 20 seconds longer | not supported, so prompts are read without its gain |

The engine's GPU code compiles for the chips of all three series without errors (checked with NVIDIA's compiler). Newer number formats of the RTX 40 and 50 are not used.

| Cards | State |
|---|---|
| 3x RTX 3060 12 GB | **measured**: 132 tokens/s writing, ~3,100 reading |
| 2x RTX 3060 12 GB | **measured**: 109 tokens/s writing, ~2,600 reading. Fewer experts fit in VRAM (34 % instead of 50-58 %), so the CPU does more |
| 1x RTX 3060 12 GB | **measured**: 71 tokens/s writing, ~2,100 reading; the 3-bit file 72 and ~1,500 in 38 GiB of RAM, the 2-bit file 86 and ~1,680 in 25 GiB. Only 10-20 % of the experts fit in VRAM, so the CPU and its memory set the speed. One chat at a time is best: two together write only a little faster than one |
| 4x RTX 3060 12 GB | the engine accepts four cards, never tried. More experts fit in VRAM, but every exchange has one more partner |
| 5 or more | not supported |
| RTX 3080 12 GB, 4070 12 GB, 5070 12 GB, and 16 or 24 GB cards | should work from RTX 30 on, never tried. RTX 40 and 50 run the RTX 30 code, without using their newer number formats |
| 1x RTX 3080 10 GB, in Windows | **measured** with a Ryzen 5 5600X and two channels of DDR4-2666: 40 to 43 tokens/s writing and ~1,340 reading with the 4-bit file, 21 and ~1,490 with the 3-bit file; 131,072 tokens of context. See [windows.md](windows.md) |
| 8 GB cards (RTX 4060, 5060, 3070) | work, a single one without the drafter: see [below](#cards-with-8-gb) |
| RTX 20 and older, AMD, Intel | no. The engine is CUDA for Ampere and newer |

### Cards with 8 GB

Tridem fits its settings to the cards by itself: how many prompt tokens it reads at once, and whether the drafter has room. The terminal app also picks the chats and the context.

**Measured** by leaving 4 GB of each RTX 3060 unused (`UD-Q8_K_XL`, pictures on, one run each, six coding answers), not with real 8 GB cards:

| | Options | Writing, average / at its best | Reading 8K / 16K / 93K | RAM |
|---|---|---:|---:|---:|
| 1 card, no drafter | `--parallel 2 --park-gib 0 --share-context --ctx 131072` | 51 / 52 tokens/s | 1,699 / 1,653 / 1,558 tokens/s | 47 GiB |
| 2 cards | `--parallel 2 --park-gib 0` | 96 / 121 | 1,804 / 1,715 / 1,537 | 48 GiB |
| 3 cards | none (4 chats) | 116 / 154 | 2,498 / 2,420 / 2,112 | 58 GiB |

All three found three facts in a 93,000-token prompt and passed the checks for tools, JSON and pictures. Two and three cards keep 262,144 tokens of context for every chat. Pictures are scaled down to between 1,008 and 1,204 pixels instead of 1,540.

Why one card is tight: the drafter keeps its own 512 experts, 1.6 GiB, on the first card. With it, one 8 GB card did not start even with 32,768 tokens of context, so Tridem leaves it out and says so when it starts. A desktop that uses the same card takes more of its memory; that was not tested.

Use equal cards: the work is split evenly, so the slowest card sets the pace and the smallest one the memory.

**PCIe.** Our cards run at PCIe 3.0 x16, x16 and x8. Reading a prompt uploads experts over PCIe, so narrow slots (x4, x1 risers) will slow
that part down most. Writing moves little data but waits on every exchange.

**gpu-unlock.** GeForce RTX cards run FP16 matrix products with FP32 sums at half rate. [gpu-unlock](https://github.com/Zagitta/gpu-unlock) lifts that; our cards went
from 27 to 44-47 TFLOPS (**measured**). All our speeds include it. Tridem's prompt reading consists mostly of such products, so it gains; writing is limited by
memory, so it should not. The difference for Tridem itself has not been measured.

## RAM

The experts that do not fit in VRAM live in RAM, locked, and the CPU reads them for every token.

| Setup (`UD-Q8_K_XL`, 262,144 tokens of context) | RAM used by Tridem | Writing | Reading 16K |
|---|---:|---:|---:|
| 1 card, 2 chats with the full context each, no parking, no pictures (`--gpus 0 --parallel 2 --park-gib 0`) | **48 GiB** | 71.0 tokens/s | 2,157 tokens/s |
| 2 cards, 8 chats with the full context each, 4 GiB of parking, pictures | 63 GiB | 109.1 tokens/s | 2,718 tokens/s |
| 3 cards, the same | 67 GiB | 132.1 tokens/s | 3,134 tokens/s |
| 3 cards, 2 chats sharing the context, no parking, no pictures (`--parallel 2 --share-context --park-gib 0`) | **31 GiB** | 135.1 tokens/s | 3,262 tokens/s |
| 2 cards, the same | **39 GiB** | 107.2 tokens/s | 2,691 tokens/s |
| *Older engines (2026-12-21 and 22) and slower memory (DDR4-2133), together 10 to 17 % slower at writing with two or three cards and 25 % with one, and half as fast at reading with one:* | | | |
| 3 cards, default options (4 chats with the full context each, 4 GiB of parking, pictures) | 48 GiB | 118.8 tokens/s | 3,011 tokens/s |
| 2 cards, default options | 52 GiB | 89.1 tokens/s | 2,586 tokens/s |
| 1 card, 2 chats sharing the context, no parking, no pictures | **46 GiB** | 50.1 tokens/s | 1,077 tokens/s |
| 3 cards, 8 chats with the full context each, 16 GiB of parking, pictures | 77 GiB | 113.3 tokens/s | 2,992 tokens/s |

With default options and three cards, `UD-Q4_K_XL` uses 48 GiB, `UD-Q3_K_XL` 46 GiB and `UD-IQ3_XXS` 39 GiB (**measured**).

The least RAM with the small files, two chats, no parking, no pictures (**measured**, the row "1 card, `--share-context`" with the engine of 2026-12-22, the others with that of 2026-12-29):

| | `UD-IQ2_XXS` | Writing | Reading 16K | `UD-IQ3_XXS` | Writing | Reading 16K |
|---|---:|---:|---:|---:|---:|---:|
| 3 cards, `--share-context` | **8.4 GiB** | 150.0 | 2,959 | **22 GiB** | 132.6 | 2,931 |
| 2 cards, `--share-context` | **15 GiB** | 120.7 | 2,393 | **29 GiB** | 107.4 | 2,239 |
| 1 card, `--share-context` | **23.4 GiB** | 42.0 | 1,436 | **37 GiB** | 40.7 | 1,199 |
| 1 card, full context for each chat | **25 GiB** | 86.0 | 1,709 | **38 GiB** | 72.3 | 1,539 |

Without `--share-context` a short chat leaves the unused part of the context's VRAM to experts, so one card writes faster that way. With one card, the 2-bit file and one shared context it ran under a hard 24 GiB limit, but on a 96 GB machine, not on one with 16 or 32 GB. `UD-IQ2_XXS` answers worse, see [benchmarks.md](benchmarks.md#answer-quality).

**Measured**, the writing speed is the mean of three long coding answers. So 64 GB is a good size for one or two users with any number of cards and the largest file; 48 GB should do
with three cards. 32 GB needs a smaller file: `UD-IQ3_XXS` with three cards, `UD-IQ2_XXS` with one or two. Each further chat with its own full context costs about 1.5 GiB for each card (from 4 to 8 chats: 4.6 GiB a chat with three cards, 2.9 GiB with two), and parking costs what you give it.

**Speed of the RAM matters for writing.** We have four channels of DDR4-3200, about 102 GB/s on paper and 80 **measured**. Two channels of DDR5-5600 give about 90 GB/s on paper and two channels of
DDR4-3200 about 51 GB/s. So a current desktop with DDR5 should come close (not tested). A dual-channel DDR4-2666 desktop, about 43 GB/s, wrote 40 to 43 tokens/s with one card (**measured**, see the RTX 3080 above).
Fill all channels: one DIMM instead of two halves the speed.

## CPU

- AVX2 is required, AVX-512 is optional. With one card, where the CPU does most of the work, AVX2 wrote 69.6 tokens/s and AVX-512 71.0 on the same machine with the largest file (**measured**, six long answers each). The fast code for the 2-bit and 3-bit files needs AVX-512: with AVX2 they wrote 71.2 and 54.7 tokens/s instead of 86.0 and 72.3.
- Our i9-7920X uses 11 of its 12 cores as expert workers. The server picks all physical cores but one; on Intel CPUs with two kinds of cores only the fast ones.
- The 3-bit files take more CPU work per expert: about 1.4 times as long as the 4-bit format with AVX-512, about twice as long with AVX2 (**measured** on one core). Fewer experts are left for the CPU, which made up for it on our machine.
- With one card the CPU is the limit: 11 workers wrote 36.7 tokens/s, 6 workers 24.1 (**measured** with an earlier engine, short answers, 2-bit file, shared context). With three cards and fewer than 8 fast cores, expect the same. Not tested.

Good value, by reasoning: any 8-core or larger AM5 CPU with two DDR5-5600 or faster DIMMs, on a board with three usable slots of x8 (or x4 at PCIe 4.0 and newer). Used
workstation boards (LGA 2066, sTRX4) have the slots and four memory channels for less money.

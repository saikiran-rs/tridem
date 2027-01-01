# Benchmarks

Machine: 3x RTX 3060 12 GB (PCIe 3.0 x16/x16/x8) with [gpu-unlock](https://github.com/Zagitta/gpu-unlock) 2.0.0, Core i9-7920X, 96 GB DDR4-3200 in four channels (DDR4-2133 for everything measured before 2026-12-26).
Model `UD-Q8_K_XL`, `mtp-...-Q8_0`, 262,144 tokens of context, 8 chats at once configured, thinking on, the model's own sampling (temperature 1.0). Engine of 2026-12-28 unless noted; with two and three cards that of 2026-12-29 writes equally fast,
everything through Tridem's own server over HTTP.

These are our own tests, with details. For one short test that is the same on every computer, and its results, see [results](results/README.md).

## Writing, one chat

Three everyday coding requests with a chat app's system message and tools, thinking level max. The average covers the whole answer.

| Request | Tokens | 3 cards | Tokens | 2 cards |
|---|---:|---:|---:|---:|
| snake game | 8,060 | 132.1 | 9,872 | 111.5 |
| flappy bird game | 7,915 | 129.1 | 10,185 | 107.8 |
| file organizer script | 5,390 | 135.3 | 3,231 | 108.0 |
| **Mean** | | **132.1** | | **109.1** |

The fastest 5 seconds of each answer, counted in tokens as they arrive: 162.6, 156.4 and 166.5 tokens/s with three cards, 140.4, 138.0 and 136.7
with two.

The speed depends on the text: repetitive code lets the drafter guess more tokens. The AVX2 build was measured with one card, see [below](#one-card).

## Writing in a long chat

2026-12-31, **one** RTX 3060, `UD-Q8_K_XL`, `--gpus 0 --parallel 2 --park-gib 0`. The chat already holds real Python code of the length shown, then comes one of the three requests from above, two seeds each.
The first 1,500 tokens of each of the six answers are timed, from the first token on. Tokens/s:

| Tokens in the chat | 0.4K | 4K | 16K | 32K | 63K | 98K | 193K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Average | 66.7 | 64.9 | 62.9 | 62.1 | 62.5 | 61.4 | 54.8 |
| Fastest 5 seconds, mean of the answers | 73.1 | 70.6 | 70.0 | 67.8 | 69.1 | 66.3 | 60.7 |

With 98K tokens in the chat it writes 8 % slower than in a new one, with 193K 18 % slower. These averages are lower than those of the whole answers in [One card](#one-card): only the start of each answer counts here.

## Reading a prompt

Fresh text each time, nothing reused.

| Prompt tokens | 4,084 | 8,002 | 15,881 | 31,823 | 65,256 | 93,080 |
|---|---:|---:|---:|---:|---:|---:|
| Tokens/s | 2,786 | 3,355 | 3,134 | 3,077 | 2,871 | 2,805 |

The 93,080-token prompt hid three facts; the answer had all three.

## Several chats

Three cards, one run each: eight clients at once, 512 tokens each: **249.3** tokens/s together, about 31 per chat. Four clients with 600 tokens each: **213.1**, about 53 per chat.

A closer look with the engine of 2026-12-22: answers of up to 700 tokens, thinking level low, the mean of three rounds. "Together" is every token written divided by the whole time, prompt reading included, so
one chat shows less here than in the long answers above. "Each" is the writing speed of a single chat.

| Chats at once | Text, together | Text, each | Code, together | Code, each |
|---|---:|---:|---:|---:|
| 1 | 113.0 | 116.6 | 100.9 | 104.7 |
| 2 | **149.6** | 82.8 | **139.5** | 73.4 |
| 4 | 191.1 | 54.9 | 190.3 | 49.9 |

## Side by side with Strata

One RTX 3060 of the machine above (PCIe 3.0 x16), one engine at a time. [Strata](https://github.com/Niko1221/Strata) is release 0.2.48 with its engine 0.1.100, as downloaded, with its default settings, one chat and
131,072 tokens of context, measured on 2026-12-31. Tridem is the engine of 2026-12-29, which release 0.1.1 contains, with `--gpus 0 --parallel 2 --park-gib 0`: two chats with 262,144 tokens each. gpu-unlock was installed for both.

| | Strata's file | Tridem's file |
|---|---|---|
| 8-bit | `UD-Q8_K_XL` by Unsloth | the same |
| 4-bit | its own Ultra pack, 50.7 GB, with its drafter (1.1 GB) | `UD-Q4_K_XL`, 53 GB |
| 3-bit | `GSQ-RCO-IQ3_S` by ISTA-DASLab, 40.0 GB, which Strata recommends | `UD-IQ3_XXS`, 41.4 GB |
| 2-bit | `GSQ-RCO-IQ2_XXS` by ISTA-DASLab, 28.1 GB, which Strata recommends | `UD-IQ2_XXS`, 26.8 GB |

Writing: the three requests from above with thinking level max, whole answers, two seeds each (Tridem's 8-bit answers had two other seeds), sampling at temperature 1.0 (Strata adds its own default, min-p 0.005). Tokens/s, first seed / second seed:

| | snake | flappy | organizer | **Mean** |
|---|---:|---:|---:|---:|
| 8-bit: Strata with its drafter | 33.5 / 33.4 | 33.5 / 33.3 | 33.5 / 33.5 | 33.5 |
| 8-bit: Strata without | 33.5 / 33.4 | 33.4 / 33.4 | 33.5 / 33.5 | 33.5 |
| 8-bit: Tridem | 74.9 / 73.9 | 67.7 / 69.2 | 71.7 / 68.8 | **71.0** |
| 4-bit: Strata with its drafter | 57.6 / 64.2 | 63.7 / 62.5 | 57.1 / 55.9 | 60.2 |
| 4-bit: Strata without | 50.4 / 52.8 | 54.1 / 55.0 | 52.9 / 51.7 | 52.8 |
| 4-bit: Tridem | 75.1 / 72.3 | 71.8 / 75.2 | 70.8 / 73.0 | **73.0** |
| 3-bit: Strata with its drafter | 51.7 / 52.1 | 51.3 / 56.1 | 51.1 / 48.3 | 51.8 |
| 3-bit: Strata without | 52.2 / 49.6 | 55.4 / 49.9 | 51.2 / 49.5 | 51.3 |
| 3-bit: Tridem | 72.7 / 75.7 | 72.4 / 70.7 | 72.2 / 70.0 | **72.3** |
| 2-bit: Strata with its drafter | 59.7 / 60.6 | 71.1 / 60.6 | 62.0 / 57.3 | 61.9 |
| 2-bit: Strata without | 60.8 / 59.6 | 59.4 / 65.4 | 60.4 / 59.7 | 60.9 |
| 2-bit: Tridem | 84.1 / 83.6 | 91.6 / 88.6 | 84.2 / 83.9 | **86.0** |

The fastest 5 seconds of each answer, averaged over the answers. Strata: 33.9 tokens/s with 8 bits, 76.2 with 4, 65.4 with 3 and 71.4 with 2 with its drafter; 33.9, 69.5, 62.6 and 67.5 without. Tridem: **90.5**, **97.7**, **93.7** and **106.6**.

Reading fresh text, tokens/s, one run each. Every engine found the three facts hidden in the longest prompt:

| Prompt tokens, about | 4K | 8K | 16K | 32K | 65K | 93K |
|---|---:|---:|---:|---:|---:|---:|
| 8-bit: Strata with its drafter | 1,298 | 1,223 | 761 | 758 | 702 | 699 |
| 8-bit: Strata without | 901 | 1,241 | 1,224 | 1,168 | 755 | 688 |
| 8-bit: Tridem | **2,121** | | **2,157** | | | **1,948** |
| 4-bit: Strata with its drafter | 1,112 | 1,780 | 1,434 | 1,952 | 1,723 | 1,152 |
| 4-bit: Strata without | 1,428 | 1,882 | 1,811 | 1,701 | 1,794 | 1,381 |
| 4-bit: Tridem | **2,162** | **2,228** | **2,157** | **2,096** | **2,006** | **1,953** |
| 3-bit: Strata with its drafter | 1,497 | 1,505 | 1,640 | 1,587 | 1,566 | 1,468 |
| 3-bit: Strata without | **1,618** | **1,600** | **1,652** | **1,638** | **1,587** | **1,538** |
| 3-bit: Tridem | 1,331 | 1,570 | 1,539 | 1,512 | 1,471 | 1,426 |
| 2-bit: Strata with its drafter | 1,599 | 1,571 | 1,622 | 1,608 | 1,565 | 1,524 |
| 2-bit: Strata without | **1,664** | 1,634 | 1,593 | 1,583 | 1,546 | 1,511 |
| 2-bit: Tridem | 1,587 | **1,745** | **1,709** | **1,672** | **1,620** | **1,570** |

Writing in a long chat with the same 8-bit file, as [above](#writing-in-a-long-chat) but one seed: Strata wrote 33.8 tokens/s in a new chat and 33.2 with 98K tokens in it (fastest 5 seconds 36.7 and 36.2).

- **Strata with the 8-bit file:** the parts that are not experts stay in 16 bits and take 7.8 GiB of the card, so about 2 GiB are left for experts, and its engine turns drafting off by itself. A third run, with the drafter and the memory limits that Strata sets for its own files, wrote 33.5 tokens/s too.
  On a card of this size its own 4-bit file is the better choice. It does not open `UD-IQ3_XXS`.
- The RAM in the README is what each container used after these tests, for Strata in the setting that wrote faster (8-bit: without the drafter, and after the long chats too).
- The files of the two engines are not the same, so their answers may differ in quality. We did not compare that.
- Another CPU, RAM or PCIe slot changes the numbers of both engines, because with one card most experts are outside VRAM. Without AVX-512 Tridem is slower with the 2-bit and 3-bit files:
  its AVX2 build wrote 71.2 and 54.7 tokens/s on this machine. Strata was not measured without AVX-512.

## What the engine of 2026-12-29 changed

One RTX 3060. The large file: two seeds per request, the same in both engines. The small ones: before one seed, now two.

| | Before | Now |
|---|---:|---:|
| Writing, `UD-Q8_K_XL` (6 pairs) | 66.7 | **71.0** tokens/s, +6.5 % (95 % interval 2.6 to 10.3 %) |
| Writing, `UD-Q8_K_XL`, AVX2 build (6 pairs) | 62.4 | **69.6** tokens/s, +11.5 % (9.2 to 13.6 %) |
| Writing, `UD-IQ3_XXS` | 48.7 | **72.3** tokens/s |
| Writing, `UD-IQ2_XXS` | 46.8 | **86.0** tokens/s |
| Two edits at once, `UD-Q8_K_XL` | 82.2 | **104.4** tokens/s together |
| Reading 16K, `UD-Q8_K_XL` | 1,114 | **2,157** tokens/s |
| Reading 16K, `UD-IQ3_XXS` | 1,221 | **1,539** tokens/s |
| Reading 16K, `UD-IQ2_XXS` | 1,470 | **1,709** tokens/s |
| Right answers of 800 | 645 | 642, no difference shown (p = 0.78) |

With two and three cards it writes as fast as before: 103.1 against 102.7 tokens/s with two, 126.1 against 125.7 with three (24 pairs of 900-token answers each). Three cards read prompts of 8K to 93K tokens up to 6 % faster (one run each).
On the same prompt its output matches the old engine's as closely as two runs of the old engine match each other.

- **Writing:** one card fetches some experts from RAM when the CPU has too many, and it no longer waits for the CPU earlier than it must (with two or three cards the CPU has less to do and neither step paid, so they are off there). AVX-512 machines unpack the 2-bit and 3-bit formats much faster.
- **Memory:** the matrices that the small files store in 4 to 6 bits stay that size on the card, which leaves room for more experts.
- **Reading:** prompts are read in pieces of up to 8,192 tokens instead of 4,096 with one card, experts that few tokens need are left to the CPU, and most matrix products use 8-bit tensor-core instructions.

## What the engine of 2026-12-28 changed

The old and the new engine one after the other on the same day, `UD-Q8_K_XL`, two seeds per request.

| | Before | Now |
|---|---:|---:|
| Writing, 1 card (6 pairs) | 53.7 | **66.7** tokens/s, +24 % (95 % interval 20 to 28 %) |
| Writing, 1 card, AVX2 build (6 pairs) | 53.3 | **62.4** tokens/s, +17 % (15 to 19 %) |
| Writing, 3 cards (6 pairs) | 119.2 | **131.8** tokens/s, +10.5 % (6.9 to 13.6 %) |
| Two edits at once, 1 card | 70.6 | **82.2** tokens/s together |
| Eight clients, 3 cards | 192.2 | **255.8** tokens/s together (one run each) |
| Reading a prompt, 1 card | | the same |
| Reading a prompt, 3 cards | | 2 to 4 % faster |
| Right answers of 800 | 651 | 645, no difference shown (p = 0.46) |

The CPU does its part of the model's own 4-bit format faster: the numbers lie in memory in the order in which they are multiplied, and up to four tokens that need the same expert share one pass over it.
One card leaves the most work to the CPU, so it gains most.

## What the engine of 2026-12-22 changed

The old and the new engine one after the other on the same day, `UD-Q8_K_XL`, the same requests and seeds in both. Three cards: two seeds per request, one card: one.

| | Before | Now |
|---|---:|---:|
| Writing, 3 cards (6 pairs) | 113.1 | **119.6** tokens/s, +5.7 % (95 % interval 3.2 to 8.6 %) |
| Writing, 1 card (3 pairs) | 50.9 | **53.2** tokens/s, +4.5 % (2.5 to 5.8 %) |
| Renaming a variable in a 55-line Python file, 3 cards | 123.4 | **173.5** tokens/s |
| The same, 1 card | 54.1 | **73.9** tokens/s |
| Two such edits at once, 3 cards | 154.5 | **187.4** tokens/s together |
| Four / eight clients, 3 cards | 193.8 / 180.8 | 200.2 / 186.2 tokens/s together (one run each) |
| Reading a prompt | | the same |

- **Guessing further:** the drafter used to guess one token ahead. Now it goes on, up to four, while the next guess is likely enough to be worth its time. Tridem learns that limit from the measured
  time of a step, so it fits one card as well as three (`-- --draft-bar 0.5` sets a fixed one).
- **Repeated text:** when the answer repeats something from the chat, such as code it edits, the continuation is guessed from there, up to seven tokens at once (`-- --repeat 0` turns it off).
- **CPU:** the activation function between an expert's two halves is computed 8 or 16 values at a time.

The model still checks every guess, so its choice of words stays its own. The edits were not always a perfect rename, with either engine: the test asks for speed, not for care.

## What the engine of 2026-12-21 changed

Three cards, `UD-Q8_K_XL`, against the engine before it:

| | Before | 2026-12-21 |
|---|---:|---:|
| Writing, mean of the three requests | 103.3 | **114.1** tokens/s |
| Reading 8K / 92K | 2,172 / 1,858 | **3,188 / 2,677** tokens/s |
| Eight clients together | 172.9 | **181.4** tokens/s |
| Right answers of 800 | 653 | 654 |

Writing gained from lighter expert loads (each expert is read once for all tokens that picked it, with streaming loads) and from faster routing and attention steps.
Prompt reading gained from 8-bit tensor-core products for experts in the model's own 4-bit format, an exchange between the cards by their copy engines instead of
through the CPU, and larger prompt pieces (12,288 tokens with three cards, 10,496 with two).

## The smaller model files

Three cards, default options (4 chats, 262,144 tokens each), engine of 2026-12-22, all through Tridem's server. One answer per request, thinking level max.

| | `UD-Q8_K_XL` | `UD-Q4_K_XL` | `UD-Q3_K_XL` | `UD-IQ3_XXS` |
|---|---:|---:|---:|---:|
| Writing, mean of the three requests | 118.8 | 118.6 | 120.4 | 117.7 |
| Fastest 5 seconds (snake, flappy, organizer) | 148.0, 154.1, 134.2 | 152.5, 147.6, 153.8 | 150.5, 151.4, 156.2 | 153.5, 145.6, 162.2 |
| Reading 6.5K / 16K / 65K | 3,179 / 3,011 / 2,737 | 3,153 / 3,036 / 2,753 | 3,014 / 2,898 / 2,665 | 2,912 / 2,815 / 2,567 |
| Four chats together | 186.8 | 181.7 | 175.9 | 188.4 |
| Experts in VRAM at the start | 58.7 % | 58.7 % | 61.8 % | 72.6 % |
| RAM used after the tests | 48.2 GiB | 48.3 GiB | 46.2 GiB | 39.4 GiB |

The four files write within 3 % of each other. With `UD-IQ3_XXS` more of its experts fit in VRAM, but each takes longer to unpack. The two 4-bit files also read
prompts 3 to 9 % faster: their experts are in the model's own 4-bit format, which the cards multiply with 8-bit tensor-core products; the other formats use 16-bit ones.
Each file answered, called tools, read two pictures, gave JSON and found a fact in a 70,000-token prompt.

## One card

One RTX 3060 at PCIe 3.0 x16, two chats with 262,144 tokens each, no parking, no pictures (`--gpus 0 --parallel 2 --park-gib 0`). The three requests from above, whole answers.

Engine of 2026-12-29, two seeds per request:

| | `UD-IQ2_XXS` | `UD-IQ3_XXS` | `UD-Q4_K_XL` | `UD-Q8_K_XL` |
|---|---:|---:|---:|---:|
| Writing: snake | 84.1, 83.6 | 72.7, 75.7 | 75.1, 72.3 | 74.9, 73.9 |
| flappy | 91.6, 88.6 | 72.4, 70.7 | 71.8, 75.2 | 67.7, 69.2 |
| organizer | 84.2, 83.9 | 72.2, 70.0 | 70.8, 73.0 | 71.7, 68.8 |
| **Mean** | **86.0** | **72.3** | **73.0** | **71.0** |
| Fastest 5 seconds, mean of the answers | 106.6 | 93.7 | 97.7 | 90.5 |
| Reading 4K | 1,587 | 1,331 | 2,162 | 2,121 |
| 16K | 1,709 | 1,539 | 2,157 | 2,157 |
| 93K | 1,570 | 1,426 | 1,953 | 1,948 |
| RAM used | 24.5 GiB | 38.5 GiB | 48.2 GiB | 48.2 GiB |

`UD-Q8_K_XL` had two other seeds than the three smaller files; its experts are the same as those of `UD-Q4_K_XL`.

- The 2-bit file writes fastest: more than twice as many of its experts fit in VRAM. The 4-bit and 8-bit files read fastest although more goes over PCIe: the cards multiply their experts, in the model's own 4-bit format, with 8-bit tensor-core products.
- **Without AVX-512:** the AVX2 build on the same machine wrote six answers with `UD-Q8_K_XL` at **69.6** tokens/s, not clearly slower than the AVX-512 build (0 to 4 %), and two edits at once at 98.9 together. The fast CPU code for the 2-bit and
  3-bit files exists for AVX-512 only: the AVX2 build wrote **71.2** tokens/s with `UD-IQ2_XXS` instead of 86.0, and **54.7** with `UD-IQ3_XXS` instead of 72.3 (six answers each).
- **A card with 10 GB:** imitated by leaving 3 GB of the same card unused, with `UD-Q8_K_XL` and one shared context of 131,072 tokens. Twelve short coding answers came at **63** tokens/s; prompts of 8K, 16K, 65K and 93K tokens were read at 1,690, 1,643, 1,584 and 1,552. Tridem picks the prompt pieces of 2,048 tokens for it by itself.
- Engine of 2026-12-22: with the chats sharing one context (`--share-context`) one card writes slower, because the unused part of the second context no longer leaves its VRAM to experts (7.2 % instead of 10.6 % of the `UD-Q8_K_XL` experts in VRAM). `UD-Q8_K_XL` wrote 50.9, 50.6, 48.8, mean **50.1** (6 % less), in 45.7 GiB (1.5 GiB less); `UD-IQ3_XXS` 42.2, 39.8, 40.1, mean **40.7** (10 % less), in 36.7 GiB; `UD-IQ2_XXS` 42.4, 45.3, 38.4, mean **42.0** (2 % less), in 23.4 GiB, under a hard 24 GiB limit.
- **The whole context:** a 260,416-token prompt was read at 1,244 tokens/s, and the answer listed all ten codes hidden in it (2-bit file, under a 28 GiB limit).
- With an earlier engine two chats at once wrote 49 tokens/s together (2-bit file), hardly more than one alone.
- With one card `UD-Q8_K_XL` answered, called tools and gave JSON; it and `UD-IQ3_XXS` also kept a fact across hundreds of messages and called tools when asked.

## A Windows gaming PC

RTX 3080 10 GB (about 1 GB of it used by Windows), Ryzen 5 5600X (6 cores, AVX2), 64 GB of DDR4-2666 in two channels, Windows 11, model on an NVMe SSD. Tridem ran in WSL 2, set up by hand, and once more through its app and Docker Desktop, with
`--parallel 2 --share-context --park-gib 0 --ctx 131072 --prompt-chunk 2048`. The three requests from above, whole answers, once.

| | `UD-IQ3_XXS`, by hand | `UD-Q4_K_XL`, by hand | `UD-Q4_K_XL`, app and Docker Desktop |
|---|---:|---:|---:|
| Writing: snake, flappy, organizer | 21.0, 20.2, 21.2 | 42.3, 39.3, 37.7 | 42.7, 42.8, 42.4 |
| **Mean** | **20.8** | **39.8** | **42.6** |
| Reading 6.5K / 16K / 65K | 1,403 / 1,562 / 1,496 | 1,227 / 1,395 / 1,375 | 1,243 / 1,408 / 1,380 |
| Ready after | about 3.5 minutes | about 4 minutes | 3 min 12 s |
| Free RAM left for Windows, lowest | 11.5 GB | 1.3 GB | 3.0 GB |

- The 4-bit file writes twice as fast: six cores without AVX-512 need much longer to unpack the 3-bit format.
- With the 4-bit file, close other large programs first. The 8-bit file was not tried; its experts are the same, so it should need about as much RAM.
- Function checks passed with both files (chat, tools, JSON, thinking levels, a code found in a 69,907-token prompt), pictures too: with the 3-bit file by hand and with the 4-bit file through the app. On this card they are scaled down to 952 pixels, because less
  VRAM is free while a prompt is read.

## The least RAM

Two chats sharing one context, no parking, no pictures (`--parallel 2 --share-context --park-gib 0`), engine of 2026-12-29, one answer per request.

| | RAM used | Writing (snake, flappy, organizer) | Mean | Reading 6.5K / 16K / 65K |
|---|---:|---:|---:|---:|
| `UD-IQ2_XXS`, 3 cards | 8.4 GiB | 149.8, 153.5, 146.6 | 150.0 | 2,772 / 2,959 / 2,629 |
| `UD-IQ2_XXS`, 2 cards | 15.1 GiB | 122.5, 118.9, 120.6 | 120.7 | 2,590 / 2,393 / 2,331 |
| `UD-IQ3_XXS`, 3 cards | 21.6 GiB | 131.3, 131.9, 134.7 | 132.6 | 2,723 / 2,931 / 2,622 |
| `UD-IQ3_XXS`, 2 cards | 29.3 GiB | 113.2, 100.0, 108.9 | 107.4 | 2,395 / 2,239 / 2,184 |
| `UD-Q4_K_XL`, 3 cards | 31.3 GiB | 132.9, 131.6, 128.3 | 131.0 | 3,431 / 3,233 / 2,894 |
| `UD-Q4_K_XL`, 2 cards | 38.7 GiB | 113.0, 106.1, 107.4 | 108.9 | 3,173 / 2,695 / 2,527 |
| `UD-Q8_K_XL`, 3 cards | 31.3 GiB | 137.4, 132.7, 135.2 | 135.1 | 3,455 / 3,262 / 2,913 |
| `UD-Q8_K_XL`, 2 cards | 38.7 GiB | 106.4, 108.5, 106.8 | 107.2 | 3,208 / 2,691 / 2,493 |

With three cards every 2-bit expert is in VRAM, so this file writes fastest there.

## Answer quality

The first 400 questions of HellaSwag (validation) and of WinoGrande (debiased), answered with one letter after thinking at level low, temperature 0, on three cards.

| | `UD-Q8_K_XL` | `UD-IQ3_XXS` | `UD-IQ2_XXS` |
|---|---:|---:|---:|
| HellaSwag, 400 | 327 | 328 | 317 |
| WinoGrande, 400 | 324 | 321 | 303 |
| **Right of 800** | **651 (81.4 %)** | **649 (81.1 %)** | **620 (77.5 %)** |
| Against `UD-Q8_K_XL`, sign test | | p = 0.91, no difference shown | p = 0.002, worse |

With the engine of 2026-12-28 `UD-Q8_K_XL` had 645 right (326 and 319), against 651 in the table: within chance (p = 0.46). That of 2026-12-29 had 642 (326 and 316, p = 0.78 against 645), measured with one card.
With the engine of 2026-12-22: 41 answers went from right to wrong or back against the engine before it (654 right), 22 for the worse and 19 for the better (p = 0.76, no
difference shown). The other two files were measured with an earlier engine; the parts of the engine that changed are shared by all files, apart from the 8-bit prompt
products, which only the 4-bit format uses. This compares the files with each other. It is a small test of common sense, not of coding or long work, and not comparable with published scores.

## Correctness checks in this repository

| Check | Result |
|---|---|
| `tests/draft_check.cpp`, guessing ahead | the search for repeated text finds what a plain search finds in 7,200 texts; the learned limit ends up as good as the best fixed one at three simulated speeds |
| `tests/cpu_check.cpp`, CPU expert kernels | AVX2 and AVX-512 differ by 0.004 % overall (relative L2); both are 0.7 % from exact arithmetic, the cost of 8-bit activations. The part of a prompt that the CPU computes: 0.7 % too |
| `tests/format_check.cpp`, all formats against ggml | random blocks and real blocks from two files: every value identical |
| `tests/gpu_check.cu`, expert kernels on the card | nine formats: every weight identical; fourteen layouts within 0.9 % (writing, all four ways of loading the experts) and 0.4 % (reading) of exact arithmetic, the cost of 8-bit activations; the 8-bit tensor-core prompt products within 0.7 %; the dense matrices in 4, 5 and 6 bits within 0.7 %; 88 experts fetched from RAM: every byte right |
| `tests/check_tokenizer.py` | 20,431 texts, 1.76 million tokens: identical to Mistral's `tekken.json` |
| `tests/check_pictures.py` | 240 pictures from 1 to 16,384 pixels a side, resized and cut up: the same sizes and pixels as `mistral_common` 2.0.0rc1 with OpenCV, apart from OpenCV's own rounding |
| `tests/check_chat.py` | 3,000 random conversations with tools, thinking and 2,152 pictures: identical to the model's template and to `mistral_common` |
| `tests/test_server.py` | 30 end-to-end tests against a stand-in engine |
| `tests/weights_check.cpp`, the model file reader | files made by the test read back exactly; 21,000 cut or damaged copies are refused or read, without one crash; all model files we have open |
| 8-bit against 16-bit K/V after 61,440 tokens | same first choice, 19 of the top 20 the same |

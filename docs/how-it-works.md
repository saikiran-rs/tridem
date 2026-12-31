# How it works

Mistral 5 Nano (NemoChonk-Nano-95B-A7B) is a mixture-of-experts model: 95B parameters, of which a token uses about 7B. Its Q8_K_XL
file is 58 GB. Three 12 GB cards hold 36 GB, so a good part has to stay in RAM. The usual answer, putting layers on cards one
after the other and leaving the rest to the CPU, makes every card wait for the others. Tridem is built around the opposite idea:
all cards and the CPU work on the same layer at the same time.

## Writing (decode)

- **Every dense matrix is split over all cards** (tensor parallel). Each layer needs two exchanges between the cards.
- **The exchange goes through pinned RAM.** GeForce cards have no peer-to-peer access, and calling the driver for a copy costs more
  than the copy. The cards write their partial sums into host-mapped memory and spin on flags there.
- **Experts are split by expert, not by layer.** Each card keeps whole experts; the most used ones start in VRAM (about half to 60 % of
  all 14,336, depending on the context in use). The rest are computed by the CPU straight from the GGUF's own 4-bit bytes while the cards
  compute theirs.
- **Experts keep the file's own format**, on the cards and in RAM: the model's 4-bit floats (MXFP4) in the larger files, IQ3_S, IQ3_XXS,
  Q3_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS or IQ1_S in the smaller ones, also mixed within one expert. Smaller experts mean that more of them fit in VRAM: 72 % with
  `UD-IQ3_XXS` against 59 % with `UD-Q8_K_XL`. The other weights keep the file's 4, 5 or 6 bits where it has them; everything else is stored in 8 bits.
- **The set in VRAM follows the conversation.** Experts the current text uses often are swapped in, in the background, against the coldest
  ones. No expert is skipped or approximated by this.
- **One card fetches while the CPU is busy:** when a step needs many experts from RAM, the card copies some of them over PCIe and computes them, while the CPU works on the rest. The card and the CPU decide from
  the same list which ones, so nothing has to be agreed on.
- **One card does not wait early:** the part of the layer that does not need the CPU's result runs before the card waits for it. With two or three cards the CPU has less to do, and both steps cost more than they saved.
- **CPU kernels** are int8 with float sums, for AVX-512 and AVX2. They use the same quantization as the GPU kernels.
- **Drafting:** the model's own MTP head guesses up to four tokens ahead and the next step checks them all at once. It stops where a further guess would cost more time than it saves; that limit is learned from
  the measured step times. When the text repeats an earlier part of the chat, the guesses come from there instead, up to seven at once. The sampling distribution stays the model's.

## Reading the prompt (prefill)

- The prompt goes through all layers in chunks of up to 12,288 tokens (10,496 with two cards, 8,192 with one, less when VRAM is short), as large matrix products on the tensor cores.
- Experts that live in RAM are uploaded over PCIe into VRAM borrowed from the expert pool, one layer ahead of the computation. Only as much is borrowed as this prompt needs. The
  borrowed experts come back afterwards in the background, while the answer has already started.
- Experts that only a few tokens of the chunk picked stay in RAM: the CPU computes them meanwhile, which costs less than the upload.
- The other large matrices are multiplied in 8 bits on the tensor cores.
- Experts are expanded to BF16 for this, MXFP4 with a 4 KiB lookup table per card.

## Context and conversations

- Keys and values are stored in 8 bits with one scale per 32 values: 680 bytes per token and attention layer. Only 8 of the model's 40
  layers are attention layers (plus one in the MTP head), so 262,144 tokens take 1.5 GiB on each card.
- All conversations share one pool of 64-token pages. The first 262,144 tokens live in VRAM; keys and values beyond that live in RAM
  and only the rows attention selected are fetched.
- The model also has a recurrent state, which cannot be cut back to an earlier token the way a K/V cache can. Tridem saves a checkpoint at
  the end of every prompt, so the next turn continues from there instead of reading the conversation again.
- A conversation that loses its slot is parked in RAM and comes back in a few milliseconds.

## Pictures

The vision tower runs on the first card only when a picture arrives. Its weights stream from RAM and its work space is the prompt's, so it
holds no VRAM while you only use text. On an RTX 3060 a 1024 x 1024 picture takes
about 2 s until the answer starts, the largest size (1540 x 1540, 3,080 tokens) about 10 s.

## What is specific to the RTX 3060

| Choice | Why on a 3060 | On other cards |
|---|---|---|
| All cards work on every layer | 360 GB/s of memory bandwidth per card is the limit; three together give 1,080 | helps any set of equal cards |
| Exchange through host memory | no peer-to-peer on GeForce | the same on all GeForce cards |
| FP16/BF16 inputs with FP32 sums on tensor cores | Ampere (sm_86) has no FP8 hardware | RTX 40/50 run it too, without using their FP8 units |
| gpu-unlock | GeForce runs exactly this kind of product at half rate | see [gpu-unlock](https://github.com/Zagitta/gpu-unlock) for supported cards |
| Pool sizes, chunk sizes, 280 MiB reserve | tuned for 12 GB | sizes are computed from free VRAM; the tuning is not |

## The server

A small Python server (tiktoken and pillow are its only dependencies) turns OpenAI-style requests into token ids and back. The engine
only sees ids. The chat format is written out by token id, so text in a message can never turn into a control token. The exact tokens of recent
replies are remembered: encoding a reply's text again can give other tokens, and then the engine would have to read the conversation again.

## The chat page and the terminal app

The server also hands out the chat page: a few static files, fonts included, without any outside resource. It talks to the same OpenAI address as every other client, keeps its chats and their
pictures in the browser, and shows the model's text as text, never as HTML. Pictures are made smaller in the browser first (1540 pixels at most, the largest size the model reads). The Details panel
reads `/status` while it is open: the speed of this chat and of the whole server, the load, temperature, power and memory of every card, the load and RAM of the computer, and the lifetime token counts. The engine tells the server once, at the start, how many experts each card holds; swapping keeps these numbers the same. If the server has a key, the page asks for it. Without a key, the server refuses requests that come from other web sites.

The lifetime counts are three numbers in one small file, written after every request. Input is what the engine really read, cached input what it continued from an earlier turn, output what it
wrote. In `/status`, `prompt` is the first two together. A request that is stopped while its prompt is read counts as far as it came.

The terminal app is separate from both. It looks at the cards, the free RAM and Docker, estimates what each model file needs, and starts the container. After that it only reads `/status`, so it
can be closed, or watch a Tridem on another computer.

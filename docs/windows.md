# Windows: where it stands and what is left

**Tridem runs on Windows 11 through its app and Docker Desktop (2026-12-28), tested on one PC:** `tridem.bat` from a fresh folder, the setup screen, building the image, a model download, start, chat, tools, a 70,000-token prompt, pictures, stop, closing and opening the app, an update of the folder, and a restart of Docker Desktop, after which Tridem starts again by itself.

Measured on an RTX 3080 10 GB with a Ryzen 5 5600X and 64 GB of RAM: **40 to 43 tokens/s** with the 4-bit file (39.8 set up by hand, 42.6 through Docker Desktop, one run each), and 21 with the 3-bit file, set up by hand. Both read prompts at about 1,200 to 1,560 tokens/s.
All numbers: [benchmarks.md](benchmarks.md#a-windows-gaming-pc).

Windows itself needs about 12 GB of RAM and 1 GB of VRAM. So, with one card:

| RAM | |
|---|---|
| 32 GB | no: even the 2-bit file needs more than is left |
| 64 GB | the 4-bit file just fits when Docker may use 50 GB: Tridem used 46.9 GiB, or 47.6 with pictures, of the 48 it can have, and about 3 GB stay free for Windows. The 3-bit file leaves 11 GB free. The 8-bit file was not tried |

Tridem keeps its share of the model in one block of RAM that is locked for the card, and Windows limits how much a program may lock. `tests/locked_ram.py` measures it.
Measured on Windows 11 with 64 GB and an RTX 3080 (2026-12-28): one block of **47 GB**, enough for the 3-bit file. Copies to the card run at 20 GB/s from locked RAM and at 5 GB/s
from normal RAM. Inside WSL 2, which Docker Desktop uses, one block of **42 GB** worked after raising WSL's memory to 48 GB; by default WSL gets half of the RAM, and 26 GB
was all the test could try there. With 50 GB for WSL, Tridem locked the 43.7 GiB of the 4-bit file. Do not give WSL nearly all of the RAM: with 58 of 64 GB the test hung.

## To do

First try, on a PC with 64 GB and a 12 GB card:

- [x] `tests/locked_ram.py` in Windows itself
- [x] `tests/locked_ram.py` in WSL 2
- [x] `tridem.bat` from a fresh folder: Python check, first start, setup screen, image build, model download
- [x] a chat, a picture, a long prompt and a restart, with the 3-bit file
- [x] measure writing and reading speed, loading time and RAM

Then, by what that shows:

- [ ] Engine: use normal RAM when Windows does not lock enough, with a small locked buffer for copies to the card
- [ ] App: offer to raise Docker's memory limit (`.wslconfig`), after asking
- [ ] Engine: read the model file in order while loading. From a Windows hard disk, the scattered 64 KB reads of WSL 2 came to 10 MB/s, over an hour for the 3-bit file; the same disk reads 80 to 147 MB/s in order.
      Until then: keep the model on an SSD
- [ ] App: keep the model files in a Docker volume, if an SSD is slow through a Windows folder as well
- [ ] App: count what Windows itself needs, in RAM and in VRAM, before it says that a file fits
- [ ] App: remove what old builds leave behind. Four builds filled 22 GB; `docker builder prune` frees it
- [ ] Engine: read the token table from the file as needed. It is unpacked to 1.5 GiB of locked RAM now, though only the rows of the current tokens are read

Later:

- [ ] PCs with 32 GB: rarely used experts stay on the SSD
- [ ] A Windows program without Docker

Done:

- [x] The files keep Linux line endings on Windows
- [x] `tridem.bat` finds a Python that is installed but not on the search path
- [x] App: settings for 10 GB cards (131,072 tokens of context, used together; prompts read 2,048 tokens at a time), and the 4-bit file in its list
- [x] App: says exactly how much memory Docker should get and what to write into `.wslconfig`; after "Look again" the suggestion follows
- [x] App: downloads the finished image of a release, 0.9 GB, instead of building it with a 5 GB download and 18 GB on the disk
- [x] App: after a change to the files it builds the image again
- [x] Server: when the RAM runs out while the model loads, it says so and stops trying; before, it loaded again and again without a word
- [x] Engine: ends when a buffer cannot be made at the end of loading; before, it hung and the app said "loading" forever (on Linux too)
- [x] The app's packages are pinned and install on Windows (Python 3.10 to 3.14; checked by installing them for Windows from Linux)

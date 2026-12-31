# Speeds on different computers

Every row comes from the same test, `tests/bench.py`, so the rows can be compared. The fastest writer is on top; the date links to the full result.

<!-- table: python tests/bench.py table -->

| Cards | Computer | File | Writing, average / at its best | Reading 8K / 16K / 93K | Several chats, together | RAM used | Measured |
|---|---|---|---:|---:|---:|---:|---|
| 3x RTX 3060 12 GB, gpu-unlock | i9-7920X, 96 GB (8x DDR4-3200, 4 channels), Ubuntu 26.04.1 LTS | UD-Q8_K_XL | 129 / 141 | 3,287 / 3,230 / 2,796 | 209 in 4 chats | 48.0 GiB | [2026-12-31](2026-12-31-3x-rtx-3060-12-gb-ud-q8_k_xl.json), saikiran-rs |
| 1x RTX 3060 12 GB, gpu-unlock | i9-7920X, 96 GB (8x DDR4-3200, 4 channels), Ubuntu 26.04.1 LTS | UD-Q8_K_XL | 68 / 82 | 2,201 / 2,117 / 1,873 | 84 in 2 chats | 48.2 GiB | [2026-12-31](2026-12-31-1x-rtx-3060-12-gb-ud-q8_k_xl.json), saikiran-rs |

<!-- end of the table -->

"At its best" is the fastest 5 seconds of an answer. Both writing speeds are the mean of three answers. A dash means that the context or the number of chats was too small for that part. The speeds in [benchmarks.md](../benchmarks.md) come from longer answers and are a little higher.

## Measure your computer

1. Start Tridem with the options you normally use. Close whatever else uses the cards, and let nobody else use Tridem during the test.
2. In the `tridem` folder, with Python 3.10 or newer:

   ```bash
   python3 tests/bench.py --ram "2x DDR5-5600"
   ```

   On Windows: `python tests\bench.py --ram "2x DDR5-5600"`. `--ram` is the number of memory sticks and their speed; the script cannot see them and they matter for writing. If you set a key, put it into the variable `TRIDEM_API_KEY` first.
3. After two to four minutes, or longer on a slow computer, it prints your row and writes one file into this folder.

Run it on the computer that runs Tridem. From another one it works too, but the driver, the PCIe slots and the system stay unknown.

The file holds the cards, CPU, memory, system, settings and speeds. It has no user or computer names, addresses or keys, and the script sends nothing anywhere.

## Share it

- **With a pull request:** `python3 tests/bench.py table` puts your row into the table above. Commit your file and this page, nothing else. `--by NAME` puts your name into the row.
- **Without Git:** paste the contents of the file into a [hardware report](https://github.com/saikiran-rs/tridem/issues/new?template=hardware.yml).

Slow results are as welcome as fast ones. The files stay as the script wrote them: no edited numbers, and no estimates.

## What the test does

This is standard 1. The work is always the same, and no option changes it.

| Part | Work | Result |
|---|---|---|
| Writing | three coding requests, one after the other: a snake game, a flappy bird game and a file organizer. Thinking level max, up to 3,000 tokens each, the model's own sampling, seed 1 | the average of each answer after its first token, and its fastest 5 seconds |
| Reading | about 8,000, 16,000 and 93,000 tokens of text that is new every time, with three codes hidden in each | tokens per second; the answer must have all three codes |
| Several chats | as many chats as the server takes at once, 600 tokens each | all tokens together divided by the whole time |

A result does not count, and the file gets the ending `.wrong`, when a code is missing, when a text came from the cache, when other requests ran at the same time or when Tridem started again during the test.

If the work ever has to change, it becomes standard 2 with its own table.

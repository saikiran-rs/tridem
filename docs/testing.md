# Testing a change

The README is the promise: every way to run Tridem that it describes must work for somebody who has only the README. Three kinds of tests keep it that way.

| | When | Needs |
|---|---|---|
| **Quick tests** | every change; GitHub runs them for every pull request | nothing special, two minutes |
| **The ways a change touches** | before that pull request is merged | cards and a model file |
| **All ways** | before a release | the same |

## Quick tests

With Python 3.11 or newer (the terminal app alone runs with 3.10 too):

```bash
python3 -m venv ~/tridem-tests && ~/tridem-tests/bin/pip install -r app/requirements.txt -r server/requirements.txt       # once
export TRIDEM_TEST_GGUF=model.gguf                 # any model file, or only its first 24 MB: the tests need the vocabulary in it

~/tridem-tests/bin/python tests/test_ways.py       # the six ways to run Tridem
~/tridem-tests/bin/python tests/test_app.py        # the terminal app
~/tridem-tests/bin/python tests/test_server.py     # the server
~/tridem-tests/bin/python tests/test_run.py        # docker/run.sh
~/tridem-tests/bin/python tests/test_bench.py      # the speed test and the results in docs/results
```

`test_ways.py` takes the commands out of the README and runs them as they stand, from `git clone` to an answer. Stand-ins take the place of Docker, the engine, Hugging Face and the cards, so a wrong command, a renamed option, a wrong file pattern or a missing file fails here.
What it cannot see: whether the image really builds, whether the engine is right, and whether real downloads and cards work. That is the next part.

## The ways to run Tridem, with cards

`python tests/ways.py` lists them and says which ones have to be tested again. Each way is tied to the files and README sections it uses: change `docker/run.sh` and the ways with Docker are due, change `engine/` or `server/` and all of them are.

For each way that is due:

1. Start clean: a new user with an empty home folder, and no Tridem image or container left from before.
2. `python tests/ways.py show 3` says what the way covers. Follow the README word for word. Whatever you have to know or guess beyond it is a mistake in the README; fix that too.
3. With Tridem running, `python tests/live.py --out result.json` checks the answers: short, streamed, tool and JSON answers, 10,000 and 50,000 tokens of text, pictures, and everything at the same time. The key goes into `TRIDEM_API_KEY`.
4. `python tests/ways.py done 3 result.json` writes it into `tests/ways.json`. Commit that file with the change.

A downloaded model file can be kept and put into the folder once the download has started; the program checks it like a fresh one.

Speed is a separate matter: `tests/bench.py` measures it, see [results](results/README.md).

## A release

1. The pull request for it sets the new number in `server/tridem_server/__init__.py`. All ways are tested with it.
2. The tag, for example `v0.1.1`, starts `.github/workflows/image.yml`. It builds the image on GitHub and publishes it as `ghcr.io/saikiran-rs/tridem` with three names: the number, `latest` and `sources-...`, the fingerprint of the files it was made from.
   The terminal app looks for the last one, so it never takes an image of other files; without one it builds the image itself.
3. Start Tridem once with the published image and run `tests/live.py`. Then publish the release.

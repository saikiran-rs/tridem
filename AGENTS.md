# For coding agents

Read this before you change this repository or prepare an issue or a pull request for it. [CONTRIBUTING.md](CONTRIBUTING.md) has the steps; this page has the rules.

| Folder | What is in it |
|---|---|
| `engine/` | the engine, C++ and CUDA: [docs/how-it-works.md](docs/how-it-works.md) |
| `server/` | the API and the chat page, Python |
| `app/` | the terminal app, Python |
| `docker/` | the image and `run.sh` |
| `tests/` | [docs/testing.md](docs/testing.md) |
| `docs/results/` | speeds of different computers, written by `tests/bench.py` |

## Rules

1. **Write only what you saw.** Speeds, test results, hardware and error messages come from a run that took place. If you could not run something, say so in one line.
2. **Speeds come from `tests/bench.py` and nothing else.** Leave its files as they are, and let `python3 tests/bench.py table` write the table.
3. **Ask before you use the cards.** Building, starting Tridem and measuring load the whole computer for minutes. Somebody may be using it.
4. **One subject for each pull request,** with as few changed lines as it needs. No reformatting, no new helper files, no new packages without asking.
5. **Bigger than a small fix?** Open an issue first and wait for an answer.
6. **No code from other projects** unless the pull request names the project and its license. [CONTRIBUTING.md](CONTRIBUTING.md#code-from-elsewhere) says which licenses fit.
7. **No keys, user names, private paths or addresses** in code, results, logs or text.
8. **Changed what people see or type?** Change the README too, in short and simple English.

## Before the pull request

1. Run the [quick tests](docs/testing.md#quick-tests). They need no graphics card.
2. Run `python3 tests/ways.py`. It lists the ways to run Tridem that need a new test with cards.
3. Give the person you work for the complete diff to read. They open the pull request and answer the questions.
4. Fill in [the template](.github/pull_request_template.md). `gh pr create --body` leaves it out, so copy its headings. The text describes the finished change, not the way there.

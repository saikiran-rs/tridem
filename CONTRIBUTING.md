# Contributing

Thank you for helping. You do not have to write code for it.

## Without code

- **Measure your computer.** We have only a few machines. Speeds from RTX 40 and 50 cards, real 8 GB cards, four cards and Windows help most. One command does it: [docs/results](docs/results/README.md#measure-your-computer).
- **Something in the README did not work?** That is a bug, also when you found a way around it: [bug report](https://github.com/saikiran-rs/tridem/issues/new?template=bug.yml).
- **A security problem** goes to a [private report](SECURITY.md), not into an issue.

## With code

For anything bigger than a small fix, open an issue first, so that nobody does the work twice.

1. Fork the repository, make a branch, and keep each pull request to one subject.
2. Run the quick tests. They need no graphics card and take about two minutes: [docs/testing.md](docs/testing.md#quick-tests). GitHub runs them for the pull request too.
3. Run `python tests/ways.py`. It lists the ways to run Tridem that your change touches. If you have the cards, test those as [docs/testing.md](docs/testing.md#the-ways-to-run-tridem-with-cards) describes and commit `tests/ways.json`. If not, say so in the pull request and we test them.
4. Changed what people see or type? Change the README in the same pull request.

`main` changes only through pull requests, and a maintainer merges them.

### Share your speeds

A pull request with a result holds two files: the one that `tests/bench.py` wrote and the table. [docs/results](docs/results/README.md#share-it) has the steps. Keep it apart from changes to the code. The quick tests check the file.

### Make it faster

A change that should make Tridem faster needs runs from before and after, on the same computer with the same model file and options. Take at least two of each, in turn: before, after, after, before.

```bash
python3 tests/bench.py --out before        # with the old version running; then --out after with the new one
python3 tests/bench.py compare --before before/*.json --after after/*.json
```

Put the table it prints into the pull request, also when a part became slower.

### With a coding agent

Agents are welcome, and [AGENTS.md](AGENTS.md) is written for them. You open the pull request, so read every line of it first and be ready to explain it. Numbers and test results come from runs that took place.

### Code from elsewhere

- Write it yourself, or say in the pull request where it comes from and under which license. We can only take code whose license fits the [MIT license](LICENSE); its notice goes into [NOTICE](NOTICE).
- New Python packages are pinned with checksums (`requirements.in`, `requirements.txt`). Please ask before adding one.

By opening a pull request you agree that your work is published under the MIT license of this project.

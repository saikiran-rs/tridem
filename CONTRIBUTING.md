# Contributing

Thank you for helping. You do not have to write code for it.

## Without code

- **Tell us how it runs on your computer.** We measured only a few machines. Speeds from RTX 40 and 50 cards, real 8 GB cards, four cards and Windows help most: [hardware report](https://github.com/saikiran-rs/tridem/issues/new?template=hardware.yml).
- **Something in the README did not work?** That is a bug, also when you found a way around it: [bug report](https://github.com/saikiran-rs/tridem/issues/new?template=bug.yml).
- **A security problem** goes to a [private report](SECURITY.md), not into an issue.

## With code

For anything bigger than a small fix, open an issue first, so that nobody does the work twice.

1. Fork the repository, make a branch, and keep each pull request to one subject.
2. Run the quick tests. They need no graphics card and take about two minutes: [docs/testing.md](docs/testing.md#quick-tests). GitHub runs them for the pull request too.
3. Run `python tests/ways.py`. It lists the ways to run Tridem that your change touches. If you have the cards, test those as [docs/testing.md](docs/testing.md#the-ways-to-run-tridem-with-cards) describes and commit `tests/ways.json`. If not, say so in the pull request and we test them.
4. Changed what people see or type? Change the README in the same pull request.

`main` changes only through pull requests, and a maintainer merges them.

### Speed

A change that should make Tridem faster needs numbers from before and after: same computer, same model file, same prompts, several runs in turn. Say how you measured. [docs/benchmarks.md](docs/benchmarks.md) shows how we do it.

### Code from elsewhere

- Write it yourself, or say in the pull request where it comes from and under which license. We can only take code whose license fits the [MIT license](LICENSE); its notice goes into [NOTICE](NOTICE).
- New Python packages are pinned with checksums (`requirements.in`, `requirements.txt`). Please ask before adding one.

By opening a pull request you agree that your work is published under the MIT license of this project.

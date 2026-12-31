# Security

## Report a problem privately

Please do not open a public issue for a security problem. Use **[Report a vulnerability](https://github.com/saikiran-rs/tridem/security/advisories/new)** (also in the "Security" tab): only the maintainers can read it. You need a GitHub account.

Helpful to know:

- what somebody could do with it, and what they need for it (the same computer, the same network, a web page you open, a model file you load)
- the steps to see it, as short as possible
- the version (`git rev-parse --short HEAD`), and how Tridem was started

Leave out real API keys and private chats. We answer in the report, fix the problem, and name you in the notes if you like. There is no bounty.

## Which version gets fixes

The newest one, the `main` branch.

## What counts

- Getting answers, `/status` or chats without the key although Tridem was started with one.
- Another web site using your Tridem through your browser.
- A request, a picture or a model file that runs code or reads files on your computer.
- The running server connecting to anything by itself.
- The key showing up in a log, a command line or an error message.

These are known and [described in the README](README.md#security-and-downloads): without a key, `--host 0.0.0.0` lets everyone in your network use the model; the connection is plain HTTP; the browser keeps the key and your chats unencrypted.

A request that only makes Tridem slow or stops it is a normal bug: please open an issue, unless it works without the key.

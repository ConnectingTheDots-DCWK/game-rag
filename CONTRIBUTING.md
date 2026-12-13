# Contributing

Thank you for helping. This file is how the repository works; the
[Code of Conduct](CODE_OF_CONDUCT.md) is how we work together.

## Setting up

```sh
mise trust && mise install        # trufflehog, pre-commit, cargo-deny at their pins (mise.toml)
pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type commit-msg
cargo test --workspace            # rustup installs the pinned toolchain on first run
```

Rust is pinned in `rust-toolchain.toml`; every other tool in `mise.toml`.
Without mise, install the versions that file names by hand.

**A commit** checks whitespace, scans for secrets, and, when Rust changed,
runs rustfmt, clippy and the tests: seconds. **A push** runs
`bash tool/check.sh`, everything CI runs: docs, the wasm build, the benches
compiling, cargo-deny. CI runs the same on every pull request.

## Making a change

1. **Open or find an issue first** for anything bigger than a typo, so the
   approach is agreed before the code is written. Design questions are
   *Research* issues and end in an ADR (`docs/adrs/`).
2. **Branch from `main`**, named as the org convention says:
   `bugfix/empty-query`, `feature/npc-knowledge-filter`.
3. **A test that fails without your change.** Break the line it guards and
   watch it go red before trusting it.
4. **Retrieval changes come with numbers.** Run the relevant suite before
   and after (`game-rag-testbed score`) and put both in the pull request. A
   hot-path change comes with a criterion comparison
   (`cargo bench -- --save-baseline before`, then `--baseline before`).
5. **Commit subjects and pull request titles follow the org convention**
   ([ctd_harness `context/core.md`](https://github.com/ConnectingTheDots-DCWK/ctd_harness/blob/main/context/core.md));
   the commit-msg hook checks it.
6. **`CHANGELOG.md`**, under *Unreleased*, for anything a user would notice.

## Labels

Every issue gets a **Type**, a **P1–P4** priority and one or more
**Department**s at triage, then moves through **Status** labels. The
taxonomy lives in `.github/labels.json`; the harness's `ctd-sync-labels`
applies it.

## Licence

By contributing you agree that your contribution is dual licensed under
MIT OR Apache-2.0, as the README states, without additional terms.

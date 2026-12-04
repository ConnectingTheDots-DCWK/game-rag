# game-rag

Retrieval-augmented generation tailored for games, in Rust.

A language model inside a game has to be told what is true *in this world,
right now, from this character's point of view*: the lore, the quest log,
what the player did three hours ago, what this NPC could plausibly know.
`game-rag` is the retrieval half of that — built to run inside a game
process, on the player's machine or in the browser, within a frame budget.

> **Status: pre-alpha.** The repository is scaffolded; requirements and
> architecture are being designed in the open. Nothing here is usable yet.

It is developed as part of [Ripple Effect](https://ripplefx.app), a branching
narrative tool, and is published standalone so any engine can use it.

## Layout

| | |
| --- | --- |
| `crates/game-rag` | The library. |
| `crates/game-rag-bake` | Bakes a game's documents into packs before it ships: Markdown chunked with docling, embedded with ONNX on the CPU. |
| `crates/game-rag-eval` | Retrieval accuracy: suites of judged queries, and recall, precision, MRR and nDCG over a retriever's runs. Usable on your own game's data. |
| `crates/game-rag-testbed` | The harness that runs the two over `testbed/`. Not published. |
| `testbed/` | Corpora, judged query suites and reference runs. See its README. |
| `docs/adrs/` | Architecture decisions, and why. |

## Measuring it

```sh
# accuracy: answer a suite through game-rag and score it (needs the model)
cargo run --release -p game-rag-testbed -- run testbed/suites/elsenmar.en.json
# or score a run file any retriever wrote
cargo run -p game-rag-testbed -- score testbed/suites/sample.json testbed/runs/sample-oracle.json

# performance: criterion benchmarks, reports in target/criterion/
cargo bench -p game-rag

# the end-to-end example: two characters, one question (needs the model)
bash tool/fetch_model.sh
cargo run -p game-rag --example quickstart --features onnx,templates
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: `mise install`, install the
hooks, and `bash tool/check.sh` passes before you push.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this crate by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.

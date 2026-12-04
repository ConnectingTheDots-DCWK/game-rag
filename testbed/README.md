# testbed

The data accuracy is measured on. Code lives in `crates/game-rag-testbed`
(the harness) and `crates/game-rag-eval` (the metrics); this folder holds
only what they read.

| | |
| --- | --- |
| `corpora/<name>/` | A game's knowledge as its authors keep it. `sample/` is one Markdown file per document, its id the file stem. `elsenmar/` is a Ripple Effect project folder, unchanged (its `NOTICE.md` says where it came from and what was left out). How a corpus becomes documents is the bake step's job ([ADR](../docs/adrs/content-is-baked-before-the-game-ships.md)): each corpus has bake manifests beside it (`manifest*.json`, one per locale), written by `game-rag-testbed manifests` — regenerate them, don't edit them. |
| `suites/<name>.json` | Queries with graded relevance judgements against one corpus — the `Suite` type in `game-rag-eval`. Grade `2` is *answers it*, `1` is *useful context*, `0` or absent is *not relevant*. |
| `runs/<name>.json` | A retriever's answers: query id to ranked document ids. Only reference runs are committed (an oracle, a baseline); a run you are iterating on stays local. |

```sh
cargo run -p game-rag-testbed -- score testbed/suites/sample.json testbed/runs/sample-oracle.json
```

`sample` is four documents and three queries, original content made for
this repository. It exists so the harness has something to run on and is
not a benchmark: a number on it means nothing. A suite worth quoting has
dozens of queries, written by someone who did not write the retriever, and
covers what games actually ask — who knows what, what happened earlier in
this playthrough, what is true *now* given world state.

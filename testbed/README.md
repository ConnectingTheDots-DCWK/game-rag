# testbed

The data accuracy is measured on. Code lives in `crates/game-rag-testbed`
(the harness) and `crates/game-rag-eval` (the metrics); this folder holds
only what they read.

| | |
| --- | --- |
| `corpora/<name>/` | A game's knowledge, one document per file, its id the file stem. Plain Markdown for now; the format a real corpus needs (structured entities, quest state, dialogue trees, per-NPC knowledge) is an open design question and this will change with it. |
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

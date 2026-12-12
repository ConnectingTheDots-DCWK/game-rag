# game-rag

Retrieval-augmented generation for games, in Rust. Part of Ripple Effect
(`../ripple_effect`, whose conventions this repository follows) and published
standalone, MIT OR Apache-2.0, at `ConnectingTheDots-DCWK/game-rag`.

**Status:** pre-alpha, unpublished. The runtime works end to end (bake,
scopes, scored retrieval with a story-time filter, a prompt within its
token budget) and is measured for memory, latency and recall
(`docs/research/`). Next is the interop with Ripple Effect. Decisions
land as ADRs in `docs/adrs/` — read them before changing what they
decide.

## Layout

| | |
| --- | --- |
| `crates/game-rag` | The library. `benches/` (criterion, performance) and `examples/`. Must build for `wasm32-unknown-unknown`: no threads, filesystem or clock in the core without a feature gate. |
| `crates/game-rag-bake` | Manifest → docling chunks → ONNX embeddings → pack; library plus the `game-rag-bake` CLI. Native only. |
| `crates/game-rag-eval` | Accuracy metrics and the `Suite`/`Run` formats. Knows nothing about how retrieval works — it compares ids. Published, so users can evaluate on their own game data. Must build for wasm too. |
| `crates/game-rag-testbed` | The harness binary over `testbed/`: `run` answers a suite through game-rag (baking its corpus into `.cache/packs/`), `score` judges any run file, `manifests` regenerates the corpora's bake manifests. `publish = false`. Only binaries print: this one and `game-rag-bake`'s CLI. |
| `testbed/` | Corpora, suites (judged queries), reference runs. Its README defines the grades. |
| `docs/reference/` | What a tool or an exporter needs exactly: `manifest.md`, every bake manifest field and every `check` diagnostic. Update it with the manifest. |
| `docs/guides/` | For the people writing a game's lore. `writing-lore.md` turns the research into guidelines, each marked measured, by design or untested: update it when a finding changes. |
| `docs/research/` | Investigations behind decisions: a script per question plus its findings. Scripts download their data into a git-ignored `.cache/`; downloaded data is never committed. |
| `tool/` | `check.sh` (everything CI runs), `fetch_model.sh` (the default embedding model, multilingual-e5-small quantised to int8, into `.cache/models/`, digest-checked; `f32` for the original), `hook.sh` (PATH for git hooks), `labels.sh` (applies `.github/labels.json`), `mise_pin.sh`, the secret scan. |

## Working here

- `bash tool/check.sh` is the definition of green; `quick` for fmt + clippy +
  tests. CI (`.github/workflows/ci.yml`) runs the same steps — change both
  together.
- Rust 1.98.0 is pinned in `rust-toolchain.toml`, matching Ripple Effect's;
  other tools in `mise.toml` (`mise trust && mise install`).
- Workspace lints are Ripple's (clippy pedantic with the same allows) plus
  `missing_docs`, `unreachable_pub` and no `print_*`/`exit` in libraries.
- Shared dependency versions go in `[workspace.dependencies]`, once.
  `deny.toml` allows permissive licences only: a game under any licence must
  be able to link this.
- Comments say **why**, in sentences — the decision and what it paid for —
  not what the next line does.

## Tests and measurements

- A test has to be able to fail: break the line it guards and watch it go
  red. Don't test serde, std or Cargo.
- A retrieval change is judged on a suite (`game-rag-testbed run`), with
  before and after numbers; a hot-path change on a criterion baseline.
  `testbed/suites/sample.json` is a smoke test, not a benchmark — never
  quote a number from it.
- Metric conventions follow `trec_eval` (documented in
  `crates/game-rag-eval/src/metrics.rs`); don't change one without an ADR.

## Git

- `main` is the default branch; work on a branch named for what it does.
- Commit messages say what is true afterwards, as a sentence, with the
  issue: *A query with no hits returns an empty context (#12)*.
- Labels: `.github/labels.json` is the taxonomy (Type, P1–P4, Status,
  Department, Package); Dependabot and the issue templates refer to names in
  it.

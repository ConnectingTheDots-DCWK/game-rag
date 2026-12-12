# game-rag

Retrieval-augmented generation tailored for games, in Rust.

A language model inside a game has to be told what is true *in this world,
right now, from this character's point of view*: the lore, the quest log,
what the player did three hours ago, what this NPC could plausibly know.
`game-rag` is the retrieval half of that — built to run inside a game
process, on the player's machine or in the browser, within a frame budget.

> **Status: pre-alpha (0.1 bootstrap).** The whole path works end to end:
> bake, then scopes, then scored retrieval, then a prompt within its token
> budget. Tests and a measured baseline back it. The API will still change,
> and the default weights are untuned (see [Measuring it](#measuring-it)).

It is developed as part of [Ripple Effect](https://ripplefx.app), a branching
narrative tool, and is published standalone so any engine can use it.

## What a game needs that generic RAG does not give it

Most RAG libraries assume a server, one shared index, a GPU and a chatbot.
A game has none of those. game-rag is built around how a game uses
retrieval instead; the reasons behind each choice are recorded in
[`docs/adrs/`](docs/adrs/).

**It never calls a model.** game-rag returns context, scored and explained.
It does not generate, and it has no API client. Your game owns the language
model: local or remote, any provider, any runtime. Retrieval never waits on
a network or a model. [ADR](docs/adrs/game-rag-never-calls-a-model.md)

**Content is baked before the game ships.** `game-rag-bake` turns a manifest
of documents into a pack at build time:
- Each document is Markdown, with its id, title, importance, story time and
  links.
- Bake splits the documents into chunks with docling and computes their
  embeddings (the vectors used for similarity search).
- The player's machine never chunks or embeds lore, so the first
  conversation costs no more than the hundredth.

Packs record the embedding model's digest, so a pack baked with another
model is refused rather than silently compared.
[ADR](docs/adrs/content-is-baked-before-the-game-ships.md)

**Your engine owns the bytes.** A pack is opened from bytes the host supplies.
They can come from an asset bundle, a memory-mapped file, or a download. The
core never touches the filesystem, threads or the clock, so it builds for
`wasm32-unknown-unknown`.
[ADR](docs/adrs/a-pack-is-read-from-bytes-the-host-owns.md)

**Characters know different things.** Each consumer of retrieval, such as an
NPC, a narrator or a quest system, gets a **scope** with two layers:
- *accessible*: what the character may know.
- *loaded*: what it has in mind right now.

You change both incrementally, by document id: grant and revoke, load and
unload. The cost is proportional to the documents named, so a game can
follow its state every frame. Many scopes run side by side over one shared,
reference-counted pool, so ten villagers who know the village store it once.

A search only ever returns what its scope has loaded. That invariant is the
point of the design, so it is checked several ways:
- property tests over random operation sequences;
- statistics taken only from the scope's own documents, so a document a
  character cannot see does not even shift its scores;
- an accuracy testbed that fails any run that leaks.

[ADR](docs/adrs/selection-is-by-document-id.md)

**"Trying to remember."** A retrieval also reports accessible documents that
look relevant but are not loaded. With that, your game can load them for the
next turn, or let the character say *"I know something about the old
tunnel… give me a moment."* It does this instead of hallucinating, or
silently knowing nothing.
[ADR](docs/adrs/a-scope-knows-what-it-has-not-loaded.md)

**Scoring knows it is in a game.** A hit is ranked on more than similarity:
- **Relevance:** dense similarity plus BM25 keyword matching.
- **Importance:** how much a document matters, set per document.
- **Story time:** recent events rank above old ones, and future ones never
  leak in.
- **Novelty:** a character does not repeat what it just said.
- **Boosts:** per-query weights from your game, such as the active quest or
  the current location.
- **Links:** a hit pulls in a linked document's best chunk, if the scope
  has it loaded.

Every hit carries an `Explanation` of each term, for debugging a character's
odd answer. Weights can be set per scope and per query, and the scorer is a
trait you can replace.
[ADR](docs/adrs/scoring-is-game-aware.md)

**The GPU is the game's.** Retrieval runs on the CPU and in system RAM, under
a byte budget the host sets (512 MiB by default). Documents no scope holds
are evicted, least recently released first. The loaded set is searched
exactly over i8 vectors, not with an approximate index, because a scope's
mask is often a small slice of the pool. Times for that search, with
everything loaded and with 5% of the pool loaded:

| Pool | All loaded | 5% loaded |
| --- | --- | --- |
| 10k chunks | ~0.2 ms | ~20 µs |
| 100k chunks | ~2 ms | ~0.1 ms |

The ONNX embedder for queries runs on the CPU too.
[ADR](docs/adrs/retrieval-runs-on-the-cpu-in-system-ram.md),
[ADR](docs/adrs/the-loaded-set-is-searched-exactly.md),
[ADR](docs/adrs/embeddings-are-onnx-on-the-cpu.md)

**Multilingual.** The default model is multilingual-e5-small, quantised to int8. Packs are baked
one per locale, because the measurements say so: Italian questions over
Italian text retrieve as well as English over English, while Italian over
English text loses a third.

**Prompts within a budget (optional).** With the `templates` feature,
`Format` renders a retrieval through minijinja templates you can replace. It
fits the prompt to a token budget by dropping the weakest hits first, and
counts tokens with your generating model's own tokenizer or an estimate. It
returns what it kept, which you pass to `mark_used` for novelty.

**Low-level by design.** The crate is a Rust library meant to sit under an
engine plugin or a persona system. The core keeps no global state, takes no
locks and starts no threads: `&mut` changes a scope, and `&self` searches
it. (The opt-in ONNX embedder has its own thread pool.)

```rust
let mut rag = Rag::new();
rag.open_pack(Pack::from_bytes(bytes_from_your_asset_system)?)?;

let smith = rag.create_scope();
rag.grant(smith, &[forge, starsilver, tunnel])?; // what Orsa may know
rag.load(smith, &[forge, starsilver])?;          // what she has in mind

let r = rag.retrieve_text(&mut embedder, smith, "Is there another way into the mine?", 4)?;
// r.hits: scored, explained chunks from forge and starsilver only.
// r.unreached: [tunnel], so load it, or let her try to remember.
let prompt = Format::default().render(&rag, &r, &[], 400, &Estimate)?;
rag.mark_used(smith, &prompt.used)?;
```

[`crates/game-rag/examples/quickstart.rs`](crates/game-rag/examples/quickstart.rs)
runs this whole path for two characters.

## Layout

| | |
| --- | --- |
| `crates/game-rag` | The library. Features: `onnx` (the query embedder), `templates` (prompt formatting), `tokenizer` (exact token counts). |
| `crates/game-rag-bake` | Bakes a game's documents into packs before it ships: Markdown chunked with docling, embedded with ONNX on the CPU. |
| `crates/game-rag-eval` | Retrieval accuracy: suites of judged queries, scored as Hit Rate, MRR, nDCG, Recall and Leak Rate, with a 95% interval on MRR. Usable on your own game's data. |
| `crates/game-rag-testbed` | The harness that runs the two over `testbed/`. Not published. |
| `testbed/` | Corpora, judged query suites and reference runs. See its README. |
| `docs/adrs/` | Architecture decisions, and why. |
| `docs/reference/` | [The bake manifest](docs/reference/manifest.md): every field, and every diagnostic `game-rag-bake check` reports. |
| `docs/guides/` | For people writing a game's lore: [writing lore a character can be asked about](docs/guides/writing-lore.md), from what the suites measured. |

## Measuring it

Accuracy is judged on suites of graded questions, and every change to
retrieval is reported as before and after numbers. The first results are in
[`docs/research/bootstrap-baseline/`](docs/research/bootstrap-baseline/).
They come from a small Elsenmar suite, in English, in Italian, and as
Italian questions over English text. They compare the f32 model with the
int8 one, and sweep the scoring weights. No run has ever leaked.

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

# Changelog

Every change a user of the crates would notice, newest first. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [Semantic Versioning](https://semver.org/); before 1.0, a minor
version may break the API.

## Unreleased

### Changed

- `game-rag-bake`: a bake runs `check`'s checks first and refuses on the
  first error as `BakeError::Invalid`, before embedding anything. That
  replaces `BakeError::Convert`, `Empty` and `Period`, and a document's
  unreadable source is now `Invalid` rather than `Io`. A backwards
  interval or a duplicate id is caught here, not when the pack is read.

- `game-rag`: the pool reads chunk text from the pack instead of holding
  a copy, as it already did for the f32 vectors. A chunk costs the pool
  1.1 KB instead of 1.9 KB: 67 MB instead of 112 MB for SCP's 63k
  chunks. The budget no longer counts text, so the same budget holds
  more documents. Retrieval and loading are as fast.
- `game-rag`: `Pack::from_bytes` keeps the bytes it is given instead of
  copying them, and takes anything that gives a byte slice, a memory-mapped
  file included. A `Vec` is no longer copied on opening, which held a
  pack twice: over 63k chunks, 169 MB of the heap's 351 MB peak. A mapped
  pack is in file pages, not the process's own memory: 173 MB of it
  instead of 342.
- `game-rag`: `OnnxEmbedder` turns off ONNX Runtime's thread spinning. With
  more than one thread, the pool spun about 20 ms on every thread after
  each question, burning CPU a game's own threads wanted (77 ms for a
  7 ms question at 4 threads). A question is now 0.4-1.2 ms slower on an
  idle CPU, a bake no slower. A game should give the embedder one or two
  threads.
- `game-rag`: the vector scan multiplies its i8 codes with AVX2's 8-bit
  multiply-add where the CPU has it, with the same results: 3× faster
  (2.43 → 0.80 ms over 100k chunks of real vectors), and a question over
  100k chunks in the benchmark falls from 2.37 to 1.29 ms.
- `game-rag`: link expansion brings one linked document per hit, the one
  whose best chunk is most similar to the query, where it brought every
  linked document at the same score. On a wiki-like corpus those tied and
  filled the top k in pack order: on UESP, both pages of a two-page
  question now reach the top 10 in 65% of cases instead of 53%, and
  nothing is lost on SCP. A document linked from several hits is weighed
  once a query.
- `game-rag`: `retrieve` selects BM25's candidates instead of sorting every
  chunk the query's words touch, with the same results: 0.8 ms less a
  query when a scope searches 100k chunks.
- `game-rag`: the pool holds one BM25 index for every resident chunk, each
  word once, instead of one per document (ADR
  *the-pool-indexes-each-word-once*), with the same results. On real text
  at 100k chunks the pool takes a quarter of the memory (UESP: 670 → 153
  MB) and a question over all of it a sixth of the time (24 → 3.7 ms);
  loading a document costs more (0.13 → 0.8 ms there, 0.3 ms at 10k). The
  budget counts the index exactly: a load evicts for what it grew by, or
  is undone and refused. `Memory::used` includes the index, and the new
  `Memory::shared` gives the part no one document accounts for.

### Added

- `game-rag-bake`: `check` and `game-rag-bake check <manifest> [--json]`
  report what would stop a manifest baking, and what would bake but is
  likely a mistake, each with a stable code, without a model: an editor
  or exporter can run them as an author writes. `docs/reference/manifest.md`
  documents every field and diagnostic.

- `game-rag-bake`: a manifest's document takes `aliases`, the other names
  it goes by in any language (ADR
  *labels-are-the-hosts-and-aliases-are-baked*). The pack keeps each once,
  trimmed and without the title, and `DocumentMeta::aliases` gives them
  to the host. Retrieval does not use them: neither as BM25 text nor
  through a name index did they improve the UESP suites
  (`docs/research/aliases/`). The pack format is
  version 2; packs of version 1 are refused and must be baked again.

- `game-rag`: what has not happened at a query's `now` is not retrieved,
  and what has ended is retrieved as past (ADR
  *what-has-not-happened-is-not-retrieved*). `ChunkInput` gains `valid`, a
  `Valid { from, to }` interval in the story's units, `to` exclusive, open
  where `None`. With a `now`, `retrieve` leaves out every chunk that has
  not begun, from dense and BM25 candidates, link expansion and
  unreached documents; `search` filters nothing. An ended chunk is
  marked `Explanation::ended`, `Scored` carries its `valid`, and templates
  see `valid_from` and `valid_to`. `Weights::ended` scores an ended chunk
  down, default 1: on the temporal suite every lower factor cost more
  than it gained. `Error::InvalidInterval` refuses an interval that does
  not begin before it ends. A loaded chunk costs 16 bytes more.
- `game-rag-bake`: a manifest document gains `valid` and `periods`, each
  naming a section by its heading path from the title down; a chunk takes
  the deepest period it falls under. `BakeError::Period` refuses a period
  that names no section with text.

- `game-rag-eval`: a suite's query may carry `now`, the moment of the story
  it is asked at, and `future`, the documents that have not happened yet
  then; a relevant document listed in `future` is refused. Anachronism
  Rate (`metrics::anachronism_rate`, `Scores::anachronism_rate`) is the
  share of returned documents in `future`, averaged over the queries with
  a `now`. `metrics::paired` compares two runs over the same queries, with
  a bootstrap interval on the differences.
- `game-rag-testbed`: `run` asks each query at its `now` (`--no-now` asks
  at none) and reports Anachronism Rate; `compare <suite> <a> <b>
  [--only <id prefix>]` prints the paired differences between two runs.
  The temporal suite `uesp.time.en` asks 117 questions at moments of the
  Elder Scrolls' history.

### Changed

- `game-rag`: packs are format version 1, with each chunk's interval;
  a version 0 pack is refused, to be baked again.
- `game-rag`: `OnnxEmbedder::from_file` loads an ONNX model that ONNX
  Runtime reads itself, and `OnnxEmbedder::from_ort` an ORT-format model it
  reads in place, from `&'static` bytes a game keeps mapped;
  `convert_to_ort` converts once, at optimisation level 2, and returns the
  `Converted` record to keep beside it (ADR
  *a-game-ships-its-model-converted-and-reads-it-in-place*). With
  e5-small, the same vectors and latency, the peak 213 MB instead of 367 MB
  and the process's own memory 47 MB instead of 155 MB.
- `game-rag-bake`: `load_model` reads the model through `from_file`;
  `convert_model` and `game-rag-bake convert --model <dir>` write
  `model.ort` and `model.ort.json`, keeping a conversion that still
  matches; `read_spec` reads `model.json`.
- `game-rag`: `OnnxEmbedder` holds a Unigram tokenizer's vocabulary
  compactly, in a double-array trie (ADR
  *a-unigram-vocabulary-is-held-compactly*): e5's tokenizer takes 12 MB
  instead of 235 MB, and an e5-small runtime with all of UESP loaded
  203 MB instead of 460 MB, with the same tokens, checked against
  `tokenizers` on every corpus and suite, and slightly faster. Creating an
  embedder takes about 0.35 s more. Other tokenizer types are read by
  `tokenizers` as before.
- `game-rag-eval`: a report shows Hit Rate@k, MRR with its 95% interval,
  nDCG@k, Recall@k and Leak Rate (ADR
  *retrieval-is-reported-as-hit-rate-mrr-ndcg-recall-and-leaks*).
  `Scores` gains `hit_rate` and loses `precision`; `leak` is renamed
  `leak_rate`; `Report` gains `mrr_interval`. New `metrics::hit_at` and
  `metrics::interval`. `metrics::precision_at` stays.
- `game-rag`: BM25 is left out of a query when few of its words occur in
  the scope's loaded set (`Weights::lexical_coverage`, default 0.15, fading
  in up to twice that), so a question in another language than the text is
  ranked by its vectors; `Explanation::coverage` reports the share, and
  `lexical_norm` is the gated value. Link expansion also follows links
  backwards (`Weights::backlink`), and both directions now join at 0.75 of
  the hit's score instead of 0.5.
- The default embedding model is multilingual-e5-small's int8 export:
  `tool/fetch_model.sh` fetches it unless given `f32`, and the testbed,
  the bake CLI's example and the quickstart use it. A quarter the size of
  f32, 0.66 GB at peak against 1.6 GB, and as accurate on the suites,
  including on a CPU without AVX-512 VNNI.
- `game-rag-bake`: `Options::batch` defaults to 1, so each chunk is embedded
  alone, as a query is: under a quantised model a chunk's vector otherwise
  depends on the chunks batched with it.
- `tool/fetch_model.sh base-int8` and `large-int8` fetch multilingual-e5-base's
  and e5-large's int8 exports, for comparison; the default stays small.

### Added

- `testbed/suites/review.py`: a person's review of a generated suite in the
  terminal, stdlib Python only. `pool` grades the documents retrieval ranked
  above a question's first judged one, worst-ranked questions first; `qa`
  keeps, rejects or rewrites a fixed random sample; `stats` reports the
  noise rate with its 95% Wilson interval. Decisions are committed in
  `testbed/reviews/<corpus>.json`, and `generate.py` applies them when it
  writes the suites. `game-rag-testbed run --evidence <file>` writes the
  chunk that ranked each document, for `pool` to show.
  `testbed/suites/judge.py` has local models (gemma4:31b and qwen3.8:27b,
  through Ollama) judge first, each grade or answer backed by a quote
  checked against the text. A person then sees only what the judges
  dispute or flag, and a blind audit; the judges' pool grades are applied
  only once the person has graded at least 20 audit documents and the
  models' grades agree with theirs (weighted kappa of at least 0.6). A multi-hop question that both
  judges, or the person, say one page answers alone keeps that page at
  grade 2 and the other at 1, and no longer counts as multi-hop.
  `judge.py settle` writes a stronger model's rulings on what the judges
  dispute (multi-hop questions and pooled documents), each quote checked
  against its page, marked as the model's. UESP's multi-hop questions are
  written from a sentence the writer quotes from each page, checked
  against the pages; a pair without one gets no question, and none is
  answered yes or no.
- The `uesp.en` and `uesp.it-en` suites: 309 lore pages of the Unofficial
  Elder Scrolls Pages around Skyrim, fetched at pinned revisions into
  `.cache/` by `testbed/corpora/uesp/fetch.py` (CC BY-SA, never committed),
  with 682 generated questions. The main benchmark from now on: game-rag is
  for lore, and SRD is a catalogue.
- `game-rag`: packs (format 0) written by `PackWriter` and opened from bytes
  the host supplies; `Rag`, with scopes whose searches see only the documents
  they have loaded, which must be accessible to them; one shared pool with a
  byte budget, exact accounting and least-recently-released eviction; exact
  search over i8 vectors, re-scored in f32.
- `game-rag`: the `Embedder` trait, and the opt-in `onnx` feature's
  `OnnxEmbedder` (ONNX Runtime on the CPU, mean-pooled, model digest
  recorded); `Rag::search_text`, which refuses an embedder whose model is
  not the packs'.
- `game-rag-bake`: manifests in, packs out — Markdown through docling's
  `HybridChunker`, chunks cut to the model's window and embedded with their
  heading path; the `game-rag-bake` CLI.
- `game-rag`: `Rag::retrieve` (and `retrieve_text`): dense and BM25
  candidates from the scope's loaded set, scored by relevance, importance,
  story time, novelty and host boosts through a replaceable `Scorer`
  (default `Weights`, per scope or per query), every hit with its
  `Explanation`; link expansion within the loaded set; and the accessible
  documents not loaded whose summaries match, as `unreached`.
  `mark_used`/`reset_novelty` for the novelty term; `Memory::summaries`.
- `game-rag`: the `TokenCounter` trait, with `Estimate` (a token per three
  bytes, no tokenizer) and, under the `tokenizer` feature,
  `TokenizerCounter` over the generating model's `tokenizer.json`; the
  `templates` feature's `Format`, which renders a retrieval through
  minijinja templates under a token budget — dropping the lowest-scored
  hits first, then the least similar unreached documents — with a default
  context template and a default "trying to remember" snippet, and returns
  what it kept for `mark_used`. `examples/quickstart.rs` runs the whole
  path: two characters, one question, two contexts.
- `game-rag-eval`: a query may name who asks (`accessible`), and
  `metrics::leak_rate` — the share of returned documents outside it — is
  scored per query and on average.
- `game-rag-testbed bake` (packs cached in `.cache/packs/` by manifest,
  sources, model and options) and `run`, which answers a suite through
  game-rag, one scope per query, with `--model`, `--weights` and `--out`,
  and reports latency; `run` and `score` fail on any leak.
  `tool/fetch_model.sh int8` fetches the int8 model variant.
- The Elsenmar suites — English, Italian, and Italian questions over the
  English pack — and the first numbers, in
  `docs/research/bootstrap-baseline/`.
- `game-rag-eval`: a query with no relevant document is allowed when it
  says who asks; it is judged on leaks alone and left out of the accuracy
  means, and `Report::answerable` counts the rest.
- The SRD 5.1 corpus (318 spells, English and Italian, CC BY 4.0) with each
  class's spell list, and the SCP corpus (200 articles, CC BY-SA, fetched
  into `.cache/`, never committed); their suites, generated by a local
  model, with scoped, unanswerable and multi-hop queries.
- Bake manifests for the `sample` and `elsenmar` (English, Italian)
  corpora, regenerated by `game-rag-testbed manifests`.
- `game-rag-eval`: suites of graded relevance judgements, runs, and recall@k,
  precision@k, MRR and nDCG@k over them.
- `game-rag-testbed score`: scores any retriever's run file against a suite.

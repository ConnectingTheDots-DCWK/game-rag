# Vector search over the loaded set: an exact scan, or a vector database?

**Question.** A scope searches `loaded ∩ accessible` — a mask, often a
restrictive one, over a pool of documents in RAM ([ADR](../../adrs/selection-is-by-document-id.md)).
Should game-rag own that search as an exact scan, or use USearch (HNSW),
sqlite-vec or LanceDB?

**Answer:** an exact scan we own, over i8 vectors. Decision:
[*the-loaded-set-is-searched-exactly*](../../adrs/the-loaded-set-is-searched-exactly.md).

```sh
cargo run --release                                   # everything, ~10 minutes
cargo run --release -- --sizes 10000 --only exact     # a slice
cargo run --release --no-default-features -- --only exact   # without building the databases
```

LanceDB needs `protoc` to build: `mise exec aqua:protocolbuffers/protobuf/protoc@36.2 -- cargo build --release`.
This crate is its own Cargo workspace so that none of these dependencies
reach the library's lockfile or its licence policy.

## Method

- **Data** (`src/data.rs`): synthetic, shaped like embedded lore —
  topics, documents near a topic, 8 chunks near their document, unit-length
  384-dimensional vectors; queries near a document. Uniform noise would have
  flattered the exact scan and wrecked HNSW, and neither number would have
  meant anything.
- **Masks**: a random 100%, 25%, 5% or 1% of *documents*, as an accessible
  set is chosen.
- **Sizes**: 1k, 10k, 100k chunks (every backend), 250k (exact and USearch):
  250k f32 vectors are 384 MB, the top of the RAM budget.
- **Measured**, single-threaded: query latency p50/p95/p99 over 300 queries,
  recall@10 against the exact f32 answer, build time, the cost of loading
  one more document (8 chunks), and memory where the backend reports it.
- **Each backend used as documented for filtered search**: USearch's
  `filtered_search` with a predicate; sqlite-vec's `vec0` with the document
  as a metadata column and `doc IN rarray(?)`; LanceDB's `only_if("doc IN
  (…)")` pre-filter, flat and with `Index::Auto`. Exact scans test one bit per
  chunk inline; kernels are compiled for the x86-64 baseline and for AVX2,
  picked at run time, as a shipped library would.

Raw numbers: [`results/2026-12-04-ryzen-7800x3d.md`](results/2026-12-04-ryzen-7800x3d.md).

## Findings

p50 latency and recall@10, selected rows:

| pool | searchable | exact f32 (AVX2) | exact i8 (AVX2) | USearch HNSW f32 | USearch HNSW i8 | sqlite-vec | LanceDB flat |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 10k | 10k (100%) | 202 µs · 1.000 | 228 µs · 0.997 | 43 µs · 1.000 | 21 µs · 0.961 | 5.4 ms | 10.7 ms |
| 10k | 504 (5%) | 17 µs · 1.000 | 18 µs · 0.993 | 479 µs · 0.999 | 248 µs · 0.948 | 1.0 ms | 4.0 ms |
| 100k | 100k (100%) | 2.8 ms · 1.000 | 2.3 ms · 0.996 | 109 µs · 0.997 | 31 µs · 0.966 | 279 ms | 289 ms |
| 100k | 5k (5%) | 173 µs · 1.000 | 161 µs · 0.991 | 2.0 ms · 0.971 | 499 µs · 0.925 | 34 ms | 118 ms |
| 100k | 1k (1%) | 66 µs · 1.000 | 65 µs · 0.987 | 8.7 ms · 0.967 | 2.3 ms · 0.900 | 12 ms | 114 ms |
| 250k | 250k (100%) | 7.1 ms · 1.000 | 5.6 ms · 0.996 | 173 µs · 0.976 | 51 µs · 0.948 | — | — |
| 250k | 2.5k (1%) | 165 µs · 1.000 | 162 µs · 0.989 | 11.9 ms · 0.933 | 4.3 ms · 0.888 | — | — |

And what it costs to have the index at all:

| at 100k chunks | exact f32 | exact i8 | USearch f32 | USearch i8 |
| --- | --- | --- | --- | --- |
| build | 59 ms | 82 ms | **15.8 s** | 6.5 s |
| load one document | 21 µs | 7 µs | 2.8 ms | 0.9 ms |
| memory | 154 MB | **39 MB** | 286 MB | 85 MB |

1. **A mask is HNSW's worst case, and our masks are restrictive.** With
   nothing masked HNSW is 10–40× faster than a scan. At 5% searchable it is
   10× *slower*, at 1% 50–130× slower, and recall falls to 0.89–0.97: the
   graph walk has to visit ever more masked-out nodes to find allowed
   ones. An exact scan gets *faster* as the mask tightens and never loses
   recall.
2. **HNSW cannot follow the loaded layer.** Loading is per document and
   happens during play; an HNSW index costs 1–3 ms per document added,
   deletes leave tombstones, and a fresh build of 100k chunks takes 16 s on
   the player's machine. It cannot be built at bake time either, because
   what is loaded together is only known at runtime. An exact scan's load
   is a copy.
3. **sqlite-vec and LanceDB are out for the runtime.** Both are exact here
   (LanceDB's index does not help under a pre-filter), and 25–100× slower
   than our scan: sqlite-vec pays SQLite's virtual-table machinery per row,
   LanceDB a query-engine floor of ~4 ms even for 100 chunks.
4. **i8 is the storage.** A quarter of f32's memory, as fast or faster
   once memory-bound, recall@10 ≥ 0.987 everywhere. Re-scoring the top 4k
   with f32 restores 1.000 at no measurable latency cost, but needs the f32
   vectors too — which can stay in the memory-mapped pack instead of the
   budget.
5. **The sizes that matter are small.** A large RPG's lore is a few million
   words: 10k–50k chunks. The pool holds every scope's loaded documents,
   and a scope typically sees a fraction of it — the cheap rows above.
6. **For scale: the language model takes hundreds of milliseconds to
   seconds per answer.** Even the 250k full-pool scan (5.6 ms) is small
   next to it, and a host can run retrieval off the render thread.

## Caveats

- **One machine, with an outsized cache.** The 7800X3D's 96 MB L3 holds
  sets a floor CPU would read from DRAM; expect small-set exact numbers to
  be up to ~2–3× slower there. The ranking between backends does not depend
  on that. Re-run on a floor machine before 1.0.
- **Synthetic vectors.** Real embeddings cluster differently, which moves
  HNSW's recall more than any exact scan's. Repeat with a real embedding
  model on `testbed/corpora/` once one is chosen.
- **Random masks.** An accessible set correlated with a query's topic (or
  anti-correlated) changes HNSW's filtered cost; it cannot change a scan's.
- **No WebAssembly measurement.** The exact scan is plain Rust and builds
  for wasm (with SIMD128); USearch and sqlite-vec are C/C++, LanceDB does
  not target the browser.

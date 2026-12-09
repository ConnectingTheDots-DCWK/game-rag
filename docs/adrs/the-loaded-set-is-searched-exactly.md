# The loaded set is searched exactly, over i8 vectors, by game-rag itself

- **Status:** Accepted
- **Date:** 2026-12-04
- **Research:** [`docs/research/vector-search/`](../research/vector-search/)

## Context

A scope searches `loaded ∩ accessible` ([*selection-is-by-document-id*](selection-is-by-document-id.md)):
a mask over a shared in-memory pool, often letting through only a few
percent of it, and changing document by document during play. The
candidates were an exact scan we write, USearch (HNSW), sqlite-vec and
LanceDB. The spike measured all of them on the same data, masks and
queries, single-threaded, from 1k to 250k chunks.

## Decision

1. **game-rag owns vector search over the pool: an exact scan**, the mask
   tested inline, one bit per chunk. No vector database or ANN index is in
   the runtime path.
2. **Vectors are stored as i8, one f32 scale per vector**: a quarter of
   f32's memory and recall@10 ≥ 0.987 on every measured case. Re-scoring
   the top candidates against f32 vectors restored recall@10 to 1.000 at no
   measurable cost in the spike, which kept them in RAM; the design keeps
   them in the memory-mapped pack instead, outside the budget, and that
   read is to be measured when the pack format exists.
3. **Kernels compiled for the platform baseline and for wider SIMD**
   (AVX2 on x86-64, NEON on arm64, SIMD128 on wasm), chosen at run time
   where the platform allows. Plain Rust, no C/C++ dependency.
   *2026-12-09:* the i8 dot product's AVX2 form is written with
   `std::arch` intrinsics, because no portable formulation compiles to
   `vpmaddubsw`: 3× faster with the same sums. A 1-bit prefilter was
   measured and refused, because sign bits lose e5-small's neighbours
   ([`docs/research/vector-scan/`](../research/vector-scan/)).
4. **Loading is a copy.** Adding or dropping a document's chunks costs
   microseconds and never rebuilds anything.

## Consequences

- Latency grows with the pool and shrinks with the mask. Measured p50 on
  the spike's machine: 18 µs for 500 searchable chunks out of 10k; 161 µs
  for 5k out of 100k; 5.6 ms for an unmasked 250k (≈ 100 MB of i8 at the
  top of the RAM budget). Small next to a language model's hundreds of
  milliseconds, and the host may run it off the render thread.
- The access mask cannot cost recall, which an ANN index under a
  restrictive filter did (0.89–0.97).
- The scan is pure Rust, so it works in the browser build.

**Revisit if** a common use has a scope routinely searching more than
~250k chunks at once, unmasked: that is where HNSW's 10–40× lead on
unfiltered search would matter. It would arrive as an optional backend for
that case, not a replacement.

## Options considered

- **USearch (HNSW).** Fastest with nothing masked; 10–130× slower and less
  accurate under 5%–1% masks; 16 s to build 100k chunks, 1–3 ms to add a
  document, tombstones on removal, nearly twice the memory. Its index
  cannot be prebuilt because what is loaded together is only known at
  runtime.
- **sqlite-vec.** Exact, but 25–100× slower than the scan (279 ms for 100k
  chunks); its strength, flexible metadata queries, is what the bake step
  already resolved into ID sets.
- **LanceDB.** A query-engine floor of ~4 ms for even 100 chunks, ~290 ms
  for 100k, its index no help under a pre-filter, and the heaviest
  dependency tree of all. Better suited to the bake side, if anywhere.

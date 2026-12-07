# Where game-rag's runtime memory goes

**Question.** Memory comes first in game-rag's design, then latency, then
recall ([ADR](../../adrs/retrieval-runs-on-the-cpu-in-system-ram.md)). The
UESP baseline peaked at 662 MB with e5-small and 1,687 MB with e5-large
([uesp-baseline](../uesp-baseline/)). Which parts of the runtime hold that,
and so which levers are worth pulling?

**Answer.** Not the vectors. With e5-small and the whole UESP corpus
loaded, the process held about 460 MB (203 MB since the compact
tokenizer, [below](#after-the-compact-tokenizer)): the **tokenizer
235 MB**, **ONNX Runtime and the model about 180 MB**, the **pool 20 MB**, of which BM25's
postings are four fifths. Per chunk, BM25 costs ten times what the i8
vector does. The vectors, which an HNSW-or-IVF choice would change, are
1.5 MB.

```sh
cd docs/research/memory && cargo build --release && cd ../../..
docs/research/memory/target/release/memory-spike .cache/models/multilingual-e5-small-int8 \
    .cache/packs/<the uesp pack baked with that model> testbed/suites/uesp.en.json [threads] [queries]
TOKENIZER_ALONE=1 docs/research/memory/target/release/memory-spike …   # the tokenizer by itself first
```

A pack is baked by `game-rag-testbed run` on the suite. This crate is its
own Cargo workspace, like the vector-search spike, so that its counting
allocator stays out of the library.

## Method

One process walks the steps a game takes: read the model's files, build
the embedder, embed a query, open the pack, load every document into one
scope, answer 300 of the suite's questions. After each step it records:

- **resident memory**, Linux's `VmRSS`, and its peak `VmHWM`;
- **the Rust heap**, from a global allocator that counts what it hands
  out. ONNX Runtime allocates through C++, outside it, so resident memory
  less the Rust heap is mostly ONNX Runtime, the model in it, and code.

Corpus: UESP, 309 pages, 4,109 chunks, 2.4 MB of chunk text. Models:
multilingual-e5-small and e5-large, int8, as the testbed fetches them.
Raw output: [`results/2026-12-07-ryzen-7800x3d.md`](results/2026-12-07-ryzen-7800x3d.md).

## Findings

| e5 int8, UESP loaded | small | large |
| --- | ---: | ---: |
| Tokenizer (Rust heap) | 235 MB | 235 MB |
| ONNX Runtime with the model (resident less Rust heap and the empty process) | ≈ 180 MB | ≈ 765 MB |
| `model.onnx` on disk, for comparison | 113 MB | 536 MB |
| Pack bytes, read into memory | 11 MB | 24 MB |
| Pool (what `Rag::memory` reports) | 20.4 MB | 22.9 MB |
| **Resident, steady state** | **≈ 460 MB** | **≈ 1,060 MB** |
| **Peak, while the embedder is built** | **641 MB** | **1,642 MB** |
| Query, 1 thread, embedding included | 3.9 ms | 50.7 ms |

1. **The tokenizer is the largest single cost, and it is fixed.** Hugging
   Face `tokenizers` builds the XLM-R Unigram vocabulary (250,002 pieces,
   5.5 characters on average) into 223 MB of maps and byte trie, from a
   vocabulary that is 10 MB as a list. It is the same for every e5 size,
   and every game pays it before loading a word of lore.
2. **ONNX Runtime holds about 1.4–1.6× the model's file**: weights, a working
   copy, its own code. About four fifths of e5-small's weights are its
   multilingual vocabulary's embedding table (250,002 × 384), which a game
   shipping two or three languages mostly never touches.
3. **The peak is the load, not the use.** Building the embedder holds the
   model's bytes, read into memory, beside ONNX Runtime's copy: 180 MB
   above steady state for small, 580 MB for large.
4. **In the pool, BM25 is the cost, not the vectors.** Of 20.4 MB, the
   i8 vectors and scales are 1.6 MB and the text 2.4 MB; the postings are
   about 16.4 MB, some 4.2 KB a chunk, against 388 bytes for its vector.
   Each document keeps its own map of terms, each term with its own
   allocations. The pool counts them (`pool.rs`), and the heap agrees with
   its report within 6%.
5. **Threads do not change memory.** One thread or all of them: within
   1 MB.

What this means at size, with e5-small, per chunk: 388 bytes of vector,
about 600 of text and 4.2 KB of postings. A large RPG's 50,000 chunks
would be about 20 MB of vectors, 30 MB of text and 210 MB of postings, on
top of the 415 MB fixed cost. So, in order of what they would save:

| Lever | Saves (e5-small) | Cost |
| --- | --- | --- |
| ~~A compact Unigram tokenizer: the same pieces in a sorted array or a double-array trie, checked token for token against `tokenizers`~~ Done: see below | 223 MB of heap, 257 MB resident | Our own tokenizer for one model family, and a parity test |
| Vocabulary trimming: keep the pieces the shipped languages use, in both the tokenizer and the model's embedding table | most of the tokenizer and ≈ 75 MB of weights; would make large affordable | A model per language set, and a check that recall holds |
| A fixed mmap threshold in the host (`mallopt(M_MMAP_THRESHOLD)`, or an allocator that returns freed memory), see below | ≈ 190 MB resident with e5-large; little with small | The host's setting, not the library's; measure ONNX Runtime's speed with it |
| Load the model without holding its bytes (from a path, or memory-mapped, and ONNX Runtime's options for using them in place) | 113–536 MB of peak, maybe some steady state | Measure; ONNX Runtime's options differ by model format |
| Compact postings: one term dictionary for the pool, term ids, delta-encoded postings, possibly baked into the pack | most of 4.2 KB a chunk; ≈ 180 MB at 50,000 | Build and measure against today's BM25 latency |
| Chunk text out of the pool, read from the pack like the f32 vectors | ≈ 600 bytes a chunk | A pack read per result |
| Vector compression (binary codes) or an index (IVF, HNSW) | at most 388 bytes a chunk | Not worth it at these sizes |

## After the compact tokenizer

The first lever is taken (ADR
[*a-unigram-vocabulary-is-held-compactly*](../../adrs/a-unigram-vocabulary-is-held-compactly.md)):
game-rag holds a Unigram vocabulary itself, every piece in one byte
buffer and a double-array trie (`yada`), with the same tokens as
`tokenizers` on every corpus and suite. The same runs
([raw](results/2026-12-07-ryzen-7800x3d-compact-unigram.md)):

| e5-small, UESP loaded, 300 queries | before | after |
| --- | ---: | ---: |
| Rust heap the embedder adds | 234.5 MB | 11.6 MB |
| resident, everything loaded and searched | 460 MB | 203 MB |
| peak resident | 641 MB | 367 MB |
| a query, end to end | 3.9 ms | 3.8 ms |
| creating the embedder | — | 0.69 s |

e5-large falls from about 1,060 MB to 836 MB resident, peaking at
1,376 MB.

**Speed.** Tokenizing UESP's 309 pages, each normalised whole and cut at
512 tokens as the embedder does, takes 0.28 s against `tokenizers`'
0.29–0.34 s. A first version found pieces by binary search over them
sorted by bytes: 3 MB less, no dependency, but 0.59 s. Building the
trie costs about 0.35 s each time an embedder is created.

**Order matters under glibc.** Built before the ONNX Runtime session,
the trie left e5-large at 951 MB instead of 836 MB, with the Rust heap
3 MB apart. Freeing the builder's buffers of a few megabytes raises
glibc's mmap threshold, so ONNX Runtime's large allocations made after
it come from the heap and are not returned when freed. The embedder now
builds the session first.

**A new lever.** Even so, much of e5-large's resident memory is freed
memory glibc keeps: with its mmap threshold pinned
(`MALLOC_MMAP_THRESHOLD_=131072`), the same run holds 648 MB instead of
836 MB. That is the host's to set (`mallopt`, or another allocator), not
a library's; game-rag can document it, and loading the model without
holding its bytes may remove the cause.

## Caveats

- **Linux and glibc only.** Freed memory is not always returned to the
  system, so resident memory after a large free overstates what is live
  (the raw run with the tokenizer built twice shows it). The Rust heap
  column is exact; ONNX Runtime's share is the difference and is not.
- **One corpus.** UESP's chunk text and vocabulary set the per-chunk
  postings figure; a corpus with longer or more repetitive chunks will
  differ. The fixed costs do not depend on it.
- **The pack was read into memory.** A host that memory-maps it pays only
  the pages a search touches ([ADR](../../adrs/a-pack-is-read-from-bytes-the-host-owns.md)).
- **No browser build measured.** ONNX Runtime is not in a wasm build; the
  tokenizer and the pool are, and are the same code.

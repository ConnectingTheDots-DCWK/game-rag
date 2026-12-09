# BM25's word index: one per document, or one for the pool?

**Question.** Each resident document carried its own inverted index, so a
query looked every word up in every loaded document's: 50,000 hash lookups
for a four-word question over 12,500 documents, 2.5 ms of the 6.4 ms a
retrieval took over 100k chunks in the benchmark, the largest single part.
Would one index for the whole pool, each word held once, cost less time and
memory, without changing a ranking?

**Answer:** yes, by a wide margin on real text, for a dearer load.
Decision: [*the-pool-indexes-each-word-once*](../../adrs/the-pool-indexes-each-word-once.md).

```sh
cargo run --release -- <pack> <suite.json> [chunks...]   # default 10000 100000
```

The pack is a baked corpus from the testbed's cache (`.cache/packs/`); the
suite's questions are what it asks. For the before side, copy this
directory into a worktree of the older commit and run it there: it uses
only game-rag's public API.

## Method

- **Real text at a large game's size.** The program loads a baked corpus
  (UESP, 4,086 chunks; SCP, 1,624), takes every chunk's text back out, and
  builds pools of 10k and 100k chunks by repeating those texts, 8 chunks a
  document, with synthetic vectors. BM25's cost depends on the words, so
  the words are real; the vectors only have to be the same on both sides.
- **The suite's real questions**, with their stop words ("who", "the",
  "of"), which touch most chunks: 712 for UESP, two timed rounds after a
  warm-up, by a scope that loaded the whole pool and by one that loaded
  every twentieth document.
- **Memory** is the pool's own account (`Rag::memory().used`), which the
  property tests hold equal to what it allocates.
- **Load cost**: each of 200 loads brings in a document that was evicted
  and, the budget being full, evicts another.
- **Rankings**: every suite run with the old and the new index, the ranked
  lists compared question by question.
- One machine (Ryzen 7 7800X3D), single-threaded. Raw output:
  [`results/2026-12-09-ryzen-7800x3d.txt`](results/2026-12-09-ryzen-7800x3d.txt).

## Findings

| UESP text | per document | one for the pool |
| --- | ---: | ---: |
| pool bytes a chunk, 100k chunks | 6,703 | 1,527 |
| pool, 100k chunks | 670 MB | 153 MB |
| retrieve, whole pool, 10k chunks (mean) | 1.26 ms | 0.41 ms |
| retrieve, whole pool, 100k chunks (mean) | 24.1 ms | 3.7 ms |
| retrieve, whole pool, 100k chunks (p95) | 34.8 ms | 5.5 ms |
| retrieve, 5% scope, 100k chunks (mean) | 0.60 ms | 0.66 ms |
| a load that evicts, 100k chunks (p50) | 0.13 ms | 0.82 ms |
| a load that evicts, 100k chunks (p95) | 0.17 ms | 1.34 ms |
| loading 100k chunks at once | 1.4 s | 2.2 s |

SCP's text gives the same picture: 8,231 → 1,722 bytes a chunk, 32.3 → 4.2
ms a question over 100k chunks, 0.70 → 0.84 ms for a 5% scope, 0.15 → 0.95
ms for a load that evicts.

1. **Memory falls by three quarters.** A word was stored once per document
   that held it, with a hash-table entry and a list header each time; now
   it is stored once, and a posting is 6 bytes (a u32 slot, a u16 count).
   What a UESP chunk costs is now mostly its text (617 bytes) and its
   vector (388); the postings are about 470.
2. **A question over the whole pool is 6–8× faster on real text.** The
   benchmark's synthetic words had understated BM25: real questions'
   common words made it 24 ms over 100k UESP chunks, where the vector scan
   is 2 ms. The criterion benchmark's own case falls from 5.95 to 2.36 ms
   at 100k chunks, and from 0.41 to 0.27 ms at 10k.
3. **A small scope pays a little.** The lists are the pool's, so a scope
   that loaded 5% still walks every posting of a common word and keeps
   its own: 10–20% slower than looking words up in its own documents, a
   few hundredths of a millisecond.
4. **A load costs more**, because a common word's list is long and kept
   sorted by slot, so that one document's postings are a contiguous run
   that eviction removes at once: inserting or removing in the middle of
   it moves the rest. 0.8 ms at the median over 100k chunks of real text,
   1.3 ms at p95; at 10k chunks, 0.3 ms. The criterion benchmark
   (`benches/loading.rs`, synthetic words): 43 → 66 µs at 10k chunks,
   67 → 161 µs at 100k.
5. **No ranking moved.** Every question of `uesp.en`, `uesp.it-en`,
   `uesp.time.en`, `scp.en`, `srd.en`, `srd.it-en` and `elsenmar.en`
   ranked the same documents in the same order. BM25's statistics are
   still the scope's own, summed in the same order, so the scores are the
   same floats.

## Caveats

- **Repeated text understates the vocabulary.** A real 100k-chunk corpus
  has more distinct words than 25 copies of UESP, so the shared vocabulary
  would be larger, and mid-frequency words' lists shorter, making loads
  cheaper than measured here.
- **Load cost grows with the pool.** If a game loads many documents at
  once into a very large pool, a load that inserts them together (one pass
  per word, not one per document) or lists split into blocks would bound
  it; neither is built, since a scene's worth of loads is milliseconds.
- One machine, with a large cache, as in the other spikes.

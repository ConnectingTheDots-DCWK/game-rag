# The vector scan: a 1-bit prefilter, or a tighter i8 kernel?

**Question.** Once BM25's word index was shared by the pool
([`word-index/`](../word-index/)), the exact i8 vector scan became the
largest part of a question over a large pool: about 2.4 ms of 3.7 at 100k
chunks. Two ways to make it cheaper were open:

- **a 1-bit prefilter:** keep one sign bit per dimension (48 bytes a chunk
  instead of 384), scan those, and re-score only the best `M` on i8 or f32;
- **a tighter i8 kernel:** the same scan, the same results, with the
  instructions x86 has for 8-bit multiply-adds.

**Answer:** the kernel. The prefilter misses too much on e5-small's 384
dimensions. `vpmaddubsw` (AVX2) scans 3× faster than today's kernel, with
identical results.

```sh
python3 -I docs/research/vector-scan/scp_series.py 5      # SCP series 1-5 into .cache/vector-scan/
cargo run --release -p game-rag-bake -- .cache/vector-scan/scp/manifest.en-US.json \
    --model .cache/models/multilingual-e5-small-int8 -o .cache/vector-scan/scp.pack   # ~12 min
cd docs/research/vector-scan
cargo run --release -- recall --model <model dir> --pack <scp.pack> --pack <uesp pack> \
    --foreign <srd pack> --suite <suite.json>... --sizes 4000,16000 --n 40,160
cargo run --release -- speed --model <model dir> --pack <scp.pack> --pack <uesp pack> \
    --suite <suite.json>... --sizes 10000,100000,300000 --n 40 --m 1280
```

The spike needs a CPU with AVX2 and AVX-512 VNNI, because it runs every
kernel.

## Method

- **Real embeddings at a large game's size.** Whether sign bits keep the
  neighbours depends on how the model's vectors are spread, so synthetic
  vectors could not answer it. `scp_series.py` converts every article of
  SCP series 1-5 (4,947, CC BY-SA, kept in `.cache/`) as the testbed's SCP
  corpus does. Baked with multilingual-e5-small int8, that is 63,014
  chunks. With the testbed's UESP pack, the pool holds 67,100 real chunks.
- **Real questions:** all 1,519 of `uesp.en`, `scp.en`, `srd.en` and
  `uesp.time.en`, embedded as queries.
- **Recall** against the exact f32 answer, over the whole pool and over
  scopes of whole documents (4k and 16k chunks). Two numbers per variant:
  - recall@n of the `n` dense candidates retrieval takes. `n` is 40 for a
    game asking for 10 hits, and 160 for the testbed's depth;
  - recall@10 once those candidates are re-scored in f32, which is what
    retrieval ranks on.
- **Bit variants.**
  - *Symmetric:* the query reduced to bits too; matching bits counted.
  - *Asymmetric (lut):* the query kept as i8; a chunk scores the sum of the
    query's components where its bit is set, from a 256-entry table per
    byte. With or without a per-chunk scale (mean |x − mean|).
  - *Centring:* the signs of `x − mean`, with the mean taken from the pool
    itself, from another corpus (the SRD, to see whether a mean shipped
    with the model would do), or no mean at all.
  - Each bit pass keeps `M` = 1-32 × `n`, re-scored on i8 or on f32 (the
    second would let the pool drop its i8 codes).
- **Speed:** single thread, 304 questions × 3 rounds after a warm-up, p50
  and p95. The real vectors are tiled to 10k, 100k and 300k chunks. The
  scope searches the whole pool, or 5% of its documents.
  - The i8 kernels compared: today's (a copy of
    `crates/game-rag/src/kernels.rs`), the same at the x86-64 baseline,
    `vpmaddubsw` (AVX2), `vpdpbusd` (AVX-512 VNNI), and a portable i16-pair
    formulation meant to lower to `pmaddwd`.
  - Every i8 kernel's top list is checked against today's, question by
    question, at every size and mask.
- One machine: Ryzen 7 7800X3D, whose 96 MB L3 holds 100k chunks' i8
  codes. 300k chunks (115 MB) do not fit. Raw output:
  [`results/2026-12-09-ryzen-7800x3d-recall.md`](results/2026-12-09-ryzen-7800x3d-recall.md),
  [`results/2026-12-09-ryzen-7800x3d-speed.md`](results/2026-12-09-ryzen-7800x3d-speed.md).

## Findings

**Recall over the 67,100-chunk pool,** n = 40: recall@10 after f32
re-scoring, the best bit variant (symmetric, centred on the pool's mean),
against today's i8 scan:

| M | 40 | 80 | 160 | 320 | 640 | 1,280 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 bit, centred, → f32 | 0.526 | 0.620 | 0.705 | 0.783 | 0.851 | 0.910 |
| i8 today | 1.000 | | | | | |

**Speed** (µs, p50), and whether each kernel's lists match today's:

| | 10k | 100k | 100k, 5% scope | 300k | 300k, 5% scope | same lists |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| f32 exact | 193 | 2,641 | 124 | 8,323 | 371 | |
| i8 today (AVX2) | 252 | 2,434 | 138 | 7,287 | 402 | — |
| i8 today, baseline | 485 | 4,737 | 259 | 14,197 | 763 | yes |
| i8 portable pairs (AVX2) | 376 | 3,668 | 198 | 10,988 | 582 | yes |
| **i8 `vpmaddubsw` (AVX2)** | **96** | **804** | **63** | **2,664** | **172** | **yes** |
| i8 `vpdpbusd` (AVX-512 VNNI) | 80 | 668 | 56 | 2,220 | 145 | yes |
| 1 bit symmetric, the bit pass alone | 112 | 516 | 66 | 1,189 | 154 | |
| 1 bit lut·s, then i8 on M = 1,280 | 256 | 1,896 | 155 | 5,391 | 380 | |

1. **Sign bits lose the neighbours at 384 dimensions.** Raw signs are
   useless: e5's vectors share a large offset, so most bits say the same
   thing for every chunk (recall@10 0.30 at M = 1,280). Centring is
   essential, and the pool's own mean beats a foreign one (0.91 against
   0.87 at M = 1,280). Even centred, finding 91% of the top 10 takes
   M = 1,280, 32× the candidates. It worsens as the pool grows: at 4k
   chunks the same M finds 99%. At n = 160 and M = 5,120 the pool still
   misses 2% of the top 10. The asymmetric score, usually the better one,
   is no better here, because the loss is in the chunk's bits, not the
   query's.
2. **The prefilter is not even faster.** The only bit pass much cheaper
   than the i8 scan is the symmetric one (XOR and popcount), and finding
   1 already shows it misses too much. The table lookups cost nearly as
   much as today's scan. Both bit passes, with the re-scoring of the M
   they need, are slower than `vpmaddubsw` alone at 100k chunks.
3. **Today's kernel was the slow part, not the arithmetic.** It widens each
   byte to 32 bits and multiplies with `vpmulld`: 48 slow multiplies a
   chunk, slower than the f32 scan reading 4× the bytes. `vpmaddubsw`
   multiplies 32 bytes an instruction into 16-bit pairs. The sum is
   exact, because |x|, |y| ≤ 127 keeps a pair within i16, so the scores and
   lists are identical to today's: 0 of 1,520 differ at every size and
   scope. It is 3× faster (2.43 → 0.80 ms at 100k), and the gain holds at
   300k, past the cache.
4. **VNNI adds 17% more,** for a third kernel only Zen 4/5 and some Intel
   CPUs can run. AVX-VNNI, the 256-bit form, was not measurable here.
5. **The compiler does not find `pmaddwd` by itself.** The portable i16-pair
   formulation is slower than today's at every width. The kernel has to be
   written with intrinsics. The baseline and wasm paths keep the portable
   kernel unless they get their own: SSE2 has `pmaddwd`, wasm SIMD has
   `i32x4.dot_i16x8_s`.
6. **Closures hide kernels from their target features.** In a first run,
   a kernel called through a closure was compiled once, without AVX2, and
   ran 2× slower. The library already guards against this with
   `inline(always)`; any new kernel has to be inlined the same way.

## What follows

- Replace the AVX2 scan kernel with `vpmaddubsw`, dispatched as today.
  This changes no ranking. It is a hot-path change, so a criterion baseline
  judges it: about 1.6 ms off a 100k-chunk question (2.36 ms in the
  benchmark).
- No prefilter, and no VNNI kernel for now. Revisit VNNI only if a game
  searches whole pools well past 100k chunks.
- With the scan at 0.8 ms, the embedding (about 3.4 ms for e5-small) is by
  far the largest part of a question.

## Limits

- One machine with an unusually large cache. The kernel's gain held past
  it at 300k chunks, but a CPU with less cache, or older AVX2 parts, may
  differ.
- One model, e5-small at 384 dimensions. Sign bits fare better on wider
  embeddings. A pack baked with e5-large (1,024) could change finding 1;
  that would be a new measurement.
- Recall is measured on the dense candidates alone. Retrieval also takes
  BM25's, which a weak dense set would lean on more. That would only hide
  the loss, not remove it.

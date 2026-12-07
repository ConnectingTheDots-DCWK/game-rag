# Raw runs, 2026-12-07, after the compact Unigram tokenizer (ADR a-unigram-vocabulary-is-held-compactly)

Ryzen 7 7800X3D, Linux, glibc. The same spike and packs as [the first runs](2026-12-07-ryzen-7800x3d.md). The pieces are found through a yada double-array trie, built after the ONNX Runtime session.

## e5-small int8, 1 thread

threads 1, queries 300

| step | RSS MB | Δ | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.3 | +8.3 | 0.0 | +0.0 | 8.4 |
| (model.onnx 112.9 MB, tokenizer.json 16.3 MB, read into memory) | | | | | |
| model files read | 137.8 | +129.5 | 129.2 | +129.2 | 137.8 |
| embedder built (in 687 ms) | 303.9 | +166.1 | 140.7 | +11.6 | 366.7 |
| model files dropped | 174.8 | -129.2 | 11.6 | -129.2 | 366.7 |
| first query embedded | 176.1 | +1.4 | 14.5 | +2.9 | 366.7 |
| (pack 10.6 MB, 309 documents, read into memory) | | | | | |
| pack opened | 196.3 | +20.2 | 25.8 | +11.3 | 366.7 |
| (the pool reports 20.4 MB used, 0.1 MB of summaries) | | | | | |
| every document loaded | 202.0 | +5.7 | 47.5 | +21.7 | 366.7 |
| (4109 chunks, 2.4 MB of chunk text, 615 bytes each) | | | | | |
| 300 queries searched (3.8 ms each) | 202.9 | +0.8 | 47.5 | +0.0 | 366.7 |

Rust heap peak: 159.5 MB

## e5-large int8, 1 thread

threads 1, queries 300

| step | RSS MB | Δ | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.4 | +8.4 | 0.0 | +0.0 | 8.4 |
| (model.onnx 535.8 MB, tokenizer.json 16.3 MB, read into memory) | | | | | |
| model files read | 560.8 | +552.4 | 552.1 | +552.1 | 560.8 |
| embedder built (in 1602 ms) | 1359.4 | +798.6 | 563.7 | +11.6 | 1376.2 |
| model files dropped | 807.3 | -552.1 | 11.6 | -552.1 | 1376.2 |
| first query embedded | 808.5 | +1.2 | 14.5 | +2.9 | 1376.2 |
| (pack 23.9 MB, 309 documents, read into memory) | | | | | |
| pack opened | 832.3 | +23.9 | 39.4 | +24.9 | 1376.2 |
| (the pool reports 22.9 MB used, 0.3 MB of summaries) | | | | | |
| every document loaded | 836.4 | +4.0 | 65.1 | +25.8 | 1376.2 |
| (4109 chunks, 2.4 MB of chunk text, 615 bytes each) | | | | | |
| 300 queries searched (47.4 ms each) | 836.4 | +0.1 | 65.1 | +0.0 | 1376.2 |

Rust heap peak: 582.4 MB

## e5-large int8, glibc's mmap threshold pinned (MALLOC_MMAP_THRESHOLD_=131072)

threads 1, queries 300

| step | RSS MB | Δ | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.3 | +8.3 | 0.0 | +0.0 | 8.3 |
| (model.onnx 535.8 MB, tokenizer.json 16.3 MB, read into memory) | | | | | |
| model files read | 560.7 | +552.4 | 552.1 | +552.1 | 560.7 |
| embedder built (in 1626 ms) | 1142.1 | +581.4 | 563.7 | +11.6 | 1371.9 |
| model files dropped | 590.0 | -552.1 | 11.6 | -552.1 | 1371.9 |
| first query embedded | 593.5 | +3.5 | 14.5 | +2.9 | 1371.9 |
| (pack 23.9 MB, 309 documents, read into memory) | | | | | |
| pack opened | 617.7 | +24.3 | 39.4 | +24.9 | 1371.9 |
| (the pool reports 22.9 MB used, 0.3 MB of summaries) | | | | | |
| every document loaded | 646.1 | +28.4 | 65.1 | +25.8 | 1371.9 |
| (4109 chunks, 2.4 MB of chunk text, 615 bytes each) | | | | | |
| 300 queries searched (47.3 ms each) | 648.2 | +2.1 | 65.1 | +0.0 | 1371.9 |

Rust heap peak: 582.4 MB

## Tokenizing all of UESP, both truncated at 512 tokens (TOKEN_SPEED=.cache/corpora/uesp/en-US), e5-small

```
round 0: 309 texts, 151671 / 151671 tokens: embedder 278.48ms, tokenizers 336.90ms
round 1: 309 texts, 151671 / 151671 tokens: embedder 280.41ms, tokenizers 294.07ms
```

## What the trie was compared against (summaries of runs with the same spike)

```
sorted lookup (pieces sorted by bytes, narrowed a byte at a time), e5-small:
  embedder built in 347, 332, 319 ms; tokenizer heap 8.6 MB; peak RSS 374.4-375.3 MB
  tokenizing all of UESP: 588 ms, 620 ms (tokenizers 335 ms, 314 ms)
sorted lookup, e5-large: 821.6-829.1 MB resident after 50 queries, peak 1379.4-1379.9 MB
trie built before the session, e5-large: 951.5-951.9 MB resident after 50 queries, peak 1473.9-1474.3 MB
```

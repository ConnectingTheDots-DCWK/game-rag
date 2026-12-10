# Raw runs, 2026-12-10, chunk text read from the pack

Ryzen 7 7800X3D, Linux, glibc, one thread, e5-small int8 `model.ort` mapped (`LOAD=ort`). The pool keeps where each chunk's text is in the pack, not a copy. The runs before are in [the pack read in place](2026-12-10-ryzen-7800x3d-pack-in-place.md).

## SCP series 1–5, read into memory

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.2 | +8.2 | 0.9 | 7.4 | 0.0 | +0.0 | 8.3 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 24.8 | +16.6 | 17.2 | 7.7 | 16.3 | +16.3 | 24.8 |
| embedder built (in 604 ms) | 195.4 | +170.6 | 59.9 | 135.6 | 27.9 | +11.6 | 213.2 |
| model files dropped | 179.1 | -16.3 | 43.6 | 135.6 | 11.6 | -16.3 | 213.2 |
| first query embedded | 180.6 | +1.4 | 43.9 | 136.7 | 12.6 | +1.0 | 213.2 |
| (pack 169.2 MB, 4947 documents, read into memory) | | | | | | | |
| pack opened | 354.6 | +174.0 | 217.8 | 136.8 | 186.0 | +173.4 | 354.6 |
| (the pool reports 67.1 MB used, 1.8 MB of summaries) | | | | | | | |
| every document loaded | 432.6 | +78.0 | 295.8 | 136.8 | 264.2 | +78.3 | 432.6 |
| (63014 chunks, 44.8 MB of chunk text, 745 bytes each) | | | | | | | |
| 281 queries searched (6.1 ms each) | 435.0 | +2.4 | 298.2 | 136.8 | 264.2 | +0.0 | 435.0 |

Rust heap peak: 267.1 MB

## SCP series 1–5, mapped

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.3 | +8.3 | 0.8 | 7.5 | 0.0 | +0.0 | 8.3 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 24.9 | +16.6 | 17.1 | 7.7 | 16.3 | +16.3 | 24.9 |
| embedder built (in 579 ms) | 195.0 | +170.1 | 59.9 | 135.1 | 27.9 | +11.6 | 212.9 |
| model files dropped | 178.7 | -16.3 | 43.6 | 135.1 | 11.6 | -16.3 | 212.9 |
| first query embedded | 180.1 | +1.4 | 43.9 | 136.3 | 12.6 | +1.0 | 212.9 |
| (pack 169.2 MB, 4947 documents, mapped) | | | | | | | |
| pack opened | 337.3 | +157.1 | 48.6 | 288.6 | 16.8 | +4.2 | 337.3 |
| (the pool reports 67.1 MB used, 1.8 MB of summaries) | | | | | | | |
| every document loaded | 428.8 | +91.6 | 126.6 | 302.2 | 95.0 | +78.3 | 428.8 |
| (63014 chunks, 44.8 MB of chunk text, 745 bytes each) | | | | | | | |
| 281 queries searched (6.2 ms each) | 434.4 | +5.6 | 129.0 | 305.4 | 95.0 | +0.0 | 434.4 |

Rust heap peak: 98.0 MB

## UESP (`uesp.en`), mapped

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.4 | +8.4 | 0.8 | 7.5 | 0.0 | +0.0 | 8.4 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 24.9 | +16.5 | 17.1 | 7.8 | 16.3 | +16.3 | 24.9 |
| embedder built (in 594 ms) | 195.1 | +170.2 | 59.9 | 135.3 | 27.9 | +11.6 | 212.9 |
| model files dropped | 178.9 | -16.3 | 43.6 | 135.3 | 11.6 | -16.3 | 212.9 |
| first query embedded | 182.3 | +3.4 | 45.9 | 136.4 | 14.5 | +2.9 | 212.9 |
| (pack 10.6 MB, 308 documents, mapped) | | | | | | | |
| pack opened | 191.0 | +8.8 | 46.0 | 145.0 | 15.2 | +0.7 | 212.9 |
| (the pool reports 5.7 MB used, 0.1 MB of summaries) | | | | | | | |
| every document loaded | 201.1 | +10.1 | 54.5 | 146.6 | 22.1 | +6.9 | 212.9 |
| (4086 chunks, 2.4 MB of chunk text, 618 bytes each) | | | | | | | |
| 300 queries searched (4.0 ms each) | 202.2 | +1.1 | 55.0 | 147.2 | 22.1 | +0.0 | 212.9 |

Rust heap peak: 46.6 MB

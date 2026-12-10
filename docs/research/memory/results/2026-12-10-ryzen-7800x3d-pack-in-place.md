# Raw runs, 2026-12-10, the pack read in place

Ryzen 7 7800X3D, Linux, glibc, one thread, e5-small int8 `model.ort` mapped (`LOAD=ort`). `Pack::from_bytes` keeps the bytes it is given; `PACK=map` maps the pack, otherwise it is read into a `Vec`. The copied run is in [today's runs](2026-12-10-ryzen-7800x3d-today.md).

## SCP series 1–5, read into memory

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.5 | +8.5 | 0.9 | 7.6 | 0.0 | +0.0 | 8.5 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 25.0 | +16.5 | 17.1 | 7.9 | 16.3 | +16.3 | 25.0 |
| embedder built (in 643 ms) | 195.4 | +170.4 | 59.9 | 135.5 | 27.9 | +11.6 | 213.0 |
| model files dropped | 179.1 | -16.3 | 43.6 | 135.5 | 11.6 | -16.3 | 213.0 |
| first query embedded | 180.6 | +1.5 | 43.9 | 136.7 | 12.6 | +1.0 | 213.0 |
| (pack 169.2 MB, 4947 documents, read into memory) | | | | | | | |
| pack opened | 354.6 | +174.0 | 217.8 | 136.8 | 186.0 | +173.4 | 354.6 |
| (the pool reports 112.3 MB used, 1.8 MB of summaries) | | | | | | | |
| every document loaded | 474.2 | +119.7 | 337.5 | 136.8 | 309.5 | +123.5 | 474.2 |
| (63014 chunks, 44.8 MB of chunk text, 745 bytes each) | | | | | | | |
| 281 queries searched (6.2 ms each) | 478.8 | +4.6 | 342.0 | 136.8 | 309.5 | +0.0 | 478.8 |

Rust heap peak: 312.4 MB

## SCP series 1–5, mapped

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.4 | +8.4 | 0.9 | 7.6 | 0.0 | +0.0 | 8.4 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 24.9 | +16.5 | 17.1 | 7.7 | 16.3 | +16.3 | 24.9 |
| embedder built (in 538 ms) | 195.2 | +170.4 | 59.9 | 135.4 | 27.9 | +11.6 | 213.3 |
| model files dropped | 179.0 | -16.3 | 43.6 | 135.4 | 11.6 | -16.3 | 213.3 |
| first query embedded | 180.4 | +1.4 | 43.9 | 136.5 | 12.6 | +1.0 | 213.3 |
| (pack 169.2 MB, 4947 documents, mapped) | | | | | | | |
| pack opened | 337.6 | +157.2 | 48.6 | 288.9 | 16.8 | +4.2 | 337.6 |
| (the pool reports 112.3 MB used, 1.8 MB of summaries) | | | | | | | |
| every document loaded | 470.9 | +133.3 | 168.3 | 302.6 | 140.3 | +123.5 | 470.9 |
| (63014 chunks, 44.8 MB of chunk text, 745 bytes each) | | | | | | | |
| 281 queries searched (6.3 ms each) | 478.6 | +7.8 | 172.9 | 305.7 | 140.3 | +0.0 | 478.6 |

Rust heap peak: 143.2 MB

## UESP (`uesp.en`), mapped

threads 1, queries 300

load ort

| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| process started | 8.5 | +8.5 | 0.8 | 7.6 | 0.0 | +0.0 | 8.5 |
| (model.onnx 0.0 MB in memory, tokenizer.json 16.3 MB) | | | | | | | |
| model files read | 24.9 | +16.4 | 17.1 | 7.7 | 16.3 | +16.3 | 24.9 |
| embedder built (in 569 ms) | 195.2 | +170.4 | 59.9 | 135.4 | 27.9 | +11.6 | 213.5 |
| model files dropped | 179.0 | -16.3 | 43.6 | 135.4 | 11.6 | -16.3 | 213.5 |
| first query embedded | 182.4 | +3.4 | 45.9 | 136.5 | 14.5 | +2.9 | 213.5 |
| (pack 10.6 MB, 308 documents, mapped) | | | | | | | |
| pack opened | 190.6 | +8.2 | 46.0 | 144.5 | 15.2 | +0.7 | 213.5 |
| (the pool reports 8.1 MB used, 0.1 MB of summaries) | | | | | | | |
| every document loaded | 202.4 | +11.9 | 55.9 | 146.5 | 24.5 | +9.4 | 213.5 |
| (4086 chunks, 2.4 MB of chunk text, 618 bytes each) | | | | | | | |
| 300 queries searched (4.0 ms each) | 203.8 | +1.4 | 56.6 | 147.2 | 24.5 | +0.0 | 213.5 |

Rust heap peak: 46.6 MB

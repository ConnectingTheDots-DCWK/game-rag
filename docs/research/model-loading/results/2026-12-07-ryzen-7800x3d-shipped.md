# Raw runs, 2026-12-07

1 thread; testbed/suites/uesp.en.json's queries, 300 for e5-small and 100 for e5-large. Columns:
resident, anonymous and file-backed MB, the Rust heap, peak resident.

## e5-small

### bytes


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.3 | 0.0 | 8.1 |
| model.onnx read | 137.4 | 130.0 | 7.4 | 129.2 | 137.4 |
| embedder built (686 ms) | 178.0 | 155.2 | 22.7 | 11.6 | 366.6 |
| first query embedded (4.5 ms) | 179.3 | 155.5 | 23.7 | 14.5 | 366.6 |
| 300 queries embedded (mean 3.43 ms, median 3.30, p95 5.06) | 179.3 | 155.5 | 23.7 | 14.9 | 366.6 |

against bytes: 115200 values, 115200 bit-identical, largest difference 0e0

### file


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.0 | 0.8 | 7.2 | 0.0 | 8.0 |
| embedder built (699 ms) | 181.5 | 159.4 | 22.1 | 11.6 | 253.6 |
| first query embedded (4.6 ms) | 182.9 | 159.7 | 23.2 | 14.5 | 253.6 |
| 300 queries embedded (mean 3.44 ms, median 3.28, p95 5.05) | 182.9 | 159.7 | 23.2 | 14.9 | 253.6 |

against bytes: 115200 values, 115200 bit-identical, largest difference 0e0

### ort (level 1)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.3 | 0.8 | 7.4 | 0.0 | 8.3 |
| embedder built (751 ms) | 181.0 | 45.3 | 135.7 | 11.6 | 215.6 |
| first query embedded (5.6 ms) | 184.5 | 47.7 | 136.8 | 14.5 | 215.6 |
| 300 queries embedded (mean 3.92 ms, median 3.79, p95 5.53) | 187.2 | 50.4 | 136.8 | 14.9 | 215.6 |

against bytes: 115200 values, 10697 bit-identical, largest difference 1.9034252e-2

### ort (level 2)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.3 | 0.0 | 8.2 |
| embedder built (522 ms) | 178.5 | 43.5 | 135.0 | 11.6 | 213.1 |
| first query embedded (4.7 ms) | 181.9 | 45.9 | 136.1 | 14.5 | 213.1 |
| 300 queries embedded (mean 3.46 ms, median 3.39, p95 4.90) | 183.1 | 47.0 | 136.1 | 14.9 | 213.1 |

against bytes: 115200 values, 115200 bit-identical, largest difference 0e0

### ort (level 2), DROP_MAPPED=1


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.2 | 0.8 | 7.4 | 0.0 | 8.2 |
| embedder built (506 ms) | 178.5 | 43.5 | 135.0 | 11.6 | 213.0 |
| the model's mapped pages dropped | 65.6 | 43.5 | 22.1 | 11.6 | 213.0 |
| first query embedded (5.0 ms) | 74.4 | 45.9 | 28.5 | 14.5 | 213.0 |
| 300 queries embedded (mean 3.44 ms, median 3.29, p95 4.98) | 115.9 | 47.0 | 68.9 | 14.9 | 213.0 |

against bytes: 115200 values, 115200 bit-identical, largest difference 0e0

### ort (level 3)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.2 | 0.0 | 8.1 |
| embedder built (481 ms) | 178.4 | 43.5 | 134.8 | 11.6 | 212.9 |
| first query embedded (4.5 ms) | 181.8 | 45.9 | 135.9 | 14.5 | 212.9 |
| 300 queries embedded (mean 3.46 ms, median 3.32, p95 5.13) | 183.0 | 47.0 | 135.9 | 14.9 | 212.9 |

against bytes: 115200 values, 115200 bit-identical, largest difference 0e0

## e5-large

### bytes


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.2 | 0.0 | 8.1 |
| model.onnx read | 560.2 | 552.9 | 7.3 | 552.1 | 560.2 |
| embedder built (1825 ms) | 806.5 | 785.2 | 21.4 | 11.6 | 1375.7 |
| first query embedded (36.5 ms) | 808.0 | 785.5 | 22.5 | 14.5 | 1375.7 |
| 100 queries embedded (mean 43.03 ms, median 41.24, p95 60.98) | 808.0 | 785.5 | 22.5 | 15.0 | 1375.7 |

against bytes: 102400 values, 102400 bit-identical, largest difference 0e0

### file


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.3 | 0.0 | 8.1 |
| embedder built (1818 ms) | 809.6 | 788.1 | 21.4 | 11.6 | 837.3 |
| first query embedded (37.5 ms) | 810.9 | 788.4 | 22.4 | 14.5 | 837.3 |
| 100 queries embedded (mean 43.40 ms, median 42.14, p95 60.93) | 810.9 | 788.4 | 22.4 | 15.0 | 837.3 |

against bytes: 102400 values, 102400 bit-identical, largest difference 0e0

### ort (level 1)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.2 | 0.8 | 7.4 | 0.0 | 8.2 |
| embedder built (2005 ms) | 877.6 | 319.8 | 557.9 | 11.6 | 911.1 |
| first query embedded (39.4 ms) | 881.2 | 322.2 | 559.0 | 14.5 | 911.1 |
| 100 queries embedded (mean 45.41 ms, median 43.90, p95 63.95) | 885.8 | 326.8 | 559.0 | 15.0 | 911.1 |

against bytes: 102400 values, 1401 bit-identical, largest difference 2.0890146e-2

### ort (level 2)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.2 | 0.8 | 7.4 | 0.0 | 8.2 |
| embedder built (1039 ms) | 873.5 | 316.4 | 557.1 | 11.6 | 906.8 |
| first query embedded (37.6 ms) | 876.8 | 318.4 | 558.4 | 14.5 | 906.8 |
| 100 queries embedded (mean 43.22 ms, median 41.75, p95 62.22) | 879.0 | 320.6 | 558.4 | 15.0 | 906.8 |

against bytes: 102400 values, 102400 bit-identical, largest difference 0e0

### ort (level 2), DROP_MAPPED=1


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.0 | 0.8 | 7.3 | 0.0 | 8.2 |
| embedder built (1044 ms) | 873.7 | 316.4 | 557.3 | 11.6 | 907.4 |
| the model's mapped pages dropped | 337.9 | 316.4 | 21.5 | 11.6 | 907.4 |
| first query embedded (38.2 ms) | 351.9 | 318.4 | 33.4 | 14.5 | 907.4 |
| 100 queries embedded (mean 43.27 ms, median 41.64, p95 61.41) | 391.2 | 320.6 | 70.5 | 15.0 | 907.4 |

against bytes: 102400 values, 102400 bit-identical, largest difference 0e0

### ort (level 3)


| step | RSS MB | anon | file | Rust heap | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| process started | 8.1 | 0.8 | 7.3 | 0.0 | 8.1 |
| embedder built (1025 ms) | 873.3 | 316.4 | 557.0 | 11.6 | 907.0 |
| first query embedded (37.3 ms) | 876.5 | 318.4 | 558.1 | 14.5 | 907.0 |
| 100 queries embedded (mean 43.34 ms, median 41.75, p95 61.61) | 878.7 | 320.6 | 558.1 | 15.0 | 907.0 |

against bytes: 102400 values, 102400 bit-identical, largest difference 0e0

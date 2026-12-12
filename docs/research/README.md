# Research

Investigations whose result informs a decision: the data, the script that
reads it, and what we concluded. A decision taken on the strength of one is
recorded as an ADR in `../adrs/` and links back here.

Downloaded data is never committed: each script fetches what it reads into
its own `.cache/` (git-ignored), so the repository holds only our code and
our conclusions.

| | |
| --- | --- |
| [`bootstrap-baseline/`](bootstrap-baseline/) | The first end-to-end numbers: Elsenmar, then the SRD (English, Italian, across) and SCP suites; f32 against int8; a dense/lexical weight sweep; multi-hop; scopes and leaks. |
| [`embedding-model-size/`](embedding-model-size/) | multilingual-e5-small against e5-base and e5-large, all int8: accuracy on every suite against memory, latency and pack size. |
| [`mask-size/`](mask-size/) | Accuracy against how much the asker may know: the whole corpus, a role, or the answer plus 10–100 random documents, for small and large. |
| [`uesp-baseline/`](uesp-baseline/) | First numbers on lore (UESP, 309 pages): small equals large in English, large +0.04 across languages; multi-hop is the weak point. |
| [`int8-without-vnni/`](int8-without-vnni/) | Whether the VNNI-quantised int8 model ranks as well on an AVX2-only CPU, under QEMU: it does. |
| [`steam-hardware-survey/`](steam-hardware-survey/) | How much of Steam meets the hardware floor (16 GB RAM, 8 GB VRAM). |
| [`memory/`](memory/) | Where the runtime's memory goes: the tokenizer (235 MB) and ONNX Runtime (180 MB) before any lore; in the pool, BM25's postings, not the vectors. Re-measured on today's code: 44 MB before any lore, 1.9 KB a chunk in the pool, and the pack, copied once on opening, the largest cost at 63k chunks. A Rust crate with its own workspace. |
| [`model-loading/`](model-loading/) | Loading the model from a file, or as an ORT-format model read in place: 113–535 MB less at the peak, and anonymous memory from 152 to 47 MB (e5-small), with bit-identical vectors and the same latency. A Rust crate with its own workspace. |
| [`temporal/`](temporal/) | Retrieval asked at a moment of the story: without the filter 13% of what it lists has not happened yet, 12% with the story term, 0 with it, which also finds the current holder of a role better (MRR +0.03 over the story term). Decided ADR *what-has-not-happened-is-not-retrieved*, and that ended pages are not scored down. |
| [`corpus-shape/`](corpus-shape/) | What a writer controls: a character who knows pages that resemble the answer is answered 0.05–0.14 MRR worse than one who knows as many random pages; the tails of long survey pages take first place from the pages they retell (cutting pages at 1,000 words: +0.018 MRR, +0.043 on two-page questions). |
| [`distractors/`](distractors/) | What crowds the second page of a two-page question out of the top 10 on UESP: not the wiki's navigation or hub pages but link expansion, whose links all tied. One link per hit, the most similar, finds both pages in 65% of cases instead of 53%, and keeps SCP's gain from links. |
| [`word-index/`](word-index/) | BM25's word index per document or one for the pool, on UESP and SCP text at 100k chunks: a quarter of the memory (6.7 → 1.5 KB a chunk) and a sixth of the time a question takes (24 → 3.7 ms), the same rankings, for loads that cost 0.8 ms instead of 0.13. A Rust crate with its own workspace. |
| [`vector-search/`](vector-search/) | Exact scan against USearch, sqlite-vec and LanceDB for masked search over the loaded set. A Rust crate with its own workspace. |
| [`vector-scan/`](vector-scan/) | A 1-bit prefilter or a tighter i8 kernel for the scan, on 67k real e5-small chunks: sign bits find 91% of the top 10 even when 32× the candidates are re-scored, and are not faster; `vpmaddubsw` scans 3× faster than today's kernel (2.4 → 0.8 ms at 100k) with identical results. A Rust crate with its own workspace. |
| [`embedding-threads/`](embedding-threads/) | ONNX Runtime's thread spinning in a game: after every question the pool spins about 20 ms on each thread (77 ms of CPU for 7 ms of work at 4 threads) and takes up to 22% of a busy game's work. Off, a question is 0.4-1.2 ms slower and a bake no slower; the embedder turns it off. A Rust crate with its own workspace. |
| [`aliases/`](aliases/) | Whether a document's other names help retrieval, on UESP with its redirects as aliases: as BM25 text they change nothing (MRR −0.002), and a name index costs 0.014–0.023, because two thirds of the pages a question names are context. Retrieval reads no aliases. |

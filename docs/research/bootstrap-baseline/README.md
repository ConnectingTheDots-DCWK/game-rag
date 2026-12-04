# The bootstrap's first numbers

**Question.** The first end-to-end game-rag runs (bake, scope, retrieve) can now be scored. This page asks four things:

- How well does it retrieve on a real game's text, in English, in Italian and across the two?
- Do the scoring ADR's default weights hold up?
- Should the default model be the f32 multilingual-e5-small or its int8 export?
- Does any answer ever leak a document outside the asker's scope?

**Answer (provisional).**

- **Leaks:** none.
- **Weights:** the defaults are within noise of the best weighting tried. Leaning further toward dense similarity looks slightly better everywhere.
- **Across languages:** this is the weak spot, at a mean reciprocal rank of 0.47 against 0.71 within one language. One pack per locale, as the design already has, is the way to serve Italian.
- **Model:** int8 costs a few points on English and about nothing elsewhere. It is the only variant that fits the memory budget, so it is the candidate default.

None of this is final until a larger suite exists (D&D SRD 5.1 and SCP, next). The weights stay *Proposed* in [*scoring-is-game-aware*](../../adrs/scoring-is-game-aware.md).

```sh
bash tool/fetch_model.sh && bash tool/fetch_model.sh int8
bash docs/research/bootstrap-baseline/sweep.sh     # ~1 minute
```

## Method

**Corpus.** The 17 Elsenmar narration passages, about 1,000 words in each language. Each passage is a document of one or two chunks. They were baked with `game-rag-testbed bake` from the committed manifests, so the bake uses docling's HybridChunker with each chunk's heading path embedded.

**Suites.** There are three, written by [`testbed/suites/elsenmar.py`](../../../testbed/suites/elsenmar.py) from one table:

| Suite | Questions | Pack |
| --- | --- | --- |
| `elsenmar.en` | English | English |
| `elsenmar.it` | Italian | Italian |
| `elsenmar.it-en` | Italian | English |

- **Queries:** 27, with graded judgements: 2 means it answers the question, 1 means useful context. Most are paraphrases that share few words with the passage that answers them.
- **Scoped queries:** two are asked from a scope, and the passages closest to them lie outside it:
  - `scoped-captain` is asked by someone who knows only the city after the gate.
  - `scoped-bounty` is asked by someone who knows only the gate.

**Run.**
- `game-rag-testbed run` gives each query a scope that is granted and has loaded what its asker may know: the whole corpus, unless the query says otherwise.
- It retrieves 20 chunks and keeps the first 5 distinct documents.
- Latency is per query and covers embedding plus retrieval, on 16 threads (AVX-512 VNNI).
- Peak memory is the whole testbed process, measured with `/usr/bin/time`.

**Caveats.** These limit what any number here can say:
- **Small:** with 27 queries, one query moving to rank 1 shifts MRR by up to 0.037. Differences under about 0.05 are noise.
- **Written by the retriever's author:** the questions come from the same author as the retriever. CLAUDE.md asks for better and this does not meet it.
- **Narrow:** the corpus is one night at one gate. Every passage shares the captain, the queue and the rain, which makes it hard for dense retrieval and easy for no one.

## Results

Defaults (`dense 0.7, lexical 0.3`):

| Suite | Model | MRR | R@1 | R@5 | nDCG@5 | Leak | ms / query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| en | f32 | 0.706 | 0.426 | 0.704 | 0.649 | 0 | 4.0 |
| it | f32 | 0.716 | 0.383 | 0.722 | 0.651 | 0 | 4.3 |
| it-en | f32 | 0.466 | 0.241 | 0.586 | 0.468 | 0 | 4.0 |
| en | int8 | 0.651 | 0.352 | 0.704 | 0.611 | 0 | 3.0 |
| it | int8 | 0.704 | 0.383 | 0.667 | 0.628 | 0 | 3.2 |
| it-en | int8 | 0.458 | 0.241 | 0.580 | 0.449 | 0 | 2.9 |

MRR under each weighting. Unnamed weights keep their defaults; the other terms (importance, story time, novelty, boosts, links) are inert on this corpus.

| Weights | en f32 | it f32 | it-en f32 | en int8 | it int8 | it-en int8 |
| --- | --- | --- | --- | --- | --- | --- |
| default (0.7 / 0.3) | 0.706 | 0.716 | 0.466 | 0.651 | 0.704 | 0.458 |
| dense only (`lexical=0`) | 0.717 | 0.735 | 0.478 | 0.593 | 0.676 | 0.488 |
| BM25 only (`dense=0`) | 0.640 | 0.491 | 0.160 | 0.640 | 0.491 | 0.160 |
| 0.5 / 0.5 | 0.667 | 0.685 | 0.436 | 0.670 | 0.667 | 0.423 |
| 0.85 / 0.15 | **0.731** | **0.735** | 0.475 | 0.626 | 0.667 | 0.469 |
| 0.3 / 0.7 | 0.642 | 0.629 | 0.420 | 0.627 | 0.648 | 0.404 |

What each model costs:

| | f32 | int8 (`model_qint8_avx512_vnni`) |
| --- | --- | --- |
| model file | 470 MB | 118 MB |
| peak memory: bake or run of `elsenmar.en` | 1.63 GB | 0.66 GB |
| bake, 17 passages | 1.80 s | 0.96 s |
| query: embedding plus retrieval | ~4 ms | ~3 ms |

## What we read in it

1. **Nothing leaks.** Every run scores a leak of 0, including the two scoped queries.
   - This is checked by a test, not just observed. The testbed fails any run or score with a leak.
   - `game_rag_answers_the_scoped_elsenmar_suite_without_a_leak` runs this suite on every model-equipped CI run.
   - Granting the scoped queries the whole corpus instead makes both of them leak.
2. **The default weights are within noise of the best tried.** Moving toward dense similarity (0.85 / 0.15, or dense alone) gains 0.01–0.03 MRR with f32, which is under one query.
   - BM25 alone is clearly worse: the questions paraphrase rather than quote.
   - Across languages BM25 is useless, with an MRR of 0.16 from BM25 alone. Its min-max-normalised noise costs the default fusion a little there.
   - Nothing here justifies changing the defaults. Two things are worth trying on the larger suite:
     - a higher dense weight
     - fusion that gives the lexical term no weight when the query shares no terms with the loaded set
3. **Italian is as good as English, but Italian against English is not.** Italian on its own pack scores the same as English on its own (0.72 against 0.71), so the model handles Italian. Crossing languages loses a third of the MRR.
   - This supports one pack per locale, which the bake already produces. A game should not rely on Italian questions over an English-only pack.
4. **int8 is the candidate default.** It loses 0.05 MRR on English, which is about two queries, 0.01 on Italian, and nothing across languages. It is a quarter of the size, bakes in half the time, and peaks at 0.66 GB of memory.
   - The f32 model's 1.63 GB peak is over the whole 0.5–1 GB budget the runtime has for retrieval. With f32, a game would spend its memory on the embedder rather than on lore.
   - Part of that peak is ours: the model's bytes are read into memory and ONNX Runtime keeps its own copy. Loading from a file path might halve it, but the gap to int8 would remain.
   - Upstream's only int8 export is tuned for AVX-512 VNNI, and that is the CPU it was measured on. Its speed on the hardware floor's CPUs, which mostly lack VNNI, is unmeasured, and so are its numbers on the larger suite. Both are needed before the switch.
5. **Where it misses** (English, f32, defaults):
   - Nothing relevant in the top 5: `kill-captain`, `inside-unnoticed`, `watched`.
   - Relevant, but not first: `climb`, `how-many-guards`, `why-come`, `uphill`, `word-spreads`, `roof`, `rest`, `watch-rounds`.
   - These are questions about intent and consequence over second-person prose, where every passage mentions the captain or the queue. A larger corpus with more varied documents will say whether the problem is the model or this corpus.

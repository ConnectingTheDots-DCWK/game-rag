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
bash tool/fetch_model.sh && bash tool/fetch_model.sh f32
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

## Larger suites: SRD and SCP (2026-12-04)

```sh
bash tool/fetch_model.sh && bash tool/fetch_model.sh f32
python3 -I testbed/corpora/scp/fetch.py
bash docs/research/bootstrap-baseline/sweep.sh srd.en srd.it srd.it-en scp.en   # ~15 minutes
```

**Corpora.**
- **SRD:** 318 D&D SRD 5.1 spells, in English and Italian.
- **SCP:** 200 SCP Foundation articles, in English.

**Suites** (see `testbed/README.md`):
- **Generation:** a small local model (qwen3:4b) wrote one question per document. It was told not to name the document, and questions that did were dropped.
- **SRD:** the questions were also translated into Italian.
- **SCP:** 46 questions span two linked articles (multi-hop).
- **Scoped copies:**
  - SRD: asked as a class that does or doesn't have the spell.
  - SCP: asked at clearance level 1 (Safe only) or 2 (Safe and Euclid).

The suites have 409, 392, 392 and 281 queries, of which 356, 343, 343 and 251 are answerable.

**Caveats.** These are different from Elsenmar's:
- **Undercounted relevance:** each question is judged against its source document only. A generic need such as *"how can I protect my party from a spellcaster?"* has several right spells, and all but one count as misses.
- **Uneven question quality:** a 4B model wrote the questions. Some copy phrases from the text, which flatters BM25. Some Italian translations are clumsy, which penalises the Italian suites.
- **SCP is easy:** to keep the designation out of the questions, each object is described in a few words ("the plastic toothbrush with radiation effects"). Those words are distinctive, and BM25 alone reaches an MRR of 0.93.

Read the absolute numbers as a floor. The comparisons between configurations are what these suites are for.

### MRR by weighting (f32 | int8)

| Weights | srd.en | srd.it | srd.it-en | scp.en |
| --- | --- | --- | --- | --- |
| default (0.7 / 0.3) | 0.408 \| 0.409 | 0.261 \| 0.238 | 0.169 \| 0.159 | 0.930 \| 0.924 |
| dense only | 0.303 \| 0.279 | 0.197 \| 0.185 | 0.174 \| 0.159 | 0.785 \| 0.786 |
| BM25 only | 0.306 \| 0.306 | 0.187 \| 0.187 | 0.048 \| 0.048 | 0.933 \| 0.933 |
| 0.5 / 0.5 | **0.410** \| 0.407 | **0.264** \| 0.255 | 0.114 \| 0.102 | **0.948** \| 0.947 |
| 0.85 / 0.15 | 0.371 \| 0.366 | 0.231 \| 0.223 | **0.185** \| 0.169 | 0.874 \| 0.855 |
| 0.3 / 0.7 | 0.373 \| 0.374 | 0.231 \| 0.227 | 0.091 \| 0.084 | 0.940 \| 0.943 |

Leak: 0 in all 48 runs. Latency per query, covering embedding plus retrieval over all loaded documents: about 5.2 ms with f32 and 3.9 ms with int8.

### By kind of query (default weights, f32)

| | Queries | MRR | R@10 |
| --- | --- | --- | --- |
| SRD, single | 303 | 0.396 | 0.611 |
| SRD, scoped to a class | 53 | 0.472 | 0.698 |
| SCP, single | 164 | 0.931 | 0.970 |
| SCP, multi-hop (both articles in the top 10) | 46 | 0.931 | 0.783 |
| SCP, scoped to a clearance | 41 | 0.923 | 0.976 |

Unanswerable scoped queries (49 SRD, 30 SCP) are judged on leaks alone. Their leak rate is 0.

### What we read in it

1. **The hybrid beats either half, and the defaults hold.** On SRD in English, the default 0.7 / 0.3 scores 0.41. Dense alone and BM25 alone both score about 0.30. Moving toward dense (0.85 / 0.15) costs 0.04. Elsenmar had hinted the other way, by less than one query; with 356 queries the default is within 0.01 of the best mix on both English suites. The defaults stay.
2. **Lexical fusion hurts across languages.** Over the English pack, Italian questions score 0.169 with the default, against 0.185 with less lexical weight and 0.048 with BM25 alone. That is the same pattern Elsenmar showed. The fix worth building is a lexical term that drops out when the query's terms barely occur in the loaded set, not a different global weight.
3. **int8 matches f32 on the larger suites:** within 0.01 MRR on srd.en and scp.en, and 0.01–0.02 lower on the Italian ones. It is a quarter of the size, 25% faster per query, and 0.66 GB at peak against 1.63 GB. That settles the model, pending a CPU without AVX-512 VNNI: **int8 should be the default.**
4. **Italian trails English on SRD** (0.26 against 0.41), which it didn't on Elsenmar. These suites can't separate the two causes:
   - **Translations:** the generated Italian questions are noticeably weaker.
   - **Morphology:** Italian inflects more than English, and BM25 has no stemming, so related word forms don't match.

   A hand-checked sample of Italian questions would settle which.
5. **Multi-hop is where retrieval is weakest:** both linked articles appear in the top 10 for 78% of those questions, against 97% for single-article ones. Link expansion is on by default: a hit pulls in the best chunk of each loaded document it links to, at half its score. These questions are where to tune it.
6. **Scoping does what it should.** Scoped questions score higher than unscoped ones, because a smaller loaded set means fewer distractors. No scoped or unanswerable question has ever returned a document outside its scope.

## Tuning on the larger suites (2026-12-04)

Three changes, each answering one finding above. Before means the earlier
defaults (`lexical_coverage=0,link=0.5,backlink=0`); after means the new
ones.

```sh
target/release/game-rag-testbed run testbed/suites/<suite>.json --weights lexical_coverage=0,link=0.5,backlink=0
target/release/game-rag-testbed run testbed/suites/<suite>.json
```

**1. BM25 is gated on coverage.** The share of a query's distinct words
that occur anywhere in the loaded text separates the languages cleanly:

| Suite | 5th pct | median | 95th pct |
| --- | --- | --- | --- |
| srd.en | 0.70 | 0.82 | 0.93 |
| srd.it | 0.58 | 0.73 | 0.90 |
| srd.it-en | 0.00 | 0.11 | 0.23 |
| scp.en | 0.95 | 1.00 | 1.00 |
| elsenmar.en / .it | 0.44 / 0.40 | 0.67 / 0.67 | 0.86 / 0.86 |
| elsenmar.it-en | 0.00 | 0.00 | 0.25 |

BM25 now fades out below 30% coverage and is gone at 15%. A floor anywhere
from 0.1 to 0.3 leaves every same-language suite as it was. On
srd.it-en the floors score between 0.174 and 0.180, so 0.15 was picked from
the distribution, not from that noise.

**2. Links are followed backwards too, and both directions join at 0.75.**
Of the multi-hop questions that still missed an article, the missing one was
as often the article that links (8) as the one linked to (7). A sweep of
`link` and `backlink` on scp.en:

| link / backlink | MRR | both in top 5 | both in top 10 | single-article, all in top 10 |
| --- | --- | --- | --- | --- |
| 0.5 / 0 (before) | 0.931 | 0.52 | 0.59 | 0.97 |
| 0.75 / 0 | 0.931 | 0.57 | 0.65 | 0.97 |
| 0.75 / 0.5 | 0.931 | 0.57 | 0.67 | 0.97 |
| **0.75 / 0.75** | 0.931 | 0.57 | **0.70** | 0.97 |
| 0.9 / 0.9 | 0.931 | 0.63 | 0.70 | 0.96 |
| 1.0 / 0 | 0.683 | 0.48 | 0.59 | 0.96 |

At 1.0 a linked chunk ties its parent and can displace it. Most of the
remaining misses are questions the generator wrote about one object only
(*"the minimum number of personnel required to engage the reptile-like
creature"*), which judge two articles relevant where one answers.

**3. The Italian gap is the translations.** See
[italian-sample.md](italian-sample.md). In 30 questions checked by hand:
- 5 translations change what is asked;
- 5 leave game terms in English;
- on the 20 faithful ones, Italian ranks as well as English.

Crossing languages costs about half of dense retrieval's MRR in either
direction, which is the model's alignment. Stemming waits for regenerated
Italian questions.

### Before and after (MRR, default weights)

| Suite | f32 before | f32 after | int8 before | int8 after |
| --- | --- | --- | --- | --- |
| srd.en | 0.408 | 0.408 | 0.409 | 0.409 |
| srd.it | 0.261 | 0.261 | 0.238 | 0.238 |
| srd.it-en | 0.169 | **0.177** | 0.159 | **0.162** |
| scp.en | 0.930 | 0.930 | 0.924 | 0.924 |
| elsenmar.en | 0.706 | 0.706 | 0.651 | 0.651 |
| elsenmar.it | 0.716 | 0.716 | 0.704 | 0.704 |
| elsenmar.it-en | 0.466 | **0.478** | 0.458 | **0.488** |

Multi-hop, both articles in the top 10: f32 0.59 → 0.70, int8 0.61 → 0.67.
Leak is 0 in every run.

The gains are small because the cross-lingual loss is mostly the model, not
the fusion: the gate brings the hybrid back to where dense alone is, and a
little above it. No same-language number moved.

**int8 is now the default.** The check that remained: int8 queries run on
an AVX2-only CPU, against a pack baked on a VNNI one, which is what a player
with an older CPU would get. Run under QEMU user mode as a Haswell:

```sh
qemu-x86_64-static -cpu Haswell target/release/game-rag-testbed run \
  testbed/suites/srd.en.json --model .cache/models/multilingual-e5-small-int8
```

MRR 0.401 against 0.409 natively (±0.04 at 95% on this suite); recall@10
0.607 in both; leak 0. The script and the record are in
[int8-without-vnni](../int8-without-vnni/). The emulated latency, about 200 ms, is QEMU's and
says nothing about a real CPU.

Switching to int8 exposed one difference from f32. A dynamically quantised
model scales activations over the whole batch, so a chunk embedded beside
its document's other chunks got a slightly different vector than alone
(cosine about 0.996). A question is always embedded alone, and before this
change editing one chunk moved its neighbours. The bake now embeds each
chunk alone by default (`Options::batch` = 1). That changes no number
beyond noise, and a whole SRD run, bake included, takes 8 s.

### The new defaults (int8, chunks embedded alone, the tuned weights)

| Suite | MRR | R@10 | leak | ms per query |
| --- | --- | --- | --- | --- |
| srd.en | 0.403 | 0.604 | 0 | 3.9 |
| srd.it | 0.246 | 0.431 | 0 | 3.9 |
| srd.it-en | 0.169 | 0.335 | 0 | 3.8 |
| scp.en | 0.929 | 0.944 | 0 | 4.1 |
| elsenmar.en | 0.651 | 0.704 | 0 | 2.9 |
| elsenmar.it | 0.704 | 0.667 | 0 | 2.7 |
| elsenmar.it-en | 0.488 | 0.580 | 0 | 2.8 |

SCP multi-hop, both articles in the top 10: 0.63.

How much each figure can be trusted: by bootstrap, the 95% interval on MRR
is about ±0.04 on the SRD suites, ±0.03 on SCP and ±0.14 on Elsenmar. A
difference between configurations smaller than about 0.02 on SRD is not
evidence either way.

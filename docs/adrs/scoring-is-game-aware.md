# Scoring is game-aware, transparent and the host's to weigh

- **Status:** Proposed — the terms are agreed; the formula and default
  weights are settled on the testbed's suites
- **Date:** 2026-12-04

## Context

Ranking by semantic similarity alone (and perhaps BM25) is what general RAG
frameworks do, and in a game it makes characters bring up lore that is
close in meaning but wrong for the moment, or the same lore every turn. The
Generative Agents architecture (Park et al., 2023) scores memories by
relevance, importance and recency; a game needs the same idea adapted to
static, authored knowledge.

## Decision

A chunk's score is a weighted sum of normalised terms, each one visible in
the result's explanation ([*game-rag-never-calls-a-model*](game-rag-never-calls-a-model.md)):

| term | from | meaning |
| --- | --- | --- |
| **relevance** | the query | dense similarity fused with BM25 |
| **importance** | the pack | an author-assigned weight per document or chunk |
| **story time** | the pack + the query | how far a document's optional story-time stamp is from the "now" the host passes |
| **novelty** | the scope | a penalty for chunks this scope was given recently, so a character does not repeat itself |
| **boost** | the query | per-document weights the host attaches for this query, saying "this matters now" without the library knowing why |

After scoring, a strong hit may pull in a linked document's chunk
(links kept in the pack at bake time), always inside the scope's mask:
of its links, the one most similar to the query.

The host can change every weight per scope or per query, or replace the
scorer outright.

## Consequences

- Novelty is the one piece of state the library keeps per scope; it is
  bounded, resettable, and counted in the budget.
- Each term needs a suite that shows it helps; a term that does not move
  the numbers is removed.
- *As first built (2026-12-04), still to be judged on the suites:*
  candidates are the dense top `4k` (at least 32) and the BM25 top `4k`,
  both within the scope's loaded set, with BM25's statistics taken from
  that set too, so an invisible document cannot shift a score. Dense and
  BM25 are min-max normalised over the candidates, which stretches small
  differences when there are few: whether raw cosines or another fusion
  (reciprocal rank) rank better is the suites' question. Importance goes
  through `tanh`; story time halves every `story_half_life` units into the
  past and is 0 for the future. The scorer is the `Scorer` trait, with
  `Weights` as the weighted-sum default.
- *First numbers (2026-12-04,
  [bootstrap-baseline](../research/bootstrap-baseline/)):* on the 27-query
  Elsenmar suites the defaults are within noise of every dense/lexical
  split tried; a higher dense weight looks slightly better, BM25 alone is
  clearly worse, and across languages it is noise. Too small a suite to
  move a default; the SRD and SCP suites decide.
- *On the SRD and SCP suites (2026-12-04, same page):* the default 0.7 /
  0.3 is within 0.01 MRR of the best split on both English suites, and
  clearly above dense alone or BM25 alone (0.41 against 0.30 on SRD); a
  higher dense weight costs 0.04. The defaults stay. Across languages the
  lexical term only adds noise: a fusion that drops it when query terms
  barely occur is the next thing to try.
- *Tuned on the same suites (2026-12-04,
  [bootstrap-baseline](../research/bootstrap-baseline/#tuning-on-the-larger-suites)):*
  BM25 now counts only when enough of the query's distinct words occur in
  the loaded set (`lexical_coverage`, 0.15: off at 15%, in full from
  30%). Same-language queries cover 60–100% of their words and Italian
  questions over English text at most about 25%, so the gate sorts them
  without knowing either language. Link expansion follows links backwards
  too (`backlink`), and both directions join at 0.75 of the hit's score.
  On the multi-hop questions, both articles reach the top 10 in 70% of
  cases instead of 59%, and single-article questions do not move.
- *On a wiki (2026-12-09,
  [distractors](../research/distractors/)):* each hit brings one linked
  document, the one whose best chunk is most similar to the query, not
  all of them. Every link of a hit joined at the same score, so on UESP,
  31 links a page, one hit filled the top 10 with its links in pack
  order; the tuning above ran on SCP, 0.4 links a page, and never saw it.
  With one link per hit both pages of a UESP hop question reach the top
  10 in 65% of cases instead of 53% (paired 95% interval +7 to +17
  points; 63% instead of 52% across languages), SCP's multi-hop questions
  keep their gain from links (65% against 63%, where no links gives 52%),
  and two or three links per hit are worse than one on every UESP suite.
  Scoring hub pages down, by how many pages link to them, loses at every
  strength: a third of the hop questions need a hub.

## Options considered

- **Similarity only.** The failure this decision exists to fix.
- **A learned reranker.** A cross-encoder on the CPU is a candidate optional
  stage, not a replacement: it cannot know importance, story time or what
  the host wants boosted.

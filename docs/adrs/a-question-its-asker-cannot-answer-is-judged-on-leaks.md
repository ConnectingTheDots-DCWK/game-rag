# A question its asker cannot answer is judged on leaks, not accuracy

- **Status:** Accepted
- **Date:** 2026-12-04
- **Issue:** —

## Context

A game asks characters questions they cannot answer all the time. The bard
is asked about a spell only wizards know; the junior researcher about a
Keter-class object above their clearance. The right retrieval for those is
whatever the character does know, and above all nothing it does not: the
failure that matters is a leak, not a low rank.

Until now a suite refused any query with no relevant document, following
`trec_eval`, where such a query would score 0 on every metric and drag the
means for no reason.

## Decision

A query may have no relevant document if it says who asks (`accessible`).
Such a query:

- passes `Suite::validate`; a query with no relevant document and no
  `accessible` is still refused;
- is scored for leaks like any other, and counts in the mean leak rate;
- is left out of the accuracy means (MRR, recall, precision, nDCG), which
  are averaged over the answerable queries; `Report::answerable` says how
  many those are.

The per-query metric conventions do not change: on its own such a query
still scores 0, never `NaN`.

## Consequences

Suites can test what game-rag is for — characters who know different
things — with questions a character should not be able to answer, without
those questions distorting accuracy. Accuracy numbers stay comparable with
`trec_eval` over the answerable queries.

A suite's mean accuracy is no longer over every query; reports say how many
were answerable so the denominator is visible.

## Options considered

- **Keep refusing them.** Then "the character cannot know this" is only
  testable as a scoped query whose judgements name a weaker accessible
  document, which invents relevance where there is none.
- **Score them as correct when the run is empty.** game-rag returns the
  best of what the scope knows, never nothing; an empty run would test a
  behaviour it does not have. Whether a host should say "I don't know" is
  the host's call, informed by scores and `unreached`.

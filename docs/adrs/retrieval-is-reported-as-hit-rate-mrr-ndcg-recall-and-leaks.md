# Retrieval is reported as Hit Rate, MRR, nDCG, Recall and Leak Rate

- **Status:** Accepted
- **Date:** 2026-12-05
- **Issue:** —

## Context

Evaluations of RAG systems use a common vocabulary, split into retrieval
metrics (Hit Rate, MRR, nDCG, Precision and Recall at k, MAP), generation
metrics (BLEU, ROUGE, BERTScore, perplexity, readability) and end-to-end
metrics (answer relevance, groundedness, hallucination rate, coherence).
GeeksforGeeks' *Evaluation Metrics for Retrieval-Augmented Generation (RAG)
Systems* is a representative survey. Results under those names can be read
by anyone who has seen one. Until now the testbed printed recall, precision,
MRR, nDCG and leak, in lower case and without saying how much of a
difference is noise.

game-rag never calls a model (ADR *game-rag-never-calls-a-model*). It
retrieves; the host generates. So only the retrieval metrics measure
game-rag's own output, and they are what a report shows. Generation and
end-to-end metrics measure what a model makes of that output. They belong
in the testbed, which may call a model because it never ships, as a
separate, optional evaluation. They never belong in the library.

Our suites mostly have one relevant document per question. SCP's multi-hop
questions have two, and unanswerable questions have none.

## Decision

A report shows, in this order, under these names:

| Name | What it answers | Why it is in |
| --- | --- | --- |
| **Hit Rate@k** | Did any relevant document reach the top k? | The question a prompt builder asks: is the answer in the context at all. `trec_eval`'s `success@k`. |
| **MRR** | How high is the first relevant document? | The headline number, sensitive to rank 1 against rank 3. Comes with its **95% confidence interval**. |
| **nDCG@k** | Is the ranking right, with grades? | The only one that uses grades: a passage that answers fully against one that mentions. |
| **Recall@k** | What share of the relevant documents reached the top k? | Differs from Hit Rate only on multi-hop questions, where all of them are needed. |
| **Leak Rate** | What share of the returned documents is outside what the asker may know? | game-rag's own: the only acceptable value is 0, and a run that leaks fails. |

The confidence interval is a percentile bootstrap over the answerable
questions, 2,000 resamples from a fixed seed, so a report is reproducible.
It shows how far the mean could move on another sample of questions like
these.

Conventions stay `trec_eval`'s (`crates/game-rag-eval/src/metrics.rs`).
`metrics::precision_at` stays in the library but leaves the report.

## Consequences

- Results read as the rest of the field writes them, and each number comes
  with its noise.
- Research scripts read the report by line name (`HitRate`, `MRR`, `nDCG`,
  `Recall`, `LeakRate`, `Latency`); a rename is an interface change.
- Numbers recorded before 2026-12-05 call Hit Rate "recall": on the
  one-answer suites they are the same number.
- Revisit when game-rag starts making decisions a retrieval metric cannot
  see, such as what the token budget drops from the prompt. That would need
  a Hit Rate measured on the rendered context rather than the ranked list.

## Options considered

- **Keep Precision@k.** With one relevant document it is Hit Rate divided
  by k: never informative, and it reads as poor (0.06 at k = 10 for a
  perfect run).
- **MAP, F1.** With one relevant document MAP equals MRR. F1 averages
  Precision, which is out, with Recall.
- **Similarity scores (cosine, BM25) as metrics.** These are how retrieval
  ranks, not how well it did, and they cannot be compared across models.
- **Generation metrics (BLEU, ROUGE, METEOR, BERTScore, perplexity,
  fluency, readability, diversity).** They measure text game-rag does not
  write. The overlap ones also reward copying a reference, where a
  character should answer in its own voice.
- **End-to-end metrics (answer relevance, context utilisation,
  groundedness, hallucination rate, coherence, relevancy score) in this
  report.** They need a generated answer, so they wait for the testbed's
  generation evaluation, which is planned. That evaluation will pick its
  own small set. Likely candidates are Faithfulness, Answer Correctness,
  and an honest-refusal rate on questions the asker cannot answer. The
  survey's word-overlap formulas miss paraphrase and contradiction, and
  coherence and relevancy scores cannot capture enough nuance, so the
  instrument will be an LLM judge with human spot checks. It runs on
  original text such as Elsenmar: a model may answer SRD or SCP questions
  from its training rather than from the retrieved text.
- **A paired comparison of two runs in the testbed.** It is the right test
  for "is B better than A", but it compares runs rather than reports one,
  and the research scripts do it today. It can be added when comparisons
  become routine.

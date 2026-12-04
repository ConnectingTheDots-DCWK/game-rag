# How much accuracy the small embedding model costs

**Question.** game-rag defaults to multilingual-e5-small, int8: 118 MB of
weights, 384 dimensions. How much better does multilingual-e5-large do, and
what does it cost? Its int8 export is 562 MB, 1,024 dimensions, the same
tokenizer, prefixes and window. The answer says whether the small model is
a fair trade or the main limit on accuracy.

```sh
bash tool/fetch_model.sh && bash tool/fetch_model.sh large-int8
OUT=/tmp/e5 bash docs/research/embedding-model-size/sweep.sh
```

Run on 2026-12-04 on an AMD Ryzen 7 7800X3D, with the tuned defaults of
`feat/retrieval-tuning`: chunks embedded alone, BM25 gated on coverage,
links followed both ways.

## Accuracy

MRR, default weights (dense 0.7 / BM25 0.3). The difference is paired, with
a 95% bootstrap interval over the suite's answerable queries:

| Suite | small | large | large − small | dense only, small → large |
| --- | --- | --- | --- | --- |
| srd.en | 0.403 | **0.487** | +0.083 [+0.054, +0.114] | 0.278 → 0.407 |
| srd.it | 0.246 | **0.329** | +0.082 [+0.051, +0.115] | 0.181 → 0.265 |
| srd.it-en | 0.169 | **0.304** | +0.135 [+0.100, +0.174] | 0.166 → 0.298 |
| scp.en | **0.929** | 0.909 | −0.020 [−0.041, −0.002] | 0.782 → 0.803 |
| elsenmar.en | 0.651 | **0.779** | +0.128 [+0.047, +0.217] | 0.593 → 0.790 |
| elsenmar.it | 0.704 | 0.785 | +0.081 [−0.001, +0.169] | 0.676 → 0.812 |
| elsenmar.it-en | 0.488 | **0.694** | +0.207 [+0.074, +0.349] | 0.488 → 0.694 |

Recall@10 on srd.en goes from 0.60 to 0.69. Both articles of a multi-hop
question are in the top 10 for 0.63 of questions with small and 0.65 with
large. Leak is 0 in every run.

Weights with large (MRR):

| | srd.en | srd.it | srd.it-en | scp.en |
| --- | --- | --- | --- | --- |
| 0.7 / 0.3 (default) | **0.487** | **0.329** | 0.304 | 0.909 |
| 0.85 / 0.15 | 0.465 | 0.310 | 0.300 | 0.869 |
| 0.5 / 0.5 | 0.438 | 0.302 | **0.307** | **0.940** |

## Cost

| | small int8 | large int8 |
| --- | --- | --- |
| Weights | 118 MB | 562 MB |
| Peak memory of a run (testbed, pack baked) | 643 MB | 1,644 MB |
| Query latency (embedding + retrieval) | 3.8–4.2 ms | 12–18 ms |
| SRD pack, English | 1.9 MB | 4.4 MB |
| SCP pack | 4.7 MB | 10.4 MB |
| Bake plus one run, no pack cached: SRD English / SCP | about 8 s / 20 s | 34 s / 99 s |

## What we read in it

1. **The small model is the main limit on accuracy.** Large is better by
   0.08 MRR on SRD in both languages and by 0.13 across languages. Every
   interval excludes zero by a wide margin. That is more than all of this
   round's scoring work moved. The cross-lingual gap mostly closes: Italian
   questions over English text go from 0.17 to 0.30, close to Italian over
   Italian. That confirms the earlier reading that the loss was the model's
   alignment, not the fusion.
2. **It does not fit the budget as it stands.** The 1.6 GB peak is over the
   0.5–1 GB retrieval budget, and the weights alone are 562 MB. Latency of
   12–18 ms is acceptable for dialogue, not for per-frame use. Bakes take
   about 5 times longer, which matters only to authors.
3. **SCP is the exception, and it is the suite's fault.** Its questions
   carry distinctive descriptions that BM25 matches exactly. Large leans on
   the vectors and loses 0.02 there. With large, 0.5 / 0.5 suits SCP and
   0.7 / 0.3 suits SRD, so the default weights stay.
4. **Most of the peak is not the weights.** Small has 118 MB of weights and
   a 643 MB peak; large has 562 MB and a 1,644 MB peak. ONNX Runtime's
   arena and activations account for the rest, and that is where memory
   can be won: arena settings, sequence-length caps, a single intra-op
   thread.

## Next

- **multilingual-e5-base int8** (279 MB, 768 dimensions; upstream has the
  export): the middle point. If it keeps most of large's gain within the
  budget, it is the candidate default.
- **ONNX Runtime memory settings**, measured on large and base: arena off
  or shrunk, memory patterns, threads. If large comes down under about
  1 GB, it becomes an option for games that can spend the RAM.
- **An option, not a default**, whatever the outcome: the model is
  already a bake-time choice, and a pack records its model.

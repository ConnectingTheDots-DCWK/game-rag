# How much accuracy the small embedding model costs

**Question.** game-rag defaults to multilingual-e5-small, int8: 118 MB of
weights, 384 dimensions. How much better does multilingual-e5-large do, and
what does it cost? Its int8 export is 562 MB, 1,024 dimensions, the same
tokenizer, prefixes and window. multilingual-e5-base sits between them:
279 MB, 768 dimensions. The answer says whether the small model is a fair
trade or the main limit on accuracy.

```sh
bash tool/fetch_model.sh; bash tool/fetch_model.sh base-int8
bash tool/fetch_model.sh large-int8
OUT=/tmp/e5 bash docs/research/embedding-model-size/sweep.sh
```

Run on 2026-12-04 on an AMD Ryzen 7 7800X3D, with the tuned defaults of
`feat/retrieval-tuning`: chunks embedded alone, BM25 gated on coverage,
links followed both ways. Base was run the same evening, same commit.

## Accuracy

MRR, default weights (dense 0.7 / BM25 0.3). The difference is paired, with
a 95% bootstrap interval over the suite's answerable queries:

| Suite | small | base | large | base − small | large − small | dense only, small → base → large |
| --- | --- | --- | --- | --- | --- | --- |
| srd.en | 0.403 | 0.382 | **0.487** | −0.021 [−0.049, +0.006] | +0.083 [+0.054, +0.114] | 0.278 → 0.322 → 0.407 |
| srd.it | 0.246 | 0.280 | **0.329** | +0.033 [+0.001, +0.066] | +0.082 [+0.051, +0.115] | 0.181 → 0.208 → 0.265 |
| srd.it-en | 0.169 | 0.199 | **0.304** | +0.030 [−0.004, +0.065] | +0.135 [+0.100, +0.174] | 0.166 → 0.192 → 0.298 |
| scp.en | **0.929** | 0.924 | 0.909 | −0.005 [−0.028, +0.018] | −0.020 [−0.041, −0.002] | 0.782 → 0.764 → 0.803 |
| elsenmar.en | 0.651 | 0.776 | **0.779** | +0.125 [+0.033, +0.222] | +0.128 [+0.047, +0.217] | 0.593 → 0.717 → 0.790 |
| elsenmar.it | 0.704 | 0.698 | **0.785** | −0.006 [−0.090, +0.071] | +0.081 [−0.001, +0.169] | 0.676 → 0.749 → 0.812 |
| elsenmar.it-en | 0.488 | **0.700** | 0.694 | +0.212 [+0.095, +0.345] | +0.207 [+0.074, +0.349] | 0.488 → 0.700 → 0.694 |

Large is ahead of base on all three SRD suites, by 0.05 to 0.11, every
interval clear of zero.

Recall@10 on srd.en is 0.60 with small, 0.60 with base, 0.69 with large. Both articles of a multi-hop
question are in the top 10 for 0.63 of questions with small and 0.65 with
large. Leak is 0 in every run.

Weights with large (MRR):

| | srd.en | srd.it | srd.it-en | scp.en |
| --- | --- | --- | --- | --- |
| 0.7 / 0.3 (default) | **0.487** | **0.329** | 0.304 | 0.909 |
| 0.85 / 0.15 | 0.465 | 0.310 | 0.300 | 0.869 |
| 0.5 / 0.5 | 0.438 | 0.302 | **0.307** | **0.940** |

Weights with base (MRR): no split rescues it on SRD.

| | srd.en | srd.it | srd.it-en | scp.en |
| --- | --- | --- | --- | --- |
| 0.85 / 0.15 | 0.378 | 0.253 | 0.195 | 0.853 |
| 0.7 / 0.3 (default) | 0.382 | 0.280 | 0.199 | 0.924 |
| 0.6 / 0.4 | 0.383 | 0.284 | 0.200 | 0.941 |
| 0.5 / 0.5 | 0.373 | 0.268 | 0.194 | **0.952** |

## Cost

| | small int8 | base int8 | large int8 |
| --- | --- | --- | --- |
| Weights | 118 MB | 279 MB | 562 MB |
| Peak memory of a run (testbed, pack baked) | 643 MB | 1,040 MB | 1,644 MB |
| Query latency (embedding + retrieval) | 3.8–4.2 ms | 4.1–6.7 ms | 12–18 ms |
| SRD pack, English | 1.9 MB | 3.4 MB | 4.4 MB |
| SCP pack | 4.7 MB | 8.1 MB | 10.4 MB |
| Bake plus one run, no pack cached: SRD English / SCP | about 8 s / 20 s | 16 s / – | 34 s / 99 s |

Peak memory grows by about 2.2 times the weights: 525, 760 and 1,080 MB
above the weights for small, base and large, consistent with ONNX Runtime
holding the weights twice (as loaded and pre-packed) over a baseline of
roughly 400 MB.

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
4. **Base is not a middle point.** It costs 1 GB at peak, about where the
   budget ends, and buys +0.03 on Italian SRD while English SRD is no better
   (−0.02, within noise). Its large gains are on Elsenmar, 27 questions,
   where large does as well. Large is 0.05–0.11 ahead of it on every SRD
   suite. If more accuracy is to come from the model, it comes from large.
5. **Most of the peak is not the weights.** Small has 118 MB of weights and
   a 643 MB peak; large has 562 MB and a 1,644 MB peak. ONNX Runtime's
   arena and activations account for the rest, and that is where memory
   can be won: arena settings, sequence-length caps, a single intra-op
   thread.

## Next

- ~~**multilingual-e5-base int8**~~: measured, above. Not worth its memory.
- **ONNX Runtime memory settings**, measured on small and large: arena off
  or shrunk, memory patterns, pre-packing, threads, and how much of the
  ~400 MB baseline is the testbed rather than the model. If large comes
  down under about 1 GB, it becomes an option for games that can spend the
  RAM.
- **An option, not a default**, whatever the outcome: the model is
  already a bake-time choice, and a pack records its model.

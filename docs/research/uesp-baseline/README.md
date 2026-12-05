# First numbers on lore: the UESP suites

**Question.** How does game-rag do on the kind of text it is for? Lore, at
realistic size, linked, asked about by name. And does that change what
SRD, a catalogue, said about the model?

**Corpus and suites** ([testbed README](../../../testbed/README.md)): 309
pages of UESP's Lore namespace around Skyrim, about 430,000 words, with
9,692 links between them. 682 questions written by qwen3.6-27b: 309
single-page, 186 needing two linked pages, and 192 asked by a scholar or a
traveller, 94 of whom cannot know the answer. The same questions in
Italian, asked over the English pages. Defaults of `feat/named-metrics`
(#14), both models int8, run on 2026-12-05.

```sh
python3 -I testbed/corpora/uesp/fetch.py
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.en.json
OUT=/tmp/masks bash docs/research/mask-size/run.sh "small large" "uesp.en uesp.it-en"
```

## Results

| Suite | Model | Hit Rate@1 | Hit Rate@10 | MRR (95% CI) | Recall@10 | Latency | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uesp.en | small | 0.806 | 0.986 | 0.880 (0.858–0.901) | 0.913 | 4.5 ms | 662 MB |
| uesp.en | large | 0.793 | 0.988 | 0.876 (0.856–0.896) | 0.921 | 17.7 ms | 1,687 MB |
| uesp.it-en | small | 0.648 | 0.951 | 0.760 (0.733–0.787) | 0.879 | 4.3 ms | 662 MB |
| uesp.it-en | large | 0.697 | 0.966 | 0.800 (0.774–0.825) | 0.894 | 17.5 ms | 1,687 MB |

Leak Rate is 0 in every run, scoped and unanswerable questions included.

Large minus small, MRR, paired: English −0.004 [−0.018, +0.010]; Italian
over English +0.040 [+0.019, +0.061]. Inside a role the same: +0.000 and
+0.035.

Multi-hop, both pages in the top 10: small 0.54, large 0.58.

Against how much is loaded (answerable questions, MRR, small / large):

| | all | role (170 pages) | r100 | r50 | r25 | r10 |
| --- | --- | --- | --- | --- | --- | --- |
| uesp.en | 0.874 / 0.863 | 0.921 / 0.922 | 0.940 / 0.942 | 0.970 / 0.968 | 0.989 / 0.988 | 0.990 / 0.990 |
| uesp.it-en | 0.750 / 0.789 | 0.823 / 0.858 | 0.853 / 0.893 | 0.900 / 0.935 | 0.951 / 0.969 | 0.976 / 0.984 |

## What we read in it

1. **On lore, small is enough in English.** Large is no better at any mask
   size, where on SRD it was 0.07–0.10 ahead. The likely reason, untested:
   SRD asks to tell apart hundreds of look-alike catalogue entries described
   without their names, while lore questions name people and places, and
   the pages differ.
   This confirms small as the default on the use case that matters.
2. **Across languages large still helps, by 0.04.** Much less than SRD's
   0.13, and small inside a role (0.823) beats large over the whole corpus
   (0.789). Italian questions over English lore lose about 0.12
   MRR against English questions; that, not English, is where accuracy
   work pays.
3. **Multi-hop is the weak point.** Both pages of a two-page question are in
   the top 10 for only 54% of questions. That is what link expansion is
   for, and where titles and headings in the embedded text should help.
4. **Scoping helps here as on SRD**: a role's 170 pages lift English from
   0.87 to 0.92 and Italian from 0.75 to 0.82.

## Caveats

- **Named questions favour keyword matching.** The questions name what
  they ask about, as players do; how much of the 0.88 is BM25 matching a
  rare name is not yet measured (a dense-only run would say).
- **Single-source judgements.** Each question is judged against its source
  page only, and in lore many pages tell the same fact. The numbers are a
  floor; pooled judging of what retrieval returned (the review tool) will
  raise them and reorder little.
- **Generated questions** have not been reviewed by hand yet. A 27B model
  wrote them; a sample read well, a few multi-hop questions may not be
  answerable.
- **Contamination does not apply** to retrieval, but these pages are in
  every large model's training data: not a corpus for the generation
  evaluation.

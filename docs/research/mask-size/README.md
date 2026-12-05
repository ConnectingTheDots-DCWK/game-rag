# Accuracy against what the asker may know

**Question.** The suites mostly ask with the whole corpus loaded: 318 SRD
spells, 200 SCP articles. A character in a game knows a slice: its role's
documents. How much does accuracy rise as the slice shrinks? Is a role's
slice harder than a random one of the same size, because a role holds
documents that look alike? And does the gap between multilingual-e5-small
and e5-large close inside a small slice, which would make small the obvious
default?

**Method.** [`masks.py`](masks.py) derives, from each suite's answerable
questions, suites whose every question is asked by someone who may know:

| Mask | What is loaded |
| --- | --- |
| all | the whole corpus |
| role | SRD: the spell list of a class that has every answer (126 spells on average). SCP: the articles of the answers' object class, safe, euclid or keter (80 on average) |
| r100, r50, r25, r10 | the answers plus random documents, that many in all |

The seed is fixed. [`run.sh`](run.sh) answers each suite with both models,
int8, default weights. [`paired.py`](paired.py) gives the paired 95%
interval of a difference.

```sh
bash tool/fetch_model.sh; bash tool/fetch_model.sh large-int8
OUT=/tmp/masks bash docs/research/mask-size/run.sh
```

Run on 2026-12-05 on `feat/named-metrics` (#14). "all" differs slightly
from the suites' published numbers (srd.en MRR 0.386, not 0.403), because
the originals ask about a quarter of their questions inside a ~100-document
scope.

## Results

MRR, with its 95% interval:

| Suite | Model | all | role | r100 | r50 | r25 | r10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| srd.en | small | 0.386 ±0.04 | 0.475 | 0.507 | 0.571 | 0.649 | 0.765 ±0.03 |
| srd.en | large | 0.473 | 0.575 | 0.605 | 0.666 | 0.754 | 0.831 |
| srd.it-en | small | 0.161 ±0.03 | 0.235 | 0.270 | 0.358 | 0.466 | 0.622 ±0.04 |
| srd.it-en | large | 0.288 | 0.372 | 0.402 | 0.504 | 0.613 | 0.744 |
| scp.en | small | 0.928 ±0.03 | 0.942 | 0.941 | 0.961 | 0.972 | 0.989 ±0.01 |
| scp.en | large | 0.908 | 0.926 | 0.924 | 0.946 | 0.968 | 0.985 |

Hit Rate@1, small: srd.en 0.30 at all, 0.39 in a role, 0.64 at r10. Large:
0.38, 0.48, 0.74. Hit Rate@10 is 1.0 at r10 by construction. Leak Rate is
0 in every run.

Large minus small, MRR, paired:

| Suite | all | role | r50 | r10 |
| --- | --- | --- | --- | --- |
| srd.en | +0.087 [+0.056, +0.117] | +0.099 [+0.069, +0.130] | +0.095 [+0.063, +0.128] | +0.066 [+0.039, +0.094] |
| srd.it-en | +0.128 [+0.092, +0.163] | +0.137 [+0.099, +0.175] | +0.147 [+0.104, +0.189] | +0.121 [+0.080, +0.163] |
| scp.en | −0.020 [−0.041, +0.000] | −0.017 [−0.035, −0.000] | −0.015 [−0.033, +0.002] | −0.003 [−0.015, +0.009] |

## What we read in it

1. **The slice matters as much as the model.** Cutting what is loaded by
   about four times moves small more than switching to large does.
   srd.en: small at r25 (0.649) beats large with everything loaded
   (0.473), and is level with large at r50 (0.666). Across languages,
   small at r50 (0.358) beats large at all (0.288). The suites' headline
   numbers, asked over everything, are the pessimistic end of what a game
   sees.
2. **The model gap does not close in a small slice.** Large stays
   0.07–0.10 ahead on English SRD and 0.12–0.15 across languages at every
   size, all intervals clear of zero. It narrows only at r10, and only
   because both models approach the ceiling. Masks and model size are
   independent levers; small stays the default on memory, not because
   masks make the model irrelevant.
3. **A role's slice is about as hard as a random one of its size.** The
   126-spell class lists score between r100 and all, where size alone puts
   them (small: 0.475, against 0.507 at 100 random and 0.386 at 318).
   Same-class spells as distractors cost little beyond their number. That
   is a statement about SRD class lists, which cut across schools and
   damage types. A role whose documents are near-duplicates, all the
   weapons a blacksmith knows, could be harder; no suite has one yet.
4. **SCP is at its ceiling.** Masks add at most 0.06 and the models are
   within noise. Its questions carry distinctive descriptions; it measures
   leaks and multi-hop, not ranking difficulty.
5. **Even among ten documents, small puts the wrong spell first for 36% of
   SRD questions.** A sample of the misses: some are poor generated
   questions (breaking a cave ceiling with *storm of vengeance*), most are
   real confusions between spells for a situation described without the
   spell's name (*heal* behind *sleep*, *scrying* behind *detect magic*,
   *true seeing* behind *disguise self*). SRD's questions are all of this
   indirect kind, harder than a player who names what they ask about.

## What it means for game-rag

- Retrieval inside a well-scoped character is markedly better than the
  suites' headline numbers. The access sets a game gives its characters are
  an accuracy lever, not only a safety one, and the cheapest one there is.
  Ripple's per-character knowledge is where it comes from.
- The suites should report a scoped number next to the whole-corpus one,
  so that a change is judged where the game will run it.

## Caveats

- Random masks are optimistic: real slices are rarely random. Role masks
  exist only for SRD (classes) and SCP (object class).
- One seed. With 350 questions per suite the means are stable; a different
  draw would move a single question's mask, not the curve.
- Masked suites name their corpus by absolute path, so the testbed bakes a
  separate cached pack for them.

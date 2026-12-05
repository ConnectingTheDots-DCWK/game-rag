# Thirty Italian SRD questions, checked by hand

The question this answers: does Italian trail English on the SRD suites
because qwen3:4b translated the questions badly, or because BM25 has no
Italian stemming? Thirty plain (unscoped) questions were read against their
English originals. The sample is the first thirty by SHA-256 of their id,
so anyone can draw it again.

| Grade | Count | What it means |
| --- | --- | --- |
| **broken** | 5 | The translation changes what is asked |
| **term** | 5 | The meaning is kept, but a game term stays in English or is not the Italian edition's |
| **fine** | 20 | Faithful; small grammar slips (*gli nemici*, *dalle occhi*) don't count |

| Question | Grade | What went wrong |
| --- | --- | --- |
| fog-cloud | broken | "enemy scouts" became *scavi nemici*, enemy excavations |
| weird | broken | "party" became *partita*, a match; "dragon hoard" lost the hoard |
| wish | broken | *partita* again; "encounter" became *incrocio*, a crossroads |
| sleep | broken | "creatures of 5 hit points each" became "5 monsters" |
| aid | broken | "is bleeding out after a tough fight" became an ungrammatical *sta una sanguinosa battaglia* |
| shillelagh | term | *club* left in English; the Italian edition says *randello* |
| shield | term | "magic missile" became *freccia magica*, not the edition's *dardo incantato*; *AC* left in English, not *CA* |
| instant-summons | term | *trinket* left in English |
| darkness | term | *darkvision* left in English, not *scurovisione* |
| sequester | term | *scrying* left in English |
| the other 20 | fine | wall-of-ice, scorching-ray, magic-circle, spiritual-weapon, sacred-flame, produce-flame, mage-hand, remove-curse, hellish-rebuke, true-seeing, maze, antilife-shell, bestow-curse, bane, shocking-grasp, longstrider, magic-weapon, speak-with-plants, arcanists-magic-aura, false-life |

## Reciprocal rank by grade (f32, before this round's tuning)

| Grade | n | Default (en / it) | Dense only (en / it) | BM25 only (en / it) |
| --- | --- | --- | --- | --- |
| broken | 5 | 0.33 / 0.23 | 0.20 / 0.00 | 0.17 / 0.02 |
| term | 5 | 0.48 / 0.10 | 0.40 / 0.00 | 0.40 / 0.40 |
| fine | 20 | 0.32 / 0.20 | 0.22 / 0.28 | 0.21 / 0.23 |

On the faithful translations, dense and BM25 each do as well in Italian as
in English. The whole loss sits in the ten questions a translator would have
fixed. BM25 without stemming does not lose on the fine questions, so
stemming is not what Italian needs first. The fused default on the fine
questions (0.32 / 0.20) is the one figure that does not fit. With twenty
questions that is within noise, but it is worth watching on a regenerated
suite.

## Also measured: which side of the language pair costs

Dense only, MRR over all of `srd`'s plain and scoped questions:

| Questions → text | English text | Italian text |
| --- | --- | --- |
| English questions | 0.303 | 0.145 |
| Italian questions | 0.174 | 0.197 |

Crossing languages in either direction costs about half. That is
multilingual-e5-small's cross-lingual alignment, not the lexical term,
which this round now gates out. A larger or better-aligned embedding model
is the only lever there.

## What to do with it

Regenerate the Italian questions with a glossary of the Italian edition's
terms, taken from the paired spells' titles and the SRD's rules chapters
(CA, scurovisione, dardo incantato), and with a check that rejects
untranslated English game words. Then measure again before deciding on
stemming.

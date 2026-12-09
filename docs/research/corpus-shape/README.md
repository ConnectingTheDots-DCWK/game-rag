# Look-alike pages and long pages

**Question.** Two things a writer controls, and no suite had measured.
Is a character who knows pages that resemble each other harder to answer
than one who knows as many pages that differ? And does a long page cost
anything: is it harder to find, or does it crowd out other pages?

**Answer.** Both matter.

- **Look-alikes cost 0.05 to 0.14 MRR at every size.** Knowing the
  answer plus 24 pages that read most like it, instead of 24 random ones,
  costs between 0.06 (UESP in English) and 0.14 (SRD across languages).
  Ten look-alikes are harder than fifty random pages on UESP, and as hard
  as twenty-five on SRD. The earlier finding that a role's pages are no
  harder than random ones (`../mask-size/`) held because SRD's class lists
  cut across look-alikes; pages chosen for resembling each other do not.
- **The tails of long pages take first place from the right page.**
  On UESP, cutting every page after 1,000 words keeps every question's
  answer and raises MRR by 0.018 (+0.009 to +0.027), and by 0.043 on
  two-page questions. The first places it frees were held by long survey
  pages: Tamriel, the Imperials, Tiber Septim and Morrowind, at 3,900 to
  7,700 words. A long page is itself found as well as a short one.

```sh
python3 -I docs/research/corpus-shape/masks.py neighbours testbed/suites/uesp.en.json /tmp/shape
cargo run --release -p game-rag-testbed -- run /tmp/shape/uesp.en.neighbours.json \
    --weights lexical=0,link=0,backlink=0 --out /tmp/shape/uesp.en.neighbours.run.json
python3 -I docs/research/corpus-shape/masks.py masks testbed/suites/uesp.en.json \
    /tmp/shape/uesp.en.neighbours.run.json /tmp/shape
cargo run --release -p game-rag-testbed -- run /tmp/shape/uesp.en.near25.json --out alike.json
python3 -I docs/research/corpus-shape/length.py testbed/suites/uesp.en.json \
    docs/research/distractors/results/uesp.en.one-link.json
python3 -I docs/research/corpus-shape/truncate.py testbed/suites/uesp.en.json 1000 /tmp/shape
cargo run --release -p game-rag-testbed -- run /tmp/shape/uesp.en.cut1000.json --out cut.json
```

Defaults of `feat/one-link-per-hit` (#31), e5-small int8, run on
2026-12-09. `results/` holds the rankings at 25 pages, look-alike and
random, on `uesp.en` and `srd.en`, and of the cut corpora.

## Look-alike pages

**Which pages look alike.** Each page's title and first 100 words are
asked as a question, dense similarity only, no links: the pages that come
back after the page itself are the ones that read most like it. On SRD,
*fireball* brings *flame strike*, *delayed blast fireball*, *fire storm*;
on UESP, *Whiterun* brings *The Holds of Skyrim*, *Winterhold*, *Skyrim*.

**Masks.** Every answerable question is asked by a character who knows
its answer plus other pages, n in all: the pages most like the answer
(for a two-page question, taken in turn from each answer's list), or
random ones (fixed seed). Paired over the same questions, MRR:

| Suite | 10 alike | 10 random | 25 alike | 25 random | 50 alike | 50 random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uesp.en` | 0.953 | 0.998 | 0.937 | 0.993 | 0.926 | 0.982 |
| `uesp.it-en` | 0.876 | 0.985 | 0.834 | 0.959 | 0.816 | 0.923 |
| `srd.en` | 0.653 | 0.773 | 0.529 | 0.655 | 0.468 | 0.575 |
| `srd.it-en` | 0.485 | 0.625 | 0.340 | 0.483 | 0.260 | 0.366 |

Alike minus random, MRR, 95% interval:

| Suite | 10 | 25 | 50 |
| --- | --- | --- | --- |
| `uesp.en` | −0.045 (−0.057 to −0.034) | −0.057 (−0.072 to −0.043) | −0.057 (−0.071 to −0.043) |
| `uesp.it-en` | −0.109 (−0.129 to −0.091) | −0.125 (−0.146 to −0.105) | −0.107 (−0.126 to −0.088) |
| `srd.en` | −0.120 (−0.152 to −0.088) | −0.126 (−0.152 to −0.100) | −0.107 (−0.133 to −0.082) |
| `srd.it-en` | −0.140 (−0.171 to −0.110) | −0.144 (−0.173 to −0.115) | −0.106 (−0.129 to −0.084) |

- **Resemblance costs more than number.** On UESP, 10 look-alikes (0.953)
  are worse than 50 random pages (0.982); on SRD, 10 look-alikes (0.653)
  are level with 25 random (0.655).
- **Across languages it costs twice as much on UESP** (−0.11 to −0.13
  against −0.05): with fewer shared words, what is left to tell look-alikes
  apart is the meaning, which crosses languages worse.
- **Hit@10 hardly moves on UESP** (0.998 at 25 alike): the right page is
  still near the top, below its look-alikes. On SRD it falls from 0.91 to
  0.85 at 25.

## Long pages

**As answers and as distractors.** `length.py` sorts a corpus's pages by
length into quartiles and reads a whole-corpus run: how well a
single-page question is answered by its page's quartile, and how many
top-10 places per page each quartile takes on questions it does not
answer.

| Corpus | Quartile | Words | Single-page questions | MRR | Top-10 places per page, not relevant |
| --- | --- | --- | ---: | ---: | ---: |
| UESP | 1 | 152–440 | 64 | 0.984 | 7.1 |
| | 2 | 441–736 | 55 | 1.000 | 9.7 |
| | 3 | 739–1,680 | 63 | 0.984 | 15.1 |
| | 4 | 1,689–7,974 | 66 | 0.972 | 38.3 |
| SCP | 1 | 260–630 | 43 | 0.973 | 5.6 |
| | 2 | 631–867 | 40 | 0.943 | 8.7 |
| | 3 | 874–1,206 | 41 | 0.927 | 12.4 |
| | 4 | 1,210–2,378 | 40 | 0.897 | 18.0 |

The longest quarter of UESP's pages takes five times the places of the
shortest. That is observational: long pages are also the broad ones (a
province, a people), which many questions touch.

**The intervention.** The suites' questions were written from each page's
first 900 words, and two-page questions from each page's first 600, so
cutting every page after 1,000 words (`truncate.py`, at the end of a line)
leaves every generated question's answer in place and removes only the
rest of long pages: half of UESP's words (121 of its 308 pages are
longer), a sixth of SCP's (77 of 200). Against the whole pages, paired:

| Suite, questions | MRR, whole | MRR, cut | Difference (95%) |
| --- | ---: | ---: | --- |
| `uesp.en`, all (628) | 0.922 | 0.940 | +0.018 (+0.009 to +0.027) |
| `uesp.en`, two-page (231) | 0.816 | 0.859 | +0.043 (+0.024 to +0.063) |
| `uesp.en`, single-page (301) | 0.983 | 0.985 | +0.002 (−0.008 to +0.012) |
| `scp.en`, all (251) | 0.929 | 0.934 | +0.005 (+0.000 to +0.012) |
| `scp.en`, two-page (46) | 0.909 | 0.931 | +0.022 (+0.000 to +0.058) |

On UESP the cut makes 21 first results right that were wrong, and 4 wrong
that were right. Of the pages that lost those 21 first places, 19 are
longer than 1,000 words and 15 longer than 3,000, mostly surveys: Tamriel (4 times, 3,924 words), The Rift (2, 5,047),
Imperial (2, 6,868), Tiber Septim (7,724), Morrowind (5,630). A survey
retells, in its later sections, what the pages about each part say, and
that retelling outranks them.

- **A long page is found as well as a short one** on UESP (MRR 0.97 to
  1.00 in every quartile). On SCP the longest quarter is found less well
  (0.90 against 0.97), with 40 questions a quartile.
- **What a long page costs is other pages' questions,** mostly the ones
  that need two pages.
- **The cut is a probe, not advice to write less:** it removes text that
  no generated question asks about. What it shows is that a long page's
  tail competes; whether moving a survey's later sections to pages of
  their own, or shortening them to a summary that links, gains the same
  is not measured.

## Caveats

- **Judged on whole pages.** The judges pooled extra relevant pages by
  reading them whole, and some of what made them relevant is in a cut
  tail. On the cut corpus such a page still counts as relevant, which
  makes the cut look slightly worse than it is; it is why "every relevant
  page in the top 10" falls on single-page questions (0.99 to 0.94) while
  MRR does not.
- **Look-alike is what the model sees as alike**, the same model that
  retrieves. A person's sense of what resembles what may differ.
- **One seed** for the random pages, as in `../mask-size/`.
- **Importance and boosts are not measured here.** They are the game's
  levers for what matters at a moment; a suite for them needs questions
  whose right answer depends on the game's state, which no suite has.

# What crowds the right page out of the top 10

**Question.** On UESP, the hop questions, which need two linked pages,
find both in the top 10 only about half the time, while single-page
questions find their page almost always. What takes the places the
second page should have: the wiki's navigation (Lore:Main Page, linked
from every page's header), hub pages that much of the corpus links to
(Skyrim, Tamriel, Nord), or link expansion itself?

**Answer.** Link expansion. Every page a hit linked to joined the results
at the same fraction of the hit's score, so they tied, and the tie was
broken by pack order, which is alphabetical. On UESP, where a page links
to 31 others, one strong hit filled the top 10 with its links in
alphabetical order. On SCP, the corpus the defaults were tuned on (0.4
links a page), it never showed. Bringing only the link most similar to
the query, one per hit, finds both pages of a hop question 65% of the
time instead of 53% (paired 95% interval +7 to +17 points), keeps what
links gain on SCP, and changes nothing else. Turning links off gains a
little more on UESP but loses 11 points on SCP's hop questions, so one
link per hit is the default now (ADR *scoring-is-game-aware*). Lowering
hubs' importance loses hop questions at every strength: in one of three,
a page the question needs is a hub. The Main Page is navigation, not lore, and is
left out of the corpus (`testbed/corpora/uesp/fetch.py`), with its 11
questions; that changes nothing on the general suites and helps the
temporal one a little.

```sh
python3 -I testbed/corpora/uesp/fetch.py
python3 -I testbed/suites/generate.py uesp
python3 -I testbed/suites/timeline.py manifest --valid
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.en.json --out one-link.json
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.en.json --weights link=0,backlink=0 --out no-links.json
python3 -I docs/research/distractors/report.py testbed/suites/uesp.en.json \
    every=docs/research/distractors/results/uesp.en.every-link.json one=one-link.json off=no-links.json
# hubs scored down: a manifest copy, and a suite whose corpus names it
python3 -I docs/research/distractors/hubs.py .cache/corpora/uesp/manifest.en-US.json \
    .cache/corpora/uesp/hubs.manifest.en-US.json
```

`results/` holds the rankings of every link and of one link per hit on
`uesp.en`, `uesp.time.en` (over the manifest with intervals, as run 3 of
`../temporal/`) and `scp.en`. The every-link runs were made by a build of
this branch with the old rule, the one-link runs by this branch. SRD and
Elsenmar have no links between pages, so nothing here changes them.

## Measures

The suites' own metrics (MRR, Hit Rate@10), and **all@10**: the share of
questions whose relevant pages are all in the top 10. For a hop question
that is both pages, as `../bootstrap-baseline/` reported multi-hop; for a
single-page question it is its page plus any the judges found also
answer it. Differences are paired over the same questions, with a
bootstrap 95% interval (`report.py`). Every variant is scored over the
712 `uesp.en` questions that remain without the Main Page, so a variant
is never credited with dropping questions.

## What took the places

Over the 723 questions with the Main Page still in the corpus, today's
retrieval put the Main Page in the top 10 of 175 questions it does not
answer. It has 306 incoming links, one from every page's header; the
next most linked pages are Skyrim (263), Tamriel (207) and Nord (178).
That looked like the wiki's navigation and hubs crowding the ranking,
and there were three candidates to test: the navigation, the hubs, and
the link expansion that brings them in.

| Variant (`uesp.en`, 712 questions) | MRR | hop all@10 | `uesp.it-en` hop all@10 | `uesp.time.en` MRR / Hit@10 |
| --- | ---: | ---: | ---: | ---: |
| Every link, with the Main Page | 0.921 | 53.2% | 52.8% | 0.570 / 0.744 |
| Every link, without the Main Page | 0.921 | 53.2% | 51.9% | 0.582 / 0.769 |
| Hubs scored down, importance weight 0.1 (the default) | 0.919 | 48.5% | 46.3% | 0.573 / 0.718 |
| Hubs scored down, 0.3 | 0.907 | 40.7% | 35.9% | 0.580 / 0.692 |
| Hubs scored down, 1.0 | 0.688 | 6.1% | 6.9% | 0.351 / 0.462 |
| No links | 0.923 | 68.4% | 64.5% | 0.584 / 0.829 |

Hubs are scored down by `hubs.py`: an importance from 0 for a page
nothing links to down to −2 for the most linked one. The hub rows keep
the Main Page.

- **The navigation** is in the top 10 often, but removing it frees its
  place for another link of the same hit, not for the right page: hop
  questions do not move.
- **Hubs** are answers as often as distractors: 77 of the 231 hop
  questions have one of the 20 most linked pages as a relevant page
  (Skyrim 14 times, Morrowind and Tamriel 7), and every strength of the
  demotion loses more than it gains, with links on or off (0.3 without
  links: 62.3% against 68.4%).
- **Turning link expansion off** gains 15 points on hop questions. The
  pages it brought in are the distractors.

## Which links to follow

The tuning that set links on by default (`../bootstrap-baseline/`, *Tuning
on the larger suites*) swept the link fraction up from 0.5 on SCP, never
tried 0, and never met a page with dozens of links. Three ways to keep
links useful without flooding:

- **One link per hit**: of the hit's links, only the one whose best chunk
  is most similar to the query joins, at the same fraction of the hit's
  score. The links it does not choose stay free for a later hit.
- **Two or three links per hit**, the same way.
- **Each link scored by its own similarity**: every link joins, at the
  fraction times its similarity over the hit's.

Without the Main Page, against every link (all@10, paired):

| Suite, questions | Every link | One per hit | Two | Three | No links |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uesp.en`, hop (231) | 53.2% | **65.4%** (+7.4 to +17.3) | 61.5% | 60.2% | 68.4% |
| `uesp.en`, single page (301) | 97.3% | 99.3% | 99.3% | 99.0% | 99.7% |
| `uesp.en`, all (628), MRR | 0.921 | 0.922 | 0.922 | 0.922 | 0.923 |
| `uesp.it-en`, hop (231) | 51.9% | **63.2%** (+6.5 to +16.5) | 62.3% | 61.0% | 64.1% |
| `uesp.it-en`, scholar (37), MRR | 0.833 | 0.854 | 0.850 | 0.848 | 0.860 |
| `uesp.time.en`, `now:` (71), Hit@10 | 0.620 | 0.690 | 0.634 | 0.634 | 0.732 |
| `uesp.time.en`, all (117), MRR | 0.582 | 0.587 | 0.583 | 0.583 | 0.591 |
| `scp.en`, hop (46) | 63.0% | **65.2%** (−4.3 to +8.7) | 65.2% | 65.2% | 52.2% |
| `scp.en`, all (251), MRR | 0.929 | 0.929 | 0.929 | 0.929 | 0.929 |

Scoring each link by its own similarity, in an earlier run with the
Main Page, brought UESP's hop questions to 58.4% and kept SCP's 63.0%:
better than every link, worse than one. So did an earlier form of one
link per hit that also used up the links it did not choose (64.5% on
UESP, 63.0% on SCP): leaving them free for another hit is worth a point
on each.

- **One per hit is the best rule that keeps links:** more links per hit
  bring back the flood a little at a time, on every UESP suite.
- **It is within 3 points of no links on UESP** and keeps SCP's 11-point
  gain from links whole, where no links loses it (52.2%: −10.9 points
  against every link, −23.9 to +2.2). A host whose corpus links little can still set `link` and
  `backlink` to 0; one whose corpus is a wiki needs no setting.
- **Questions about one page and history do not move**, apart from fewer
  links crowding them: `past:` questions are at 0.989 MRR in every run.

## Cost

One link per hit weighs the same links as every link did: each linked
page's best chunk, once a query. A first version weighed a page again
for every hit that links to it; on a wiki the hits share most of their
links, and retrieval took 7.3 ms a question instead of 4.3 ms on
`uesp.en`. Weighing each page once a query brings it back to 4.3 ms. The
retrieval benchmark has a case for it, 10,000 chunks whose documents
each link to 30 of 300 hubs: 827 µs, and 1.02 ms (+23%) when a page is
weighed once a hit.

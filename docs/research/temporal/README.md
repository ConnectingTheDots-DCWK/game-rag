# What a character can be told about a moment in the story

**Question.** ADR
[*what-has-not-happened-is-not-retrieved*](../../adrs/what-has-not-happened-is-not-retrieved.md)
proposes a filter on what hasn't begun at a query's `now`, and a factor for
what has ended. Is there a problem for it to solve, what does the story
term, the only time-aware part of retrieval before it, already do, and
does the filter do better?

**Answer.** The problem is real: asked at a moment, retrieval without the
filter returns pages that have not happened yet in 13% of what it lists,
and the story term only brings that to 12%. The story term does help find
who holds a role then (MRR +0.07, paired 95% interval +0.04 to +0.11). The
filter takes anachronisms to 0 and finds the current holder better again
(MRR +0.03 over the story term, +0.006 to +0.053), and neither changes
anything for questions about what has ended. Scoring ended pages down
does not pay: every factor below 1 loses far more on questions about the
past than it gains on the present, so the ADR keeps it at 1.

```sh
python3 -I testbed/suites/timeline.py manifest
python3 -I testbed/suites/timeline.py suite
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --no-now --out run-1-no-now.json
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --out run-2-story-term.json
cargo run --release -p game-rag-testbed -- compare testbed/suites/uesp.time.en.json run-1-no-now.json run-2-story-term.json --only now:
# run 3: the same suite over a pack baked with each page's interval and periods
python3 -I testbed/suites/timeline.py manifest --valid
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --out run-3-filter.json
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --weights ended=0.9 --out run-3-ended-0.9.json
```

Runs 1 and 2 were made over the manifest without `--valid`, which gives
each page's start as its story time only; over the manifest with it, run 1
gives the same rankings, query for query, since without a `now` nothing
is filtered.

## The suite

`uesp.time.en` (`testbed/README.md`, *The temporal suite*): 117 questions
over UESP's 309 lore pages, every one answerable.

- **71 `now:` questions**, from ten groups of pages that answer one
  question at different times: which dynasty holds the Imperial throne,
  who is High King of Skyrim, which war the land is in. Each is asked at
  a third and two thirds into each member's interval, worded by the local
  model without a name or a date. Six have two right answers, both true
  in the lore (Anequina and Pellitine reigned at once; the Daggerfall
  Covenant was an alliance of High Rock's kingdoms).
- **46 `past:` questions**, `uesp.en`'s reviewed questions about a page
  whose subject has ended, asked at a moment after its end.

The 225 pages that write a date were dated by two local judges, then
decided against written criteria: 10 by a person, 215 by Claude Sonnet
reading each page, two corrected after a check of the groups; each
decision says who made it (`testbed/reviews/uesp.time.json`). Sonnet
marked 53 decisions uncertain, 19 of them group members: estimated starts
or ends (Torygg's election, the Tiber War's start, the Three Banners War's
end) and realms a single interval simplifies (Pellitine's revival in
4E 115).

## Results

e5-small int8, one pack of the derived manifest, cutoff 10.

| | MRR | Hit@1 | Hit@10 | Anachronism Rate |
| --- | ---: | ---: | ---: | ---: |
| Run 1, no `now` | 0.509 | 0.444 | 0.658 | 0.130 |
| Run 2, the story term | 0.553 | 0.487 | 0.718 | 0.116 |
| Run 3, the filter | 0.570 | 0.496 | 0.744 | 0.000 |

Run 2 against run 1, paired over the same questions:

| | `now:` (71) | `past:` (46) |
| --- | --- | --- |
| MRR | +0.072 (+0.042 to +0.105) | 0 |
| Hit@1 | +0.070 (+0.014 to +0.127) | 0 |
| Hit@10 | +0.099 (+0.042 to +0.169) | 0 |
| Anachronism Rate | -0.023 (-0.038 to -0.010) | 0 |

The story term reorders 34 of the 71 `now:` rankings and 11 of the 46
`past:` ones, but never moves a `past:` question's page: an ended page is
far from `now` either way.

Run 3 against run 2 on `now:`, and against run 1 on `past:`:

| | `now:` (71), against run 2 | `past:` (46), against run 1 |
| --- | --- | --- |
| MRR | +0.028 (+0.006 to +0.053) | 0 |
| Hit@1 | +0.014 (+0.000 to +0.042) | 0 |
| Hit@10 | +0.042 (-0.014 to +0.113) | 0 |
| Anachronism Rate | -0.169 (-0.204 to -0.134) | -0.035 (-0.054 to -0.017) |

### The ended factor

`Weights::ended` was tried from 1 down to 0.2, chosen on half the
questions (by a hash of the id) and reported on the other half. MRR:

| `ended` | `now:`, tuning half (42) | `now:`, other half (29) | `past:`, tuning half (25) | `past:`, other half (21) |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.320 | 0.268 | 1.000 | 0.976 |
| 0.9 | 0.327 | 0.279 | 0.893 | 0.897 |
| 0.8 | 0.332 | 0.281 | 0.775 | 0.732 |
| 0.7 | 0.337 | 0.281 | 0.509 | 0.572 |
| 0.5 | 0.337 | 0.281 | 0.077 | 0.121 |

Over the tuning half, 1.0 is best (0.574; 0.9 gives 0.539). A question
about the past asks about what has ended, so the factor buries its page,
while on the present it gains at most 0.017: the pages that outrank a
current holder are mostly not ended ones. On the other half, with
1.0, run 3 is still above run 2 on `now:` (+0.016, +0.003 to +0.033).

The `now:` questions stay hard, at an MRR of 0.30. Of the 58 whose first
result is wrong, that result is an ended page in 5; most often it is a
broad page about a people, a realm or the wiki itself (Imperial 13 times,
Skyrim 11, the Main Page 6), which is a matter for the ranking, not for
time.

## Limits

- **A section is as fine as the dating goes.** A page's history by era is
  dated section by section, and a section still tells what comes later in
  its own era.
- **The groups are small.** Members with no date at all (the Dawn Era,
  the Dragon War) are left out, and members whose interval would overlap
  another's without the lore saying so (Logrolf, with no accession date,
  would hold at every earlier moment) were dropped, leaving 71 `now:`
  questions instead of the hundred planned.
- **Open starts are guessed when a question needs a moment:** a century
  before the known end (the Dragon Cult asked in 1E 73 and 1E 106).

`results/` holds the three runs, ids only, and run 3 at `ended` 0.9.

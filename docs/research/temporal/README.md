# What a character can be told about a moment in the story

**Question.** ADR
[*what-has-not-happened-is-not-retrieved*](../../adrs/what-has-not-happened-is-not-retrieved.md)
proposes a filter on what hasn't begun at a query's `now`, and a factor for
what has ended. Is there a problem for it to solve, and what does the story
term, the only time-aware part of retrieval today, already do?

**Answer, so far (runs 1 and 2 of 3).** The problem is real: asked at a
moment, today's retrieval returns pages that have not happened yet in 13%
of what it lists, and the story term only brings that to 12%. The story
term does help find who holds a role then (MRR +0.07, paired 95% interval
+0.04 to +0.11), and changes nothing for questions about what has ended.
Run 3, the ADR's decision, needs the runtime of its stage 2.

```sh
python3 -I testbed/suites/timeline.py manifest
python3 -I testbed/suites/timeline.py suite
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --no-now --out run-1-no-now.json
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.time.en.json --out run-2-story-term.json
cargo run --release -p game-rag-testbed -- compare testbed/suites/uesp.time.en.json run-1-no-now.json run-2-story-term.json --only now:
```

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

`results/` holds both runs, ids only.

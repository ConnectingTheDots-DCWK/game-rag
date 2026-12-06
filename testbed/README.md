# testbed

The data accuracy is measured on. Code lives in `crates/game-rag-testbed`
(the harness) and `crates/game-rag-eval` (the metrics); this folder holds
only what they read.

| | |
| --- | --- |
| `corpora/<name>/` | A game's knowledge as its authors keep it. `sample/` is one Markdown file per document, its id the file stem. `elsenmar/` is a Ripple Effect project folder, unchanged (its `NOTICE.md` says where it came from and what was left out). How a corpus becomes documents is the bake step's job ([ADR](../docs/adrs/content-is-baked-before-the-game-ships.md)): each corpus has bake manifests beside it (`manifest*.json`, one per locale), written by `game-rag-testbed manifests` — regenerate them, don't edit them. |
| `suites/<name>.json` | Queries with graded relevance judgements against one corpus — the `Suite` type in `game-rag-eval`; `corpus` names a bake manifest. Grade `2` is *answers it*, `1` is *useful context*, `0` or absent is *not relevant*. A query with `accessible` is asked by someone who may know only those documents: a run that returns any other leaks, and fails. The `elsenmar.*` suites are written by `suites/elsenmar.py` — regenerate them, don't edit them. |
| `reviews/<corpus>.json` | A person's decisions on a generated suite's questions, written by `suites/review.py` and applied by `suites/generate.py`: questions rejected or rewritten, and documents found relevant by pooled judging. Question ids, text and document keys only, never corpus text. |
| `runs/<name>.json` | A retriever's answers: query id to ranked document ids. Only reference runs are committed (an oracle, a baseline); a run you are iterating on stays local. |

```sh
bash tool/fetch_model.sh
cargo run --release -p game-rag-testbed -- run testbed/suites/elsenmar.en.json
cargo run --release -p game-rag-testbed -- run testbed/suites/elsenmar.it-en.json --weights dense=0.85,lexical=0.15
cargo run -p game-rag-testbed -- score testbed/suites/sample.json testbed/runs/sample-oracle.json
```

### The suites

| Suite | Corpus | Queries |
| --- | --- | --- |
| `sample` | 4 Fenmoor documents | 3, a smoke test |
| `elsenmar.{en,it,it-en}` | 17 Elsenmar passages | 27, hand-written |
| `srd.{en,it,it-en}` | 318 D&D SRD 5.1 spells, English and Italian, committed (CC BY 4.0) | about 360, generated, some asked by a class that may or may not know the spell |
| `scp.en` | 200 SCP wiki articles, downloaded by `corpora/scp/fetch.py` into `.cache/` (CC BY-SA, never committed) | about 300, generated: single-article, multi-hop across linked articles, and asked at a clearance level |
| `uesp.{en,it-en}` | 309 pages of UESP's Lore namespace around Skyrim: places, people, factions, history, gods and in-world books. Downloaded by `corpora/uesp/fetch.py` into `.cache/` at pinned revisions (CC BY-SA, never committed) | 723, generated: single-page, 69 multi-hop (each written from a sentence quoted from each page, and found to need both), and asked by a scholar or a traveller; Italian questions over the English pages |

**What each suite is for.** game-rag's realistic use is lore and world
knowledge. A catalogue of items that share a category and properties
(spells, weapons, stat sheets) belongs in a structured store a game queries
exactly, for example through tool calling. So:

- **`uesp`** is the main benchmark: lore at realistic size, linked, with
  questions that name people and places as players do, while dozens of
  pages mention each.
- **`srd`** is a catalogue: it checks scale, the cross-lingual path and
  leaks, and should not drive tuning.
- **`scp`** is near its ceiling: it checks leaks, clearance scopes and
  multi-hop.
- **`elsenmar`** is the regression suite: original text, small.

The SRD, SCP and UESP questions come from `suites/generate.py`, which uses
local models through Ollama: qwen3:4b for SRD and SCP, qwen3.6-27b for
UESP's single-page questions and qwen3.8:27b for its multi-hop ones, each
written from a sentence it quotes from each page. It writes a question per
document without naming the document, translates the SRD questions into
Italian, and adds scoped copies. A scoped copy is asked by someone who may
know only part of the corpus: a class's spells, or a clearance level's
object classes. Some of those askers can answer and some cannot; a
question its asker cannot answer is judged on leaks alone
([ADR](../docs/adrs/a-question-its-asker-cannot-answer-is-judged-on-leaks.md)).
Each question is judged against its source document only, so another
document that also answers it is counted as a miss. Read these suites'
numbers as a floor, and use them to compare configurations, until a
person's review (below) has pooled the judgements.

### Reviewing a generated suite

The generated suites have two known faults, and `suites/review.py` lets a
person fix both, in the terminal (stdlib Python, no dependencies):

- **pool**, pooled judging. Each question counts only its source page as
  relevant, though in lore many pages tell the same fact. For the
  questions retrieval ranks worst, the documents it put above the first
  judged one are shown one at a time, with the passage that ranked them,
  to grade 0, 1 or 2.
- **qa**, a fixed random sample of 100 questions, each next to its source
  page, to keep, reject or rewrite. The share rejected is the suite's
  noise rate.

By hand, neither scales: UESP's pool is over 200 documents and it has
nearly 500 questions. So local models judge first (`suites/judge.py`,
through Ollama): gemma4:31b, a different family from the questions' writer,
and qwen3.8:27b, each grading every pooled document and answering every
question from its page. A judge has to copy the sentence its grade or
answer rests on, and a copy not found in the text makes the judgement
invalid. Pool grades follow one test, whether someone answering would
quote the page: 2 if one sentence states the whole answer, 1 if it
states a part the answer needs (the judge must name which part), 0
otherwise. Then the person sees only:

- the documents the judges disagree on, or judged invalidly, with both
  judges' grades and quotes;
- the questions a judge flags as unanswerable from their page, or
  multi-hop questions where the judges differ on which page answers
  (first, second, or both needed), with both judges' answers;
- the audit, shown blind: a fixed quarter of the pooled questions in full,
  and the fixed QA sample.

A multi-hop question that both judges say one page answers alone, each
quoting that page, stays in the suite with that page at grade 2 and the
other at 1: it no longer counts as multi-hop, which in a suite means two
pages graded 2. In `qa`, a person keeps a multi-hop question with `y`
(both pages needed) or `1`/`2` (that page alone answers), and their call
overrides the judges'; on a rewritten question only theirs counts.

What the two judges still dispute can be settled by a stronger model
instead (`judge.py settle`). On UESP, Claude Sonnet read the pages in full
and ruled on each disputed multi-hop question (keep or reject, and which
page answers) and graded each disputed pool document. A ruling stands
only if its quotes are on their pages. It is recorded as the model's
(`by`, or a record's `settled`), counted apart from a person's decisions
in `stats` and left out of the noise rate, and a person's decision
replaces it.

Pooling grades what one run ranked, so a reviewed suite favours that run:
another retriever that ranks a different page first finds it ungraded,
that is 0. Before comparing a change on a reviewed suite, judge the
change's run too (`judge.py pool` with its run and evidence; only the
new documents are asked), so both runs are scored on the same ground.
On UESP the first review lifted the pooled run's MRR from 0.88 to 0.98,
0.93 counting only pages that answer (grade 2): the rest is pages graded
1, which MRR and Hit Rate count as hits.

The judges never reject a question; they only flag one. Their pool grades
reach a suite only once a person has graded at least 20 of the audit's
documents and the models' grades as applied (the consensus, or the
settled grade where the judges dispute) agree with theirs:
linear-weighted Cohen's kappa of at least 0.6 (`review.gate`, which
`generate.py` consults and reports). Not the whole audit: grading lore
one does not know is slow, and the person stops well before the end; the
gate's reason says how few documents the kappa rests on. Until then a
suite has only the person's decisions. `stats` gives each judge's
agreement with the person, how many documents they agreed on, and how
many of the person's rejects they had flagged.

```sh
mkdir -p .cache/review
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.en.json \
    --out .cache/review/uesp.en.run.json --evidence .cache/review/uesp.en.evidence.json
python3 -I testbed/suites/judge.py pool testbed/suites/uesp.en.json \
    .cache/review/uesp.en.run.json .cache/review/uesp.en.evidence.json
python3 -I testbed/suites/judge.py qa testbed/suites/uesp.en.json
python3 -I testbed/suites/review.py pool testbed/suites/uesp.en.json \
    .cache/review/uesp.en.run.json .cache/review/uesp.en.evidence.json
python3 -I testbed/suites/review.py qa testbed/suites/uesp.en.json
python3 -I testbed/suites/review.py stats uesp
python3 -I testbed/suites/generate.py uesp   # applies the review to both suites
```

The judges' outcomes are written into the decisions file under each
question's `judged`; their replies, which quote the corpus, stay in
`.cache/judge/`, and a rerun asks only what is new.

The evidence quotes the corpus, so it stays in `.cache/`. Decisions are
saved after each one: quit at any time, and a rerun goes on where you
stopped. They are keyed by question and by the hash of its English text,
so en and it-en share one review, and a question regenerated since is
reported as stale rather than changed. `generate.py` drops rejected
questions with their scoped copies, translates rewritten ones afresh, and
adds pooled documents to the scoped copies whose asker may know them; an
asker who may know one is no longer asked as one who cannot.

`elsenmar.en`, `elsenmar.it` and `elsenmar.it-en` (Italian questions over
the English pack) share 27 queries and their judgements, two of them asked
from a scope. They are a regression suite: small, over one night at one
gate, and written by the retriever's author. Their numbers, and what they
do and don't say, are in
[`docs/research/bootstrap-baseline/`](../docs/research/bootstrap-baseline/).

`sample` is four documents and three queries, original content made for
this repository. It exists so the harness has something to run on and is
not a benchmark: a number on it means nothing. A suite worth quoting has
dozens of queries, written by someone who did not write the retriever, and
covers what games actually ask — who knows what, what happened earlier in
this playthrough, what is true *now* given world state.

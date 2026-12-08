# What has not happened yet is not retrieved, and what has ended is retrieved as past

- **Status:** Proposed
- **Date:** 2026-12-07
- **Issue:** —

## Context

A world changes, and its lore says so: a High King reigns until he is
killed, a city stands until it falls. Retrieval is bad at this. An
embedding doesn't encode *when* a fact is true. "Who is the High King?"
lands as close to every king's reign as to the current one's, and BM25
can't tell them apart either. A character asked in the middle of the story
would answer with whichever reign ranks first: one that has ended, or
worse, one that hasn't begun. The second is a spoiler, as much a leak as
knowledge from a scope the character may not read.

game-rag knows of time only through one soft term. A document may have a
`story_time`, and the query a `now`. The story term (*scoring-is-game-aware*)
scores a document 1 at `now`, halving into the past, and 0 if it is set
after `now`. That nudges a ranking but never removes a result, so a reign
that hasn't happened can still come first on similarity alone. A document
also has only one moment, while a page about a role spans several reigns,
one section each.

*What a character knows* is already the host's: it grants and loads
documents (*selection-is-by-document-id*). That's **knowledge time**, when
a character learned something. It is not **valid time**, when a fact is
true in the world. This decision is about valid time only.

## Decision

1. **A document and its sections carry when they are true.** A manifest
   document gains `valid: { "from": i64?, "to": i64? }` in the story's own
   units: from when it holds, and until when, `to` exclusive. A missing end
   is open: always has been, or still is. It also gains
   `periods: [{ "heading": [..], "valid": {..} }]`. Each period names a
   section by its heading path in that manifest's language (manifests are
   per locale) and gives that section its own interval, which applies to
   the whole section, nested ones included, unless a deeper period
   overrides it. A chunk takes the interval of the deepest period its
   heading path falls in, else the document's. A document with no `valid`
   is valid at every time, as every document is today.
2. **The pack stores the interval per chunk:** two i64s, 16 bytes a chunk,
   in a new pack format version. A pack of the old format reads as valid
   at every time.
3. **A chunk that hasn't begun is not retrieved.** When a query has a
   `now`, a chunk with `from > now` is outside the search. That covers
   dense and BM25 candidates, link expansion, and `unreached` summaries,
   where a document counts as begun if any of its intervals has begun. It
   is a filter in the exact scan, like the scope's mask
   (*the-loaded-set-is-searched-exactly*). A query without `now` filters
   nothing.
4. **A chunk that has ended is retrieved, as past.** A chunk with
   `to <= now` stays a candidate, because "who ruled before Torygg?" must
   still find it. It is scored with a new `Weights::ended` factor, below 1
   and tuned on the suite, so a current fact outranks an ended one of
   equal relevance. Its `Explanation` says `ended`, and `Format`'s context
   gives templates `valid_from` and `valid_to`, so the text a model reads
   can say "until 4E 201" in the game's own calendar.
5. **The story term stays** as it is: closeness to `now`, among what
   passes the filter.
6. **game-rag reads no dates out of text.** The host gives `now`, as it
   does today (*game-rag-never-calls-a-model*), and the author gives the
   intervals. A timeline's free-text dates are rendered as sentences
   (*labels-are-the-hosts-and-aliases-are-baked*), never parsed.

### Where Ripple keeps it

| Manifest | Ripple world page |
| --- | --- |
| `documents[].valid` | `page.json` `valid` |
| `documents[].periods[].heading` | the heading in that language whose anchor `page.json` `periods` names: `## Reign {#reign}`. The exporter strips the anchor from the prose. |
| `documents[].periods[].valid` | `page.json` `periods.<anchor>` |
| `documents[].story_time` (unchanged) | `page.json` `storyTime` |

Ripple's ADR *a-world-page-is-a-bundle* says how a page writes them.

## The experiment that decides it

**A temporal suite over UESP**, `uesp.time.en`, generated, judged and
reviewed like the others (`testbed/suites/generate.py`, `judge.py`,
`review.py`):

- **Intervals.** Every page that writes a date gets the span its
  subject holds: a ruler's reign, a war, a dynasty's rule, a section of a
  hold's history. Years are counted across eras (3E 433 is year 4249).
  Both judges propose each interval from sentences they quote, and every
  date must be written in its quote, which is checked against the page.
  Each page is then decided against written criteria (in
  `testbed/README.md`), by a person or by Claude Sonnet reading the whole
  page, and marked with who decided it. The decisions are committed in
  `testbed/reviews/uesp.time.json`; the prose, CC BY-SA, stays in
  `.cache/`.
- **Questions, each with a `now`:**
  - **Current-holder questions** (`now:`), from curated groups of pages
    that answer one question at different times: "Which dynasty holds
    the throne?" (Reman, Septim, Mede…), "Who is High King?", "Which war
    is the land caught up in?". Each is asked at two moments inside each
    member's interval, worded without a name or a date. The member that
    holds at `now` is grade 2, one that has ended is grade 0, and every
    page that hasn't begun is *future*.
  - **History questions** (`past:`): `uesp.en`'s reviewed questions
    about a page that has ended, asked at a moment after its end, so the
    filter is seen not to hide the past.
  - About 150 answerable questions: two thirds current-holder, one third
    history.
- **Suite format.** A query gains an optional `now` (an i64) and an
  optional `future`, the documents that haven't begun at `now`.
  `game-rag-eval` still only compares ids: it gains **Anachronism Rate**,
  the share of returned documents in `future`, reported as Leak Rate is.
- **Three runs:**
  1. today's retrieval, with no `now`;
  2. the story term alone, each document's `story_time` set to its
     interval's start;
  3. this decision.
- **Accepted if** run 3's Anachronism Rate is 0, as the filter guarantees,
  where runs 1 and 2 show what it costs today; its MRR on current-holder
  questions is above run 2's, paired, with the 95% interval of the
  difference above 0; and its MRR on history questions is not below run
  1's by more than that interval. `Weights::ended` is chosen on half the
  questions and reported on the other half.

## Consequences

- A character can't name a ruler who hasn't been crowned, whatever the
  similarity, and a host doesn't have to re-grant documents as the story
  moves to get that.
- Authors give intervals by hand, and a page whose facts change needs
  sections with anchors. A page without them behaves as today.
- A pack costs 16 bytes more a chunk: 4% of an e5-small chunk's 388 bytes
  of vector.
- The pack format and the manifest change, with an old pack still read.
- The suite format gains `now` and `future`, and the metrics Anachronism
  Rate: an ADR-level change to the metric conventions, made here.

**Revisit if** the suite shows ended facts need more than a factor, such as
a hard filter for "now" questions that the host would have to choose per
query; or if authors need intervals finer than a section, which would mean
marking sentences.

## Options considered

- **The story term alone, made steeper.** Soft, so a strong enough match
  that hasn't happened still wins. A document has one moment, so a role
  page can't say which reign is when.
- **Hide what has ended too**, showing only what is true at `now`. History
  questions would find nothing, and a character remembers the past.
- **The host re-grants documents as time passes.** It works today with no
  change, but every host rewrites the same bookkeeping. A page still can't
  be split by section, because grants are per document.
- **Separate documents per era** (one page per reign). Leaves game-rag
  as it is, but forces the author's world into retrieval's shape, against
  *labels-are-the-hosts-and-aliases-are-baked*.
- **Parse dates from text or timelines.** Calendars are each world's own,
  and reading them is a model's job, which game-rag never calls.

# Whether a document's other names help retrieval

**Question.** ADR
[*labels-are-the-hosts-and-aliases-are-baked*](../../adrs/labels-are-the-hosts-and-aliases-are-baked.md)
gave a manifest's documents `aliases`, the other names they go by, and
left open what the runtime does with them. Do they improve retrieval
matched as BM25 text, or through a name index?

**Answer.** Neither helps on UESP, and a name index hurts. Retrieval
uses no aliases. The pack keeps them for the host
(`DocumentMeta::aliases`).

## Method

- **Aliases:** UESP's redirects. Every Lore page that redirects to one of
  the corpus's 308 pages is one of its names, as the wiki keeps it for
  readers who type it. That gives 245 names on 125 pages, pinned in
  `testbed/corpora/uesp/pages.json` (`fetch.py --aliases` asks again).
- **Suites:** `uesp.en` and `uesp.it-en`, 712 questions each, and their
  231 two-page questions (`hop:`). Each arm is compared with today's
  retrieval by `game-rag-testbed compare`, with paired 95% intervals.
- **(a) Today:** aliases are baked and unused.
- **(b) Aliases as BM25 text:** added to the terms of each document's
  first chunk, so they cost postings once per document
  ([`aliases-in-bm25.patch`](aliases-in-bm25.patch), run with `ARM_B=1`).
- **(c) A name index:** every title and alias, as a run of terms, found
  consecutively in the question's terms (lowercased, as BM25's are). A
  named document's best chunk joins the candidates, and its chunks gain
  `Weights::name` in the score, at 0.05–0.5
  ([`name-index.patch`](name-index.patch), run with `--weights name=W`).

Raw scores and comparisons:
[`results/2026-12-12-ryzen-7800x3d.md`](results/2026-12-12-ryzen-7800x3d.md).

## Findings

| MRR, against (a) (paired 95% CI) | uesp.en | uesp.it-en | two-page, en | two-page, it-en |
| --- | --- | --- | --- | --- |
| (a) today | 0.922 | 0.800 | | |
| (b) aliases as BM25 text | −0.002 (−0.004 to 0) | −0.000 (−0.003 to +0.002) | −0.003 | −0.000 |
| (c) name index, 0.05 | **−0.014** (−0.022 to −0.005) | −0.000 (−0.009 to +0.009) | −0.015 | +0.014 (n.s.) |
| (c) name index, 0.1 | **−0.023** | **−0.018** | −0.019 | +0.009 (n.s.) |
| (c) name index, 0.5 | 0.780 | 0.698 | | |

1. **A question names more than its subject.** Two thirds of the pages
   a question names are not what it asks about: it names Skyrim, the
   Nords or the Empire as context. Questions in `uesp.en` name 1.75
   pages on average, and 0.33 of them are relevant. *Skyrim* alone is
   named wrongly 103 times. A name is weaker evidence than it looks.
2. **The pages a question is about are already found.** Today's MRR is
   0.92 in English, and the title is the top of every chunk's heading
   path, so it is embedded with every section. A name match adds little
   that dense retrieval lacks, and costs first places when a named
   context page outranks the subject (HitRate@1 −0.029 at 0.05).
3. **Across languages, names don't close the gap either.** Italian
   questions over English pages name fewer pages (1.12) with the same
   precision. The two-page questions move up by 0.009–0.014, inside
   their intervals.
4. **As BM25 text, aliases are too few to matter.** 245 names over 4,086
   chunks change almost no candidate.

So retrieval reads no aliases. That saves their postings (b) and the
name index's memory and per-question work (c). The bake still keeps
them, trimmed and once each, for a host that matches a typed name to a
page itself.

## Caveats

- **One corpus, generated questions.** The questions were written from
  the pages' text, so they use the names the pages use. Players who use
  nicknames a page never writes would gain more from aliases, and this
  suite cannot ask for that. If a game's logs show such questions
  failing, arm (c), with names weighted by how rarely they occur, is the
  experiment to repeat.
- **UESP's redirects are few and plain.** Most are spelling variants or
  section names, not the nicknames a player would use.
- **No accent folding.** Names and questions are lowercased only.

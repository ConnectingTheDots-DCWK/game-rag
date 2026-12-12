# Labels are the host's, and the names a document goes by are baked with it

- **Status:** Accepted — the runtime does not use aliases: neither BM25
  nor a name index improved the UESP suites
- **Date:** 2026-12-07; accepted 2026-12-12
- **Issue:** —

## Context

Ripple Effect's world pages (its ADR *a-world-page-is-a-bundle*) are the
first authored corpus game-rag will bake: a folder per page, one
`<locale>.md` per language, and from now on a `page.json` holding what is
true of the page in every language. Ripple tags pages with free-form,
GitHub-like labels its authors define (`kind/place`, `region/skyrim`,
`spoiler/act-3`), not a fixed list of kinds. Two questions follow for
game-rag: what of that metadata the bake needs, and what a label means to
the library.

Memory comes first in this design, then latency, then recall
([*retrieval-runs-on-the-cpu-in-system-ram*](retrieval-runs-on-the-cpu-in-system-ram.md)).
Whatever reaches a pack is paid for per document, in every pool that loads
it.

The manifest already carries a document's id, its title in the
manifest's locale, its Markdown, importance, story time and links. On UESP
the questions name people and places as players do, and the Italian
questions over English pages trail the English ones by 0.12 MRR
([uesp-baseline](../research/uesp-baseline/)): a name is the one part of
such a question that does not change with the language, and dense
retrieval across languages does not reward it.

## Decision

1. **The manifest is the contract, and it stays engine-neutral.** game-rag
   never reads `page.json` or any engine's files. An exporter (Ripple's,
   or a script) writes one manifest per locale.
2. **A document gains `aliases`: the other names it goes by, in any
   language**, as one flat list (`["Dragonsreach", "Jarl's keep"]`). Not
   per locale: a name a player types is matched whatever language the
   question is in, and a page's names rarely change in translation. The
   title stays per locale and is always one of its names.
3. **Labels are not baked.** game-rag knows documents and scopes and no
   taxonomy ([*selection-is-by-document-id*](selection-is-by-document-id.md)).
   A host turns labels into the document sets a scope may know or should
   load, at export or at runtime, as it turns anything else in its game
   state into those sets. A label that should steer *ranking* rather than
   selection reaches the scorer the way any per-query emphasis does, as a
   boost on the documents that carry it
   ([*scoring-is-game-aware*](scoring-is-game-aware.md)).
4. **An exporter hands over prose.** A figure is data a reader looks at,
   not text: an exporter renders what a figure states that a question may
   ask (a timeline's entries, as dated sentences) into the Markdown it
   bakes, and leaves the rest out.

How Ripple's page maps onto a manifest document:

| Manifest field | From |
| --- | --- |
| `id` | The page's id in `.ripple/registry.json` (32 hex characters parse as a UUID): the same in every locale's pack |
| `key` | The page's path, for people and tools |
| `title` | The first heading of `<locale>.md`, else the page's name |
| `text` | `<locale>.md`, with timelines rendered as sentences and charts dropped |
| `aliases` | `page.json` |
| `importance` | `page.json`, 0 when absent |
| `story_time` | `page.json`, absent when absent |
| `links` | The world pages its Markdown links to, by id |

## Consequences

- `Document` in `game-rag-bake` gains `aliases`, and the pack format a
  per-document list of names; until the first release that is a change
  without a version bump ([*a-pack-is-read-from-bytes-the-host-owns*](a-pack-is-read-from-bytes-the-host-owns.md)).
  A few dozen bytes a document, against 388 for each of its chunks.
- What the runtime does with them is an experiment on the reviewed UESP
  suites, judged before and after: a name index (exact, case- and
  accent-folded matches of a document's title and aliases in the query)
  fused with dense and BM25 by rank. UESP's redirects are its aliases, so
  the corpus has realistic ones. If the index does not move the English,
  Italian or multi-hop numbers, aliases stay in the manifest as BM25 text
  and the index is not built.
  **Settled 2026-12-12** ([aliases](../research/aliases/)): neither moved
  them. As BM25 text, MRR changed by −0.002 in English and 0 in Italian.
  The name index lowered English MRR by 0.014–0.023, because two thirds
  of the pages a question names are context, not its subject. So
  retrieval reads no aliases, not even as BM25 text, whose postings
  bought nothing. The pack keeps them, and `DocumentMeta::aliases` gives
  them to the host.
- A host that wants labels at runtime keeps its own table of them; the
  library gains no label API.
- Authoring guidance belongs with the exporter, not the library: one
  subject per page, a first sentence that says what the subject is,
  sections that make sense read alone (the bake embeds each chunk with
  its heading path), and facts a question may ask written as sentences.

## Options considered

- **A fixed `kind` field** (place, person, faction, …). What the UESP
  testbed uses to build its scholar and traveller scopes, but a game's
  categories are its own; labels cover it, and the host maps them.
- **Labels in the pack, as opaque strings.** Saves a host one table, costs
  every loaded document their bytes, and invites a filter API that would
  bypass the scope's mask. Rejected while no host needs it.
- **Aliases per locale.** Mirrors titles, but makes a translator maintain
  names that are almost always the same, and stops an English name from
  matching an Italian question.
- **Front matter in each `<locale>.md`.** Ripple's choice, for its own
  reasons: metadata copied into every language drifts the moment one copy
  is edited.

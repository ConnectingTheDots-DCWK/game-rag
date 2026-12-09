# The pool indexes each word once, for every scope

- **Status:** Accepted
- **Date:** 2026-12-09
- **Research:** [`docs/research/word-index/`](../research/word-index/)

## Context

BM25 kept an inverted index per resident document, built when it was
loaded. A query looked every word up in every document its scope had
loaded, and a word was stored again, with its hash-table entry and list
header, in every document that held it. On real text at 100k chunks that
made the pool 6.7 KB a chunk, four fifths of it the word indexes, and a
question 24 ms, where the vector scan over the same chunks takes 2 ms.
Memory is game-rag's first priority and latency its second.

BM25's statistics must stay the scope's own: a document a scope cannot see
changes neither which chunks it gets nor their scores
([*scoring-is-game-aware*](scoring-is-game-aware.md)).

## Decision

1. **The pool holds one inverted index**: each word once, with a list of
   the resident chunks holding it, as (slot, count) pairs, 6 bytes each,
   ascending by slot.
2. **A query walks its words' lists and keeps the slots in its scope's
   mask.** The number of chunks holding each word is counted the same way,
   and the scope keeps its loaded chunks' count and total length as it
   loads and unloads, so BM25's statistics are the scope's alone.
3. **Eviction removes a document's postings before its slots are reused.**
   Its postings are a contiguous run in each list, because the lists are
   sorted by slot; a word no resident chunk holds any more is forgotten.
4. **The budget counts the index exactly**, its spare capacity included.
   A load evicts for what it is estimated to cost, then for what the
   index actually grew by; if that cannot be found, the load is undone and
   refused. `Memory::shared` reports the bytes no one document accounts
   for: the vocabulary, the tables and the lists' room to grow.

## Consequences

- On UESP's text at 100k chunks, the pool falls from 670 MB to 153 MB, and
  a question over all of it from 24 ms to 3.7 ms (SCP: 823 → 172 MB, 32 →
  4.2 ms). No question of any suite ranks differently.
- A load costs more: 0.8 ms at the median over 100k chunks of real text,
  against 0.13 ms, as inserting into and removing from a common word's
  long list moves its tail. 0.3 ms at 10k chunks.
- A scope that loaded a small share of a large pool walks the whole pool's
  postings for each of its words: 0.66 ms against 0.60 at 5% of 100k.
- A document's bytes no longer sum to the pool's: the shared vocabulary is
  `Memory::shared`.

**Revisit if** loads during play become a cost a game notices: inserting
several documents in one pass over each word, or lists split into blocks,
would bound it without giving up the shared index.

## Options considered

- **Per-document indexes, kept** (the old design). A load was only a build
  of the document's own index, but memory and time grew with every
  document a word appears in.
- **Leaving postings of evicted documents behind**, cleaned in batches.
  Cheaper eviction, but the pool reuses freed slots at once, so a stale
  posting would score the newcomer for the old text until the next
  clean-up, or the pool would have to stop reusing slots and grow.
- **Unsorted lists, appended to.** Cheap loads, but removing a document
  would scan every list it appears in, which costs what the sorted lists'
  moves do, and scoring would write the score array out of order.
- **A scope-level index.** Statistics for free, but a document loaded by
  several scopes would be indexed again in each, which is the memory this
  decision is for.

# Selection is by document ID, in two layers, per scope

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

Several AI personas query the same knowledge, and what one may know must
never reach another's prompt. What a persona may know, and what is worth
holding in memory right now, change with story progression, random events,
location, the persona's own state — and every game models those
differently. A library that modelled any of them (personas, scenes, quests)
would fit one game and fight the rest.

Personas will also run in parallel, a handful at a time: GPU contention
caps it well before the CPU does, and most games will run them from one
thread.

## Decision

1. **The library knows documents and scopes, nothing else.** A document is
   a UUID with its chunks. A **scope** is one consumer of retrieval — a
   persona, in Ripple Effect — and holds two sets of document UUIDs:
   - **accessible**: what it may ever be shown;
   - **loaded**: what it wants in memory now.
2. **A search runs over `loaded ∩ accessible`, and nothing else.** The mask
   is applied *before* ranking, in one place. Filtering after ranking leaks:
   how many results come back, and how scores shift, both depend on what
   was masked out.
3. **Everything changes incrementally.** Grant and revoke access, load and
   unload, for one document or a batch, each costing in proportion to the
   documents named, never to the corpus. Rebuilding a scope is never the
   only way to change it.
4. **Documents are shared, not copied.** One pool per process holds every
   loaded document once, reference-counted by the scopes that loaded it. A
   document two personas both loaded costs its memory once; it is evicted
   only when no scope holds it ([*retrieval-runs-on-the-cpu-in-system-ram*](retrieval-runs-on-the-cpu-in-system-ram.md)).
5. **Scopes exist from the first version**, so many-persona hosts are not a
   redesign later.
6. **Threading is the host's.** Mutating a scope or the pool takes `&mut`;
   searching takes `&`. Many searches can share the pool across threads if
   the host wants that, and a single-threaded host pays nothing for it. No
   internal locks or threads.

## Consequences

- No leak is a property to prove, not a hope: property tests assert that no
  API path returns a chunk outside `accessible`, and `game-rag-eval` gets a
  leak-rate metric whose only acceptable value is zero.
- The host maps its game state to UUID sets. That is the price of making no
  assumptions, and the API should make it cheap (batch calls, diffs).
- Whether an accessible document must also be loaded to be found is
  answered by [*a-scope-knows-what-it-has-not-loaded*](a-scope-knows-what-it-has-not-loaded.md).

## Options considered

- **Model personas, scenes or factions.** Assumes how game state works.
  Rejected.
- **A filter expression evaluated per query** (as a vector database's
  `WHERE`). Puts access control in a query string, re-evaluated every call.
  Rejected for explicit sets.
- **One index per persona.** Duplicates shared knowledge in memory for every
  persona that has it. Rejected for the shared pool.

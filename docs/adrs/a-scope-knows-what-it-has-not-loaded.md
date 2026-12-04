# A scope knows what it has not loaded

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

A scope only searches what it has loaded ([*selection-is-by-document-id*](selection-is-by-document-id.md)),
but the answer to a question may sit in an accessible document that is not
loaded. Missing it silently makes a character forget things it knows. Loading
everything accessible defeats the loaded layer.

A game can turn the gap into behaviour: a character that pauses to recall
something, then remembers it on the next turn, reads as human.

## Decision

1. **Every accessible document has a resident summary.** One small vector
   per document (and its keywords) stays in memory for everything a scope
   may access, loaded or not: at 384 dimensions in i8, about 400 bytes per
   document — 4 MB for ten thousand.
2. **A search reports what it could not reach.** Alongside its results, a
   search returns the accessible-but-unloaded documents whose summary
   matched the query well, with their scores.
3. **The host decides what that means.** It can load them and search again
   now (if loading is fast enough, which the pack format should make it),
   load them in the background and retry next turn, or ignore them.
4. **"Trying to remember" ships as a default.** A formatting helper turns
   unreached documents into a placeholder the prompt can carry (*the
   character is trying to recall something about …*), with its wording the
   host's to change or drop.

## Consequences

- The same signal drives prefetching: what nearly matched is what to load
  next.
- Memory for summaries is proportional to accessible documents, not chunks,
  and is counted in the budget.
- Summary vectors are made at bake time (from the document's chunks), so
  the runtime adds no model work for them.

## Options considered

- **Search only what is loaded.** Characters silently forget. Rejected.
- **Load on demand, always, synchronously.** Hides a cost the host may not
  be able to pay in that frame. Offered as one of the host's choices, not
  imposed.

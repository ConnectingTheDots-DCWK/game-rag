# Content is baked before the game ships

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

A game's lore, its characters' knowledge and its worldbuilding notes are
written in an editor (for Ripple Effect, notes that link to one another and
to AI personas) and are fixed once the game ships. Converting documents,
chunking them with their structure in mind and embedding every chunk is
heavy work that needs heavy dependencies, and none of it has to happen on a
player's machine.

Retrieval is also the wrong tool for what *does* change during play —
what just happened, what a character feels now. That belongs to the game's
state and its prompts.

## Decision

1. **Two phases, two dependency sets.**
   - **Bake** (at export, in an editor or a command-line tool): convert the
     sources, chunk them context-aware with [docling.rs](https://github.com/docling-project/docling.rs),
     embed every chunk, resolve any graph of notes into plain document-ID
     sets, and write **packs**.
   - **Runtime** (in the shipped game): open packs, load and unload
     documents, embed the query, score, format. Nothing from the bake side
     is linked.
2. **The graph is resolved at bake time.** The notes graph is how authors
   express who knows what, but the runtime never traverses it to decide
   access: the exporter computes, for each persona or whatever the host
   needs, the set of document UUIDs it covers, and that set is what the
   runtime uses ([*selection-is-by-document-id*](selection-is-by-document-id.md)).
   Links between documents are kept in the pack only as a retrieval signal
   (expanding a strong hit to its neighbours, inside the mask).
3. **No live memory.** game-rag does not store, update or forget what
   happens during play. Story progression is expressed by which documents
   are made accessible and loaded, and by the prompt; chronology can be
   carried as optional per-document story time for scoring.

## Consequences

- The bake side may use whatever it needs (docling.rs, its own ONNX models
  for PDFs, the full embedding model tooling); the runtime stays small.
- The pack format is a contract between two versions of this library: it
  is versioned, and a runtime refuses a pack it cannot read rather than
  guessing. It records the embedding model that made it, and a runtime with
  a different model refuses it ([*embeddings-are-onnx-on-the-cpu*](embeddings-are-onnx-on-the-cpu.md)).
- Ripple Effect's exporter calls the bake library; other engines can use the
  command line.

## Options considered

- **Index at runtime, from the game's files.** Puts conversion, chunking and
  embedding thousands of chunks on the player's machine at load time.
  Rejected.
- **Traverse the graph at runtime for access.** Makes the runtime depend on
  how the editor models knowledge, and makes every access check a graph
  query. Rejected in favour of resolved ID sets.

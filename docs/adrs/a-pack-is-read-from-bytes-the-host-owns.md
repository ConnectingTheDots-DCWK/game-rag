# A pack is read from bytes the host owns

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

The runtime opens what the bake step wrote
([*content-is-baked-before-the-game-ships*](content-is-baked-before-the-game-ships.md)).
Games keep their content in very different places: loose files, their own
archive formats, an asset bundle, a download, memory in a browser. The core
must also build for `wasm32-unknown-unknown`, which has no filesystem.

## Decision

1. **The host hands the runtime bytes** (`Pack::from_bytes`, anything that
   becomes an `Arc<[u8]>`). The library never opens a file. A host may read a
   file, memory-map one, or pull the bytes out of its own archive.
   *2026-12-10:* `from_bytes` takes anything that gives a byte slice
   (`AsRef<[u8]> + Send + Sync`) and keeps it as it is. As an `Arc<[u8]>`,
   every pack was copied on opening and none could be mapped: over 63k
   chunks the heap peaked at twice the pack's 169 MB, and the pack stayed
   in the process's own memory ([memory](../research/memory/#the-pack-read-in-place)).
2. **One format, our own, versioned.** Little-endian sections behind a
   magic number and a format version: header (the embedding model, the
   locale), a document table, then one body per document. A pack from
   another format version, or whose model differs from the open packs', is
   refused with an error naming why.
3. **Opening parses only the header and table**, and checks every body lies
   within the bytes. A body is decoded when a scope loads its document.
4. **f32 vectors stay in the pack.** The pool holds i8 codes; the few
   candidates a search re-scores are read from the pack's bytes in place, so
   full-precision vectors never count against the budget
   ([*the-loaded-set-is-searched-exactly*](the-loaded-set-is-searched-exactly.md)).
   *2026-12-10:* so does chunk text. The pool keeps where each text is in
   the pack, and a hit's text is read from there: 745 bytes a chunk on
   SCP, 40% of what the pool held
   ([memory](../research/memory/#chunk-text-read-from-the-pack)).
5. **Malformed input is an error, never a panic or undefined behaviour.**
   Reading is bounds-checked, with no unsafe casts of bytes to numbers.

## Consequences

- If the host memory-maps the file, a pack costs only the pages a search
  touches; if it reads the file into memory, the whole pack is resident, and
  the host should count that against its own budget. The library cannot
  tell which, so the budget covers what *it* allocates.
- The format is documented in `crates/game-rag/src/pack.rs`. Until the first
  published release it may change without its version moving; from then on,
  every change moves it.
- Every truncation of a pack is tested to fail cleanly.

## Options considered

- **A path-based API.** Excludes the browser and hosts with their own asset
  storage. Rejected.
- **A general serialisation format** (rkyv, bincode, a database file). Ties
  the on-disk contract to a dependency's versioning, and gains nothing over
  a format this simple.

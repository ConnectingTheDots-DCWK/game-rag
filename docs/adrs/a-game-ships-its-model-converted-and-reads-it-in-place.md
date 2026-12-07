# A game ships its model converted to ONNX Runtime's format, and reads it in place

- **Status:** Accepted
- **Date:** 2026-12-07
- **Research:** [`docs/research/model-loading/`](../research/model-loading/)
- **Issue:** —

## Context

Memory comes first ([*retrieval-runs-on-the-cpu-in-system-ram*](retrieval-runs-on-the-cpu-in-system-ram.md)),
and after the compact tokenizer the model is most of what a game holds.
`OnnxEmbedder::new` took the model's bytes, which ONNX Runtime copies: while
the embedder is built the process holds both, which is the peak (367 MB
with e5-small, 1,371 MB with e5-large), and afterwards ONNX Runtime keeps
its own copy of every weight, though a query reads only a few rows of the
largest one, the token embedding table.

ONNX Runtime can instead read a model in its own format (ORT) in place,
from bytes the host keeps: the weights stay pages of the mapped file,
which the system drops under pressure and reads again on demand. The
spike measured the same vectors bit for bit and the same latency.

## Decision

1. **`OnnxEmbedder::from_file`** loads an ONNX model that ONNX Runtime
   reads itself, its digest hashed from a stream. The bake loads its model
   this way. `new(&[u8])` stays, for models a host keeps inside an
   archive.
2. **A game ships its model converted.** `convert_to_ort` (and
   `game-rag-bake convert --model <dir>`) writes `model.ort`, and beside it
   `model.ort.json`, a `Converted` record: the ONNX source's digest and
   the conversion's own.
   - **At optimisation level 2.** Level 1 changes the vectors (by up to
     0.02); level 3's layout changes may suit only the machine that
     converts. Level 2's vectors are bit-identical to the ONNX model's.
   - **Once.** Converting is not repeatable byte for byte, and converting
     a conversion optimises twice: an ORT-format model is refused as
     input, and the bake keeps a conversion whose record still describes
     both files.
   - **Known by its source.** Packs record the ONNX model's digest; the
     embedder reports it, after checking the bytes against the
     conversion's digest.
3. **`OnnxEmbedder::from_ort` takes `&'static [u8]`.** The session reads
   the bytes for as long as it lives. A game maps the file once and keeps
   the mapping, or includes the bytes in its binary; `'static` says so
   without `unsafe` in the library.
4. **Prepacking stays on.** ONNX Runtime copies the transformer's weights
   into a faster layout. Turning that off would save 20 MB with e5-small
   at a third more latency per query; no option is offered.

## Consequences

- With e5-small, the process's own (anonymous) memory falls from 155 MB to
  47 MB, the peak from 367 MB to 213 MB, and building the embedder from
  0.69 s to 0.52 s, a query still taking 3.4 ms; with e5-large, 786 MB to
  321 MB, the peak 1,376 MB to 907 MB, and 1.8 s to 1.0 s
  ([after shipping](../research/model-loading/results/2026-12-07-ryzen-7800x3d-shipped.md)). Resident memory counts the mapped pages until something needs
  the room: 183 MB with nothing else asking, 116 MB under pressure
  (e5-small).
- An ONNX Runtime upgrade may not read older ORT-format models. A game
  converts again from the ONNX source, which keeps the same digest, so
  packs stay valid.
- A game ships four files: `model.ort`, `model.ort.json`,
  `tokenizer.json` and `model.json`.
- Dropped pages come back from the page cache, or from disk if the system
  dropped that too: a few 4 KB reads for a query's new rows.

**Revisit if** a platform games target counts mapped file pages against
an app's memory limit as if they were its own: then in place saves only
the peak there. Measured on Linux only.

## Options considered

- **Bytes, as before.** Simplest, and the most memory.
- **From a file only.** Removes the peak's second copy, nothing after it.
- **Prepacking off.** 20 MB with e5-small, 290 MB with e5-large, for 30%
  and 65% more latency. Not worth it at small, the default.

# Embeddings are ONNX models run on the CPU, in-process

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

Searching by meaning needs the query embedded with the same model that
embedded the chunks at bake time, on the player's machine, fully locally —
local-only is a requirement of Ripple Effect as a whole. The model runs on
the CPU ([*retrieval-runs-on-the-cpu-in-system-ram*](retrieval-runs-on-the-cpu-in-system-ram.md)).

ONNX is the format small embedding models are published in, and ONNX
Runtime (through the `ort` crate, which `fastembed-rs` builds on) runs them
well on a CPU. ONNX Runtime does not build for `wasm32-unknown-unknown`.

## Decision

1. **Embedding models are ONNX**, run with ONNX Runtime on the CPU, in the
   game's process. The model and its tokenizer ship with the game's packs;
   nothing is downloaded at runtime.
2. **The pack records its model** (identity and digest), and a runtime
   embedding with a different model refuses the pack: vectors from two
   models are not comparable, and the failure would otherwise be silent bad
   retrieval.
3. **Behind a feature.** The core (packs, the pool, scopes, scoring,
   formatting) does not depend on ONNX Runtime and keeps building for
   `wasm32-unknown-unknown`. The ONNX embedder is the opt-in `onnx`
   feature. *(Amended 2026-12-04: this said "a default feature for native
   targets", which Cargo cannot express — a crate's default features do
   not depend on the target — and a default would break the wasm build for
   anyone who did not know to turn it off.)*
4. **One ONNX Runtime version per game.** If anything else a game links uses
   ONNX Runtime — for Ripple Effect, a speech runtime for games, if one is
   ever built — its version is kept in step with game-rag's, so a game never
   carries two.
5. **The web is wanted, not required.** Native games are where these
   features will mostly be built, but a browser build would be valuable. Its
   routes, to investigate later: a pure-Rust ONNX runtime (e.g. `tract`)
   behind the same interface, or the host's onnxruntime-web over the
   component boundary.

## Consequences

- The embedding model is a choice to make on the testbed: latency on a
  floor CPU against accuracy on the suites. Candidates are small (around
  20–150 M parameters, 384–768 dimensions).
- The bake and the runtime embed through one type, `OnnxEmbedder`, over
  `ort` directly: one implementation of tokenising, prefixing and pooling,
  so queries and chunks cannot drift apart. fastembed-rs was not needed.
- The default model is `intfloat/multilingual-e5-small` (MIT, 384
  dimensions), fetched by `tool/fetch_model.sh` against pinned digests.
  *Measured 2026-12-04
  ([bootstrap-baseline](../research/bootstrap-baseline/)):* its f32 export
  peaks at 1.6 GB of process memory, over the whole retrieval budget; the
  int8 export (`fetch_model.sh int8`) peaks at 0.66 GB and loses up to
  0.05 MRR on the Elsenmar suites. int8 is the candidate default, pending
  the larger suites and a CPU without AVX-512 VNNI. On the SRD and SCP
  suites it is within 0.01 MRR of f32 in English and 0.01–0.02 lower in
  Italian, 25% faster per query: only the CPU question remains.
  *Settled 2026-12-04:* run under QEMU as a Haswell (AVX2, no AVX-512),
  int8 queries against a pack baked on a VNNI CPU score srd.en MRR 0.401
  against 0.409 natively, within the suite's ±0.04
  ([int8-without-vnni](../research/int8-without-vnni/)). **int8 is the
  default**; `fetch_model.sh f32` still fetches the original.

## Options considered

- **The host's model server embeds.** Ties retrieval to a server being up
  and breaks local-only hosts that do not run one. Rejected.
- **A pure-Rust runtime everywhere.** Would give the web for free, at a cost
  in speed and model coverage still to be measured. Kept as the web route.

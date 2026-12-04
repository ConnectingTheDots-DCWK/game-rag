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
   `wasm32-unknown-unknown`. The ONNX embedder is a default feature for
   native targets.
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
- fastembed-rs is a candidate for the bake side (batch embedding, model
  zoo); the runtime may use `ort` directly to keep its dependencies small.

## Options considered

- **The host's model server embeds.** Ties retrieval to a server being up
  and breaks local-only hosts that do not run one. Rejected.
- **A pure-Rust runtime everywhere.** Would give the web for free, at a cost
  in speed and model coverage still to be measured. Kept as the web route.

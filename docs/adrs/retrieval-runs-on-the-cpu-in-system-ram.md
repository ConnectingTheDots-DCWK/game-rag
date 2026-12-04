# Retrieval runs on the CPU, in system RAM, within a budget the host sets

- **Status:** Accepted
- **Date:** 2026-12-04
- **Research:** [`docs/research/steam-hardware-survey/`](../research/steam-hardware-survey/)

## Context

A game using game-rag also renders and runs a language model, and both
compete for VRAM. System RAM is far less contested while a game plays.

The floor is **16 GB of system RAM and 8 GB of VRAM**: below it, the game,
the model and retrieval cannot share the machine without results too poor
to work around. In November 2026 that floor reached 66.7–78.3% of surveyed
Steam machines, VRAM being the constraint and rising about a point a month.
Games that build on this will trade some graphics for interactivity, and
top-end graphics already need top-end GPUs.

## Decision

1. **Zero VRAM.** Embedding the query, scoring and search run on the CPU,
   and everything game-rag holds is in system RAM.
2. **A budget the host sets, not one the library guesses.** The host gives
   the pool a byte budget and may change it at any time; a sensible range
   is 512 MB to 1 GB. The library does not read the system's free memory:
   that is platform-specific, absent in a browser, and the game's decision.
3. **Exact accounting.** The pool knows the bytes each document costs and
   the total, and reports both.
4. **Eviction, then refusal.** Over budget, documents no scope has loaded
   but that are cached are evicted least-recently-used first. If what scopes
   hold still exceeds the budget, a load is refused with an error the host
   can act on — never silently dropped.

## Consequences

- Quantised storage matters: it decides how much lore fits in the budget
  (see [*the-loaded-set-is-searched-exactly*](the-loaded-set-is-searched-exactly.md)).
- A helper that proposes a budget from the machine's free memory can come
  later as an optional feature, outside the core.

## Options considered

- **GPU vector search.** Takes VRAM from the model and the renderer for a
  search the CPU does within budget. Rejected.
- **Self-regulating on system memory pressure.** Platform-specific and makes
  the library's behaviour depend on what else the player runs. Rejected for
  the host-set budget.

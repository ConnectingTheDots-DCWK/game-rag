# Embedding threads: does ONNX Runtime's spinning cost a game CPU for nothing?

**Question.** After a run, ONNX Runtime's intra-op thread pool spins,
waiting for more work, rather than sleeping. That suits a server answering
back to back. A game asks a question now and then, between frames, while
its own threads want the cores. What does a question cost the game, at
each thread count, with spinning on (ONNX Runtime's default) and off?

**Answer:** spinning costs about 20 ms of CPU on every extra thread after
each question, for a question that needs 5-10 ms of work, and takes up to
22% of a busy game's work. Off, the CPU a question takes is its work
alone. A question is 0.4-1.2 ms slower, and a bake is no slower. The
embedder now turns spinning off.

```sh
cargo run --release -- <model dir> <suite.json> [questions]   # default 200
GAP_MS=100 cargo run --release -- <model dir> <suite.json> 25  # another pace
```

## Method

- **The real model and questions:** multilingual-e5-small int8, run
  through ONNX Runtime directly, as the library's embedder does, on
  `uesp.en`'s first 200 questions (28.9 tokens on average), one at a time.
  Tokenising is done beforehand, because only the session's settings
  vary.
- **Settings:** intra-op threads 1, 2, 4 and 8, each with spinning on and
  off, a fresh session each.
- **Three paces:**
  - back to back;
  - one question a frame (16.7 ms apart), as a game asks;
  - one a frame while a "game" runs a busy thread on every logical CPU.
  Then 100 ms and 1 s apart, to see how long the pool spins.
- **Measured:** latency p50/p95, and the CPU all threads but the game's
  spent per question (each thread's `schedstat`). Under load, also the
  share of the game's work lost, against the same time without questions.
- **The bake:** UESP (4,086 chunks) baked twice with spinning on and twice
  off, all threads.
- One machine: Ryzen 7 7800X3D, 8 cores, 16 logical CPUs. Raw output:
  [`results/2026-12-09-ryzen-7800x3d.md`](results/2026-12-09-ryzen-7800x3d.md).

## Findings

One question a frame (latency p50 ms; CPU ms a question; under full load,
the game's work lost):

| threads | spinning | latency, idle CPU | CPU a question | latency, CPU busy | game work lost |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | — | 4.52 | 4.7 | 8.8 | 2.2% |
| 2 | on | 3.26 | 23.5 | 6.9 | 6.1% |
| 2 | off | 3.61 | 5.9 | 10.3 | 5.5% |
| 4 | on | 2.35 | 60.6 | 7.8 | 14.5% |
| 4 | off | 3.34 | 7.4 | 9.1 | 3.2% |
| 8 | on | 2.15 | 136.8 | 10.5 | 22.1% |
| 8 | off | 3.31 | 10.5 | 10.3 | 2.0% |

1. **The pool spins about 20 ms after every question, on every thread.**
   A frame apart, it never stops: at 8 threads a question burns 137 ms of
   CPU for 10 ms of work. With questions 100 ms or 1 s apart, a question
   still costs 77 ms of CPU at 4 threads and 180 ms at 8.
2. **It takes the game's cores.** With every core busy, spinning at 8
   threads took 22% of the game's work. Off, every thread count cost the
   game 2-6%, about the question's own work.
3. **Off costs a question 0.4-1.2 ms on an idle CPU** (3.26 → 3.61 ms at 2
   threads, 2.15 → 3.31 at 8): the workers wake from sleep, not from a
   spin. Back to back the gap is larger (1.6 → 2.8 ms at 8 threads), but a
   game does not ask back to back.
4. **Threads help little, and not at all under load.** Without spinning, 2
   threads take 3.6 ms against 1 thread's 4.5. Four or eight take 3.3. With
   the game busy, every setting takes 7-10 ms at p50, and p95 is 16-27 ms.
   A game should ask for one or two threads.
5. **The bake does not notice.** UESP bakes in 49.5 s with spinning on or
   off, and the packs are byte-identical. A bake's runs are batches long
   enough that the pool is rarely idle.

## What follows

- The embedder turns intra-op spinning off, unconditionally, with no new
  option: no caller measured here gains from it.
- `OnnxEmbedder`'s docs advise a game one or two threads.

## Limits

- One machine and one model. A larger model's run is longer, so spinning's
  share of its cost is smaller, but the burn per question is the same.
- The "game" is a busy loop at normal priority. A real game's threads
  block on the GPU and on I/O, and leave gaps that spinning would fill
  less visibly but just as wastefully.

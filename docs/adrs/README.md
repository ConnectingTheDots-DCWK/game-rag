# Architecture decision records

One file per decision, named for what was decided as a phrase
(`retrieval-is-hybrid.md`, `an-npc-only-recalls-what-it-witnessed.md`), not
numbered — the name is how the code and the other docs refer to it. Copy
[`_template.md`](_template.md).

An ADR is written when a choice is made that someone will later want to
undo without knowing why it was made. It is not edited afterwards except to
mark it **Superseded by** another; the reasoning at the time stays readable.

| Decision | Status |
| --- | --- |
| [Content is baked before the game ships](content-is-baked-before-the-game-ships.md) | Accepted |
| [game-rag never calls a language model](game-rag-never-calls-a-model.md) | Accepted |
| [Selection is by document ID, in two layers, per scope](selection-is-by-document-id.md) | Accepted |
| [A scope knows what it has not loaded](a-scope-knows-what-it-has-not-loaded.md) | Accepted |
| [Retrieval runs on the CPU, in system RAM, within a budget the host sets](retrieval-runs-on-the-cpu-in-system-ram.md) | Accepted |
| [Embeddings are ONNX models run on the CPU, in-process](embeddings-are-onnx-on-the-cpu.md) | Accepted |
| [The loaded set is searched exactly, over i8 vectors, by game-rag itself](the-loaded-set-is-searched-exactly.md) | Accepted |
| [A pack is read from bytes the host owns](a-pack-is-read-from-bytes-the-host-owns.md) | Accepted |
| [Scoring is game-aware, transparent and the host's to weigh](scoring-is-game-aware.md) | Proposed |
| [A question its asker cannot answer is judged on leaks, not accuracy](a-question-its-asker-cannot-answer-is-judged-on-leaks.md) | Accepted |
| [Retrieval is reported as Hit Rate, MRR, nDCG, Recall and Leak Rate](retrieval-is-reported-as-hit-rate-mrr-ndcg-recall-and-leaks.md) | Accepted |
| [Labels are the host's, and the names a document goes by are baked with it](labels-are-the-hosts-and-aliases-are-baked.md) | Proposed |
| [A Unigram vocabulary is held compactly, by game-rag, and checked against `tokenizers`](a-unigram-vocabulary-is-held-compactly.md) | Accepted |
| [A game ships its model converted to ONNX Runtime's format, and reads it in place](a-game-ships-its-model-converted-and-reads-it-in-place.md) | Accepted |
| [What has not happened yet is not retrieved, and what has ended is retrieved as past](what-has-not-happened-is-not-retrieved.md) | Proposed |
| [The pool indexes each word once, for every scope](the-pool-indexes-each-word-once.md) | Accepted |

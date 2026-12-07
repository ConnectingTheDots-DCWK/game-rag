# A Unigram vocabulary is held compactly, by game-rag, and checked against `tokenizers`

- **Status:** Accepted
- **Date:** 2026-12-07
- **Research:** [`docs/research/memory/`](../research/memory/)
- **Issue:** —

## Context

Memory comes first in game-rag's design
([*retrieval-runs-on-the-cpu-in-system-ram*](retrieval-runs-on-the-cpu-in-system-ram.md)).
Measured step by step, the largest single thing a game running game-rag
held was the query tokenizer: Hugging Face `tokenizers` builds
multilingual-e5's Unigram vocabulary (250,002 pieces of 5.5 characters on
average, the same for every e5 size) into 223 MB of maps and byte trie,
from pieces that take 10 MB as a list. With e5-small that was half the
process, before a word of lore was loaded.

The tokenizer has to match the bake's exactly: a query tokenized
differently from the chunks is embedded into a slightly different space,
and nothing would report it.

## Decision

1. **For a Unigram `tokenizer.json`, game-rag holds the model itself**
   (`crates/game-rag/src/unigram.rs`): every piece in one byte buffer, its
   score, and a double-array trie from piece to id (`yada`, MIT OR
   Apache-2.0, the structure SentencePiece itself uses), built when the
   embedder is. Segmentation is `tokenizers`' Viterbi, step for step.
2. **Only the model is ours.** Normalising, pre-tokenising, special tokens
   and post-processing stay `tokenizers`' own, built from the same file,
   inside its `TokenizerImpl`. Any other model type (WordPiece, BPE), a
   Unigram with byte fallback, or one the trie cannot hold (a piece with a
   NUL byte, or no piece but the empty one), is read by `tokenizers`
   whole, as before: more memory, the same tokens.
4. **The ONNX Runtime session is built before the tokenizer.** Building
   the trie frees buffers of a few megabytes, which raises glibc's mmap
   threshold; ONNX Runtime's large allocations after that come from the
   heap and are not returned when freed. Built in the other order,
   e5-large held 110 MB more.
3. **Parity is a test, not a claim.** A property test compares the two on
   random strings over a vocabulary built for the rules' edge cases (ties,
   unknown characters fused, multi-byte characters with and without a
   piece). A model-gated test reads e5's real `tokenizer.json` both ways
   and requires the same ids for every corpus text and suite question in
   the checkout, plus scripts, emoji and control characters the corpora
   lack.

## Consequences

- e5's tokenizer costs 11.6 MB of heap instead of 235 MB. With e5-small
  and all of UESP loaded the process holds 203 MB instead of 460 MB, and
  peaks at 367 MB instead of 641 MB
  ([measured](../research/memory/README.md#after-the-compact-tokenizer)).
- Tokenizing is slightly faster than `tokenizers` (all of UESP in 0.28 s
  against 0.29–0.34 s).
- Building the trie adds about 0.35 s to creating an embedder, once per
  game launch, on a Ryzen 7800X3D.
- A `tokenizers` upgrade that changes how Unigram segments would show as a
  failed parity test, and the model here follows it.
- The model cannot be saved or trained; nothing in game-rag needs either.

**Revisit if** a model the library ships for uses a tokenizer type this
does not cover and its memory matters: the same approach applies to
WordPiece and BPE. Or if building the trie is slow on the hardware games
target: then the bake writes it beside the model, and the runtime checks
it against the `tokenizer.json` digest and rebuilds it if missing or
stale. Only once that check is complete, though: yada reads its array
unchecked, so a corrupt or tampered trie would read out of bounds.

## Options considered

- **Keep `tokenizers`' Unigram.** No code to own, and 230 MB a game pays
  before it loads anything.
- **Trim the vocabulary** to the pieces a game's languages use. Shrinks
  the tokenizer and the model's embedding table too, but changes the model
  and needs every suite re-judged; it remains a separate experiment, and
  this decision makes its tokenizer half unnecessary.
- **Pieces sorted by their bytes**, a position's matches found by
  narrowing a range of that order a byte at a time. No dependency and
  3 MB less, but tokenizing took twice as long as `tokenizers`; the trie
  is the structure the next reader expects.
- **A trie built once and stored.** Saves the 0.35 s, at the cost of a
  file format, a digest check, and the out-of-bounds risk above.
- **Another tokenizer crate** (a SentencePiece binding). A C++ dependency
  in a pure-Rust runtime, and still a second implementation to keep in
  parity.

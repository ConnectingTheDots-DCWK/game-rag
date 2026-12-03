//! Retrieval-augmented generation tailored for games.
//!
//! `game-rag` gives a game's language model the context it needs at the
//! moment it is asked: the lore, the quest log, what this NPC knows, what the
//! player has done. Its requirements and architecture are being designed;
//! see `docs/adrs/` in the repository for what has been decided.
//!
//! Accuracy is measured with [`game-rag-eval`](https://docs.rs/game-rag-eval)
//! and performance with the criterion benchmarks under `benches/`.

/// This crate's version, as Cargo built it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

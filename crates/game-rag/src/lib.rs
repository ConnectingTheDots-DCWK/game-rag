//! Retrieval-augmented generation tailored for games.
//!
//! `game-rag` gives a game's language model the context it needs at the
//! moment it is asked: the lore, the quest log, what this character knows.
//! It never calls a model itself; the game asks, and decides what to do with
//! the answer. Why it is shaped this way is in the repository's
//! `docs/adrs/`.
//!
//! Content is *baked* into packs before the game ships. At runtime a [`Rag`]
//! opens packs from bytes the game supplies, and each consumer of retrieval —
//! a character, say — gets a scope: the documents it may access, and the
//! ones it has loaded. A search sees only what its scope has loaded.
//!
//! ```
//! use game_rag::{ChunkInput, DocId, DocumentMeta, ModelInfo, Pack, PackWriter, Rag, Valid};
//!
//! let model = ModelInfo {
//!     id: "toy".into(), digest: "0".into(), dim: 4,
//!     query_prefix: String::new(), passage_prefix: String::new(),
//! };
//! let forge = DocId::from_u128(1);
//! let crypt = DocId::from_u128(2);
//! let mut writer = PackWriter::new(model, "en-US");
//! for (id, title, v) in [(forge, "The forge", [1.0, 0.0, 0.0, 0.0]),
//!                        (crypt, "The crypt", [0.0, 1.0, 0.0, 0.0])] {
//!     let meta = DocumentMeta { id, title: title.into(), importance: 0.0, story_time: None, links: vec![], aliases: vec![] };
//!     writer.add(meta, vec![ChunkInput { text: title.into(), vector: v.to_vec(), valid: Valid::default() }])?;
//! }
//!
//! let mut rag = Rag::new();
//! rag.open_pack(Pack::from_bytes(writer.finish())?)?;
//! let smith = rag.create_scope();
//! rag.grant(smith, &[forge])?;
//! rag.load(smith, &[forge])?;
//!
//! // The crypt is closer to this query, but the smith cannot see it.
//! let hits = rag.search(smith, &[0.1, 1.0, 0.0, 0.0], 5)?;
//! assert_eq!(hits.len(), 1);
//! assert_eq!(hits[0].doc, forge);
//! # Ok::<(), game_rag::Error>(())
//! ```

mod codec;
mod embed;
mod error;
#[cfg(feature = "templates")]
mod format;
mod kernels;
mod lexical;
mod pack;
mod pool;
mod rag;
mod score;
mod tokens;
#[cfg(feature = "onnx")]
mod unigram;

#[cfg(feature = "onnx")]
pub use embed::{Converted, ModelSpec, OnnxEmbedder, convert_to_ort};
pub use embed::{Embedder, Kind};
pub use error::Error;
#[cfg(feature = "templates")]
pub use format::{DEFAULT_REMEMBERING, DEFAULT_TEMPLATE, Format, Prompt};
pub use pack::{ChunkInput, DocumentMeta, FORMAT_VERSION, ModelInfo, Pack, PackWriter, Valid};
pub use rag::{DEFAULT_BUDGET, Hit, Memory, NOVELTY_MEMORY, Rag, ScopeId};
pub use score::{Explanation, Query, Retrieval, Scored, Scorer, Unreached, Weights};
#[cfg(feature = "tokenizer")]
pub use tokens::TokenizerCounter;
pub use tokens::{Estimate, TokenCounter};

/// A document's id. The library knows documents by id and nothing else
/// about the game.
pub type DocId = uuid::Uuid;

/// This crate's version, as Cargo built it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

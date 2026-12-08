use std::fmt;

use crate::DocId;

/// Everything game-rag can refuse, each with enough to act on.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The pack ends before a field it promises.
    Truncated,
    /// The pack is not a game-rag pack.
    BadMagic,
    /// The pack was written by a format this build cannot read.
    UnsupportedVersion {
        /// The pack's format version.
        found: u32,
        /// The version this build reads.
        supported: u32,
    },
    /// A field the format defines has an impossible value.
    Corrupt(&'static str),
    /// A pack's embedding model differs from the packs already open: their
    /// vectors are not comparable.
    ModelMismatch {
        /// The model of the packs already open.
        expected: String,
        /// The model of the pack refused.
        found: String,
    },
    /// A vector's length is not the model's dimension.
    DimensionMismatch {
        /// The model's dimension.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// A vector holds a NaN or an infinity, or is all zeros.
    InvalidVector(DocId),
    /// A chunk's interval does not begin before it ends.
    InvalidInterval(DocId),
    /// A query vector holds a NaN or an infinity, or is all zeros.
    InvalidQuery,
    /// A document with no chunks: there would be nothing to retrieve.
    EmptyDocument(DocId),
    /// The same document id twice, in one pack or across open packs.
    DuplicateDocument(DocId),
    /// No open pack has this document.
    UnknownDocument(DocId),
    /// The scope was dropped, or never existed.
    UnknownScope,
    /// A scope tried to load a document it has not been granted.
    NotAccessible(DocId),
    /// The embedding model failed: it could not be loaded, or could not
    /// embed a text. The message is the model runtime's.
    Embedding(String),
    /// Loading would exceed the memory budget even after evicting every
    /// document no scope holds.
    OverBudget {
        /// Bytes the load needs.
        needed: usize,
        /// Bytes free once everything evictable is evicted.
        available: usize,
    },
    /// A prompt template failed to compile or render. The message is the
    /// template engine's, with the line.
    Template(String),
    /// A tokenizer could not be loaded, or could not count a text.
    Tokenizer(String),
    /// A prompt does not fit its token budget even with every hit and
    /// unreached document dropped: the template alone is over.
    TokenBudget {
        /// Tokens the shortest render took.
        needed: usize,
        /// The budget.
        budget: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "the pack ends before a field it promises"),
            Self::BadMagic => write!(f, "not a game-rag pack"),
            Self::UnsupportedVersion { found, supported } => write!(
                f,
                "pack format {found} is not supported; this build reads format {supported}"
            ),
            Self::Corrupt(what) => write!(f, "corrupt pack: {what}"),
            Self::ModelMismatch { expected, found } => write!(
                f,
                "the pack was embedded with {found}, but the open packs use {expected}"
            ),
            Self::DimensionMismatch { expected, found } => {
                write!(
                    f,
                    "a vector has {found} dimensions; the model has {expected}"
                )
            }
            Self::InvalidVector(id) => write!(
                f,
                "document {id} has a vector that is not finite, or is zero"
            ),
            Self::InvalidInterval(id) => write!(
                f,
                "document {id} has a chunk whose interval does not begin before it ends"
            ),
            Self::InvalidQuery => write!(f, "the query vector is not finite, or is zero"),
            Self::EmptyDocument(id) => write!(f, "document {id} has no chunks"),
            Self::DuplicateDocument(id) => write!(f, "document {id} appears more than once"),
            Self::UnknownDocument(id) => write!(f, "no open pack has document {id}"),
            Self::UnknownScope => write!(f, "the scope does not exist"),
            Self::NotAccessible(id) => write!(f, "document {id} is not accessible to the scope"),
            Self::Embedding(message) => write!(f, "embedding failed: {message}"),
            Self::OverBudget { needed, available } => write!(
                f,
                "loading needs {needed} bytes but only {available} can be freed within the budget"
            ),
            Self::Template(message) => write!(f, "prompt template: {message}"),
            Self::Tokenizer(message) => write!(f, "tokenizer: {message}"),
            Self::TokenBudget { needed, budget } => write!(
                f,
                "the prompt takes {needed} tokens with nothing retrieved in it; the budget is {budget}"
            ),
        }
    }
}

impl std::error::Error for Error {}

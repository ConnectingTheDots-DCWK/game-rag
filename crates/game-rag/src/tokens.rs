//! Counting tokens, for a prompt's budget.
//!
//! The count that matters is the *generating* model's — the language model
//! the game sends the prompt to — not the embedding model's. game-rag does
//! not know which that is, so the host says, through a [`TokenCounter`]:
//! [`Estimate`] when it has no tokenizer to hand, a [`TokenizerCounter`]
//! over the generator's own `tokenizer.json` when it has.

use crate::Error;

/// Counts the tokens a text costs in a prompt.
pub trait TokenCounter {
    /// Tokens in `text`, as the generating model would split it.
    fn count(&self, text: &str) -> Result<usize, Error>;
}

/// A tokenizer-free estimate: one token per three bytes of UTF-8, rounded
/// up.
///
/// Bytes rather than characters, because that is what makes one rule fit
/// several scripts. BPE tokenizers average about four characters a token in
/// English and fewer in Italian or German, and a CJK character — three bytes
/// — is often a token on its own. Three bytes a token overestimates English
/// by about a third, lands near Romance languages, and is close for CJK: it
/// errs toward a shorter prompt, the safe side of a budget.
#[derive(Debug, Clone, Copy, Default)]
pub struct Estimate;

impl TokenCounter for Estimate {
    fn count(&self, text: &str) -> Result<usize, Error> {
        Ok(text.len().div_ceil(3))
    }
}

#[cfg(feature = "tokenizer")]
pub use exact::TokenizerCounter;

#[cfg(feature = "tokenizer")]
mod exact {
    use std::fmt;

    use tokenizers::Tokenizer;

    use super::TokenCounter;
    use crate::Error;

    /// Counts with a Hugging Face `tokenizer.json`: the generating model's
    /// own, for an exact budget.
    pub struct TokenizerCounter {
        tokenizer: Tokenizer,
    }

    impl fmt::Debug for TokenizerCounter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("TokenizerCounter").finish_non_exhaustive()
        }
    }

    impl TokenizerCounter {
        /// Loads a tokenizer from its `tokenizer.json` bytes.
        pub fn from_bytes(json: &[u8]) -> Result<Self, Error> {
            Ok(Self {
                tokenizer: Tokenizer::from_bytes(json)
                    .map_err(|e| Error::Tokenizer(e.to_string()))?,
            })
        }
    }

    impl TokenCounter for TokenizerCounter {
        /// Without special tokens: the context is a part of a prompt, and
        /// the prompt's own start and end are counted once, by the host.
        fn count(&self, text: &str) -> Result<usize, Error> {
            Ok(self
                .tokenizer
                .encode_fast(text, false)
                .map_err(|e| Error::Tokenizer(e.to_string()))?
                .len())
        }
    }
}

//! Turning text into vectors.
//!
//! The core only defines what an embedder is, so it builds for
//! `wasm32-unknown-unknown`, where a host embeds however it can and calls
//! [`Rag::search`](crate::Rag::search) with the vector. The `onnx` feature
//! adds [`OnnxEmbedder`], the one the bake step uses: queries embedded with
//! it at runtime are comparable with the chunks it embedded at bake time
//! (ADR *embeddings-are-onnx-on-the-cpu*).

use crate::{Error, ModelInfo};

/// Which side of a search a text is on. Asymmetric models such as e5 are
/// trained with a different prefix on each, and retrieve worse without them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// What a search asks.
    Query,
    /// What a search finds: a chunk of a document.
    Passage,
}

/// Something that embeds text with one model.
pub trait Embedder {
    /// The model, as packs record it: a pack opens alongside an embedder only
    /// if the two are equal.
    fn model(&self) -> &ModelInfo;

    /// One unit-length vector per text, in order. The model's prefix for
    /// `kind` is applied here; callers pass the bare text.
    fn embed(&mut self, kind: Kind, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error>;
}

#[cfg(feature = "onnx")]
pub use onnx::{ModelSpec, OnnxEmbedder};

#[cfg(feature = "onnx")]
mod onnx {
    use std::fmt::{self, Write};
    use std::sync::OnceLock;

    use ort::session::Session;
    use ort::value::TensorRef;
    use sha2::{Digest, Sha256};
    use tokenizers::{Encoding, PaddingParams, Tokenizer, TruncationParams};

    use super::{Embedder, Kind};
    use crate::unigram::{self, Compact};
    use crate::{Error, ModelInfo};

    /// The model's tokenizer: a Unigram one (e5's) in game-rag's compact
    /// form, anything else as `tokenizers` reads it.
    #[expect(
        clippy::large_enum_variant,
        reason = "one per embedder, so a few hundred bytes either way cost nothing"
    )]
    enum Tokens {
        Compact(Compact),
        Other(Tokenizer),
    }

    impl Tokens {
        fn read(json: &[u8]) -> Result<Self, Error> {
            match unigram::read(json).map_err(failed)? {
                Some(t) => Ok(Self::Compact(t)),
                None => Ok(Self::Other(Tokenizer::from_bytes(json).map_err(failed)?)),
            }
        }

        fn configure(
            &mut self,
            truncation: TruncationParams,
            padding: PaddingParams,
        ) -> Result<(), Error> {
            match self {
                Self::Compact(t) => {
                    t.with_truncation(Some(truncation)).map_err(failed)?;
                    t.with_padding(Some(padding));
                }
                Self::Other(t) => {
                    t.with_truncation(Some(truncation)).map_err(failed)?;
                    t.with_padding(Some(padding));
                }
            }
            Ok(())
        }

        fn encode(&self, text: &str, special: bool) -> Result<Encoding, Error> {
            match self {
                Self::Compact(t) => t.encode_fast(text, special),
                Self::Other(t) => t.encode_fast(text, special),
            }
            .map_err(failed)
        }

        fn encode_batch(&self, texts: Vec<String>, special: bool) -> Result<Vec<Encoding>, Error> {
            match self {
                Self::Compact(t) => t.encode_batch_fast(texts, special),
                Self::Other(t) => t.encode_batch_fast(texts, special),
            }
            .map_err(failed)
        }
    }

    /// What an embedder needs to know about a model that its files do not
    /// say.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ModelSpec {
        /// A name for people, e.g. `intfloat/multilingual-e5-small`.
        pub id: String,
        /// The vectors' dimension.
        pub dim: u32,
        /// The model's window in tokens, special tokens included. Longer
        /// texts are truncated; the bake chunks so that none is.
        pub max_tokens: usize,
        /// Prepended to a query (e5's `"query: "`).
        pub query_prefix: String,
        /// Prepended to a chunk (e5's `"passage: "`).
        pub passage_prefix: String,
    }

    /// A sentence-embedding model in ONNX on the CPU: tokenise, run, mean-pool
    /// over the real tokens, normalise. That is how the e5 family and most
    /// sentence-transformers models are pooled.
    pub struct OnnxEmbedder {
        session: Session,
        tokenizer: Tokens,
        info: ModelInfo,
        max_tokens: usize,
        token_type_ids: bool,
    }

    impl fmt::Debug for OnnxEmbedder {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("OnnxEmbedder")
                .field("model", &self.info)
                .finish_non_exhaustive()
        }
    }

    fn failed(e: impl fmt::Display) -> Error {
        Error::Embedding(e.to_string())
    }

    /// ONNX Runtime allows one environment per process, ever: `ort` refuses
    /// a second even after the first is dropped. So every embedder shares
    /// this one, built on first use and kept for the life of the process.
    ///
    /// A host that builds its own ONNX Runtime environment before the first
    /// embedder, for another model, makes this fail; sharing one with the
    /// host is for when such a host exists.
    fn environment() -> Result<&'static ort::environment::Environment, Error> {
        static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
        ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| Error::Embedding(e.clone()))
    }

    impl OnnxEmbedder {
        /// Loads a model from its ONNX bytes and its `tokenizer.json` bytes.
        ///
        /// `threads` caps the threads ONNX Runtime may use for one
        /// embedding; 0 lets it choose (all cores). A game embedding a
        /// query between frames will want few; a bake, all of them.
        pub fn new(
            model: &[u8],
            tokenizer: &[u8],
            spec: ModelSpec,
            threads: usize,
        ) -> Result<Self, Error> {
            let digest =
                Sha256::digest(model)
                    .iter()
                    .fold(String::with_capacity(64), |mut s, b| {
                        let _ = write!(s, "{b:02x}");
                        s
                    });
            // The session first: building the tokenizer frees buffers of a
            // few megabytes, which raises glibc's mmap threshold, and ONNX
            // Runtime's large allocations made after that come from the
            // heap and are not returned when freed. With e5-large the other
            // order held 110 MB more (docs/research/memory/).
            let session = Session::builder(environment()?)
                .map_err(failed)?
                .with_intra_threads(threads)
                .map_err(failed)?
                .commit_from_memory(model)
                .map_err(failed)?;
            let mut tokenizer = Tokens::read(tokenizer)?;
            tokenizer.configure(
                TruncationParams {
                    max_length: spec.max_tokens,
                    ..TruncationParams::default()
                },
                PaddingParams::default(),
            )?;
            let token_type_ids = session
                .inputs()
                .iter()
                .any(|i| i.name() == "token_type_ids");
            Ok(Self {
                session,
                tokenizer,
                info: ModelInfo {
                    id: spec.id,
                    digest,
                    dim: spec.dim,
                    query_prefix: spec.query_prefix,
                    passage_prefix: spec.passage_prefix,
                },
                max_tokens: spec.max_tokens,
                token_type_ids,
            })
        }

        /// The model's window, special tokens and prefix included.
        #[must_use]
        pub fn max_tokens(&self) -> usize {
            self.max_tokens
        }

        /// Tokens in `text` as the model sees it, without special tokens or
        /// prefix: what a chunker budgets against.
        pub fn count_tokens(&self, text: &str) -> Result<usize, Error> {
            Ok(self.tokenizer.encode(text, false)?.len())
        }
    }

    impl Embedder for OnnxEmbedder {
        fn model(&self) -> &ModelInfo {
            &self.info
        }

        fn embed(&mut self, kind: Kind, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let prefix = match kind {
                Kind::Query => &self.info.query_prefix,
                Kind::Passage => &self.info.passage_prefix,
            };
            let prefixed: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
            let encodings = self.tokenizer.encode_batch(prefixed, true)?;
            let (batch, len) = (encodings.len(), encodings[0].len());
            let mut ids = Vec::with_capacity(batch * len);
            let mut mask = Vec::with_capacity(batch * len);
            for e in &encodings {
                ids.extend(e.get_ids().iter().map(|&x| i64::from(x)));
                mask.extend(e.get_attention_mask().iter().map(|&x| i64::from(x)));
            }
            let types = vec![0i64; batch * len];
            let shape = [batch, len];
            let mut inputs = vec![
                (
                    "input_ids",
                    TensorRef::from_array_view((shape, ids.as_slice())).map_err(failed)?,
                ),
                (
                    "attention_mask",
                    TensorRef::from_array_view((shape, mask.as_slice())).map_err(failed)?,
                ),
            ];
            if self.token_type_ids {
                inputs.push((
                    "token_type_ids",
                    TensorRef::from_array_view((shape, types.as_slice())).map_err(failed)?,
                ));
            }
            let outputs = self.session.run(inputs).map_err(failed)?;
            let (out_shape, hidden) = outputs[0].try_extract_tensor::<f32>().map_err(failed)?;
            let dim = self.info.dim as usize;
            // Checked whole, because the pooling below indexes by it.
            let expected = [batch, len, dim].map(|n| i64::try_from(n).unwrap_or(i64::MAX));
            if **out_shape != expected {
                return Err(Error::Embedding(format!(
                    "the model returned shape {out_shape:?}; expected [batch, tokens, {dim}]"
                )));
            }
            let mut vectors = Vec::with_capacity(batch);
            for (b, e) in encodings.iter().enumerate() {
                let mut v = vec![0.0f32; dim];
                let mut n = 0.0f32;
                for (t, &m) in e.get_attention_mask().iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    let row = &hidden[(b * len + t) * dim..][..dim];
                    for (x, h) in v.iter_mut().zip(row) {
                        *x += h;
                    }
                    n += 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if n == 0.0 || norm == 0.0 || !norm.is_finite() {
                    return Err(Error::Embedding(format!(
                        "text {b} embedded to a zero or non-finite vector"
                    )));
                }
                for x in &mut v {
                    *x /= norm;
                }
                vectors.push(v);
            }
            Ok(vectors)
        }
    }
}

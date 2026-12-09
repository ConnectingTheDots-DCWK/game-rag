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
pub use onnx::{Converted, ModelSpec, OnnxEmbedder, convert_to_ort};

#[cfg(feature = "onnx")]
mod onnx {
    use std::fmt::{self, Write};
    use std::io::Read;
    use std::path::Path;
    use std::sync::OnceLock;

    use ort::session::Session;
    use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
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

    fn hex(digest: &[u8]) -> String {
        digest.iter().fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
    }

    /// The SHA-256 of the file at `path`, read in pieces rather than held.
    fn file_digest(path: &Path) -> Result<String, Error> {
        let open = |e: std::io::Error| Error::Embedding(format!("{}: {e}", path.display()));
        let mut hasher = Sha256::new();
        std::io::copy(&mut std::fs::File::open(path).map_err(open)?, &mut hasher).map_err(open)?;
        Ok(hex(&hasher.finalize()))
    }

    /// ONNX Runtime's own format names itself at bytes 4 to 8.
    fn is_ort_format(head: &[u8]) -> bool {
        head.get(4..8) == Some(b"ORTM")
    }

    /// What [`convert_to_ort`] records about the model it writes, to be kept
    /// beside it and given to [`OnnxEmbedder::from_ort`].
    ///
    /// A conversion is not byte-for-byte repeatable: converting one model
    /// twice can give different bytes, with the same vectors. So an
    /// ORT-format model is known by the ONNX model it came from, whose
    /// digest packs record, and checked against its own.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct Converted {
        /// SHA-256 of the ONNX model it was converted from, in hex.
        pub source: String,
        /// SHA-256 of the ORT-format model, in hex.
        pub digest: String,
    }

    impl Converted {
        /// Reads the record from the JSON [`Converted::to_json`] writes.
        pub fn parse(json: &[u8]) -> Result<Self, Error> {
            serde_json::from_slice(json).map_err(failed)
        }

        /// The record as JSON, to keep beside the model.
        #[must_use]
        pub fn to_json(&self) -> String {
            serde_json::to_string_pretty(self).expect("two strings serialise")
        }
    }

    /// Converts the ONNX model at `onnx` to ONNX Runtime's own format at
    /// `out`, for [`OnnxEmbedder::from_ort`], and returns what to keep
    /// beside it.
    ///
    /// Converted once, at optimisation level 2 (extended): level 1 changes
    /// the vectors, and level 3's layout changes may suit only the machine
    /// that converts, while level 2's vectors are bit-identical to those of
    /// the ONNX model itself (`docs/research/model-loading/`). An
    /// ORT-format model is refused as input: converting a conversion
    /// optimises twice. An ONNX Runtime upgrade may need models converted
    /// again from their ONNX source.
    pub fn convert_to_ort(onnx: &Path, out: &Path) -> Result<Converted, Error> {
        let mut head = [0u8; 8];
        let n = std::fs::File::open(onnx)
            .and_then(|mut f| f.read(&mut head))
            .map_err(|e| Error::Embedding(format!("{}: {e}", onnx.display())))?;
        if is_ort_format(&head[..n]) {
            return Err(Error::Embedding(format!(
                "{} is already in ORT format: convert the ONNX model it came from",
                onnx.display()
            )));
        }
        Session::builder(environment()?)
            .map_err(failed)?
            .with_optimization_level(GraphOptimizationLevel::Level2)
            .map_err(failed)?
            .with_config_entry("session.save_model_format", "ORT")
            .map_err(failed)?
            .with_optimized_model_path(out)
            .map_err(failed)?
            .commit_from_file(onnx)
            .map_err(failed)?;
        Ok(Converted {
            source: file_digest(onnx)?,
            digest: file_digest(out)?,
        })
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
        /// ONNX Runtime copies the model, so the caller's bytes can go once
        /// this returns; until then the process holds both
        /// ([`OnnxEmbedder::from_file`] does not).
        ///
        /// `threads` caps the threads ONNX Runtime may use for one
        /// embedding; 0 lets it choose (all cores). A game embedding a
        /// query between frames will want one or two: measured on e5-small,
        /// two take 3.6 ms a question against one's 4.5, four or eight
        /// barely less (3.3), and none helps when the game keeps every core
        /// busy. A bake wants all of them.
        pub fn new(
            model: &[u8],
            tokenizer: &[u8],
            spec: ModelSpec,
            threads: usize,
        ) -> Result<Self, Error> {
            let digest = hex(&Sha256::digest(model));
            Self::build(tokenizer, spec, threads, digest, |mut b| {
                b.commit_from_memory(model)
            })
        }

        /// Loads the ONNX model at `path`, which ONNX Runtime reads itself:
        /// the same embedder as [`OnnxEmbedder::new`], without the caller's
        /// copy of the model beside ONNX Runtime's while it loads (113 MB
        /// less at the peak with e5-small, 535 MB with e5-large).
        pub fn from_file(
            path: &Path,
            tokenizer: &[u8],
            spec: ModelSpec,
            threads: usize,
        ) -> Result<Self, Error> {
            let digest = file_digest(path)?;
            Self::build(tokenizer, spec, threads, digest, |mut b| {
                b.commit_from_file(path)
            })
        }

        /// Loads an ORT-format model (from [`convert_to_ort`]) that ONNX
        /// Runtime reads in place: its weights are never copied, so from a
        /// memory-mapped file they are pages the system can drop and read
        /// again, and a query brings back only the few it reads. With
        /// e5-small the process's own memory falls from 155 MB to 47 MB,
        /// with the same vectors and latency (`docs/research/model-loading/`).
        ///
        /// The session reads `model` for as long as the embedder lives,
        /// hence `'static`: a game maps the file once and keeps the mapping
        /// (leaking it is fine), or includes the bytes in its binary.
        /// `converted` is the record written with it; the embedder reports
        /// the ONNX source's digest, which packs check, once `model` is
        /// shown to be the conversion it describes.
        pub fn from_ort(
            model: &'static [u8],
            converted: &Converted,
            tokenizer: &[u8],
            spec: ModelSpec,
            threads: usize,
        ) -> Result<Self, Error> {
            if hex(&Sha256::digest(model)) != converted.digest {
                return Err(Error::Embedding(format!(
                    "the ORT-format model is not the one converted from {}",
                    converted.source
                )));
            }
            Self::build(tokenizer, spec, threads, converted.source.clone(), |b| {
                b.with_config_entry("session.use_ort_model_bytes_directly", "1")?
                    .with_config_entry("session.use_ort_model_bytes_for_initializers", "1")?
                    .commit_from_memory(model)
            })
        }

        fn build(
            tokenizer: &[u8],
            spec: ModelSpec,
            threads: usize,
            digest: String,
            commit: impl FnOnce(SessionBuilder) -> ort::Result<Session>,
        ) -> Result<Self, Error> {
            // The session first: building the tokenizer frees buffers of a
            // few megabytes, which raises glibc's mmap threshold, and ONNX
            // Runtime's large allocations made after that come from the
            // heap and are not returned when freed. With e5-large the other
            // order held 110 MB more (docs/research/memory/).
            let builder = Session::builder(environment()?)
                .map_err(failed)?
                .with_intra_threads(threads)
                .map_err(failed)?
                // ONNX Runtime's pool spins about 20 ms on every thread
                // after each run, waiting for more: a question a game asks
                // at 4 threads did 7 ms of work and burnt 77 ms of CPU, taken
                // from the game's own threads. Off, a question is 0.4-1.2 ms
                // slower, and a bake no slower
                // (docs/research/embedding-threads/).
                .with_intra_op_spinning(false)
                .map_err(failed)?;
            let session = commit(builder).map_err(failed)?;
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

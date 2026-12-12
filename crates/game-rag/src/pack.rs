//! The pack: what the bake step writes and the runtime opens.
//!
//! A pack is read from bytes the host owns (ADR
//! *a-pack-is-read-from-bytes-the-host-owns*): opening one parses its
//! header and document table, checks every document's body lies inside the
//! bytes, and keeps them. A document's body is decoded only when it is
//! loaded, and its f32 vectors are never decoded wholesale — the search
//! re-scores its few best candidates by reading them in place.
//!
//! # Format, version 2
//!
//! Little-endian throughout; strings are a `u32` byte length then UTF-8.
//!
//! ```text
//! magic           8 bytes   "GRAGPACK"
//! version         u32       FORMAT_VERSION
//! model           str id, str digest, u32 dim, str query_prefix, str passage_prefix
//! locale          str
//! documents       u32 count, then per document:
//!     id          16 bytes  UUID
//!     title       str
//!     importance  f32
//!     story_time  u8 present, i64 value
//!     begins      i64       the earliest `from` of its chunks
//!     links       u32 count, 16 bytes each
//!     aliases     u32 count, str each
//!     body        u64 offset from the start of the pack, u64 length
//! bodies, each:
//!     chunks      u32 n
//!     summary     f32 × dim       normalised mean of the chunk vectors
//!     texts       n × str
//!     valid       n × (i64 from, i64 to)
//!     scales      f32 × n
//!     codes       i8 × n·dim      per-vector symmetric quantisation
//!     vectors     f32 × n·dim     unit length, for re-scoring
//! ```
//!
//! An open end of an interval is written as `i64::MIN` (`from`) or
//! `i64::MAX` (`to`).
//!
//! Until the first published release the format may change without its
//! version moving; from then on, every change moves it.

use std::collections::HashSet;
use std::sync::Arc;

use crate::codec::{Reader, Writer, len_u32};
use crate::kernels::{dot_f32, quantise};
use crate::{DocId, Error};

const MAGIC: &[u8; 8] = b"GRAGPACK";

/// The pack format this build writes and reads.
pub const FORMAT_VERSION: u32 = 2;

/// The embedding model a pack's vectors came from. Two packs can be open
/// together only if their models are equal: vectors from different models
/// are not comparable, and mixing them fails silently as bad retrieval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// A name for people, e.g. `intfloat/multilingual-e5-small`.
    pub id: String,
    /// A digest of the model file, so two builds of one name are told apart.
    pub digest: String,
    /// The vectors' dimension.
    pub dim: u32,
    /// Prepended to a query before embedding (e5's `"query: "`).
    pub query_prefix: String,
    /// Prepended to a chunk before embedding (e5's `"passage: "`).
    pub passage_prefix: String,
}

impl ModelInfo {
    pub(crate) fn label(&self) -> String {
        format!("{} ({})", self.id, self.digest)
    }
}

/// What the runtime knows about a document without loading it.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentMeta {
    /// Its id, the only thing scopes are told about.
    pub id: DocId,
    /// A title, for formatting and for people reading explanations.
    pub title: String,
    /// The author's weight for it; 0 is neutral.
    pub importance: f32,
    /// Where it sits in story time, if the author placed it.
    pub story_time: Option<i64>,
    /// Documents it links to, for expanding a strong hit.
    pub links: Vec<DocId>,
    /// The other names it goes by, in any language (ADR
    /// *labels-are-the-hosts-and-aliases-are-baked*): the title is one of
    /// its names too, so it is not repeated here.
    pub aliases: Vec<String>,
}

/// When a chunk is true in the world, in the story's own units (ADR
/// *what-has-not-happened-is-not-retrieved*): from `from`, until `to`
/// exclusive. A missing end is open: always has been, or still is. The
/// default is valid at every time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Valid {
    /// When it begins to hold; `None` if it always has.
    pub from: Option<i64>,
    /// When it stops holding, exclusive; `None` if it still does.
    pub to: Option<i64>,
}

impl Valid {
    /// As the pack stores it: open ends as the extremes, so the filter
    /// compares integers without branching on `None`.
    pub(crate) fn encode(self) -> (i64, i64) {
        (self.from.unwrap_or(i64::MIN), self.to.unwrap_or(i64::MAX))
    }

    pub(crate) fn decode((from, to): (i64, i64)) -> Self {
        Self {
            from: (from != i64::MIN).then_some(from),
            to: (to != i64::MAX).then_some(to),
        }
    }
}

/// One chunk handed to [`PackWriter`]: its text, its embedding, and when it
/// is true.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkInput {
    /// The text a prompt would carry.
    pub text: String,
    /// Its embedding, `dim` long. Normalised by the writer.
    pub vector: Vec<f32>,
    /// When it is true in the world.
    pub valid: Valid,
}

/// Writes a pack. The bake step's last stage; also what tests build packs
/// with.
#[derive(Debug)]
pub struct PackWriter {
    model: ModelInfo,
    locale: String,
    docs: Vec<(DocumentMeta, Vec<ChunkInput>)>,
    seen: HashSet<DocId>,
}

impl PackWriter {
    /// A pack for vectors from `model`, holding documents in `locale`.
    #[must_use]
    pub fn new(model: ModelInfo, locale: impl Into<String>) -> Self {
        Self {
            model,
            locale: locale.into(),
            docs: Vec::new(),
            seen: HashSet::new(),
        }
    }

    /// Adds a document. Refuses an empty one, a duplicate id, a vector of
    /// the wrong length, a vector that is not finite or is zero, and an
    /// interval that does not begin before it ends.
    pub fn add(&mut self, meta: DocumentMeta, mut chunks: Vec<ChunkInput>) -> Result<(), Error> {
        if chunks.is_empty() {
            return Err(Error::EmptyDocument(meta.id));
        }
        if self.seen.contains(&meta.id) {
            return Err(Error::DuplicateDocument(meta.id));
        }
        let dim = self.model.dim as usize;
        for c in &mut chunks {
            if c.vector.len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    found: c.vector.len(),
                });
            }
            if !normalise(&mut c.vector) {
                return Err(Error::InvalidVector(meta.id));
            }
            let (from, to) = c.valid.encode();
            if from >= to {
                return Err(Error::InvalidInterval(meta.id));
            }
        }
        self.seen.insert(meta.id);
        self.docs.push((meta, chunks));
        Ok(())
    }

    /// The pack's bytes.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let dim = self.model.dim as usize;
        let mut bodies: Vec<Vec<u8>> = Vec::with_capacity(self.docs.len());
        for (_, chunks) in &self.docs {
            let mut w = Writer::default();
            w.u32(len_u32(chunks.len()));
            let mut summary = vec![0f32; dim];
            for c in chunks {
                for (s, v) in summary.iter_mut().zip(&c.vector) {
                    *s += v;
                }
            }
            normalise(&mut summary);
            w.f32s(&summary);
            for c in chunks {
                w.str(&c.text);
            }
            for c in chunks {
                let (from, to) = c.valid.encode();
                w.i64(from);
                w.i64(to);
            }
            let quantised: Vec<(Vec<i8>, f32)> =
                chunks.iter().map(|c| quantise(&c.vector)).collect();
            for (_, scale) in &quantised {
                w.f32(*scale);
            }
            for (codes, _) in &quantised {
                w.i8s(codes);
            }
            for c in chunks {
                w.f32s(&c.vector);
            }
            bodies.push(w.buf);
        }

        let mut head = Writer::default();
        head.bytes(MAGIC);
        head.u32(FORMAT_VERSION);
        head.str(&self.model.id);
        head.str(&self.model.digest);
        head.u32(self.model.dim);
        head.str(&self.model.query_prefix);
        head.str(&self.model.passage_prefix);
        head.str(&self.locale);
        head.u32(len_u32(self.docs.len()));
        // The table's size does not depend on the offsets in it, so measure
        // it with placeholder offsets, then write it for real.
        let table = |offsets: &[u64]| {
            let mut t = Writer::default();
            for ((meta, chunks), (&off, body)) in self.docs.iter().zip(offsets.iter().zip(&bodies))
            {
                t.bytes(meta.id.as_bytes());
                t.str(&meta.title);
                t.f32(meta.importance);
                t.u8(u8::from(meta.story_time.is_some()));
                t.i64(meta.story_time.unwrap_or(0));
                t.i64(begins(chunks));
                t.u32(len_u32(meta.links.len()));
                for l in &meta.links {
                    t.bytes(l.as_bytes());
                }
                t.u32(len_u32(meta.aliases.len()));
                for a in &meta.aliases {
                    t.str(a);
                }
                t.u64(off);
                t.u64(body.len() as u64);
            }
            t.buf
        };
        let table_len = table(&vec![0; self.docs.len()]).len();
        let mut offset = (head.buf.len() + table_len) as u64;
        let offsets: Vec<u64> = bodies
            .iter()
            .map(|b| {
                let at = offset;
                offset += b.len() as u64;
                at
            })
            .collect();
        let mut out = head.buf;
        out.extend(table(&offsets));
        for b in bodies {
            out.extend(b);
        }
        out
    }
}

/// A document's earliest start: it has begun once any chunk has, so an
/// unreached search can leave out one that has not without loading it.
fn begins(chunks: &[ChunkInput]) -> i64 {
    chunks
        .iter()
        .map(|c| c.valid.encode().0)
        .min()
        .expect("a document has a chunk: `add` refuses an empty one")
}

/// Normalises in place; `false` if `v` is not finite or is zero.
fn normalise(v: &mut [f32]) -> bool {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return false;
    }
    for x in v.iter_mut() {
        *x /= norm;
    }
    true
}

#[derive(Debug, Clone)]
pub(crate) struct DocEntry {
    pub(crate) meta: DocumentMeta,
    /// The earliest `from` of its chunks, `i64::MIN` if one is open.
    pub(crate) begins: i64,
    body: std::ops::Range<usize>,
}

/// The bytes a pack is read from, kept as the host handed them: a `Vec` is
/// moved in, a mapped file stays mapped. An `Arc<[u8]>` here copied every
/// pack on opening, so a 169 MB pack was briefly held twice, and left a
/// host no way to map one.
#[derive(Clone)]
struct Bytes(Arc<dyn AsRef<[u8]> + Send + Sync>);

impl Bytes {
    fn get(&self) -> &[u8] {
        (*self.0).as_ref()
    }
}

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.get().len())
    }
}

/// An open pack: its header and table, and the bytes its bodies are read
/// from.
#[derive(Debug, Clone)]
pub struct Pack {
    bytes: Bytes,
    model: ModelInfo,
    locale: String,
    pub(crate) docs: Vec<DocEntry>,
}

/// A document's chunk texts, read in place from its pack's bytes. The pool
/// keeps where each text is, not a copy of it: the copy was the largest
/// part of what a chunk cost (745 of 1,868 bytes over SCP's 63k chunks).
#[derive(Debug, Clone)]
pub(crate) struct Texts {
    bytes: Bytes,
    at: Vec<std::ops::Range<usize>>,
}

impl Texts {
    pub(crate) fn len(&self) -> usize {
        self.at.len()
    }

    /// Chunk `k`'s text. It was checked as UTF-8 when its document was
    /// loaded; were the host's bytes to change since, which `from_bytes`
    /// forbids, it would be empty rather than a panic.
    pub(crate) fn get(&self, k: usize) -> &str {
        std::str::from_utf8(&self.bytes.get()[self.at[k].clone()]).unwrap_or_default()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len()).map(|k| self.get(k))
    }

    /// Texts over bytes of their own, for tests that build a body by hand.
    #[cfg(test)]
    pub(crate) fn of(texts: &[impl AsRef<str>]) -> Self {
        let mut bytes = Vec::new();
        let mut at = Vec::new();
        for t in texts.iter().map(AsRef::as_ref) {
            at.push(bytes.len()..bytes.len() + t.len());
            bytes.extend_from_slice(t.as_bytes());
        }
        Self {
            bytes: Bytes(Arc::new(bytes)),
            at,
        }
    }
}

/// A document's body as loaded into the pool.
#[derive(Debug)]
pub(crate) struct Body {
    pub(crate) texts: Texts,
    /// Each chunk's interval, encoded.
    pub(crate) valid: Vec<(i64, i64)>,
    pub(crate) scales: Vec<f32>,
    pub(crate) codes: Vec<i8>,
    /// Where the f32 vectors start in the pack's bytes.
    pub(crate) vectors_at: usize,
}

impl Pack {
    /// Parses a pack's header and table and checks every body is inside the
    /// bytes. Bodies are decoded when loaded.
    ///
    /// The pack keeps `bytes` as they are, without copying them: a `Vec`
    /// read from a file, a `&'static [u8]`, an `Arc<[u8]>` shared with
    /// something else, or a memory-mapped file (`memmap2::Mmap`), which
    /// costs only the pages a search reads. Whatever it is must give the
    /// same bytes every time it is read; for a mapping, nothing may write
    /// the file while it is mapped.
    pub fn from_bytes(bytes: impl AsRef<[u8]> + Send + Sync + 'static) -> Result<Self, Error> {
        let bytes = Bytes(Arc::new(bytes));
        let mut r = Reader::new(bytes.get());
        if r.take(8).map_err(|_| Error::BadMagic)? != MAGIC {
            return Err(Error::BadMagic);
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(Error::UnsupportedVersion {
                found: version,
                supported: FORMAT_VERSION,
            });
        }
        let model = ModelInfo {
            id: r.str()?.to_owned(),
            digest: r.str()?.to_owned(),
            dim: r.u32()?,
            query_prefix: r.str()?.to_owned(),
            passage_prefix: r.str()?.to_owned(),
        };
        if model.dim == 0 {
            return Err(Error::Corrupt("the model's dimension is zero"));
        }
        let locale = r.str()?.to_owned();
        let count = r.len()?;
        let mut docs = Vec::with_capacity(count.min(bytes.get().len()));
        let mut seen = HashSet::new();
        for _ in 0..count {
            let id = uuid(&mut r)?;
            if !seen.insert(id) {
                return Err(Error::DuplicateDocument(id));
            }
            let title = r.str()?.to_owned();
            let importance = r.f32()?;
            let has_time = r.u8()? != 0;
            let time = r.i64()?;
            let begins = r.i64()?;
            let n_links = r.len()?;
            let links = (0..n_links)
                .map(|_| uuid(&mut r))
                .collect::<Result<_, _>>()?;
            let n_aliases = r.len()?;
            let aliases = (0..n_aliases)
                .map(|_| r.str().map(str::to_owned))
                .collect::<Result<_, _>>()?;
            let at = usize::try_from(r.u64()?).map_err(|_| Error::Truncated)?;
            let len = usize::try_from(r.u64()?).map_err(|_| Error::Truncated)?;
            let end = at.checked_add(len).ok_or(Error::Truncated)?;
            if end > bytes.get().len() {
                return Err(Error::Truncated);
            }
            // Every body starts with its chunk count and summary vector,
            // which the unreached-document search reads in place without
            // loading the document: so they are checked here, at open.
            if end - at < 4 + model.dim as usize * 4 {
                return Err(Error::Truncated);
            }
            docs.push(DocEntry {
                meta: DocumentMeta {
                    id,
                    title,
                    importance,
                    story_time: has_time.then_some(time),
                    links,
                    aliases,
                },
                begins,
                body: at..end,
            });
        }
        Ok(Self {
            bytes,
            model,
            locale,
            docs,
        })
    }

    /// The embedding model its vectors came from.
    #[must_use]
    pub fn model(&self) -> &ModelInfo {
        &self.model
    }

    /// The locale its documents are written in.
    #[must_use]
    pub fn locale(&self) -> &str {
        &self.locale
    }

    /// Every document it holds, without loading any.
    pub fn documents(&self) -> impl Iterator<Item = &DocumentMeta> {
        self.docs.iter().map(|d| &d.meta)
    }

    pub(crate) fn model_label(&self) -> String {
        self.model.label()
    }

    pub(crate) fn body(&self, doc: usize) -> Result<Body, Error> {
        let range = self.docs[doc].body.clone();
        let dim = self.model.dim as usize;
        let mut r = Reader::at(&self.bytes.get()[..range.end], range.start);
        let n = r.len()?;
        if n == 0 {
            return Err(Error::EmptyDocument(self.docs[doc].meta.id));
        }
        // The summary is read in place by `summary_dot`, never copied.
        r.take(dim * 4)?;
        let at = (0..n)
            .map(|_| {
                let text = r.str()?;
                Ok(r.pos() - text.len()..r.pos())
            })
            .collect::<Result<_, Error>>()?;
        let texts = Texts {
            bytes: self.bytes.clone(),
            at,
        };
        let valid = (0..n)
            .map(|_| Ok((r.i64()?, r.i64()?)))
            .collect::<Result<Vec<_>, Error>>()?;
        if valid.iter().any(|(from, to)| from >= to) {
            return Err(Error::Corrupt("an interval does not begin before it ends"));
        }
        let scales = r.f32s(n)?;
        let codes = r.i8s(n.checked_mul(dim).ok_or(Error::Truncated)?)?;
        let vectors_at = r.pos();
        r.take(n.checked_mul(dim * 4).ok_or(Error::Truncated)?)?;
        if r.pos() != range.end {
            return Err(Error::Corrupt("a document body has trailing bytes"));
        }
        Ok(Body {
            texts,
            valid,
            scales,
            codes,
            vectors_at,
        })
    }

    /// The dot product of `query` with the f32 vector of `chunk` in the body
    /// whose vectors start at `vectors_at`, read in place.
    /// A document's summary vector, decoded.
    pub(crate) fn summary(&self, doc: usize) -> Vec<f32> {
        let at = self.docs[doc].body.start + 4;
        let dim = self.model.dim as usize;
        self.bytes.get()[at..at + dim * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// Cosine of a document's summary with a unit-length `query`, read in
    /// place: what the scope knows about a document it has not loaded.
    pub(crate) fn summary_dot(&self, doc: usize, query: &[f32]) -> f32 {
        self.dot(self.docs[doc].body.start + 4, 0, query)
    }

    pub(crate) fn dot(&self, vectors_at: usize, chunk: usize, query: &[f32]) -> f32 {
        let dim = query.len();
        let start = vectors_at + chunk * dim * 4;
        let bytes = &self.bytes.get()[start..start + dim * 4];
        let mut v = [0f32; 64];
        let mut total = 0.0;
        // Decode a block at a time on the stack: no allocation per
        // candidate, and the block's dot product still vectorises.
        for (qs, bs) in query.chunks(64).zip(bytes.chunks(256)) {
            let block = &mut v[..qs.len()];
            for (x, b) in block.iter_mut().zip(bs.as_chunks::<4>().0) {
                *x = f32::from_le_bytes(*b);
            }
            total += dot_f32(block, qs);
        }
        total
    }
}

fn uuid(r: &mut Reader<'_>) -> Result<DocId, Error> {
    Ok(DocId::from_bytes(r.take(16)?.try_into().expect("took 16")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pack_reads_the_bytes_it_was_given_without_copying_them() {
        let model = ModelInfo {
            id: "m".into(),
            digest: "d".into(),
            dim: 2,
            query_prefix: String::new(),
            passage_prefix: String::new(),
        };
        let bytes = PackWriter::new(model, "en-US").finish();
        let at = bytes.as_ptr();
        let pack = Pack::from_bytes(bytes).unwrap();
        assert_eq!(pack.bytes.get().as_ptr(), at);
    }
}

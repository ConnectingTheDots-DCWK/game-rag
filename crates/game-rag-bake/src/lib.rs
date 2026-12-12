//! Bakes a game's documents into a game-rag pack, before the game ships
//! (ADR *content-is-baked-before-the-game-ships*).
//!
//! A [`Manifest`] lists the documents of one locale: their ids, titles,
//! Markdown, importance, story time, links, and when they and their
//! sections are true. [`bake`] turns each into a
//! `DoclingDocument`, cuts it with docling's `HybridChunker` so no chunk
//! overflows the model's window, embeds the chunks with their heading path
//! as context, and writes the pack.
//!
//! The model is a [`Model`]: in a real bake, [`OnnxModel`], the same
//! [`OnnxEmbedder`] the game embeds its queries with at runtime.
//!
//! [`check`] finds what would stop a bake, and what would bake but is
//! likely a mistake, without a model: an exporter or an editor can run it
//! as an author writes. A bake runs the same checks and refuses on the
//! first error. `docs/reference/manifest.md` lists every field and every
//! diagnostic.

use std::path::{Path, PathBuf};

use docling::chunker::{ChunkTokenizer, DocChunk, HybridChunker, contextualize};
use docling::{DocumentConverter, InputFormat, SourceDocument};
use game_rag::{
    ChunkInput, Converted, DocId, DocumentMeta, Embedder, Kind, ModelSpec, OnnxEmbedder,
    PackWriter, Valid, convert_to_ort,
};
use serde::{Deserialize, Serialize};

/// The documents of one pack.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The language they are written in, as a BCP 47 tag (`en-US`).
    pub locale: String,
    /// The documents.
    pub documents: Vec<Document>,
}

/// One document of a manifest.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    /// Its id: the same in every locale's pack, since it names the
    /// document, not the text.
    pub id: DocId,
    /// A name for people and tools, e.g. the file it came from. Not baked.
    #[serde(default)]
    pub key: Option<String>,
    /// Its title, in the manifest's locale.
    pub title: String,
    /// Its Markdown: a path relative to the manifest, or the text itself.
    #[serde(flatten)]
    pub source: Source,
    /// How much it matters, for scoring; 0 is neutral.
    #[serde(default)]
    pub importance: f32,
    /// When in the story it is set, in the game's own units.
    #[serde(default)]
    pub story_time: Option<i64>,
    /// Documents it refers to.
    #[serde(default)]
    pub links: Vec<DocId>,
    /// The other names it goes by, in any language (ADR
    /// *labels-are-the-hosts-and-aliases-are-baked*).
    #[serde(default)]
    pub aliases: Vec<String>,
    /// When it is true in the world; valid at every time if absent (ADR
    /// *what-has-not-happened-is-not-retrieved*).
    #[serde(default)]
    pub valid: Interval,
    /// Sections true at other times than the document.
    #[serde(default)]
    pub periods: Vec<Period>,
}

/// From when, and until when, exclusive, in the story's own units. A
/// missing end is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    /// When it begins to hold; absent if it always has.
    #[serde(default)]
    pub from: Option<i64>,
    /// When it stops holding; absent if it still does.
    #[serde(default)]
    pub to: Option<i64>,
}

impl From<Interval> for Valid {
    fn from(i: Interval) -> Self {
        Self {
            from: i.from,
            to: i.to,
        }
    }
}

/// A section's own interval. It covers the section and every section
/// nested in it, unless a deeper period names one of those.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Period {
    /// The section's heading path as docling reads the document: from its
    /// title down, each heading's text in the manifest's language.
    pub heading: Vec<String>,
    /// When the section is true.
    pub valid: Interval,
}

/// Where a document's Markdown is.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A file, relative to the manifest.
    Path(PathBuf),
    /// The Markdown itself.
    Text(String),
}

/// How serious a [`Diagnostic`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The manifest does not bake.
    Error,
    /// It bakes, but probably not as its author meant.
    Warning,
}

/// One problem with a manifest, as [`check`] reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    /// How serious it is.
    pub severity: Severity,
    /// What kind of problem, stable across versions, for a tool to act on:
    /// `docs/reference/manifest.md` lists them.
    pub code: &'static str,
    /// The document it is about, if one.
    pub document: Option<DocId>,
    /// What is wrong, for a person.
    pub message: String,
}

impl Diagnostic {
    fn error(code: &'static str, document: Option<DocId>, message: String) -> Self {
        Self {
            severity: Severity::Error,
            code,
            document,
            message,
        }
    }

    fn warning(code: &'static str, document: Option<DocId>, message: String) -> Self {
        Self {
            severity: Severity::Warning,
            ..Self::error(code, document, message)
        }
    }

    /// Whether it stops a bake.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let severity = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        write!(f, "{severity}[{}]", self.code)?;
        if let Some(id) = self.document {
            write!(f, " document {id}")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// What a bake can fail on, naming the document when there is one.
#[derive(Debug)]
#[non_exhaustive]
pub enum BakeError {
    /// A file could not be read.
    Io(PathBuf, std::io::Error),
    /// A manifest or model description is not valid JSON of its shape.
    Json(PathBuf, serde_json::Error),
    /// The manifest has a problem [`check`] reports as an error: the first
    /// one found.
    Invalid(Diagnostic),
    /// The runtime refused what was baked, or the model failed.
    Rag(game_rag::Error),
}

impl std::fmt::Display for BakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(p, e) => write!(f, "cannot read {}: {e}", p.display()),
            Self::Json(p, e) => write!(f, "{} is not valid: {e}", p.display()),
            Self::Invalid(d) => d.fmt(f),
            Self::Rag(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for BakeError {}

impl From<game_rag::Error> for BakeError {
    fn from(e: game_rag::Error) -> Self {
        Self::Rag(e)
    }
}

/// An embedding model as the bake needs it: an [`Embedder`] that can also
/// count tokens, so chunks are cut to fit its window.
pub trait Model: Embedder {
    /// Tokens in `text`, without special tokens or prefix.
    fn count_tokens(&self, text: &str) -> usize;
    /// The model's window, special tokens and prefix included.
    fn max_tokens(&self) -> usize;
}

/// [`OnnxEmbedder`] as a bake [`Model`].
pub type OnnxModel = OnnxEmbedder;

impl Model for OnnxEmbedder {
    fn count_tokens(&self, text: &str) -> usize {
        // A text the tokenizer cannot encode cannot be embedded either; the
        // embed step reports it. Counting it as too long only splits it.
        Self::count_tokens(self, text).unwrap_or(usize::MAX)
    }
    fn max_tokens(&self) -> usize {
        Self::max_tokens(self)
    }
}

/// A model directory as `tool/fetch_model.sh` writes it: `model.onnx`,
/// `tokenizer.json`, and `model.json` ([`read_spec`]). ONNX Runtime reads
/// `model.onnx` itself, so its bytes are not held twice.
pub fn load_model(dir: &Path, threads: usize) -> Result<OnnxModel, BakeError> {
    let spec = read_spec(dir)?;
    let tokenizer = dir.join("tokenizer.json");
    let tokenizer = std::fs::read(&tokenizer).map_err(|e| BakeError::Io(tokenizer, e))?;
    let model = dir.join("model.onnx");
    // ONNX Runtime's own error for a missing file names no path.
    std::fs::metadata(&model).map_err(|e| BakeError::Io(model.clone(), e))?;
    Ok(OnnxEmbedder::from_file(&model, &tokenizer, spec, threads)?)
}

/// A model directory's `model.json`: the [`ModelSpec`] fields, which say
/// what the model's files do not (its name, prefixes and window).
pub fn read_spec(dir: &Path) -> Result<ModelSpec, BakeError> {
    #[derive(Deserialize)]
    struct Spec {
        id: String,
        dim: u32,
        max_tokens: usize,
        query_prefix: String,
        passage_prefix: String,
    }
    let path = dir.join("model.json");
    let bytes = std::fs::read(&path).map_err(|e| BakeError::Io(path.clone(), e))?;
    let spec: Spec = serde_json::from_slice(&bytes).map_err(|e| BakeError::Json(path, e))?;
    Ok(ModelSpec {
        id: spec.id,
        dim: spec.dim,
        max_tokens: spec.max_tokens,
        query_prefix: spec.query_prefix,
        passage_prefix: spec.passage_prefix,
    })
}

/// Converts a model directory's `model.onnx` to `model.ort`, for a game to
/// load in place with [`OnnxEmbedder::from_ort`], and records where it
/// came from in `model.ort.json` ([`Converted`]). A game ships
/// `model.ort`, `model.ort.json`, `tokenizer.json` and `model.json`.
///
/// Converted once: if `model.ort.json` already records a conversion of
/// this `model.onnx`, and `model.ort` is still that conversion, it is
/// returned as it is. A conversion is not repeatable byte for byte, so
/// converting again would give the game a new file for the same model.
pub fn convert_model(dir: &Path) -> Result<Converted, BakeError> {
    let (onnx, ort, record) = (
        dir.join("model.onnx"),
        dir.join("model.ort"),
        dir.join("model.ort.json"),
    );
    std::fs::metadata(&onnx).map_err(|e| BakeError::Io(onnx.clone(), e))?;
    if let Ok(json) = std::fs::read(&record)
        && let Ok(done) = Converted::parse(&json)
        && done.source == digest(&onnx)?
        && ort.exists()
        && done.digest == digest(&ort)?
    {
        return Ok(done);
    }
    let converted = convert_to_ort(&onnx, &ort)?;
    std::fs::write(&record, converted.to_json() + "\n").map_err(|e| BakeError::Io(record, e))?;
    Ok(converted)
}

/// The SHA-256 of a file, in hex.
fn digest(path: &Path) -> Result<String, BakeError> {
    use std::fmt::Write;

    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    std::io::copy(
        &mut std::fs::File::open(path).map_err(|e| BakeError::Io(path.to_owned(), e))?,
        &mut hasher,
    )
    .map_err(|e| BakeError::Io(path.to_owned(), e))?;
    Ok(hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        }))
}

/// Reads a manifest from a file.
pub fn read_manifest(path: &Path) -> Result<Manifest, BakeError> {
    let bytes = std::fs::read(path).map_err(|e| BakeError::Io(path.to_owned(), e))?;
    serde_json::from_slice(&bytes).map_err(|e| BakeError::Json(path.to_owned(), e))
}

/// How a bake cuts and embeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The most tokens a chunk may have, heading context included. Smaller
    /// chunks retrieve more precisely and cost less prompt; larger ones
    /// carry more context. Capped by the model's window.
    pub chunk_tokens: usize,
    /// Chunks of one document embedded per model call. 1 by default: a
    /// dynamically quantised model (the int8 default) scales activations
    /// over the whole batch, so a chunk embedded beside others gets a
    /// slightly different vector (cosine about 0.996) than alone, the way
    /// queries are embedded, and editing one chunk would move its
    /// neighbours. Alone, a chunk's vector depends on its text only; on the
    /// suites it costs no accuracy and, at a few hundred documents, seconds.
    /// An f32 model is batch-independent and may batch for speed.
    pub batch: usize,
}

impl Default for Options {
    /// 256 tokens: docling's default for small sentence-embedding models,
    /// and half of e5's window; one chunk per model call.
    fn default() -> Self {
        Self {
            chunk_tokens: 256,
            batch: 1,
        }
    }
}

/// What a bake produced, for the caller to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Baked {
    /// The pack.
    pub pack: Vec<u8>,
    /// Documents baked.
    pub documents: usize,
    /// Chunks baked.
    pub chunks: usize,
}

struct Budget<'m, M: Model> {
    model: &'m M,
    max: usize,
}

impl<M: Model> ChunkTokenizer for Budget<'_, M> {
    fn count_tokens(&self, text: &str) -> usize {
        self.model.count_tokens(text)
    }
    fn max_tokens(&self) -> usize {
        self.max
    }
}

/// A chunk's heading path, from the document's title down.
fn path(c: &DocChunk) -> &[String] {
    c.headings.as_deref().unwrap_or_default()
}

/// The interval of a chunk under `headings`: the deepest period whose
/// path it falls in, else the document's.
fn interval(doc: &Document, headings: &[String]) -> Valid {
    doc.periods
        .iter()
        .filter(|p| headings.starts_with(&p.heading))
        .max_by_key(|p| p.heading.len())
        .map_or(doc.valid, |p| p.valid)
        .into()
}

/// The problems a manifest has as a whole, before any document is read:
/// its locale, ids, titles, intervals, links and names.
fn manifest_problems(manifest: &Manifest) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    if manifest.locale.trim().is_empty() {
        out.push(Diagnostic::error(
            "locale",
            None,
            "the manifest has no locale".into(),
        ));
    }
    let ids: std::collections::HashSet<DocId> = manifest.documents.iter().map(|d| d.id).collect();
    let mut seen = std::collections::HashSet::new();
    for doc in &manifest.documents {
        let id = Some(doc.id);
        if !seen.insert(doc.id) {
            out.push(Diagnostic::error(
                "duplicate-id",
                id,
                "another document has the same id".into(),
            ));
        }
        if doc.title.trim().is_empty() {
            out.push(Diagnostic::error("title", id, "it has no title".into()));
        }
        if let Some(text) = backwards(doc.valid) {
            out.push(Diagnostic::error(
                "interval",
                id,
                format!("its `valid` {text}"),
            ));
        }
        for p in &doc.periods {
            if let Some(text) = backwards(p.valid) {
                out.push(Diagnostic::error(
                    "interval",
                    id,
                    format!("its period for \"{}\" {text}", p.heading.join(" > ")),
                ));
            }
        }
        for link in &doc.links {
            if *link == doc.id {
                out.push(Diagnostic::warning(
                    "link-self",
                    id,
                    "it links to itself".into(),
                ));
            } else if !ids.contains(link) {
                out.push(Diagnostic::warning(
                    "link-unknown",
                    id,
                    format!("it links to {link}, which this manifest does not hold: another pack must, or the link is never followed"),
                ));
            }
        }
        let kept = aliases(&doc.title, &doc.aliases);
        if kept.len() < doc.aliases.len() {
            out.push(Diagnostic::warning(
                "alias-redundant",
                id,
                format!(
                    "{} of its aliases repeat its title, another alias or nothing, and are dropped",
                    doc.aliases.len() - kept.len()
                ),
            ));
        }
    }
    out
}

/// What is wrong with an interval that does not begin before it ends.
fn backwards(i: Interval) -> Option<String> {
    match (i.from, i.to) {
        (Some(from), Some(to)) if from >= to => Some(format!(
            "begins at {from} and ends at {to}, which is not after it"
        )),
        _ => None,
    }
}

/// A document's Markdown, converted and cut into its non-empty chunks.
fn cut<T: ChunkTokenizer>(
    doc: &Document,
    base: &Path,
    converter: &DocumentConverter,
    chunker: &HybridChunker<T>,
) -> Result<Vec<DocChunk>, Diagnostic> {
    let markdown = match &doc.source {
        Source::Text(t) => t.clone(),
        Source::Path(p) => {
            let p = base.join(p);
            std::fs::read_to_string(&p).map_err(|e| {
                Diagnostic::error(
                    "source",
                    Some(doc.id),
                    format!("cannot read {}: {e}", p.display()),
                )
            })?
        }
    };
    let source =
        SourceDocument::from_bytes(doc.title.clone(), InputFormat::Md, markdown.into_bytes());
    let docling = converter
        .convert(source)
        .map_err(|e| {
            Diagnostic::error(
                "convert",
                Some(doc.id),
                format!("its Markdown could not be converted: {e}"),
            )
        })?
        .document;
    Ok(chunker
        .chunk(&docling)
        .into_iter()
        .filter(|c| !c.text.trim().is_empty())
        .collect())
}

/// The problems a document has once cut: no text, or a period naming no
/// section with text.
fn document_problems(doc: &Document, cut: &[DocChunk]) -> Vec<Diagnostic> {
    let id = Some(doc.id);
    if cut.is_empty() {
        return vec![Diagnostic::error("empty", id, "it has no text".into())];
    }
    // Checked against every chunk's path, not the periods the chunks took:
    // a section whose text is all in subsections with periods of their own
    // still names a section.
    doc.periods
        .iter()
        .filter(|p| !cut.iter().any(|c| path(c).starts_with(&p.heading)))
        .map(|p| {
            Diagnostic::error(
                "period-heading",
                id,
                format!(
                    "its period for \"{}\" names no section with text: headings are matched as docling reads them, from the title down",
                    p.heading.join(" > ")
                ),
            )
        })
        .collect()
}

/// A tokenizer that never splits: chunks merge only with peers under the
/// same headings, so which heading paths a document has does not depend
/// on the window, and [`check`] needs no model to find them.
struct Unsplit;

impl ChunkTokenizer for Unsplit {
    fn count_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
    fn max_tokens(&self) -> usize {
        usize::MAX / 2
    }
}

/// Every problem `manifest` has, errors and warnings, in document order.
/// `base` is the directory its paths are relative to. No model is needed:
/// it reads, converts and cuts each document as a bake does, but does not
/// embed it.
#[must_use]
pub fn check(manifest: &Manifest, base: &Path) -> Vec<Diagnostic> {
    let mut out = manifest_problems(manifest);
    let converter = DocumentConverter::new();
    let chunker = HybridChunker::new(Unsplit);
    for doc in &manifest.documents {
        match cut(doc, base, &converter, &chunker) {
            Ok(chunks) => out.extend(document_problems(doc, &chunks)),
            Err(d) => out.push(d),
        }
    }
    out
}

/// A document's other names as the pack keeps them: trimmed, each once,
/// and without the title, which is always one of its names already. A
/// name a player types is matched whatever its case, so case does not
/// make two names.
fn aliases(title: &str, aliases: &[String]) -> Vec<String> {
    let mut seen = vec![title.trim().to_lowercase()];
    let mut kept = Vec::new();
    for a in aliases.iter().map(|a| a.trim()) {
        let folded = a.to_lowercase();
        if !a.is_empty() && !seen.contains(&folded) {
            seen.push(folded);
            kept.push(a.to_owned());
        }
    }
    kept
}

/// Bakes `manifest` into a pack. `base` is the directory its paths are
/// relative to: the manifest's own.
pub fn bake<M: Model>(
    manifest: &Manifest,
    base: &Path,
    model: &mut M,
    options: Options,
) -> Result<Baked, BakeError> {
    // The window holds the chunk, the passage prefix, and the two special
    // tokens the tokenizer adds around them.
    let prefix = model.count_tokens(&model.model().passage_prefix);
    let max = options
        .chunk_tokens
        .min(model.max_tokens().saturating_sub(prefix + 2))
        .max(1);

    // The same checks as `check`, refused before any embedding: the bake
    // and an editor running `check` cannot disagree on what bakes.
    if let Some(d) = manifest_problems(manifest)
        .into_iter()
        .find(Diagnostic::is_error)
    {
        return Err(BakeError::Invalid(d));
    }
    let converter = DocumentConverter::new();
    let mut documents = Vec::with_capacity(manifest.documents.len());
    for doc in &manifest.documents {
        let chunker = HybridChunker::new(Budget {
            model: &*model,
            max,
        });
        let cut = cut(doc, base, &converter, &chunker).map_err(BakeError::Invalid)?;
        if let Some(d) = document_problems(doc, &cut)
            .into_iter()
            .find(Diagnostic::is_error)
        {
            return Err(BakeError::Invalid(d));
        }
        let chunks: Vec<(String, String, Valid)> = cut
            .iter()
            .map(|c| (c.text.clone(), contextualize(c), interval(doc, path(c))))
            .collect();
        documents.push((doc, chunks));
    }

    let mut writer = PackWriter::new(model.model().clone(), &manifest.locale);
    let mut total = 0;
    for (doc, chunks) in documents {
        let mut inputs = Vec::with_capacity(chunks.len());
        for batch in chunks.chunks(options.batch.max(1)) {
            let texts: Vec<&str> = batch
                .iter()
                .map(|(_, embedded, _)| embedded.as_str())
                .collect();
            let vectors = model.embed(Kind::Passage, &texts)?;
            inputs.extend(
                batch
                    .iter()
                    .zip(vectors)
                    .map(|((text, _, valid), vector)| ChunkInput {
                        text: text.clone(),
                        vector,
                        valid: *valid,
                    }),
            );
        }
        total += inputs.len();
        let meta = DocumentMeta {
            id: doc.id,
            title: doc.title.clone(),
            importance: doc.importance,
            story_time: doc.story_time,
            links: doc.links.clone(),
            aliases: aliases(&doc.title, &doc.aliases),
        };
        writer.add(meta, inputs)?;
    }
    Ok(Baked {
        pack: writer.finish(),
        documents: manifest.documents.len(),
        chunks: total,
    })
}

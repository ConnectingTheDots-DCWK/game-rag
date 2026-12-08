//! `bake` and `run`: game-rag itself answering a suite.
//!
//! A suite's `corpus` names a bake manifest. The corpus is baked once per
//! manifest, source and model, into `.cache/packs/`; each query then gets
//! a scope granted and loaded with what its asker may know — the whole
//! corpus unless the query says otherwise — and the documents of its hits,
//! best first, are the run.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use game_rag::{DocId, Embedder, Kind, Pack, Query, Rag, Weights};
use game_rag_bake::{Manifest, OnnxModel, Options, Source, bake, load_model, read_manifest};
use game_rag_eval::{Run, Suite};
use sha2::{Digest, Sha256};

/// The repository root, where `.cache/` lives.
pub(crate) fn root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.canonicalize().unwrap_or(root)
}

/// The default model directory, as `tool/fetch_model.sh` fills it.
pub(crate) fn default_model() -> PathBuf {
    root().join(".cache/models/multilingual-e5-small-int8")
}

/// A baked corpus: the pack's bytes, its manifest, and where it is cached.
pub(crate) struct Baked {
    pub(crate) pack: Vec<u8>,
    pub(crate) manifest: Manifest,
    pub(crate) path: PathBuf,
    pub(crate) fresh: bool,
}

/// Bakes `manifest_path` with `model`, or reads the pack an identical bake
/// left: keyed by the manifest's bytes, every source file's, the model's
/// digest, the pack format and the bake options, so any change to any of
/// them bakes again.
pub(crate) fn bake_cached(manifest_path: &Path, model: &mut OnnxModel) -> Result<Baked, String> {
    let manifest_path = &manifest_path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let manifest = read_manifest(manifest_path).map_err(|e| e.to_string())?;
    let base = manifest_path.parent().unwrap_or(Path::new("."));
    let options = Options::default();
    let mut key = Sha256::new();
    key.update(std::fs::read(manifest_path).map_err(|e| e.to_string())?);
    for d in &manifest.documents {
        if let Source::Path(p) = &d.source {
            let bytes = std::fs::read(base.join(p))
                .map_err(|e| format!("{}: {e}", base.join(p).display()))?;
            key.update(Sha256::digest(&bytes));
        }
    }
    key.update(model.model().digest.as_bytes());
    // A pack of an older format would be refused, so it is baked again.
    key.update(game_rag::FORMAT_VERSION.to_le_bytes());
    key.update(format!("{options:?}"));
    let hash = key
        .finalize()
        .iter()
        .take(8)
        .fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        });
    let stem = manifest_path
        .strip_prefix(root().join("testbed/corpora"))
        .unwrap_or(manifest_path)
        .with_extension("")
        .to_string_lossy()
        .replace(['/', '\\'], "-");
    let path = root()
        .join(".cache/packs")
        .join(format!("{stem}-{hash}.pack"));
    if let Ok(pack) = std::fs::read(&path) {
        return Ok(Baked {
            pack,
            manifest,
            path,
            fresh: false,
        });
    }
    let pack = bake(&manifest, base, model, options)
        .map_err(|e| e.to_string())?
        .pack;
    std::fs::create_dir_all(path.parent().expect("a pack path has a folder"))
        .map_err(|e| e.to_string())?;
    std::fs::write(&path, &pack).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Baked {
        pack,
        manifest,
        path,
        fresh: true,
    })
}

pub(crate) fn load(model_dir: &Path) -> Result<OnnxModel, String> {
    load_model(model_dir, 0).map_err(|e| {
        format!(
            "cannot load the model from {} ({e}); fetched? bash tool/fetch_model.sh",
            model_dir.display()
        )
    })
}

/// What answering a suite produced, beyond the run itself.
pub(crate) struct Answered {
    pub(crate) run: Run,
    /// Milliseconds per query, embedding included, in suite order.
    pub(crate) latency: Vec<f64>,
    /// Per query, the run's documents in order, each with the text of its
    /// best-ranked chunk: what a person judging the run needs to read,
    /// rather than whole pages.
    pub(crate) evidence: BTreeMap<String, Vec<Passage>>,
}

/// A ranked document and the chunk that ranked it.
#[derive(serde::Serialize)]
pub(crate) struct Passage {
    pub(crate) doc: String,
    pub(crate) text: String,
}

/// Answers every query of `suite` (whose file is `suite_path`) with
/// game-rag, returning the top `depth` documents of each.
pub(crate) fn answer(
    suite: &Suite,
    suite_path: &Path,
    model: &mut OnnxModel,
    weights: Weights,
    depth: usize,
) -> Result<Answered, String> {
    let manifest_path = suite_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(&suite.corpus);
    let baked = bake_cached(&manifest_path, model)?;
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(baked.pack).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    // Suites name documents by the manifest's keys, which are readable;
    // a document without one is named by its id.
    let name = |id: DocId| {
        baked
            .manifest
            .documents
            .iter()
            .find(|d| d.id == id)
            .map_or_else(
                || id.to_string(),
                |d| d.key.clone().unwrap_or(id.to_string()),
            )
    };
    let by_name = |n: &str| {
        baked
            .manifest
            .documents
            .iter()
            .find(|d| d.key.as_deref() == Some(n) || d.id.to_string() == n)
            .map(|d| d.id)
            .ok_or_else(|| format!("the suite names `{n}`, which the corpus does not have"))
    };
    let all: Vec<DocId> = baked.manifest.documents.iter().map(|d| d.id).collect();
    let mut run = Run::new();
    let mut latency = Vec::with_capacity(suite.queries.len());
    let mut evidence = BTreeMap::new();
    for q in &suite.queries {
        let access = match &q.accessible {
            Some(names) => names
                .iter()
                .map(|n| by_name(n))
                .collect::<Result<Vec<_>, _>>()?,
            None => all.clone(),
        };
        let scope = rag.create_scope();
        rag.grant(scope, &access).map_err(|e| e.to_string())?;
        rag.load(scope, &access).map_err(|e| e.to_string())?;
        let started = Instant::now();
        let embedding = model
            .embed(Kind::Query, &[q.text.as_str()])
            .map_err(|e| e.to_string())?
            .remove(0);
        // Chunks, not documents, are retrieved: ask for enough that a few
        // long documents cannot crowd the list below `depth` documents.
        let retrieval = rag
            .retrieve(
                scope,
                &Query {
                    text: &q.text,
                    embedding: &embedding,
                    k: depth * 4,
                    now: q.now,
                    weights: Some(&weights),
                    ..Query::default()
                },
            )
            .map_err(|e| e.to_string())?;
        latency.push(started.elapsed().as_secs_f64() * 1000.0);
        let mut docs: Vec<String> = Vec::new();
        let mut passages = Vec::new();
        for h in &retrieval.hits {
            let n = name(h.doc);
            if !docs.contains(&n) && docs.len() < depth {
                docs.push(n.clone());
                passages.push(Passage {
                    doc: n,
                    text: h.text.to_owned(),
                });
            }
        }
        run.insert(q.id.clone(), docs);
        evidence.insert(q.id.clone(), passages);
        rag.drop_scope(scope).map_err(|e| e.to_string())?;
    }
    Ok(Answered {
        run,
        latency,
        evidence,
    })
}

/// Parses `dense=0.5,lexical=0.5` over the default weights.
pub(crate) fn parse_weights(spec: &str) -> Result<Weights, String> {
    let mut w = Weights::default();
    for pair in spec.split(',').filter(|p| !p.is_empty()) {
        let (k, v) = pair
            .split_once('=')
            .ok_or_else(|| format!("`{pair}`: expected name=value"))?;
        let v: f32 = v
            .parse()
            .map_err(|_| format!("`{pair}`: {v} is not a number"))?;
        let field = match k {
            "dense" => &mut w.dense,
            "lexical" => &mut w.lexical,
            "lexical_coverage" => &mut w.lexical_coverage,
            "importance" => &mut w.importance,
            "story" => &mut w.story,
            "story_half_life" => &mut w.story_half_life,
            "novelty" => &mut w.novelty,
            "boost" => &mut w.boost,
            "link" => &mut w.link,
            "backlink" => &mut w.backlink,
            "unreached_threshold" => &mut w.unreached_threshold,
            "ended" => &mut w.ended,
            _ => return Err(format!("`{k}` is not a weight")),
        };
        *field = v;
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_ended_factor_is_a_weight_a_run_can_set() {
        let w = super::parse_weights("ended=0.5").unwrap();
        assert!((w.ended - 0.5).abs() < f32::EPSILON);
    }
}

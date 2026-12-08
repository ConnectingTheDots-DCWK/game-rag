//! The real model, end to end: bake → load → search in words. Needs
//! `bash tool/fetch_model.sh`; `tool/check.sh` runs these when the model is
//! there, and CI fetches it.

use std::path::{Path, PathBuf};

use game_rag::{
    Converted, DocId, Embedder, Kind, OnnxEmbedder, Pack, Rag, TokenCounter, TokenizerCounter,
    convert_to_ort,
};
use game_rag_bake::{
    OnnxModel, Options, Source, bake, convert_model, load_model, read_manifest, read_spec,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model() -> OnnxModel {
    load_model(&root().join(".cache/models/multilingual-e5-small-int8"), 0).unwrap_or_else(|e| {
        panic!("cannot load the model ({e}); fetched? bash tool/fetch_model.sh")
    })
}

/// Bakes a committed manifest, loads every document into one scope, and
/// returns the runtime, the scope, and the document ids by key.
fn baked(manifest: &str, model: &mut OnnxModel) -> (Rag, game_rag::ScopeId, Vec<(String, DocId)>) {
    let path = root().join("testbed/corpora").join(manifest);
    let m = read_manifest(&path).unwrap();
    let pack = bake(&m, path.parent().unwrap(), model, Options::default())
        .unwrap()
        .pack;
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(pack).unwrap()).unwrap();
    let s = rag.create_scope();
    let ids: Vec<DocId> = m.documents.iter().map(|d| d.id).collect();
    rag.grant(s, &ids).unwrap();
    rag.load(s, &ids).unwrap();
    let keys = m
        .documents
        .iter()
        .map(|d| (d.key.clone().unwrap(), d.id))
        .collect();
    (rag, s, keys)
}

fn top(
    rag: &Rag,
    model: &mut OnnxModel,
    s: game_rag::ScopeId,
    keys: &[(String, DocId)],
    q: &str,
) -> String {
    let hit = rag.search_text(model, s, q, 1).unwrap()[0].doc;
    keys.iter().find(|(_, id)| *id == hit).unwrap().0.clone()
}

#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn a_question_finds_the_document_that_answers_it() {
    let mut m = model();
    let (rag, s, keys) = baked("sample/manifest.json", &mut m);
    assert_eq!(
        top(&rag, &mut m, s, &keys, "Who can temper my sword?"),
        "blacksmith-orsa"
    );
    assert_eq!(
        top(
            &rag,
            &mut m,
            s,
            &keys,
            "Is there another way into the Hollow Mine?"
        ),
        "quest-starsilver"
    );
}

/// Cross-lingual: each passage's Italian text, as a query, finds its English
/// original. On 2026-12-04 it ranked first for 16 of the 17 and second for
/// the last; the test allows the top 3, so float differences between
/// platforms cannot fail it but a broken prefix, pooling or tokenizer will.
///
/// Free-form Italian *questions* do worse on this corpus, where every
/// passage is about the same gate and captain: measuring that is the
/// elsenmar suite's job, not a pass/fail test's.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn an_italian_passage_finds_its_english_original() {
    let mut m = model();
    let (rag, s, keys) = baked("elsenmar/manifest.en-US.json", &mut m);
    let dir = root().join("testbed/corpora/elsenmar");
    let italian = read_manifest(&dir.join("manifest.it-IT.json")).unwrap();
    for d in &italian.documents {
        let Source::Path(p) = &d.source else {
            unreachable!("elsenmar's manifests name files")
        };
        let text = std::fs::read_to_string(dir.join(p)).unwrap();
        // The prose only: not the cover image line or a heading.
        let prose: String = text
            .lines()
            .filter(|l| !l.starts_with('!') && !l.starts_with('#'))
            .collect::<Vec<_>>()
            .join(" ");
        let query: String = prose.trim().chars().take(400).collect();
        let hits = rag.search_text(&mut m, s, &query, 3).unwrap();
        let key = d.key.as_deref().unwrap();
        assert!(
            hits.iter().any(|h| h.doc == d.id),
            "{key}: top 3 were {:?}",
            hits.iter()
                .map(|h| keys.iter().find(|(_, id)| *id == h.doc).unwrap().0.as_str())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn embedding_is_deterministic_and_prefixes_matter() {
    let mut m = model();
    let text = "The mill grinds grain by the western channel.";
    let a = m
        .embed(Kind::Passage, &[text, "something else entirely"])
        .unwrap();
    let b = m.embed(Kind::Passage, &[text]).unwrap();
    let again = m.embed(Kind::Passage, &[text]).unwrap();
    let close = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| (p - q).abs() < 1e-4);
    assert!(close(&again[0], &b[0]));
    // Batched with a longer text, so padded and quantised over both, it is
    // not the same vector, which is why the bake embeds chunks alone; but
    // only quantisation noise apart. A broken mask or pooling would let the
    // padding in and fall far below this (2026-12-04: 0.997).
    let cos: f32 = a[0].iter().zip(&b[0]).map(|(x, y)| x * y).sum();
    assert!(cos > 0.99, "batched against alone: cosine {cos}");
    let q = m.embed(Kind::Query, &[text]).unwrap();
    assert!(!close(&q[0], &b[0]), "the query prefix changed nothing");
    assert_eq!(m.model().digest.len(), 64);
}

/// ONNX Runtime allows one environment per process, ever; a second
/// embedder, or one made after the first was dropped, must still load.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn embedders_can_be_made_again_and_side_by_side() {
    drop(model());
    let (mut a, mut b) = (model(), model());
    let text = ["The east gate leads to the mine road."];
    assert_eq!(
        a.embed(Kind::Query, &text).unwrap(),
        b.embed(Kind::Query, &text).unwrap()
    );
}

/// The "trying to remember" signal on the real model: a scope that may know
/// the quest but has not loaded it is told the quest is what it is missing.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn what_a_scope_has_not_loaded_is_reported_unreached() {
    let mut m = model();
    let path = root().join("testbed/corpora/sample/manifest.json");
    let manifest = read_manifest(&path).unwrap();
    let pack = bake(
        &manifest,
        path.parent().unwrap(),
        &mut m,
        Options::default(),
    )
    .unwrap()
    .pack;
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(pack).unwrap()).unwrap();
    let key = |k: &str| {
        manifest
            .documents
            .iter()
            .find(|d| d.key.as_deref() == Some(k))
            .unwrap()
            .id
    };
    let s = rag.create_scope();
    let all: Vec<DocId> = manifest.documents.iter().map(|d| d.id).collect();
    rag.grant(s, &all).unwrap();
    rag.load(s, &[key("blacksmith-orsa"), key("location-fenmoor")])
        .unwrap();
    let r = rag
        .retrieve_text(&mut m, s, "Is there another way into the Hollow Mine?", 2)
        .unwrap();
    assert_eq!(
        r.unreached.first().map(|u| u.doc),
        Some(key("quest-starsilver"))
    );
    assert!(
        r.hits
            .iter()
            .all(|h| h.doc == key("blacksmith-orsa") || h.doc == key("location-fenmoor"))
    );
}

/// A prompt budget counts the context alone: no special tokens, which the
/// whole prompt has once, not each part.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn a_tokenizer_counts_text_without_special_tokens() {
    let json =
        std::fs::read(root().join(".cache/models/multilingual-e5-small-int8/tokenizer.json"))
            .unwrap();
    let counter = TokenizerCounter::from_bytes(&json).unwrap();
    assert_eq!(counter.count("").unwrap(), 0);
    assert!(
        counter
            .count("The mill grinds grain by the western channel.")
            .unwrap()
            >= 8
    );
}

/// A model directory of its own, with e5-small's files copied in: a
/// conversion writes beside the model, and the shared one stays as fetched.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("game-rag-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let from = root().join(".cache/models/multilingual-e5-small-int8");
        for f in ["model.onnx", "tokenizer.json", "model.json"] {
            std::fs::copy(from.join(f), dir.join(f)).expect("bash tool/fetch_model.sh");
        }
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The ORT-format conversion, read in place, is the same model: the same
/// digest for packs to check, and the same vectors bit for bit.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn a_model_converted_to_ort_embeds_as_its_onnx_source_does() {
    let dir = Scratch::new("ort");
    let converted = convert_model(&dir.0).unwrap();
    let ort: &'static [u8] = Vec::leak(std::fs::read(dir.0.join("model.ort")).unwrap());
    let tokenizer = std::fs::read(dir.0.join("tokenizer.json")).unwrap();
    let mut onnx = load_model(&dir.0, 1).unwrap();
    let mut in_place =
        OnnxEmbedder::from_ort(ort, &converted, &tokenizer, read_spec(&dir.0).unwrap(), 1).unwrap();
    assert_eq!(in_place.model(), onnx.model());
    let texts = [
        "Who forged the Staff of Magnus?",
        "Ulfric Stormcloak used the Thu'um to kill the High King of Skyrim.",
        "Chi ha forgiato il Bastone di Magnus?",
    ];
    for kind in [Kind::Query, Kind::Passage] {
        assert_eq!(
            in_place.embed(kind, &texts).unwrap(),
            onnx.embed(kind, &texts).unwrap()
        );
    }

    let wrong = Converted {
        digest: "0".repeat(64),
        ..converted
    };
    assert!(
        OnnxEmbedder::from_ort(ort, &wrong, &tokenizer, read_spec(&dir.0).unwrap(), 1).is_err()
    );
    assert!(
        convert_to_ort(&dir.0.join("model.ort"), &dir.0.join("twice.ort")).is_err(),
        "a conversion is never converted again"
    );
}

/// A model is converted once: asked again, the bake keeps the conversion
/// it has, and redoes it only when the record no longer describes the
/// model beside it.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn a_model_is_converted_once() {
    let dir = Scratch::new("ort-once");
    let first = convert_model(&dir.0).unwrap();
    let bytes = std::fs::read(dir.0.join("model.ort")).unwrap();
    assert_eq!(convert_model(&dir.0).unwrap(), first);
    assert_eq!(std::fs::read(dir.0.join("model.ort")).unwrap(), bytes);

    let stale = Converted {
        source: "0".repeat(64),
        ..first.clone()
    };
    std::fs::write(dir.0.join("model.ort.json"), stale.to_json()).unwrap();
    assert_eq!(convert_model(&dir.0).unwrap().source, first.source);
    let record = Converted::parse(&std::fs::read(dir.0.join("model.ort.json")).unwrap()).unwrap();
    assert_eq!(record.source, first.source, "the record is rewritten");

    std::fs::write(dir.0.join("model.ort"), b"not the conversion").unwrap();
    let again = convert_model(&dir.0).unwrap();
    let ort = std::fs::read(dir.0.join("model.ort")).unwrap();
    assert_ne!(
        ort, b"not the conversion",
        "a changed model.ort is converted again"
    );
    let record = Converted::parse(&std::fs::read(dir.0.join("model.ort.json")).unwrap()).unwrap();
    assert_eq!(record, again);
}

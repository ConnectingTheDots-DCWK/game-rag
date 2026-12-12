//! `check`: every diagnostic a manifest can get, and that a bake refuses on
//! the same errors before it embeds anything.

use std::path::Path;

use game_rag::{DocId, Embedder, Error, Kind, ModelInfo};
use game_rag_bake::{BakeError, Manifest, Model, Options, Severity, bake, check, read_manifest};

fn id(n: u128) -> DocId {
    DocId::from_u128(n)
}

fn doc(n: u128) -> serde_json::Value {
    serde_json::json!({ "id": id(n), "title": format!("doc {n}"), "text": "# Lore\n\nText." })
}

fn manifest(docs: &serde_json::Value) -> Manifest {
    serde_json::from_value(serde_json::json!({ "locale": "en-US", "documents": docs })).unwrap()
}

/// The codes `check` reports, with their severity and document.
fn codes(m: &Manifest) -> Vec<(&'static str, Severity, Option<DocId>)> {
    check(m, Path::new("."))
        .into_iter()
        .map(|d| (d.code, d.severity, d.document))
        .collect()
}

use Severity::{Error as E, Warning as W};

#[test]
fn a_sound_manifest_has_no_diagnostics() {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testbed/corpora/sample");
    let m = read_manifest(&corpus.join("manifest.json")).unwrap();
    assert_eq!(check(&m, &corpus), vec![]);
    assert_eq!(
        codes(&manifest(&serde_json::json!([doc(1), doc(2)]))),
        vec![]
    );
}

#[test]
fn a_manifest_needs_a_locale() {
    let mut m = manifest(&serde_json::json!([doc(1)]));
    m.locale = " ".into();
    assert_eq!(codes(&m), vec![("locale", E, None)]);
}

#[test]
fn two_documents_may_not_share_an_id() {
    let m = manifest(&serde_json::json!([doc(1), doc(1)]));
    assert_eq!(codes(&m), vec![("duplicate-id", E, Some(id(1)))]);
}

#[test]
fn a_document_needs_a_title() {
    let mut d = doc(1);
    d["title"] = " ".into();
    assert_eq!(
        codes(&manifest(&serde_json::json!([d]))),
        vec![("title", E, Some(id(1)))]
    );
}

#[test]
fn an_interval_must_begin_before_it_ends() {
    for (from, to, bad) in [(5, 5, true), (6, 5, true), (4, 5, false)] {
        let mut d = doc(1);
        d["valid"] = serde_json::json!({ "from": from, "to": to });
        let mut p = doc(2);
        p["text"] = "# Kings\n\n## Reign\n\nText.".into();
        p["periods"] = serde_json::json!([{ "heading": ["Kings", "Reign"], "valid": { "from": from, "to": to } }]);
        let want = if bad {
            vec![("interval", E, Some(id(1))), ("interval", E, Some(id(2)))]
        } else {
            vec![]
        };
        assert_eq!(
            codes(&manifest(&serde_json::json!([d, p]))),
            want,
            "{from}..{to}"
        );
    }
}

#[test]
fn a_link_to_nothing_or_to_itself_is_warned_of() {
    let mut d = doc(1);
    d["links"] = serde_json::json!([id(1), id(2), id(9)]);
    assert_eq!(
        codes(&manifest(&serde_json::json!([d, doc(2)]))),
        vec![
            ("link-self", W, Some(id(1))),
            ("link-unknown", W, Some(id(1)))
        ]
    );
}

#[test]
fn an_alias_the_bake_drops_is_warned_of() {
    let mut d = doc(1);
    d["aliases"] = serde_json::json!(["Forge"]);
    assert_eq!(codes(&manifest(&serde_json::json!([d.clone()]))), vec![]);
    d["aliases"] = serde_json::json!(["Forge", "forge", "Doc 1", ""]);
    let found = check(&manifest(&serde_json::json!([d])), Path::new("."));
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].code, found[0].severity), ("alias-redundant", W));
    assert!(
        found[0].message.starts_with("3 of its aliases"),
        "{}",
        found[0].message
    );
}

#[test]
fn a_source_that_cannot_be_read_is_an_error() {
    let m =
        manifest(&serde_json::json!([{ "id": id(1), "title": "t", "path": "no-such-file.md" }]));
    assert_eq!(codes(&m), vec![("source", E, Some(id(1)))]);
}

#[test]
fn a_document_without_text_is_an_error() {
    let mut d = doc(1);
    d["text"] = "  \n".into();
    assert_eq!(
        codes(&manifest(&serde_json::json!([d]))),
        vec![("empty", E, Some(id(1)))]
    );
}

#[test]
fn a_period_must_name_a_section_with_text() {
    let mut d = doc(1);
    d["text"] = "# Kings\n\n## Reign\n\nText.".into();
    d["periods"] = serde_json::json!([
        { "heading": ["Kings", "Reign"], "valid": { "from": 1 } },
        { "heading": ["Kings", "Rain"], "valid": { "from": 1 } }
    ]);
    assert_eq!(
        codes(&manifest(&serde_json::json!([d]))),
        vec![("period-heading", E, Some(id(1)))]
    );
}

/// A model that fails the test if it is asked to embed anything.
struct Untouched(ModelInfo);

impl Embedder for Untouched {
    fn model(&self) -> &ModelInfo {
        &self.0
    }
    fn embed(&mut self, _: Kind, _: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        panic!("a manifest with an error was embedded");
    }
}

impl Model for Untouched {
    fn count_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
    fn max_tokens(&self) -> usize {
        512
    }
}

#[test]
fn a_bake_refuses_what_check_calls_an_error_before_embedding() {
    let mut model = Untouched(ModelInfo {
        id: "m".into(),
        digest: "0".into(),
        dim: 4,
        query_prefix: String::new(),
        passage_prefix: String::new(),
    });
    let m = manifest(&serde_json::json!([doc(1), doc(1)]));
    let err = bake(&m, Path::new("."), &mut model, Options::default()).unwrap_err();
    assert!(
        matches!(&err, BakeError::Invalid(d) if d.code == "duplicate-id"),
        "{err}"
    );
    // A warning does not stop it.
    let mut d = doc(1);
    d["links"] = serde_json::json!([id(9)]);
    let mut words = Untouched(model.0.clone());
    let warned = manifest(&serde_json::json!([d]));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        bake(&warned, Path::new("."), &mut words, Options::default())
    }));
    assert!(
        result.is_err(),
        "a manifest with only a warning reached the model"
    );
}

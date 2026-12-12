//! The bake pipeline: manifest in, pack out. A fake model stands in for the
//! real one, so these run without the model download and test the bake, not
//! the model: its tokens are words and its vectors hashed bags of words.

use std::path::Path;

use game_rag::{DocId, Embedder, Error, Kind, ModelInfo, Pack, Rag};
use game_rag_bake::{BakeError, Manifest, Model, Options, Source, bake, read_manifest};

const DIM: usize = 64;
const DIM_U32: u32 = 64;

struct Words {
    info: ModelInfo,
    /// Every text embedded, as passed: what the model actually saw.
    seen: Vec<String>,
    /// How many texts each call embedded.
    calls: Vec<usize>,
}

impl Words {
    fn new() -> Self {
        Self {
            info: ModelInfo {
                id: "words".into(),
                digest: "0".into(),
                dim: DIM_U32,
                query_prefix: "query: ".into(),
                passage_prefix: "passage: ".into(),
            },
            seen: Vec::new(),
            calls: Vec::new(),
        }
    }
}

fn hash(word: &str) -> usize {
    word.bytes()
        .fold(5381usize, |h, b| h.wrapping_mul(33) ^ usize::from(b))
        % DIM
}

impl Embedder for Words {
    fn model(&self) -> &ModelInfo {
        &self.info
    }
    fn embed(&mut self, _: Kind, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        self.calls.push(texts.len());
        Ok(texts
            .iter()
            .map(|t| {
                self.seen.push((*t).to_owned());
                let mut v = vec![0.0; DIM];
                v[0] = 0.01; // never all zeros
                for w in t
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                {
                    v[hash(&w.to_lowercase())] += 1.0;
                }
                v
            })
            .collect())
    }
}

impl Model for Words {
    fn count_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
    fn max_tokens(&self) -> usize {
        512
    }
}

fn corpus(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testbed/corpora")
        .join(name)
}

fn doc(id: u128, markdown: &str) -> serde_json::Value {
    serde_json::json!({ "id": DocId::from_u128(id), "title": format!("doc {id}"), "text": markdown })
}

fn manifest(docs: &[serde_json::Value]) -> Manifest {
    serde_json::from_value(serde_json::json!({ "locale": "en-US", "documents": docs })).unwrap()
}

/// A quantised model's vector for a chunk depends on what it is batched
/// with; by default each chunk is embedded alone, as a query is, so its
/// vector depends on its own text only.
#[test]
fn by_default_every_chunk_is_embedded_alone() {
    let text = "# A\n\nThe first part.\n\n# B\n\nThe second part.\n\n# C\n\nThe third.";
    let opts = Options {
        chunk_tokens: 4,
        ..Options::default()
    };
    let mut model = Words::new();
    let baked = bake(&manifest(&[doc(1, text)]), Path::new("."), &mut model, opts).unwrap();
    assert!(baked.chunks > 1, "the document must have several chunks");
    assert!(model.calls.iter().all(|&n| n == 1), "{:?}", model.calls);
}

#[test]
fn the_sample_corpus_bakes_into_a_pack_the_runtime_searches() {
    let path = corpus("sample").join("manifest.json");
    let m = read_manifest(&path).unwrap();
    let baked = bake(
        &m,
        path.parent().unwrap(),
        &mut Words::new(),
        Options::default(),
    )
    .unwrap();
    assert_eq!(baked.documents, 4);

    let pack = Pack::from_bytes(baked.pack).unwrap();
    assert_eq!(pack.locale(), "en-US");
    let ids: Vec<DocId> = m.documents.iter().map(|d| d.id).collect();
    assert_eq!(pack.documents().map(|d| d.id).collect::<Vec<_>>(), ids);
    assert_eq!(pack.documents().next().unwrap().title, m.documents[0].title);

    let mut rag = Rag::new();
    rag.open_pack(pack).unwrap();
    let s = rag.create_scope();
    rag.grant(s, &ids).unwrap();
    rag.load(s, &ids).unwrap();
    let hits = rag
        .search_text(&mut Words::new(), s, "drainage tunnel under the mill", 1)
        .unwrap();
    let quest = m
        .documents
        .iter()
        .find(|d| d.key.as_deref() == Some("quest-starsilver"))
        .unwrap();
    assert_eq!(hits[0].doc, quest.id);
    assert!(hits[0].text.contains("drainage tunnel"), "{}", hits[0].text);
}

#[test]
fn chunks_fit_the_budget_and_carry_their_headings() {
    let long = format!(
        "# Lore\n\n## The mill\n\n{}\n\n## The mine\n\n{}",
        "The mill grinds grain by the western channel. ".repeat(12),
        "Starsilver lies deep in the Hollow Mine. ".repeat(12)
    );
    let mut model = Words::new();
    let options = Options {
        chunk_tokens: 40,
        ..Options::default()
    };
    let baked = bake(
        &manifest(&[doc(1, &long)]),
        Path::new("."),
        &mut model,
        options,
    )
    .unwrap();
    assert!(baked.chunks > 2, "{} chunks", baked.chunks);
    for embedded in &model.seen {
        assert!(model.count_tokens(embedded) <= 40, "{embedded:?}");
        assert!(
            embedded.starts_with("Lore\nThe mill\n") || embedded.starts_with("Lore\nThe mine\n"),
            "{embedded:?}"
        );
    }
}

#[test]
fn the_budget_leaves_room_for_the_prefix_and_special_tokens() {
    struct Tiny(Words);
    impl Embedder for Tiny {
        fn model(&self) -> &ModelInfo {
            self.0.model()
        }
        fn embed(&mut self, k: Kind, t: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
            self.0.embed(k, t)
        }
    }
    impl Model for Tiny {
        fn count_tokens(&self, text: &str) -> usize {
            self.0.count_tokens(text)
        }
        fn max_tokens(&self) -> usize {
            12 // "passage:" is 1 word, plus 2 special: 9 left
        }
    }
    let mut model = Tiny(Words::new());
    bake(
        &manifest(&[doc(1, &"word ".repeat(100))]),
        Path::new("."),
        &mut model,
        Options::default(),
    )
    .unwrap();
    assert!(model.0.seen.iter().all(|t| model.count_tokens(t) <= 9));
}

/// A name a player types matches whatever its case, so the pack keeps
/// each name once, trimmed, and not the title, which is a name already.
#[test]
fn a_documents_other_names_are_baked_once_each_without_its_title() {
    let mut d = doc(1, "# Lore\n\nText.");
    d["aliases"] =
        serde_json::json!([" Dragonsreach ", "dragonsreach", "Doc 1", "", "Jarl's keep"]);
    let baked = bake(
        &manifest(&[d]),
        Path::new("."),
        &mut Words::new(),
        Options::default(),
    )
    .unwrap();
    let pack = Pack::from_bytes(baked.pack).unwrap();
    let meta = pack.documents().next().unwrap();
    assert_eq!(meta.aliases, ["Dragonsreach", "Jarl's keep"]);
}

#[test]
fn a_document_without_text_is_refused_by_id() {
    let err = bake(
        &manifest(&[doc(1, "# Lore\n\nText."), doc(7, "   \n")]),
        Path::new("."),
        &mut Words::new(),
        Options::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, BakeError::Invalid(d) if d.code == "empty" && d.document == Some(DocId::from_u128(7))),
        "{err}"
    );
}

#[test]
fn a_manifest_names_its_source_once_and_nothing_unknown() {
    let m =
        manifest(&[serde_json::json!({ "id": DocId::from_u128(1), "title": "t", "path": "a.md" })]);
    assert_eq!(m.documents[0].source, Source::Path("a.md".into()));
    let typo = serde_json::json!({ "locale": "en-US", "documents": [
        { "id": DocId::from_u128(1), "title": "t", "text": "x", "importnce": 2.0 }
    ]});
    assert!(serde_json::from_value::<Manifest>(typo).is_err());
}

#[test]
fn every_committed_manifest_bakes() {
    for (corpus_name, file) in [
        ("sample", "manifest.json"),
        ("elsenmar", "manifest.en-US.json"),
        ("elsenmar", "manifest.it-IT.json"),
    ] {
        let path = corpus(corpus_name).join(file);
        let m = read_manifest(&path).unwrap();
        let baked = bake(
            &m,
            path.parent().unwrap(),
            &mut Words::new(),
            Options::default(),
        )
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(baked.documents, m.documents.len());
    }
}

/// Each chunk's interval, by its text, as the runtime reads it back.
fn intervals(m: &Manifest) -> Result<Vec<(String, game_rag::Valid)>, BakeError> {
    let options = Options {
        chunk_tokens: 8,
        ..Options::default()
    };
    let baked = bake(m, Path::new("."), &mut Words::new(), options)?;
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(baked.pack).unwrap())
        .unwrap();
    let s = rag.create_scope();
    let ids: Vec<DocId> = m.documents.iter().map(|d| d.id).collect();
    rag.grant(s, &ids).unwrap();
    rag.load(s, &ids).unwrap();
    let mut out: Vec<(String, game_rag::Valid)> = rag
        .retrieve(
            s,
            &game_rag::Query {
                embedding: &[1.0; DIM],
                k: 100,
                ..game_rag::Query::default()
            },
        )
        .unwrap()
        .hits
        .iter()
        .map(|h| (h.text.to_owned(), h.valid))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

const KINGS: &str = "# Kings\n\nAn intro.\n\n## Reign\n\n### Early\n\nEarly days.\n\n### Late\n\nLate days.\n\n## Land\n\nThe land.";

fn kings(periods: serde_json::Value) -> Manifest {
    let mut d = doc(1, KINGS);
    d["valid"] = serde_json::json!({ "from": 0 });
    d["periods"] = periods;
    manifest(&[d])
}

fn v(from: Option<i64>, to: Option<i64>) -> game_rag::Valid {
    game_rag::Valid { from, to }
}

#[test]
fn a_chunk_takes_the_deepest_period_it_falls_in_else_the_documents_interval() {
    let m = kings(serde_json::json!([
        { "heading": ["Kings", "Reign"], "valid": { "from": 10, "to": 20 } },
        { "heading": ["Kings", "Reign", "Late"], "valid": { "from": 15 } },
    ]));
    assert_eq!(
        intervals(&m).unwrap(),
        vec![
            ("An intro.".into(), v(Some(0), None)),
            ("Early days.".into(), v(Some(10), Some(20))),
            ("Late days.".into(), v(Some(15), None)),
            ("The land.".into(), v(Some(0), None)),
        ]
    );
}

#[test]
fn a_document_without_intervals_is_valid_at_every_time() {
    let m = manifest(&[doc(1, KINGS)]);
    assert!(
        intervals(&m)
            .unwrap()
            .iter()
            .all(|(_, valid)| *valid == v(None, None))
    );
}

#[test]
fn a_period_must_name_a_section_with_text_by_its_whole_path() {
    for heading in [vec!["Kings", "Rain"], vec!["Reign"]] {
        let m = kings(serde_json::json!([{ "heading": heading, "valid": { "from": 1 } }]));
        assert!(
            matches!(intervals(&m), Err(BakeError::Invalid(ref d)) if d.code == "period-heading" && d.document == Some(DocId::from_u128(1)) && d.message.contains(&heading.join(" > "))),
            "{heading:?}"
        );
    }
}

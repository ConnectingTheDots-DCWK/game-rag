//! The pack format: what it keeps, and what it refuses. A pack is input from
//! outside the library, so every malformed one must be an error, never a
//! panic.

// Test data is a handful of documents with ids under 2^16: none of its
// casts can truncate.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{id, meta, model, pack, vector};
use game_rag::{ChunkInput, Error, FORMAT_VERSION, Pack, PackWriter, Rag, Valid};

#[test]
fn a_pack_keeps_its_model_locale_and_documents() {
    let mut w = PackWriter::new(model(8), "it-IT");
    let mut m = meta(7);
    m.title = "La forgia".into();
    m.importance = 2.5;
    m.story_time = Some(-40);
    m.links = vec![id(3), id(9)];
    m.aliases = vec!["Forgia".into(), "La fucina del nano".into()];
    w.add(
        m.clone(),
        vec![ChunkInput {
            text: "testo".into(),
            vector: vector(1, 8),
            valid: Valid::default(),
        }],
    )
    .unwrap();
    let p = Pack::from_bytes(w.finish()).unwrap();
    assert_eq!(p.model(), &model(8));
    assert_eq!(p.locale(), "it-IT");
    assert_eq!(p.documents().cloned().collect::<Vec<_>>(), vec![m]);
}

#[test]
fn the_writer_refuses_what_could_not_be_retrieved() {
    let mut w = PackWriter::new(model(4), "en-US");
    let chunk = |v: Vec<f32>| {
        vec![ChunkInput {
            text: "t".into(),
            vector: v,
            valid: Valid::default(),
        }]
    };
    assert_eq!(w.add(meta(1), vec![]), Err(Error::EmptyDocument(id(1))));
    assert_eq!(
        w.add(meta(1), chunk(vec![1.0; 3])),
        Err(Error::DimensionMismatch {
            expected: 4,
            found: 3
        })
    );
    assert_eq!(
        w.add(meta(1), chunk(vec![0.0; 4])),
        Err(Error::InvalidVector(id(1)))
    );
    assert_eq!(
        w.add(meta(1), chunk(vec![f32::NAN, 1.0, 0.0, 0.0])),
        Err(Error::InvalidVector(id(1)))
    );
    w.add(meta(1), chunk(vec![1.0; 4])).unwrap();
    assert_eq!(
        w.add(meta(1), chunk(vec![1.0; 4])),
        Err(Error::DuplicateDocument(id(1)))
    );
}

#[test]
fn a_foreign_or_future_pack_is_refused_by_name() {
    assert_eq!(
        Pack::from_bytes(b"not a pack".to_vec()).unwrap_err(),
        Error::BadMagic
    );
    let mut bytes = pack(4, 1, |_| 1);
    bytes[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    assert_eq!(
        Pack::from_bytes(bytes).unwrap_err(),
        Error::UnsupportedVersion {
            found: FORMAT_VERSION + 1,
            supported: FORMAT_VERSION
        }
    );
}

#[test]
fn every_truncation_is_an_error_not_a_panic() {
    let bytes = pack(4, 3, |d| d as usize);
    for cut in 0..bytes.len() {
        let mut rag = Rag::new();
        let Ok(p) = Pack::from_bytes(bytes[..cut].to_vec()) else {
            continue;
        };
        // A table can survive a cut that its bodies do not: then loading
        // must fail instead.
        let ids: Vec<_> = p.documents().map(|d| d.id).collect();
        rag.open_pack(p).unwrap();
        let s = rag.create_scope();
        rag.grant(s, &ids).unwrap();
        assert!(
            rag.load(s, &ids).is_err(),
            "cut at {cut} of {} loaded",
            bytes.len()
        );
    }
}

#[test]
fn packs_from_different_models_are_not_mixed() {
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(pack(4, 1, |_| 1)).unwrap())
        .unwrap();
    let mut other = model(4);
    other.digest = "ffff".into();
    let mut w = PackWriter::new(other, "en-US");
    w.add(
        meta(2),
        vec![ChunkInput {
            text: "t".into(),
            vector: vector(2, 4),
            valid: Valid::default(),
        }],
    )
    .unwrap();
    let err = rag
        .open_pack(Pack::from_bytes(w.finish()).unwrap())
        .unwrap_err();
    assert!(matches!(err, Error::ModelMismatch { .. }), "{err:?}");
}

#[test]
fn a_document_in_two_open_packs_is_refused() {
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(pack(4, 2, |_| 1)).unwrap())
        .unwrap();
    assert_eq!(
        rag.open_pack(Pack::from_bytes(pack(4, 1, |_| 1)).unwrap()),
        Err(Error::DuplicateDocument(id(1)))
    );
}

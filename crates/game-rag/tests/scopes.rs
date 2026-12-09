//! Scopes, one rule at a time: what a search may see, what loading and
//! revoking do, and how the budget is kept.

// Test data is a handful of documents with ids under 2^16: none of its
// casts can truncate.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{cosine, id, pack, vector};
use game_rag::{DocId, Error, Pack, Rag};

const DIM: u32 = 16;

fn rag(docs: u128, chunks: usize) -> Rag {
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(pack(DIM, docs, |_| chunks)).unwrap())
        .unwrap();
    rag
}

fn ids(range: std::ops::RangeInclusive<u128>) -> Vec<DocId> {
    range.map(id).collect()
}

#[test]
fn a_search_sees_only_what_its_scope_loaded() {
    let mut rag = rag(6, 2);
    let a = rag.create_scope();
    let b = rag.create_scope();
    rag.grant(a, &ids(1..=6)).unwrap();
    rag.load(a, &ids(1..=3)).unwrap();
    rag.grant(b, &ids(4..=6)).unwrap();
    rag.load(b, &ids(4..=6)).unwrap();

    // Document 5's own first chunk as the query: the best match anywhere.
    let q = vector(5 << 16, DIM as usize);
    let hits = rag.search(a, &q, 10).unwrap();
    assert_eq!(hits.len(), 6, "every chunk of documents 1-3");
    assert!(hits.iter().all(|h| [id(1), id(2), id(3)].contains(&h.doc)));
    assert_eq!(rag.search(b, &q, 1).unwrap()[0].doc, id(5));
}

#[test]
fn scores_are_exact_cosines_best_first() {
    let mut rag = rag(8, 3);
    let s = rag.create_scope();
    rag.grant(s, &ids(1..=8)).unwrap();
    rag.load(s, &ids(1..=8)).unwrap();
    let q = vector(99, DIM as usize);
    let hits = rag.search(s, &q, 24).unwrap();
    assert_eq!(hits.len(), 24);
    for h in &hits {
        let n = h.doc.as_u128() as u64;
        let expected = cosine(&q, &vector(n << 16 | u64::from(h.chunk), DIM as usize));
        assert!(
            (h.score - expected).abs() < 1e-5,
            "{} vs {expected}",
            h.score
        );
        assert_eq!(h.text, format!("doc {n} chunk {}", h.chunk));
    }
    assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
}

#[test]
fn loading_needs_access_and_revoking_unloads() {
    let mut rag = rag(3, 1);
    let s = rag.create_scope();
    rag.grant(s, &[id(1)]).unwrap();
    assert_eq!(
        rag.load(s, &[id(1), id(2)]),
        Err(Error::NotAccessible(id(2)))
    );
    assert!(!rag.is_loaded(s, id(1)).unwrap(), "refused as a whole");
    rag.load(s, &[id(1)]).unwrap();
    rag.revoke(s, &[id(1)]).unwrap();
    assert!(!rag.is_loaded(s, id(1)).unwrap());
    assert!(
        rag.search(s, &vector(1 << 16, DIM as usize), 5)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn granting_an_unknown_document_grants_nothing() {
    let mut rag = rag(2, 1);
    let s = rag.create_scope();
    assert_eq!(
        rag.grant(s, &[id(1), id(42)]),
        Err(Error::UnknownDocument(id(42)))
    );
    assert!(!rag.is_accessible(s, id(1)).unwrap());
}

#[test]
fn a_dropped_scope_releases_its_documents_and_its_handle() {
    let mut rag = rag(2, 1);
    let s = rag.create_scope();
    rag.grant(s, &ids(1..=2)).unwrap();
    rag.load(s, &ids(1..=2)).unwrap();
    assert!(rag.memory().held > 0);
    rag.drop_scope(s).unwrap();
    assert_eq!(rag.memory().held, 0);
    let reused = rag.create_scope();
    assert_eq!(
        rag.search(s, &vector(1, DIM as usize), 1),
        Err(Error::UnknownScope)
    );
    assert!(
        rag.search(reused, &vector(1, DIM as usize), 1)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_document_two_scopes_load_is_held_once() {
    let mut rag = rag(1, 4);
    let a = rag.create_scope();
    let b = rag.create_scope();
    for s in [a, b] {
        rag.grant(s, &[id(1)]).unwrap();
        rag.load(s, &[id(1)]).unwrap();
    }
    let one = rag.resident_bytes(id(1)).unwrap();
    assert_eq!(rag.memory().used, one + rag.memory().shared);
    rag.unload(a, &[id(1)]).unwrap();
    assert_eq!(rag.memory().held, one, "b still holds it");
}

#[test]
fn over_budget_evicts_the_least_recently_released_and_never_a_held_one() {
    let mut rag = rag(4, 2);
    let s = rag.create_scope();
    rag.grant(s, &ids(1..=4)).unwrap();
    rag.load(s, &ids(1..=4)).unwrap();
    let cost: Vec<usize> = ids(1..=4)
        .iter()
        .map(|&d| rag.resident_bytes(d).unwrap())
        .collect();
    // 3 takes the room 2 leaves: their texts are as long.
    assert_eq!(cost[1], cost[2]);
    rag.unload(s, &ids(1..=4)).unwrap();
    rag.set_budget(0); // evicts every cached document
    rag.set_budget(usize::MAX);

    // A budget that 1 and 2 fill, the word index they share included.
    rag.load(s, &[id(1)]).unwrap();
    rag.load(s, &[id(2)]).unwrap();
    let budget = rag.memory().used;
    rag.set_budget(budget);
    rag.unload(s, &[id(2)]).unwrap(); // cached
    rag.load(s, &[id(3)]).unwrap(); // evicts 2, not 1 (held)
    assert!(rag.resident_bytes(id(1)).is_some());
    assert!(rag.resident_bytes(id(2)).is_none());

    // 1 and 3 are held: nothing can make room for 4.
    let used = rag.memory().used;
    let Err(Error::OverBudget { needed, available }) = rag.load(s, &[id(4)]) else {
        panic!("4 loaded with 1 and 3 held");
    };
    assert!(needed >= cost[3], "{needed} for a document of {}", cost[3]);
    assert_eq!(available, budget - used);
    assert!(rag.memory().used <= rag.memory().budget);
}

#[test]
fn a_batch_that_runs_over_budget_loads_nothing() {
    let mut rag = rag(3, 2);
    let s = rag.create_scope();
    rag.grant(s, &ids(1..=3)).unwrap();
    rag.load(s, &[id(1)]).unwrap();
    rag.set_budget(2 * rag.resident_bytes(id(1)).unwrap());
    rag.unload(s, &[id(1)]).unwrap();
    assert!(matches!(
        rag.load(s, &ids(1..=3)),
        Err(Error::OverBudget { .. })
    ));
    for d in ids(1..=3) {
        assert!(!rag.is_loaded(s, d).unwrap());
    }
}

#[test]
fn a_query_of_the_wrong_shape_is_refused() {
    let mut rag = rag(1, 1);
    let s = rag.create_scope();
    assert_eq!(
        rag.search(s, &[1.0; 3], 1),
        Err(Error::DimensionMismatch {
            expected: DIM as usize,
            found: 3
        })
    );
    assert_eq!(
        rag.search(s, &[0.0; DIM as usize], 1),
        Err(Error::InvalidQuery)
    );
}

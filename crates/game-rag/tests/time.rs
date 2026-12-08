//! Retrieval at a moment of the story (ADR
//! *what-has-not-happened-is-not-retrieved*): what has not begun is not
//! retrieved by any path, what has ended is retrieved as past, and a query
//! without a `now` filters nothing.

// Scores compared here are exact by construction (0, 1 and halves).
#![allow(clippy::float_cmp)]

mod common;

use common::{id, meta, model};
use game_rag::{
    ChunkInput, DocId, Error, Explanation, Pack, PackWriter, Query, Rag, ScopeId, Scorer, Valid,
    Weights,
};
use proptest::prelude::*;

const DIM: usize = 8;
const DIM_U32: u32 = 8;

fn axis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

fn valid(from: Option<i64>, to: Option<i64>) -> Valid {
    Valid { from, to }
}

fn chunk(text: &str, vector: Vec<f32>, valid: Valid) -> ChunkInput {
    ChunkInput {
        text: text.into(),
        vector,
        valid,
    }
}

/// Documents `(n, links, chunks)`, all granted, those in `load` loaded.
fn setup(docs: Vec<(u128, Vec<u128>, Vec<ChunkInput>)>, load: &[u128]) -> (Rag, ScopeId) {
    let mut w = PackWriter::new(model(DIM_U32), "en-US");
    let mut all = Vec::new();
    for (n, links, chunks) in docs {
        let mut m = meta(n);
        m.links = links.into_iter().map(id).collect();
        w.add(m, chunks).unwrap();
        all.push(id(n));
    }
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(w.finish()).unwrap())
        .unwrap();
    let s = rag.create_scope();
    rag.grant(s, &all).unwrap();
    rag.load(s, &load.iter().map(|&n| id(n)).collect::<Vec<_>>())
        .unwrap();
    (rag, s)
}

fn dense_only() -> Weights {
    Weights {
        dense: 1.0,
        lexical: 0.0,
        importance: 0.0,
        story: 0.0,
        novelty: 0.0,
        boost: 0.0,
        link: 0.0,
        backlink: 0.0,
        unreached_threshold: -1.0,
        ..Weights::default()
    }
}

fn hits(rag: &Rag, s: ScopeId, q: &Query<'_>) -> Vec<(DocId, u32)> {
    rag.retrieve(s, q)
        .unwrap()
        .hits
        .iter()
        .map(|h| (h.doc, h.chunk))
        .collect()
}

#[test]
fn a_chunk_that_has_not_begun_is_not_retrieved_at_now() {
    let (rag, s) = setup(
        vec![(
            1,
            vec![],
            vec![
                chunk("the new king", axis(0), valid(Some(100), None)),
                chunk("the old king", axis(1), valid(None, None)),
            ],
        )],
        &[1],
    );
    let q = axis(0);
    let w = dense_only();
    let at = |now| Query {
        embedding: &q,
        k: 5,
        now,
        weights: Some(&w),
        ..Query::default()
    };
    assert_eq!(hits(&rag, s, &at(Some(99))), vec![(id(1), 1)]);
    assert_eq!(
        hits(&rag, s, &at(Some(100))),
        vec![(id(1), 0), (id(1), 1)],
        "a chunk has begun at its `from`"
    );
    assert_eq!(
        hits(&rag, s, &at(None)),
        vec![(id(1), 0), (id(1), 1)],
        "no `now` filters nothing"
    );
}

#[test]
fn bm25_brings_in_no_chunk_that_has_not_begun() {
    let (rag, s) = setup(
        vec![
            (
                1,
                vec![],
                vec![chunk("starsilver", axis(1), valid(Some(100), None))],
            ),
            (
                2,
                vec![],
                vec![chunk("the mill", axis(0), valid(None, None))],
            ),
        ],
        &[1, 2],
    );
    let q = axis(0);
    let w = Weights {
        lexical: 1.0,
        lexical_coverage: 0.0,
        ..dense_only()
    };
    let at = |now| Query {
        text: "starsilver",
        embedding: &q,
        k: 5,
        now,
        weights: Some(&w),
        ..Query::default()
    };
    assert_eq!(hits(&rag, s, &at(Some(50))), vec![(id(2), 0)]);
    assert_eq!(hits(&rag, s, &at(None))[0], (id(1), 0));
}

#[test]
fn a_link_brings_in_the_best_chunk_that_has_begun_or_nothing() {
    // 3 is the second-best on its own, below what a link at 0.9 brings.
    let near: Vec<f32> = axis(0).iter().zip(axis(1)).map(|(a, b)| a + b).collect();
    let docs = |second: Valid| {
        let near = near.clone();
        vec![
            (1, vec![2], vec![chunk("a", axis(0), valid(None, None))]),
            (
                2,
                vec![],
                vec![
                    chunk("b", axis(0), valid(Some(100), None)),
                    chunk("c", axis(2), second),
                ],
            ),
            (3, vec![], vec![chunk("d", near, valid(None, None))]),
        ]
    };
    let q = axis(0);
    let w = Weights {
        link: 0.9,
        ..dense_only()
    };
    let ask = Query {
        embedding: &q,
        k: 2,
        now: Some(50),
        weights: Some(&w),
        ..Query::default()
    };

    let (rag, s) = setup(docs(valid(None, None)), &[1, 2, 3]);
    let r = rag.retrieve(s, &ask).unwrap();
    assert_eq!((r.hits[1].doc, r.hits[1].chunk), (id(2), 1));
    assert_eq!(r.hits[1].explanation.linked_from, Some(id(1)));

    let (rag, s) = setup(docs(valid(Some(60), None)), &[1, 2, 3]);
    assert_eq!(
        hits(&rag, s, &ask),
        vec![(id(1), 0), (id(3), 0)],
        "a linked document with nothing begun is not followed"
    );
}

#[test]
fn a_document_is_unreached_once_any_of_its_chunks_has_begun() {
    let (rag, s) = setup(
        vec![
            (1, vec![], vec![chunk("a", axis(0), valid(Some(100), None))]),
            (
                2,
                vec![],
                vec![
                    chunk("b", axis(0), valid(Some(100), None)),
                    chunk("c", axis(1), valid(Some(40), None)),
                ],
            ),
            (3, vec![], vec![chunk("d", axis(0), valid(None, None))]),
        ],
        &[3],
    );
    let q = axis(0);
    let w = dense_only();
    let at = |now| {
        let mut u: Vec<DocId> = rag
            .retrieve(
                s,
                &Query {
                    embedding: &q,
                    now,
                    weights: Some(&w),
                    unreached: 5,
                    ..Query::default()
                },
            )
            .unwrap()
            .unreached
            .iter()
            .map(|u| u.doc)
            .collect();
        u.sort();
        u
    };
    assert_eq!(at(Some(50)), vec![id(2)]);
    assert_eq!(at(Some(39)), Vec::<DocId>::new());
    assert_eq!(at(None), vec![id(1), id(2)]);
}

#[test]
fn a_chunk_that_has_ended_is_retrieved_as_past_with_its_interval() {
    let (rag, s) = setup(
        vec![(
            1,
            vec![],
            vec![
                chunk("the old king", axis(0), valid(Some(10), Some(100))),
                chunk("the land", axis(0), valid(None, None)),
            ],
        )],
        &[1],
    );
    let q = axis(0);
    let w = dense_only();
    let at = |now| {
        let r = rag
            .retrieve(
                s,
                &Query {
                    embedding: &q,
                    k: 5,
                    now,
                    weights: Some(&w),
                    ..Query::default()
                },
            )
            .unwrap();
        r.hits
            .iter()
            .map(|h| (h.chunk, h.explanation.ended, h.valid))
            .collect::<Vec<_>>()
    };
    let old = valid(Some(10), Some(100));
    let always = valid(None, None);
    assert_eq!(at(Some(100)), vec![(0, true, old), (1, false, always)]);
    assert_eq!(at(Some(99)), vec![(0, false, old), (1, false, always)]);
    assert_eq!(at(None), vec![(0, false, old), (1, false, always)]);
    assert_eq!(
        at(Some(i64::MAX)),
        vec![(0, true, old), (1, false, always)],
        "an open end never ends"
    );
}

#[test]
fn an_ended_chunk_ranks_below_an_equal_current_one() {
    // Equal in everything but the interval; the ended one has the lower
    // slot, so it would win the tie.
    let (rag, s) = setup(
        vec![
            (
                1,
                vec![],
                vec![chunk("king", axis(0), valid(None, Some(100)))],
            ),
            (2, vec![], vec![chunk("king", axis(0), valid(None, None))]),
        ],
        &[1, 2],
    );
    let q = axis(0);
    let at = |ended| {
        let w = Weights {
            ended,
            ..dense_only()
        };
        hits(
            &rag,
            s,
            &Query {
                embedding: &q,
                k: 2,
                now: Some(200),
                weights: Some(&w),
                ..Query::default()
            },
        )
    };
    assert_eq!(at(1.0), vec![(id(1), 0), (id(2), 0)]);
    assert_eq!(
        at(Weights::default().ended),
        at(1.0),
        "by default an ended chunk ranks as a current one"
    );
    assert_eq!(at(0.5), vec![(id(2), 0), (id(1), 0)]);
}

#[test]
fn the_ended_factor_sinks_a_score_whatever_its_sign() {
    let w = Weights {
        ended: 0.5,
        ..dense_only()
    };
    let up = Explanation {
        dense_norm: 1.0,
        ended: true,
        ..Explanation::default()
    };
    assert_eq!(w.score(&up), 0.5);
    let w = Weights { novelty: 1.0, ..w };
    let down = Explanation {
        novelty: 1.0,
        ended: true,
        ..Explanation::default()
    };
    assert_eq!(w.score(&down), -1.5);
    assert_eq!(
        w.score(&Explanation {
            ended: false,
            ..down
        }),
        -1.0
    );
}

#[test]
fn a_plain_search_filters_nothing() {
    let (rag, s) = setup(
        vec![(1, vec![], vec![chunk("a", axis(0), valid(Some(100), None))])],
        &[1],
    );
    assert_eq!(rag.search(s, &axis(0), 5).unwrap().len(), 1);
}

#[test]
fn an_interval_must_begin_before_it_ends() {
    for bad in [valid(Some(5), Some(5)), valid(Some(6), Some(5))] {
        let mut w = PackWriter::new(model(DIM_U32), "en-US");
        assert_eq!(
            w.add(meta(1), vec![chunk("a", axis(0), bad)]),
            Err(Error::InvalidInterval(id(1)))
        );
    }
    let mut w = PackWriter::new(model(DIM_U32), "en-US");
    w.add(meta(1), vec![chunk("a", axis(0), valid(Some(5), Some(6)))])
        .unwrap();
}

#[test]
fn a_pack_whose_interval_does_not_begin_before_it_ends_is_corrupt() {
    let (from, to) = (0x0123_4567_89ab_cdef_i64, 0x0123_4567_89ab_cdf0_i64);
    let mut w = PackWriter::new(model(DIM_U32), "en-US");
    w.add(
        meta(1),
        vec![chunk("a", axis(0), valid(Some(from), Some(to)))],
    )
    .unwrap();
    let mut bytes = w.finish();
    let at = bytes
        .windows(16)
        .position(|b| b[..8] == from.to_le_bytes() && b[8..] == to.to_le_bytes())
        .expect("the interval is in the body");
    bytes[at + 8..at + 16].copy_from_slice(&from.to_le_bytes());
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(bytes).unwrap()).unwrap();
    let s = rag.create_scope();
    rag.grant(s, &[id(1)]).unwrap();
    assert!(matches!(rag.load(s, &[id(1)]), Err(Error::Corrupt(_))));
}

fn interval() -> impl Strategy<Value = Valid> {
    (prop::option::of(0i64..10), prop::option::of(1i64..6)).prop_map(|(from, len)| Valid {
        from,
        to: len.map(|l| from.unwrap_or(0) + l),
    })
}

proptest! {
    /// Whatever the intervals, links and `now`: no hit has begun after
    /// `now`, no unreached document is one with nothing begun, and every
    /// hit says whether it has ended.
    #[test]
    fn nothing_that_has_not_begun_is_retrieved(
        docs in prop::collection::vec(
            (prop::collection::vec((0usize..DIM, interval()), 1..4),
             prop::collection::vec(1u128..=6, 0..3)),
            6,
        ),
        loaded in prop::collection::vec(any::<bool>(), 6),
        now in 0i64..12,
        q in 0usize..DIM,
    ) {
        let begins: Vec<Option<i64>> = docs
            .iter()
            .map(|(chunks, _)| chunks.iter().map(|(_, v)| v.from).min().flatten())
            .collect();
        let (rag, s) = setup(
            docs.into_iter()
                .zip(1..)
                .map(|((chunks, links), n)| {
                    (n, links, chunks.into_iter().map(|(a, v)| chunk("x", axis(a), v)).collect())
                })
                .collect(),
            &(1..=6).filter(|&n| loaded[n as usize - 1]).collect::<Vec<_>>(),
        );
        let q = axis(q);
        let w = Weights { link: 0.9, backlink: 0.9, lexical_coverage: 0.0, ..dense_only() };
        let r = rag
            .retrieve(s, &Query {
                text: "x",
                embedding: &q,
                k: 20,
                now: Some(now),
                weights: Some(&w),
                unreached: 6,
                ..Query::default()
            })
            .unwrap();
        for h in &r.hits {
            prop_assert!(h.valid.from.is_none_or(|f| f <= now), "{h:?}");
            prop_assert_eq!(h.explanation.ended, h.valid.to.is_some_and(|t| t <= now));
        }
        for u in &r.unreached {
            let n = (1..=6u128).position(|n| id(n) == u.doc).unwrap();
            prop_assert!(begins[n].is_none_or(|b| b <= now), "{u:?}");
        }
    }
}

//! Retrieval's scoring, one term at a time, and the rules it may not break:
//! hits only from the loaded set, unreached only from the accessible one,
//! and no statistic taken from a document the scope cannot see.

// Story, novelty and boost terms compared here are exact by construction
// (0, 1, or the host's own value passed through).
#![allow(clippy::float_cmp)]

mod common;

use common::{id, meta, model};
use game_rag::{
    ChunkInput, DocId, DocumentMeta, Explanation, Pack, PackWriter, Query, Rag, ScopeId, Scorer,
    Valid, Weights,
};

const DIM: usize = 8;
const DIM_U32: u32 = 8;

fn axis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

fn mix(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(x, y)| x * (1.0 - t) + y * t)
        .collect()
}

/// One single-chunk document.
struct Doc {
    meta: DocumentMeta,
    text: String,
    vector: Vec<f32>,
}

fn doc(n: u128, text: &str, vector: Vec<f32>) -> Doc {
    Doc {
        meta: meta(n),
        text: text.into(),
        vector,
    }
}

/// A runtime with `docs` open, a scope granted `access` and loaded `load`.
fn setup(docs: Vec<Doc>, access: &[u128], load: &[u128]) -> (Rag, ScopeId) {
    let mut w = PackWriter::new(model(DIM_U32), "en-US");
    for d in docs {
        w.add(
            d.meta,
            vec![ChunkInput {
                text: d.text,
                vector: d.vector,
                valid: Valid::default(),
            }],
        )
        .unwrap();
    }
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(w.finish()).unwrap())
        .unwrap();
    let s = rag.create_scope();
    rag.grant(s, &access.iter().map(|&n| id(n)).collect::<Vec<_>>())
        .unwrap();
    rag.load(s, &load.iter().map(|&n| id(n)).collect::<Vec<_>>())
        .unwrap();
    (rag, s)
}

fn docs_of(rag: &Rag, s: ScopeId, q: &Query<'_>) -> Vec<DocId> {
    rag.retrieve(s, q)
        .unwrap()
        .hits
        .iter()
        .map(|h| h.doc)
        .collect()
}

fn only(f: impl FnOnce(&mut Weights)) -> Weights {
    let mut w = Weights {
        dense: 0.0,
        lexical: 0.0,
        importance: 0.0,
        story: 0.0,
        novelty: 0.0,
        boost: 0.0,
        link: 0.0,
        ..Weights::default()
    };
    f(&mut w);
    w
}

#[test]
fn a_rare_word_reaches_its_chunk_when_the_vectors_do_not() {
    // Forty documents closer to the query than the one that names it: it is
    // outside the dense candidates, so only BM25 can bring it in.
    let mut docs: Vec<Doc> = (2..=41)
        .map(|n| doc(n, "the old mill road", mix(&axis(0), &axis(1), 0.1)))
        .collect();
    docs.push(doc(1, "the starsilver ingot", axis(2)));
    let all: Vec<u128> = (1..=41).collect();
    let (rag, s) = setup(docs, &all, &all);
    let q = axis(0);
    let lexical = only(|w| w.lexical = 1.0);
    let ask = Query {
        text: "starsilver",
        embedding: &q,
        k: 1,
        weights: Some(&lexical),
        ..Query::default()
    };
    let r = rag.retrieve(s, &ask).unwrap();
    assert_eq!(r.hits[0].doc, id(1));
    assert!(r.hits[0].explanation.lexical > 0.0);
    // With the default weights the vectors still dominate.
    let default = Query {
        weights: None,
        ..ask
    };
    assert_ne!(docs_of(&rag, s, &default)[0], id(1));
}

#[test]
fn bm25_brings_its_best_candidates_and_no_more() {
    // Forty documents fill the dense candidates without the query's word.
    // Thirty-three others hold it once, in ever longer chunks, so BM25 ranks
    // them in order: with k = 1 it brings 32, and the 33rd, important
    // enough to win if it joined, must stay out.
    let mut docs: Vec<Doc> = (1..=40)
        .map(|n| doc(n, "the old mill road", mix(&axis(0), &axis(1), 0.1)))
        .collect();
    for i in 0..33 {
        let filler = " x".repeat(i);
        docs.push(doc(100 + i as u128, &format!("ore{filler}"), axis(2)));
    }
    docs.last_mut().unwrap().meta.importance = 5.0;
    let all: Vec<u128> = (1..=40).chain(100..133).collect();
    let (rag, s) = setup(docs, &all, &all);
    let q = axis(0);
    let weights = only(|w| {
        w.importance = 1.0;
        w.lexical = 0.1;
    });
    let ask = Query {
        text: "ore",
        embedding: &q,
        k: 1,
        weights: Some(&weights),
        ..Query::default()
    };
    assert_eq!(docs_of(&rag, s, &ask), vec![id(100)]);
}

#[test]
fn a_chunk_is_not_scored_for_the_words_of_the_one_evicted_from_its_slot() {
    let docs = vec![
        doc(1, "the starsilver ingot", axis(0)),
        doc(2, "the old mill", axis(0)),
    ];
    let (mut rag, s) = setup(docs, &[1, 2], &[1]);
    rag.unload(s, &[id(1)]).unwrap();
    rag.set_budget(0); // evicts 1, freeing its slot
    rag.set_budget(usize::MAX);
    rag.load(s, &[id(2)]).unwrap(); // into that slot
    let q = axis(0);
    let lexical = only(|w| w.lexical = 1.0);
    let ask = Query {
        text: "starsilver mill",
        embedding: &q,
        k: 1,
        weights: Some(&lexical),
        ..Query::default()
    };
    let r = rag.retrieve(s, &ask).unwrap();
    assert_eq!(r.hits[0].doc, id(2));
    // One of the two words, "mill", is in what the scope has loaded.
    assert_eq!(r.hits[0].explanation.coverage, 0.5);
    let only_mill = Query {
        text: "mill",
        ..ask
    };
    let mill = rag.retrieve(s, &only_mill).unwrap().hits[0]
        .explanation
        .lexical;
    assert_eq!(r.hits[0].explanation.lexical, mill);
}

#[test]
fn a_chunk_keeps_its_words_when_its_neighbours_come_and_go() {
    // 3 takes the slot 1 left, before 2's; evicting 2 then must take 2's
    // words out of the index and leave 3's.
    let docs = vec![
        doc(1, "the ore", axis(0)),
        doc(2, "the ore", axis(0)),
        doc(3, "an ore", axis(0)),
    ];
    let (mut rag, s) = setup(docs, &[1, 2, 3], &[1, 2]);
    rag.unload(s, &[id(1)]).unwrap();
    rag.set_budget(0);
    rag.set_budget(usize::MAX);
    rag.load(s, &[id(3)]).unwrap();
    rag.unload(s, &[id(2)]).unwrap();
    rag.set_budget(0);
    rag.set_budget(usize::MAX);
    let q = axis(0);
    let lexical = only(|w| w.lexical = 1.0);
    let ask = Query {
        text: "ore",
        embedding: &q,
        k: 1,
        weights: Some(&lexical),
        ..Query::default()
    };
    let r = rag.retrieve(s, &ask).unwrap();
    assert_eq!(r.hits[0].doc, id(3));
    assert!(r.hits[0].explanation.lexical > 0.0);
}

#[test]
fn a_score_is_its_scorers_verdict_on_its_explanation() {
    #[derive(Debug)]
    struct ImportanceOnly;
    impl Scorer for ImportanceOnly {
        fn score(&self, t: &Explanation) -> f32 {
            t.importance
        }
    }
    let mut docs = vec![
        doc(1, "a", axis(0)),
        doc(2, "b", mix(&axis(0), &axis(1), 0.5)),
        doc(3, "c", axis(1)),
    ];
    docs[2].meta.importance = 3.0;
    docs[1].meta.importance = 1.0;
    let (rag, s) = setup(docs, &[1, 2, 3], &[1, 2, 3]);
    let q = axis(0);
    let ask = Query {
        text: "a",
        embedding: &q,
        k: 3,
        ..Query::default()
    };
    for h in rag.retrieve(s, &ask).unwrap().hits {
        assert!((h.score - Weights::default().score(&h.explanation)).abs() < 1e-6);
    }
    let custom = Query {
        scorer: Some(&ImportanceOnly),
        ..ask
    };
    assert_eq!(docs_of(&rag, s, &custom), vec![id(3), id(2), id(1)]);
}

#[test]
fn story_time_prefers_the_recent_past_and_not_the_future() {
    let mut docs: Vec<Doc> = (1..=3).map(|n| doc(n, "x", axis(0))).collect();
    docs[0].meta.story_time = Some(50);
    docs[1].meta.story_time = Some(90);
    docs[2].meta.story_time = Some(110); // after "now"
    let (rag, s) = setup(docs, &[1, 2, 3], &[1, 2, 3]);
    let q = axis(0);
    let w = only(|w| w.story = 1.0);
    let ask = Query {
        embedding: &q,
        k: 3,
        now: Some(100),
        weights: Some(&w),
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    assert_eq!(
        hits.iter().map(|h| h.doc).collect::<Vec<_>>(),
        vec![id(2), id(1), id(3)]
    );
    assert!((hits[0].explanation.story - 0.5f32.powf(0.1)).abs() < 1e-6);
    assert_eq!(hits[2].explanation.story, 0.0);
}

#[test]
fn what_a_scope_was_just_given_ranks_lower_until_reset() {
    let (mut rag, s) = setup(
        vec![doc(1, "x", axis(0)), doc(2, "x", axis(0))],
        &[1, 2],
        &[1, 2],
    );
    let q = axis(0);
    let ask = Query {
        embedding: &q,
        k: 2,
        ..Query::default()
    };
    let first = docs_of(&rag, s, &ask)[0];
    rag.mark_used(s, &[(first, 0)]).unwrap();
    let r = rag.retrieve(s, &ask).unwrap();
    assert_ne!(r.hits[0].doc, first);
    assert_eq!(r.hits[1].explanation.novelty, 1.0);
    rag.reset_novelty(s).unwrap();
    assert_eq!(docs_of(&rag, s, &ask)[0], first);
}

#[test]
fn a_host_boost_says_what_matters_now() {
    let (rag, s) = setup(
        vec![doc(1, "x", axis(0)), doc(2, "x", axis(1))],
        &[1, 2],
        &[1, 2],
    );
    let q = axis(0);
    let boosts = [(id(2), 2.0)];
    let ask = Query {
        embedding: &q,
        k: 2,
        boosts: &boosts,
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    assert_eq!(hits[0].doc, id(2));
    assert_eq!(hits[0].explanation.boost, 2.0);
}

#[test]
fn a_hit_pulls_in_what_it_links_to_but_only_if_loaded() {
    let mut docs = vec![
        doc(1, "x", axis(0)),
        doc(2, "x", axis(1)),
        doc(3, "x", axis(1)),
        doc(4, "x", mix(&axis(0), &axis(1), 0.5)),
    ];
    docs[0].meta.links = vec![id(2), id(3)];
    // 3 is accessible but not loaded: the link must not reach it.
    let (rag, s) = setup(docs, &[1, 2, 3, 4], &[1, 2, 4]);
    let q = axis(0);
    let w = Weights {
        link: 0.9,
        ..Weights::default()
    };
    let ask = Query {
        embedding: &q,
        k: 2,
        weights: Some(&w),
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    assert_eq!(
        hits.iter().map(|h| h.doc).collect::<Vec<_>>(),
        vec![id(1), id(2)]
    );
    assert_eq!(hits[1].explanation.linked_from, Some(id(1)));
    let off = Weights { link: 0.0, ..w };
    let ask = Query {
        weights: Some(&off),
        ..ask
    };
    assert_eq!(docs_of(&rag, s, &ask), vec![id(1), id(4)]);
}

#[test]
fn a_hit_brings_only_its_link_most_similar_to_the_query() {
    // On their own, 5, 6 and 7 rank after 1 and fill the top 4, with 3 the
    // closest of the rest.
    let mut docs = vec![
        doc(1, "x", axis(0)),
        doc(2, "x", axis(1)),
        doc(3, "x", mix(&axis(0), &axis(1), 0.7)),
        doc(4, "x", axis(2)),
        doc(5, "x", mix(&axis(0), &axis(2), 0.5)),
        doc(6, "x", mix(&axis(0), &axis(2), 0.6)),
        doc(7, "x", mix(&axis(0), &axis(2), 0.65)),
    ];
    // 1's links would all join at 0.9 of its score, above 5, 6 and 7.
    docs[0].meta.links = vec![id(2), id(3), id(4)];
    docs[4].meta.links = vec![id(3), id(2)];
    let all = [1, 2, 3, 4, 5, 6, 7];
    let (rag, s) = setup(docs, &all, &all);
    let q = axis(0);
    let w = only(|w| {
        w.dense = 1.0;
        w.link = 0.9;
    });
    let ask = Query {
        embedding: &q,
        k: 4,
        weights: Some(&w),
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    // 1 brings 3, its most similar link, not 2, its first; 5 then brings
    // 2, which 1 left free, since 3 is already in.
    assert_eq!(
        hits.iter()
            .map(|h| (h.doc, h.explanation.linked_from))
            .collect::<Vec<_>>(),
        vec![
            (id(1), None),
            (id(3), Some(id(1))),
            (id(5), None),
            (id(2), Some(id(5))),
        ]
    );
}

#[test]
fn a_hit_pulls_in_what_links_to_it_when_backlinks_are_on() {
    let mut docs = vec![
        doc(1, "x", axis(1)),
        doc(2, "x", axis(0)),
        doc(3, "x", mix(&axis(0), &axis(1), 0.5)),
        doc(4, "x", axis(1)),
    ];
    // 1 and 4 link to 2; 4 is accessible but not loaded.
    docs[0].meta.links = vec![id(2)];
    docs[3].meta.links = vec![id(2)];
    let (rag, s) = setup(docs, &[1, 2, 3, 4], &[1, 2, 3]);
    let q = axis(0);
    let back = only(|w| {
        w.dense = 1.0;
        w.backlink = 0.9;
    });
    let ask = Query {
        embedding: &q,
        k: 2,
        weights: Some(&back),
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    assert_eq!(
        hits.iter().map(|h| h.doc).collect::<Vec<_>>(),
        vec![id(2), id(1)]
    );
    assert_eq!(hits[1].explanation.linked_from, Some(id(2)));
    // Forward links alone do not follow 1's link backwards.
    let forward = Weights {
        backlink: 0.0,
        link: 0.9,
        ..back
    };
    let ask = Query {
        weights: Some(&forward),
        ..ask
    };
    assert_eq!(docs_of(&rag, s, &ask), vec![id(2), id(3)]);
}

#[test]
fn bm25_is_left_out_when_the_loaded_text_has_few_of_the_querys_words() {
    // An Italian question over English text: of its eight words, only the
    // borrowed "road" occurs, in a document the vectors do not favour.
    let docs = vec![doc(1, "x", axis(0)), doc(2, "the road", axis(1))];
    let (rag, s) = setup(docs, &[1, 2], &[1, 2]);
    let q = axis(0);
    let w = only(|w| {
        w.dense = 0.3;
        w.lexical = 0.7;
        w.lexical_coverage = 0.15;
    });
    let ask = Query {
        text: "dove porta la vecchia strada del mulino road",
        embedding: &q,
        k: 2,
        weights: Some(&w),
        ..Query::default()
    };
    let hits = rag.retrieve(s, &ask).unwrap().hits;
    assert_eq!(hits[0].doc, id(1));
    let road = hits.iter().find(|h| h.doc == id(2)).unwrap();
    assert_eq!(road.explanation.coverage, 0.125);
    assert!(road.explanation.lexical > 0.0);
    assert_eq!(road.explanation.lexical_norm, 0.0);
    // Ungated, the one shared word outweighs the vectors.
    let ungated = Weights {
        lexical_coverage: 0.0,
        ..w
    };
    let ask = Query {
        weights: Some(&ungated),
        ..ask
    };
    assert_eq!(docs_of(&rag, s, &ask)[0], id(2));
    // Half its words in the text: BM25 counts in full.
    let ask = Query {
        text: "the road",
        weights: Some(&w),
        ..ask
    };
    assert_eq!(docs_of(&rag, s, &ask)[0], id(2));
}

#[test]
fn unreached_documents_are_accessible_relevant_and_not_loaded() {
    let docs = vec![
        doc(1, "x", axis(0)),
        doc(2, "x", axis(0)),
        doc(3, "x", axis(0)),
        doc(4, "x", axis(1)),
    ];
    // 1 loaded; 2 and 4 accessible only; 3 not even accessible.
    let (rag, s) = setup(docs, &[1, 2, 4], &[1]);
    let q = axis(0);
    let ask = Query {
        embedding: &q,
        k: 5,
        unreached: 5,
        ..Query::default()
    };
    let r = rag.retrieve(s, &ask).unwrap();
    assert_eq!(
        r.hits.iter().map(|h| h.doc).collect::<Vec<_>>(),
        vec![id(1)]
    );
    assert_eq!(
        r.unreached.iter().map(|u| u.doc).collect::<Vec<_>>(),
        vec![id(2)],
        "4 is below the threshold"
    );
    assert!((r.unreached[0].similarity - 1.0).abs() < 1e-6);
}

#[test]
fn what_another_scope_loads_changes_nothing_here() {
    // BM25's statistics come from this scope's loaded set alone, so a
    // document it cannot see cannot shift its scores, even through IDF.
    let docs = vec![
        doc(1, "starsilver ore", axis(0)),
        doc(2, "the mill", axis(1)),
        doc(3, "starsilver starsilver", axis(2)),
    ];
    let (mut rag, a) = setup(docs, &[1, 2], &[1, 2]);
    let q = axis(0);
    let ask = Query {
        text: "starsilver mill",
        embedding: &q,
        k: 2,
        ..Query::default()
    };
    let before: Vec<(DocId, f32)> = rag
        .retrieve(a, &ask)
        .unwrap()
        .hits
        .iter()
        .map(|h| (h.doc, h.score))
        .collect();
    let b = rag.create_scope();
    rag.grant(b, &[id(3)]).unwrap();
    rag.load(b, &[id(3)]).unwrap();
    let after: Vec<(DocId, f32)> = rag
        .retrieve(a, &ask)
        .unwrap()
        .hits
        .iter()
        .map(|h| (h.doc, h.score))
        .collect();
    assert_eq!(before, after);
}

#[test]
fn a_link_does_not_reach_a_document_another_scope_loaded() {
    let mut docs = vec![
        doc(1, "x", axis(0)),
        doc(3, "x", axis(1)),
        doc(4, "x", mix(&axis(0), &axis(1), 0.5)),
    ];
    docs[0].meta.links = vec![id(3)];
    let (mut rag, s) = setup(docs, &[1, 3, 4], &[1, 4]);
    // 3 is resident in the pool, held by another scope, accessible here.
    let other = rag.create_scope();
    rag.grant(other, &[id(3)]).unwrap();
    rag.load(other, &[id(3)]).unwrap();
    let q = axis(0);
    let w = Weights {
        link: 0.9,
        ..Weights::default()
    };
    let ask = Query {
        embedding: &q,
        k: 2,
        weights: Some(&w),
        ..Query::default()
    };
    assert_eq!(docs_of(&rag, s, &ask), vec![id(1), id(4)]);
}

//! What must hold after *any* sequence of calls, not just the ones a test
//! author thought of (ADR *selection-is-by-document-id*):
//!
//! - no search returns a chunk its scope has not loaded, and so may not
//!   access (loading requires access; revoking unloads);
//! - every hit's score is the exact cosine, best first, and a search returns
//!   as many hits as the scope has loaded chunks, up to `k`;
//! - the pool's bytes are the sum of its resident documents' and of the
//!   word index they share, a load never leaves them over the budget, and
//!   eviction never removes a document a scope holds;
//! - BM25 scores every retrieved chunk as if computed afresh over what the
//!   scope has loaded, however documents came and went before.

// Test data is a handful of documents with ids under 2^16: none of its
// casts can truncate.
#![allow(clippy::cast_possible_truncation)]

mod common;

use std::collections::{HashMap, HashSet};

use common::{cosine, id, pack, vector};
use game_rag::{Error, Pack, Query, Rag, ScopeId, Weights};
use proptest::prelude::*;

const DIM: u32 = 8;
const DOCS: u128 = 10;
const SCOPES: usize = 3;

fn chunks(d: u128) -> usize {
    (d % 3 + 1) as usize
}

#[derive(Debug, Clone)]
enum Op {
    Grant(usize, Vec<u128>),
    Revoke(usize, Vec<u128>),
    Load(usize, Vec<u128>),
    Unload(usize, Vec<u128>),
    Drop(usize),
    Budget(usize),
    Search(usize, u64, usize),
}

fn docs() -> impl Strategy<Value = Vec<u128>> {
    prop::collection::vec(1..=DOCS, 0..4)
}

fn op() -> impl Strategy<Value = Op> {
    let scope = 0..SCOPES;
    prop_oneof![
        2 => (scope.clone(), docs()).prop_map(|(s, d)| Op::Grant(s, d)),
        1 => (scope.clone(), docs()).prop_map(|(s, d)| Op::Revoke(s, d)),
        3 => (scope.clone(), docs()).prop_map(|(s, d)| Op::Load(s, d)),
        1 => (scope.clone(), docs()).prop_map(|(s, d)| Op::Unload(s, d)),
        1 => scope.clone().prop_map(Op::Drop),
        1 => (1usize..12).prop_map(Op::Budget),
        3 => (scope, any::<u64>(), 1usize..20).prop_map(|(s, q, k)| Op::Search(s, q, k)),
    ]
}

/// BM25 for every chunk of `loaded`, from the documents' texts alone, as
/// game-rag's lexical module defines it: Lucene's IDF, k1 1.2, b 0.75.
fn bm25(loaded: &HashSet<u128>, query: &str) -> HashMap<(u128, u32), f32> {
    let texts: Vec<((u128, u32), Vec<String>)> = loaded
        .iter()
        .flat_map(|&d| {
            (0..chunks(d) as u32).map(move |c| {
                let words = format!("doc {d} chunk {c}")
                    .split(' ')
                    .map(str::to_owned)
                    .collect();
                ((d, c), words)
            })
        })
        .collect();
    let mut words: Vec<&str> = query.split(' ').collect();
    words.sort_unstable();
    words.dedup();
    let n = texts.len() as f32;
    let avg = texts.iter().map(|(_, w)| w.len()).sum::<usize>() as f32 / n;
    texts
        .iter()
        .map(|(key, chunk)| {
            let score = words
                .iter()
                .map(|w| {
                    let df = texts
                        .iter()
                        .filter(|(_, t)| t.iter().any(|x| x == w))
                        .count() as f32;
                    let tf = chunk.iter().filter(|x| x == w).count() as f32;
                    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                    idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * chunk.len() as f32 / avg))
                })
                .sum();
            (*key, score)
        })
        .collect()
}

/// What the test believes each scope holds, checked against the library.
#[derive(Default, Clone)]
struct Model {
    accessible: HashSet<u128>,
    loaded: HashSet<u128>,
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn invariants_hold_after_any_sequence(ops in prop::collection::vec(op(), 1..60)) {
        let mut rag = Rag::new();
        rag.open_pack(Pack::from_bytes(pack(DIM, DOCS, chunks)).unwrap()).unwrap();
        // Budgets are drawn in units of the largest document's cost.
        let unit = {
            let s = rag.create_scope();
            rag.grant(s, &[id(2)]).unwrap();
            rag.load(s, &[id(2)]).unwrap();
            let b = rag.resident_bytes(id(2)).unwrap();
            rag.drop_scope(s).unwrap();
            b
        };
        let mut budget = game_rag::DEFAULT_BUDGET;
        let mut scopes: Vec<ScopeId> = (0..SCOPES).map(|_| rag.create_scope()).collect();
        let mut model: Vec<Model> = vec![Model::default(); SCOPES];

        for op in ops {
            match op {
                Op::Grant(s, d) => {
                    rag.grant(scopes[s], &d.iter().map(|&n| id(n)).collect::<Vec<_>>()).unwrap();
                    model[s].accessible.extend(d);
                }
                Op::Revoke(s, d) => {
                    rag.revoke(scopes[s], &d.iter().map(|&n| id(n)).collect::<Vec<_>>()).unwrap();
                    for n in d {
                        model[s].accessible.remove(&n);
                        model[s].loaded.remove(&n);
                    }
                }
                Op::Load(s, d) => {
                    let ids: Vec<_> = d.iter().map(|&n| id(n)).collect();
                    let before = rag.memory().used;
                    match rag.load(scopes[s], &ids) {
                        Ok(()) => {
                            // A load that made anything resident did so
                            // within the budget, the index's growth included.
                            let after = rag.memory().used;
                            prop_assert!(after == before || after <= budget, "{after} over {budget}");
                            model[s].loaded.extend(d);
                        }
                        Err(Error::NotAccessible(x)) => {
                            prop_assert!(!model[s].accessible.contains(&x.as_u128()));
                        }
                        Err(Error::OverBudget { .. }) => {}
                        Err(e) => prop_assert!(false, "unexpected {e:?}"),
                    }
                }
                Op::Unload(s, d) => {
                    rag.unload(scopes[s], &d.iter().map(|&n| id(n)).collect::<Vec<_>>()).unwrap();
                    for n in d {
                        model[s].loaded.remove(&n);
                    }
                }
                Op::Drop(s) => {
                    rag.drop_scope(scopes[s]).unwrap();
                    prop_assert_eq!(rag.search(scopes[s], &vector(1, DIM as usize), 1), Err(Error::UnknownScope));
                    scopes[s] = rag.create_scope();
                    model[s] = Model::default();
                }
                Op::Budget(units) => {
                    budget = units * unit;
                    rag.set_budget(budget);
                }
                Op::Search(s, seed, k) => {
                    let q = vector(seed, DIM as usize);
                    let hits = rag.search(scopes[s], &q, k).unwrap();
                    let loaded_chunks: usize = model[s].loaded.iter().map(|&d| chunks(d)).sum();
                    prop_assert_eq!(hits.len(), k.min(loaded_chunks));
                    for h in &hits {
                        let d = h.doc.as_u128();
                        prop_assert!(model[s].loaded.contains(&d), "returned unloaded {d}");
                        prop_assert!(model[s].accessible.contains(&d), "returned inaccessible {d}");
                        let v = vector((d as u64) << 16 | u64::from(h.chunk), DIM as usize);
                        prop_assert!((h.score - cosine(&q, &v)).abs() < 1e-5);
                    }
                    prop_assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));

                    // The scored path, links and lexical candidates included,
                    // keeps to the same sets; unreached documents are
                    // accessible ones it has not loaded.
                    let text = format!("doc {} chunk", seed % 12);
                    let ask = Query { text: &text, embedding: &q, k, unreached: 10, ..Query::default() };
                    let weights = Weights { unreached_threshold: -1.0, ..Weights::default() };
                    let r = rag.retrieve(scopes[s], &Query { weights: Some(&weights), ..ask }).unwrap();
                    prop_assert_eq!(r.hits.len(), k.min(loaded_chunks));
                    let reference = bm25(&model[s].loaded, &text);
                    for h in &r.hits {
                        prop_assert!(model[s].loaded.contains(&h.doc.as_u128()), "retrieved unloaded {}", h.doc);
                        let want = reference[&(h.doc.as_u128(), h.chunk)];
                        prop_assert!((h.explanation.lexical - want).abs() < 1e-5, "BM25 {} for {want}", h.explanation.lexical);
                    }
                    let unreachable = model[s].accessible.difference(&model[s].loaded).count();
                    prop_assert_eq!(r.unreached.len(), unreachable.min(10));
                    for u in &r.unreached {
                        let d = u.doc.as_u128();
                        prop_assert!(model[s].accessible.contains(&d) && !model[s].loaded.contains(&d), "unreached {d}");
                    }
                }
            }

            // The library agrees with the model about every scope.
            for (s, m) in model.iter().enumerate() {
                for n in 1..=DOCS {
                    prop_assert_eq!(rag.is_accessible(scopes[s], id(n)).unwrap(), m.accessible.contains(&n));
                    prop_assert_eq!(rag.is_loaded(scopes[s], id(n)).unwrap(), m.loaded.contains(&n));
                }
            }
            // Bytes: used is the sum over resident documents; every held
            // document is resident; held bytes are the held documents'.
            let mut holders: HashMap<u128, usize> = HashMap::new();
            for m in &model {
                for &d in &m.loaded {
                    *holders.entry(d).or_default() += 1;
                }
            }
            let resident: usize = (1..=DOCS).filter_map(|n| rag.resident_bytes(id(n))).sum();
            prop_assert_eq!(rag.memory().used, resident + rag.memory().shared);
            let mut held = 0;
            for &d in holders.keys() {
                let bytes = rag.resident_bytes(id(d));
                prop_assert!(bytes.is_some(), "held document {d} was evicted");
                held += bytes.unwrap();
            }
            prop_assert_eq!(rag.memory().held, held);
        }
    }
}

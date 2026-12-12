//! Search latency over the pool: `cargo bench -p game-rag --bench retrieval`.
//!
//! The cases the vector-search spike measured
//! (`docs/research/vector-search/results/`): pools of 10k and 100k chunks of
//! 384 dimensions, 8 chunks per document, searched by a scope that loaded
//! all of them and by one that loaded 5%. A regression shows as a departure
//! from the spike's exact-i8 numbers on the same machine; re-scoring in f32
//! adds a little on top of them.
//!
//! Each document begins at a story time from 0 to 99, and `retrieve` is
//! also asked at 99, when all have begun, which is the time filter's own
//! cost, and at 50, when half have (ADR
//! *what-has-not-happened-is-not-retrieved*).
//!
//! The documents link to nothing, except in one case at 10k chunks where
//! each links to 30 of 300 hubs, as a wiki's pages do (UESP's have 31): the
//! hits then share most of their links, which link expansion must weigh
//! once a query, not once a hit (`docs/research/distractors`).

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use game_rag::{
    ChunkInput, DocId, DocumentMeta, ModelInfo, Pack, PackWriter, Query, Rag, ScopeId, Valid,
};

const DIM: usize = 384;
const DIM_U32: u32 = 384;
const CHUNKS_PER_DOC: usize = 8;

fn vector(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..DIM)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// `n` words from a 5000-word vocabulary, skewed so a few are common and
/// most are rare, as in prose.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // in [0, 5000]
fn words(seed: u64, n: usize) -> String {
    let v = vector(seed ^ 0xABCD);
    (0..n)
        .map(|i| {
            let x = (v[i % DIM] + 0.5).clamp(0.0, 1.0);
            format!("w{}", (x * x * x * 5000.0) as u32)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Links per document in the wiki-like case, and the hubs they point to.
const LINKS: usize = 30;
const HUBS: usize = 300;

/// A runtime holding `chunks` chunks, with one scope that loaded all of them
/// and one that loaded every twentieth document; with `linked`, each
/// document links to `LINKS` of the first `HUBS`.
fn setup(chunks: usize, linked: bool) -> (Rag, ScopeId, ScopeId) {
    let model = ModelInfo {
        id: "bench".into(),
        digest: "0".into(),
        dim: DIM_U32,
        query_prefix: String::new(),
        passage_prefix: String::new(),
    };
    let docs = chunks / CHUNKS_PER_DOC;
    let mut w = PackWriter::new(model, "en-US");
    let ids: Vec<DocId> = (0..docs as u128).map(DocId::from_u128).collect();
    for (d, &id) in ids.iter().enumerate() {
        let meta = DocumentMeta {
            id,
            title: String::new(),
            importance: 0.0,
            story_time: None,
            links: if linked {
                (0..LINKS).map(|j| ids[(d * 7 + j * 13) % HUBS]).collect()
            } else {
                vec![]
            },
            aliases: vec![],
        };
        let valid = Valid {
            from: Some(i64::try_from(d % 100).unwrap()),
            to: None,
        };
        let cs = (0..CHUNKS_PER_DOC)
            .map(|c| ChunkInput {
                text: words((d * CHUNKS_PER_DOC + c) as u64, 60),
                vector: vector((d * CHUNKS_PER_DOC + c) as u64),
                valid,
            })
            .collect();
        w.add(meta, cs).unwrap();
    }
    let mut rag = Rag::new();
    rag.set_budget(usize::MAX);
    rag.open_pack(Pack::from_bytes(w.finish()).unwrap())
        .unwrap();
    let all = rag.create_scope();
    rag.grant(all, &ids).unwrap();
    rag.load(all, &ids).unwrap();
    let few = rag.create_scope();
    let some: Vec<DocId> = ids.iter().step_by(20).copied().collect();
    // Everything accessible, 5% loaded: retrieve's unreached scan then
    // reads the other 95% of summaries, its worst case.
    rag.grant(few, &ids).unwrap();
    rag.load(few, &some).unwrap();
    (rag, all, few)
}

fn search(c: &mut Criterion) {
    let mut group = c.benchmark_group("search k=10");
    let queries: Vec<Vec<f32>> = (0..64).map(|i| vector(1_000_000 + i)).collect();
    for chunks in [10_000, 100_000] {
        let (rag, all, few) = setup(chunks, false);
        for (label, scope) in [("100%", all), ("5%", few)] {
            group.bench_with_input(BenchmarkId::new(label, chunks), &scope, |b, &scope| {
                let mut i = 0;
                b.iter(|| {
                    i = (i + 1) % queries.len();
                    black_box(rag.search(scope, &queries[i], 10).unwrap().len())
                });
            });
        }
    }
    group.finish();
}

fn retrieve(c: &mut Criterion) {
    let mut group = c.benchmark_group("retrieve k=10");
    let queries: Vec<(Vec<f32>, String)> = (0..64)
        .map(|i| (vector(1_000_000 + i), words(2_000_000 + i, 4)))
        .collect();
    let (wiki, wiki_all, _) = setup(10_000, true);
    for chunks in [10_000, 100_000] {
        let (rag, all, few) = setup(chunks, false);
        let mut cases = vec![
            ("100%", &rag, all, None),
            ("100%, at a now all has reached", &rag, all, Some(99)),
            ("100%, at a now half has reached", &rag, all, Some(50)),
            ("5%, 95% unreached", &rag, few, None),
            (
                "5%, 95% unreached, at a now half has reached",
                &rag,
                few,
                Some(50),
            ),
        ];
        if chunks == 10_000 {
            cases.push(("100%, a wiki's links", &wiki, wiki_all, None));
        }
        for (label, rag, scope, now) in cases {
            group.bench_with_input(BenchmarkId::new(label, chunks), &scope, |b, &scope| {
                let mut i = 0;
                b.iter(|| {
                    i = (i + 1) % queries.len();
                    let (embedding, text) = &queries[i];
                    let ask = Query {
                        text,
                        embedding,
                        k: 10,
                        now,
                        unreached: 3,
                        ..Query::default()
                    };
                    black_box(rag.retrieve(scope, &ask).unwrap().hits.len())
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, search, retrieve);
criterion_main!(benches);

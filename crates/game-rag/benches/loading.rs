//! What loading a document costs during play: `cargo bench -p game-rag
//! --bench loading`.
//!
//! A pool of 10k or 100k chunks of 384 dimensions, 8 chunks a document of
//! 60 words each, from the retrieval bench's skewed vocabulary. Each load
//! brings in a document no scope holds and, the budget being full, evicts
//! another: BM25's word index takes the evicted document's postings out of
//! the lists of the words it shares with the pool, and puts the new one's in
//! (ADR *the-pool-indexes-each-word-once*).

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use game_rag::{ChunkInput, DocId, DocumentMeta, ModelInfo, Pack, PackWriter, Rag, Valid};

const DIM: usize = 384;
const CHUNKS_PER_DOC: usize = 8;
/// Documents let go of, half of which the budget leaves room for.
const SPARE: usize = 400;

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

/// A pool of `chunks` chunks, all loaded by one scope but the first
/// `SPARE` documents, which are cached; the budget leaves room for exactly
/// half of them. Answers the runtime, a second scope, and the cached documents.
fn setup(chunks: usize) -> (Rag, game_rag::ScopeId, Vec<DocId>) {
    let model = ModelInfo {
        id: "bench".into(),
        digest: "0".into(),
        dim: u32::try_from(DIM).unwrap(),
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
            links: vec![],
            aliases: vec![],
        };
        let cs = (0..CHUNKS_PER_DOC)
            .map(|c| ChunkInput {
                text: words((d * CHUNKS_PER_DOC + c) as u64, 60),
                vector: vector((d * CHUNKS_PER_DOC + c) as u64),
                valid: Valid::default(),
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
    let spare = &ids[..SPARE];
    rag.unload(all, spare).unwrap();
    // Lowered a byte at a time, the budget evicts the least recently
    // released document each step, until half the spare ones are left: a
    // budget worked out from their bytes kept a different number whenever
    // what a document costs changed, and so measured a different pool.
    let cached = |rag: &Rag| {
        spare
            .iter()
            .filter(|&&d| rag.resident_bytes(d).is_some())
            .count()
    };
    while cached(&rag) > SPARE / 2 {
        rag.set_budget(rag.memory().used - 1);
    }
    rag.set_budget(rag.memory().used);
    let other = rag.create_scope();
    rag.grant(other, spare).unwrap();
    (rag, other, spare.to_vec())
}

fn load(c: &mut Criterion) {
    let mut group = c.benchmark_group("load one document, evicting one");
    for chunks in [10_000, 100_000] {
        let (mut rag, scope, spare) = setup(chunks);
        group.bench_function(BenchmarkId::from_parameter(chunks), |b| {
            // Cycling through the cached documents, the one loaded is always
            // among the least recently released, so it was evicted.
            let mut i = 0;
            b.iter(|| {
                let d = std::slice::from_ref(&spare[i % spare.len()]);
                i += 1;
                rag.load(scope, d).unwrap();
                rag.unload(scope, d).unwrap();
                black_box(rag.memory().used)
            });
        });
    }
    group.finish();
}

criterion_group!(benches, load);
criterion_main!(benches);

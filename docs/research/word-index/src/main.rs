//! What BM25's word index costs in memory, query time and load time, on a
//! real corpus's text at the sizes a large game reaches (README.md).
//!
//! `cargo run --release -- <pack> <suite.json> [chunks...]`
//!
//! 1. Loads every document of `pack` and reports the pool's bytes per chunk.
//! 2. Takes every chunk's text back out of it (a search for all of them),
//!    and builds pools of `chunks` chunks by repeating those texts, eight
//!    chunks a document, with synthetic vectors.
//! 3. Asks each pool the suite's questions, their words real and their
//!    vectors synthetic, and times `retrieve`.
//! 4. Times loading one document into the full pool when the budget makes
//!    it evict another: the cost of keeping the index exact during play.

use std::time::Instant;

use game_rag::{ChunkInput, DocId, DocumentMeta, Pack, PackWriter, Query, Rag, Valid};

fn vector(seed: u64, dim: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..dim)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack = Pack::from_bytes(std::fs::read(&args[0]).expect("pack")).expect("a pack");
    let suite: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&args[1]).expect("suite")).expect("json");
    let sizes: Vec<usize> = if args.len() > 2 {
        args[2..]
            .iter()
            .map(|s| s.parse().expect("a size"))
            .collect()
    } else {
        vec![10_000, 100_000]
    };
    let questions: Vec<String> = suite["queries"]
        .as_array()
        .expect("queries")
        .iter()
        .map(|q| q["text"].as_str().expect("text").to_owned())
        .collect();
    let model = pack.model().clone();
    let dim = model.dim as usize;
    let ids: Vec<DocId> = pack.documents().map(|d| d.id).collect();

    // 1. The real corpus.
    let mut rag = Rag::new();
    rag.set_budget(usize::MAX);
    rag.open_pack(pack).expect("open");
    let all = rag.create_scope();
    rag.grant(all, &ids).expect("grant");
    let t = Instant::now();
    rag.load(all, &ids).expect("load");
    let load = t.elapsed();
    let q = vector(7, dim);
    let texts: Vec<String> = rag
        .search(all, &q, 1_000_000)
        .expect("search")
        .iter()
        .map(|h| h.text.to_owned())
        .collect();
    let used = rag.memory().used;
    let text = texts.iter().map(String::len).sum::<usize>() / texts.len();
    println!(
        "corpus: {} documents, {} chunks, {:.1} MB in the pool, {} bytes a chunk ({text} of them text), loaded in {:.1} ms",
        ids.len(),
        texts.len(),
        used as f64 / 1e6,
        used / texts.len(),
        load.as_secs_f64() * 1e3
    );
    drop(rag);

    for chunks in sizes {
        // 2. A pool of `chunks` chunks of the corpus's text.
        let docs = chunks / 8;
        let mut w = PackWriter::new(model.clone(), "en-US");
        let ids: Vec<DocId> = (0..docs as u128).map(|d| DocId::from_u128(d + 1)).collect();
        for (d, &id) in ids.iter().enumerate() {
            let meta = DocumentMeta {
                id,
                title: String::new(),
                importance: 0.0,
                story_time: None,
                links: vec![],
                aliases: vec![],
            };
            let cs = (0..8)
                .map(|c| {
                    let i = d * 8 + c;
                    ChunkInput {
                        text: texts[i % texts.len()].clone(),
                        vector: vector(i as u64, dim),
                        valid: Valid::default(),
                    }
                })
                .collect();
            w.add(meta, cs).expect("add");
        }
        let mut rag = Rag::new();
        rag.set_budget(usize::MAX);
        rag.open_pack(Pack::from_bytes(w.finish()).expect("pack"))
            .expect("open");
        let scope = rag.create_scope();
        rag.grant(scope, &ids).expect("grant");
        // The last document is kept out, for step 4.
        let (rest, last) = ids.split_at(ids.len() - 1);
        let t = Instant::now();
        rag.load(scope, rest).expect("load");
        let load = t.elapsed();
        let used = rag.memory().used;

        // 3. The suite's questions, by a scope that loaded everything and
        // by one that loaded every twentieth document: the word index is
        // the pool's, so a small scope still walks every posting of a
        // common word.
        let few = rag.create_scope();
        let some: Vec<DocId> = rest.iter().step_by(20).copied().collect();
        rag.grant(few, &some).expect("grant");
        rag.load(few, &some).expect("load");
        let vectors: Vec<Vec<f32>> = (0..questions.len())
            .map(|i| vector(1_000_000 + i as u64, dim))
            .collect();
        let time = |scope| {
            let mut times = Vec::new();
            for round in 0..3 {
                for (text, embedding) in questions.iter().zip(&vectors) {
                    let ask = Query {
                        text,
                        embedding,
                        k: 10,
                        unreached: 3,
                        ..Query::default()
                    };
                    let t = Instant::now();
                    std::hint::black_box(rag.retrieve(scope, &ask).expect("retrieve"));
                    if round > 0 {
                        times.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            times.sort_by(f64::total_cmp);
            times
        };
        let times = time(scope);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let small = time(few);
        let small_mean = small.iter().sum::<f64>() / small.len() as f64;
        rag.drop_scope(few).expect("drop");

        // 4. Each load evicts a document no scope holds: 400 are let go of
        // and the budget leaves room for 200, so the 200 let go of first are
        // evicted, and loading each of them again evicts one of the others.
        let _ = last;
        rag.unload(scope, &rest[..400]).expect("unload");
        let cached: usize = rest[..400]
            .iter()
            .filter_map(|&d| rag.resident_bytes(d))
            .sum();
        rag.set_budget(rag.memory().used - cached / 2);
        let spare = rag.create_scope();
        rag.grant(spare, &ids).expect("grant");
        let mut loads = Vec::new();
        for d in &rest[..200] {
            let t = Instant::now();
            rag.load(spare, std::slice::from_ref(d)).expect("load");
            loads.push(t.elapsed().as_secs_f64() * 1e3);
            rag.unload(spare, std::slice::from_ref(d)).expect("unload");
        }
        loads.sort_by(f64::total_cmp);
        println!(
            "{chunks} chunks: {:.1} MB, {} bytes a chunk, loaded in {:.0} ms; retrieve mean {mean:.2} ms, p50 {:.2}, p95 {:.2}; a 5% scope mean {small_mean:.2} ms, p95 {:.2}; a load that evicts: p50 {:.3} ms, p95 {:.3} ({} of 200)",
            used as f64 / 1e6,
            used / (docs * 8),
            load.as_secs_f64() * 1e3,
            percentile(&times, 0.5),
            percentile(&times, 0.95),
            percentile(&small, 0.95),
            if loads.is_empty() {
                f64::NAN
            } else {
                percentile(&loads, 0.5)
            },
            if loads.is_empty() {
                f64::NAN
            } else {
                percentile(&loads, 0.95)
            },
            loads.len(),
        );
    }
}

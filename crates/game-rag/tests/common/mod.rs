//! Packs for tests: a toy model and documents with deterministic vectors.
// Each test file uses a different part of this module, and the ids and
// dims it builds are far under any cast's limit.
#![allow(dead_code, unreachable_pub, clippy::cast_possible_truncation)]

use game_rag::{ChunkInput, DocId, DocumentMeta, ModelInfo, PackWriter, Valid};

pub fn model(dim: u32) -> ModelInfo {
    ModelInfo {
        id: "toy".into(),
        digest: "0000".into(),
        dim,
        query_prefix: "query: ".into(),
        passage_prefix: "passage: ".into(),
    }
}

pub fn id(n: u128) -> DocId {
    DocId::from_u128(n)
}

pub fn meta(n: u128) -> DocumentMeta {
    DocumentMeta {
        id: id(n),
        title: format!("doc {n}"),
        importance: 0.0,
        story_time: None,
        links: vec![],
        // A name for every document, so every pack the tests build has
        // the table's last list in it, and every truncation cuts one.
        aliases: vec![format!("d{n}")],
    }
}

/// splitmix64, so vectors are the same on every run and every machine.
pub fn vector(seed: u64, dim: usize) -> Vec<f32> {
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

/// `docs` documents, document `d` having `chunks(d)` chunks, ids 1..=docs.
pub fn pack(dim: u32, docs: u128, chunks: impl Fn(u128) -> usize) -> Vec<u8> {
    let mut w = PackWriter::new(model(dim), "en-US");
    for d in 1..=docs {
        let chunks = (0..chunks(d))
            .map(|c| ChunkInput {
                text: format!("doc {d} chunk {c}"),
                vector: vector((d as u64) << 16 | c as u64, dim as usize),
                valid: Valid::default(),
            })
            .collect();
        w.add(meta(d), chunks).unwrap();
    }
    w.finish()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

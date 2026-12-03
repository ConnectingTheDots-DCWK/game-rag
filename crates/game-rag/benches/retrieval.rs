//! Query-time performance. `cargo bench -p game-rag --bench retrieval`;
//! reports land in `target/criterion/`.
//!
//! A placeholder until there is a retriever to measure. When there is, each
//! group here should run against a corpus from `testbed/corpora/` at more
//! than one size, so a regression shows up as a slope and not just a point.

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn placeholder(c: &mut Criterion) {
    c.bench_function("version", |b| b.iter(|| black_box(game_rag::VERSION).len()));
}

criterion_group!(benches, placeholder);
criterion_main!(benches);

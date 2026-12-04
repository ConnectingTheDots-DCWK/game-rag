//! The vector-search spike: is a filtered search over game-rag's loaded set
//! better served by an exact scan we own, or by USearch, sqlite-vec or
//! LanceDB? See README.md for the question, the method and the results.
//!
//!   cargo run --release -- [--sizes 1000,10000,100000] [--fractions 1,0.25,0.05,0.01]
//!                          [--queries 300] [--only exact,usearch] [--dim 384]
//!
//! Single-threaded throughout: a query runs on whichever thread the game
//! calls from, and every number is what that one thread waits.

mod data;
mod exact;
mod others;

use std::time::Instant;

use data::{Dataset, Mask};
use exact::{ExactF32, ExactI8, Isa};

const K: usize = 10;
const CHUNKS_PER_DOC: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub id: u32,
    pub score: f32,
}

pub trait Backend {
    fn name(&self) -> String;
    fn build(&mut self, ds: &Dataset);
    /// Adds one more document's chunks: what `load` costs once built.
    fn load_doc(&mut self, vectors: &[f32]);
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit>;
    fn memory_bytes(&self) -> Option<usize>;
}

struct Args {
    sizes: Vec<usize>,
    fractions: Vec<f64>,
    queries: usize,
    only: Vec<String>,
    dim: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        sizes: vec![1_000, 10_000, 100_000],
        fractions: vec![1.0, 0.25, 0.05, 0.01],
        queries: 300,
        only: Vec::new(),
        dim: 384,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let list = |s: &str| s.split(',').map(str::to_owned).collect::<Vec<_>>();
    for pair in argv.chunks(2) {
        let [flag, value] = pair else {
            panic!("flags take a value")
        };
        match flag.as_str() {
            "--sizes" => a.sizes = list(value).iter().map(|s| s.parse().unwrap()).collect(),
            "--fractions" => a.fractions = list(value).iter().map(|s| s.parse().unwrap()).collect(),
            "--queries" => a.queries = value.parse().unwrap(),
            "--only" => a.only = list(value),
            "--dim" => a.dim = value.parse().unwrap(),
            _ => panic!("unknown flag {flag}"),
        }
    }
    a
}

fn backends(args: &Args) -> Vec<Box<dyn Backend>> {
    let mut all: Vec<Box<dyn Backend>> = vec![Box::new(ExactF32::new(Isa::Baseline))];
    if Isa::Avx2.available() {
        all.push(Box::new(ExactF32::new(Isa::Avx2)));
        all.push(Box::new(ExactI8::new(Isa::Avx2, 0)));
        all.push(Box::new(ExactI8::new(Isa::Avx2, 4)));
    }
    all.push(Box::new(ExactI8::new(Isa::Baseline, 4)));
    #[cfg(feature = "usearch")]
    {
        all.push(Box::new(others::Usearch::new(usearch::ScalarKind::F32)));
        all.push(Box::new(others::Usearch::new(usearch::ScalarKind::I8)));
    }
    #[cfg(feature = "sqlite")]
    all.push(Box::new(others::SqliteVec::new()));
    #[cfg(feature = "lance")]
    {
        let dir = std::env::temp_dir().join("game-rag-vector-search-spike");
        all.push(Box::new(others::Lance::new(false, dir.join("flat"))));
        all.push(Box::new(others::Lance::new(true, dir.join("indexed"))));
    }
    all.retain(|b| {
        let name = b.name();
        args.only.is_empty() || args.only.iter().any(|o| name.contains(o.as_str()))
    });
    all
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn recall(found: &[Hit], truth: &[Hit]) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let hits = found
        .iter()
        .filter(|f| truth.iter().any(|t| t.id == f.id))
        .count();
    hits as f64 / truth.len() as f64
}

fn main() {
    let args = parse_args();
    let mut reference = ExactF32::new(Isa::Baseline);
    println!(
        "| backend | chunks | searchable | build | load 1 doc | p50 | p95 | p99 | recall@{K} | memory |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for &n in &args.sizes {
        let ds = data::generate(n, args.dim, CHUNKS_PER_DOC, 7);
        let queries = data::queries(&ds, args.queries, 11);
        let masks: Vec<Mask> = args
            .fractions
            .iter()
            .map(|&f| data::mask(&ds, f, 13))
            .collect();
        reference.build(&ds);
        let truths: Vec<Vec<Vec<Hit>>> = masks
            .iter()
            .map(|m| queries.iter().map(|q| reference.search(q, m, K)).collect())
            .collect();
        let extra: Vec<f32> =
            data::generate(CHUNKS_PER_DOC * 20, args.dim, CHUNKS_PER_DOC, 17).vectors;

        for mut backend in backends(&args) {
            let t = Instant::now();
            backend.build(&ds);
            let build = t.elapsed().as_secs_f64();
            let memory = backend.memory_bytes();
            let mut rows = Vec::new();
            for (mask, truth) in masks.iter().zip(&truths) {
                for q in queries.iter().take(5) {
                    backend.search(q, mask, K);
                }
                let mut times = Vec::with_capacity(queries.len());
                let mut rec = 0.0;
                for (q, t_hits) in queries.iter().zip(truth) {
                    let t = Instant::now();
                    let found = backend.search(q, mask, K);
                    times.push(t.elapsed().as_secs_f64() * 1e6);
                    rec += recall(&found, t_hits);
                }
                times.sort_by(f64::total_cmp);
                rows.push((mask.allowed_chunks, times, rec / queries.len() as f64));
            }
            // Loading after measuring: the masks were built for `n` chunks.
            let t = Instant::now();
            for doc in extra.chunks_exact(CHUNKS_PER_DOC * args.dim) {
                backend.load_doc(doc);
            }
            let load_us = t.elapsed().as_secs_f64() * 1e6 / 20.0;
            for (allowed, times, rec) in rows {
                println!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {:.3} | {} |",
                    backend.name(),
                    n,
                    allowed,
                    fmt_s(build),
                    fmt_us(load_us),
                    fmt_us(percentile(&times, 0.5)),
                    fmt_us(percentile(&times, 0.95)),
                    fmt_us(percentile(&times, 0.99)),
                    rec,
                    memory.map_or("—".into(), |b| format!("{:.1} MB", b as f64 / 1e6)),
                );
            }
        }
    }
}

fn fmt_us(us: f64) -> String {
    if us >= 1000.0 {
        format!("{:.2} ms", us / 1000.0)
    } else {
        format!("{us:.0} µs")
    }
}

fn fmt_s(s: f64) -> String {
    if s >= 1.0 {
        format!("{s:.1} s")
    } else {
        format!("{:.0} ms", s * 1000.0)
    }
}

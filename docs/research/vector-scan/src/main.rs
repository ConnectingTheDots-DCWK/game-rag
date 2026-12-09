//! Can a 1-bit prefilter, or a tighter i8 kernel, make the vector scan
//! cheaper without changing what it finds? (README.md)
//!
//! ```sh
//! cargo run --release -- recall --model <dir> --pack <pack>... --suite <suite.json>... \
//!     [--foreign <pack>] [--sizes 10000,30000] [--n 40,160]
//! cargo run --release -- speed --model <dir> --pack <pack>... --suite <suite.json>... \
//!     [--sizes 100000,300000] [--n 40] [--m 320]
//! ```
//!
//! `recall` asks every suite question of the real pool, and of document
//! subsets of it, and compares each variant's candidates with the exact
//! f32 answer. `speed` times the scans over the real vectors tiled to each
//! size, the scope searching everything or 5% of the documents.

mod kernels;
mod pack;

use std::path::{Path, PathBuf};
use std::time::Instant;

use game_rag::{Embedder, Kind};
use kernels::{Lut, Pool, Q};

struct Args {
    command: String,
    model: PathBuf,
    packs: Vec<PathBuf>,
    suites: Vec<PathBuf>,
    foreign: Option<PathBuf>,
    sizes: Vec<usize>,
    ns: Vec<usize>,
    m: usize,
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.parse().expect("a number")).collect()
}

fn args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        command: it.next().expect("recall or speed"),
        model: PathBuf::new(),
        packs: vec![],
        suites: vec![],
        foreign: None,
        sizes: vec![],
        ns: vec![40],
        m: 320,
    };
    while let Some(flag) = it.next() {
        let v = it.next().expect("a value");
        match flag.as_str() {
            "--model" => a.model = v.into(),
            "--pack" => a.packs.push(v.into()),
            "--suite" => a.suites.push(v.into()),
            "--foreign" => a.foreign = Some(v.into()),
            "--sizes" => a.sizes = list(&v),
            "--n" => a.ns = list(&v),
            "--m" => a.m = v.parse().expect("a number"),
            f => panic!("unknown flag {f}"),
        }
    }
    a
}

/// Every pack's chunks in one pool, documents in order.
fn load(packs: &[PathBuf]) -> (Pool, Vec<usize>) {
    let mut pool = Pool {
        dim: 0,
        n: 0,
        f32s: vec![],
        codes: vec![],
        scales: vec![],
        bits: vec![],
        bit_scales: vec![],
    };
    let mut docs = vec![];
    let mut model = None;
    for path in packs {
        let v = pack::read(&std::fs::read(path).expect("pack"));
        assert!(
            model.get_or_insert(v.model.clone()) == &v.model,
            "one model"
        );
        pool.dim = v.dim;
        pool.n += v.scales.len();
        pool.f32s.extend(v.f32s);
        pool.codes.extend(v.codes);
        pool.scales.extend(v.scales);
        docs.extend(v.docs);
        eprintln!("{}: {} chunks", path.display(), pool.n);
    }
    assert_eq!(pool.dim % 64, 0, "the kernels take whole 64-byte blocks");
    (pool, docs)
}

fn mean(p: &Pool) -> Vec<f32> {
    let mut m = vec![0f32; p.dim];
    for v in p.f32s.chunks_exact(p.dim) {
        for (a, b) in m.iter_mut().zip(v) {
            *a += b;
        }
    }
    m.iter().map(|x| x / p.n as f32).collect()
}

/// Every suite's questions, embedded as queries once and cached beside the
/// spike's corpus.
fn questions(model_dir: &Path, suites: &[PathBuf]) -> Vec<Vec<f32>> {
    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.cache/vector-scan/queries");
    std::fs::create_dir_all(&cache).expect("cache");
    let mut model = None;
    let mut out = vec![];
    for suite in suites {
        let path = cache.join(format!(
            "{}.f32",
            suite.file_name().unwrap().to_string_lossy()
        ));
        if let Ok(bytes) = std::fs::read(&path) {
            let flat: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            out.extend(flat.chunks_exact(384).map(<[f32]>::to_vec));
            continue;
        }
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(suite).expect("suite")).expect("json");
        let texts: Vec<&str> = json["queries"]
            .as_array()
            .expect("queries")
            .iter()
            .map(|q| q["text"].as_str().expect("text"))
            .collect();
        let m =
            model.get_or_insert_with(|| game_rag_bake::load_model(model_dir, 0).expect("model"));
        let mut vecs = vec![];
        for batch in texts.chunks(32) {
            vecs.extend(m.embed(Kind::Query, batch).expect("embed"));
        }
        let bytes: Vec<u8> = vecs
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).expect("cache");
        eprintln!("{}: {} questions", suite.display(), vecs.len());
        out.extend(vecs);
    }
    out
}

/// A scope that loaded whole documents, chosen by a fixed stride of a
/// shuffled order until `chunks` slots are in.
fn mask(docs: &[usize], chunks: usize, seed: u64) -> (Vec<u64>, usize) {
    let total: usize = docs.iter().sum();
    let mut starts = Vec::with_capacity(docs.len());
    let mut at = 0;
    for &n in docs {
        starts.push((at, n));
        at += n;
    }
    let mut x = seed;
    for i in (1..starts.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        starts.swap(i, (x % (i as u64 + 1)) as usize);
    }
    let mut m = vec![0u64; total.div_ceil(64)];
    let mut taken = 0;
    for (s, n) in starts {
        if taken >= chunks {
            break;
        }
        for slot in s..s + n {
            m[slot / 64] |= 1 << (slot % 64);
        }
        taken += n;
    }
    (m, taken)
}

fn overlap(a: &[(f32, u32)], b: &[(f32, u32)]) -> usize {
    a.iter().filter(|x| b.iter().any(|y| y.1 == x.1)).count()
}

/// What a variant finds, against the exact answer: recall of its `n`
/// candidates, and of the top 10 once they are re-scored in f32 (what
/// retrieval ranks on).
#[derive(Default, Clone, Copy)]
struct Found {
    at_n: f64,
    at_10: f64,
}

fn found(p: &Pool, q: &Q, cands: &[(f32, u32)], truth: &[(f32, u32)], n: usize) -> Found {
    let top10 = unsafe { kernels::rescore_f32(p, q, cands, 10) };
    Found {
        at_n: overlap(cands, &truth[..n]) as f64 / n as f64,
        at_10: overlap(&top10, &truth[..10]) as f64 / 10.0,
    }
}

const FACTORS: [usize; 6] = [1, 2, 4, 8, 16, 32];

fn recall(a: &Args) {
    let (mut pool, docs) = load(&a.packs);
    let qs = questions(&a.model, &a.suites);
    let means: Vec<(&str, Vec<f32>)> = {
        let mut v = vec![("none", vec![0.0; pool.dim]), ("pool", mean(&pool))];
        if let Some(f) = &a.foreign {
            let (fp, _) = load(std::slice::from_ref(f));
            v.push(("foreign", mean(&fp)));
        }
        v
    };
    let mut sizes = a.sizes.clone();
    sizes.push(pool.n);
    println!(
        "recall: {} questions, pool {} chunks, dim {}; recall@n / recall@10 after f32 re-scoring, mean over questions",
        qs.len(),
        pool.n,
        pool.dim
    );
    for (mean_name, mu) in &means {
        pool.set_bits(mu);
        for &size in &sizes {
            let (m, taken) = mask(&docs, size, 0x5eed);
            for &n in &a.ns {
                let mmax = n * FACTORS[FACTORS.len() - 1];
                // rows: today's i8, then per bit variant and second pass, a
                // value per oversampling factor.
                let rows = [
                    "sym → i8",
                    "sym → f32",
                    "lut → i8",
                    "lut → f32",
                    "lut·s → i8",
                    "lut·s → f32",
                ];
                let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
                let per = qs.len().div_ceil(threads);
                let partial: Vec<(Found, Vec<Vec<Found>>)> = std::thread::scope(|sc| {
                    let handles: Vec<_> = qs
                        .chunks(per)
                        .map(|chunk| {
                            let (pool, m, mu) = (&pool, &m, mu);
                            sc.spawn(move || {
                                let mut today = Found::default();
                                let mut grid =
                                    vec![vec![Found::default(); FACTORS.len()]; rows.len()];
                                for qv in chunk {
                                    let q = Q::new(qv, mu);
                                    unsafe {
                                        let truth = kernels::scan_f32(pool, &q, m, n.max(10));
                                        let i8 = kernels::scan_i8_today(pool, &q, m, n);
                                        let f = found(pool, &q, &i8, &truth, n);
                                        today.at_n += f.at_n;
                                        today.at_10 += f.at_10;
                                        let firsts = [
                                            kernels::scan_bits_sym(pool, &q, m, mmax),
                                            kernels::scan_bits_lut(pool, &q, m, mmax, Lut::Raw),
                                            kernels::scan_bits_lut(pool, &q, m, mmax, Lut::Scaled),
                                        ];
                                        for (v, first) in firsts.iter().enumerate() {
                                            for (j, &fct) in FACTORS.iter().enumerate() {
                                                let cands = &first[..(n * fct).min(first.len())];
                                                let by_i8 = kernels::rescore_i8(pool, &q, cands, n);
                                                let by_f32 =
                                                    kernels::rescore_f32(pool, &q, cands, n);
                                                for (r, c) in [(2 * v, by_i8), (2 * v + 1, by_f32)]
                                                {
                                                    let f = found(pool, &q, &c, &truth, n);
                                                    grid[r][j].at_n += f.at_n;
                                                    grid[r][j].at_10 += f.at_10;
                                                }
                                            }
                                        }
                                    }
                                }
                                (today, grid)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let count = qs.len() as f64;
                let mut today = Found::default();
                let mut grid = vec![vec![Found::default(); FACTORS.len()]; rows.len()];
                for (t, g) in partial {
                    today.at_n += t.at_n;
                    today.at_10 += t.at_10;
                    for (r, row) in g.iter().enumerate() {
                        for (j, f) in row.iter().enumerate() {
                            grid[r][j].at_n += f.at_n;
                            grid[r][j].at_10 += f.at_10;
                        }
                    }
                }
                println!(
                    "\n## mean {mean_name}, {taken} chunks, n {n}: i8 today {:.4} / {:.4}",
                    today.at_n / count,
                    today.at_10 / count
                );
                print!("| first pass → second | ");
                for f in FACTORS {
                    print!("M = {} | ", n * f);
                }
                println!();
                for (r, name) in rows.iter().enumerate() {
                    print!("| {name} | ");
                    for f in &grid[r] {
                        print!("{:.4} / {:.4} | ", f.at_n / count, f.at_10 / count);
                    }
                    println!();
                }
            }
        }
    }
}

/// The real pool repeated to `size` chunks, whole documents at a time.
fn tile(p: &Pool, docs: &[usize], size: usize) -> (Pool, Vec<usize>) {
    let mut out = Pool {
        dim: p.dim,
        n: 0,
        f32s: Vec::with_capacity(size * p.dim),
        codes: Vec::with_capacity(size * p.dim),
        scales: Vec::with_capacity(size),
        bits: vec![],
        bit_scales: vec![],
    };
    let mut out_docs = vec![];
    let mut at = 0;
    'fill: loop {
        let mut start = 0;
        for &n in docs {
            if out.n + n > size {
                break 'fill;
            }
            let r = start * p.dim..(start + n) * p.dim;
            out.f32s.extend_from_slice(&p.f32s[r.clone()]);
            out.codes.extend_from_slice(&p.codes[r]);
            out.scales.extend_from_slice(&p.scales[start..start + n]);
            out.n += n;
            out_docs.push(n);
            start += n;
            at += 1;
        }
    }
    let _ = at;
    (out, out_docs)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn time(qs: &[Q], mut f: impl FnMut(&Q) -> usize) -> (f64, f64) {
    let mut sink = 0;
    for q in qs.iter().take(50) {
        sink += f(q);
    }
    let mut t = vec![];
    for _ in 0..3 {
        for q in qs {
            let s = Instant::now();
            sink += f(q);
            t.push(s.elapsed().as_secs_f64() * 1e6);
        }
    }
    std::hint::black_box(sink);
    t.sort_by(f64::total_cmp);
    (percentile(&t, 0.5), percentile(&t, 0.95))
}

fn speed(a: &Args) {
    let (real, docs) = load(&a.packs);
    let qs = questions(&a.model, &a.suites);
    let mu = mean(&real);
    let qs: Vec<Q> = qs
        .iter()
        .step_by((qs.len() / 300).max(1))
        .map(|q| Q::new(q, &mu))
        .collect();
    let (n, m) = (a.ns[0], a.m);
    println!(
        "speed: {} questions × 3 rounds, single thread, µs p50 / p95; n {n}, M {m}",
        qs.len()
    );
    for &size in &a.sizes {
        let (mut p, tdocs) = tile(&real, &docs, size);
        p.set_bits(&mu);
        for share in [1.0, 0.05] {
            let (mk, taken) = mask(&tdocs, (p.n as f64 * share) as usize, 0x5eed);
            println!("\n## {} chunks, the scope searching {taken}", p.n);
            // Integer dot products are exact in every kernel, so each must
            // list the same slots with the same scores as today's.
            let mut differ = 0;
            for q in &qs {
                let today = unsafe { kernels::scan_i8_today(&p, q, &mk, n) };
                let others = unsafe {
                    [
                        kernels::scan_i8_today_sse2(&p, q, &mk, n),
                        kernels::scan_i8_pairs_sse2(&p, q, &mk, n),
                        kernels::scan_i8_pairs(&p, q, &mk, n),
                        kernels::scan_i8_maddubs(&p, q, &mk, n),
                        kernels::scan_i8_vnni(&p, q, &mk, n),
                    ]
                };
                differ += others.iter().filter(|o| **o != today).count();
            }
            println!(
                "i8 kernels whose list differs from today's: {differ} of {}",
                5 * qs.len()
            );
            println!("| scan | p50 | p95 |\n| --- | ---: | ---: |");
            let row =
                |name: &str, (p50, p95): (f64, f64)| println!("| {name} | {p50:.0} | {p95:.0} |");
            unsafe {
                row(
                    "f32 exact",
                    time(&qs, |q| kernels::scan_f32(&p, q, &mk, n).len()),
                );
                row(
                    "i8 today",
                    time(&qs, |q| kernels::scan_i8_today(&p, q, &mk, n).len()),
                );
                row(
                    "i8 today, baseline (SSE2)",
                    time(&qs, |q| kernels::scan_i8_today_sse2(&p, q, &mk, n).len()),
                );
                row(
                    "i8 pairs, baseline (SSE2)",
                    time(&qs, |q| kernels::scan_i8_pairs_sse2(&p, q, &mk, n).len()),
                );
                row(
                    "i8 pairs (AVX2)",
                    time(&qs, |q| kernels::scan_i8_pairs(&p, q, &mk, n).len()),
                );
                row(
                    "i8 maddubs (AVX2)",
                    time(&qs, |q| kernels::scan_i8_maddubs(&p, q, &mk, n).len()),
                );
                row(
                    "i8 VNNI (AVX-512)",
                    time(&qs, |q| kernels::scan_i8_vnni(&p, q, &mk, n).len()),
                );
                row(
                    "bits sym, first pass",
                    time(&qs, |q| kernels::scan_bits_sym(&p, q, &mk, m).len()),
                );
                row(
                    "bits lut, first pass",
                    time(&qs, |q| {
                        kernels::scan_bits_lut(&p, q, &mk, m, Lut::Raw).len()
                    }),
                );
                row(
                    "bits lut·s, first pass",
                    time(&qs, |q| {
                        kernels::scan_bits_lut(&p, q, &mk, m, Lut::Scaled).len()
                    }),
                );
                row(
                    "bits lut·s → i8",
                    time(&qs, |q| {
                        let c = kernels::scan_bits_lut(&p, q, &mk, m, Lut::Scaled);
                        kernels::rescore_i8(&p, q, &c, n).len()
                    }),
                );
                row(
                    "bits lut·s → f32",
                    time(&qs, |q| {
                        let c = kernels::scan_bits_lut(&p, q, &mk, m, Lut::Scaled);
                        kernels::rescore_f32(&p, q, &c, n).len()
                    }),
                );
            }
        }
    }
}

fn main() {
    let a = args();
    assert!(
        std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx2"),
        "the spike runs every kernel, so it needs AVX2 and AVX-512 VNNI"
    );
    match a.command.as_str() {
        "recall" => recall(&a),
        "speed" => speed(&a),
        c => panic!("unknown command {c}"),
    }
}

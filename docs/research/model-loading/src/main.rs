//! Loading the embedding model three ways, measured on the embedder a game
//! uses: memory after each step, time to build, query latency, and the
//! vectors themselves.
//!
//! ```sh
//! cargo run --release -- convert <model.onnx> <out.ort> <level 1|2|3>   # and <out.ort>.json
//! cargo run --release -- run <bytes|file|ort> <model dir> <suite.json> <vectors out> [ort file] [queries]
//! cargo run --release -- compare <vectors a> <vectors b>
//! ```
//!
//! `bytes` is what game-rag did before: the host reads `model.onnx` and
//! passes the bytes, which ONNX Runtime copies. `file` lets ONNX Runtime
//! read the file itself. `ort` memory-maps an ORT-format model and lets the
//! session read its weights in place. Resident memory is Linux's, split
//! into anonymous (the process's own) and file-backed (pages of mapped
//! files, which the system can drop and re-read).
//!
//! Level 2 is converted by game-rag's `convert_to_ort`, as a game's model
//! is; levels 1 and 3 by this spike through `ort`, only to compare.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use game_rag::{Converted, Embedder, Kind, ModelSpec, OnnxEmbedder, convert_to_ort};
use sha2::{Digest, Sha256};

struct Counting;

static HEAP: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded to the system allocator unchanged; the
// counter only observes sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            HEAP.fetch_add(layout.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        HEAP.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new) };
        if !p.is_null() {
            HEAP.fetch_add(new, Relaxed);
            HEAP.fetch_sub(layout.size(), Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn status(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").expect("Linux /proc");
    let line = s
        .lines()
        .find(|l| l.starts_with(key))
        .expect("a status line");
    let kb: f64 = line
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .expect("a number of kB");
    kb / 1024.0
}

fn mb(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn step(name: &str) {
    println!(
        "| {name} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
        status("VmRSS:"),
        status("RssAnon:"),
        status("RssFile:"),
        mb(HEAP.load(Relaxed)),
        status("VmHWM:"),
    );
}

fn spec(dir: &Path) -> ModelSpec {
    let s: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.json")).expect("model.json"))
            .expect("model.json is JSON");
    ModelSpec {
        id: s["id"].as_str().expect("id").into(),
        dim: u32::try_from(s["dim"].as_u64().expect("dim")).expect("dim fits"),
        max_tokens: usize::try_from(s["max_tokens"].as_u64().expect("max_tokens")).expect("fits"),
        query_prefix: s["query_prefix"].as_str().expect("prefix").into(),
        passage_prefix: s["passage_prefix"].as_str().expect("prefix").into(),
    }
}

fn run(mode: &str, dir: &Path, suite: &Path, out: &Path, ort: Option<&Path>, n: usize) {
    println!("{mode}\n");
    println!("| step | RSS MB | anon | file | Rust heap | peak RSS |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    step("process started");
    let tokenizer = std::fs::read(dir.join("tokenizer.json")).expect("tokenizer.json");
    let start = Instant::now();
    let mut mapped: Option<(usize, usize)> = None;
    let mut embedder = match mode {
        "bytes" => {
            let model = std::fs::read(dir.join("model.onnx")).expect("model.onnx");
            step("model.onnx read");
            OnnxEmbedder::new(&model, &tokenizer, spec(dir), 1).expect("loads")
            // `model` is dropped here, as a host would once `new` returns.
        }
        "file" => OnnxEmbedder::from_file(&dir.join("model.onnx"), &tokenizer, spec(dir), 1)
            .expect("loads"),
        "ort" => {
            let ort = ort.expect("an .ort file");
            let record = std::fs::read(record_of(ort)).expect("the conversion's record");
            let converted = Converted::parse(&record).expect("a record");
            let file = std::fs::File::open(ort).expect("opens");
            // SAFETY: the file is not modified while mapped, for this run.
            let map = unsafe { memmap2::Mmap::map(&file) }.expect("maps");
            // Kept for the whole process, as a game keeps it.
            let map: &'static memmap2::Mmap = Box::leak(Box::new(map));
            mapped = Some((map.as_ptr() as usize, map.len()));
            OnnxEmbedder::from_ort(map, &converted, &tokenizer, spec(dir), 1).expect("loads")
        }
        other => panic!("no mode {other}"),
    };
    let built = start.elapsed();
    drop(tokenizer);
    step(&format!("embedder built ({} ms)", built.as_millis()));

    if let (Some((at, len)), Some(_)) = (mapped, std::env::var_os("DROP_MAPPED")) {
        // What the system would do under memory pressure: drop the model's
        // clean file pages. Whatever inference reads comes back as faults.
        // SAFETY: a read-only file mapping the embedder owns and that is
        // alive; dropping its pages only makes the next read fault them in.
        let r = unsafe { libc::madvise(at as *mut libc::c_void, len, libc::MADV_DONTNEED) };
        assert_eq!(r, 0, "madvise");
        step("the model's mapped pages dropped");
    }
    let suite: serde_json::Value =
        serde_json::from_slice(&std::fs::read(suite).expect("suite")).expect("JSON");
    let queries: Vec<String> = suite["queries"]
        .as_array()
        .expect("queries")
        .iter()
        .map(|q| q["text"].as_str().expect("text").to_owned())
        .take(n)
        .collect();
    let first = Instant::now();
    embedder.embed(Kind::Query, &[&queries[0]]).expect("embeds");
    let first = first.elapsed();
    step(&format!(
        "first query embedded ({:.1} ms)",
        first.as_secs_f64() * 1e3
    ));

    let mut times = Vec::with_capacity(queries.len());
    let mut vectors = Vec::with_capacity(queries.len() * 384);
    for q in &queries {
        let t = Instant::now();
        let v = embedder.embed(Kind::Query, &[q]).expect("embeds");
        times.push(t.elapsed().as_secs_f64() * 1e3);
        vectors.extend(v.into_iter().flatten());
    }
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    step(&format!(
        "{} queries embedded (mean {mean:.2} ms, median {:.2}, p95 {:.2})",
        times.len(),
        times[times.len() / 2],
        times[times.len() * 95 / 100],
    ));
    let bytes: Vec<u8> = vectors.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(out, bytes).expect("writes the vectors");
}

fn compare(a: &Path, b: &Path) {
    let read = |p: &Path| -> Vec<f32> {
        std::fs::read(p)
            .expect("vectors")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    };
    let (a, b) = (read(a), read(b));
    assert_eq!(a.len(), b.len(), "the same number of values");
    let same = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count();
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!(
        "{} values, {same} bit-identical, largest difference {worst:e}",
        a.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("convert") => {
            let (onnx, out) = (Path::new(&args[2]), Path::new(&args[3]));
            let converted = match args[4].as_str() {
                "2" => convert_to_ort(onnx, out).expect("converts"),
                level => convert_at(onnx, out, level),
            };
            std::fs::write(record_of(out), converted.to_json()).expect("writes the record");
        }
        Some("run") => run(
            &args[2],
            Path::new(&args[3]),
            Path::new(&args[4]),
            Path::new(&args[5]),
            args.get(6).filter(|a| !a.is_empty()).map(Path::new),
            args.get(7).map_or(300, |n| n.parse().expect("queries")),
        ),
        Some("compare") => compare(Path::new(&args[2]), Path::new(&args[3])),
        _ => {
            eprintln!("usage: see the module documentation");
            std::process::exit(2);
        }
    }
}

/// Where a conversion's record is kept: beside it, `.json` added.
fn record_of(ort: &Path) -> std::path::PathBuf {
    let mut name = ort.as_os_str().to_owned();
    name.push(".json");
    name.into()
}

fn sha256(path: &Path) -> String {
    Sha256::digest(std::fs::read(path).expect("reads"))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A conversion at a level game-rag does not use, for comparison.
fn convert_at(onnx: &Path, out: &Path, level: &str) -> Converted {
    use ort::session::builder::GraphOptimizationLevel as L;
    let level = match level {
        "1" => L::Level1,
        "3" => L::Level3,
        other => panic!("no level {other}"),
    };
    let env = ort::init().build().expect("an environment");
    ort::session::Session::builder(&env)
        .expect("a builder")
        .with_optimization_level(level)
        .expect("a level")
        .with_config_entry("session.save_model_format", "ORT")
        .expect("ORT format")
        .with_optimized_model_path(out)
        .expect("a path")
        .commit_from_file(onnx)
        .expect("converts");
    Converted {
        source: sha256(onnx),
        digest: sha256(out),
    }
}

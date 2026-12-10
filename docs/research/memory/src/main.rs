//! Where game-rag's runtime memory goes: the process's resident memory and
//! the Rust heap after each step a game takes, from an empty process to a
//! pool with a whole corpus loaded and queries answered.
//!
//! ```sh
//! cargo run --release -- <model dir> <pack> <suite.json> [threads] [queries]
//! LOAD=ort cargo run --release -- …   # model.ort, memory-mapped, as a game ships it
//! PACK=map cargo run --release -- …   # the pack memory-mapped too
//! ```
//!
//! `LOAD` is how the model is loaded: `bytes` (the default, read into
//! memory and passed to `OnnxEmbedder::new`), `file` (`from_file`) or `ort`
//! (`model.ort`, converted by `game-rag-bake convert`, mapped and read in
//! place by `from_ort`).
//!
//! Resident memory (`VmRSS`, and its peak `VmHWM`) is Linux's, from
//! `/proc/self/status`. The Rust heap is counted by a global allocator
//! that wraps the system one; ONNX Runtime allocates through C++, so what
//! the process holds beyond the Rust heap is mostly ONNX Runtime and the
//! code itself.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use game_rag::{Converted, DocId, Embedder, Kind, ModelSpec, OnnxEmbedder, Pack, Rag};

struct Counting;

static HEAP: AtomicUsize = AtomicUsize::new(0);
static HEAP_PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded to the system allocator unchanged; the
// counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = HEAP.fetch_add(layout.size(), Relaxed) + layout.size();
            HEAP_PEAK.fetch_max(now, Relaxed);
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
            if new >= layout.size() {
                let now = HEAP.fetch_add(new - layout.size(), Relaxed) + new - layout.size();
                HEAP_PEAK.fetch_max(now, Relaxed);
            } else {
                HEAP.fetch_sub(layout.size() - new, Relaxed);
            }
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
        .expect("a VmRSS line");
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

struct Report {
    last_rss: f64,
    last_heap: f64,
}

impl Report {
    fn step(&mut self, name: &str) {
        let rss = status("VmRSS:");
        let heap = mb(HEAP.load(Relaxed));
        // Anonymous memory is the process's own; file-backed is pages of
        // mapped files (code, a mapped model), which the system can drop
        // and read again.
        println!(
            "| {name} | {rss:.1} | {:+.1} | {:.1} | {:.1} | {heap:.1} | {:+.1} | {:.1} |",
            rss - self.last_rss,
            status("RssAnon:"),
            status("RssFile:"),
            heap - self.last_heap,
            status("VmHWM:"),
        );
        self.last_rss = rss;
        self.last_heap = heap;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, model_dir, pack_path, suite_path, rest @ ..] = args.as_slice() else {
        eprintln!("usage: memory-spike <model dir> <pack> <suite.json> [threads] [queries]");
        std::process::exit(2);
    };
    let threads: usize = rest.first().map_or(1, |t| t.parse().expect("threads"));
    let n_queries: usize = rest.get(1).map_or(300, |n| n.parse().expect("queries"));
    let dir = std::path::Path::new(model_dir);

    println!("threads {threads}, queries {n_queries}\n");
    let load = std::env::var("LOAD").unwrap_or_else(|_| "bytes".into());
    println!("load {load}\n");
    println!("| step | RSS MB | Δ | anon | file | Rust heap MB | Δ | peak RSS MB |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let mut r = Report {
        last_rss: 0.0,
        last_heap: 0.0,
    };
    r.step("process started");

    let spec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.json")).expect("model.json"))
            .expect("model.json is JSON");
    let spec = ModelSpec {
        id: spec["id"].as_str().expect("id").into(),
        dim: u32::try_from(spec["dim"].as_u64().expect("dim")).expect("dim fits"),
        max_tokens: usize::try_from(spec["max_tokens"].as_u64().expect("max_tokens"))
            .expect("fits"),
        query_prefix: spec["query_prefix"].as_str().expect("prefix").into(),
        passage_prefix: spec["passage_prefix"].as_str().expect("prefix").into(),
    };
    // Only `bytes` holds the model in memory; the other loads read it
    // from its file.
    let model = if load == "bytes" {
        std::fs::read(dir.join("model.onnx")).expect("model.onnx")
    } else {
        Vec::new()
    };
    let tokenizer = std::fs::read(dir.join("tokenizer.json")).expect("tokenizer.json");
    println!(
        "| (model.onnx {:.1} MB in memory, tokenizer.json {:.1} MB) | | | | | | | |",
        mb(model.len()),
        mb(tokenizer.len())
    );
    r.step("model files read");
    if std::env::var_os("TOKENIZER_ALONE").is_some() {
        // The tokenizer by itself: ONNX Runtime allocates outside the Rust
        // heap, so this is the Rust heap the embedder's tokenizer costs.
        let alone = tokenizers::Tokenizer::from_bytes(&tokenizer).expect("a tokenizer");
        r.step("tokenizer alone built");
        drop(alone);
        r.step("tokenizer alone dropped");
        // Its model alone: the vocabulary as a list, then the Unigram model
        // built from it, which adds a piece-to-id map and a byte trie.
        let json: serde_json::Value = serde_json::from_slice(&tokenizer).expect("JSON");
        let vocab: Vec<(String, f64)> = json["model"]["vocab"]
            .as_array()
            .expect("a Unigram vocabulary")
            .iter()
            .map(|e| {
                (
                    e[0].as_str().expect("piece").to_owned(),
                    e[1].as_f64().expect("score"),
                )
            })
            .collect();
        drop(json);
        r.step("its vocabulary as a list");
        let unigram =
            tokenizers::models::unigram::Unigram::from(vocab, Some(3), false).expect("a model");
        r.step("its Unigram model built from the list");
        drop(unigram);
    }
    let built = std::time::Instant::now();
    let mut embedder = match load.as_str() {
        "bytes" => OnnxEmbedder::new(&model, &tokenizer, spec, threads),
        "file" => OnnxEmbedder::from_file(&dir.join("model.onnx"), &tokenizer, spec, threads),
        "ort" => {
            let record = std::fs::read(dir.join("model.ort.json")).expect("model.ort.json");
            let converted = Converted::parse(&record).expect("a conversion record");
            let file = std::fs::File::open(dir.join("model.ort")).expect("model.ort");
            // SAFETY: nothing writes the file while this process maps it.
            let map = unsafe { memmap2::Mmap::map(&file) }.expect("maps");
            // Kept for the whole process, as a game keeps it.
            let map: &'static memmap2::Mmap = Box::leak(Box::new(map));
            OnnxEmbedder::from_ort(map, &converted, &tokenizer, spec, threads)
        }
        other => panic!("LOAD is bytes, file or ort, not {other}"),
    }
    .expect("model loads");
    let built = built.elapsed();
    if let Some(dir) = std::env::var_os("TOKEN_SPEED") {
        // Every Markdown file under `dir`, counted by the embedder's
        // tokenizer and by tokenizers' own, timed.
        let mut texts = Vec::new();
        for e in std::fs::read_dir(dir).expect("a corpus folder").flatten() {
            if e.path().extension().is_some_and(|x| x == "md") {
                texts.push(std::fs::read_to_string(e.path()).expect("text"));
            }
        }
        let mut hf = tokenizers::Tokenizer::from_bytes(&tokenizer).expect("tokenizer");
        // The embedder's truncation, so both tokenize the same text.
        hf.with_truncation(Some(tokenizers::TruncationParams {
            max_length: embedder.max_tokens(),
            ..tokenizers::TruncationParams::default()
        }))
        .expect("truncation");
        for round in 0..2 {
            let t = std::time::Instant::now();
            let ours: usize = texts
                .iter()
                .map(|x| embedder.count_tokens(x).expect("counts"))
                .sum();
            let a = t.elapsed();
            let t = std::time::Instant::now();
            let theirs: usize = texts
                .iter()
                .map(|x| hf.encode_fast(x.as_str(), false).expect("encodes").len())
                .sum();
            let b = t.elapsed();
            println!(
                "round {round}: {} texts, {ours} / {theirs} tokens: embedder {a:.2?}, tokenizers {b:.2?}",
                texts.len()
            );
        }
        std::process::exit(0);
    }
    r.step(&format!("embedder built (in {} ms)", built.as_millis()));
    drop(model);
    drop(tokenizer);
    r.step("model files dropped");

    let suite: serde_json::Value =
        serde_json::from_slice(&std::fs::read(suite_path).expect("suite")).expect("suite is JSON");
    let queries: Vec<String> = suite["queries"]
        .as_array()
        .expect("queries")
        .iter()
        .map(|q| q["text"].as_str().expect("text").to_owned())
        .take(n_queries)
        .collect();
    embedder.embed(Kind::Query, &[&queries[0]]).expect("embeds");
    r.step("first query embedded");

    // `PACK=map` maps the pack, as a game that keeps it in a file can;
    // otherwise it is read into memory.
    let mapped = std::env::var("PACK").is_ok_and(|p| p == "map");
    let (pack, pack_mb) = if mapped {
        let file = std::fs::File::open(pack_path).expect("pack");
        // SAFETY: nothing writes the pack while this process maps it.
        let map = unsafe { memmap2::Mmap::map(&file) }.expect("maps");
        let len = map.len();
        (Pack::from_bytes(map).expect("a pack"), mb(len))
    } else {
        let bytes = std::fs::read(pack_path).expect("pack");
        let len = bytes.len();
        (Pack::from_bytes(bytes).expect("a pack"), mb(len))
    };
    let ids: Vec<DocId> = pack.documents().map(|d| d.id).collect();
    let mut rag = Rag::new();
    rag.set_budget(usize::MAX / 2);
    rag.open_pack(pack).expect("opens");
    println!(
        "| (pack {pack_mb:.1} MB, {} documents, {}) | | | | | | | |",
        ids.len(),
        if mapped { "mapped" } else { "read into memory" }
    );
    r.step("pack opened");

    let scope = rag.create_scope();
    rag.grant(scope, &ids).expect("grant");
    rag.load(scope, &ids).expect("load");
    let m = rag.memory();
    println!(
        "| (the pool reports {:.1} MB used, {:.1} MB of summaries) | | | | | | | |",
        mb(m.used),
        mb(m.summaries)
    );
    r.step("every document loaded");
    let all = rag
        .search_text(&mut embedder, scope, &queries[0], usize::MAX)
        .expect("searches");
    let text: usize = all.iter().map(|h| h.text.len()).sum();
    println!(
        "| ({} chunks, {:.1} MB of chunk text, {:.0} bytes each) | | | | | | | |",
        all.len(),
        mb(text),
        text as f64 / all.len() as f64
    );
    drop(all);

    let start = std::time::Instant::now();
    for q in &queries {
        let hits = rag
            .search_text(&mut embedder, scope, q, 10)
            .expect("searches");
        std::hint::black_box(hits);
    }
    let per = start.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64;
    r.step(&format!(
        "{} queries searched ({per:.1} ms each)",
        queries.len()
    ));
    println!("\nRust heap peak: {:.1} MB", mb(HEAP_PEAK.load(Relaxed)));
}

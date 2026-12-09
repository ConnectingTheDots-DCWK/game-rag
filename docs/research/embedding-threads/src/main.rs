//! Does ONNX Runtime's thread spinning cost a game CPU for nothing?
//! (README.md)
//!
//! `cargo run --release -- <model dir> <suite.json> [queries]`
//!
//! For each intra-op thread count and spinning setting, a fresh session
//! embeds the suite's questions as e5 queries, three ways:
//!
//! - back to back;
//! - paced, one question a frame (16.7 ms apart), as a game asks;
//! - paced while a "game" keeps every logical CPU busy.
//!
//! Reported: latency p50/p95, and the CPU time all of the process's
//! threads but the game's spent per question, from each thread's
//! `/proc/self/task/<tid>/schedstat`: the embedding's own work plus
//! whatever its pool spins.

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ort::session::Session;
use ort::value::TensorRef;

/// Nanoseconds run by each of the process's threads but `skip`.
fn cpu_ns(skip: &HashSet<String>) -> u64 {
    std::fs::read_dir("/proc/self/task")
        .expect("procfs")
        .filter_map(Result::ok)
        .filter(|e| !skip.contains(&e.file_name().to_string_lossy().into_owned()))
        .filter_map(|e| std::fs::read_to_string(e.path().join("schedstat")).ok())
        .filter_map(|s| s.split_whitespace().next()?.parse::<u64>().ok())
        .sum()
}

fn tid() -> String {
    std::fs::read_link("/proc/thread-self")
        .expect("procfs")
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

struct Input {
    ids: Vec<i64>,
    mask: Vec<i64>,
    types: Vec<i64>,
}

fn embed(session: &mut Session, x: &Input, types: bool) {
    let shape = [1, x.ids.len()];
    let mut inputs = vec![
        (
            "input_ids",
            TensorRef::from_array_view((shape, x.ids.as_slice())).unwrap(),
        ),
        (
            "attention_mask",
            TensorRef::from_array_view((shape, x.mask.as_slice())).unwrap(),
        ),
    ];
    if types {
        inputs.push((
            "token_type_ids",
            TensorRef::from_array_view((shape, x.types.as_slice())).unwrap(),
        ));
    }
    let out = session.run(inputs).expect("run");
    std::hint::black_box(&out[0]);
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Latency p50, p95 (ms) and CPU per question (ms).
fn measure(
    session: &mut Session,
    inputs: &[Input],
    types: bool,
    gap: Option<Duration>,
    skip: &HashSet<String>,
) -> (f64, f64, f64) {
    for x in inputs.iter().take(20) {
        embed(session, x, types);
    }
    let mut t = Vec::with_capacity(inputs.len());
    let cpu0 = cpu_ns(skip);
    for x in inputs {
        let s = Instant::now();
        embed(session, x, types);
        t.push(s.elapsed().as_secs_f64() * 1e3);
        if let Some(g) = gap {
            std::thread::sleep(g);
        }
    }
    let cpu = (cpu_ns(skip) - cpu0) as f64 / 1e6 / inputs.len() as f64;
    t.sort_by(f64::total_cmp);
    (percentile(&t, 0.5), percentile(&t, 0.95), cpu)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&args[0]);
    let suite: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&args[1]).expect("suite")).expect("json");
    let count: usize = args.get(2).map_or(200, |n| n.parse().expect("a count"));
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    let inputs: Vec<Input> = suite["queries"]
        .as_array()
        .expect("queries")
        .iter()
        .take(count)
        .map(|q| {
            let e = tokenizer
                .encode(format!("query: {}", q["text"].as_str().unwrap()), true)
                .expect("encode");
            Input {
                ids: e.get_ids().iter().map(|&x| i64::from(x)).collect(),
                mask: e
                    .get_attention_mask()
                    .iter()
                    .map(|&x| i64::from(x))
                    .collect(),
                types: vec![0; e.get_ids().len()],
            }
        })
        .collect();
    let tokens: usize = inputs.iter().map(|x| x.ids.len()).sum();
    let env = ort::init().build().expect("environment");
    let cores = std::thread::available_parallelism().map_or(16, |n| n.get());
    println!(
        "{} questions, {:.1} tokens on average; {cores} logical CPUs\n",
        inputs.len(),
        tokens as f64 / inputs.len() as f64
    );
    println!(
        "| threads | spinning | back to back: p50 / p95 ms, CPU ms | a frame apart | a frame apart, every CPU busy (game work lost) |"
    );
    println!("| ---: | --- | --- | --- | --- |");
    // A frame by default; `GAP_MS` sets another pace, to see how long the
    // pool spins after a question.
    let frame = std::env::var("GAP_MS")
        .ok()
        .map_or(Duration::from_micros(16_667), |ms| {
            Duration::from_millis(ms.parse().expect("milliseconds"))
        });
    for threads in [1, 2, 4, 8] {
        for spin in [true, false] {
            if threads == 1 && !spin {
                continue; // one thread has no pool to spin
            }
            let builder = Session::builder(&env).expect("builder");
            let builder = builder
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())
                .expect("threads");
            let mut builder = builder
                .with_intra_op_spinning(spin)
                .map_err(|e| e.to_string())
                .expect("spinning");
            let mut session = builder
                .commit_from_file(dir.join("model.onnx"))
                .expect("session");
            let types = session
                .inputs()
                .iter()
                .any(|i| i.name() == "token_type_ids");
            let none = HashSet::new();
            let a = measure(&mut session, &inputs, types, None, &none);
            let b = measure(&mut session, &inputs, types, Some(frame), &none);

            // The game: a thread per logical CPU, counting work units. What
            // it counts with the embedder running, against the same time
            // alone, is what the embedder took from it.
            let stop = Arc::new(AtomicBool::new(false));
            let work = Arc::new(AtomicU64::new(0));
            let tids = Arc::new(Mutex::new(HashSet::new()));
            let game: Vec<_> = (0..cores)
                .map(|_| {
                    let (stop, work, tids) = (stop.clone(), work.clone(), tids.clone());
                    std::thread::spawn(move || {
                        tids.lock().unwrap().insert(tid());
                        let mut x = 1u64;
                        while !stop.load(Ordering::Relaxed) {
                            for _ in 0..10_000 {
                                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                            }
                            std::hint::black_box(x);
                            work.fetch_add(1, Ordering::Relaxed);
                        }
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_millis(300));
            let skip = tids.lock().unwrap().clone();
            let (w0, s0) = (work.load(Ordering::Relaxed), Instant::now());
            std::thread::sleep(Duration::from_secs(2));
            let alone = (work.load(Ordering::Relaxed) - w0) as f64 / s0.elapsed().as_secs_f64();
            let (w1, s1) = (work.load(Ordering::Relaxed), Instant::now());
            let c = measure(&mut session, &inputs, types, Some(frame), &skip);
            let with = (work.load(Ordering::Relaxed) - w1) as f64 / s1.elapsed().as_secs_f64();
            stop.store(true, Ordering::Relaxed);
            for g in game {
                g.join().unwrap();
            }
            println!(
                "| {threads} | {} | {:.2} / {:.2}, {:.2} | {:.2} / {:.2}, {:.2} | {:.2} / {:.2}, {:.2} ({:.1}%) |",
                if spin { "on" } else { "off" },
                a.0,
                a.1,
                a.2,
                b.0,
                b.1,
                b.2,
                c.0,
                c.1,
                c.2,
                100.0 * (1.0 - with / alone)
            );
        }
    }
}

//! `game-rag-testbed`: the accuracy harness over `testbed/`.
//!
//! ```sh
//! cargo run -p game-rag-testbed -- run testbed/suites/elsenmar.en.json
//! cargo run -p game-rag-testbed -- run <suite> [--model <dir>] [--weights dense=0.5,...] [--out <run.json>] [--evidence <file>] [--no-now] [--json]
//! cargo run -p game-rag-testbed -- bake testbed/corpora/sample/manifest.json [--model <dir>]
//! cargo run -p game-rag-testbed -- score <suite> <run> [--json]
//! cargo run -p game-rag-testbed -- compare <suite> <run a> <run b> [--only <id prefix>]
//! cargo run -p game-rag-testbed -- manifests
//! ```
//!
//! `run` bakes the suite's corpus (cached in `.cache/packs/`), answers every
//! query through game-rag in a scope holding what its asker may know, and
//! scores the answers; it fails if any answer leaks a document outside that
//! scope. `--no-now` asks every query at no moment of the story, as
//! retrieval did before it knew time, while still scoring what it returns
//! that has not happened yet. `bake` only bakes. `score` judges a run file someone else
//! produced, so a baseline written in any language can be compared on the
//! same suite. `compare` tells two runs of one suite apart question by
//! question: how much b gains over a, with a paired 95% interval, over the
//! queries whose id starts with `--only`. `manifests` regenerates the bake manifests of the committed
//! corpora (`testbed/corpora/*/manifest*.json`). `--evidence` writes, beside
//! the run, the chunk that ranked each document, for `suites/review.py`; it
//! holds corpus text, so it belongs in `.cache/`, like the corpora it
//! quotes.
#![allow(clippy::print_stdout, clippy::print_stderr, clippy::exit)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use game_rag_eval::metrics::Interval;
use game_rag_eval::{Report, Run, Scores, Suite};

mod manifests;
mod run;

const USAGE: &str = "usage: game-rag-testbed run <suite.json> [--model <dir>] [--weights <name=value,...>] [--out <run.json>] [--evidence <file>] [--no-now] [--json]
       game-rag-testbed bake <manifest.json> [--model <dir>]
       game-rag-testbed score <suite.json> <run.json> [--json]
       game-rag-testbed compare <suite.json> <a.json> <b.json> [--only <id prefix>]
       game-rag-testbed manifests";

/// Options that take a value; everything else starting `--` is a flag.
const VALUED: [&str; 5] = ["--model", "--weights", "--out", "--evidence", "--only"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<&str> = Vec::new();
    let mut flags: Vec<&str> = Vec::new();
    let mut values: Vec<(&str, &str)> = Vec::new();
    let mut it = args.iter().map(String::as_str);
    while let Some(a) = it.next() {
        if VALUED.contains(&a) {
            let Some(v) = it.next() else {
                eprintln!("{a} needs a value\n{USAGE}");
                return ExitCode::from(2);
            };
            values.push((a, v));
        } else if a.starts_with("--") {
            flags.push(a);
        } else {
            positional.push(a);
        }
    }
    let value = |name: &str| values.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let json = flags.contains(&"--json");
    let model = value("--model").map_or_else(run::default_model, PathBuf::from);
    let result = match positional.as_slice() {
        ["manifests"] => manifests(),
        ["bake", manifest] => bake(Path::new(manifest), &model),
        ["score", suite, run] => score(Path::new(suite), Path::new(run)).map(|r| {
            print(&r, json, None);
            no_leaks(&r)
        }),
        ["compare", suite, a, b] => compare(
            Path::new(suite),
            Path::new(a),
            Path::new(b),
            value("--only").unwrap_or(""),
        ),
        ["run", suite] => run_suite(
            Path::new(suite),
            &model,
            value("--weights").unwrap_or(""),
            value("--out").map(Path::new),
            value("--evidence").map(Path::new),
            flags.contains(&"--no-now"),
            json,
        ),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn manifests() -> Result<bool, String> {
    let corpora = run::root().join("testbed/corpora");
    for f in manifests::write_all(&corpora)? {
        println!("wrote {f}");
    }
    Ok(true)
}

fn bake(manifest: &Path, model_dir: &Path) -> Result<bool, String> {
    let mut model = run::load(model_dir)?;
    let baked = run::bake_cached(manifest, &mut model)?;
    let verb = if baked.fresh { "baked" } else { "cached" };
    println!("{verb} {}", baked.path.display());
    Ok(true)
}

/// How run `b` differs from run `a` on the queries whose id starts with
/// `only`: each metric's mean change, with its paired 95% interval.
fn compare(suite: &Path, a: &Path, b: &Path, only: &str) -> Result<bool, String> {
    let (ra, rb) = (score(suite, a)?, score(suite, b)?);
    let suite = read_suite(suite)?;
    let picked: Vec<usize> = suite
        .queries
        .iter()
        .enumerate()
        .filter(|(_, q)| q.id.starts_with(only))
        .map(|(i, _)| i)
        .collect();
    let answerable: Vec<usize> = picked
        .iter()
        .copied()
        .filter(|&i| suite.queries[i].relevant.relevant_count() > 0)
        .collect();
    println!(
        "{} vs {}: {} queries, {} answerable{}",
        b.display(),
        a.display(),
        picked.len(),
        answerable.len(),
        if only.is_empty() {
            String::new()
        } else {
            format!(", ids `{only}…`")
        }
    );
    let line = |name: &str, over: &[usize], f: &dyn Fn(&Scores) -> f64| {
        let pick =
            |r: &Report| -> Vec<f64> { over.iter().map(|&i| f(&r.per_query[i].1)).collect() };
        let (d, iv) = game_rag_eval::metrics::paired(&pick(&ra), &pick(&rb));
        println!(
            "  {name:<16} {d:+.3}  (95% CI {:+.3} to {:+.3})",
            iv.low, iv.high
        );
    };
    line("MRR", &answerable, &|s| s.mrr);
    for (i, &k) in suite.cutoffs.iter().enumerate() {
        line(&format!("HitRate@{k}"), &answerable, &|s| s.hit_rate[i].1);
    }
    let dated: Vec<usize> = picked
        .iter()
        .copied()
        .filter(|&i| suite.queries[i].now.is_some())
        .collect();
    line("AnachronismRate", &dated, &|s| s.anachronism_rate);
    Ok(true)
}

/// Answers and scores a suite; `Ok(false)` if anything leaked.
fn run_suite(
    suite_path: &Path,
    model_dir: &Path,
    weights: &str,
    out: Option<&Path>,
    evidence: Option<&Path>,
    no_now: bool,
    json: bool,
) -> Result<bool, String> {
    let suite = read_suite(suite_path)?;
    let mut asked = suite.clone();
    if no_now {
        for q in &mut asked.queries {
            q.now = None;
        }
    }
    let weights = run::parse_weights(weights)?;
    let mut model = run::load(model_dir)?;
    let depth = suite.cutoffs.iter().copied().max().unwrap_or(10);
    let answered = run::answer(&asked, suite_path, &mut model, weights, depth)?;
    if let Some(out) = out {
        let text = serde_json::to_string_pretty(&answered.run).expect("a run serialises");
        std::fs::write(out, text + "\n").map_err(|e| format!("{}: {e}", out.display()))?;
    }
    if let Some(path) = evidence {
        let text = serde_json::to_string(&answered.evidence).expect("evidence serialises");
        std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let report = suite.score(&answered.run);
    print(&report, json, Some(&answered.latency));
    Ok(no_leaks(&report))
}

/// A leak is not a low score but a broken promise: any one fails the
/// command, whatever the means say.
fn no_leaks(report: &Report) -> bool {
    let leaked: Vec<&str> = report
        .per_query
        .iter()
        .filter(|(_, s)| s.leak_rate > 0.0)
        .map(|(q, _)| q.as_str())
        .collect();
    if !leaked.is_empty() {
        eprintln!(
            "LEAK: {} returned documents outside the asker's scope",
            leaked.join(", ")
        );
    }
    leaked.is_empty()
}

fn read_suite(path: &Path) -> Result<Suite, String> {
    let suite: Suite = read_json(path)?;
    let problems = suite.validate();
    if problems.is_empty() {
        Ok(suite)
    } else {
        Err(format!(
            "{} is not a usable suite:\n  {}",
            path.display(),
            problems.join("\n  ")
        ))
    }
}

fn score(suite_path: &Path, run_path: &Path) -> Result<Report, String> {
    let suite = read_suite(suite_path)?;
    let run: Run = read_json(run_path)?;
    Ok(suite.score(&run))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{} is not valid: {e}", path.display()))
}

fn print(report: &Report, json: bool, latency: Option<&[f64]>) {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).expect("a report serialises")
        );
        return;
    }
    println!(
        "suite {} · {} queries, {} answerable · game-rag {}",
        report.suite,
        report.per_query.len(),
        report.answerable,
        game_rag::VERSION
    );
    print_scores(&report.mean, report.mrr_interval);
    if let Some(ms) = latency.filter(|l| !l.is_empty()) {
        let mut sorted = ms.to_vec();
        sorted.sort_by(f64::total_cmp);
        let p95 = sorted[(sorted.len() * 95).div_ceil(100) - 1];
        println!(
            "  Latency    mean {:.1} ms  p95 {p95:.1} ms  (embedding + retrieval)",
            ms.iter().sum::<f64>() / ms.len() as f64
        );
    }
}

/// The means, in the order of ADR
/// *retrieval-is-reported-as-hit-rate-mrr-ndcg-recall-and-leaks*; research
/// scripts read these lines by their first word, so a name is an interface.
fn print_scores(s: &Scores, mrr: Interval) {
    let fmt = |v: &[(usize, f64)]| {
        v.iter()
            .map(|(k, x)| format!("@{k} {x:.3}"))
            .collect::<Vec<_>>()
            .join("  ")
    };
    println!("  HitRate    {}", fmt(&s.hit_rate));
    println!(
        "  MRR        {:.3}  (95% CI {:.3}–{:.3})",
        s.mrr, mrr.low, mrr.high
    );
    println!("  nDCG       {}", fmt(&s.ndcg));
    println!("  Recall     {}", fmt(&s.recall));
    println!("  LeakRate   {:.3}", s.leak_rate);
    println!("  AnachronismRate {:.3}", s.anachronism_rate);
}

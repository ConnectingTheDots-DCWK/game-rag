//! `game-rag-testbed`: the accuracy harness over `testbed/`.
//!
//! ```sh
//! cargo run -p game-rag-testbed -- score testbed/suites/sample.json testbed/runs/sample-oracle.json
//! cargo run -p game-rag-testbed -- score <suite> <run> --json
//! cargo run -p game-rag-testbed -- manifests
//! ```
//!
//! `manifests` regenerates the bake manifests of the committed corpora
//! (`testbed/corpora/*/manifest*.json`).
//!
//! `score` judges a run file someone else produced, so a baseline written in
//! any language can be compared on the same suite. A `run` command that
//! builds a game-rag index over the suite's corpus and answers the queries
//! itself arrives with the retriever.
#![allow(clippy::print_stdout, clippy::print_stderr, clippy::exit)]

use std::path::Path;
use std::process::ExitCode;

use game_rag_eval::{Report, Run, Scores, Suite};

mod manifests;

const USAGE: &str = "usage: game-rag-testbed score <suite.json> <run.json> [--json]
       game-rag-testbed manifests";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json = args.iter().any(|a| a == "--json");
    let positional: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str)
        .collect();
    if positional == ["manifests"] {
        let corpora = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testbed/corpora");
        let corpora = corpora.canonicalize().unwrap_or(corpora);
        return match manifests::write_all(&corpora) {
            Ok(files) => {
                for f in &files {
                    println!("wrote {f}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let ["score", suite, run] = positional.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match score(Path::new(suite), Path::new(run)) {
        Ok(report) if json => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("a report serialises")
            );
            ExitCode::SUCCESS
        }
        Ok(report) => {
            print_report(&report);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn score(suite_path: &Path, run_path: &Path) -> Result<Report, String> {
    let suite: Suite = read_json(suite_path)?;
    let problems = suite.validate();
    if !problems.is_empty() {
        return Err(format!(
            "{} is not a usable suite:\n  {}",
            suite_path.display(),
            problems.join("\n  ")
        ));
    }
    let run: Run = read_json(run_path)?;
    Ok(suite.score(&run))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{} is not valid: {e}", path.display()))
}

fn print_report(report: &Report) {
    println!(
        "suite {} · {} queries · game-rag {}",
        report.suite,
        report.per_query.len(),
        game_rag::VERSION
    );
    print_scores("mean", &report.mean);
}

fn print_scores(label: &str, s: &Scores) {
    let fmt = |v: &[(usize, f64)]| {
        v.iter()
            .map(|(k, x)| format!("@{k} {x:.3}"))
            .collect::<Vec<_>>()
            .join("  ")
    };
    println!("{label}");
    println!("  MRR        {:.3}", s.mrr);
    println!("  recall     {}", fmt(&s.recall));
    println!("  precision  {}", fmt(&s.precision));
    println!("  nDCG       {}", fmt(&s.ndcg));
}

//! The committed suites are usable, and the harness scores a perfect run as
//! perfect — through the binary, as it is run.

use std::path::Path;
use std::process::Command;

fn testbed(file: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testbed")
        .join(file)
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_oracle_run_scores_perfectly_on_the_sample_suite() {
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .args([
            "score",
            &testbed("suites/sample.json"),
            &testbed("runs/sample-oracle.json"),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["mean"]["mrr"], 1.0);
    for (k, ndcg) in report["mean"]["ndcg"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (&p[0], &p[1]))
    {
        assert_eq!(ndcg, 1.0, "nDCG@{k}");
    }
}

#[test]
fn bad_arguments_exit_with_usage() {
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn every_committed_suite_is_usable() {
    // `score` validates the suite before anything else; an empty run then
    // scores zero but succeeds, so a failure here is the suite's.
    let dir = std::env::temp_dir().join(format!("game-rag-testbed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let empty = dir.join("empty.json");
    std::fs::write(&empty, "{}").unwrap();
    for entry in std::fs::read_dir(testbed("suites")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "json") {
            let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
                .args(["score", path.to_str().unwrap(), empty.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn a_run_that_leaks_fails_however_well_it_scores() {
    let dir = std::env::temp_dir().join(format!("game-rag-testbed-leak-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let suite = dir.join("suite.json");
    std::fs::write(
        &suite,
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "q", "text": "", "relevant": { "a": 2 }, "accessible": ["a"] } ] }"#,
    )
    .unwrap();
    let run = dir.join("run.json");
    let score = |ranked: &str| {
        std::fs::write(&run, format!(r#"{{ "q": {ranked} }}"#)).unwrap();
        Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
            .args(["score", suite.to_str().unwrap(), run.to_str().unwrap()])
            .output()
            .unwrap()
    };
    assert!(score(r#"["a"]"#).status.success());
    let leaky = score(r#"["a", "secret"]"#);
    assert!(!leaky.status.success());
    assert!(String::from_utf8_lossy(&leaky.stderr).contains("LEAK: q"));
}

/// game-rag answering a suite whose queries are asked from scopes: the
/// documents closest to those questions are outside the scopes, so a
/// harness that granted the whole corpus would leak and fail here.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn game_rag_answers_the_scoped_elsenmar_suite_without_a_leak() {
    let dir = std::env::temp_dir().join(format!("game-rag-testbed-run-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = dir.join("run.json");
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .args([
            "run",
            &testbed("suites/elsenmar.en.json"),
            "--out",
            run.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["mean"]["leak_rate"], 0.0);
    let written: serde_json::Value = serde_json::from_slice(&std::fs::read(&run).unwrap()).unwrap();
    assert_eq!(written.as_object().unwrap().len(), 27);
}

#[test]
fn compare_reports_what_b_gains_over_a_on_the_chosen_queries() {
    let dir = std::env::temp_dir().join(format!("game-rag-compare-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, text: &str| {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        p.to_string_lossy().into_owned()
    };
    let suite = write(
        "suite.json",
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "now:a", "text": "", "relevant": { "x": 2 }, "now": 5, "future": ["y"] },
                          { "id": "now:b", "text": "", "relevant": { "x": 2 }, "now": 5, "future": ["y"] },
                          { "id": "now:cannot", "text": "", "relevant": {}, "accessible": [] },
                          { "id": "past:c", "text": "", "relevant": { "z": 2 } } ] }"#,
    );
    let a = write(
        "a.json",
        r#"{ "now:a": ["y", "x"], "now:b": ["y", "x"], "past:c": [] }"#,
    );
    let b = write(
        "b.json",
        r#"{ "now:a": ["x"], "now:b": ["x"], "past:c": ["q"] }"#,
    );
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .args(["compare", &suite, &a, &b, "--only", "now:"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("3 queries, 2 answerable"), "{text}");
    // From rank 2 to rank 1 on both, and from one anachronism in two to none.
    assert!(text.contains("MRR              +0.500"), "{text}");
    assert!(text.contains("AnachronismRate  -0.500"), "{text}");
}

#[test]
fn a_report_names_its_anachronism_rate() {
    let dir = std::env::temp_dir().join(format!("game-rag-anachronism-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (suite, run) = (dir.join("suite.json"), dir.join("run.json"));
    std::fs::write(
        &suite,
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "q", "text": "", "relevant": { "x": 2 }, "now": 5, "future": ["y"] } ] }"#,
    )
    .unwrap();
    std::fs::write(&run, r#"{ "q": ["y", "x"] }"#).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .args(["score", suite.to_str().unwrap(), run.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    // Research scripts read a report's lines by their first word.
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.lines().any(|l| l.trim() == "AnachronismRate 0.500"),
        "{text}"
    );
}

/// A suite's `now` reaches retrieval, and `--no-now` keeps it from it: with
/// the story term made to dominate, the document set at `now` comes first
/// only when the query is asked then.
#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn a_query_is_asked_at_its_now_unless_told_not_to() {
    let dir = std::env::temp_dir().join(format!("game-rag-testbed-now-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("manifest.json"),
        r#"{ "locale": "en-US", "documents": [
             { "id": "6f0a9f1e-0000-4000-8000-000000000001", "key": "later", "title": "The crown",
               "text": "Who wears the crown of the north? Queen Asta wears it.", "story_time": 900 },
             { "id": "6f0a9f1e-0000-4000-8000-000000000002", "key": "then", "title": "The old crown",
               "text": "King Borg was crowned king of the northern hold.", "story_time": 400 } ] }"#,
    )
    .unwrap();
    let suite = dir.join("suite.json");
    std::fs::write(
        &suite,
        r#"{ "name": "t", "corpus": "manifest.json", "cutoffs": [1],
             "queries": [ { "id": "q", "text": "Who wears the crown of the north?",
                            "relevant": { "then": 2 }, "now": 500, "future": ["later"] } ] }"#,
    )
    .unwrap();
    let mrr = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
            .args(["run", suite.to_str().unwrap(), "--json"])
            .args(["--weights", "story=5,story_half_life=100000"])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        report["mean"]["mrr"].as_f64().unwrap()
    };
    let (asked, unasked) = (mrr(&[]), mrr(&["--no-now"]));
    let _ = std::fs::remove_dir_all(&dir);
    assert!((asked - 1.0).abs() < 1e-9, "{asked}");
    // Asked at no moment, the closer match from the future is the one
    // document the run lists.
    assert!(unasked.abs() < 1e-9, "{unasked}");
}

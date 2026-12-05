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

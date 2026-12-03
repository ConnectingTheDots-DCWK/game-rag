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

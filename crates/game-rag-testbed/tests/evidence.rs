//! `run --evidence` writes, for every query, the run's documents in order,
//! each with a passage to judge it by.

use std::path::Path;
use std::process::Command;

#[test]
#[ignore = "needs the model: bash tool/fetch_model.sh"]
fn evidence_follows_the_run_document_for_document() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testbed/suites/sample.json");
    let dir = std::env::temp_dir().join(format!("game-rag-evidence-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (run, evidence) = (dir.join("run.json"), dir.join("evidence.json"));
    let out = Command::new(env!("CARGO_BIN_EXE_game-rag-testbed"))
        .arg("run")
        .arg(&suite)
        .arg("--out")
        .arg(&run)
        .arg("--evidence")
        .arg(&evidence)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let read = |p: &Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    let (run, evidence) = (read(&run), read(&evidence));
    let suite = read(&suite);
    let queries = suite["queries"].as_array().unwrap();
    assert_eq!(evidence.as_object().unwrap().len(), queries.len());
    for q in queries {
        let id = q["id"].as_str().unwrap();
        let docs: Vec<&str> = evidence[id]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                assert!(
                    !p["text"].as_str().unwrap().is_empty(),
                    "{id}: empty passage"
                );
                p["doc"].as_str().unwrap()
            })
            .collect();
        let ranked: Vec<&str> = run[id]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_str().unwrap())
            .collect();
        assert_eq!(docs, ranked, "{id}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

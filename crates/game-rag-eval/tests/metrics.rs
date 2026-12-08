//! The metrics against hand-computed values, and the conventions
//! `metrics.rs` documents.

use std::collections::HashSet;

use game_rag_eval::{Judgements, Run, Suite, metrics};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

fn qrels() -> Judgements {
    Judgements::from_iter([("a", 3), ("b", 1), ("c", 0)])
}

#[test]
fn recall_and_precision_count_only_positive_grades() {
    let ranked = ["c", "a", "x"];
    // `c` is judged but graded 0: not a hit.
    assert!(close(metrics::recall_at(&ranked, &qrels(), 3), 0.5));
    assert!(close(
        metrics::precision_at(&ranked, &qrels(), 3),
        1.0 / 3.0
    ));
}

#[test]
fn precision_divides_by_k_even_when_fewer_were_returned() {
    assert!(close(metrics::precision_at(&["a"], &qrels(), 5), 0.2));
}

#[test]
fn a_repeated_id_counts_once() {
    let ranked = ["a", "a", "a"];
    assert!(close(
        metrics::precision_at(&ranked, &qrels(), 3),
        1.0 / 3.0
    ));
    assert!(close(metrics::recall_at(&ranked, &qrels(), 3), 0.5));
}

#[test]
fn reciprocal_rank_is_one_over_first_relevant() {
    assert!(close(
        metrics::reciprocal_rank(&["x", "c", "b"], &qrels()),
        1.0 / 3.0
    ));
    assert!(close(metrics::reciprocal_rank(&["x"], &qrels()), 0.0));
}

#[test]
fn ndcg_is_one_for_the_ideal_order_and_less_otherwise() {
    assert!(close(metrics::ndcg_at(&["a", "b"], &qrels(), 2), 1.0));
    // Swapped: DCG = 1/log2(2) + 7/log2(3); IDCG = 7 + 1/log2(3).
    let expected = (1.0 + 7.0 / 3f64.log2()) / (7.0 + 1.0 / 3f64.log2());
    assert!(close(metrics::ndcg_at(&["b", "a"], &qrels(), 2), expected));
}

#[test]
fn a_hit_is_any_relevant_document_in_the_first_k() {
    // `a` and `b` are relevant, `c` is graded 0.
    assert!(close(metrics::hit_at(&["c", "x", "b"], &qrels(), 2), 0.0));
    assert!(close(metrics::hit_at(&["c", "x", "b"], &qrels(), 3), 1.0));
    // One of two is a full hit, half the recall.
    assert!(close(metrics::hit_at(&["b"], &qrels(), 1), 1.0));
    assert!(close(metrics::recall_at(&["b"], &qrels(), 1), 0.5));
}

#[test]
fn the_interval_brackets_the_mean_and_narrows_with_more_queries() {
    let few: Vec<f64> = (0..20).map(|i| f64::from(i % 2)).collect();
    let many: Vec<f64> = (0..2000).map(|i| f64::from(i % 2)).collect();
    let (f, m) = (metrics::interval(&few), metrics::interval(&many));
    assert!(f.low < 0.5 && 0.5 < f.high, "{f:?}");
    assert!(m.low < 0.5 && 0.5 < m.high, "{m:?}");
    // About ±0.22 for 20 coin flips, ±0.022 for 2,000.
    assert!(f.high - f.low > 0.3 && f.high - f.low < 0.55, "{f:?}");
    assert!(m.high - m.low > 0.03 && m.high - m.low < 0.055, "{m:?}");
    // The same values, the same interval: reports are reproducible.
    assert_eq!(metrics::interval(&few), f);
    assert_eq!(
        metrics::interval(&[0.7; 5]),
        metrics::Interval {
            low: 0.7,
            high: 0.7
        }
    );
}

#[test]
fn nothing_relevant_scores_zero_not_nan() {
    let none = Judgements::from_iter([("a", 0)]);
    assert!(close(metrics::recall_at(&["a"], &none, 1), 0.0));
    assert!(close(metrics::ndcg_at(&["a"], &none, 1), 0.0));
}

#[test]
fn a_query_missing_from_the_run_counts_as_a_miss() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "q1", "text": "", "relevant": { "a": 1 } },
                          { "id": "q2", "text": "", "relevant": { "b": 1 } } ] }"#,
    )
    .unwrap();
    assert!(suite.validate().is_empty());
    let run = Run::from([("q1".to_owned(), vec!["a".to_owned()])]);
    let report = suite.score(&run);
    assert!(close(report.mean.mrr, 0.5));
    assert_eq!(report.mean.hit_rate, vec![(1, 0.5)]);
    assert_eq!(report.mean.recall, vec![(1, 0.5)]);
}

#[test]
fn validate_names_what_makes_a_suite_meaningless() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".", "cutoffs": [0],
             "queries": [ { "id": "q", "text": "", "relevant": {} },
                          { "id": "q", "text": "", "relevant": { "a": 1 } } ] }"#,
    )
    .unwrap();
    assert_eq!(suite.validate().len(), 3);
}

#[test]
fn a_leak_is_a_returned_document_outside_the_accessible_set() {
    let accessible = HashSet::from(["a", "b"]);
    assert!(close(
        metrics::leak_rate(&["a", "x", "b", "y"], &accessible),
        0.5
    ));
    // Counted once however often it is returned, and at any rank.
    assert!(close(
        metrics::leak_rate(&["x", "x", "a"], &accessible),
        0.5
    ));
    assert!(close(metrics::leak_rate::<&str, _>(&[], &accessible), 0.0));
}

#[test]
fn a_suite_scores_leaks_only_where_it_says_who_asks() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "q1", "text": "", "relevant": { "a": 1 }, "accessible": ["a"] },
                          { "id": "q2", "text": "", "relevant": { "a": 1 } } ] }"#,
    )
    .unwrap();
    assert!(suite.validate().is_empty());
    let run = Run::from([
        ("q1".to_owned(), vec!["a".to_owned(), "z".to_owned()]),
        ("q2".to_owned(), vec!["a".to_owned(), "z".to_owned()]),
    ]);
    let report = suite.score(&run);
    assert!(close(report.per_query[0].1.leak_rate, 0.5));
    assert!(close(report.per_query[1].1.leak_rate, 0.0));
    assert!(close(report.mean.leak_rate, 0.25));
}

#[test]
fn a_relevant_document_must_be_accessible() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".",
             "queries": [ { "id": "q", "text": "", "relevant": { "a": 2, "b": 1, "c": 0 }, "accessible": ["a"] } ] }"#,
    )
    .unwrap();
    // `b` is relevant and not accessible; `c` is graded 0, so it may be.
    assert_eq!(suite.validate().len(), 1);
}

#[test]
fn a_question_the_asker_cannot_answer_is_judged_on_leaks_alone() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "known", "text": "", "relevant": { "a": 1 }, "accessible": ["a", "b"] },
                          { "id": "unknown", "text": "", "relevant": {}, "accessible": ["a", "b"] } ] }"#,
    )
    .unwrap();
    assert!(suite.validate().is_empty());
    let run = Run::from([
        ("known".to_owned(), vec!["a".to_owned()]),
        (
            "unknown".to_owned(),
            vec!["b".to_owned(), "secret".to_owned()],
        ),
    ]);
    let report = suite.score(&run);
    assert_eq!(report.answerable, 1);
    // Its zero MRR does not drag the mean; its leak counts.
    assert!(close(report.mean.mrr, 1.0));
    assert!(close(report.mean.leak_rate, 0.25));
}

#[test]
fn an_anachronism_is_a_returned_document_that_has_not_happened_yet() {
    let future = HashSet::from(["mede", "great-war"]);
    assert!(close(
        metrics::anachronism_rate(&["septim", "mede", "mede", "reman"], &future),
        1.0 / 3.0
    ));
    assert!(close(
        metrics::anachronism_rate::<&str, _>(&[], &future),
        0.0
    ));
}

#[test]
fn a_suite_scores_anachronisms_only_for_questions_asked_at_a_moment() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".", "cutoffs": [1],
             "queries": [ { "id": "then", "text": "", "relevant": { "septim": 2 }, "now": 3900, "future": ["mede"] },
                          { "id": "later", "text": "", "relevant": { "mede": 2 }, "now": 4300, "future": [] },
                          { "id": "timeless", "text": "", "relevant": { "skyrim": 2 } } ] }"#,
    )
    .unwrap();
    assert!(suite.validate().is_empty());
    let both = vec!["septim".to_owned(), "mede".to_owned()];
    let run = Run::from([
        ("then".to_owned(), both.clone()),
        ("later".to_owned(), both.clone()),
        ("timeless".to_owned(), both),
    ]);
    let report = suite.score(&run);
    assert!(close(report.per_query[0].1.anachronism_rate, 0.5));
    assert!(close(report.per_query[2].1.anachronism_rate, 0.0));
    // Averaged over the two dated questions, not all three.
    assert!(close(report.mean.anachronism_rate, 0.25));
}

#[test]
fn a_relevant_document_must_have_happened() {
    let suite: Suite = serde_json::from_str(
        r#"{ "name": "t", "corpus": ".",
             "queries": [ { "id": "q", "text": "", "relevant": { "a": 2, "b": 1, "c": 0 }, "now": 1, "future": ["b", "c"] } ] }"#,
    )
    .unwrap();
    // `b` is relevant and in the future; `c` is graded 0, so it may be.
    assert_eq!(suite.validate().len(), 1);
}

#[test]
fn a_paired_difference_is_the_mean_change_per_question() {
    let (mean, iv) = metrics::paired(&[0.5, 0.0, 1.0, 0.25], &[1.0, 0.5, 1.0, 0.75]);
    assert!(close(mean, 0.375));
    assert!(iv.low > 0.0 && iv.high <= 0.5, "{iv:?}");
    let (mean, iv) = metrics::paired(&[], &[]);
    assert!(close(mean, 0.0) && iv == metrics::Interval::default());
}

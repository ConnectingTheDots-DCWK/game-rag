use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::metrics;

/// Graded relevance judgements for one query: document id to grade. A grade
/// of `0` or less means not relevant (see [`crate::metrics`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Judgements(BTreeMap<String, i32>);

impl Judgements {
    /// The grade of `id`, `0` when it was not judged.
    #[must_use]
    pub fn grade(&self, id: &str) -> i32 {
        self.0.get(id).copied().unwrap_or(0)
    }

    /// How many documents are judged relevant (grade above zero).
    #[must_use]
    pub fn relevant_count(&self) -> usize {
        self.grades().filter(|&g| g > 0).count()
    }

    /// Every grade, in document-id order.
    pub fn grades(&self) -> impl Iterator<Item = i32> + '_ {
        self.0.values().copied()
    }
}

impl<K: Into<String>> FromIterator<(K, i32)> for Judgements {
    fn from_iter<I: IntoIterator<Item = (K, i32)>>(iter: I) -> Self {
        Self(iter.into_iter().map(|(k, g)| (k.into(), g)).collect())
    }
}

/// One query of a suite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Query {
    /// Unique within its suite; a run is keyed by it.
    pub id: String,
    /// What the player, NPC or system asked.
    pub text: String,
    /// Which documents answer it, and how well.
    pub relevant: Judgements,
}

/// A named set of queries with judgements: the unit an accuracy benchmark is
/// run on. Stored as JSON under `testbed/suites/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suite {
    /// Shown in reports.
    pub name: String,
    /// The corpus the judgements were made against, relative to the suite
    /// file. Document ids in [`Query::relevant`] are ids in that corpus.
    pub corpus: String,
    /// The cutoffs `@k` metrics are reported at.
    #[serde(default = "default_cutoffs")]
    pub cutoffs: Vec<usize>,
    /// The queries.
    pub queries: Vec<Query>,
}

fn default_cutoffs() -> Vec<usize> {
    vec![1, 5, 10]
}

/// What a retriever answered: query id to document ids in rank order.
pub type Run = BTreeMap<String, Vec<String>>;

/// Metrics for one query, or their mean over a suite.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Scores {
    /// Mean reciprocal rank (for one query, its reciprocal rank).
    pub mrr: f64,
    /// `(k, recall@k)` for each cutoff.
    pub recall: Vec<(usize, f64)>,
    /// `(k, precision@k)` for each cutoff.
    pub precision: Vec<(usize, f64)>,
    /// `(k, nDCG@k)` for each cutoff.
    pub ndcg: Vec<(usize, f64)>,
}

/// A run scored against a suite.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// The suite's name.
    pub suite: String,
    /// Per query id, in suite order.
    pub per_query: Vec<(String, Scores)>,
    /// The mean over every query of the suite. A query the run has no entry
    /// for scores zero and counts: missing an answer is a wrong answer.
    pub mean: Scores,
}

impl Suite {
    /// Problems that make a suite's numbers meaningless: duplicate query
    /// ids, a query with nothing relevant, a cutoff of zero.
    #[must_use]
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for q in &self.queries {
            if !seen.insert(&q.id) {
                problems.push(format!("query id `{}` appears more than once", q.id));
            }
            if q.relevant.relevant_count() == 0 {
                problems.push(format!("query `{}` has no relevant document", q.id));
            }
        }
        if self.cutoffs.contains(&0) {
            problems.push("a cutoff of 0 measures nothing".to_owned());
        }
        problems
    }

    /// Scores `run` against every query of this suite.
    #[must_use]
    pub fn score(&self, run: &Run) -> Report {
        let empty = Vec::new();
        let per_query: Vec<(String, Scores)> = self
            .queries
            .iter()
            .map(|q| {
                let ranked = run.get(&q.id).unwrap_or(&empty);
                (q.id.clone(), self.score_one(ranked, &q.relevant))
            })
            .collect();
        let mean = mean(&per_query, &self.cutoffs);
        Report {
            suite: self.name.clone(),
            per_query,
            mean,
        }
    }

    fn score_one(&self, ranked: &[String], qrels: &Judgements) -> Scores {
        let at = |f: fn(&[String], &Judgements, usize) -> f64| {
            self.cutoffs
                .iter()
                .map(|&k| (k, f(ranked, qrels, k)))
                .collect()
        };
        Scores {
            mrr: metrics::reciprocal_rank(ranked, qrels),
            recall: at(metrics::recall_at),
            precision: at(metrics::precision_at),
            ndcg: at(metrics::ndcg_at),
        }
    }
}

fn mean(per_query: &[(String, Scores)], cutoffs: &[usize]) -> Scores {
    if per_query.is_empty() {
        return Scores::default();
    }
    let n = per_query.len() as f64;
    let avg = |pick: fn(&Scores) -> &[(usize, f64)]| {
        cutoffs
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                (
                    k,
                    per_query.iter().map(|(_, s)| pick(s)[i].1).sum::<f64>() / n,
                )
            })
            .collect()
    };
    Scores {
        mrr: per_query.iter().map(|(_, s)| s.mrr).sum::<f64>() / n,
        recall: avg(|s| &s.recall),
        precision: avg(|s| &s.precision),
        ndcg: avg(|s| &s.ndcg),
    }
}

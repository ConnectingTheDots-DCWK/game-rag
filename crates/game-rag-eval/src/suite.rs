use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::metrics::{self, Interval};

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

    /// The ids graded above zero, in id order.
    pub fn relevant_ids(&self) -> impl Iterator<Item = &str> + '_ {
        self.0
            .iter()
            .filter(|(_, g)| **g > 0)
            .map(|(id, _)| id.as_str())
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
    /// The documents whoever asks may know — a character's scope. Absent:
    /// the whole corpus. A run is scored for [leaks](crate::metrics::leak_rate)
    /// against it, and every relevant document must be in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accessible: Option<Vec<String>>,
    /// When in the story it is asked, in the story's own units. Absent: at
    /// no particular time, and nothing is [future](Self::future).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<i64>,
    /// The documents that have not happened yet at [`now`](Self::now): a
    /// run is scored for [anachronisms](crate::metrics::anachronism_rate)
    /// against them, and none of them may be relevant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub future: Option<Vec<String>>,
}

/// A named set of queries with judgements: the unit an accuracy benchmark is
/// run on. Stored as JSON under `testbed/suites/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suite {
    /// Shown in reports.
    pub name: String,
    /// The corpus the judgements were made against, as a path relative to
    /// the suite file; the testbed's suites name a bake manifest. Document
    /// ids in [`Query::relevant`] are ids in that corpus.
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

/// Metrics for one query, or their mean over a suite: the set ADR
/// *retrieval-is-reported-as-hit-rate-mrr-ndcg-recall-and-leaks* chose,
/// under the names RAG evaluations use.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Scores {
    /// `(k, Hit Rate@k)` for each cutoff: did the answer reach the top `k`
    /// ([`metrics::hit_at`]).
    pub hit_rate: Vec<(usize, f64)>,
    /// Mean Reciprocal Rank (for one query, its reciprocal rank).
    pub mrr: f64,
    /// `(k, nDCG@k)` for each cutoff: the ranking, with grades.
    pub ndcg: Vec<(usize, f64)>,
    /// `(k, Recall@k)` for each cutoff: how many of the relevant documents,
    /// for questions that need more than one.
    pub recall: Vec<(usize, f64)>,
    /// The [Leak Rate](crate::metrics::leak_rate); 0 for a query with no
    /// `accessible` set, where nothing can leak.
    pub leak_rate: f64,
    /// The [Anachronism Rate](crate::metrics::anachronism_rate); 0 for a
    /// query with no `future`.
    pub anachronism_rate: f64,
}

/// A run scored against a suite.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// The suite's name.
    pub suite: String,
    /// Per query id, in suite order.
    pub per_query: Vec<(String, Scores)>,
    /// The means. Accuracy (Hit Rate, MRR, nDCG, Recall) is averaged over
    /// the answerable queries; leak over every query; anachronism over the
    /// queries asked at a `now`. A query the run has
    /// no entry for scores zero and counts: missing an answer is a wrong
    /// answer.
    pub mean: Scores,
    /// How many queries have a relevant document. The rest are asked by
    /// someone who cannot know the answer, and are judged on leaks alone.
    pub answerable: usize,
    /// The 95% interval on [`Scores::mrr`]: how far the mean could move on
    /// another sample of questions like these. Differences between two
    /// runs smaller than about half its width are noise.
    pub mrr_interval: Interval,
}

impl Suite {
    /// Problems that make a suite's numbers meaningless: duplicate query
    /// ids, a query with nothing relevant that does not say who asks, a
    /// relevant document the asker may not know, a relevant document that
    /// has not happened yet, a cutoff of zero.
    #[must_use]
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut seen = HashSet::new();
        for q in &self.queries {
            if !seen.insert(&q.id) {
                problems.push(format!("query id `{}` appears more than once", q.id));
            }
            if q.relevant.relevant_count() == 0 && q.accessible.is_none() {
                problems.push(format!("query `{}` has no relevant document", q.id));
            }
            if let Some(accessible) = &q.accessible {
                for id in q.relevant.relevant_ids() {
                    if !accessible.iter().any(|a| a == id) {
                        problems.push(format!(
                            "query `{}` judges `{id}` relevant but it is not accessible",
                            q.id
                        ));
                    }
                }
            }
            if let Some(future) = &q.future {
                for id in q.relevant.relevant_ids() {
                    if future.iter().any(|f| f == id) {
                        problems.push(format!(
                            "query `{}` judges `{id}` relevant but it has not happened yet",
                            q.id
                        ));
                    }
                }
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
                (q.id.clone(), self.score_one(ranked, q))
            })
            .collect();
        let answerable: Vec<bool> = self
            .queries
            .iter()
            .map(|q| q.relevant.relevant_count() > 0)
            .collect();
        let dated: Vec<bool> = self.queries.iter().map(|q| q.now.is_some()).collect();
        let mean = mean(&per_query, &answerable, &dated, &self.cutoffs);
        let rr: Vec<f64> = per_query
            .iter()
            .zip(&answerable)
            .filter(|(_, a)| **a)
            .map(|((_, s), _)| s.mrr)
            .collect();
        Report {
            suite: self.name.clone(),
            per_query,
            mean,
            answerable: rr.len(),
            mrr_interval: metrics::interval(&rr),
        }
    }

    fn score_one(&self, ranked: &[String], q: &Query) -> Scores {
        let qrels = &q.relevant;
        let at = |f: fn(&[String], &Judgements, usize) -> f64| {
            self.cutoffs
                .iter()
                .map(|&k| (k, f(ranked, qrels, k)))
                .collect()
        };
        Scores {
            hit_rate: at(metrics::hit_at),
            mrr: metrics::reciprocal_rank(ranked, qrels),
            ndcg: at(metrics::ndcg_at),
            recall: at(metrics::recall_at),
            leak_rate: q.accessible.as_ref().map_or(0.0, |a| {
                metrics::leak_rate(
                    ranked,
                    &a.iter().map(String::as_str).collect::<HashSet<_>>(),
                )
            }),
            anachronism_rate: q.future.as_ref().map_or(0.0, |f| {
                metrics::anachronism_rate(
                    ranked,
                    &f.iter().map(String::as_str).collect::<HashSet<_>>(),
                )
            }),
        }
    }
}

fn mean(
    per_query: &[(String, Scores)],
    answerable: &[bool],
    dated: &[bool],
    cutoffs: &[usize],
) -> Scores {
    let scored: Vec<&Scores> = per_query
        .iter()
        .zip(answerable)
        .filter(|(_, a)| **a)
        .map(|((_, s), _)| s)
        .collect();
    let all = per_query.len().max(1) as f64;
    let n = scored.len().max(1) as f64;
    let avg = |pick: fn(&Scores) -> &[(usize, f64)]| {
        cutoffs
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, scored.iter().map(|s| pick(s)[i].1).sum::<f64>() / n))
            .collect()
    };
    Scores {
        hit_rate: avg(|s| &s.hit_rate),
        mrr: scored.iter().map(|s| s.mrr).sum::<f64>() / n,
        ndcg: avg(|s| &s.ndcg),
        recall: avg(|s| &s.recall),
        leak_rate: per_query.iter().map(|(_, s)| s.leak_rate).sum::<f64>() / all,
        // A query asked at no moment scores 0, so summing every query is
        // summing the dated ones.
        anachronism_rate: per_query
            .iter()
            .map(|(_, s)| s.anachronism_rate)
            .sum::<f64>()
            / dated.iter().filter(|d| **d).count().max(1) as f64,
    }
}

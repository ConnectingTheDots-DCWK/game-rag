//! The standard ranking metrics, over one query's ranked ids and judgements.
//!
//! Conventions, the same as `trec_eval`'s so numbers can be compared with
//! published ones:
//!
//! - A judgement of `0` or less is **not relevant**; it is the same as no
//!   judgement. Grades above zero only matter to nDCG.
//! - A query with no relevant document scores `0.0` on every metric rather
//!   than `NaN`. A suite contains one only when the query says who asks
//!   (`accessible`) and that asker cannot know the answer: it is then judged
//!   on leaks alone, and left out of the accuracy means (ADR
//!   *a-question-its-asker-cannot-answer-is-judged-on-leaks*).
//!   [`crate::Suite::validate`] refuses any other.
//! - A ranked list may repeat an id; only its first occurrence counts, so a
//!   retriever cannot score twice for returning the same chunk twice.

use std::collections::HashSet;
use std::hash::BuildHasher;

use crate::Judgements;

/// Fraction of the relevant documents found in the first `k` ranks.
#[must_use]
pub fn recall_at<S: AsRef<str>>(ranked: &[S], qrels: &Judgements, k: usize) -> f64 {
    let relevant = qrels.relevant_count();
    if relevant == 0 {
        return 0.0;
    }
    hits_at(ranked, qrels, k) as f64 / relevant as f64
}

/// Fraction of the first `k` ranks that are relevant. Divides by `k`, not by
/// the length of a shorter list: returning fewer results is not rewarded.
#[must_use]
pub fn precision_at<S: AsRef<str>>(ranked: &[S], qrels: &Judgements, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    hits_at(ranked, qrels, k) as f64 / k as f64
}

/// `1 / rank` of the first relevant document, `0.0` if none was returned.
#[must_use]
pub fn reciprocal_rank<S: AsRef<str>>(ranked: &[S], qrels: &Judgements) -> f64 {
    first_occurrences(ranked)
        .position(|id| qrels.grade(id) > 0)
        .map_or(0.0, |i| 1.0 / (i + 1) as f64)
}

/// Normalised discounted cumulative gain at `k`, with exponential gain
/// (`2^grade - 1`) and a `log2(rank + 1)` discount.
#[must_use]
pub fn ndcg_at<S: AsRef<str>>(ranked: &[S], qrels: &Judgements, k: usize) -> f64 {
    let dcg: f64 = first_occurrences(ranked)
        .take(k)
        .enumerate()
        .map(|(i, id)| gain(qrels.grade(id)) / discount(i))
        .sum();
    let mut ideal: Vec<i32> = qrels.grades().filter(|&g| g > 0).collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = ideal
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(i, g)| gain(g) / discount(i))
        .sum();
    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

/// Fraction of the distinct returned ids that are not in `accessible`: what
/// a retriever handed to a character that the character may not know. Over
/// the whole list, not a cutoff — a leak at rank 50 is still a leak — and
/// `0.0` for an empty list. The only acceptable value is 0.
#[must_use]
pub fn leak_rate<S: AsRef<str>, H: BuildHasher>(
    ranked: &[S],
    accessible: &HashSet<&str, H>,
) -> f64 {
    let (mut returned, mut leaked) = (0usize, 0usize);
    for id in first_occurrences(ranked) {
        returned += 1;
        if !accessible.contains(id) {
            leaked += 1;
        }
    }
    if returned == 0 {
        0.0
    } else {
        leaked as f64 / returned as f64
    }
}

fn hits_at<S: AsRef<str>>(ranked: &[S], qrels: &Judgements, k: usize) -> usize {
    first_occurrences(ranked)
        .take(k)
        .filter(|id| qrels.grade(id) > 0)
        .count()
}

fn first_occurrences<S: AsRef<str>>(ranked: &[S]) -> impl Iterator<Item = &str> {
    let mut seen = HashSet::new();
    ranked
        .iter()
        .map(AsRef::as_ref)
        .filter(move |id| seen.insert(*id))
}

fn gain(grade: i32) -> f64 {
    if grade <= 0 {
        0.0
    } else {
        2f64.powi(grade) - 1.0
    }
}

fn discount(zero_based_rank: usize) -> f64 {
    ((zero_based_rank + 2) as f64).log2()
}

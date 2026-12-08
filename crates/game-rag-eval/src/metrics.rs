//! The standard ranking metrics, over one query's ranked ids and judgements.
//!
//! A report shows Hit Rate, MRR, nDCG, Recall and Leak Rate (ADR
//! *retrieval-is-reported-as-hit-rate-mrr-ndcg-recall-and-leaks*), and for
//! a question asked at a moment of the story, Anachronism Rate (ADR
//! *what-has-not-happened-is-not-retrieved*); [`precision_at`] stays for
//! callers who want it.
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

use serde::Serialize;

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

/// `1.0` if any relevant document is in the first `k` ranks, else `0.0`:
/// whether the answer reached a context of `k` results at all. Its mean
/// over queries is the **Hit Rate** (`trec_eval`'s `success@k`). Equal to
/// recall@k when a query has one relevant document; below it when a query
/// needs several, of which this asks for any.
#[must_use]
pub fn hit_at<S: AsRef<str>>(ranked: &[S], qrels: &Judgements, k: usize) -> f64 {
    if hits_at(ranked, qrels, k) > 0 {
        1.0
    } else {
        0.0
    }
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

/// Fraction of the distinct returned ids that are in `future`: what a
/// retriever handed to a character, asked at a moment of the story, that
/// has not happened yet. Counted like [`leak_rate`], over the whole list,
/// and `0.0` for an empty list; the decision it measures makes it 0.
#[must_use]
pub fn anachronism_rate<S: AsRef<str>, H: BuildHasher>(
    ranked: &[S],
    future: &HashSet<&str, H>,
) -> f64 {
    let (mut returned, mut early) = (0usize, 0usize);
    for id in first_occurrences(ranked) {
        returned += 1;
        if future.contains(id) {
            early += 1;
        }
    }
    if returned == 0 {
        0.0
    } else {
        early as f64 / returned as f64
    }
}

/// How much `after` differs from `before`, query by query (both in the same
/// order, one value per query): the mean of `after - before`, and its 95%
/// [`interval`]. Pairing removes how hard each question is from the
/// comparison, so it tells two runs apart on fewer questions than their
/// separate intervals would. An interval that does not contain 0 is a
/// difference. Values beyond the shorter of the two are ignored.
#[must_use]
pub fn paired(before: &[f64], after: &[f64]) -> (f64, Interval) {
    let diffs: Vec<f64> = before.iter().zip(after).map(|(b, a)| a - b).collect();
    let mean = if diffs.is_empty() {
        0.0
    } else {
        diffs.iter().sum::<f64>() / diffs.len() as f64
    };
    (mean, interval(&diffs))
}

/// A 95% confidence interval on a mean, by bootstrap over the queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Interval {
    /// The 2.5th percentile of the resampled means.
    pub low: f64,
    /// The 97.5th percentile.
    pub high: f64,
}

/// A 95% interval on the mean of `values` (one per query), by percentile
/// bootstrap: 2,000 resamples, from a fixed seed so the same values always
/// give the same interval. It says how far the mean could move on another
/// sample of questions like these; two runs whose means differ by less than
/// about half its width cannot be told apart. `[0, 0]` for no values.
#[must_use]
pub fn interval(values: &[f64]) -> Interval {
    const RESAMPLES: usize = 2000;
    if values.is_empty() {
        return Interval::default();
    }
    let n = values.len();
    // SplitMix64: enough for resampling, and no dependency or clock, so it
    // builds for wasm and repeats exactly.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut means: Vec<f64> = (0..RESAMPLES)
        .map(|_| {
            let sum: f64 = (0..n)
                .map(|_| {
                    let i = usize::try_from(next() % n as u64).expect("below n, a usize");
                    values[i]
                })
                .sum();
            sum / n as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    Interval {
        low: means[RESAMPLES * 25 / 1000],
        high: means[RESAMPLES * 975 / 1000 - 1],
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

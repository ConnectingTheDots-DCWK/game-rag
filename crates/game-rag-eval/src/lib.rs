//! Retrieval accuracy for `game-rag`.
//!
//! A **suite** is a set of queries, each with graded relevance judgements
//! (*qrels*): which documents answer it and how well. A **run** is what a
//! retriever answered: per query, document ids in rank order. Scoring a run
//! against a suite gives per-query metrics and their means.
//!
//! Nothing here knows how a retriever works: it compares ids. That is what
//! lets one suite judge a BM25 baseline, an embedding index and whatever
//! hybrid comes after on the same numbers.
//!
//! ```
//! use game_rag_eval::{Judgements, metrics};
//!
//! let qrels = Judgements::from_iter([("blacksmith-bio", 2), ("forge-quest", 1)]);
//! let ranked = ["tavern", "blacksmith-bio", "forge-quest"];
//! assert_eq!(metrics::recall_at(&ranked, &qrels, 2), 0.5);
//! assert_eq!(metrics::hit_at(&ranked, &qrels, 2), 1.0);
//! assert_eq!(metrics::reciprocal_rank(&ranked, &qrels), 0.5);
//! ```

pub mod metrics;
mod suite;

pub use suite::{Judgements, Query, Report, Run, Scores, Suite};

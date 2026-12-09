//! Game-aware scoring (ADR *scoring-is-game-aware*): what a retrieval asks,
//! what it returns, and how candidates are ranked.
//!
//! A candidate chunk gets an [`Explanation`]: every term that could move it,
//! raw and normalised. A [`Scorer`] turns that into one number. The default
//! scorer is [`Weights`], a weighted sum; a host that wants another rule
//! implements the trait, and still gets the same explanation to log.

use std::fmt;

use crate::{DocId, Valid};

/// Turns a candidate's terms into its score. Higher ranks first.
pub trait Scorer: fmt::Debug {
    /// The score of a candidate with these terms.
    fn score(&self, terms: &Explanation) -> f32;
}

/// The default scorer's weights, and the knobs retrieval itself uses.
///
/// Every default is a starting point to tune on a suite, not a measured
/// optimum: the scoring ADR stays *Proposed* until the suites say which
/// terms earn their place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    /// Dense similarity, min-max normalised over the candidates.
    pub dense: f32,
    /// BM25, min-max normalised over the candidates.
    pub lexical: f32,
    /// The share of a query's distinct words, occurring anywhere in the
    /// scope's loaded set, at or below which BM25 is left out of the query;
    /// it counts in full from twice this share, and fades in between. A
    /// query asked in another language than the loaded text matches only
    /// words the languages happen to share, which ranks noise; one asked in
    /// the text's language matches most of its words. 0 always counts BM25.
    pub lexical_coverage: f32,
    /// The document's importance, squashed into (-1, 1) by `tanh`.
    pub importance: f32,
    /// Closeness in story time to the query's `now`: 1 at `now`, halving
    /// every [`story_half_life`](Self::story_half_life) units into the past.
    pub story: f32,
    /// The game's units per halving of the story term.
    pub story_half_life: f32,
    /// Subtracted from a chunk the scope was recently given (see
    /// [`Rag::mark_used`](crate::Rag::mark_used)).
    pub novelty: f32,
    /// Multiplies the host's per-query boosts.
    pub boost: f32,
    /// A linked document's best chunk joins the results at this fraction
    /// of the linking hit's score; 0 turns link expansion off. Each hit
    /// brings one linked document, the one whose best chunk is most similar
    /// to the query, among those not already in the results.
    pub link: f32,
    /// The same for a link followed backwards: a hit pulls in a document
    /// that links to it. 0 follows links forwards only.
    pub backlink: f32,
    /// Multiplies the score of a chunk whose interval has ended at the
    /// query's `now`, so a current fact outranks an ended one as relevant
    /// (ADR *what-has-not-happened-is-not-retrieved*). Below 1 sinks it; 1
    /// leaves it as it is. A negative score sinks by the same share of its
    /// size, rather than rising as a product would.
    pub ended: f32,
    /// The least summary similarity at which an accessible but unloaded
    /// document is reported as unreached. Model-dependent: e5's cosines
    /// sit high, so its useful range is roughly 0.8–0.9.
    pub unreached_threshold: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            dense: 0.7,
            lexical: 0.3,
            lexical_coverage: 0.15,
            importance: 0.1,
            story: 0.1,
            story_half_life: 100.0,
            novelty: 0.2,
            boost: 1.0,
            link: 0.75,
            backlink: 0.75,
            unreached_threshold: 0.8,
            ended: 1.0,
        }
    }
}

impl Scorer for Weights {
    fn score(&self, t: &Explanation) -> f32 {
        let sum = self.dense * t.dense_norm
            + self.lexical * t.lexical_norm
            + self.importance * t.importance
            + self.story * t.story
            - self.novelty * t.novelty
            + self.boost * t.boost;
        if t.ended {
            sum - (1.0 - self.ended) * sum.abs()
        } else {
            sum
        }
    }
}

/// Every term of a candidate's score, so a host can see why it ranked
/// where it did.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Explanation {
    /// Cosine similarity to the query.
    pub dense: f32,
    /// `dense`, min-max normalised over this retrieval's candidates.
    pub dense_norm: f32,
    /// BM25 score; 0 if no query term occurs in the chunk.
    pub lexical: f32,
    /// `lexical`, min-max normalised over this retrieval's candidates, then
    /// scaled by how much of the query the loaded set covers (see
    /// [`Weights::lexical_coverage`]).
    pub lexical_norm: f32,
    /// The share of the query's distinct words that occur in the scope's
    /// loaded set: the same for every candidate of one retrieval.
    pub coverage: f32,
    /// The document's importance through `tanh`, in (-1, 1).
    pub importance: f32,
    /// Story-time closeness in [0, 1]: 0 if the query has no `now`, the
    /// document no story time, or it is set after `now`.
    pub story: f32,
    /// 1 if the scope was recently given this chunk, else 0.
    pub novelty: f32,
    /// The host's boost for the document in this query; 0 if none.
    pub boost: f32,
    /// Whether the chunk's interval ended at or before the query's `now`:
    /// it is retrieved as past (see [`Weights::ended`]).
    pub ended: bool,
    /// Set when the chunk joined through a link from this document's hit,
    /// rather than on its own score.
    pub linked_from: Option<DocId>,
}

/// What a retrieval asks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Query<'a> {
    /// The query's words, for BM25. Empty: dense only.
    pub text: &'a str,
    /// Its embedding, from the packs' model.
    pub embedding: &'a [f32],
    /// How many chunks to return.
    pub k: usize,
    /// The story's present, in the units the packs' story times and
    /// intervals use. A chunk that has not begun by then is not retrieved,
    /// and one that has ended is retrieved as past; `None` filters nothing.
    pub now: Option<i64>,
    /// Per-document boosts for this query, scaled by [`Weights::boost`].
    pub boosts: &'a [(DocId, f32)],
    /// Overrides the scope's weights for this query.
    pub weights: Option<&'a Weights>,
    /// Replaces the weighted sum for this query; the weights still set
    /// link expansion and the unreached threshold.
    pub scorer: Option<&'a dyn Scorer>,
    /// How many unreached documents to report at most.
    pub unreached: usize,
}

/// One retrieved chunk, scored and explained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scored<'a> {
    /// The document it belongs to.
    pub doc: DocId,
    /// Its index within the document.
    pub chunk: u32,
    /// Its text.
    pub text: &'a str,
    /// When it is true in the world.
    pub valid: Valid,
    /// The scorer's verdict.
    pub score: f32,
    /// Why.
    pub explanation: Explanation,
}

/// A document the scope may access but has not loaded, whose summary is
/// close to the query: what the character would know if it "remembered"
/// (ADR *a-scope-knows-what-it-has-not-loaded*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unreached {
    /// The document.
    pub doc: DocId,
    /// Cosine of its summary vector with the query.
    pub similarity: f32,
}

/// What a retrieval returns.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Retrieval<'a> {
    /// The best chunks among those loaded, best first.
    pub hits: Vec<Scored<'a>>,
    /// Accessible documents not loaded that look relevant, most similar
    /// first: load them, or say the character is trying to remember.
    pub unreached: Vec<Unreached>,
}

/// Min-max into [0, 1]; all equal maps to 1 if positive (they all match
/// equally) and 0 if not (none matches).
pub(crate) fn normalise(values: &mut [f32]) {
    let (lo, hi) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
    for v in values {
        *v = if hi > lo {
            (*v - lo) / (hi - lo)
        } else if hi > 0.0 {
            1.0
        } else {
            0.0
        };
    }
}

/// How much BM25 counts for a query covering `coverage` of its words:
/// nothing up to `floor`, all of it from twice `floor`, linear between.
pub(crate) fn lexical_gate(coverage: f32, floor: f32) -> f32 {
    if floor <= 0.0 {
        1.0
    } else {
        ((coverage - floor) / floor).clamp(0.0, 1.0)
    }
}

/// The story term: 1 at `now`, halving every `half_life` units into the
/// past, 0 for the future or when either side has no time.
pub(crate) fn story(now: Option<i64>, at: Option<i64>, half_life: f32) -> f32 {
    match (now, at) {
        (Some(now), Some(at)) if at <= now && half_life > 0.0 => {
            0.5f32.powf((now - at) as f32 / half_life)
        }
        _ => 0.0,
    }
}

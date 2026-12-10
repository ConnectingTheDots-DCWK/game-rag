//! `Rag`: the open packs, the shared pool, and the scopes over it.
//!
//! A scope holds two sets of document ids — accessible and loaded — and a
//! search runs over their intersection only, applied before anything is
//! ranked (ADR *selection-is-by-document-id*). The library keeps
//! `loaded ⊆ accessible` itself: loading a document a scope may not see is
//! refused, and revoking one it has loaded unloads it. So the search set is
//! simply what is loaded, held as a bitmask over the pool's slots and
//! updated per document as the sets change.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::embed::{Embedder, Kind};
use crate::kernels::{self, ScanInput, TopK};
use crate::lexical;
use crate::pack::{DocumentMeta, ModelInfo, Pack, Valid};
use crate::pool::Pool;
use crate::score::{self, Explanation, Query, Retrieval, Scored, Scorer, Unreached, Weights};
use crate::{DocId, Error};

/// How many i8 candidates per requested hit are re-scored in f32. The
/// vector-search spike found four restores recall@10 to 1.000.
const RESCORE_FACTOR: usize = 4;

/// The budget a new `Rag` starts with, before the host sets its own: the
/// low end of the range ADR *retrieval-runs-on-the-cpu-in-system-ram* names.
pub const DEFAULT_BUDGET: usize = 512 * 1024 * 1024;

/// A handle to a scope. Stale handles — to a dropped scope — are refused,
/// never confused with a newer scope in the same slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeId {
    index: u32,
    generation: u32,
}

#[derive(Debug, Default)]
struct Scope {
    accessible: HashSet<DocId>,
    loaded: HashSet<DocId>,
    /// Bit per pool slot: set for every slot of every loaded document.
    mask: Vec<u64>,
    /// The loaded chunks, and their length in terms: BM25's statistics,
    /// kept as documents load and unload rather than summed per query.
    chunks: usize,
    length: u64,
    /// Bit per catalogued document: set for those accessible and not
    /// loaded, the ones an unreached search looks at.
    reach: Vec<u64>,
    weights: Weights,
    /// Chunks the host says it recently gave this scope, oldest first, at
    /// most [`NOVELTY_MEMORY`]. Bounded so a scope's state cannot grow, and
    /// small enough (about 1 KiB) to leave out of the pool's budget.
    used: VecDeque<(DocId, u32)>,
}

/// How many recently used chunks a scope remembers for the novelty term:
/// a few prompts' worth.
pub const NOVELTY_MEMORY: usize = 64;

impl Scope {
    fn set_reach(&mut self, doc: u32, on: bool) {
        let w = doc as usize / 64;
        if self.reach.len() <= w {
            self.reach.resize(w + 1, 0);
        }
        if on {
            self.reach[w] |= 1 << (doc % 64);
        } else {
            self.reach[w] &= !(1 << (doc % 64));
        }
    }

    fn set_bits(&mut self, slots: std::ops::Range<u32>, on: bool, slot_count: usize) {
        let words = slot_count.div_ceil(64);
        if self.mask.len() < words {
            self.mask.resize(words, 0);
        }
        for s in slots {
            let (w, b) = (s as usize / 64, s % 64);
            if on {
                self.mask[w] |= 1 << b;
            } else {
                self.mask[w] &= !(1 << b);
            }
        }
    }
}

#[derive(Debug, Default)]
struct ScopeSlot {
    generation: u32,
    scope: Option<Scope>,
}

/// One retrieved chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit<'a> {
    /// The document it belongs to.
    pub doc: DocId,
    /// Its index within the document.
    pub chunk: u32,
    /// Cosine similarity to the query.
    pub score: f32,
    /// Its text.
    pub text: &'a str,
}

/// Memory the pool holds, against its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Bytes held against the budget: resident documents, held or cached,
    /// and the word index they share.
    pub used: usize,
    /// Bytes held by documents some scope has loaded; eviction cannot free
    /// these.
    pub held: usize,
    /// The budget.
    pub budget: usize,
    /// Bytes of the open packs' summary table, outside the budget: one
    /// i8 vector per document, fixed once the packs are open.
    pub summaries: usize,
    /// Bytes of `used` no one document's bytes include: the word index's
    /// vocabulary, its tables, and the room its lists keep to grow into.
    pub shared: usize,
}

/// game-rag's runtime: open packs, a pool of loaded documents, scopes.
///
/// Mutations take `&mut self` and searches `&self`, with no locks and no
/// threads inside: a host that searches from several threads shares it as
/// it shares any `Sync` value, and one that does not pays nothing.
#[derive(Debug)]
pub struct Rag {
    model: Option<ModelInfo>,
    packs: Vec<Pack>,
    /// Every open document: its pack, its index there, and its index in
    /// the summary table.
    catalogue: HashMap<DocId, (usize, usize, u32)>,
    /// Every open document's summary vector, i8 like the pool's codes and
    /// indexed by catalogue order: what unreached searches scan. Contiguous
    /// and a quarter the size of the f32 summaries in the packs, because the
    /// scan reads all of a scope's unloaded documents for every query.
    summary_codes: Vec<i8>,
    summary_scales: Vec<f32>,
    /// Catalogue order → (pack, index in pack).
    entries: Vec<(usize, usize)>,
    /// Catalogue order → the earliest `from` of the document's chunks: an
    /// unreached search leaves out what has not begun without loading it.
    begins: Vec<i64>,
    /// For each document, the open documents that link to it, so link
    /// expansion can follow a link backwards from where it points.
    backlinks: HashMap<DocId, Vec<DocId>>,
    pool: Pool,
    scopes: Vec<ScopeSlot>,
    free_scopes: Vec<u32>,
}

impl Default for Rag {
    fn default() -> Self {
        Self::new()
    }
}

impl Rag {
    /// An empty runtime with [`DEFAULT_BUDGET`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            model: None,
            packs: Vec::new(),
            catalogue: HashMap::new(),
            summary_codes: Vec::new(),
            summary_scales: Vec::new(),
            entries: Vec::new(),
            begins: Vec::new(),
            backlinks: HashMap::new(),
            pool: Pool::new(DEFAULT_BUDGET),
            scopes: Vec::new(),
            free_scopes: Vec::new(),
        }
    }

    /// Adds a pack's documents to what scopes can be granted. Refused if its
    /// model differs from the packs already open, or if it repeats a
    /// document id one of them has.
    pub fn open_pack(&mut self, pack: Pack) -> Result<(), Error> {
        if let Some(model) = &self.model
            && model != pack.model()
        {
            return Err(Error::ModelMismatch {
                expected: model.label(),
                found: pack.model_label(),
            });
        }
        if let Some(dup) = pack
            .documents()
            .find(|d| self.catalogue.contains_key(&d.id))
        {
            return Err(Error::DuplicateDocument(dup.id));
        }
        let p = self.packs.len();
        for (i, d) in pack.documents().enumerate() {
            let g = u32::try_from(self.entries.len()).expect("under u32::MAX documents");
            self.catalogue.insert(d.id, (p, i, g));
            self.entries.push((p, i));
            self.begins.push(pack.docs[i].begins);
            let (codes, scale) = kernels::quantise(&pack.summary(i));
            self.summary_codes.extend(codes);
            self.summary_scales.push(scale);
            for to in &d.links {
                self.backlinks.entry(*to).or_default().push(d.id);
            }
        }
        if self.model.is_none() {
            self.pool.dim = pack.model().dim as usize;
            self.model = Some(pack.model().clone());
        }
        self.packs.push(pack);
        Ok(())
    }

    /// The embedding model of the open packs, once one is open.
    #[must_use]
    pub fn model(&self) -> Option<&ModelInfo> {
        self.model.as_ref()
    }

    /// What is known about a document of an open pack, loaded or not.
    #[must_use]
    pub fn document(&self, id: DocId) -> Option<&DocumentMeta> {
        self.catalogue
            .get(&id)
            .map(|&(p, i, _)| &self.packs[p].docs[i].meta)
    }

    /// A new scope, with nothing accessible and nothing loaded.
    pub fn create_scope(&mut self) -> ScopeId {
        let index = self.free_scopes.pop().unwrap_or_else(|| {
            self.scopes.push(ScopeSlot::default());
            u32::try_from(self.scopes.len() - 1).expect("under u32::MAX scopes")
        });
        let slot = &mut self.scopes[index as usize];
        slot.scope = Some(Scope::default());
        ScopeId {
            index,
            generation: slot.generation,
        }
    }

    /// Drops a scope, unloading everything it loaded.
    pub fn drop_scope(&mut self, id: ScopeId) -> Result<(), Error> {
        let loaded: Vec<DocId> = self.scope(id)?.loaded.iter().copied().collect();
        for d in &loaded {
            self.pool.release(d);
        }
        let slot = &mut self.scopes[id.index as usize];
        slot.scope = None;
        slot.generation = slot.generation.wrapping_add(1);
        self.free_scopes.push(id.index);
        Ok(())
    }

    fn scope(&self, id: ScopeId) -> Result<&Scope, Error> {
        self.scopes
            .get(id.index as usize)
            .filter(|s| s.generation == id.generation)
            .and_then(|s| s.scope.as_ref())
            .ok_or(Error::UnknownScope)
    }

    fn scope_mut(&mut self, id: ScopeId) -> Result<&mut Scope, Error> {
        self.scopes
            .get_mut(id.index as usize)
            .filter(|s| s.generation == id.generation)
            .and_then(|s| s.scope.as_mut())
            .ok_or(Error::UnknownScope)
    }

    /// Makes documents accessible to a scope. All or nothing: an unknown
    /// id refuses the whole call.
    pub fn grant(&mut self, scope: ScopeId, docs: &[DocId]) -> Result<(), Error> {
        if let Some(&d) = docs.iter().find(|d| !self.catalogue.contains_key(d)) {
            return Err(Error::UnknownDocument(d));
        }
        let reach: Vec<u32> = docs.iter().map(|d| self.catalogue[d].2).collect();
        let s = self.scope_mut(scope)?;
        for (d, g) in docs.iter().zip(reach) {
            s.accessible.insert(*d);
            if !s.loaded.contains(d) {
                s.set_reach(g, true);
            }
        }
        Ok(())
    }

    /// Makes documents inaccessible to a scope, unloading any it has
    /// loaded. Ids it never had are ignored.
    pub fn revoke(&mut self, scope: ScopeId, docs: &[DocId]) -> Result<(), Error> {
        let loaded: Vec<DocId> = {
            let s = self.scope(scope)?;
            docs.iter()
                .filter(|d| s.loaded.contains(d))
                .copied()
                .collect()
        };
        self.unload(scope, &loaded)?;
        let reach: Vec<Option<u32>> = docs
            .iter()
            .map(|d| self.catalogue.get(d).map(|c| c.2))
            .collect();
        let s = self.scope_mut(scope)?;
        for (d, g) in docs.iter().zip(reach) {
            s.accessible.remove(d);
            if let Some(g) = g {
                s.set_reach(g, false);
            }
        }
        Ok(())
    }

    /// Loads documents into a scope, making them searchable by it. Each must
    /// be accessible to it. All or nothing: if one cannot be loaded —
    /// not accessible, or over budget — the ones this call loaded are
    /// unloaded again and the error says why.
    pub fn load(&mut self, scope: ScopeId, docs: &[DocId]) -> Result<(), Error> {
        {
            let s = self.scope(scope)?;
            if let Some(&d) = docs.iter().find(|d| !s.accessible.contains(d)) {
                return Err(Error::NotAccessible(d));
            }
        }
        let mut done = Vec::with_capacity(docs.len());
        for &d in docs {
            if self.scope(scope)?.loaded.contains(&d) {
                continue;
            }
            let (p, i, g) = self.catalogue[&d];
            let pack = &self.packs[p];
            match self.pool.acquire(d, p, || pack.body(i)) {
                Ok(slots) => {
                    let count = self.pool.slot_count();
                    let length = self.pool.index.length(slots.clone());
                    let s = self.scope_mut(scope)?;
                    s.chunks += slots.len();
                    s.length += length;
                    s.loaded.insert(d);
                    s.set_bits(slots, true, count);
                    s.set_reach(g, false);
                    done.push(d);
                }
                Err(e) => {
                    self.unload(scope, &done)?;
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Unloads documents from a scope. Each stays in the pool, evictable,
    /// once no scope holds it. Ids it has not loaded are ignored.
    pub fn unload(&mut self, scope: ScopeId, docs: &[DocId]) -> Result<(), Error> {
        self.scope(scope)?;
        for d in docs {
            if !self.scope_mut(scope)?.loaded.remove(d) {
                continue;
            }
            let slots = self
                .pool
                .resident(d)
                .expect("a loaded document is resident")
                .slots
                .clone();
            let count = self.pool.slot_count();
            let g = self.catalogue[d].2;
            let length = self.pool.index.length(slots.clone());
            let s = self.scope_mut(scope)?;
            s.chunks -= slots.len();
            s.length -= length;
            s.set_bits(slots, false, count);
            // Loaded implies accessible, so it is unreached again.
            s.set_reach(g, true);
            self.pool.release(d);
        }
        Ok(())
    }

    /// Whether a scope may see a document.
    pub fn is_accessible(&self, scope: ScopeId, doc: DocId) -> Result<bool, Error> {
        Ok(self.scope(scope)?.accessible.contains(&doc))
    }

    /// Whether a scope has a document loaded.
    pub fn is_loaded(&self, scope: ScopeId, doc: DocId) -> Result<bool, Error> {
        Ok(self.scope(scope)?.loaded.contains(&doc))
    }

    /// Sets the pool's budget in bytes, evicting cached documents no scope
    /// holds until within it. Documents scopes hold are never evicted; if
    /// they alone exceed the new budget, later loads are refused until
    /// enough is unloaded.
    pub fn set_budget(&mut self, bytes: usize) {
        self.pool.set_budget(bytes);
    }

    /// What the pool holds against its budget.
    #[must_use]
    pub fn memory(&self) -> Memory {
        Memory {
            summaries: self.summary_codes.len() + self.summary_scales.len() * size_of::<f32>(),
            used: self.pool.used(),
            shared: self.pool.index.shared(),
            held: self
                .pool
                .residents()
                .filter(|r| r.holders > 0)
                .map(|r| r.bytes)
                .sum(),
            budget: self.pool.budget,
        }
    }

    /// The bytes a resident document costs, or `None` if it is not resident.
    #[must_use]
    pub fn resident_bytes(&self, doc: DocId) -> Option<usize> {
        self.pool.resident(&doc).map(|r| r.bytes)
    }

    /// [`search`](Self::search) for a query in words, embedded with
    /// `embedder`. Refused if the embedder's model is not the packs': its
    /// vectors would not be comparable with theirs.
    pub fn search_text(
        &self,
        embedder: &mut dyn Embedder,
        scope: ScopeId,
        text: &str,
        k: usize,
    ) -> Result<Vec<Hit<'_>>, Error> {
        self.scope(scope)?;
        let query = self.embed_query(embedder, text)?;
        self.search(scope, &query, k)
    }

    fn embed_query(&self, embedder: &mut dyn Embedder, text: &str) -> Result<Vec<f32>, Error> {
        if let Some(model) = &self.model
            && model != embedder.model()
        {
            return Err(Error::ModelMismatch {
                expected: model.label(),
                found: embedder.model().label(),
            });
        }
        Ok(embedder.embed(Kind::Query, &[text])?.remove(0))
    }

    fn unit_query(&self, query: &[f32]) -> Result<Vec<f32>, Error> {
        let dim = self.pool.dim;
        if query.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                found: query.len(),
            });
        }
        let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err(Error::InvalidQuery);
        }
        Ok(query.iter().map(|x| x / norm).collect())
    }

    /// The exact cosine of the chunk in `slot` with a unit-length query.
    fn exact(&self, slot: u32, query: &[f32]) -> f32 {
        let (r, chunk) = self.pool.locate(slot);
        self.packs[r.pack].dot(r.vectors_at, chunk as usize, query)
    }

    /// Sets the weights a scope's retrievals use unless a query overrides
    /// them.
    pub fn set_weights(&mut self, scope: ScopeId, weights: Weights) -> Result<(), Error> {
        self.scope_mut(scope)?.weights = weights;
        Ok(())
    }

    /// Tells the scope these chunks were just given to it — put in a
    /// prompt — so the novelty term ranks them lower for a while and a
    /// character does not repeat itself. Keeps the last
    /// [`NOVELTY_MEMORY`].
    pub fn mark_used(&mut self, scope: ScopeId, chunks: &[(DocId, u32)]) -> Result<(), Error> {
        let used = &mut self.scope_mut(scope)?.used;
        for c in chunks {
            used.retain(|u| u != c);
            used.push_back(*c);
            if used.len() > NOVELTY_MEMORY {
                used.pop_front();
            }
        }
        Ok(())
    }

    /// Forgets what the scope was given: a new scene, a new conversation.
    pub fn reset_novelty(&mut self, scope: ScopeId) -> Result<(), Error> {
        self.scope_mut(scope)?.used.clear();
        Ok(())
    }

    /// [`retrieve`](Self::retrieve) for a query in words, embedded with
    /// `embedder`, with the scope's weights and up to three unreached
    /// documents.
    pub fn retrieve_text(
        &self,
        embedder: &mut dyn Embedder,
        scope: ScopeId,
        text: &str,
        k: usize,
    ) -> Result<Retrieval<'_>, Error> {
        self.scope(scope)?;
        let embedding = self.embed_query(embedder, text)?;
        self.retrieve(
            scope,
            &Query {
                text,
                embedding: &embedding,
                k,
                unreached: 3,
                ..Query::default()
            },
        )
    }

    /// `mask` with the bits cleared whose `begins` is after `now`: what a
    /// query asked at `now` may see (ADR
    /// *what-has-not-happened-is-not-retrieved*). Built once per query, one
    /// comparison per set bit, so the scan's kernel stays as it is; borrowed
    /// as it is when there is no `now`.
    fn begun(mask: &[u64], now: Option<i64>, begins: impl Fn(usize) -> i64) -> Cow<'_, [u64]> {
        let Some(now) = now else {
            return Cow::Borrowed(mask);
        };
        let mut out = mask.to_vec();
        for (w, word) in out.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if begins(w * 64 + b) > now {
                    *word &= !(1 << b);
                }
            }
        }
        Cow::Owned(out)
    }

    /// The best `k` chunks the scope has loaded for a query, scored by every
    /// term of the scoring ADR and explained, plus the accessible documents
    /// it has not loaded that look relevant.
    ///
    /// Candidates are the best by dense similarity and the best by BM25,
    /// both found within the scope's loaded set — BM25 only if enough of the
    /// query's words occur there ([`Weights::lexical_coverage`]); each is
    /// scored; then each
    /// of the top `k` may pull in the best chunk of a document it links to,
    /// if the scope has that loaded too. Nothing outside the scope's loaded
    /// set is ever a hit, and nothing outside its accessible set is ever
    /// unreached.
    ///
    /// With a `now`, a chunk whose interval has not begun is none of these:
    /// not a dense or BM25 candidate, not a link's chunk, and a document
    /// none of whose chunks has begun is not unreached. A chunk that has
    /// ended is still retrieved, marked [`Explanation::ended`] and scored
    /// by [`Weights::ended`].
    pub fn retrieve(&self, scope: ScopeId, ask: &Query<'_>) -> Result<Retrieval<'_>, Error> {
        let s = self.scope(scope)?;
        if self.model.is_none() {
            return Ok(Retrieval::default());
        }
        let query = self.unit_query(ask.embedding)?;
        let weights = ask.weights.unwrap_or(&s.weights);
        let scorer: &dyn Scorer = ask.scorer.unwrap_or(weights);
        let mut out = Retrieval::default();
        let visible = Self::begun(&s.mask, ask.now, |slot| self.pool.valid[slot].0);
        let is_visible = |slot: u32| visible[slot as usize / 64] & (1 << (slot % 64)) != 0;

        // The terms that do not depend on the other candidates.
        let terms = |slot: u32| {
            let (r, chunk) = self.pool.locate(slot);
            let meta = self
                .document(r.id)
                .expect("a resident document is catalogued");
            Explanation {
                dense: self.exact(slot, &query),
                importance: meta.importance.tanh(),
                story: score::story(ask.now, meta.story_time, weights.story_half_life),
                novelty: if s.used.contains(&(r.id, chunk)) {
                    1.0
                } else {
                    0.0
                },
                // A fold from +0, not `sum`: an f32 sum starts at -0, which
                // would show as `boost: -0.0` in every explanation.
                boost: ask
                    .boosts
                    .iter()
                    .filter(|(d, _)| *d == r.id)
                    .fold(0.0, |a, (_, b)| a + b),
                // An open end is i64::MAX, which no `now` reaches.
                ended: ask.now.is_some_and(|now| {
                    Valid::decode(self.pool.valid[slot as usize])
                        .to
                        .is_some_and(|to| to <= now)
                }),
                ..Explanation::default()
            }
        };

        if ask.k > 0 {
            let n = ask.k.saturating_mul(RESCORE_FACTOR).max(32);
            let input = ScanInput {
                dim: self.pool.dim,
                codes: &self.pool.codes,
                scales: &self.pool.scales,
                mask: &visible,
            };
            let mut slots: Vec<u32> = kernels::scan(&input, &query, n)
                .into_iter()
                .map(|c| c.slot)
                .collect();
            let mut words: Vec<String> = lexical::terms(ask.text).collect();
            words.sort_unstable();
            words.dedup();
            let (bm25, touched, matched) = lexical::bm25(
                &self.pool.index,
                &s.mask,
                &words,
                (s.chunks, s.length),
                self.pool.slot_count(),
            );
            let coverage = if words.is_empty() {
                0.0
            } else {
                matched as f32 / words.len() as f32
            };
            let gate = score::lexical_gate(coverage, weights.lexical_coverage);
            // BM25's own candidates join only when BM25 counts: otherwise
            // they would be ranked by their vectors alone, which already
            // chose the dense candidates, and would only widen the min-max
            // range the dense term is normalised over.
            if gate > 0.0 {
                let mut lexical: Vec<(u32, f32)> = touched
                    .iter()
                    .filter(|&&slot| is_visible(slot))
                    .map(|&slot| (slot, bm25[slot as usize]))
                    .collect();
                // Only which n join matters, not their order: the slots are
                // sorted next. Common words touch about half of a pool, and
                // sorting all of them to keep n took 0.96 ms of a query over
                // 100k chunks; selecting takes 0.1 ms. The comparison is a
                // total order, so the n are the ones a sort would keep.
                if lexical.len() > n {
                    lexical
                        .select_nth_unstable_by(n, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    lexical.truncate(n);
                }
                slots.extend(lexical.iter().map(|&(slot, _)| slot));
            }
            slots.sort_unstable();
            slots.dedup();

            let mut candidates: Vec<(u32, Explanation)> = slots
                .iter()
                .map(|&slot| {
                    let mut e = terms(slot);
                    e.lexical = bm25[slot as usize];
                    e.coverage = coverage;
                    (slot, e)
                })
                .collect();
            let mut dense: Vec<f32> = candidates.iter().map(|(_, e)| e.dense).collect();
            let mut lex: Vec<f32> = candidates.iter().map(|(_, e)| e.lexical).collect();
            score::normalise(&mut dense);
            score::normalise(&mut lex);
            for ((_, e), (d, l)) in candidates.iter_mut().zip(dense.into_iter().zip(lex)) {
                e.dense_norm = d;
                e.lexical_norm = l * gate;
            }
            let rank = |v: &mut Vec<(u32, Explanation, f32)>| {
                v.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
            };
            let mut scored: Vec<(u32, Explanation, f32)> = candidates
                .into_iter()
                .map(|(slot, e)| (slot, e, scorer.score(&e)))
                .collect();
            rank(&mut scored);
            scored.truncate(ask.k);

            if weights.link > 0.0 || weights.backlink > 0.0 {
                let mut present: HashSet<DocId> = scored
                    .iter()
                    .map(|&(slot, ..)| self.pool.locate(slot).0.id)
                    .collect();
                let mut linked = Vec::new();
                // A page linked from several hits is weighed once a query:
                // on a wiki the hits share most of their links, and scoring
                // them again for each hit made retrieval 70% slower.
                let mut weighed: HashMap<DocId, Option<(u32, f32)>> = HashMap::new();
                for &(slot, _, parent) in &scored {
                    let from = self.pool.locate(slot).0.id;
                    let forward = self
                        .document(from)
                        .expect("catalogued")
                        .links
                        .iter()
                        .map(|l| (l, weights.link));
                    let backward = self
                        .backlinks
                        .get(&from)
                        .into_iter()
                        .flatten()
                        .map(|l| (l, weights.backlink));
                    // Only the link most similar to the query joins. Every
                    // link of one hit would join at the same score, so a page
                    // with dozens of links (a wiki's) filled the top k in pack
                    // order: on UESP, 31 links a page, the hop questions found
                    // both pages 53% of the time, and 65% with one link per
                    // hit, while SCP's gain from links stayed whole
                    // (docs/research/distractors).
                    let mut chosen: Option<(u32, f32, f32)> = None;
                    for (link, fraction) in forward.chain(backward) {
                        if fraction <= 0.0 || !s.loaded.contains(link) || present.contains(link) {
                            continue;
                        }
                        // Its best chunk among those that have begun; one
                        // with none is not followed.
                        let Some((best, similarity)) = *weighed.entry(*link).or_insert_with(|| {
                            self.pool
                                .resident(link)
                                .expect("a loaded document is resident")
                                .slots
                                .clone()
                                .filter(|&slot| is_visible(slot))
                                .map(|slot| (slot, self.exact(slot, &query)))
                                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
                        }) else {
                            continue;
                        };
                        if chosen.is_none_or(|(_, top, _)| similarity > top) {
                            chosen = Some((best, similarity, fraction));
                        }
                    }
                    // The links not chosen stay free for a later hit to bring.
                    if let Some((best, _, fraction)) = chosen {
                        present.insert(self.pool.locate(best).0.id);
                        let mut e = terms(best);
                        e.coverage = coverage;
                        e.linked_from = Some(from);
                        linked.push((best, e, parent * fraction));
                    }
                }
                scored.extend(linked);
                rank(&mut scored);
                scored.truncate(ask.k);
            }
            out.hits = scored
                .into_iter()
                .map(|(slot, explanation, score)| {
                    let (r, chunk) = self.pool.locate(slot);
                    Scored {
                        doc: r.id,
                        chunk,
                        text: r.texts.get(chunk as usize),
                        valid: Valid::decode(self.pool.valid[slot as usize]),
                        score,
                        explanation,
                    }
                })
                .collect();
        }

        if ask.unreached > 0 {
            let reach = Self::begun(&s.reach, ask.now, |doc| self.begins[doc]);
            let input = ScanInput {
                dim: self.pool.dim,
                codes: &self.summary_codes,
                scales: &self.summary_scales,
                mask: &reach,
            };
            let candidates =
                kernels::scan(&input, &query, ask.unreached.saturating_mul(RESCORE_FACTOR));
            let mut unreached: Vec<Unreached> = candidates
                .into_iter()
                .map(|c| {
                    let (p, i) = self.entries[c.slot as usize];
                    Unreached {
                        doc: self.packs[p].docs[i].meta.id,
                        similarity: self.packs[p].summary_dot(i, &query),
                    }
                })
                .filter(|u| u.similarity >= weights.unreached_threshold)
                .collect();
            unreached.sort_unstable_by(|a, b| {
                b.similarity
                    .total_cmp(&a.similarity)
                    .then(a.doc.cmp(&b.doc))
            });
            unreached.truncate(ask.unreached);
            out.unreached = unreached;
        }
        Ok(out)
    }

    /// The `k` chunks most similar to `query` among those the scope has
    /// loaded — and so may access — best first. Plain vector search: it
    /// takes no `now`, so it filters nothing by time; [`retrieve`](Self::retrieve)
    /// does.
    ///
    /// `query` is an embedding from the packs' model; it is normalised
    /// here. Candidates are found over i8 codes and re-scored against the
    /// pack's f32 vectors, so scores are exact cosines.
    pub fn search(&self, scope: ScopeId, query: &[f32], k: usize) -> Result<Vec<Hit<'_>>, Error> {
        let s = self.scope(scope)?;
        if self.model.is_none() || k == 0 {
            return Ok(Vec::new());
        }
        let query = self.unit_query(query)?;
        let input = ScanInput {
            dim: self.pool.dim,
            codes: &self.pool.codes,
            scales: &self.pool.scales,
            mask: &s.mask,
        };
        let candidates = kernels::scan(&input, &query, k.saturating_mul(RESCORE_FACTOR));
        let mut top = TopK::new(k);
        for c in candidates {
            let (r, chunk) = self.pool.locate(c.slot);
            top.push(
                self.packs[r.pack].dot(r.vectors_at, chunk as usize, &query),
                c.slot,
            );
        }
        Ok(top
            .into_vec()
            .into_iter()
            .map(|c| {
                let (r, chunk) = self.pool.locate(c.slot);
                Hit {
                    doc: r.id,
                    chunk,
                    score: c.score,
                    text: r.texts.get(chunk as usize),
                }
            })
            .collect())
    }
}

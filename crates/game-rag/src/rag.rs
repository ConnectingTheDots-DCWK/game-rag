//! `Rag`: the open packs, the shared pool, and the scopes over it.
//!
//! A scope holds two sets of document ids — accessible and loaded — and a
//! search runs over their intersection only, applied before anything is
//! ranked (ADR *selection-is-by-document-id*). The library keeps
//! `loaded ⊆ accessible` itself: loading a document a scope may not see is
//! refused, and revoking one it has loaded unloads it. So the search set is
//! simply what is loaded, held as a bitmask over the pool's slots and
//! updated per document as the sets change.

use std::collections::{HashMap, HashSet};

use crate::embed::{Embedder, Kind};
use crate::kernels::{self, ScanInput, TopK};
use crate::pack::{DocumentMeta, ModelInfo, Pack};
use crate::pool::Pool;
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
}

impl Scope {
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
    /// Bytes held by resident documents, held or cached.
    pub used: usize,
    /// Bytes held by documents some scope has loaded; eviction cannot free
    /// these.
    pub held: usize,
    /// The budget.
    pub budget: usize,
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
    catalogue: HashMap<DocId, (usize, usize)>,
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
            self.catalogue.insert(d.id, (p, i));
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
            .map(|&(p, i)| &self.packs[p].docs[i].meta)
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
        self.scope_mut(scope)?
            .accessible
            .extend(docs.iter().copied());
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
        let s = self.scope_mut(scope)?;
        for d in docs {
            s.accessible.remove(d);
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
            let (p, i) = self.catalogue[&d];
            let pack = &self.packs[p];
            match self.pool.acquire(d, p, || pack.body(i)) {
                Ok(slots) => {
                    let count = self.pool.slot_count();
                    let s = self.scope_mut(scope)?;
                    s.loaded.insert(d);
                    s.set_bits(slots, true, count);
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
            self.scope_mut(scope)?.set_bits(slots, false, count);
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
            used: self.pool.used,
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
        if let Some(model) = &self.model
            && model != embedder.model()
        {
            return Err(Error::ModelMismatch {
                expected: model.label(),
                found: embedder.model().label(),
            });
        }
        let query = embedder.embed(Kind::Query, &[text])?;
        self.search(scope, &query[0], k)
    }

    /// The `k` chunks most similar to `query` among those the scope has
    /// loaded — and so may access — best first.
    ///
    /// `query` is an embedding from the packs' model; it is normalised
    /// here. Candidates are found over i8 codes and re-scored against the
    /// pack's f32 vectors, so scores are exact cosines.
    pub fn search(&self, scope: ScopeId, query: &[f32], k: usize) -> Result<Vec<Hit<'_>>, Error> {
        let s = self.scope(scope)?;
        let dim = self.pool.dim;
        if self.model.is_none() || k == 0 {
            return Ok(Vec::new());
        }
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
        let query: Vec<f32> = query.iter().map(|x| x / norm).collect();
        let input = ScanInput {
            dim,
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
                    text: &r.texts[chunk as usize],
                }
            })
            .collect())
    }
}

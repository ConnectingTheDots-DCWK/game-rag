//! The pool: every loaded document once, whoever loaded it.
//!
//! Chunks live in *slots*: one row of i8 codes and one scale each, in flat
//! arrays the scan walks. A document occupies a contiguous run of slots, so
//! a scope's mask is a few runs of set bits. Freed runs are reused first-fit
//! and coalesced; the arrays never shrink, which costs only the capacity a
//! peak left behind (the budget counts documents, not capacity).
//!
//! A document no scope holds stays resident as a cache until room is needed
//! and it is the least recently released (ADR
//! *retrieval-runs-on-the-cpu-in-system-ram*).

use std::collections::HashMap;
use std::ops::Range;

use crate::lexical::Lexicon;
use crate::pack::Body;
use crate::{DocId, Error};

const EMPTY: u32 = u32::MAX;

#[derive(Debug)]
pub(crate) struct Resident {
    pub(crate) id: DocId,
    pub(crate) pack: usize,
    pub(crate) vectors_at: usize,
    pub(crate) slots: Range<u32>,
    pub(crate) texts: Vec<String>,
    pub(crate) lexicon: Lexicon,
    pub(crate) bytes: usize,
    pub(crate) holders: u32,
    released_at: u64,
}

#[derive(Debug)]
pub(crate) struct Pool {
    pub(crate) dim: usize,
    pub(crate) codes: Vec<i8>,
    pub(crate) scales: Vec<f32>,
    /// Each slot's interval, encoded as the pack stores it: what a query
    /// with a `now` filters on, beside the codes the scan reads.
    pub(crate) valid: Vec<(i64, i64)>,
    /// Slot → index into `residents`, or `EMPTY`.
    owner: Vec<u32>,
    /// Free runs of slots, sorted and coalesced.
    free: Vec<Range<u32>>,
    residents: Vec<Option<Resident>>,
    vacant: Vec<usize>,
    by_id: HashMap<DocId, usize>,
    pub(crate) used: usize,
    pub(crate) budget: usize,
    clock: u64,
}

/// What a document costs while resident: its codes, scales, intervals,
/// slot owners and texts. Exact for what the pool allocates for it.
fn cost(body: &Body) -> usize {
    let n = body.texts.len();
    body.codes.len()
        + n * (size_of::<f32>() + size_of::<(i64, i64)>() + size_of::<u32>() + size_of::<String>())
        + body.texts.iter().map(String::len).sum::<usize>()
}

impl Pool {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            dim: 0,
            codes: Vec::new(),
            scales: Vec::new(),
            valid: Vec::new(),
            owner: Vec::new(),
            free: Vec::new(),
            residents: Vec::new(),
            vacant: Vec::new(),
            by_id: HashMap::new(),
            used: 0,
            budget,
            clock: 0,
        }
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.owner.len()
    }

    pub(crate) fn resident(&self, id: &DocId) -> Option<&Resident> {
        self.by_id.get(id).and_then(|&i| self.residents[i].as_ref())
    }

    /// The resident document owning `slot`, and the chunk's index in it.
    pub(crate) fn locate(&self, slot: u32) -> (&Resident, u32) {
        let r = self.residents[self.owner[slot as usize] as usize]
            .as_ref()
            .expect("an owned slot's resident exists");
        (r, slot - r.slots.start)
    }

    /// Bytes held by documents no scope holds, which eviction could free.
    fn evictable(&self) -> usize {
        self.residents
            .iter()
            .flatten()
            .filter(|r| r.holders == 0)
            .map(|r| r.bytes)
            .sum()
    }

    /// Makes `id` resident and adds a holder. `body` is only called if it is
    /// not resident already. Answers the document's slots.
    pub(crate) fn acquire(
        &mut self,
        id: DocId,
        pack: usize,
        body: impl FnOnce() -> Result<Body, Error>,
    ) -> Result<Range<u32>, Error> {
        if let Some(&i) = self.by_id.get(&id) {
            let r = self.residents[i].as_mut().expect("indexed resident exists");
            r.holders += 1;
            return Ok(r.slots.clone());
        }
        let body = body()?;
        let lexicon = Lexicon::build(&body.texts);
        let bytes = cost(&body) + lexicon.bytes();
        let held = self.used - self.evictable();
        if held + bytes > self.budget {
            return Err(Error::OverBudget {
                needed: bytes,
                available: self.budget.saturating_sub(held),
            });
        }
        while self.used + bytes > self.budget {
            self.evict_one();
        }
        let n = u32::try_from(body.texts.len()).expect("a document under u32::MAX chunks");
        let slots = self.allocate(n);
        let index = self.vacant.pop().unwrap_or_else(|| {
            self.residents.push(None);
            self.residents.len() - 1
        });
        let dim = self.dim;
        for (k, slot) in slots.clone().enumerate() {
            let s = slot as usize;
            self.codes[s * dim..(s + 1) * dim].copy_from_slice(&body.codes[k * dim..(k + 1) * dim]);
            self.scales[s] = body.scales[k];
            self.valid[s] = body.valid[k];
            self.owner[s] = u32::try_from(index).expect("under u32::MAX residents");
        }
        self.residents[index] = Some(Resident {
            id,
            pack,
            vectors_at: body.vectors_at,
            slots: slots.clone(),
            texts: body.texts,
            lexicon,
            bytes,
            holders: 1,
            released_at: 0,
        });
        self.by_id.insert(id, index);
        self.used += bytes;
        Ok(slots)
    }

    /// Removes a holder. The document stays resident, evictable, if it was
    /// the last.
    pub(crate) fn release(&mut self, id: &DocId) {
        let &i = self.by_id.get(id).expect("released a resident document");
        let r = self.residents[i].as_mut().expect("indexed resident exists");
        r.holders -= 1;
        if r.holders == 0 {
            self.clock += 1;
            r.released_at = self.clock;
        }
    }

    /// Changes the budget and evicts unheld documents, least recently
    /// released first, until within it or nothing more can go.
    pub(crate) fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
        while self.used > self.budget && self.evict_one() {}
    }

    fn evict_one(&mut self) -> bool {
        let Some(i) = self
            .residents
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                r.as_ref()
                    .filter(|r| r.holders == 0)
                    .map(|r| (i, r.released_at))
            })
            .min_by_key(|&(_, t)| t)
            .map(|(i, _)| i)
        else {
            return false;
        };
        let r = self.residents[i].take().expect("chosen resident exists");
        self.by_id.remove(&r.id);
        self.used -= r.bytes;
        for s in r.slots.clone() {
            self.owner[s as usize] = EMPTY;
        }
        self.release_slots(r.slots);
        self.vacant.push(i);
        true
    }

    fn allocate(&mut self, n: u32) -> Range<u32> {
        if let Some(pos) = self.free.iter().position(|r| r.len() >= n as usize) {
            let run = self.free[pos].clone();
            let taken = run.start..run.start + n;
            if taken.end == run.end {
                self.free.remove(pos);
            } else {
                self.free[pos].start = taken.end;
            }
            return taken;
        }
        let start = u32::try_from(self.owner.len()).expect("under u32::MAX slots");
        let end = start.checked_add(n).expect("under u32::MAX slots");
        self.owner.resize(end as usize, EMPTY);
        self.scales.resize(end as usize, 0.0);
        self.valid.resize(end as usize, (i64::MIN, i64::MAX));
        self.codes.resize(end as usize * self.dim, 0);
        start..end
    }

    fn release_slots(&mut self, run: Range<u32>) {
        let at = self.free.partition_point(|r| r.start < run.start);
        self.free.insert(at, run);
        let mut merged: Vec<Range<u32>> = Vec::with_capacity(self.free.len());
        for r in self.free.drain(..) {
            match merged.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => merged.push(r),
            }
        }
        self.free = merged;
    }

    /// Every resident document's id, holders and bytes (for tests and
    /// diagnostics).
    pub(crate) fn residents(&self) -> impl Iterator<Item = &Resident> {
        self.residents.iter().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resident document's bytes are what the pool allocated for it:
    /// every per-slot array, its texts and its lexicon, so the budget means
    /// what it says.
    #[test]
    fn a_documents_cost_is_what_the_pool_allocates_for_it() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        let texts = vec!["the mill".to_owned(), "the old king".to_owned()];
        let body = Body {
            texts: texts.clone(),
            valid: vec![(0, 10), (i64::MIN, i64::MAX)],
            scales: vec![1.0; 2],
            codes: vec![1; 8],
            vectors_at: 0,
        };
        pool.acquire(DocId::from_u128(1), 0, || Ok(body)).unwrap();
        let allocated = pool.codes.len()
            + size_of_val(pool.scales.as_slice())
            + size_of_val(pool.valid.as_slice())
            + size_of_val(pool.owner.as_slice())
            + size_of_val(texts.as_slice())
            + texts.iter().map(String::len).sum::<usize>()
            + Lexicon::build(&texts).bytes();
        assert_eq!(pool.used, allocated);
    }
}

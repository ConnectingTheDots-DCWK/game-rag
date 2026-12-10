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

use crate::lexical::{Index, POSTING, Terms};
use crate::pack::{Body, Texts};
use crate::{DocId, Error};

const EMPTY: u32 = u32::MAX;

#[derive(Debug)]
pub(crate) struct Resident {
    pub(crate) id: DocId,
    pub(crate) pack: usize,
    pub(crate) vectors_at: usize,
    pub(crate) slots: Range<u32>,
    /// Its chunks' texts, read from the pack's bytes.
    pub(crate) texts: Texts,
    /// What it costs: its slots and where its texts are (`base`), and its
    /// postings in the shared index.
    pub(crate) bytes: usize,
    base: usize,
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
    /// BM25's index over every resident chunk.
    pub(crate) index: Index,
    /// Slot → index into `residents`, or `EMPTY`.
    owner: Vec<u32>,
    /// Free runs of slots, sorted and coalesced.
    free: Vec<Range<u32>>,
    residents: Vec<Option<Resident>>,
    vacant: Vec<usize>,
    by_id: HashMap<DocId, usize>,
    /// The residents' `base` bytes; the index counts its own.
    docs: usize,
    pub(crate) budget: usize,
    clock: u64,
}

/// What a document costs while resident: its codes, scales, intervals,
/// slot owners and where its texts are in the pack. Exact for what the
/// pool allocates for it; the texts are the pack's, like its f32 vectors.
fn cost(body: &Body) -> usize {
    let n = body.texts.len();
    body.codes.len()
        + n * (size_of::<f32>()
            + size_of::<(i64, i64)>()
            + size_of::<u32>()
            + size_of::<Range<usize>>())
}

impl Pool {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            dim: 0,
            codes: Vec::new(),
            scales: Vec::new(),
            valid: Vec::new(),
            index: Index::default(),
            owner: Vec::new(),
            free: Vec::new(),
            residents: Vec::new(),
            vacant: Vec::new(),
            by_id: HashMap::new(),
            docs: 0,
            budget,
            clock: 0,
        }
    }

    /// Bytes held against the budget: every resident document, and the
    /// index they share.
    pub(crate) fn used(&self) -> usize {
        self.docs + self.index.bytes()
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
        let terms = Terms::count(body.texts.iter());
        let base = cost(&body);
        let bytes = base + terms.postings() * POSTING;
        let estimate = base + self.index.growth(&terms);
        // Refused before evicting anything if the held documents alone
        // leave no room: their share of the index's tables is unknown, so
        // this is a lower bound, and the check after inserting is exact.
        let held: usize = self
            .residents()
            .filter(|r| r.holders > 0)
            .map(|r| r.bytes)
            .sum();
        if held + estimate > self.budget {
            return Err(Error::OverBudget {
                needed: estimate,
                available: self.budget.saturating_sub(self.used() - self.evictable()),
            });
        }
        while self.used() + estimate > self.budget && self.evict_one() {}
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
        self.index.insert(slots.start, terms);
        self.residents[index] = Some(Resident {
            id,
            pack,
            vectors_at: body.vectors_at,
            slots: slots.clone(),
            texts: body.texts,
            bytes,
            base,
            holders: 1,
            released_at: 0,
        });
        self.by_id.insert(id, index);
        self.docs += base;
        // The estimate could not know how the index's tables would grow:
        // make room for what they did, or take the document out again, so
        // the budget holds exactly.
        while self.used() > self.budget && self.evict_one() {}
        let with = self.used();
        if with > self.budget {
            self.discard(index);
            let without = self.used();
            return Err(Error::OverBudget {
                needed: with - without,
                available: self.budget.saturating_sub(without),
            });
        }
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
        while self.used() > self.budget && self.evict_one() {}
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
        self.discard(i);
        true
    }

    /// Takes resident `i` out of the pool, its postings and slots with it.
    fn discard(&mut self, i: usize) {
        let r = self.residents[i]
            .take()
            .expect("a discarded resident exists");
        self.by_id.remove(&r.id);
        self.docs -= r.base;
        self.index.remove(&r.slots, r.texts.iter());
        for s in r.slots.clone() {
            self.owner[s as usize] = EMPTY;
        }
        self.release_slots(r.slots);
        self.vacant.push(i);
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
        self.index.resize(end as usize);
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

    fn body(texts: &[impl AsRef<str>]) -> Body {
        Body {
            texts: Texts::of(texts),
            valid: vec![(i64::MIN, i64::MAX); texts.len()],
            scales: vec![1.0; texts.len()],
            codes: vec![1; 4 * texts.len()],
            vectors_at: 0,
        }
    }

    /// What the pool holds is what it allocated: every per-slot array,
    /// where the texts are, and the index, so the budget means what it
    /// says. The texts themselves are the pack's.
    #[test]
    fn a_documents_cost_is_what_the_pool_allocates_for_it() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        let texts = ["the mill", "the old king"];
        pool.acquire(DocId::from_u128(1), 0, || Ok(body(&texts)))
            .unwrap();
        let allocated = pool.codes.len()
            + size_of_val(pool.scales.as_slice())
            + size_of_val(pool.valid.as_slice())
            + size_of_val(pool.owner.as_slice())
            + texts.len() * size_of::<Range<usize>>()
            + pool.index.bytes();
        assert_eq!(pool.used(), allocated);
        // Five postings: "the" twice, "mill", "old", "king".
        let r = pool.resident(&DocId::from_u128(1)).unwrap();
        assert_eq!(r.bytes - r.base, 5 * POSTING);
    }

    /// An evicted document leaves nothing in the index: not its words, nor
    /// the bytes they held.
    #[test]
    fn eviction_takes_a_documents_words_out_of_the_index() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        let a = vec!["the mill".to_owned()];
        let b = vec!["the old king".to_owned(), "the king".to_owned()];
        pool.acquire(DocId::from_u128(1), 0, || Ok(body(&a)))
            .unwrap();
        let alone = pool.index.held();
        pool.acquire(DocId::from_u128(2), 0, || Ok(body(&b)))
            .unwrap();
        pool.release(&DocId::from_u128(2));
        pool.set_budget(pool.used() - 1);
        assert!(pool.resident(&DocId::from_u128(2)).is_none());
        assert_eq!(pool.index.held(), alone);
        assert_eq!(pool.index.words(), 2);
    }

    fn doc(n: u128) -> DocId {
        DocId::from_u128(n)
    }

    /// A load that needs room evicts first, so the new document takes the
    /// evicted one's slots instead of growing every per-slot array.
    #[test]
    fn a_load_takes_the_slots_it_evicts() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        let a = vec!["the mill".to_owned()];
        let b = vec!["the starsilverwrought gate".to_owned()];
        pool.acquire(doc(1), 0, || Ok(body(&a))).unwrap();
        pool.release(&doc(1));
        // Room for b's slot, text and postings beside a, but not for the
        // two words it adds: only an estimate counting them evicts a first.
        let postings = 3 * POSTING;
        let words = "starsilverwrought".len() + "gate".len();
        pool.set_budget(pool.used() + cost(&body(&b)) + postings + words - 1);
        pool.acquire(doc(2), 0, || Ok(body(&b))).unwrap();
        assert!(pool.resident(&doc(1)).is_none());
        assert_eq!(pool.slot_count(), 1);
    }

    /// A load that cannot fit beside what scopes hold is refused before it
    /// evicts anything: the cache is not thrown away for nothing.
    #[test]
    fn a_load_that_cannot_fit_evicts_nothing() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        let small = vec!["the mill".to_owned()];
        let big: Vec<String> = (0..8).map(|i| format!("the old king {i}")).collect();
        pool.acquire(doc(1), 0, || Ok(body(&small))).unwrap();
        pool.acquire(doc(2), 0, || Ok(body(&small))).unwrap();
        pool.release(&doc(2));
        pool.set_budget(pool.used());
        assert!(matches!(
            pool.acquire(doc(3), 0, || Ok(body(&big))),
            Err(Error::OverBudget { .. })
        ));
        assert!(pool.resident(&doc(2)).is_some());
    }

    /// The index's tables grow by more than any estimate of a document
    /// counts; a load evicts for that too, and succeeds.
    #[test]
    fn a_load_makes_room_for_what_the_index_grew_by() {
        let mut pool = Pool::new(usize::MAX);
        pool.dim = 4;
        // Many chunks of one word: much to evict, few words in the tables.
        let a: Vec<String> = (0..500).map(|_| "a".to_owned()).collect();
        let b = vec![
            (0..40)
                .map(|i| format!("w{i}"))
                .collect::<Vec<_>>()
                .join(" "),
        ];
        pool.acquire(doc(1), 0, || Ok(body(&a))).unwrap();
        pool.release(&doc(1));
        let words: usize = (0..40).map(|i| format!("w{i}").len()).sum();
        let estimate = cost(&body(&b)) + 40 * POSTING + words;
        pool.set_budget(pool.used() + estimate + 1);
        pool.acquire(doc(2), 0, || Ok(body(&b))).unwrap();
        assert!(
            pool.resident(&doc(1)).is_none(),
            "a was evicted after b went in"
        );
        assert!(pool.used() <= pool.budget);
    }
}

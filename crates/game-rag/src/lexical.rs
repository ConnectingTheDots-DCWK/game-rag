//! BM25 over what a scope has loaded.
//!
//! The pool holds one inverted index for every resident chunk, each word
//! once (ADR *the-pool-indexes-each-word-once*). A search walks the query's
//! words' postings, keeps the slots in the scope's mask, and takes BM25's
//! statistics — how many chunks hold a term, how long chunks are — from
//! that set too: so a document a scope cannot see changes neither which
//! chunks it gets nor their scores, not even through IDF.
//!
//! Terms are Unicode words, lowercased: language-neutral, with no stemming
//! or stop words (IDF discounts common words). Scripts written without
//! spaces between words (Chinese, Japanese, Thai) come out as whole runs and
//! match poorly; dense retrieval carries them until a segmenter is added.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::size_of;
use std::ops::Range;

/// FNV-1a. Loading a document does a lookup per word it holds, on keys
/// that are short words; std's SipHash, built to resist adversarial
/// keys, is several times slower there, and a game's own lore is not an
/// adversary.
#[derive(Default)]
struct Fnv(u64);

impl Hasher for Fnv {
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fnv>>;

/// BM25's term-frequency saturation and length normalisation, at the values
/// Lucene and most of the literature use.
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// The terms of `text`, in order, repeats kept.
pub(crate) fn terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

/// Bytes a posting costs: the slot, and how often the term occurs there.
pub(crate) const POSTING: usize = size_of::<u32>() + size_of::<u16>();

/// The chunks holding one term, ascending by slot, so that one document's
/// postings are a contiguous run. Slots and counts apart, so a posting is 6
/// bytes, not a padded 8.
#[derive(Debug, Default)]
struct Postings {
    slots: Vec<u32>,
    tfs: Vec<u16>,
}

impl Postings {
    fn bytes(&self) -> usize {
        self.slots.capacity() * size_of::<u32>() + self.tfs.capacity() * size_of::<u16>()
    }

    /// The run of postings in `slots`.
    fn run(&self, slots: &Range<u32>) -> Range<usize> {
        self.slots.partition_point(|&s| s < slots.start)
            ..self.slots.partition_point(|&s| s < slots.end)
    }
}

/// A document's terms, counted before it joins the index: each term with
/// the chunks holding it and how often, and every chunk's length in terms.
#[derive(Debug)]
pub(crate) struct Terms {
    terms: Vec<(String, Vec<(u32, u16)>)>,
    lens: Vec<u32>,
}

impl Terms {
    pub(crate) fn count<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut found: Map<String, Vec<(u32, u16)>> = Map::default();
        let mut lens = Vec::new();
        for (chunk, text) in (0u32..).zip(texts) {
            let mut counts: Map<String, u32> = Map::default();
            let mut len = 0u32;
            for t in terms(text) {
                *counts.entry(t).or_default() += 1;
                len += 1;
            }
            lens.push(len);
            for (t, tf) in counts {
                // A chunk of 65,535 repeats of one word scores as BM25
                // saturates long before; the count is not worth 2 more bytes.
                let tf = u16::try_from(tf).unwrap_or(u16::MAX);
                found.entry(t).or_default().push((chunk, tf));
            }
        }
        Self {
            terms: found.into_iter().collect(),
            lens,
        }
    }

    /// Postings these terms add to the index.
    pub(crate) fn postings(&self) -> usize {
        self.terms.iter().map(|(_, p)| p.len()).sum()
    }
}

/// The pool's inverted index: each word once, with every resident chunk
/// that holds it.
#[derive(Debug, Default)]
pub(crate) struct Index {
    ids: Map<Box<str>, u32>,
    lists: Vec<Postings>,
    /// Ids of terms no resident chunk holds any more, for reuse.
    vacant: Vec<u32>,
    /// Terms per slot, as the slot's present or last document set it.
    lens: Vec<u32>,
    /// Bytes of the keys and of the lists' postings, kept as they change:
    /// summing them on every load would cost a pass over the vocabulary.
    held: usize,
    /// Postings in all lists.
    postings: usize,
}

impl Index {
    /// Grows the per-slot lengths with the pool.
    pub(crate) fn resize(&mut self, slots: usize) {
        self.lens.resize(slots, 0);
    }

    /// Bytes the index holds: keys, postings and tables at their capacity,
    /// the hash table's overhead included at one control byte and one spare
    /// slot in eight.
    pub(crate) fn bytes(&self) -> usize {
        let entry = size_of::<Box<str>>() + size_of::<u32>() + 1;
        self.held
            + self.ids.capacity() * entry * 9 / 8
            + self.lists.capacity() * size_of::<Postings>()
            + self.vacant.capacity() * size_of::<u32>()
            + self.lens.capacity() * size_of::<u32>()
    }

    /// Bytes no one document's postings account for: keys, tables, and
    /// the lists' spare capacity.
    pub(crate) fn shared(&self) -> usize {
        self.bytes() - self.postings * POSTING
    }

    /// About what adding `terms` will cost: their postings, and the text
    /// of the words the index does not hold yet. How its tables and lists
    /// grow is known only once they do; the pool checks that afterwards.
    pub(crate) fn growth(&self, terms: &Terms) -> usize {
        terms.postings() * POSTING
            + terms
                .terms
                .iter()
                .filter(|(t, _)| !self.ids.contains_key(t.as_str()))
                .map(|(t, _)| t.len())
                .sum::<usize>()
    }

    /// Bytes of the keys and postings, without the tables, which keep the
    /// capacity a peak left them as the pool's arrays do.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.held
    }

    /// Words the index holds.
    #[cfg(test)]
    pub(crate) fn words(&self) -> usize {
        self.ids.len()
    }

    /// The total length, in terms, of the chunks in `slots`.
    pub(crate) fn length(&self, slots: Range<u32>) -> u64 {
        self.lens[slots.start as usize..slots.end as usize]
            .iter()
            .map(|&l| u64::from(l))
            .sum()
    }

    /// Adds a document whose chunks occupy the slots from `first`.
    pub(crate) fn insert(&mut self, first: u32, terms: Terms) {
        for (term, chunks) in terms.terms {
            let id = if let Some(&id) = self.ids.get(term.as_str()) {
                id
            } else {
                let id = self.vacant.pop().unwrap_or_else(|| {
                    self.lists.push(Postings::default());
                    u32::try_from(self.lists.len() - 1).expect("under u32::MAX terms")
                });
                self.held += term.len();
                self.ids.insert(term.into_boxed_str(), id);
                id
            };
            let list = &mut self.lists[id as usize];
            self.held -= list.bytes();
            // An eighth to spare, not Vec's doubling: a common word's list
            // holds a posting for most chunks, and doubling would leave up
            // to half of it empty in a budget that counts it.
            let room = chunks.len().max(list.slots.len() / 8);
            if list.slots.capacity() - list.slots.len() < chunks.len() {
                list.slots.reserve_exact(room);
                list.tfs.reserve_exact(room);
            }
            let at = list.slots.partition_point(|&s| s < first);
            list.slots
                .splice(at..at, chunks.iter().map(|&(c, _)| first + c));
            list.tfs.splice(at..at, chunks.iter().map(|&(_, tf)| tf));
            self.held += list.bytes();
            self.postings += chunks.len();
        }
        let first = first as usize;
        self.lens[first..first + terms.lens.len()].copy_from_slice(&terms.lens);
    }

    /// Removes the document whose chunks, `texts`, occupy `slots`, before
    /// the pool gives the slots to another: a posting left behind would
    /// score the newcomer for the old text.
    pub(crate) fn remove<'a>(
        &mut self,
        slots: &Range<u32>,
        texts: impl IntoIterator<Item = &'a str>,
    ) {
        let mut words: HashSet<String, BuildHasherDefault<Fnv>> = HashSet::default();
        for text in texts {
            words.extend(terms(text));
        }
        for word in words {
            let id = self.ids[word.as_str()];
            let list = &mut self.lists[id as usize];
            self.held -= list.bytes();
            let run = list.run(slots);
            self.postings -= run.len();
            list.slots.drain(run.clone());
            list.tfs.drain(run);
            if list.slots.is_empty() {
                *list = Postings::default();
                self.ids.remove(word.as_str());
                self.held -= word.len();
                self.vacant.push(id);
            } else if list.slots.capacity() > list.slots.len() + list.slots.len() / 4 {
                let keep = list.slots.len() + list.slots.len() / 8;
                list.slots.shrink_to(keep);
                list.tfs.shrink_to(keep);
            }
            self.held += self.lists[id as usize].bytes();
        }
    }
}

/// BM25 over the chunks in `mask` — a scope's loaded slots, `chunks` of
/// them, `length` terms long in all — in a pool of `slots`: a score per
/// slot (0 where no term matched), the slots that matched, and how many of
/// the query's terms occur in the scope at all. Dense rather than a map,
/// because a common query word touches a large share of the loaded chunks
/// and a map pays a hash per touch; the dense array costs 4 bytes a slot.
pub(crate) fn bm25(
    index: &Index,
    mask: &[u64],
    query: &[String],
    (chunks, length): (usize, u64),
    slots: usize,
) -> (Vec<f32>, Vec<u32>, usize) {
    let mut scores = vec![0f32; slots];
    let mut touched = Vec::new();
    let held = |s: u32| {
        mask.get(s as usize / 64)
            .is_some_and(|w| w & (1 << (s % 64)) != 0)
    };
    let lists: Vec<Option<&Postings>> = query
        .iter()
        .map(|t| {
            index
                .ids
                .get(t.as_str())
                .map(|&id| &index.lists[id as usize])
        })
        .collect();
    let df: Vec<usize> = lists
        .iter()
        .map(|p| p.map_or(0, |p| p.slots.iter().filter(|&&s| held(s)).count()))
        .collect();
    let matched = df.iter().filter(|&&d| d > 0).count();
    if chunks == 0 {
        return (scores, touched, matched);
    }
    let n = chunks as f32;
    let avg = (length as f32 / n).max(1.0);
    for (list, &df) in lists.iter().zip(&df) {
        let Some(list) = list.filter(|_| df > 0) else {
            continue;
        };
        // Lucene's IDF: never negative, so a term in most chunks adds a
        // little rather than subtracting.
        let idf = (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
        for (&slot, &tf) in list.slots.iter().zip(&list.tfs) {
            // Retrieval keeps only candidates the scope sees anyway; this
            // spares scoring the rest of the pool, and listing it.
            if !held(slot) {
                continue;
            }
            let tf = f32::from(tf);
            let len = index.lens[slot as usize] as f32;
            let s = idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * len / avg));
            if scores[slot as usize] == 0.0 {
                touched.push(slot);
            }
            scores[slot as usize] += s;
        }
    }
    (scores, touched, matched)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BM25 as the literature writes it, computed by hand here: Lucene's
    /// IDF, term frequency saturating at k1, length normalised by b
    /// against the scope's mean.
    #[test]
    fn bm25_weighs_term_frequency_and_chunk_length() {
        let mut index = Index::default();
        index.resize(3);
        let texts = ["ore ore x", "ore y z w", "mill"].map(str::to_owned);
        index.insert(0, Terms::count(texts.iter().map(String::as_str)));
        let mask = [0b111];
        let (scores, _, matched) = bm25(&index, &mask, &["ore".to_owned()], (3, 8), 3);
        let (n, df, avg) = (3.0f32, 2.0f32, 8.0f32 / 3.0);
        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
        let bm = |tf: f32, len: f32| idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / avg));
        assert!((scores[0] - bm(2.0, 3.0)).abs() < 1e-6);
        assert!((scores[1] - bm(1.0, 4.0)).abs() < 1e-6);
        assert!(scores[2] == 0.0, "mill holds no ore");
        assert_eq!(matched, 1);
    }
}

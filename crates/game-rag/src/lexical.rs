//! BM25 over what a scope has loaded.
//!
//! Each resident document carries its own small inverted index, built when
//! it is loaded. A search walks the scope's loaded documents only, and takes
//! BM25's statistics — how many chunks hold a term, how long chunks are —
//! from that set too: so a document a scope cannot see changes neither which
//! chunks it gets nor their scores, not even through IDF.
//!
//! Terms are Unicode words, lowercased: language-neutral, with no stemming
//! or stop words (IDF discounts common words). Scripts written without
//! spaces between words (Chinese, Japanese, Thai) come out as whole runs and
//! match poorly; dense retrieval carries them until a segmenter is added.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::size_of;

/// FNV-1a. A search does a lookup per query term per loaded document, on
/// keys that are short words; std's SipHash, built to resist adversarial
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

/// One document's inverted index.
#[derive(Debug, Default)]
pub(crate) struct Lexicon {
    postings: Map<Box<str>, Vec<(u32, u32)>>,
    /// Terms per chunk.
    lens: Vec<u32>,
    /// Terms in the document.
    total: u64,
}

impl Lexicon {
    pub(crate) fn build(texts: &[String]) -> Self {
        let mut postings: Map<Box<str>, Vec<(u32, u32)>> = Map::default();
        let mut lens = Vec::with_capacity(texts.len());
        for (chunk, text) in (0u32..).zip(texts) {
            let mut counts: HashMap<String, u32> = HashMap::new();
            let mut len = 0u32;
            for t in terms(text) {
                *counts.entry(t).or_default() += 1;
                len += 1;
            }
            lens.push(len);
            for (t, tf) in counts {
                postings
                    .entry(t.into_boxed_str())
                    .or_default()
                    .push((chunk, tf));
            }
        }
        let total = lens.iter().map(|&l| u64::from(l)).sum();
        Self {
            postings,
            lens,
            total,
        }
    }

    /// Bytes this index holds, for the pool's budget: an estimate from the
    /// sizes of what it stores, the hash table's overhead included at one
    /// control byte and one spare slot in eight.
    pub(crate) fn bytes(&self) -> usize {
        let entry = size_of::<Box<str>>() + size_of::<Vec<(u32, u32)>>() + 1;
        let entries: usize = self
            .postings
            .iter()
            .map(|(t, p)| t.len() + p.capacity() * size_of::<(u32, u32)>())
            .sum();
        self.postings.capacity() * entry * 9 / 8 + entries + self.lens.capacity() * size_of::<u32>()
    }
}

/// A document's postings for one query term: the term's index in the
/// query, the document's lexicon, its first pool slot, the postings.
type Found<'a> = (usize, &'a Lexicon, u32, &'a [(u32, u32)]);

/// BM25 over `docs` — the scope's loaded documents, each as its lexicon and
/// first pool slot — in a pool of `slots`: a score per slot (0 where no
/// term matched), the slots that matched, and how many of the query's terms
/// occur in `docs` at all. Dense rather than a map,
/// because a common query word touches a large share of the loaded chunks
/// and a map pays a hash per touch; the dense array costs 4 bytes a slot.
pub(crate) fn bm25<'a>(
    docs: impl Iterator<Item = (&'a Lexicon, u32)>,
    query: &[String],
    slots: usize,
) -> (Vec<f32>, Vec<u32>, usize) {
    let mut scores = vec![0f32; slots];
    let mut touched = Vec::new();
    if query.is_empty() {
        return (scores, touched, 0);
    }
    // One pass looks every term up once per document and keeps what it
    // found; the statistics come from the same pass.
    let (mut chunks, mut length) = (0usize, 0u64);
    let mut df = vec![0usize; query.len()];
    let mut found: Vec<Found<'a>> = Vec::new();
    for (lex, first) in docs {
        chunks += lex.lens.len();
        length += lex.total;
        for (t, term) in query.iter().enumerate() {
            if let Some(p) = lex.postings.get(term.as_str()) {
                df[t] += p.len();
                found.push((t, lex, first, p));
            }
        }
    }
    let matched = df.iter().filter(|&&d| d > 0).count();
    if chunks == 0 {
        return (scores, touched, matched);
    }
    let n = chunks as f32;
    let avg = (length as f32 / n).max(1.0);
    // Lucene's IDF: never negative, so a term in most chunks adds a little
    // rather than subtracting.
    let idf: Vec<f32> = df
        .iter()
        .map(|&d| (1.0 + (n - d as f32 + 0.5) / (d as f32 + 0.5)).ln())
        .collect();
    for (t, lex, first, postings) in found {
        for &(chunk, tf) in postings {
            let tf = tf as f32;
            let len = lex.lens[chunk as usize] as f32;
            let s = idf[t] * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * len / avg));
            let slot = first + chunk;
            if scores[slot as usize] == 0.0 {
                touched.push(slot);
            }
            scores[slot as usize] += s;
        }
    }
    (scores, touched, matched)
}

//! The scans compared. Each walks a scope's mask the way the library does
//! (set bits only) and keeps the best `k` slots by its own score.
//!
//! - `i8_today`: a copy of `crates/game-rag/src/kernels.rs`, widening each
//!   i8 to i32 over 16 lanes, compiled for AVX2 as the library dispatches.
//! - `i8_maddubs`: AVX2's 8-bit multiply-add (`vpmaddubsw`, then
//!   `vpmaddwd`), the unsigned operand made by the sign trick.
//! - `i8_vnni`: AVX-512 VNNI's `vpdpbusd`, 64 bytes an instruction.
//! - `bits_sym`: the query reduced to bits too; matching bits counted.
//! - `bits_lut`: the query kept as i8; a chunk scores the sum of the
//!   query's components where its bit is set, by a table per byte.
#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

/// The pool, in every representation a variant reads.
pub struct Pool {
    pub dim: usize,
    pub n: usize,
    pub f32s: Vec<f32>,
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
    /// `dim / 64` words a chunk: the sign of each component, after the
    /// mean is taken off.
    pub bits: Vec<u64>,
    /// Mean |x - mean| per chunk: the least-squares scale of a sign vector.
    pub bit_scales: Vec<f32>,
}

impl Pool {
    pub fn words(&self) -> usize {
        self.dim / 64
    }

    /// Signs of `x - mean`; `mean` zero for raw signs.
    pub fn set_bits(&mut self, mean: &[f32]) {
        let (dim, w) = (self.dim, self.words());
        self.bits = vec![0; self.n * w];
        self.bit_scales = vec![0.0; self.n];
        for s in 0..self.n {
            let v = &self.f32s[s * dim..(s + 1) * dim];
            let mut l1 = 0.0;
            for i in 0..dim {
                let c = v[i] - mean[i];
                l1 += c.abs();
                if c > 0.0 {
                    self.bits[s * w + i / 64] |= 1 << (i % 64);
                }
            }
            self.bit_scales[s] = l1 / dim as f32;
        }
    }
}

/// Symmetric per-vector quantisation, as the library's `quantise`.
pub fn quantise(v: &[f32]) -> (Vec<i8>, f32) {
    let max = v
        .iter()
        .fold(0f32, |m, x| m.max(x.abs()))
        .max(f32::MIN_POSITIVE);
    let scale = max / 127.0;
    (v.iter().map(|x| (x / scale).round() as i8).collect(), scale)
}

/// The best `k` by score, best first, ties to the lower slot: a buffer of
/// `2k` refilled by selection, so a large `k` costs no insertion sort.
pub struct Best {
    k: usize,
    buf: Vec<(f32, u32)>,
    floor: f32,
}

impl Best {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            buf: Vec::with_capacity(2 * k + 1),
            floor: f32::NEG_INFINITY,
        }
    }
    #[inline(always)]
    pub fn push(&mut self, score: f32, slot: u32) {
        if score < self.floor {
            return;
        }
        self.buf.push((score, slot));
        if self.buf.len() == 2 * self.k {
            self.cut();
        }
    }
    fn cut(&mut self) {
        let k = self.k;
        self.buf
            .select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.buf.truncate(k);
        self.floor = self.buf[k - 1].0;
    }
    pub fn into_sorted(mut self) -> Vec<(f32, u32)> {
        if self.buf.len() > self.k {
            self.cut();
        }
        self.buf
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.buf
    }
}

/// The library's `TopK`, copied, for `i8_today`: a sorted vector.
pub struct TopK {
    k: usize,
    items: Vec<(f32, u32)>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k + 1),
        }
    }
    #[inline]
    pub fn push(&mut self, score: f32, slot: u32) {
        if self.items.len() == self.k && score <= self.items[self.k - 1].0 {
            return;
        }
        let at = self.items.partition_point(|h| h.0 >= score);
        self.items.insert(at, (score, slot));
        self.items.truncate(self.k);
    }
    pub fn into_sorted(self) -> Vec<(f32, u32)> {
        self.items
    }
}

// A macro, not a function taking a closure: a closure is a function of its
// own, which LLVM may outline and compile without the caller's target
// features, and the kernel inside it would silently lose AVX2.
macro_rules! each {
    ($mask:expr, |$slot:ident| $body:expr) => {
        for (w, &word) in $mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let $slot = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                $body;
            }
        }
    };
}

const LANES: usize = 16;

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; LANES];
    let (ca, _) = a.as_chunks::<LANES>();
    let (cb, _) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum()
}

#[inline(always)]
fn dot_i8_today(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; LANES];
    let (ca, _) = a.as_chunks::<LANES>();
    let (cb, _) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += i32::from(x[i]) * i32::from(y[i]);
        }
    }
    acc.iter().sum()
}

/// Portable: i8 products fit an i16 (|x|, |y| <= 127), and adjacent pairs
/// summed into an i32 is the shape LLVM lowers to `pmaddwd` (SSE2, AVX2)
/// and `i32x4.dot_i16x8_s` (wasm SIMD).
#[inline(always)]
fn dot_i8_pairs(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; LANES];
    let (ca, _) = a.as_chunks::<{ 2 * LANES }>();
    let (cb, _) = b.as_chunks::<{ 2 * LANES }>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            let lo = i16::from(x[2 * i]) * i16::from(y[2 * i]);
            let hi = i16::from(x[2 * i + 1]) * i16::from(y[2 * i + 1]);
            acc[i] += i32::from(lo) + i32::from(hi);
        }
    }
    acc.iter().sum()
}

#[inline(always)]
unsafe fn dot_i8_maddubs(a: &[i8], b: &[i8]) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for i in (0..a.len()).step_by(32) {
        let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let y = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        // |x| is the unsigned operand, y takes x's sign: the product is the
        // same, and |x|, |y| <= 127 keeps a pair's sum inside i16.
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
    }
    let s = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256(acc, 1),
    );
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

#[inline(always)]
unsafe fn dot_i8_vnni(a: &[i8], b: &[i8]) -> i32 {
    let zero = _mm512_setzero_si512();
    let mut acc = zero;
    for i in (0..a.len()).step_by(64) {
        let x = _mm512_loadu_si512(a.as_ptr().add(i).cast());
        let y = _mm512_loadu_si512(b.as_ptr().add(i).cast());
        let neg = _mm512_movepi8_mask(x);
        let y = _mm512_mask_sub_epi8(y, neg, zero, y);
        acc = _mm512_dpbusd_epi32(acc, _mm512_abs_epi8(x), y);
    }
    _mm512_reduce_add_epi32(acc)
}

/// A prepared query: everything a variant needs from it, built once.
pub struct Q {
    pub f32s: Vec<f32>,
    pub codes: Vec<i8>,
    pub scale: f32,
    /// The query's own sign bits (for `bits_sym`), after the same mean.
    pub bits: Vec<u64>,
    /// `bits_lut`: per byte position, the sum of the query's i8 codes over
    /// the bits set in each of the 256 byte values.
    pub lut: Vec<[i16; 256]>,
    /// Sum of the query's i8 codes: `q . s = 2 * lut - sum` for a sign
    /// vector `s`, which a per-chunk scale needs.
    pub sum: i32,
}

impl Q {
    pub fn new(q: &[f32], mean: &[f32]) -> Self {
        let (codes, scale) = quantise(q);
        let dim = q.len();
        let mut bits = vec![0u64; dim / 64];
        for i in 0..dim {
            if q[i] - mean[i] > 0.0 {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        let lut = (0..dim / 8)
            .map(|j| {
                let mut t = [0i16; 256];
                for (b, e) in t.iter_mut().enumerate() {
                    *e = (0..8)
                        .filter(|k| b >> k & 1 == 1)
                        .map(|k| i16::from(codes[8 * j + k]))
                        .sum();
                }
                t
            })
            .collect();
        let sum = codes.iter().map(|&c| i32::from(c)).sum();
        Self {
            f32s: q.to_vec(),
            codes,
            scale,
            bits,
            lut,
            sum,
        }
    }
}

/// The score `bits_lut` gives a chunk: the query's codes summed over its set
/// bits.
#[inline(always)]
pub fn lut_score(q: &Q, words: &[u64]) -> i32 {
    let mut s = 0i32;
    for (w, &word) in words.iter().enumerate() {
        let bytes = word.to_le_bytes();
        for (b, &byte) in bytes.iter().enumerate() {
            s += i32::from(q.lut[w * 8 + b][byte as usize]);
        }
    }
    s
}

#[inline(always)]
pub fn sym_score(q: &Q, words: &[u64]) -> i32 {
    let diff: u32 = words
        .iter()
        .zip(&q.bits)
        .map(|(a, b)| (a ^ b).count_ones())
        .sum();
    -(diff as i32)
}

/// How `bits_lut` ranks: on the raw sum, or the sum turned into an estimate
/// of `q . (x - mean)` by each chunk's scale.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lut {
    Raw,
    Scaled,
}

#[inline(always)]
pub fn i8_score(p: &Pool, q: &Q, slot: usize) -> f32 {
    let v = &p.codes[slot * p.dim..(slot + 1) * p.dim];
    dot_i8_today(v, &q.codes) as f32 * p.scales[slot] * q.scale
}

#[inline(always)]
pub fn f32_score(p: &Pool, q: &Q, slot: usize) -> f32 {
    dot_f32(&p.f32s[slot * p.dim..(slot + 1) * p.dim], &q.f32s)
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_f32(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut best = Best::new(k);
    each!(mask, |s| best.push(f32_score(p, q, s), s as u32));
    best.into_sorted()
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_i8_today(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    each!(mask, |s| top.push(i8_score(p, q, s), s as u32));
    top.into_sorted()
}

#[inline(always)]
fn pairs_impl(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    each!(mask, |s| {
        let v = &p.codes[s * p.dim..(s + 1) * p.dim];
        top.push(
            dot_i8_pairs(v, &q.codes) as f32 * p.scales[s] * q.scale,
            s as u32,
        );
    });
    top.into_sorted()
}

/// The portable kernel at the x86-64 baseline (SSE2), as a game's binary
/// runs it on a CPU without AVX2.
#[inline(never)]
pub fn scan_i8_pairs_sse2(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    pairs_impl(p, q, mask, k)
}

/// Today's kernel at the baseline, for the same comparison.
#[inline(never)]
pub fn scan_i8_today_sse2(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    each!(mask, |s| top.push(i8_score(p, q, s), s as u32));
    top.into_sorted()
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_i8_pairs(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    pairs_impl(p, q, mask, k)
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_i8_maddubs(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    each!(mask, |s| {
        let v = &p.codes[s * p.dim..(s + 1) * p.dim];
        let d = unsafe { dot_i8_maddubs(v, &q.codes) };
        top.push(d as f32 * p.scales[s] * q.scale, s as u32);
    });
    top.into_sorted()
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,popcnt")]
pub fn scan_i8_vnni(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    each!(mask, |s| {
        let v = &p.codes[s * p.dim..(s + 1) * p.dim];
        let d = unsafe { dot_i8_vnni(v, &q.codes) };
        top.push(d as f32 * p.scales[s] * q.scale, s as u32);
    });
    top.into_sorted()
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_bits_sym(p: &Pool, q: &Q, mask: &[u64], k: usize) -> Vec<(f32, u32)> {
    let w = p.words();
    let mut best = Best::new(k);
    each!(mask, |s| best.push(
        sym_score(q, &p.bits[s * w..(s + 1) * w]) as f32,
        s as u32
    ));
    best.into_sorted()
}

#[target_feature(enable = "avx2,fma,popcnt")]
pub fn scan_bits_lut(p: &Pool, q: &Q, mask: &[u64], k: usize, how: Lut) -> Vec<(f32, u32)> {
    let w = p.words();
    let mut best = Best::new(k);
    match how {
        Lut::Raw => each!(mask, |s| {
            best.push(lut_score(q, &p.bits[s * w..(s + 1) * w]) as f32, s as u32)
        }),
        Lut::Scaled => each!(mask, |s| {
            let raw = lut_score(q, &p.bits[s * w..(s + 1) * w]);
            best.push((2 * raw - q.sum) as f32 * p.bit_scales[s], s as u32)
        }),
    }
    best.into_sorted()
}

/// The second pass: `cands` re-scored on their i8 codes (VNNI), best `k`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,popcnt")]
pub fn rescore_i8(p: &Pool, q: &Q, cands: &[(f32, u32)], k: usize) -> Vec<(f32, u32)> {
    let mut top = TopK::new(k);
    for &(_, s) in cands {
        let s = s as usize;
        let v = &p.codes[s * p.dim..(s + 1) * p.dim];
        let d = unsafe { dot_i8_vnni(v, &q.codes) };
        top.push(d as f32 * p.scales[s] * q.scale, s as u32);
    }
    top.into_sorted()
}

/// The second pass without i8 codes in the pool: `cands` re-scored on
/// their f32 vectors, as the library reads them from the pack.
#[target_feature(enable = "avx2,fma,popcnt")]
pub fn rescore_f32(p: &Pool, q: &Q, cands: &[(f32, u32)], k: usize) -> Vec<(f32, u32)> {
    let mut best = Best::new(k);
    for &(_, s) in cands {
        best.push(f32_score(p, q, s as usize), s);
    }
    best.into_sorted()
}

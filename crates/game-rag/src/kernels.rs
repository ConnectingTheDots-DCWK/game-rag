//! The exact scan's arithmetic, from the vector-search spike
//! (`docs/research/vector-search/src/exact.rs`).
//!
//! Kernels are written once over fixed-width lanes, which the compiler turns
//! into SIMD for whatever target it builds for, and compiled a second time
//! for AVX2 on x86-64, chosen at run time: a game ships one binary for the
//! x86-64 baseline and still gets the wider unit where the player has it.
//! The spike measured that at 1.3–2× (ADR *the-loaded-set-is-searched-exactly*).

/// One scored candidate: a pool slot and its similarity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Scored {
    pub(crate) slot: u32,
    pub(crate) score: f32,
}

/// Keeps the best `k`, best first. `k` is small (tens), so a sorted vector
/// beats a heap.
#[derive(Debug)]
pub(crate) struct TopK {
    k: usize,
    items: Vec<Scored>,
}

impl TopK {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k + 1),
        }
    }

    #[inline]
    fn threshold(&self) -> f32 {
        if self.items.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.items[self.k - 1].score
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, score: f32, slot: u32) {
        if self.k == 0 || score <= self.threshold() {
            return;
        }
        let at = self.items.partition_point(|h| h.score >= score);
        self.items.insert(at, Scored { slot, score });
        self.items.truncate(self.k);
    }

    pub(crate) fn into_vec(self) -> Vec<Scored> {
        self.items
    }
}

const LANES: usize = 16;

// `inline(always)` on the kernels is load-bearing, not a hint: a function
// only gets AVX2 code generated for it if it is inlined into the
// `#[target_feature]` wrapper. Left to the inliner, the wrapper could call
// the baseline copy and silently lose the wider unit.

#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; LANES];
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; LANES];
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += i32::from(x[i]) * i32::from(y[i]);
        }
    }
    let tail: i32 = ra
        .iter()
        .zip(rb)
        .map(|(x, y)| i32::from(*x) * i32::from(*y))
        .sum();
    acc.iter().sum::<i32>() + tail
}

/// Symmetric per-vector quantisation: `v ≈ codes * scale`.
pub(crate) fn quantise(v: &[f32]) -> (Vec<i8>, f32) {
    let max = v
        .iter()
        .fold(0f32, |m, x| m.max(x.abs()))
        .max(f32::MIN_POSITIVE);
    let scale = max / 127.0;
    #[allow(clippy::cast_possible_truncation)] // |x / scale| <= 127 by construction
    let codes = v.iter().map(|x| (x / scale).round() as i8).collect();
    (codes, scale)
}

/// What a scan reads: the pool's codes and scales, and the scope's mask
/// over its slots.
pub(crate) struct ScanInput<'a> {
    pub(crate) dim: usize,
    pub(crate) codes: &'a [i8],
    pub(crate) scales: &'a [f32],
    pub(crate) mask: &'a [u64],
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scan_impl(input: &ScanInput<'_>, q: &[i8], q_scale: f32, k: usize) -> Vec<Scored> {
    let mut top = TopK::new(k);
    // Walk set bits only: a restrictive mask skips 64 slots per zero word,
    // which is why a scan gets faster as access narrows.
    for (w, &word) in input.mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let slot = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = &input.codes[slot * input.dim..(slot + 1) * input.dim];
            #[allow(clippy::cast_precision_loss)]
            let score = dot_i8(v, q) as f32 * input.scales[slot] * q_scale;
            #[allow(clippy::cast_possible_truncation)]
            top.push(score, slot as u32);
        }
    }
    top.into_vec()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn scan_avx2(input: &ScanInput<'_>, q: &[i8], q_scale: f32, k: usize) -> Vec<Scored> {
    scan_impl(input, q, q_scale, k)
}

/// The best `k` slots the mask allows, by quantised similarity to `query`.
pub(crate) fn scan(input: &ScanInput<'_>, query: &[f32], k: usize) -> Vec<Scored> {
    let (q, q_scale) = quantise(query);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU was just checked to support every feature the
        // function is compiled for.
        return unsafe { scan_avx2(input, &q, q_scale, k) };
    }
    scan_impl(input, &q, q_scale, k)
}

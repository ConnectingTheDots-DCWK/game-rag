//! The exact scan's arithmetic, from the vector-search spike
//! (`docs/research/vector-search/src/exact.rs`).
//!
//! Kernels are written once over fixed-width lanes, which the compiler turns
//! into SIMD for whatever target it builds for, and compiled a second time
//! for AVX2 on x86-64, chosen at run time: a game ships one binary for the
//! x86-64 baseline and still gets the wider unit where the player has it.
//! The spike measured that at 1.3–2× (ADR *the-loaded-set-is-searched-exactly*).
//!
//! The i8 dot product is the exception: no portable formulation compiles to
//! x86's 8-bit multiply-add, so its AVX2 form is written with intrinsics
//! (`docs/research/vector-scan/`: 3× the portable kernel's speed, the same
//! sums).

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

/// The i8 dot product with AVX2's `vpmaddubsw`, 32 bytes an instruction.
/// It multiplies unsigned by signed bytes, so `|a|` is the unsigned operand
/// and `b` takes `a`'s sign: each product is unchanged. Adjacent products
/// are summed in i16, which cannot overflow: a query's codes are within
/// ±127, and a pool's are at least -128, so a pair is at most
/// 2 · 128 · 127 = 32,512. The sum is therefore exact, the same as
/// [`dot_i8`]'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_sign_epi8,
    };
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let (ca, ra) = a.as_chunks::<32>();
    let (cb, rb) = b.as_chunks::<32>();
    for (x, y) in ca.iter().zip(cb) {
        // SAFETY: each pointer is to a whole [i8; 32], the 32 bytes read;
        // the load needs no alignment, which is why the cast may lose it.
        #[allow(clippy::cast_ptr_alignment)]
        let (x, y) = unsafe {
            (
                _mm256_loadu_si256(x.as_ptr().cast::<__m256i>()),
                _mm256_loadu_si256(y.as_ptr().cast::<__m256i>()),
            )
        };
        let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
    }
    let half = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let half = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
    let half = _mm_add_epi32(half, _mm_shuffle_epi32::<0b10_11_00_01>(half));
    let tail: i32 = ra
        .iter()
        .zip(rb)
        .map(|(x, y)| i32::from(*x) * i32::from(*y))
        .sum();
    _mm_cvtsi128_si32(half) + tail
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scan_impl<const AVX2: bool>(
    input: &ScanInput<'_>,
    q: &[i8],
    q_scale: f32,
    k: usize,
) -> Vec<Scored> {
    let mut top = TopK::new(k);
    // Walk set bits only: a restrictive mask skips 64 slots per zero word,
    // which is why a scan gets faster as access narrows.
    for (w, &word) in input.mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let slot = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = &input.codes[slot * input.dim..(slot + 1) * input.dim];
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `AVX2` is true only in `scan_avx2`, which runs once
            // the CPU is known to have AVX2.
            let dot = if AVX2 {
                unsafe { dot_i8_avx2(v, q) }
            } else {
                dot_i8(v, q)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot = dot_i8(v, q);
            #[allow(clippy::cast_precision_loss)]
            let score = dot as f32 * input.scales[slot] * q_scale;
            #[allow(clippy::cast_possible_truncation)]
            top.push(score, slot as u32);
        }
    }
    top.into_vec()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn scan_avx2(input: &ScanInput<'_>, q: &[i8], q_scale: f32, k: usize) -> Vec<Scored> {
    scan_impl::<true>(input, q, q_scale, k)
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
    scan_impl::<false>(input, &q, q_scale, k)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn codes(seed: u64, n: usize) -> Vec<i8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                #[allow(clippy::cast_possible_truncation)]
                let c = x as i8;
                c
            })
            .collect()
    }

    #[test]
    fn the_avx2_dot_product_is_the_portable_one() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // 384 is e5-small's dimension; the others leave a tail past the
        // last whole 32 bytes, or have no whole 32 bytes at all.
        for dim in [384, 4, 31, 33, 100] {
            for seed in 0..50 {
                let a = codes(seed, dim);
                // The query side is quantised, so within ±127.
                let b: Vec<i8> = codes(seed + 1000, dim)
                    .into_iter()
                    .map(|c| c.max(-127))
                    .collect();
                // SAFETY: AVX2 was checked above.
                assert_eq!(unsafe { dot_i8_avx2(&a, &b) }, dot_i8(&a, &b), "dim {dim}");
            }
        }
    }

    #[test]
    fn the_avx2_dot_product_is_exact_at_the_extremes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Where an i16 pair would overflow first: every product as large as
        // the codes allow, of either sign.
        for (x, y) in [(-128, 127), (-128, -127), (127, 127), (127, -127)] {
            let a = vec![x; 64];
            let b = vec![y; 64];
            // SAFETY: AVX2 was checked above.
            assert_eq!(
                unsafe { dot_i8_avx2(&a, &b) },
                64 * i32::from(x) * i32::from(y)
            );
        }
    }
}

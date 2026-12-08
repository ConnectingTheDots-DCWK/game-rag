//! Exact scans over the loaded set: the candidate game-rag would own.
//!
//! Two storages — f32, and i8 with one scale per vector — each scanned with
//! the access mask applied inline, so a masked-out chunk costs one bit test.
//! Kernels are written once and compiled twice: for the x86-64 baseline a
//! shipped game is built for, and for AVX2+FMA, chosen at run time. That is
//! how the library would ship, so that is what is measured.

use crate::data::{Dataset, Mask};
use crate::{Backend, Hit};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Baseline,
    Avx2,
}

impl Isa {
    pub fn available(self) -> bool {
        match self {
            Self::Baseline => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            #[cfg(not(target_arch = "x86_64"))]
            Self::Avx2 => false,
        }
    }
}

/// Keeps the best `k` (score, chunk) pairs, best first.
pub struct TopK {
    k: usize,
    items: Vec<Hit>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k + 1),
        }
    }
    #[inline(always)]
    pub fn threshold(&self) -> f32 {
        if self.items.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.items[self.k - 1].score
        }
    }
    #[inline(always)]
    pub fn push(&mut self, score: f32, id: u32) {
        if score <= self.threshold() {
            return;
        }
        let at = self.items.partition_point(|h| h.score >= score);
        self.items.insert(at, Hit { id, score });
        self.items.truncate(self.k);
    }
    pub fn into_vec(self) -> Vec<Hit> {
        self.items
    }
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (ca, cb) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += ca[i] * cb[i];
        }
    }
    acc.iter().sum()
}

#[inline(always)]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; 16];
    for (ca, cb) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += i32::from(ca[i]) * i32::from(cb[i]);
        }
    }
    acc.iter().sum()
}

#[inline(always)]
fn scan_f32(vectors: &[f32], dim: usize, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
    let mut top = TopK::new(k);
    for (i, v) in vectors.chunks_exact(dim).enumerate() {
        if mask.allows(i) {
            top.push(dot_f32(v, q), i as u32);
        }
    }
    top.into_vec()
}

#[inline(always)]
fn scan_i8(
    codes: &[i8],
    scales: &[f32],
    dim: usize,
    q: &[i8],
    q_scale: f32,
    mask: &Mask,
    k: usize,
) -> Vec<Hit> {
    let mut top = TopK::new(k);
    for (i, v) in codes.chunks_exact(dim).enumerate() {
        if mask.allows(i) {
            top.push(dot_i8(v, q) as f32 * scales[i] * q_scale, i as u32);
        }
    }
    top.into_vec()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_f32_avx2(vectors: &[f32], dim: usize, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
    scan_f32(vectors, dim, q, mask, k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_i8_avx2(
    codes: &[i8],
    scales: &[f32],
    dim: usize,
    q: &[i8],
    q_scale: f32,
    mask: &Mask,
    k: usize,
) -> Vec<Hit> {
    scan_i8(codes, scales, dim, q, q_scale, mask, k)
}

fn quantise(v: &[f32]) -> (Vec<i8>, f32) {
    let max = v
        .iter()
        .fold(0f32, |m, x| m.max(x.abs()))
        .max(f32::MIN_POSITIVE);
    let scale = max / 127.0;
    (v.iter().map(|x| (x / scale).round() as i8).collect(), scale)
}

pub struct ExactF32 {
    isa: Isa,
    dim: usize,
    vectors: Vec<f32>,
}

impl ExactF32 {
    pub fn new(isa: Isa) -> Self {
        Self {
            isa,
            dim: 0,
            vectors: Vec::new(),
        }
    }
}

impl Backend for ExactF32 {
    fn name(&self) -> String {
        format!(
            "exact f32 ({})",
            if self.isa == Isa::Avx2 {
                "avx2"
            } else {
                "baseline"
            }
        )
    }
    fn build(&mut self, ds: &Dataset) {
        self.dim = ds.dim;
        self.vectors = ds.vectors.clone();
    }
    fn load_doc(&mut self, vectors: &[f32]) {
        self.vectors.extend_from_slice(vectors);
    }
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
        match self.isa {
            Isa::Baseline => scan_f32(&self.vectors, self.dim, q, mask, k),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: only constructed when `Isa::Avx2.available()`.
            Isa::Avx2 => unsafe { scan_f32_avx2(&self.vectors, self.dim, q, mask, k) },
            #[cfg(not(target_arch = "x86_64"))]
            Isa::Avx2 => unreachable!(),
        }
    }
    fn memory_bytes(&self) -> Option<usize> {
        Some(self.vectors.len() * 4)
    }
}

/// i8 codes, one f32 scale per vector; optionally re-scored in f32.
pub struct ExactI8 {
    isa: Isa,
    /// Re-score the best `k * rerank` i8 candidates against f32 vectors,
    /// which then have to be kept too. 0 = i8 scores only.
    rerank: usize,
    dim: usize,
    codes: Vec<i8>,
    scales: Vec<f32>,
    f32s: Vec<f32>,
}

impl ExactI8 {
    pub fn new(isa: Isa, rerank: usize) -> Self {
        Self {
            isa,
            rerank,
            dim: 0,
            codes: Vec::new(),
            scales: Vec::new(),
            f32s: Vec::new(),
        }
    }
}

impl Backend for ExactI8 {
    fn name(&self) -> String {
        let isa = if self.isa == Isa::Avx2 {
            "avx2"
        } else {
            "baseline"
        };
        if self.rerank == 0 {
            format!("exact i8 ({isa})")
        } else {
            format!("exact i8 + f32 rerank x{} ({isa})", self.rerank)
        }
    }
    fn build(&mut self, ds: &Dataset) {
        self.dim = ds.dim;
        self.codes.clear();
        self.scales.clear();
        for v in ds.vectors.chunks_exact(ds.dim) {
            self.load_doc(v);
        }
        if self.rerank > 0 {
            self.f32s = ds.vectors.clone();
        }
    }
    fn load_doc(&mut self, vectors: &[f32]) {
        for v in vectors.chunks_exact(self.dim) {
            let (c, s) = quantise(v);
            self.codes.extend(c);
            self.scales.push(s);
        }
        if self.rerank > 0 {
            self.f32s.extend_from_slice(vectors);
        }
    }
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
        let (qc, qs) = quantise(q);
        let first = if self.rerank == 0 { k } else { k * self.rerank };
        let hits = match self.isa {
            Isa::Baseline => scan_i8(&self.codes, &self.scales, self.dim, &qc, qs, mask, first),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: only constructed when `Isa::Avx2.available()`.
            Isa::Avx2 => unsafe {
                scan_i8_avx2(&self.codes, &self.scales, self.dim, &qc, qs, mask, first)
            },
            #[cfg(not(target_arch = "x86_64"))]
            Isa::Avx2 => unreachable!(),
        };
        if self.rerank == 0 {
            return hits;
        }
        let mut top = TopK::new(k);
        for h in hits {
            let i = h.id as usize;
            top.push(
                dot_f32(&self.f32s[i * self.dim..(i + 1) * self.dim], q),
                h.id,
            );
        }
        top.into_vec()
    }
    fn memory_bytes(&self) -> Option<usize> {
        Some(self.codes.len() + self.scales.len() * 4 + self.f32s.len() * 4)
    }
}

//! Synthetic data shaped like a game's embedded lore.
//!
//! Real embeddings are not uniform noise: they cluster by topic, and the
//! chunks of one document sit close together. Uniform random vectors would
//! flatter an exact scan (nothing to prune) and wreck a graph index (no
//! neighbourhoods), so neither number would mean anything. Here:
//!
//! - `topics` cluster centres on the unit sphere;
//! - each document belongs to one topic and has its own centre near it;
//! - each chunk sits near its document's centre;
//! - a query sits near a random document's centre, as a question about one
//!   piece of lore would.
//!
//! Every vector is unit-length, so the dot product is the cosine.

/// splitmix64: deterministic, dependency-free, good enough for test data.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// Standard normal, by Box–Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
}

/// `centre` plus isotropic noise of expected norm `spread`, normalised.
fn near(rng: &mut Rng, centre: &[f32], spread: f32) -> Vec<f32> {
    let sigma = spread / (centre.len() as f32).sqrt();
    let mut v: Vec<f32> = centre.iter().map(|c| c + sigma * rng.normal()).collect();
    normalise(&mut v);
    v
}

#[derive(Debug)]
pub struct Dataset {
    pub dim: usize,
    /// Row-major, `n_chunks * dim`.
    pub vectors: Vec<f32>,
    /// The document each chunk belongs to.
    pub doc_of: Vec<u32>,
    pub n_docs: usize,
    pub doc_centres: Vec<Vec<f32>>,
}

impl Dataset {
    pub fn n_chunks(&self) -> usize {
        self.doc_of.len()
    }
    pub fn vector(&self, i: usize) -> &[f32] {
        &self.vectors[i * self.dim..(i + 1) * self.dim]
    }
}

pub fn generate(n_chunks: usize, dim: usize, chunks_per_doc: usize, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let n_docs = n_chunks.div_ceil(chunks_per_doc);
    let topics = (n_docs / 50).clamp(8, 512);
    let topic_centres: Vec<Vec<f32>> = (0..topics)
        .map(|_| {
            let mut v: Vec<f32> = (0..dim).map(|_| rng.normal()).collect();
            normalise(&mut v);
            v
        })
        .collect();
    let doc_centres: Vec<Vec<f32>> = (0..n_docs)
        .map(|_| {
            let topic = rng.below(topics);
            near(&mut rng, &topic_centres[topic], 0.9)
        })
        .collect();
    let mut vectors = Vec::with_capacity(n_chunks * dim);
    let mut doc_of = Vec::with_capacity(n_chunks);
    for i in 0..n_chunks {
        let doc = i / chunks_per_doc;
        vectors.extend(near(&mut rng, &doc_centres[doc], 0.7));
        doc_of.push(doc as u32);
    }
    Dataset {
        dim,
        vectors,
        doc_of,
        n_docs,
        doc_centres,
    }
}

pub fn queries(ds: &Dataset, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let doc = rng.below(ds.n_docs);
            near(&mut rng, &ds.doc_centres[doc], 0.8)
        })
        .collect()
}

/// What a scope may search: a random fraction of documents, as a persona's
/// accessible set would be, expanded to a chunk bitset.
#[derive(Debug, Clone)]
pub struct Mask {
    pub docs: Vec<u32>,
    pub chunk_bits: Vec<u64>,
    pub allowed_chunks: usize,
}

impl Mask {
    pub fn allows(&self, chunk: usize) -> bool {
        self.chunk_bits[chunk / 64] >> (chunk % 64) & 1 == 1
    }
}

pub fn mask(ds: &Dataset, fraction: f64, seed: u64) -> Mask {
    // Exactly round(fraction × documents), at least one: a scope that may
    // see nothing is not a search worth timing.
    let mut rng = Rng::new(seed);
    let mut order: Vec<u32> = (0..ds.n_docs as u32).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let take = ((fraction * ds.n_docs as f64).round() as usize).clamp(1, ds.n_docs);
    let mut docs = order[..take].to_vec();
    docs.sort_unstable();
    let mut doc_ok = vec![false; ds.n_docs];
    for &d in &docs {
        doc_ok[d as usize] = true;
    }
    let mut chunk_bits = vec![0u64; ds.n_chunks().div_ceil(64)];
    let mut allowed_chunks = 0;
    for (i, &d) in ds.doc_of.iter().enumerate() {
        if doc_ok[d as usize] {
            chunk_bits[i / 64] |= 1 << (i % 64);
            allowed_chunks += 1;
        }
    }
    Mask {
        docs,
        chunk_bits,
        allowed_chunks,
    }
}

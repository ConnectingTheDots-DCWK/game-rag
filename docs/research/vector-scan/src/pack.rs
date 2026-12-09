//! Reads every chunk's vectors out of a pack, format version 1
//! (`crates/game-rag/src/pack.rs` documents the layout). The library keeps
//! these crate-private; a spike may read the bytes itself.

pub struct Vectors {
    pub dim: usize,
    pub model: String,
    /// Unit-length f32 vectors, `dim` each, as the bake wrote them.
    pub f32s: Vec<f32>,
    /// The pack's own i8 codes and scales: what the runtime scans.
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
    /// Chunks per document, in order: a document is a run of slots.
    pub docs: Vec<usize>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn str(&mut self) -> &'a str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).expect("utf-8")
    }
    fn f32s(&mut self, n: usize) -> impl Iterator<Item = f32> + 'a {
        self.take(n * 4)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
    }
}

pub fn read(bytes: &[u8]) -> Vectors {
    let mut r = Reader { b: bytes, at: 0 };
    assert_eq!(r.take(8), b"GRAGPACK", "not a pack");
    assert_eq!(r.u32(), 1, "the spike reads format version 1");
    let model = r.str().to_owned();
    r.str(); // digest
    let dim = r.u32() as usize;
    r.str();
    r.str();
    r.str(); // locale
    let count = r.u32() as usize;
    let mut bodies = Vec::with_capacity(count);
    for _ in 0..count {
        r.take(16);
        r.str();
        r.take(4 + 1 + 8 + 8);
        let links = r.u32() as usize;
        r.take(16 * links);
        bodies.push((r.u64() as usize, r.u64() as usize));
    }
    let mut out = Vectors {
        dim,
        model,
        f32s: Vec::new(),
        codes: Vec::new(),
        scales: Vec::new(),
        docs: Vec::with_capacity(count),
    };
    for (at, len) in bodies {
        let mut b = Reader {
            b: &bytes[..at + len],
            at,
        };
        let n = b.u32() as usize;
        b.take(dim * 4);
        for _ in 0..n {
            b.str();
        }
        b.take(n * 16);
        out.scales.extend(b.f32s(n));
        out.codes
            .extend(b.take(n * dim).iter().map(|&c| c.cast_signed()));
        out.f32s.extend(b.f32s(n * dim));
        assert_eq!(b.at, at + len, "a body has trailing bytes");
        out.docs.push(n);
    }
    out
}

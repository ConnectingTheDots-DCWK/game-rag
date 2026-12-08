//! The third-party candidates, each used the way its documentation says to
//! filter a vector search.

use crate::data::{Dataset, Mask};
use crate::{Backend, Hit};

// ---------------------------------------------------------------- usearch

/// HNSW (USearch), searched with a predicate over the access mask —
/// `filtered_search`, which tests the predicate during the graph walk.
#[cfg(feature = "usearch")]
pub struct Usearch {
    quant: usearch::ScalarKind,
    index: Option<usearch::Index>,
    dim: usize,
    next_key: u64,
}

#[cfg(feature = "usearch")]
impl Usearch {
    pub fn new(quant: usearch::ScalarKind) -> Self {
        Self {
            quant,
            index: None,
            dim: 0,
            next_key: 0,
        }
    }
}

#[cfg(feature = "usearch")]
impl Backend for Usearch {
    fn name(&self) -> String {
        format!("usearch hnsw ({:?})", self.quant).to_lowercase()
    }
    fn build(&mut self, ds: &Dataset) {
        // The library's defaults: connectivity 16, expansion 128 on add and
        // 64 on search.
        let options = usearch::IndexOptions {
            dimensions: ds.dim,
            metric: usearch::MetricKind::IP,
            quantization: self.quant,
            connectivity: 16,
            expansion_add: 128,
            expansion_search: 64,
            multi: false,
        };
        let index = usearch::Index::new(&options).unwrap();
        index.reserve(ds.n_chunks() + 1024).unwrap();
        for i in 0..ds.n_chunks() {
            index.add(i as u64, ds.vector(i)).unwrap();
        }
        self.dim = ds.dim;
        self.next_key = ds.n_chunks() as u64;
        self.index = Some(index);
    }
    fn load_doc(&mut self, vectors: &[f32]) {
        let index = self.index.as_ref().unwrap();
        for v in vectors.chunks_exact(self.dim) {
            index.add(self.next_key, v).unwrap();
            self.next_key += 1;
        }
    }
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
        let index = self.index.as_ref().unwrap();
        let m = index
            .filtered_search(q, k, |key| mask.allows(key as usize))
            .unwrap();
        m.keys
            .iter()
            .zip(&m.distances)
            .map(|(&id, &d)| Hit {
                id: id as u32,
                score: 1.0 - d,
            })
            .collect()
    }
    fn memory_bytes(&self) -> Option<usize> {
        self.index.as_ref().map(usearch::Index::memory_usage)
    }
}

// ---------------------------------------------------------------- sqlite-vec

/// sqlite-vec's `vec0` table in an in-memory database, the document id as a
/// metadata column and the mask as `doc IN rarray(?)`.
#[cfg(feature = "sqlite")]
pub struct SqliteVec {
    conn: Option<rusqlite::Connection>,
    next_doc: i64,
    dim: usize,
}

#[cfg(feature = "sqlite")]
impl SqliteVec {
    pub fn new() -> Self {
        // SAFETY: registers sqlite-vec's entry point for every connection
        // opened after this, as its documentation shows.
        unsafe {
            rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute::<
                *const (),
                unsafe extern "C" fn(
                    *mut rusqlite::ffi::sqlite3,
                    *mut *mut std::os::raw::c_char,
                    *const rusqlite::ffi::sqlite3_api_routines,
                ) -> std::os::raw::c_int,
            >(
                sqlite_vec::sqlite3_vec_init as *const (),
            )));
        }
        Self {
            conn: None,
            next_doc: 0,
            dim: 0,
        }
    }
}

#[cfg(feature = "sqlite")]
fn f32_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(feature = "sqlite")]
impl Backend for SqliteVec {
    fn name(&self) -> String {
        "sqlite-vec vec0 (f32)".into()
    }
    fn build(&mut self, ds: &Dataset) {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        rusqlite::vtab::array::load_module(&conn).unwrap();
        conn.execute_batch(&format!(
            "CREATE VIRTUAL TABLE v USING vec0(doc integer, embedding float[{}] distance_metric=cosine);",
            ds.dim
        ))
        .unwrap();
        conn.execute_batch("BEGIN").unwrap();
        {
            let mut ins = conn
                .prepare("INSERT INTO v(rowid, doc, embedding) VALUES (?1, ?2, ?3)")
                .unwrap();
            for i in 0..ds.n_chunks() {
                ins.execute(rusqlite::params![
                    i as i64,
                    ds.doc_of[i] as i64,
                    f32_blob(ds.vector(i))
                ])
                .unwrap();
            }
        }
        conn.execute_batch("COMMIT").unwrap();
        self.dim = ds.dim;
        self.next_doc = ds.n_docs as i64;
        self.conn = Some(conn);
    }
    fn load_doc(&mut self, vectors: &[f32]) {
        let conn = self.conn.as_ref().unwrap();
        let mut ins = conn
            .prepare_cached("INSERT INTO v(doc, embedding) VALUES (?1, ?2)")
            .unwrap();
        for v in vectors.chunks_exact(self.dim) {
            ins.execute(rusqlite::params![self.next_doc, f32_blob(v)])
                .unwrap();
        }
        self.next_doc += 1;
    }
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
        let conn = self.conn.as_ref().unwrap();
        let docs: std::rc::Rc<Vec<rusqlite::types::Value>> = std::rc::Rc::new(
            mask.docs
                .iter()
                .map(|&d| rusqlite::types::Value::Integer(i64::from(d)))
                .collect(),
        );
        let mut stmt = conn
            .prepare_cached(
                "SELECT rowid, distance FROM v \
                 WHERE embedding MATCH ?1 AND k = ?2 AND doc IN rarray(?3)",
            )
            .unwrap();
        stmt.query_map(rusqlite::params![f32_blob(q), k as i64, docs], |row| {
            Ok(Hit {
                id: row.get::<_, i64>(0)? as u32,
                score: 1.0 - row.get::<_, f64>(1)? as f32,
            })
        })
        .unwrap()
        .map(Result::unwrap)
        .collect()
    }
    fn memory_bytes(&self) -> Option<usize> {
        None
    }
}

// ---------------------------------------------------------------- LanceDB

/// LanceDB on a local directory, the mask as an `only_if` SQL filter (a
/// pre-filter, LanceDB's default). `indexed` adds the vector index LanceDB
/// picks with `Index::Auto`; without it LanceDB does a flat scan.
#[cfg(feature = "lance")]
pub struct Lance {
    indexed: bool,
    dir: std::path::PathBuf,
    rt: tokio::runtime::Runtime,
    table: Option<lancedb::Table>,
    dim: usize,
    next: (u32, u32),
}

#[cfg(feature = "lance")]
impl Lance {
    pub fn new(indexed: bool, dir: std::path::PathBuf) -> Self {
        Self {
            indexed,
            dir,
            rt: tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
            table: None,
            dim: 0,
            next: (0, 0),
        }
    }

    fn batch(&self, ids: &[u32], docs: &[u32], vectors: &[f32]) -> arrow_array::RecordBatch {
        use arrow_array::{FixedSizeListArray, Float32Array, UInt32Array};
        use arrow_schema::{DataType, Field, Schema};
        use std::sync::Arc;
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("doc", DataType::UInt32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(item.clone(), self.dim as i32),
                false,
            ),
        ]));
        let values = Arc::new(Float32Array::from(vectors.to_vec()));
        let list = FixedSizeListArray::new(item, self.dim as i32, values, None);
        arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(ids.to_vec())),
                Arc::new(UInt32Array::from(docs.to_vec())),
                Arc::new(list),
            ],
        )
        .unwrap()
    }
}

#[cfg(feature = "lance")]
impl Backend for Lance {
    fn name(&self) -> String {
        if self.indexed {
            "lancedb (Index::Auto)".into()
        } else {
            "lancedb (flat)".into()
        }
    }
    fn build(&mut self, ds: &Dataset) {
        self.dim = ds.dim;
        let _ = std::fs::remove_dir_all(&self.dir);
        let ids: Vec<u32> = (0..ds.n_chunks() as u32).collect();
        let batch = self.batch(&ids, &ds.doc_of, &ds.vectors);
        let uri = self.dir.to_string_lossy().into_owned();
        let indexed = self.indexed;
        let table = self.rt.block_on(async move {
            let db = lancedb::connect(&uri).execute().await.unwrap();
            let table = db.create_table("chunks", batch).execute().await.unwrap();
            if indexed {
                table
                    .create_index(&["vector"], lancedb::index::Index::Auto)
                    .execute()
                    .await
                    .unwrap();
            }
            table
        });
        self.table = Some(table);
        self.next = (ds.n_chunks() as u32, ds.n_docs as u32);
    }
    fn load_doc(&mut self, vectors: &[f32]) {
        let n = (vectors.len() / self.dim) as u32;
        let ids: Vec<u32> = (self.next.0..self.next.0 + n).collect();
        let docs = vec![self.next.1; n as usize];
        let batch = self.batch(&ids, &docs, vectors);
        let table = self.table.clone().unwrap();
        self.rt
            .block_on(async move { table.add(batch).execute().await.unwrap() });
        self.next = (self.next.0 + n, self.next.1 + 1);
    }
    fn search(&mut self, q: &[f32], mask: &Mask, k: usize) -> Vec<Hit> {
        use arrow_array::cast::AsArray;
        use futures::TryStreamExt;
        use lancedb::query::{ExecutableQuery, QueryBase};
        let table = self.table.clone().unwrap();
        let list = mask
            .docs
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let q = q.to_vec();
        self.rt.block_on(async move {
            let batches: Vec<arrow_array::RecordBatch> = table
                .query()
                .nearest_to(q)
                .unwrap()
                .distance_type(lancedb::DistanceType::Dot)
                .only_if(format!("doc IN ({list})"))
                .limit(k)
                .execute()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut hits = Vec::new();
            for b in &batches {
                let ids = b
                    .column_by_name("id")
                    .unwrap()
                    .as_primitive::<arrow_array::types::UInt32Type>();
                let d = b
                    .column_by_name("_distance")
                    .unwrap()
                    .as_primitive::<arrow_array::types::Float32Type>();
                for i in 0..b.num_rows() {
                    hits.push(Hit {
                        id: ids.value(i),
                        score: 1.0 - d.value(i),
                    });
                }
            }
            hits
        })
    }
    fn memory_bytes(&self) -> Option<usize> {
        None
    }
}

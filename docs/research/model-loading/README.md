# Loading the model without holding its bytes

**Question.** [The memory study](../memory/) found the peak comes while
the embedder is built, with the model's bytes held beside ONNX Runtime's
copy of them. Can the embedder load its model without them, and what
does that cost in speed and in the vectors?

**Answer.** Yes, at no cost to either, in two steps of different size:

- **ONNX Runtime reading the file itself** (`commit_from_file`) removes
  the host's copy at the peak: 113 MB less with e5-small, 535 MB less
  with e5-large. It changes nothing after that.
- **An ORT-format model read in place** (`use_ort_model_bytes_directly`
  and `…_for_initializers`, from bytes the host memory-maps) also removes
  ONNX Runtime's own copy: the process's anonymous memory falls from
  152 MB to 47 MB with e5-small, and from 786 MB to 321 MB with e5-large.
  The weights it reads in place become pages of the mapped file, which
  the system can drop and read again. Builds take 0.54 s instead of
  0.73 s.

In every case the vectors are bit-identical to today's and queries take
as long, within run-to-run noise.

```sh
bash docs/research/model-loading/run.sh <host name>   # every run below
```

The spike (`src/main.rs`) builds the embedder the three ways, embeds
`uesp.en`'s queries one at a time on one thread, and reports Linux's
resident memory split into anonymous (the process's own) and file-backed
(mapped files' pages), and compares the vectors bit for bit. It uses
game-rag's own `new`, `from_file`, `from_ort` and `convert_to_ort`;
levels 1 and 3, which game-rag never converts at, it converts itself.

## Findings

e5-small int8, 300 queries ([raw](results/2026-12-07-ryzen-7800x3d.md)):

| | bytes (today) | file | ORT format, in place | the same, its pages dropped |
| --- | ---: | ---: | ---: | ---: |
| building the embedder | 0.73 s | 0.73 s | 0.54 s | |
| peak resident | 367 MB | 253 MB | 213 MB | |
| resident after the queries | 175 MB | 184 MB | 183 MB | 116 MB |
| … of which anonymous | 152 MB | 161 MB | 47 MB | 47 MB |
| a query, mean | 3.67 ms | 3.65 ms | 3.73 ms | 3.70 ms |
| vectors | | identical | identical | identical |

e5-large int8, 100 queries:

| | bytes (today) | file | ORT format, in place | the same, its pages dropped |
| --- | ---: | ---: | ---: | ---: |
| building the embedder | 1.87 s | 1.90 s | 1.19 s | |
| peak resident | 1,371 MB | 836 MB | 908 MB | |
| resident after the queries | 808 MB | 801 MB | 879 MB | 391 MB |
| … of which anonymous | 786 MB | 778 MB | 321 MB | 321 MB |
| a query, mean | 48.7 ms | 48.5 ms | 51.2 ms | 48.4 ms |
| vectors | | identical | identical | identical |

1. **Most of the model is read a little at a time.** "Its pages dropped"
   is what the system does under memory pressure (`madvise(DONTNEED)` on
   the mapping), after which only what inference reads comes back.
   After 300 queries that is 47 MB of e5-small's 113 MB file, after 100
   about 49 MB of e5-large's 536 MB. Most of the rest is the token
   embedding table, of which a query reads a few rows. ONNX Runtime
   copies the transformer's weights into its own "prepacked" layout
   anyway, which is most of the 47 and 321 MB that stay anonymous.
   Resident memory counts the mapped pages until something needs the
   room, so the two columns in place bracket what a game pays: 183 MB
   with nothing else asking, 116 MB under pressure.
2. **Level 2 is the level to convert at.** An ORT-format model is saved
   already optimised. At level 1 (basic) the vectors differ by up to
   0.02, and queries are slower. Levels 2 (extended) and 3 (all) give
   vectors bit-identical to today's, which load the ONNX model at level
   3. Level 3's layout changes can be specific to the machine that
   converts, so 2 is the safer level for a model converted once and
   shipped.
3. **A conversion is not byte-for-byte repeatable.** Converting the same
   model twice once gave different bytes, and the same vectors. So an
   ORT-format model can't be named by its own digest; it has to carry
   the digest of the ONNX model it came from, which packs record.
4. **Prepacking is a separate lever: memory for speed.** With it off
   (`with_prepacking(false)`), e5-small's anonymous memory in place falls
   from 47 to 27 MB and a query takes 4.8 ms instead of 3.7. e5-large's
   falls from 321 to 31 MB, and a query takes 84 ms instead of 51. The
   vectors are identical. Small saves little; for large it is the
   difference between 320 MB and 30 MB, at two thirds more latency.

## Shipped

ADR [*a-game-ships-its-model-converted-and-reads-it-in-place*](../../adrs/a-game-ships-its-model-converted-and-reads-it-in-place.md):

- **`OnnxEmbedder::from_file`**, which the bake now uses; `new(&[u8])`
  stays for hosts whose models are in an archive.
- **`convert_to_ort`** and `game-rag-bake convert --model <dir>`: level 2,
  once (an ORT-format input is refused, and the bake keeps a conversion
  that still matches), with `model.ort.json` recording the ONNX source's
  digest and the conversion's.
- **`OnnxEmbedder::from_ort(&'static [u8], &Converted, …)`**: the game keeps
  the mapping, so the library needs no `unsafe`; it checks the bytes
  against the record and reports the source's digest, which packs check.
- **Prepacking stays on.** The runs with it off above came from a switch
  the spike had in the library, removed when the lever was ruled out:
  20 MB with e5-small is not worth a third more latency.

[The runs after shipping](results/2026-12-07-ryzen-7800x3d-shipped.md)
repeat the e5-small and e5-large columns on the shipped code.

## Caveats

- **Linux, one machine** (Ryzen 7 7800X3D). Other systems count mapped
  pages differently: iOS leaves clean file pages out of an app's
  footprint; Windows counts them in the working set but not as committed
  memory. Not measured elsewhere.
- **Dropped pages came back from the page cache**, as minor faults. A
  system short enough of memory to drop the file's cache too reads them
  from disk instead: a few random 4 KB reads for a query's new rows.
- **One thread**, as a game embedding a query between frames would use.

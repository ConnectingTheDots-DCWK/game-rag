# int8 on a CPU without AVX-512 VNNI

**Question.** The only int8 export of multilingual-e5-small upstream is
quantised for AVX-512 VNNI. Does it rank as well on a CPU without those
instructions? ONNX Runtime then multiplies u8 by s8 through AVX2, which can
saturate intermediate sums and lose precision. This was the last condition
before making int8 the default
([ADR](../../adrs/embeddings-are-onnx-on-the-cpu.md)).

**Method.** [`run.sh`](run.sh) answers a suite twice against the same pack,
baked on a VNNI machine:
- natively;
- under QEMU user mode emulating a Haswell, which has AVX2 but no AVX-512.

That matches the case that matters: a game baked on a developer's machine
and played on an older CPU. Before running, the script checks which
features the emulated CPU reports and stops unless it is AVX2-only.

```sh
bash tool/fetch_model.sh
bash docs/research/int8-without-vnni/run.sh srd.en
```

## Results (2026-12-04)

srd.en, int8, default weights (`feat/retrieval-tuning` at 7fb3fdd; chunks
still embedded in batches of 32). The host is an AMD Ryzen 7 7800X3D
(AVX-512 VNNI), with QEMU 8.2.2 from Ubuntu noble.

| | MRR | R@10 | leak |
| --- | --- | --- | --- |
| native (VNNI) | 0.409 | 0.61 | 0 |
| emulated Haswell (AVX2) | 0.401 | 0.607 | 0 |

The 0.008 MRR difference is a fifth of the suite's 95% interval (±0.04 by
bootstrap), and recall@10 is the same. The emulated latency, 206 ms a query,
is QEMU's overhead and says nothing about a real CPU.

**Conclusion.** The VNNI-quantised export holds up on AVX2. int8 became the
default.

## Caveats

- This 2026-12-04 run was made by hand, before `run.sh` existed, so it did
  not run the CPU-feature check. QEMU's Haswell model has no AVX-512 by
  definition; rerunning the script records the check.
- Emulation reproduces the instructions, not a real AVX2 chip's timing. A
  latency figure on real older hardware is still to be measured.
- One suite. scp.en and the Italian suites are worth adding when the
  script is next run.

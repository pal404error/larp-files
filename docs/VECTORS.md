# Semantic vectors in .larp (v1.4; v4 folds them in-file)

**v4 (2.0.0):** embeddings live IN the `.larp` file as embedding segments
(segment meta = the sidecar header below: model id, dim, quantisation),
keyed by record id + chunk. `larp index` writes them into the file — no
`.vec` is created for v4 files, and a v4 file without embeddings
auto-indexes into the file on first semantic recall. Migrating a v3 file
folds its `.vec` sidecar into the file; the stale `.vec` is left on disk
and ignored afterwards. Everything below describes the v3 sidecar layout,
which is still what v1–v3 files use — and what a v4 embedding segment's
meta + block payloads encode (each block payload is one sidecar encoding
of a subset of entries).

The `.larp` format itself is untouched by semantic recall. All vectors live
in a rebuildable sidecar file next to the memory file, so a lost or corrupt
sidecar is never data loss — `larp index` rebuilds it from the `.larp` file.

## Sidecar file

For a memory file `memory.larp`, the sidecar is `memory.larp.vec`.

### Layout

```text
header:
  magic            4 bytes  "LARV"
  version          u16 LE   (= 2)
  dim              u16 LE   (384 for all-MiniLM-L6-v2)
  quantisation     u8       0 = fp32, 1 = fp16 (default), 2 = int8
  model-id length  uvarint
  model-id         UTF-8 bytes, e.g. "Xenova/all-MiniLM-L6-v2"
  source mtime     u64 LE   nanoseconds since the Unix epoch
  source length    u64 LE   byte length of the .larp file
  source count     u64 LE   record count of the .larp file

entries (sorted by record id, then chunk index):
  record id        uvarint
  chunk index      uvarint
  vector           dim x component, per quantisation (below)
```

Vector storage by quantisation (v2, #33/#34):

- **fp32 (0):** `dim` x f32 LE — the v1 layout, kept for exactness.
- **fp16 (1, default):** `dim` x u16 LE IEEE 754 binary16 bits.
  Conversion is hand-written round-to-nearest-even (the `half` crate is
  not a dependency). Halves the sidecar vs fp32.
- **int8 (2, opt-in):** one f32 LE scale (`max_abs / 127`) per vector,
  then `dim` x i8 codes. A quarter of fp32.

The in-memory representation is always f32; quantisation applies only
at encode/decode time. A v1 sidecar (fp32 only, no quantisation byte)
fails the version check and is rebuilt automatically through the
stale-sidecar path — no migration.

Measured on the 9-query bench corpus (20 chunk vectors, dim 384):
fp32 30812B, fp16 15452B (50.1%), int8 7852B (25.5% of fp32). The bench
itself does not move: vector hit@1 7/9, any-hit@5 9/9; hybrid hit@1 7/9,
any-hit@5 8/9 — identical at fp32, fp16 and int8 (see
`docs/BENCHMARKS.md`).

There is no CRC: the sidecar is a cache, not the source of truth. A sidecar
that fails to parse, or whose header disagrees with the `.larp` file, is
treated as stale and rebuilt — never repaired.

### Staleness

A sidecar is fresh only when **all** of these match the current `.larp`
file and the runtime embedder:

- model-id and dim match the embedder
- quantisation matches the requested one (`larp index --quant`, default
  fp16; auto-index uses the same default)
- source mtime, source byte-length, and source record count match the
  `.larp` file

Any mismatch means stale. `larp index` without `--force` does an
incremental update when the model matches: it keeps vectors for record ids
that still exist and embeds only the missing ones. A quantisation change
alone re-encodes the kept vectors at the new quantisation — no
re-embedding, since the in-memory vectors are always f32. A model change, a
corrupt sidecar, or `--force` triggers a full rebuild. The sidecar is
written atomically (temp file + fsync + rename), reusing the same
`write_bytes_atomic` helper as the `.larp` writer.

### Chunking

Record text is embedded in chunks of at most **256 tokens** (measured by
the model's tokenizer). Each chunk gets its own vector, keyed by
(record id, chunk index). Recall scores a record by its **best chunk**,
then dedups to one line per record. Short records — the common case —
have exactly one chunk, so the sidecar stays one vector per record in
practice.

Why chunks: the prototype truncated whole sessions to 256 tokens and the
vector leg lost to BM25 on LongMemEval-S (R@10 0.860 vs 1.000). Chunking
is the fix for that starvation.

## Model

- **Model:** Xenova `all-MiniLM-L6-v2` ONNX (~90 MB), dim 384 — the same
  model the Python prototype uses.
- **Cache location:** `$LARP_MODEL_DIR` if set, else
  `$XDG_CACHE_HOME/larp/models`, else `~/.cache/larp/models`.
- **Lazy download:** on first `--semantic` use, `larp` prints a one-time
  notice naming the model and the cache dir, then downloads `model.onnx`
  + `tokenizer.json` from Hugging Face. The download is never silent.
- **Offline fallback:** if the model is absent and the machine is offline
  (or the download fails, or the cached files are corrupt), the command
  prints a notice and falls back to BM25 for that call. It never fails
  for a missing model.

## Hybrid recall

`larp search --semantic` / `larp recall --semantic` (and the MCP `recall`
tool with `"semantic": true`) fuse three legs with reciprocal rank fusion
(RRF, k=60):

| leg    | weight |
|--------|--------|
| BM25   | 0.50   |
| vector | 0.35   |
| graph  | 0.15   |

The graph leg is empty in v1.4 (co-recall graph is a lifecycle follow-up),
so it contributes nothing; the weights are kept as the paper defaults and
**not** silently renormalized. The same salience × type-decay multiplier
that BM25 uses is applied to the fused score.

Vector-leg hygiene, from the prototype: cosine ≤ 0 rows are dropped, so
the vector leg never returns the whole store on a no-overlap query, and
an empty query (zero vector) skips the vector leg entirely.

## Benchmarks

Semantic recall is benchmarked on a fixed in-repo set
(`examples/semantic_bench.rs`): short records plus long records that
exercise chunking, with keyword, paraphrase, and trap queries that have
known answers. Results are reported as BM25 vs vector vs hybrid
(any-hit@5 / R@10) in `docs/BENCHMARKS.md` under "Semantic recall
(fixed set)". Measured on the fixed set (16 records, 9 queries):

| leg | hit@1 | any-hit@5 | R@10 |
|---|---|---|---|
| BM25 | 5/9 | 6/9 | 6/9 |
| vector | 7/9 | 9/9 | 9/9 |
| hybrid | 7/9 | 8/9 | 8/9 |

> The fixed paper weights do not win everywhere: on the Python
> prototype's synthetic corpus vector-only beat hybrid (R@10 0.840 vs
> 0.631), while on LongMemEval-S BM25 alone beat hybrid (R@10 1.000 vs
> 0.980). The table reports what the weights do; it does not claim they
> are optimal.

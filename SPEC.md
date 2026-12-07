# .larp format spec v0.4

## File layout (v4)

```
header:        "LARP" (4 bytes) | version u16 LE (=4) | reserved u16
manifest slot: fixed-size region at offset 8 (initially 4096 bytes)
segments*:     appended after the manifest slot, in creation order
```

### Manifest slot

The slot holds one manifest blob; the rest of the slot is zeroes.

```
len        u32 LE (total blob bytes, including this header: 4+8+4+entries+tags)
generation u64 LE (increments on every manifest rewrite)
crc32      u32 LE (over generation + entries + tag table)
entries:   count uvarint, then per segment, in file order:
  seg_id       uvarint
  kind         u8 (0 hot, 1 cold-archive, 2 embedding, 3 full-text)
  offset       u64 LE (absolute file offset of the segment header)
  length       u32 LE (segment total bytes, header + blocks)
  record_count u32 LE
  min_id       uvarint
  max_id       uvarint
  level        u8 (zstd level used for the segment's blocks)
  supersessions: count uvarint, then per supersession:
    target     uvarint (id of the superseded record)
    killer     uvarint (id of the correction that supersedes it)
    killer_ts  svarint (the correction's timestamp)
    killer_ttl svarint (the correction's ttl_secs)
tag table: count uvarint, then tag_len uvarint + UTF-8 bytes, repeated
```

The manifest is rewritten in place (single write + fsync) after the
segment bytes it describes are written and fsynced. A manifest whose
length or CRC does not check out is torn: readers fall back to
scanning segment headers from the end of the slot to EOF and rebuild
the manifest in memory (segment headers are self-describing; block
headers give min/max id; record counts are filled in by counting the
frames the read decodes). A torn manifest never loses records.

Segments written but not yet in the manifest (a crash between the
segment write and the manifest update) are ADOPTED by the scan: a
complete, CRC-valid segment found past the manifest's last segment
is part of the file. Bytes past the last good segment that do not
parse as a segment header are a torn tail (same handling as v3).

The slot grows by doubling when a manifest no longer fits: the whole
file is rewritten via temp file + fsync + rename (the same safety as
migration), segment bytes copied verbatim, offsets shifted. The slot
is 4096 bytes to start — enough for ~100 segments plus a few hundred
tags — and doubling keeps growth rare.

### Segment

```
"SEGM" | seg_id uvarint | kind u8 | level u8 | meta_len uvarint | meta bytes
blocks*
```

- `kind`: 0 hot (live records), 1 cold-archive (records older than a
  year, see below), 2 embedding (vectors, see below), 3 full-text
  (full texts of split records, see below).
- `level`: zstd level for the segment's blocks: 3 for hot, embedding
  and full-text segments, 19 for cold-archive segments (cold data is
  written once and rarely read; decompression cost is
  level-independent, measured in #32).
- `meta`: empty for hot, cold-archive and full-text segments. For an
  embedding segment it is the sidecar header encoding (model id, dim,
  quantisation — see the sidecar section of the v2 spec in
  `docs/VECTORS.md` / `src/sidecar.rs`); the source-stat fields in
  that header are zero and ignored — freshness of in-file vectors is
  per record id, not per file stat.

Segment headers are immutable once written: everything that changes
(record counts, supersessions, tag table) lives in the manifest,
which is rewritten on every append. Appends never rewrite segment
or block bytes in place — a new block is always appended at EOF.

### Block

```
"BLCK" | stored_len u32 LE | raw_len u32 LE | crc32 u32 LE | min_id uvarint | max_id uvarint | flags u8
stored bytes
```

- `stored_len` / `raw_len`: compressed / decompressed byte counts.
  `flags` bit 0 set means the stored bytes are zstd-compressed at
  the segment's level (with the file's shared dictionary when one
  exists, #31); clear means stored raw — when compression would not
  shrink the block it is stored raw instead.
- `crc32` covers the stored bytes only. A block whose CRC fails is
  SKIPPED on read (its records are not returned), its bytes are
  saved to `<file>.torn-<unix_ts>-blk<offset>` first (LARP-10's
  save-first rule, extended from the tail to every block; the name
  is deterministic per block, so repeated reads overwrite the same
  backup instead of littering), and the read reports which blocks
  were skipped (see `FileData.skipped_blocks`; `larp verify` lists
  them). The rest of the file stays readable.
- `min_id` / `max_id`: the id range of the frames in the block, so a
  selective read can find the block holding one id by scanning block
  headers only (no decompression).
- A block holds complete frames only — a frame is never split across
  blocks. Packing target is 4096 raw bytes per block; a single frame
  larger than that gets a block of its own.

### v4 frame (inside a block payload, after decompression)

```
payload_len uvarint | id uvarint | flags u8 (reserved, must be 0) | payload
```

No per-frame CRC and no per-frame compression: the block CRC covers
integrity and the block is compressed as a unit (one zstd frame per
block instead of one per record — the per-record zstd headers were
the overhead that made tiny v3 frames expensive). A nonzero flags
byte makes the frame undecodable (torn block).

### v4 record payload

```
type_tag    u8     (0 fact, 1 preference, 2 episode, 3 correction)
timestamp   svarint (unix seconds)
salience    f32 LE (0.0–1.0; non-finite values are rejected on write)
presence    u8     (field-presence flags; see below)
ttl_secs    svarint, only when presence bit 0x40 is set (else 0)
supersedes  uvarint, only when presence bit 0x80 is set (else 0)
est_tokens  uvarint, only when presence bit 0x01 is set
summary     len uvarint + UTF-8 bytes, only when bit 0x02 is set
text        (or delta, see below)
tags        bitmap_len uvarint + bitmap bytes, only when bit 0x04 is set
meta        count uvarint + key/val pairs, only when bit 0x08 is set
```

Presence bits:

```
0x01 est_tokens — token count of the record's FULL text, computed at
     write time with the exact tokenizer when available, else
     chars/4 + 1 (the same estimator as before). The exact tokenizer
     is used only for texts up to 16 KiB: BPE tokenization is
     superlinear on very long inputs (a 15 MiB record takes minutes
     per append), so above 16 KiB the stored count is the chars/4 + 1
     estimate. Recall and the ledger use this stored count instead of
     recomputing it.
0x02 summary — the record's inline summary (TL;DR / episode lead /
     first line, computed at write time, stored explicitly, never
     derived at read time). See the summary split below.
0x04 tags — bitmap over the file tag table in the manifest: bit i
     set means the record has tag i. The bitmap is variable-length
     (as many bytes as the highest set bit needs); a record with no
     tags omits the field entirely.
0x08 meta — key/value metadata pairs.
0x10 delta — this correction stores a prefix/suffix delta against
     the record it supersedes instead of its full text (see below).
     A delta frame never also carries the 0x20 bit.
0x20 full text in cold-text segment — the inline `text` field below
     holds the SUMMARY, and the full text lives in a full-text
     segment (kind 3) under the same record id.
0x40 ttl present (else ttl_secs is 0 = never expires).
0x80 supersedes present (else supersedes is 0).
```

The `text` field (when bit 0x10 is clear) is `text_len uvarint +
UTF-8 bytes`. When bit 0x10 is set, the text field is replaced by:

```
prefix_len uvarint | suffix_len uvarint | middle_len uvarint + middle bytes
```

### Summary + full-text split (#83)

A record with a summary whose full text is longer than the summary
stores the summary inline and the full text in a full-text segment:

- Inline `text` = the summary; bit 0x20 set; bit 0x02 set.
- Full text lives in a full-text segment (kind 3) as entries
  `id uvarint | text_len uvarint | text bytes`, packed into blocks
  like any segment (no per-entry framing beyond that).
- Recall reads summaries only: it never opens full-text segments.
  `get` reads the full-text segment for the record's full text.
- A record with no summary-worthy text (short: at most 500 chars,
  or text identical to its summary) stores its text inline and `get`
  works the same way.
- Migration derives summaries for v3 records (existing TL;DR/lead
  metadata first, else the first sentence cut to 120 chars).

In memory, a summary-mode read returns the record with `text` = the
inline summary and a marker that its full text was not loaded;
a full read returns `text` = the full text. Writers refuse records
whose full text was not loaded, so a summary read can never silently
drop full text on a rewrite.

### Tag table (#85, #36)

The manifest's tag table holds the file's distinct tag strings in
first-seen order (record order on migration, append order after).
Each record stores a bitmap over it instead of the strings. On
migration the table is built from the v3 records' tags. A record
with more tags than fit in 64 bits grows the bitmap — it is
variable-length, never truncated.

### Delta corrections (#37)

A correction may store a delta against the record it supersedes:
the longest common byte prefix and suffix (clamped to UTF-8
character boundaries), plus the differing middle. Reconstruction is
`base[..prefix] + middle + base[len-suffix..]` and is byte-exact.
The delta is stored only when it saves bytes (middle + overhead <
full text); otherwise the full text is stored and bit 0x10 is
clear. The base record MUST be retained while a live delta
references it: compaction never drops a record that is the base of
a live delta, and a whole-file rewrite that is not handed the base
stores the delta's full text instead (a safe expansion, never a
loss). A delta whose base is missing at read time makes its block
undecodable (skipped like a bad CRC).

### Embeddings in the file (#84)

A v4 file carries its vectors in embedding segments (kind 2) instead
of a separate `.vec` sidecar: one file to copy, one cache to keep
warm, no drift. Each embedding segment's blocks hold sidecar
encodings (header + entries, same format as the `.vec` file, same
quantisation: fp32 / fp16 / int8) of a subset of the records; the
segment meta holds the canonical header (model id, dim,
quantisation). Segments merge by record id, later segments winning
for the same id. `larp index` on a v4 file appends a new embedding
segment holding only the newly indexed records (incremental, like
the sidecar was) and creates no `.vec` file; a model or quantisation
change rebuilds from scratch (old embedding segments dropped by a
whole-file rewrite). Migrating a v3 file with a `.vec` sidecar folds
the sidecar's vectors into the new file; the stale `.vec` is left on
disk, ignored afterwards, never deleted silently. A v4 file without
embeddings auto-indexes into the file on first semantic recall.

### Segments and appends (#89)

- The manifest's segment table is the file's index: segment id,
  offset, length, record count, id range, kind, zstd level, and the
  supersession list (target, killer, killer timestamp, killer ttl)
  for the corrections the segment holds. The supersession list is
  what lets `get` decide liveness from the manifest alone, without
  decompressing the file; when the manifest was rebuilt by scanning
  (torn manifest) the list is empty and `get` falls back to a full
  read for liveness.
- Appends go to the current open segment: the last segment, when it
  is hot and has room. A segment fills at 256 records or 64 KiB,
  whichever comes first; the next append starts a new hot segment.
  A single append writes one block (its frame); whole-file rewrites
  pack frames into 4 KiB blocks.
- Recall reads the manifest and merges segments in id order. Hot
  segments only, by default; cold-archive segments are skipped
  unless the caller asks for the archive.
- Compaction (`larp gc` / `larp dedup --compact`) rewrites the file
  into fewer segments: live hot records repacked into 4 KiB blocks,
  cold records into one cold segment, vectors and full texts
  preserved for surviving ids. Compaction stays a whole-file
  rewrite for now (atomic temp + rename) — the segment table is
  what makes a future background compaction possible without one.

### Cold archive segment (#90)

`larp gc` moves records older than 1 year into a cold segment
(kind 1). Default recall never opens cold segments; `recall
--archive` (CLI) / `archive: true` (MCP) searches BOTH the cold
segment AND the `<file>.archive-*.larp` files. A record moves to
cold only together with its whole supersession chain: if any record
in the chain is younger than a year, none of them moves — otherwise
a hot record's killer could go cold and liveness computed from hot
records alone would be wrong.

### Selective reads (#88)

There is no `mmap` in this release (that needs the `memmap2` crate,
a new dependency — see CHANGELOG). What ships instead is positioned
reads: `read_record_by_id` finds the segment and block holding one
id from the manifest and block headers, then reads and decompresses
only that block (`std::fs::File::read_at`). `larp get` uses it, and
correction appends use it to fetch a delta base. The 256 MiB total
decompression cap still applies as the safety net. A test counts
the bytes a selective read touches to prove a large file is never
fully read.

### Checksums (#87)

See the block layout above: every block carries its own CRC32, so a
torn block does not invalidate the file. See also the manifest CRC
and the save-first rule for skipped blocks.

## File layout (v3)

```
header:  "LARP" (4 bytes) | version u16 LE | reserved u16
record*: payload_len uvarint | crc32 u32 LE | id uvarint | flags u8 | payload
```

- v3: frames use variable-length integers (LEB128; signed values
  zigzag-encoded). Flags bit 0 means the payload is zstd-compressed
  (level 3); when compression would not shrink a payload it is stored
  raw instead. The CRC covers the id bytes, the flags byte, and the
  stored payload bytes. The record id lives in the frame, so an
  append can find the next id by scanning frame headers without
  decompressing anything.
- v2: `payload_len u32 LE | crc32 u32 LE | payload`, payload
  zstd-compressed. CRC over the stored (compressed) bytes.
- v1: same framing as v2, payload stored raw.

## Record payload (v3; after decompression when compressed)

```
type_tag    u8     (0 fact, 1 preference, 2 episode, 3 correction)
timestamp   svarint (unix seconds)
salience    f32 LE (0.0–1.0; non-finite values are rejected on write)
ttl_secs    svarint (0 = never expires)
supersedes  uvarint (corrections only, else 0)
text_len    uvarint
text        UTF-8 bytes
tag_count   uvarint
tags        tag_len uvarint + UTF-8 bytes, repeated
meta_count  uvarint
meta        key_len uvarint + key + val_len uvarint + value, repeated
```

v1/v2 payloads (legacy) use the fixed 41-byte header instead:

```
id          u64 LE
type_tag    u8
timestamp   i64 LE
salience    f32 LE
ttl_secs    i64 LE
supersedes  u64 LE
text_len    u32 LE
text        UTF-8 bytes
```

v1/v2 records have no tags or metadata; they read as empty.

## Rules

- Records are append-only. Never rewrite a record in place.
- A correction record supersedes the record named by `supersedes`. Only
  corrections supersede; the field is inert on other types.
- Liveness is evaluated by parity along each supersession chain: a
  correction supersedes its target, but if that correction is itself
  superseded (for example, forgotten), the target revives. So forgetting
  a correction undoes the forget. Expired corrections stop superseding.
- A record with `ttl_secs > 0` is expired once `now > timestamp + ttl_secs`.
- A trailing partial frame, CRC mismatch, unknown flag bit, or undecodable
  payload means a torn write: readers stop there and ignore the rest.
  Earlier records are never affected. **Appends truncate the file back
  to the last good frame before writing**, so a crash mid-write can never
  make later appends silently unreachable or reuse ids. The bytes cut off
  are first saved to `<file>.torn-<unix_ts>`: the bad frame may be in the
  middle of the file, with valid records after it.
  In v4 the same rule applies per block (a bad block is skipped, its
  bytes saved, the rest of the file stays readable) and per manifest
  (a torn manifest falls back to scanning segment headers).
- Whole-file rewrites (compact, import, migration) write a temp file in
  the same directory, fsync it, then rename it over the original, so a
  crash mid-rewrite leaves the old file intact. Appends fsync before
  returning.
- All mutations take an advisory exclusive lock on `<file>.lock`, so two
  writers cannot interleave or lose each other's records. The lock is
  advisory: it coordinates larp writers, it cannot stop other programs
  editing the file by hand.
- Readers accept v1, v2, v3, and v4. Writers always emit v4. Appending
  to a v1/v2/v3 file migrates the whole file to v4 (a torn tail, if
  any, is dropped after being saved to `<file>.torn-<unix_ts>`).
  `larp init` creates v4 files. Old binaries cannot read v4.
- A single record decompressing beyond 16 MiB is rejected (zip-bomb guard)
  and treated as a torn tail. All compressed records of one file together
  may decompress to at most 256 MiB; beyond that the read fails with an
  error (not a torn tail, so no later append truncates anything).
  In v4 the 256 MiB cap counts decompressed block payloads.
- Forget markers: `forget` appends a correction with salience 0, text
  `forgot #<id>`, and metadata `larp.kind=forget`. Corrections with the text
  `forgotten via mcp` (written by larp <= 1.4) are markers too. Markers count
  for liveness like any correction, but search, recall, list and the live
  counts in stats leave them out (stats reports them as `forget_markers`).
  In v4 markers are ordinary records inside blocks with other records,
  so they share the block's compression instead of sitting in their own
  frames (#40).
- Recall ranking: BM25 (k1 = 1.2, b = 0.75) over whole-word matches,
  times salience, times a decay that applies to episodes only (halving
  every 90 days). Facts and preferences do not fade. Empty query ranks by
  salience (episodes decayed).
- Token estimate: `ceil(chars/4) + 1` per record. When recall caps shown
  text at `max_record_chars`, a longer record is budgeted as
  `ceil(max_record_chars/4) + 1 + 8` (the 8 covers the cut marker).
  In v4 each record stores its token count at write time (exact
  tokenizer when available, else chars/4 + 1); recall and the ledger
  use the stored count instead of recomputing it.
- The store entry points (CLI append, MCP remember) refuse near-duplicates
  of live records of the same type (identical normalized text, or word-set
  Jaccard >= 0.9) and report the existing id instead of storing twice.
- See docs/BENCHMARKS.md for measured size/latency numbers and the honest
  limitations of per-record compression.

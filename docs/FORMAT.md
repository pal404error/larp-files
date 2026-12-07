# .larp format — public specification (v4)

`.larp` is a single-file format for AI agent memory: small on disk, cheap to
load, searchable, and versioned. No server, no database. Copy it, email it,
commit it to git.

## Design goals

1. **One file, no server.**
2. **Token-budget recall** — ask for memories that fit N tokens, get the best
   ones, never a blind full-file dump.
3. **Versioned and correctable** — memories are superseded, never silently
   rewritten, so history stays traceable.
4. **Crash-safe appends** — a killed writer can only tear the tail, and the
   next append truncates back to the last good frame before writing.
5. **Safe for parallel writers** — mutations take an advisory lock, so two
   agents appending at once cannot interleave or lose records.
6. **Human-debuggable** — any file renders as Markdown.

## File layout (v4)

```
header:   "LARP" (4 bytes) | version u16 LE (= 4) | manifest slot size u16 LE
manifest: len u32 LE | generation u64 LE | crc32 u32 LE | segment table + tag table
          (lives in a fixed slot at offset 8, initially 4096 bytes; grows by
           whole-file rewrite when the blob outgrows its slot)
segment*: "SEGM" | seg_id uvarint | kind u8 | level u8 | meta_len uvarint | meta
block*:   "BLCK" | stored_len u32 LE | raw_len u32 LE | crc32 u32 LE
          | min_id uvarint | max_id uvarint | flags u8 | new_tag_count uvarint
          | new tags (len uvarint + UTF-8 bytes, repeated) | stored bytes
```

- **v4** (current) divides the file into **segments** (hot, cold, embedding,
  full-text) listed in a **manifest** (segment id, offset, length, record
  count, id range, kind, supersession list). Each segment holds **4 KiB
  blocks** of complete frames, compressed independently with zstd (level 3
  for hot/text/embedding segments, level 19 for cold ones); a frame is never
  split across blocks. Each block carries its own CRC32 over the stored
  bytes. Appends go to the current open segment; when it fills (256 records
  or 64 KiB) a new segment starts. Recall reads the manifest and merges
  segments in id order; `get` reads a single block by positioned read
  (`read_at`), never the whole file.
- **Manifest crash safety.** Segment bytes are written and fsynced *before*
  the manifest is rewritten (generation + 1, fsync). A manifest whose CRC
  fails falls back to scanning segment headers — the tag table is rebuilt
  from each block header's `new_tags`, and segment counts/supersessions are
  recovered by decoding. Orphan segments past the manifest's covered end
  are adopted by the scan.
- **v3** frames use variable-length integers (LEB128; signed values
  zigzag-encoded): `payload_len uvarint | crc32 u32 LE | id uvarint |
  flags u8 | payload`. Flags bit 0 means zstd-compressed at level 3; when
  compression would not shrink a payload it is stored raw instead. The CRC
  covers the id bytes, the flags byte, and the stored payload. The id lives
  in the frame, so appends find the next id by scanning frame headers
  without decompressing anything.
- **v2** frames are `payload_len u32 LE | crc32 u32 LE | payload` with a
  zstd-compressed payload; **v1** is the same framing with a raw payload.
- Readers accept v1, v2, v3, and v4. Writers always emit v4. Appending to a
  v1/v2/v3 file migrates the whole file to v4 (records, tags, and any
  `.vec` sidecar are folded in; the stale `.vec` is left on disk and
  ignored afterwards).

## Record payload (v4; inside a block, after decompression)

```
presence  u8     (bit per optional field, see below)
type_tag  u8     (0 fact, 1 preference, 2 episode, 3 correction)
timestamp svarint (unix seconds)
salience  f32 LE (0.0–1.0)
est_tokens uvarint, only when presence bit 0x01 is set
summary   len uvarint + UTF-8 bytes, only when bit 0x02 is set
text      (or delta, see below)
tags      bitmap_len uvarint + bitmap bytes, only when bit 0x04 is set
meta      count uvarint + key/val pairs, only when bit 0x08 is set
```

Presence bits: `0x01` est_tokens (token count of the FULL text, computed at
write time — exact tokenizer for texts up to 16 KiB, else chars/4 + 1);
`0x02` summary (inline summary: TL;DR / episode lead / first line, computed
at write time); `0x04` tags (bitmap over the manifest's tag table — bit i
means the record has tag i; variable-length, as many bytes as the highest
set bit needs); `0x08` meta; `0x10` delta correction (prefix/suffix delta
against the superseded record instead of the full text — see below);
`0x20` cold-text (the inline text IS the summary; the full text lives in a
full-text segment); `0x40` TTL; `0x80` supersedes. Empty/default fields are
omitted entirely, which compacts tiny records most (a minimal preference
frame is 25 bytes in v4 vs 31 in v3).

**Summary split.** A record whose text is over 500 chars and has a summary
different from the text stores the summary inline and the full text in a
full-text segment (referenced by record id). Summary-mode reads never open
the full-text segments; `get` resolves the full text by positioned read.
Short records store their text inline and never split.

**Delta corrections.** A correction may store a prefix/suffix delta
(common prefix length + common suffix length + the differing middle)
against the record it supersedes, instead of the full text; reconstruction
is `base[..prefix] + middle + base[len-suffix..]`. The delta is stored
only when it saves bytes (middle + overhead < full text); otherwise the
full text is stored. A delta is never written against a base that would
split (its full text lives in a cold-text segment a summary-mode read never
opens), and compaction never drops a base a live delta references.

**Embeddings (v4).** Vectors live in the file as embedding segments
(segment meta = the sidecar header: model id, dim, quantisation), keyed by
record id + chunk. `larp index` writes them into the `.larp` file — no
`.vec` is created for v4 files. A v4 file without embeddings auto-indexes
into the file on first semantic recall.

**Cold segments.** `larp gc` moves records older than 1 year (with their
whole supersession chain, only when every member is that old) into a cold
segment (`kind=cold`); default recall skips cold segments, `recall
--archive` opens them (plus any `<file>.archive-*.larp` files).

## Record payload (v3; after decompression when compressed)

```
type_tag    u8     (0 fact, 1 preference, 2 episode, 3 correction)
timestamp   svarint (unix seconds)
salience    f32 LE (0.0–1.0)
ttl_secs    svarint (0 = never expires)
supersedes  uvarint (corrections only, else 0)
text_len    uvarint
text        UTF-8 bytes
tag_count   uvarint
tags        tag_len uvarint + UTF-8 bytes, repeated
meta_count  uvarint
meta        key_len uvarint + key + val_len uvarint + value, repeated
```

v1/v2 payloads use the legacy fixed 41-byte header (id, type, timestamp,
salience, ttl, supersedes, text length, text) and have no tags/metadata.

## Semantics

- **Append-only.** Records are never rewritten in place.
- **Corrections.** A correction record supersedes the record named by
  `supersedes` (only corrections supersede). Liveness follows parity
  along each chain: if a correction is itself superseded — for example,
  forgotten — its target revives. So forgetting a correction undoes the
  forget. Readers exclude non-live records from results; old records stay
  in the file as history.
- **Expiry.** A record with `ttl_secs > 0` is expired once
  `now > timestamp + ttl_secs`. Expired corrections stop superseding.
- **Torn writes.** In v4 a trailing partial segment, a block CRC mismatch,
  an unknown flag bit, or an undecodable block means that block (or tail)
  is torn: the reader SKIPS the bad block, saves its bytes to a
  `<file>.torn-<ts>-blk<offset>` file, reports it (stderr warning and
  `larp verify`), and keeps the rest of the file readable. The next append
  truncates back to the last good segment first, so nothing written after
  a crash is silently lost. In v1–v3 a trailing partial frame, CRC
  mismatch, unknown flag bit, or undecodable payload means a torn write:
  readers stop there and ignore the rest. Earlier records are never
  affected.
- **Durability.** Whole-file rewrites (compact, import, migration) write
  a temp file, fsync it, then rename it over the original. Appends fsync
  before returning. Mutations hold an advisory exclusive lock on
  `<file>.lock`.
- **Safety cap.** A single record decompressing beyond 16 MiB is rejected
  and treated as a torn tail (zip-bomb guard).
- **Recall ranking.** BM25 (k1 = 1.2, b = 0.75) over whole-word matches —
  "rust" does not match "trust" — times salience, times a decay that
  applies to episodes only (halving every 90 days). Facts and preferences
  do not fade. Rare terms outweigh common ones.
- **Token estimate.** `chars/4 + 1` per record on v1–v3 files. In v4 each
  record stores its token count at write time (exact tokenizer for texts
  up to 16 KiB, else chars/4 + 1) and recall and the ledger use the stored
  count instead of recomputing it.
- **Duplicates.** The store entry points (CLI append, MCP remember)
  refuse near-duplicates of live records of the same type and report the
  existing id instead.
- **Tags.** Records carry project/namespace tags and extensible metadata;
  recall and search accept a tag filter.

## CLI

```
larp [--file <path>] append --type <fact|preference|episode|correction>
     [--salience <0..1>] [--ttl <secs>] [--supersedes <id>]
     [--tag <t>]... [--meta <k=v>]... <text>
larp [--file <path>] list
larp [--file <path>] dump
larp [--file <path>] search [--tag <t>] <query>
larp [--file <path>] recall [--max-tokens <n>] [--tag <t>] [query]
larp [--file <path>] compact
larp [--file <path>] import <path.jsonl>|-     # - reads stdin
larp [--file <path>] export [--live]
larp [--file <path>] mcp                       # MCP server over stdio
larp --version
```

Default file is `memory.larp` in the current directory. Recall, search,
and list lines carry score (when ranked), salience, timestamp, and tags,
so a caller can judge staleness.

## JSONL interchange

One JSON object per line:

```json
{"id": 1, "type": "fact", "timestamp": 1793106955, "salience": 0.9, "ttl_secs": 0, "supersedes": 0, "text": "the user prefers rust", "tags": ["work"]}
```

`tags` and `meta` are omitted when empty, so old interchange files still
parse. On import, ids are preserved when they do not collide with existing
records or each other; otherwise fresh ids are assigned, and `supersedes`
references inside the same batch are remapped to match.

## MCP server

`larp mcp` speaks JSON-RPC 2.0 over stdio (newline-delimited) and exposes:

| Tool | Arguments | Effect |
|---|---|---|
| `remember` | `text` (required), `type`, `salience`, `ttl_secs`, `supersedes`, `tags`, `meta` | Appends a record, returns `stored #id` — or `already stored as #id` for a near-duplicate |
| `recall` | `query`, `max_tokens` (default 2000), `tag` | Returns best memories fitting the budget, with score, salience, and timestamp per line |
| `forget` | `id` (required) | Appends a correction superseding the record; history is preserved, never deleted; forgetting a correction revives its target |
| `list` | `limit` (default 100) | Lists live memories |
| `stats` | — | File statistics: totals, live counts by type, token estimate |

The server answers protocol version `2024-11-05`, the version it
implements, and caches records between calls (reloading when the file's
mtime or size changes), so calls no longer re-read the whole file.

Add it to any MCP-compatible client:

```json
{"mcpServers": {"larp": {"command": "larp", "args": ["--file", "/path/to/memory.larp", "mcp"]}}}
```

## Versioning

- The crate follows SemVer; the on-disk format has its own version in the
  header. Format changes bump the header version and ship a reader for the
  previous versions plus an auto-migration path (as v1 -> v2, v2 -> v3, and
  v3 -> v4 did). Old binaries cannot read v4 files.
- See [BENCHMARKS.md](BENCHMARKS.md) for measured size/latency numbers and
  the honest limitations of per-record compression.

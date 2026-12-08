# Benchmarks — Phase 3

Method: `cargo run --release --example bench` — 10,000 generated memories
(facts, preferences, episodes; short texts, heavy template repetition).
Machine: this dev VM. Re-run to reproduce.

## Results

| Metric | Value |
|---|---|
| Records | 10,000 |
| .larp (v4, block-compressed segments) size | 189,819 bytes |
| Markdown dump size | 1,147,515 bytes |
| JSONL size | 1,211,242 bytes |
| .larp vs Markdown | **16.5%** |
| .larp vs JSONL | **15.7%** |
| Bulk write (10k records) | 15 ms |
| Search (avg, 10k records) | 6.85 ms |
| Recall (avg, 10k records) | 6.05 ms |
| Single append on 10k file | 1 ms |
| Recall at 2000-token budget | 3 records, 33 tokens used |

Sizes and token counts are the no-model (chars/4) numbers — the CI
benchmarks job has no model cached. With the exact tokenizer the same
file is 190,717 bytes and the recall uses 27 tokens. The v3 numbers
were 881,091 bytes (76.8% of Markdown) and 181 records / 1,991 tokens;
the recall drop is the deliberate #20 short-query cap (a 1-word query
serves at most 3 records), not a regression — see below.

![File size chart](benchmark-chart.svg)

## Regression gate

The Benchmarks workflow fails on regressions vs
[benchmark-baseline.txt](benchmark-baseline.txt), checked by
`.github/scripts/check-bench.py`: sizes and token counts +10%,
percentage points +2.0, latencies 3x (shared runners are noisy), and
the recall count must not drop. To update the baseline after an
intentional change, re-run `cargo run --release --example bench`,
replace the values in the baseline file, and say why in the commit
message.

## Honest reading

**The size target was missed, then narrowed.** The plan aimed for ≥50%
smaller than Markdown. Format v2 measured only 9% smaller: records here
are short (~60–100 chars), so per-record framing (41 bytes of metadata +
zstd frame overhead per record) dominated, and per-record compression
cannot exploit repetition *across* records — which is where most of the
redundancy lives. Format v3 (variable-length header fields, store the
payload raw when compression would not shrink it) closed part of the gap:
**23% smaller than Markdown** (76.8%). The remaining gap is still mostly
cross-record repetition, which only block compression would capture.

**Search got slower and better at the same time.** v2 search was a
substring scan (0.90 ms); v3 ranks with BM25 over whole-word matches
(5.85 ms at 10k records). That is still single-digit milliseconds per
call — fine for one recall per agent turn — and it buys rare-term
weighting and whole-word matching that the substring scan got wrong.
The latency baseline was regenerated for this intentional change, and
the gate still guards against future 3x regressions.

**The token story is the real win.** The full 10,000-record Markdown file is
~287,000 tokens (bytes/4 estimate). Under v3, token-budget recall served
the 181 best memories in 1,991 tokens — **99.3% fewer tokens** than a
full-file dump. Under v4 the same 1-word bench query ("rust") serves 3
records in 33 tokens: the #20 short-query cap trades breadth for tokens
on short queries, deliberately. A longer, specific query still fills
the budget the old way. That, not raw bytes, is what saves agent cost.

## Format v4 (2.0.0, 2026-12-08)

v4 replaces per-record framing with block-compressed segments (4 KiB
blocks, one zstd frame per block), a manifest, a tag table with per-record
bitmaps, presence-flag frames, stored token counts, a summary/full-text
split, in-file embeddings, and delta corrections. Measured on this VM:

| Corpus | v3 | v4 packed (compaction steady state) | v4 appended (one block per append) |
|---|---|---|---|
| 600 bench-style records (~160 chars, 2 shared tags) | 102,605 B | **13,349 B (7.7× smaller)** | 113,969 B |
| 600 records sharing 2 tags | 40,571 B | **6,896 B (5.9× smaller)** | 43,856 B |
| Real 16-record bench corpus | 1,391 B | 5,327 B | 6,288 B |

The honest reading: **the v4 size win is a packing win, not an append win.**
The append path writes one block per record and pays the 4,096-byte
manifest slot, so a small or append-built v4 file is BIGGER than the same
v3 file (at 16 records the slot alone is 3× the whole v3 file). The win
appears in the packed build — block compression exploiting repetition
*across* records, the tag table storing shared strings once, no per-frame
CRC, and presence flags omitting empty fields. Compaction is what packs,
so the steady state after `larp gc` / `larp dedup --compact` is the packed
number. Other v4 measurements: a minimal preference frame is 25 bytes (v3:
31); a small correction to a 310-char record stores a 24-byte delta frame
vs 329 bytes for the full copy; six forget markers cost 84 marginal bytes
packed (section D measured 34 B together vs 288 B in own frames) but 384
marginal bytes appended — markers share blocks only when packed (#40
PARTIAL). A selective `get` of record 1 in a 120-record file reads 5,082
bytes, and a selective read of record 100 reads 7,903 of a 16,962-byte file
— positioned reads (`read_at`), not mmap: no `memmap2` dependency was
added, so this is selective block reads, not memory mapping.

**Recall behaviour is unchanged by v4.** `larp bench-recall` before and
after the migration, identical: uncapped 1258 tokens, 5/9 hit@1, 6 hit@5,
251.6 tok/correct; cap 50: 209 tokens, 5/9, 41.8 tok/correct. The token
bench is likewise unchanged: 1522 tokens without a model, 1258 with the
exact tokenizer (gate 1674). The summary/full-text split (#83) is PARTIAL
for exactly this reason: recall still ranks on full text, because ranking
on summaries alone made a record with an explicit TL;DR unfindable by a
term that lives only in its body — the storage split is done, the
summary-only ranking is not.

## Semantic recall (fixed set) — v1.4

Method: `cargo run --release --example semantic_bench` — a fixed corpus
shipped in-repo (12 short records + 4 long records of ~300 tokens each,
so the sidecar holds 2 chunks and the best-chunk rule is exercised),
9 queries with known gold record ids: 4 keyword, 3 paraphrase
(zero shared tokens with the gold), 2 trap (share a token with a
distractor that outranks the gold on keywords alone). Legs: BM25,
vector-only (best chunk per record), hybrid (RRF 0.50/0.35/0.15, k=60).

| query | class | gold | BM25@1 | vector@1 | hybrid@1 |
|---|---|---|---|---|---|
| rust | keyword | 1 | 1 | 1 | 1 |
| invoice template | keyword | 4 | 4 | 4 | 4 |
| quarterly planning | keyword | 7, 13 | 13 | 7 | 13 |
| race condition | keyword | 8, 14 | 14 | 8 | 14 |
| unpaid bill | paraphrase | 3 | — | 3 | 3 |
| early caffeine | paraphrase | 5 | — | 5 | 5 |
| lives in the capital | paraphrase | 2 | 14 | 2 | 6 |
| the user likes coffee | trap | 5 | 6 | 6 | 6 |
| tea every morning | trap | 5 | 5 | 6 | 5 |

| leg | hit@1 | any-hit@5 | R@10 |
|---|---|---|---|
| BM25 | 5/9 | 6/9 | 6/9 |
| vector | 7/9 | 9/9 | 9/9 |
| hybrid | 7/9 | 8/9 | 8/9 |
| vector (fp16 sidecar) | 7/9 | 9/9 | 9/9 |
| vector (int8 sidecar) | 7/9 | 9/9 | 9/9 |
| hybrid (fp16 sidecar) | 7/9 | 8/9 | 8/9 |
| hybrid (int8 sidecar) | 7/9 | 8/9 | 8/9 |

Sidecar quantisation (#33/#34, `LARP_BENCH_QUANT=fp32|fp16|int8` on the
bench example): the numbers are identical at all three quantisations —
neither fp16 nor int8 regresses the bench. Sidecar bytes on this corpus
(20 chunk vectors, dim 384): fp32 30812, fp16 15452 (50.1%), int8 7852
(25.5% of fp32).

Honest reading: the vector leg wins the paraphrases outright (3/3 at
hit@1 where BM25 gets 0/3) and has the best any-hit@5 (9/9). Hybrid
ties vector on hit@1 (7/9) but loses one any-hit@5: on "lives in the
capital", BM25 matches the stopwords "the"/"in" in the long debugging
record and the fusion drags the vector leg's correct #1 down to #6 —
the fixed paper weights do not win everywhere, and BM25's stopword
noise can poison the fusion. The trap "the user likes coffee" fools
all three legs: MiniLM rates sentence-structure similarity ("the user
likes tea") above the coffee/espresso link. The long records (13, 14)
rank top-1 on their keyword queries in all three legs, so best-chunk
scoring works. Nine queries is a directional signal, not a paper-grade
eval — the same weights underperformed the best single leg on the
Python prototype's corpora too (synthetic: vector R@10 0.840 vs hybrid
0.631; LongMemEval-S: BM25 R@10 1.000 vs hybrid 0.980).

## Next optimizations (not yet implemented)

1. **Shared zstd dictionary** stored in the header, trained on record text —
   should compress short records far better than per-record frames alone.
   UPDATE: a static shared dictionary was measured and REJECTED — it cut
   bench-like text to 59.5% of plain size but gave 100.7% (no gain) on
   held-out vocabulary, i.e. it would flatter the benchmark without
   helping real diverse memories. DONE in section D (#31), differently:
   a per-file dictionary trained on that file's own records, stored as a
   `<file>.dict` sidecar — no format version bump, no header change. The
   dictionary is 512 bytes by design: a 1 KiB+ dict wins bigger on the
   file's own text (~19% of plain) but loses on held-out text (~117%),
   while the 512-byte dict wins on both (59.0% same-vocabulary, 89.1%
   held-out, file-level). The cold-start story: training refuses files
   under 8 KiB of record text, and files without a dictionary work
   exactly as before.
2. **Block-compressed segments** (compress batches of records together) to
   exploit cross-record repetition. DONE in v4 (2.0.0): 4 KiB blocks, one
   zstd frame per block — 600 bench-style records pack to 13,349 bytes vs
   102,605 in v3. See "Format v4" above for the honest append-path caveat.
3. **Faster appends**: DONE in v3 — appends scan frame headers only
   (CRC-checked, no decompression) to find the next id: 4 ms at 10k
   records, down from 65 ms. The MCP server additionally caches records
   between calls.
4. **Semantic recall** (local embeddings mixed with BM25): DONE in v1.4 —
   see "Semantic recall (fixed set)" above. The paraphrase gap the
   relevance test suite documented is closed: a paraphrase with no shared
   words is now found by the vector leg and by hybrid recall.

## Independent comparison: SQLite FTS5 (user-measured, 2026-10-28)

Same 10,023 memories and 18 queries with one known right answer each,
larp 1.2.0 against SQLite FTS5 with BM25 ranking. Top-5 accuracy:

| Category | larp 1.2.0 | SQLite FTS5 |
|---|---|---|
| Exact words | 5/5 | 5/5 |
| Multi-word | 5/5 | 5/5 |
| Word-fragment traps ("art" vs "start") | 5/5 | 5/5 |
| Paraphrases (no shared words) | 0/3 | 0/3 |

File size: 898 KB (larp) vs 1,364 KB (SQLite) — larp 34% smaller.
Time per query: ~3 ms in-library, 22 ms via CLI (including ~8 ms
process start) vs 0.45 ms for SQLite.

Notes: the few top-1 differences came from flaws in the query set, not
from either tool's ranking — one decoy really did contain "rust" as a
whole word, "ottawa" and "pay" each had two valid answers, and on ties
larp prefers higher-salience memories by design. The 0/3 paraphrase
result on both sides confirms the gap is inherent to keyword search,
not a larp defect — and v1.1.0's substring matching would have failed
the fragment traps that v1.2.0 now passes.

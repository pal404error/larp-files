# Changelog

All notable changes to `.larp` (`larp-memory`) will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), adhering to [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Fixed
- **CI green again after the v2.0 push:** the lint job failed on
  `clippy::needless_bool` (clippy 1.100) in the preference-extraction
  heuristic — now returns the boolean directly. Both Windows jobs
  failed to compile: v4 selective reads used the Unix-only
  `File::read_at` — now a cross-platform `positioned_read`
  (`read_at` on Unix, `seek_read` on Windows). The macOS test
  `init_clients_share_one_file_and_one_sidecar` failed because
  `larp init` writes the canonical `/private/var/…` path while the
  test compared against the raw `/var/folders/…` temp path — the
  test now canonicalizes both sides.
- **Bench baseline updated to v4:** the Benchmarks gate failed on
  `picked: 3 < 181` — the #20 short-query cap (deliberate
  default-on: a 1-word query serves at most 3 records). Baseline is
  now the no-model numbers (larp 189,819 B, 16.5% of Markdown,
  picked=3, used=33); see `docs/benchmark-baseline.txt`.

---

## [2.0.0] — 2026-12-08

**Breaking:** the on-disk format moves from v3 to v4, and the crate version
bumps 1.5.0 → 2.0.0. Readers accept v1/v2/v3 AND v4; appending to a
v1/v2/v3 file auto-migrates it to v4 (records, tags, and any `.vec`
sidecar folded in; the stale `.vec` is left on disk and ignored
afterwards). `larp init` creates v4 files. See `SPEC.md` (v0.4) and
`docs/FORMAT.md` for the full v4 layout. Whether to tag/release 2.0.0
is a separate decision — the bump is done, not assumed.

### Added
- **Format v4 — block-compressed segments (#81):** the file is divided
  into 4 KiB blocks holding complete frames (never split a frame),
  compressed independently with zstd (level 3 hot/text/embedding,
  level 19 cold). Recall reads only the blocks containing candidate
  records. 600 bench-style records pack to 13,349 bytes vs 102,605
  in v3 — but the append path writes one block per record and pays
  the 4,096-byte manifest slot, so an append-built v4 file is bigger
  than v3 at small scale (16-record bench corpus: v3 1,391 B, v4
  packed 5,327 B, v4 appended 6,288 B). The size win is a packing
  win; compaction is what packs.
- **Checksums per block (#87):** each v4 block carries its own CRC32.
  On read a bad-CRC block is SKIPPED, its bytes are saved to a
  `<file>.torn-<ts>-blk<offset>` file (save-first, as for the torn
  tail), the read reports the skipped block (stderr warning and
  `larp verify`), and the rest of the file stays readable.
- **Tag bitmap + interned tags (#85, #36):** the manifest carries a tag
  table (distinct tag strings, first-seen order); each record stores
  a variable-length bitmap (bit i = has tag i) instead of the tag
  strings. 600 records sharing two tags: v4 packed 6,896 bytes vs
  v3 40,571. A record with 100 tags round-trips (no silent
  truncation past 64 bits).
- **Type-specific frames (#86):** v4 frames carry a field-presence
  flags byte; optional fields (TTL, supersedes, tags bitmap, meta,
  TL;DR/lead) are omitted when empty/default. A minimal preference
  frame is 25 bytes (v3: 31); a record with all fields present still
  round-trips exactly.
- **Stored token-count per record (#82):** each v4 record carries its
  token count, computed at write time (exact tokenizer for texts up
  to 16 KiB — BPE is superlinear on very long inputs, so above 16 KiB
  the stored count is the chars/4 + 1 estimate). Recall and the ledger
  use the stored count instead of recomputing it. Migration writes it;
  v3 records fall back to computing it on read.
- **Summary + full-text split (#83, PARTIAL):** the storage split is
  done — each record's inline portion carries its summary (TL;DR /
  episode lead / first line, computed at write time and stored
  explicitly) and the full text lives in a cold-text segment;
  summary-mode reads never open the cold section, `get` returns the
  full text, short records stay inline. PARTIAL because recall still
  ranks on full text: ranking on summaries alone made a record with
  an explicit TL;DR unfindable by a term living only in its body
  (`explicit_tldr_is_used_verbatim_on_cli_and_mcp` failed with 0
  records). The summary-only reader exists and is tested; wiring it
  into recall ranking is deferred.
- **Sidecar folded in (#84):** v4 files carry embeddings in the file
  itself (embedding segments, keyed by record id + chunk, with model
  id, dim and quantisation from the v2 sidecar header). `larp index`
  writes embeddings INTO the `.larp` file (no `.vec` created for v4);
  a v4 file without embeddings auto-indexes into the file on first
  semantic recall.
- **Append-only segments with a manifest (#89):** the v4 file has a
  manifest (segment id, offset, length, record count, id range, kind,
  supersession list) at a fixed offset with a CRC and generation
  counter; segment bytes are written and fsynced before the manifest
  is rewritten, and a torn manifest falls back to scanning segment
  headers (tag table rebuilt from block headers' `new_tags`). Appends
  go to the current open segment; a new segment starts at 256 records
  or 64 KiB. Compaction rewrites segments into fewer (6 → 2 segments
  across three append+index cycles).
- **Cold archive segment (#90):** `larp gc` moves records older than 1
  year (with their whole supersession chain, only when every member
  is that old) into a cold segment (`kind=cold`); default recall
  skips cold segments; `recall --archive` (CLI) / `archive: true`
  (MCP) opens both the cold segment AND `<file>.archive-*.larp` files.
- **Selective reads (#88):** `get` and single-record reads use
  positioned reads (`std::fs::File::read_at`) — only the blocks the
  read needs, never the whole file (a selective read of record 100
  in a 120-record file touches 7,903 of 16,962 bytes). This is
  positioned reads, NOT mmap: true mmap needs the `memmap2` crate,
  which was not added (no new crates without asking) — open decision
  for the parent. A bug fixed along the way: the incremental-index
  branch was unreachable (the quant-change branch matched first and
  rewrote the whole file on every re-index); it now requires an
  actual quant difference.
- **Delta encoding for corrections (#37):** a correction frame may
  carry a prefix/suffix delta against the record it supersedes
  (reconstruction `base[..prefix] + middle + base[len-suffix..]`)
  when it saves bytes, else the full text. A small correction to a
  310-char record stores a 24-byte delta frame vs 329 bytes for the
  full copy. Deltas are never written against a base that would
  split, and compaction never drops a base a live delta references.
- **Marker text compression (#40, PARTIAL):** markers are ordinary
  records inside blocks, so they share compression — but only when
  packed. Six forget markers cost 84 marginal bytes packed (section D
  measured 34 B together vs 288 B in own frames) and 384 marginal
  bytes appended, because the append path writes one block per record
  (each pays a block header + a zstd frame). Sharing holds in packed
  builds (compaction), not on the append path.
- **Recall behaviour unchanged by v4:** `larp bench-recall` is identical
  before and after (uncapped 1258 tokens, 5/9 hit@1, 6 hit@5; cap 50:
  209 tokens, 5/9, 41.8 tok/correct), and the token bench is unchanged
  (1522 tokens without a model, 1258 with the exact tokenizer, gate
  1674).


### Added
- **Summarisation & distillation, section E (#41–#50):** everything in
  this section is EXTRACTIVE and deterministic — first sentences,
  medoid sentences, keyword heuristics. No LLM ran, no model was
  called, no new dependency was added.
- **Auto-summarise long episodes at write time (#41):** an episode over
  500 characters gets a `larp.lead` metadata entry holding its first
  two sentences; recall shows the lead (cut to 120 characters, like
  `summary_line`) and `get` returns the full text. Applied in the
  shared append path, so the CLI and MCP both get it. Short episodes
  get no lead.
- **Rolling session summaries (#42):** `larp summarise-session [--tag
  <tag>] [--since <unix-ts>]` collects the matching live episodes
  (tag and/or written-at-or-after the timestamp; both optional) and
  appends ONE episode record whose text is the distinct first
  sentence of each source, tagged `larp.kind=session-summary` with
  `larp.session_sources` listing the source ids; each source is
  superseded by a hidden merge pointer at the summary (sources stay
  in the file for audit and stay readable via `get`). With no
  matching episode it is a no-op with a clear message.
- **Salience-decayed summarisation (#43):** `larp summarise-aged`
  replaces live episodes older than 90 days whose effective salience
  (stored salience after the 90-day halving decay) is below 0.3 with
  a correction record carrying their first 1–2 sentences
  (`larp.kind=summary`). Facts, preferences, corrections, recent
  episodes and high-salience old episodes are untouched, and an
  episode whose first two sentences already are its whole text is
  skipped. Safe to run repeatedly.
- **Preference extraction (#44):** `larp extract-preferences [--tag
  <tag>]` scans episode sentences for an explicit pattern list —
  `prefer(s|red)`, a subject pronoun (`I/he/she/they/we/you/user`) +
  `like(s)/love(s)/hate(s)/dislike(s)`, or a subject pronoun +
  `always/never` — and appends each matching sentence as a short
  preference record (`larp.extracted_from` naming the source
  episode). Questions are never preferences, and the pronoun anchor
  keeps similes ("looks like rain") and subject-less "never" from
  false-positiving. Extraction ADDS records; the source episode stays
  live as history. Re-running extracts nothing new.
- **Sentence-level facts on import (#45):** `import-md
  --sentence-facts` splits blocks over 500 characters into one fact
  record per sentence; shorter blocks keep today's one-record-per-block
  behaviour, and without the flag nothing changes.
- **TL;DR field (#46):** a non-episode record over 500 characters gets
  a `larp.tldr` metadata entry holding its first sentence, cut to 120
  characters (episodes get the 2-sentence lead instead — the lead is
  the episode's summary; an explicit TL;DR still wins over the lead
  at recall time); recall's summary rendering uses the TL;DR when
  present, falling back to the lead / first line otherwise. `larp
  append --tldr "..."` and MCP `remember`'s `tldr` argument set it
  verbatim.
- **Summarise-then-recall, CLI half (#47):** CLI `larp recall` is now
  summary-first by default, like MCP recall since #55 (which covered
  the MCP half); `--full` prints whole records, as before. The
  receipt still reports the budget tally from the fill (the
  full/capped text), as before — only the displayed lines shrank;
  the MCP summary tally counts the shown lines instead. A chunked
  record still shows its chunk, not a 120-character summary of it:
  the chunk is already the ≤256-token minimal unit, and summarising
  it again could drop the match that picked it.
- **Summarisation as a `sleep` step (#48):** `larp sleep` runs the
  nightly maintenance — aged summarisation (#43) plus dedup-apply
  merging (#23/#24) — and reports what it did (`summarised N aged
  episodes, merged M clusters (… distilled, … pointers, …
  superseded), saved ~N tokens per recall`). Safe to run repeatedly:
  the second run changes nothing. This is the nightly-maintenance
  entry point; `larp gc` (#77, a later batch) will subsume it.
- **Question-answering cache (#49, opt-in):** `larp recall
  --qa-cache` and MCP `recall` with `qa_cache: true` consult the
  token ledger for an exact-query match first: when the same query
  was recalled before, the file's stat (mtime + length, now recorded
  on every ledger entry) is unchanged since, and every returned id
  is still live, the previously returned ids' CURRENT summaries are
  returned, marked `(from earlier recall)`, instead of re-ranking.
  Otherwise it falls through to normal ranking. Off by default;
  dry runs bypass the cache.
- **Soft cap on episode length at remember time (#50):** an episode
  over 2000 characters earns a warning on stderr (naming the length
  and suggesting summarising) and is still stored. CLI stdout stays
  exactly `appended #<id>` and the MCP reply stays exactly `stored
  #<id>`; the MCP warning goes to the server's stderr.
- **MCP recall returns one-line summaries by default:** each recall line carries the
  record id, type, score, salience and timestamp plus a one-line summary (first line,
  cut to 120 characters); pass `full: true` for whole records, or `get` by id for the
  full text of one. The token tally counts the tokens actually returned, so summaries
  never overstate the spend.
- **Recall cache in the MCP server:** the same recall twice in one server process
  returns the cached text (marked `(cached)`); `remember` and `forget` invalidate it,
  and the cache key includes the file's stat, so another writer's change is a miss,
  not a stale hit. Bounded at 64 entries.
- **Shorter cap marker (#9):** a capped record now shows `… [+N…]` (3 tokens
  budgeted) instead of `… [+N chars; full text: larp get <id>]`; the record line
  already carries `#<id>`, and the skill doc says once to read the rest with
  `larp get <id>`.
- **Strip and normalise text on remember (#35):** leading/trailing whitespace is
  trimmed, runs of blank lines collapse to one, and a trailing run of `.` `!` `?`
  collapses to its last character. Applied in the append path, so the CLI and MCP
  store the same form, and a messy re-remember is caught as a duplicate.
- **MCP list pagination (#56):** `list` returns 20 at a time (default was 100) with
  a `cursor` argument (the id to continue after; newest first) and a trailing
  `next cursor: <id>` / `next cursor: end` line. `larp list` has the same
  `--limit` / `--cursor` flags and is now newest-first too.
- **`remember` and `forget` return the id only (#58, #59):** verified, not changed —
  MCP `remember` returns `stored #<id>`, MCP `forget` and CLI `forget` return
  `superseded #<id>`, CLI append returns `appended #<id>`; none echo the text.
- **Episodes expire after 30 days by default (#71):** a fresh episode gets
  `ttl_secs = 2592000` when no explicit ttl is given (CLI `--ttl` or MCP
  `ttl_secs` override, including an explicit 0 for "never"); facts, preferences
  and corrections are unaffected. Recall-extension ("unless recalled") is not
  implemented: it would need the file mutated on read, which breaks recall's
  read-only nature.
- **Token ledger (#91):** every recall appends one JSONL entry to
  `<file>.ledger` (timestamp, query, max tokens, tokens used, record count,
  record types) from both the CLI and the MCP server; dry runs and cached
  repeats are not logged. `larp tokens [--days <n>|--week]` reports the last
  7 days grouped by day, with totals and by-type / by-query breakdowns. A
  failed ledger write is logged to stderr and never fails the recall.
- **Recall receipt (#94):** every recall response ends with
  `tokens used: <used> / <max_tokens>, <n> records`, on the CLI and in MCP
  recall (summary and full, including the semantic fallbacks), even when
  nothing matches (`tokens used: 0 / <max_tokens>, 0 records`).
- **Dry-run recall (#99):** `larp recall --dry-run` and MCP `recall` with
  `dry_run: true` show the same ranking and output as a real recall, labelled
  `(dry run — not logged)`, without writing a ledger entry and without
  touching the recall cache.
- **Adaptive per-record cap (#1):** when a `--max-record-chars` cap is in
  play, the cap for the record at rank r (0-based) is `cap / (r + 1)` — the
  top record gets the full cap, the second half, the third a third. The
  budget counts the shown length, and full-mode rendering uses the same
  per-record cap, so what is printed matches what was budgeted.
- **Cap by type (#2):** facts, preferences and corrections get half the
  cap episodes get (multiplier 0.5x vs 1.0x), applied on top of the
  rank scaling. No new flag; it rides the existing cap machinery.
- **Value-density ranking (#3, opt-in):** `larp recall --value-density`
  and MCP `recall` with `value_density: true` rank by score ÷ tokens
  (flat-cap estimate) instead of raw score. Default ranking is unchanged:
  on the semantic bench it loses hit@1 badly (2/9 vs 7/9 hybrid, any-hit@5
  8/9 both), so it stays opt-in.
- **Exact token counting (#4):** the recall budget now counts with the
  bundled MiniLM tokenizer (`tokenizer.json`, same file the embedder
  loads) instead of chars/4, when the model is available; otherwise it
  falls back to chars/4. The ledger's `tokens_used` follows the same
  count. Measured: chars/4 over-budgets plain English by ~12–20% and
  under-budgets code by 47%, URLs by 40%, French by 20% and Japanese by
  80%. Caveat: WordPiece collapses a >100-char run with no spaces to a
  single `[UNK]`, so exact counting under-budgets pathological spaceless
  text (a 4000-char `xxxx…` blob counts as 1 token); the chars/4 fallback
  does not have that failure mode.
- **Stop-early on marginal score (#5, opt-in):** `larp recall
  --score-floor <f>` and MCP `score_floor` stop the fill before the first
  record below the floor, even when budget remains. No floor by default.
  The floor is on the raw score (BM25 x salience x type-decay x per-type
  salience), so useful floors are
  small (e.g. 0.05–0.5 for single-term queries).
- **Query-adaptive budget (#6):** when no explicit budget is given, the
  budget is inferred from the query: ≤3 words → 500 tokens, 4–10 words →
  1000, >10 words → 2000 (the old default). An explicit `--max-tokens` /
  `max_tokens` or `--budget` / `budget` always wins.
- **Head+tail truncation (#7, opt-in):** `larp recall --truncate head-tail`
  and MCP `truncate: "head-tail"` keep the first half of the cap and the
  last half of a capped record, joined by the `… [+N…]` marker; `"head"`
  is today's head-only behaviour. The shown length (and therefore the
  budget) is the same either way.
- **Budget presets (#8):** `larp recall --budget small|medium|large`
  (500 / 2000 / 5000 tokens) and MCP `budget` with the same values. A
  preset together with an explicit `max_tokens` is an error, not a silent
  choice.
- **Post-fill pruning (#10, opt-in):** `larp recall --prune` and MCP
  `prune: true` drop the lowest-value picked record when every query term
  it covers is also covered by another picked record (query tokenised the
  same way as BM25; coverage is whole-word). At most one record is
  dropped. Default-on was tried and reverted: with it on, plain recalls
  lose records (e.g. the second of two records sharing one query term),
  so it stays opt-in.
- **Type-routed queries in the skill doc (#11):** the skill doc now routes
  by intent — "what does the user like" → `types=[preference]`, "what
  happened" → `types=[episode]`, "what is true / what was decided" →
  `types=[fact]`, "what changed / what was corrected" →
  `types=[correction]` — with one example each. No code change; the
  routes are exercised by test.
- **Recency-weighted salience (#12, opt-in):** `larp recall
  --recency-boost` and MCP `recency_boost: true` multiply each
  non-episode record's ranking score by `1.0 + 0.5 * exp(-age_days /
  30)` — a record written today gets 1.5x, at 30 days ~1.18x, at 90 days
  ~1.02x. Episodes are skipped: their recency already lives in the
  episode decay, and applying both would double-count it. Measured on a
  crafted old-vs-fresh pair: without the flag the 90-day-old record at
  salience 0.9 wins, with it the fresh record at 0.7 wins. The 9-query
  bench cannot show it (all records are the same age).
- **Negative filters (#13):** `larp recall --exclude-type <t>` (repeatable)
  and `--exclude-tag <t>` (repeatable), and MCP `exclude_types` /
  `exclude_tags`, remove matching records before ranking — they never
  reach the budget. Exclusion wins over `types`. Excluding everything
  returns "no memories found" (MCP) / 0 records (CLI).
- **Diversity (MMR) on recall (#14, opt-in):** `larp recall --mmr`
  (with `--mmr-lambda <f>`, default 0.65) and MCP `mmr: true` (+
  `mmr_lambda`) re-order the picked records greedily by maximal marginal
  relevance: at each step the remaining record maximising `lambda *
  normalised_score - (1 - lambda) * max Jaccard similarity to an
  already-picked record` comes next (word-set Jaccard on the record text,
  the same measure `find_duplicate` uses; scores are normalised by the top
  picked score first). The set and the tally are unchanged, only the
  order moves.
- **Chunk-level recall (#15, opt-in):** `larp recall --chunk` and MCP
  `chunk: true` return only the best ≤256-token chunk of a long record,
  marked `[chunk i/n]`, instead of the whole record; the budget counts
  only the chunk's tokens. Chunks split on sentence/line boundaries where
  possible, never mid-word (a sentence over the limit is split on word
  boundaries); the best chunk is the one with the best BM25 score against
  the query, falling back to the first chunk when no chunk shares a query
  term. `get` still returns the whole record. The splitter is a text
  splitter, not the sidecar's chunking — the sidecar stores vectors only,
  no spans.
- **Two-pass recall (#16, opt-in):** `larp recall --semantic --two-pass`
  and MCP `two_pass: true` (with `semantic: true`) run cheap BM25 first
  and load the embedding model only when BM25 finds nothing. On a keyword
  query the result equals the BM25-only recall and no `.vec` sidecar is
  created; on a paraphrase BM25 misses, the semantic leg runs and finds
  it.
- **Score floor (#17):** no second mechanism — #17 shares #5's floor.
  Verified on the MCP path (plain and semantic legs); the floor lives in
  the budget fill, which every recall path shares, so a sub-floor record
  cannot reach the output with budget remaining on any of them. Note the
  floor is on the raw score: hybrid RRF-fused scores run ~10x smaller
  than BM25 scores (~0.015 vs ~0.2 here), so a floor tuned for BM25 is
  far stricter on the semantic path and must be set on the hybrid scale.
  `list` has no relevance score, so no floor applies there.
- **Per-type salience defaults (#18):** the ranking multiplier is now
  correction 1.5x, fact 1.25x, preference 1.1x, episode 1.0x, so at equal
  BM25 score the order is correction > fact > preference > episode. The
  multipliers are small, so a strong episode match still beats a weak
  correction. Bench: hybrid hit@1 7/9 before and after (the corpus is
  all-fact, so the multipliers cancel there); the type-order scenario in
  the bench prints `correction fact preference episode`.
- **Golden-record pinning (#19, opt-in):** ledger entries now record the
  ids of the records each recall returned, and `top_returned_ids` computes
  the 5 most-returned ids. `larp recall --pin-top` and MCP `pin_top: true`
  boost those ids by 1.25x and stop the fill early once the pinned records
  picked so far cover every query term (same "covered" definition as
  #10's pruning). No-op with an empty ledger. Measured: after three
  recalls returning record 2, a `--pin-top` recall returns only record 2
  where a plain recall returns three.
- **Query-length-aware k (#20, default):** the fill caps the number of
  records picked by query word count — 1–2 words at most 3 records, 3–6
  words at most 5, longer queries capped by the token budget alone. An
  empty query is uncapped (it is a "show me everything" recall, not a
  short query). Bench: the default fill-order row is unchanged (hit@1
  7/9, any-hit@5 8/9); the value-density diagnostic row's any-hit@5 drops
  8/9 → 6/9, because the 3-record cap cuts the density re-ordering's tail
  on short queries.
- **Auto-merge on remember at ≥0.95 (#21):** `find_duplicate` now also
  returns the duplicate score, and a remember (CLI append and MCP
  `remember` share one library entry point) whose best duplicate scores
  in [0.95, 1.0) appends a merge correction instead of the new record:
  type correction (SPEC: only corrections supersede), superseding the
  existing record, whose text is the sentence union of the old and new
  text (distinct sentences from both, in order, no LLM — the P2 pattern),
  with the new record's type preserved in `larp.merged_type` metadata.
  The reply is `merged #<old> into #<new>`. Exact duplicates (score 1.0)
  and duplicates below 0.95 still report "already stored".
- **Cross-type dedup (#22):** the duplicate check no longer requires the
  same type — a fact and an episode saying the same thing merge (≥0.95)
  or report "already stored" (0.90–0.95, or exact) instead of both being
  stored. `find_duplicate` drops its type argument.
- **Near-duplicate clustering at index time (#23) and merge summaries
  (#24):** `larp dedup --apply` groups live records into clusters
  (word-set Jaccard ≥0.9, transitive) and merges each: a 2-record cluster
  keeps the canonical live and appends one hidden `larp.kind=merge`
  pointer correction superseding the member; a 3+-record cluster appends
  one distilled record superseding the canonical plus a hidden pointer
  per other member. Pointers carry no knowledge (`merged into #<id>`)
  and are hidden from recall/list/stats like forget markers (stats
  counts them on a new `merge_pointers:` line). The distilled record's
  text is an extractive medoid sentence — the single sentence covering
  the most of the cluster's shared terms — not LLM summarisation. There
  is no daemon or scheduler in larp, so the merge runs on demand via
  `larp dedup --apply` (and later `larp gc`); nothing runs on a schedule.
- **Superseded records never reach recall (#25):** verified, not changed
  — superseded records were already excluded by `live_records`. Pinned by
  test + measurement: a fixture with 4 of 10 records superseded returns
  exactly the 6 live ones from plain, semantic, and MCP `full=true`
  recall and from `list`, and the recall's token tally equals the 6 live
  records' token cost (the superseded 4 cost 0).
- **Dedup across tags (#26):** verified, not changed — `find_duplicate`
  never looked at tags. Pinned by test: the same text under different
  tags (and different tag sets) is detected as a duplicate and merges
  at ≥0.95.
- **Import-time dedup across files (#27):** verified, not changed —
  `import-md` already re-reads the destination file per candidate.
  Pinned by test: importing the same markdown file twice adds 0 records
  the second time, and importing a second overlapping file adds only the
  genuinely new blocks.
- **Duplicate embeddings flagged for merge (#28, PARTIAL):** the library
  scans the sidecar's stored vectors pairwise (cosine ≥0.99, first chunk
  per record, O(n²)) and `larp dedup --dry-run` lists the pairs as a
  "vector duplicates" section. Measured with the real MiniLM model: no
  realistic pair the text dedup misses reaches 0.99 — the highest is a
  synonym swap at 0.9047 (word-order swaps reach 0.9475 but are already
  caught by text Jaccard; a paraphrase measures 0.6706; only a
  punctuation-only pair, which text dedup already catches, clears 0.99
  at 0.9954). The threshold is deliberately NOT lowered; the scan still
  flags legacy identical-text records (cosine 1.000) in the sidecar.
- **`larp dedup --dry-run` (#29):** lists the duplicate clusters and
  vector-duplicate pairs, and for each cluster reports the tokens the
  non-canonical members would cost per recall (exact count when the
  bundled tokenizer is available, else the chars/4 estimate) plus a
  grand total `would save ~N tokens per recall`. Vector pairs are listed
  but not added to the total (they may overlap a text cluster). Bare
  `larp dedup` is a dry run. Read-only: verified by test that the file
  is byte-identical after a dry run. Measured on the test fixture
  (one 2-record cluster): would save ~28 tokens per recall.
- **Compact merge tombstones (#30):** `larp dedup --compact` rewrites the
  file without the merge pointers and their dead targets (pointer +
  target go together; live records, forget markers, and records
  superseded by a non-merge correction are never touched), saving the
  removed records first to a `<file>.compacted-<ts>` backup — a valid
  `.larp` file holding exactly the removed records (LARP-10's save-first
  rule). Measured on the test fixture: 12 records / 1197 bytes → 5
  records / 462 bytes (3 pointers + 4 targets removed), all live records
  surviving with identical text/ids, backup verified to hold the 7
  removed records. `larp gc` (#77) will call the same function later;
  until then this is the compaction entry point.
- **Per-file shared dictionary (#31):** `larp dict` trains a zstd
  dictionary from the file's own records and stores it as a
  `<file>.dict` sidecar — no `.larp` format change. New records are
  compressed with it; files without a dictionary work exactly as
  before. The dictionary is 512 bytes by design: measured, a 512-byte
  dict wins on BOTH the file's own vocabulary (50 new same-distribution
  records grow the file by 5183B vs 8786B plain, 59.0%) and clearly
  different vocabularies (6538B vs 7341B plain, 89.1% — cooking /
  gardening / sailing text; payload-level 87.5%, and 90.7% on a second
  medical/legal held-out set). A 1 KiB+ dict wins bigger on the file's
  own text (~19% of plain) but LOSES on held-out text (~117%), so it
  was rejected — the v1.2 static dictionary failed the same way
  (59.5% bench-like, 100.7% held-out). Retraining over an existing
  dictionary needs `--force`: it rewrites the whole file so every frame
  matches the new dictionary, with save-first backups of the old
  `.larp` (`<file>.pre-dict-<ts>`) and old `.dict`
  (`<file>.dict-backup-<ts>`), and the rewrite is verified by re-reading
  before success is reported. The `.dict` is load-bearing, unlike the
  rebuildable `.vec` — a frame compressed with a dictionary needs that
  dictionary to decode, so keep it next to the `.larp` file; a missing
  or unparsable sidecar degrades to "no dict" for frames that were not
  compressed with one. Training refuses files under 8 KiB of record
  text.
- **Per-type compression levels (#32):** episodes are written at zstd
  level 19, facts / preferences / corrections stay at level 3. No
  format change — the zstd frame header carries the level, so the
  reader never needs it stored, and old level-3 files read unchanged.
  Measured on natural-prose episode text (885B): level 19 is 498B vs
  517B at level 3 (96.3%); the whole file is 543B vs 563B. Decompression
  time is level-independent (50 full-file reads: 4.9 ms episode file vs
  6.0 ms fact file — the smaller file reads faster; the per-decode cost
  is noise). "Cold" is the episode type here; age-based coldness would
  need extra tracking.
- **fp16 sidecar (#33):** `.vec` embeddings are stored as fp16 by
  default, halving the sidecar. The sidecar version bumps v1 → v2 with
  a quantisation byte in the header; a v1 sidecar fails the version
  check and is rebuilt automatically through the existing stale-sidecar
  path. Conversion is hand-written f32↔f16 bit manipulation
  (round-to-nearest-even, inf/NaN handled) — the `half` crate is not in
  the dependency tree and this batch adds no crates. Measured on the
  9-query bench corpus (20 chunk vectors, dim 384): fp32 30812B →
  fp16 15452B (50.1%). Bench numbers are unchanged: vector hit@1 7/9,
  any-hit@5 9/9; hybrid hit@1 7/9, any-hit@5 8/9 — identical at fp32,
  fp16 and int8.
- **int8 sidecar (#34):** opt-in quantised embeddings, 4× smaller than
  fp32: per-vector scale (`max_abs / 127`) plus i8 values, one f32
  scale per vector, selected by the quantisation field in the v2 header
  (0 = fp32, 1 = fp16, 2 = int8) rather than a third version bump.
  `larp index --quant fp16|int8|fp32` (default fp16); auto-index uses
  the same default. A quantisation change alone re-encodes the kept
  f32 vectors without re-embedding. Measured on the bench corpus:
  int8 7852B (25.5% of fp32, 50.8% of fp16); over the CLI on two real
  records: fp16 1597B vs int8 837B. The 9-query bench does NOT regress
  at int8 — vector 7/9 hit@1, 9/9 any-hit@5; hybrid 7/9, 8/9, identical
  to fp32/fp16 — so int8 stays opt-in by design (fp16 is the default),
  not because it measured worse.
- **Don't store the question (#38):** `normalise_text` strips a leading
  question portion when the split is unambiguous, in the same append
  path as #35 so CLI and MCP both get it: an explicit `Q:` /
  `Question:` first line with the answer after an `A:` / `Answer:`
  marker or a blank line, or a first paragraph that is entirely a
  single question (ends with `?`, no `.` / `!` / other `?` before it)
  followed by the answer. A memory that IS only a question is stored
  as-is; ordinary text with a `?` mid-text is untouched.
- **zstd long mode (#39): NOT MET.** The `zstd` 0.14 crate does expose
  long-distance matching (`Compressor::set_parameter(EnableLongDistanceMatching)`),
  but measured in one-shot compression it loses everywhere: 2.7 MB
  log-like corpus 2255B vs 1970B plain (114.5%), 8 MB far-apart corpus
  102.8%, 16 MB far-apart corpus 105.8% — the window already spans the
  input, so long mode only adds overhead. Nothing is enabled; the
  measurement is pinned by a test so a future zstd change that flips it
  is noticed. Observation, not shipped: raising the window log to 27
  alone (no long mode) wins 95.9% on the 16 MB corpus — a possible
  follow-up for payloads over 8 MB, not implemented here.
- **Intern tags (#36): PARTIAL — needs format v4, deferred to the v2.0
  batch.** Tags are stored as strings in every record payload, so
  referencing them by id would change the payload. Design for v2.0: a
  header tag table plus a per-record tag-id list (see #85's tag bitmap
  for the same idea). Nothing changed; no format bump.
- **Delta encoding for corrections (#37): PARTIAL — deferred to the
  v2.0 batch.** Evaluated alternative: store a diff in the correction's
  text field with `larp.delta=<base-id>` in meta and reconstruct the
  full text in `read_file`, so every consumer still sees the full text.
  Rejected for this batch: it breaks the "text is the record" invariant
  the rest of the code relies on (dedup, search, stats and the ledger
  all read `record.text` directly), it needs a diff engine with no
  crate available, and a rewrite (compaction, `larp gc`) would silently
  expand deltas back to full copies unless it re-diffs — and if the
  base record were ever compacted away, the delta would become
  unreconstructable. The v2.0 format can carry the base id explicitly.
- **Compress the marker text (#40): PARTIAL — needs multi-record
  frames, deferred to the v2.0 batch.** Forget markers and merge
  tombstones compress to almost nothing only if they share a frame
  with real text; sharing a frame IS a format change, so nothing is
  shared here. Waste quantified on the fixture: 6 forget markers cost
  288B in their own frames vs 34B compressed together (54B of payload
  text) — an 8.5× overhead on marker bytes, small in absolute terms.

- **Session-start recall (#51):** `larp recall --session-start` and
  MCP `recall` with `session_start: true` restrict the recall to
  types preference + correction — episodes are for "what happened",
  not for "hello". An explicit `--type` / `types` wins over the
  default. Documented in the skill doc as the recall to call at
  session start.
- **Lazy session start (#52): DOCS-ONLY, by nature.** There is no code
  change: the server cannot know whether the first user message needs
  memory, so the decision lives with the calling agent. The skill doc
  now says it explicitly — do not recall at session start by default;
  recall only when the first user message touches past sessions, and
  then use the session-start mode from #51.
- **Minimal session-start budget (#53):** a session-start recall
  budgets 500 tokens (`SESSION_START_BUDGET`), not the query-adaptive
  budget, unless the caller passes an explicit `--max-tokens` /
  `max_tokens` or `--budget` (which wins). A plain recall is
  unaffected — the query-adaptive budget from #6 still applies.
- **Salience floor (#54):** records below salience 0.2 are hidden from
  every surface that shows memories — recall ranking, `list`, and the
  stats live counts all read `visible_records`, so the floor lives
  there (`SALIENCE_FLOOR`). `stats` gains a `below_salience_floor: N`
  line so the exclusion is visible, and `superseded_or_expired` no
  longer counts below-floor records. `get` by explicit id still
  returns a below-floor record (explicit fetch, same precedent as
  forget markers), with no superseded/expired marker — it is neither.
  Superseded records were verified already excluded from `list` and
  stats live counts (v1.5.0's `live_records`); no fix was needed there.
  Side effects, all consistent with "hidden everywhere": the floor
  also hides below-floor records from remember-time dedup, cluster
  finding, aged summarisation, session summarisation and preference
  extraction (they read `visible_records` too), and the QA cache now
  checks visibility, not just liveness, so a cached answer can never
  resurface a hidden record. Three existing tests that used salience
  0.1 as a *visible* low record were updated to the 0.2 floor (their
  intent is unchanged); a NaN-salience record on disk is now hidden
  from recall instead of scoring 0 and sorting last. `verify` and
  `export --live` still count by liveness, not visibility — they are
  integrity/dump paths, not memory surfaces.
- **Stats without the record dump (#57): AUDIT + test, no violation
  found.** Every counts-only path was audited — MCP `stats`, CLI
  `stats`, `tokens`, `dedup --dry-run`, `sleep`, `dedup --compact`,
  `compact` — and none prints record text: they return counts, ids
  and token estimates only. (`larp tokens` prints the top-5 recall
  *queries*, truncated to 40 characters — the caller's own query
  strings, not record text.) The audit is pinned by
  `counts_only_paths_never_print_record_text`, which seeds records
  with distinctive marker strings, calls each counts-only path, and
  asserts no marker appears. `list`, `get`, `dump` and `export` do
  print record text by design and are not counts-only paths.
- **Batch remember (#60):** new MCP tool `remember_batch` — one call
  for N records (`records`: array of the same fields `remember`
  takes). Each record goes through the same shared remember path as a
  single remember (normalisation, dedup, auto-merge, episode TTL,
  lead/TL;DR — the single `remember` arm was factored into a shared
  `do_remember` helper, behaviour unchanged), and the reply is one
  line per record (`stored #<id>` / `already stored as #<id>` /
  `merged #<old> into #<new>` / `error: <reason>` — a bad entry fails
  that entry, not the batch). CLI parity: `larp remember-batch
  <path.json>|-` reads a JSON array from a file (primary) or stdin
  (`-`), same per-record outcomes on stdout.
- **Caching & reuse, section G (#62–#70):** everything in this
  section is a DELTA on caches that already existed (#61's recall
  text cache, #19's ledger pinning, the in-memory record cache) —
  nothing already cached was rebuilt, and two items are
  verification-only (see below).
- **Cache the ranking, not just the records (#62):** a ranking cache
  keyed like the recall cache but WITHOUT the rendering flags
  (`full`, `truncate`, and `max_record_chars` unless
  `value_density` is on — the cap feeds value-density ranking, so
  it is part of the key then). A hit re-renders from the cached
  picked ids + scores + best chunks instead of re-running the
  ranking, recomputing each record's rank-scaled cap from the
  caller's cap. Same invalidation as #61 (cleared on
  remember/forget, file stat in the key); the pin set the ranking
  was computed with is part of the key, so a hot-pinned bundle
  ranking can never leak into a plain recall.
- **Query-vector cache (#63):** `VecCache` caches query embeddings
  by exact query string (cap 32, clear-when-full). Embeddings
  depend only on the query + model, so no invalidation on file
  writes is needed and none happens — a write clears the sidecar,
  not the embedder or this cache.
- **Precomputed session-start bundle (#64):** one cached recall for
  the STANDARD session-start query — the #51/#53 mode (types
  preference+correction, 500-token budget, summary rendering) with
  no explicit types/budget or any other flag — computed once per
  file state, keyed on query + file stat, served marked `(bundle)`,
  invalidated on write. A session-start recall with non-standard
  settings computes normally. The bundle applies the hot set (#65)
  as its pin set, which is what makes it more than a second copy
  of the #61 text cache — and it is deliberately NOT also stored
  in the #61 text cache, so a plain recall sharing its key cannot
  inherit the bundle's hot pinning.
- **Hot-record cache (#65):** the top 20 most-returned record ids
  from the ledger (#19's `top_returned_ids`, top 5, is the honest
  proxy for TRACE credit — larp has no TRACE credit), refreshed
  from the ledger whenever a session bundle is computed, used as
  the bundle's pin set (1.25x boost + the #19 early stop). Honest
  baseline, stated in code: the server already holds ALL records
  in memory after the first load, so "no file scan" was already
  true after load — the delta is the PINNED SET driving the
  bundle ordering, not a second copy of the records.
- **Index once, recall many (#66):** `build_index` was verified
  ALREADY incremental (only ids missing from the existing sidecar
  are embedded; a quantisation change re-encodes kept vectors
  without re-embedding) — the delta is surfacing the saving:
  `IndexReport` gains `reused`, and `larp index` now reports
  `indexed N new records (M new chunks), reused K records`
  (and `reused K` on the up-to-date line). Measured on the
  fixture: index 2, append 1, index again → 1 new / 2 reused,
  sidecar still holding all 3 vectors.
- **One sidecar across clients (#67): DONE-by-verification.** No
  code change: `sidecar_path` is purely a function of the file
  path, and `larp init --client claude|cursor|codex` writes the
  SAME absolute file path for every client — so three clients
  share one `.vec`, not three. Pinned by
  `init_clients_share_one_file_and_one_sidecar` (all three configs
  reference the identical path; the sidecar path is identical)
  and a note in the skill doc.
- **ETag for MCP recall (#68):** every MCP recall receipt now
  carries `, etag: <hex>` — a stable FNV-1a hash of the recall
  key (query + budget + filters + rendering flags + file stat).
  Pass it back as the `etag` argument and the server replies
  `unchanged (etag <hex>)` instead of the recall text (no record
  text at all); after a write, or for a different query, the
  etag changes and fresh results come back. Dry runs skip the
  etag short-circuit (a probe wants the text) but still carry
  the etag, so the caller can use it next time. CLI receipts are
  unchanged (no etag there).
- **Cache `stats` for 60s (#69):** MCP-server only (CLI `stats`
  is a one-shot process): the stats text is cached with a
  60-second TTL, keyed by file stat — a file change recomputes
  immediately, so staleness only applies when nothing changed.
  The cache takes an injectable TTL/clock, tested with 0s
  (always expired) and 60s TTLs.
- **Prefetch the next page (#70):** when a `list` page is served,
  the NEXT page is computed and stored too (keyed by file stat +
  limit + cursor), so the follow-up call is a hit, marked with a
  `(cached)` first line. The record cache already held all
  records in memory, so paging never re-read the file even
  before this — the prefetch is the delta: the next page's
  filtering/sorting/rendering is done, not just the load. The
  marker is a first line (not a suffix) so the page still ends
  with its `next cursor:` line.

- **Eviction, TTL & lifecycle, section H (#72–#80):** every
  eviction step archives first or backs up first — the LARP-10
  save-first rule applies to deletions. Forgetting via markers is
  audit-preserving (the record stays in the file); anything that
  actually removes bytes from the file saves those bytes to a
  backup/archive file first. `larp gc` is safe to run repeatedly
  (a second run reports 0 changes).
- **Salience decay for all types (#72):** the age-based decay
  multiplier extends from episodes-only to all types, with
  per-type half-lives — episodes 90 days (as before), facts and
  preferences 365 days, corrections NEVER (they are authoritative).
  The decay is ranking-time only, never a stored mutation. The
  #54 floor (0.2) now applies to the EFFECTIVE salience (stored
  salience after decay), so a decayed record can fall below the
  floor and leave recall — a fact at 0.5 is invisible after ~482
  days unrecalled, an episode at 0.5 after ~119 days. That is the
  intended surfacing. Age is counted in WHOLE days, so a record
  written today has decay exactly 1.0 until tomorrow and the floor
  is stable within the write day (a fresh record stored at exactly
  0.2 stays visible). 9-query bench unchanged (BM25 5/9, vector
  7/9, hybrid 7/9, hybrid any-hit@5 8/9 — bench records are fresh,
  so the decay is ~1.0 for all of them). One existing test fixture
  changed with it: the #43 test's 100-day-old fact at salience 0.2
  now decays to ~0.165 and would hide from `visible_records`, so
  it is stored at 0.3 instead (still low, still untouched by
  aged summarisation since it is not an episode).
- **Auto-forget below a salience floor (#73):** `larp
  forget-below [<floor>] [--dry-run]` (default floor 0.2, the #54
  visibility floor) finds live records whose effective salience is
  below the floor, saves their full data first to a
  `<file>.forgotten-<ts>.larp` backup — a valid readable `.larp`
  file holding exactly them, not a text dump — then forgets them
  with markers. `--dry-run` reports what would be forgotten
  without changing anything (and writes no backup).
- **File-level budget warning (#74):** library function
  `full_recall_cost` (sum of `est_tokens` over the records a full
  recall would return) and a warning line in `larp stats` (CLI +
  MCP `stats`) when the cost exceeds a threshold — `budget
  warning: full recall would cost N tokens (over X)`. Default
  threshold 10,000 tokens; override with `larp stats
  --budget-warn <tokens>` or the MCP `stats` `budget_warn`
  argument. The MCP stats cache is keyed on the threshold too, so
  a text cached with one threshold is never served for another.
  The cost is the same number stats already prints as
  `live_tokens_est`.
- **TRACE credit drives eviction (#75):** `larp
  evict-zero-credit [--recalls N] [--dry-run]` (default N = 50)
  summarises then forgets live non-correction records with zero
  ledger returns — but only after at least N recalls recorded
  SINCE the record was created (the per-record gate is what makes
  this honest: a fresh file with no history evicts nothing, and a
  summary a `gc` run just created has had zero recalls since its
  creation, so the next `gc` never evicts its own summaries).
  Corrections are never candidates: forgetting a correction
  revives the record it supersedes. The summary is an extractive
  1–2 sentence correction superseding the original (like #43),
  and the original is then forgotten with a marker on top, so the
  eviction sticks even if the summary is later forgotten.
- **Session-scoped episodes (#76):** `larp remember --session
  <id>` (CLI `remember` is now an alias for `append`) and the MCP
  `remember` `session` argument tag an episode with
  `larp.session=<id>`; facts, preferences and corrections are
  never session-scoped (passing `--session` / `session` with
  another type is an error). `larp promote <id>` removes the
  scoping by appending a correction carrying the episode's text,
  salience, TTL and tags — all metadata except `larp.session`,
  marked `larp.promoted_from=episode` — superseding the episode.
  `larp end-session [<id>]` (default: the `LARP_SESSION`
  environment variable, else an error) forgets every live
  unpromoted episode carrying that session tag; ending a session
  with no live episodes is a no-op with a clear message.
- **`larp gc` (#77):** one command that dedups, merges,
  summarises, expires and compacts, in a safe order: (1)
  dedup-apply merging (#23/#24), (2) aged summarisation (#43),
  (3) auto-forget below the floor (#73), (4) zero-credit
  summarise-and-forget (#75), (5) tombstone compaction (#30/#78),
  (6) `--keep` archiving (#79, only with `--keep`). It reports
  records merged, summarised, forgotten, tombstones compacted,
  records archived, live records kept, bytes before/after and
  tokens saved per recall, and is idempotent — a second run
  reports 0 changes. `--dry-run` reports the same numbers without
  changing anything (counts are computed on the pre-run file, so
  steps that overlap on the same record make them a prediction,
  not a promise). `larp gc` subsumes `larp sleep` (#48) for the
  summarisation steps; `sleep` stays as the lighter nightly entry
  point. Cache note, verified not fixed: `gc` is CLI-only, and
  every MCP cache is keyed on the file stat, so a `gc` run while
  the server is alive is a cache miss on the next call, not a
  stale hit — no cache change was needed.
- **Compaction drops tombstones (#78):** `larp gc`'s final step is
  #30's `compact_merge_tombstones`, wired in as step (5). The
  forget-marker distinction, verified in code and documented:
  merge tombstones (live merge pointers + their dead targets) are
  dropped by compaction, but FORGET MARKERS are kept — removing
  one would revive its target, since liveness depends on the
  marker superseding.
- **`larp gc --keep 500` (#79):** retain the N highest-value live
  records, archive the rest to a dated file
  `<file>.archive-<YYYY-MM-DD>.larp` (a valid readable `.larp`
  file holding them with their original ids, merging into today's
  archive when one already exists) and forget them in the main
  file via markers. VALUE is defined explicitly: ledger return
  count first (the honest "was this useful" measure), effective
  salience as the tiebreak, lowest id last for determinism. With
  an empty ledger the ranking falls back to effective salience
  alone.
- **Archive, don't delete (#80):** CLI `larp recall --archive`
  and MCP recall `archive: true` search the archive files
  (`<file>.archive-*.larp` next to the main file, all of them
  merged, deduped by id) INSTEAD of the main file, with the same
  summary rendering and budget. Default recall never touches
  archives. Archive recall is BM25-only (no sidecar for
  archives), carries no etag, uses no recall/ranking/bundle
  cache, and is not logged to the ledger. With no archive files
  present it returns "no memories found", not an error.
- **Measurement, budgets & policy, section J (#92, #93, #95,
  #96, #97, #98, #100):** the ledger (#91) is now the basis for
  cost accounting, budgeting and the savings counter — no new
  dependency, no format change.
- **Per-record cost accounting (#92):** `larp tokens` ends with a
  "most expensive records" section (top 10 by lifetime tokens).
  Lifetime cost is returns x the record's current
  `record_recall_tokens` (exact when the bundled tokenizer is
  available, else the chars/4 estimate) — an approximation, since
  the text may have changed since the recall and a recall budgets
  the shown (possibly capped/chunked) text, not the full text. A
  record the ledger returned but the file no longer holds keeps
  its returns and costs 0; a never-returned record costs 0.
- **Per-session recall budget in the MCP server (#93):** `larp
  mcp --session-budget <tokens>` or `LARP_SESSION_BUDGET` (flag
  wins); default is unlimited — a default limit would break
  existing sessions, so the budget is opt-in. The server tracks
  cumulative recall tokens spent in the session (fresh recalls
  only: cached repeats and dry runs cost 0 and don't count).
  Once the next recall would exceed the budget, the server
  refuses with the short error `session recall budget exceeded
  (used X / Y tokens)` and returns no records; the refused
  recall is not logged and not cached. A cached repeat still
  returns the cached text after the budget is hit, and dry runs
  still work. Ranking-cache re-renders are real returns, so they
  ARE charged (and refused when they would exceed the budget);
  question-answering-cache hits cost 0 tokens, and archive
  recalls are an administrative path outside the budget.
- **A/B the caps (#95):** `larp bench-recall` runs the standard
  9-query recall set (the same corpus and gold records as
  `examples/semantic_bench.rs`, now shared from the library) at
  `max_record_chars` uncapped / 50 / 120 / 500 on a fixed
  500-token budget, and prints tokens used, hit@1, any-hit@5 and
  tokens-per-correct-answer per cap, then recommends the cheapest
  cap whose hit@1 is within 1 of the best hit@1. Accuracy is
  reported ALONGSIDE tokens on every row: a cap that saves
  tokens by losing answers is visible as a hit@1 drop, not a
  win, and is never recommended. Measured on the bench corpus
  (exact tokenizer): uncapped 1258 tokens, hit@1 5/9; cap 50 209
  tokens, hit@1 5/9 — 41.8 tokens per correct answer vs 251.6
  uncapped, same accuracy. The header says which estimator the
  tally used (exact counts vs chars/4 estimates), since the
  number depends on it.
- **CI gate on token spend (#96):** `examples/token_bench.rs`
  prints the standard set's cost at fixed settings (BM25,
  500-token budget, uncapped) as `recall_set_tokens: N`, and
  `.github/scripts/check-tokens.py` fails when it exceeds the
  baseline in `docs/token-baseline.txt` + 10% headroom — the same
  shape as the bench gate for size/speed, wired as a step in the
  benchmarks workflow. Measured 2026-12-07: 1522 tokens in the
  CI environment (no embedding model, chars/4 tally), 1258 with
  the exact tokenizer; the baseline is the 1522 and the gate
  allows up to 1674. The script was verified to fail on an
  inflated fixture (2000 tokens) and to pass exactly at the
  limit (1674).
- **Waste report (#97):** `larp waste` lists the top 20 records
  by waste, where waste is defined explicitly as
  `cost_per_recall / (1 + returns)` — a long record nobody
  recalls scores its full cost, a record recalled 100 times
  scores ~1% of it. The suggested formula, `lifetime_tokens /
  (1 + returns)`, was deliberately NOT used: lifetime is returns
  x cost, so a never-returned record has lifetime 0 and would
  score 0 — exactly the records that should be forgotten first
  would vanish from the list. Each line carries id, lifetime
  tokens, returns, cost per recall and a suggested action:
  `forget` when salience < 0.3, `summarise` when the record
  costs > 120 tokens per recall, else `review`. Records the file
  no longer holds are excluded (nothing to summarise or forget).
- **Budget config file (#98):** `.larp.toml` next to the memory
  file maps client names to budgets:
  ```toml
  [budgets]
  claude-code = 2000
  cron = 500
  default = 1000
  ```
  The client is the MCP `initialize` message's
  `clientInfo.name` (captured and stored by the server) or
  `larp recall --client <name>` / `LARP_CLIENT` on the CLI. The
  config budget applies as the DEFAULT max_tokens when the caller
  passes no explicit budget (explicit `max_tokens` / `--budget`
  wins); an unknown client falls back to the `default` key, then
  to the adaptive default (#6); a missing file changes nothing.
  A session-start recall keeps its fixed 500-token budget (the
  bundle is keyed on it). The parser is a minimal hand parser
  for the `[budgets]` table only (no new crates): `#` comments,
  other sections and malformed lines are ignored, so a bad
  config never breaks a recall.
- **The 100M counter (#100):** `larp tokens --saved` reports
  cumulative estimated savings vs the v1.4 baseline (naive full
  recall), with progress toward 100M. The baseline is defined
  precisely: for each ledger entry, the full uncapped text of
  every record that recall returned, counted with
  `record_recall_tokens` (the same estimator the actuals use),
  recomputed from the records' CURRENT texts. Saving per recall
  is baseline minus actual, floored at 0; a recall whose
  returned records have since been deleted contributes nothing.
  It is an ESTIMATE, not an audit — record texts may have
  changed since the recall — and if a saving can't be shown in
  the ledger, it doesn't count.

---

## [1.5.0] — 2026-12-07

### Added
- **Recall by type:** `recall`/`search --type <t>` (repeatable) and the MCP
  `recall` argument `types` restrict results to record types, e.g. all
  preferences and corrections whatever else ranks higher.
- **Cap long memories in recall:** `recall --max-record-chars <n>` and the
  MCP argument `max_record_chars` show at most n characters of each record,
  with a marker (`… [+N chars; full text: larp get <id>]`), and budget
  tokens for the shown length. One long note no longer fills the whole
  budget and pushes every other memory out.
- **`larp get <id>...`** and the MCP tool **`get(ids)`**: whole records by
  id, marked when superseded or expired.
- **`larp forget <id>`** on the CLI (it was MCP only).
- Library: `Filter`, `RecallOptions`, `recall_with`, `search_filtered`,
  `hybrid_search_filtered`, `visible_records`, `forget_marker`,
  `display_text`, `Record::is_forget_marker`, `Record::est_tokens_capped`.

### Changed
- **Forget markers are hidden.** `forget` used to append a correction with
  salience 1.0 and the text "forgotten via mcp", which then ranked first in
  every empty-query recall (for example a session-start recall) and counted
  as a live correction. Markers now carry `larp.kind=forget` and salience
  0, and search, recall, list, duplicate checks and the live counts in
  `stats` skip them (old "forgotten via mcp" markers included). `stats`
  reports them on a new `forget_markers` line. Liveness is unchanged:
  forgetting a marker still revives the record.

### Fixed
- **LARP-10:** an append after mid-file damage truncated every later valid
  record with no copy. The cut bytes are now saved to `<file>.torn-<ts>`
  first (also when migrating a damaged v1/v2 file).
- **LARP-05:** the 16 MiB cap was per record, so a small hostile file could
  decompress to tens of GB. A file's records may now decompress to 256 MiB
  in total; beyond that the read fails with an error.
- **serde_json 1.0.157** (from 1.0.154): RUSTSEC-2026-0649 (RawValue from
  a map skipped validation) and RUSTSEC-2026-0650 (stack overflow parsing
  untrusted input, reachable through the MCP server's request parsing).

---

## [1.4.0] — 2026-11-24

### Added
- **Semantic recall:** local embeddings mixed with BM25. `larp index`
  builds a `<file>.vec` sidecar (Xenova all-MiniLM-L6-v2, ~90 MB,
  downloaded once to the model cache on first use, BM25 fallback when
  offline); `larp search --semantic` / `larp recall --semantic` fuse
  BM25 + vector legs with weighted RRF (0.50/0.35/0.15, k=60), and the
  MCP `recall` tool takes an optional `semantic` flag. The paraphrase
  gap the relevance tests documented is closed: a paraphrase with no
  shared words ("unpaid bill" for an unpaid-invoice record) is now
  found by the vector leg and by hybrid recall. Fixed-set benchmark
  (16 records, 9 queries): BM25 hit@1 5/9, vector 7/9, hybrid 7/9 —
  see `docs/BENCHMARKS.md` ("Semantic recall (fixed set)") for the
  honest reading; the fixed paper weights do not win everywhere.
- **Model cache note:** embeddings live in `$LARP_MODEL_DIR`, or
  `$XDG_CACHE_HOME/larp/models`, or `~/.cache/larp/models`; see
  `docs/VECTORS.md` for the sidecar format, staleness rules, and
  chunking.
- **Shell completions** for the new `index` command and `--semantic`
  flag in bash, zsh, and fish.

### Fixed
- **Xenova tokenizer quirk found by the parity test:** the shipped
  `tokenizer.json` enables padding/truncation to 128 tokens, so every
  sentence embedded alike (unrelated cosine 0.72); padding and
  truncation are now cleared at load (unrelated cosine 0.03).
- **Concurrent model downloads no longer race.** Parallel `larp`
  invocations on a cold model cache shared one `model.onnx.tmp` temp
  file; one process renamed it away while another was still writing,
  and the loser failed with "No such file or directory". Downloads
  now use a per-process temp name.
- **Windows release build links ONNX Runtime dynamically.** The ort
  prebuilt static library is built with /MD while tokenizers' esaxx
  is forced /MT by its own build script, so no single CRT links the
  static build (LNK2005/LNK4098 one way, LNK2038 the other).
  Windows CI jobs now fetch Microsoft's official ONNX Runtime 1.31.0
  (NuGet) and link dynamically; the Windows release ships
  `onnxruntime.dll` + `onnxruntime_providers_shared.dll` next to
  `larp.exe`, and `install.ps1` verifies and installs them too.
  The Windows test job also copies the 1.31.0 DLLs next to the test
  binaries, since the runner image ships an older `onnxruntime.dll`
  (1.17.1, API 17 only) that would otherwise win the DLL search and
  fail `ort::init()` with "requested API version [31]". When that
  still was not enough on the beta toolchain, Windows builds switched
  to ort's `load-dynamic` feature: ort dlopens the exact 1.31.0 file
  via `ORT_DYLIB_PATH` instead of relying on the search order at all.
- **rustdoc:** the `escape_display` doc comment contained `[type]`,
  which rustdoc read as an unresolved intra-doc link; it is now
  inline code.
- Removed the unused `ndarray` dependency.

---

## [1.3.1] — 2026-11-14

### Security
- **Oversized records are refused at write time.** A record over the
  16 MiB per-record limit used to be written, then treated as a torn
  tail by the reader: it and every later record became unreachable,
  and `compact` / `repair` deleted them.
- **Recalled text cannot forge output.** MCP `recall` / `list`, CLI
  `list` / `search` / `recall` and `dump` escape newlines, control and
  bidi characters, so a stored memory can no longer inject extra
  "record" lines or terminal escape sequences. The tool descriptions
  now say memory text is untrusted data, not instructions.
- **No overflow on extreme ttl / timestamps.** `ttl_secs = i64::MAX`
  crashed debug builds on every later call and silently expired the
  memory in release builds.
- **No id reuse after imports.** Appends continue after the highest id;
  importing out-of-order ids no longer leads to duplicate ids.
- **Verified installs.** Releases publish `SHA256SUMS` and GitHub
  build-provenance attestations; `install.sh` / `install.ps1` refuse
  to install a binary that does not match. Releases made before this
  change have no `SHA256SUMS`, so the installers need a new release.
  `install.ps1` matches PATH entries exactly and honours
  `LARP_NO_MODIFY_PATH=1`.
- **CI hardening.** Read-only tokens by default (write access only for
  the release publish job), no persisted checkout credentials, all
  actions pinned to commit SHAs, `cargo install --locked`.
- **Safer atomic rewrites.** The temp file is created exclusively, so a
  link planted at its predictable name is never written through; new
  memory files are `0600` on Unix and rewrites keep the original mode.
- **`repair` keeps a copy.** The bytes it removes are saved to
  `<file>.torn-<unix_ts>` before truncating.

### Fixed
- MCP `list` returns the newest memories first, as documented.
- Unknown types and unparsable numeric arguments are errors instead of
  silent defaults (CLI `append`, `recall`, `import-md`; MCP `remember`).
- `.gitattributes` keeps `*.sh` files LF on Windows checkouts.

---

---

## [1.3.0] — 2026-11-12

### Added
- **`larp init`:** creates the memory file and wires up the agent in
  one step — `--client claude` writes or merges `.mcp.json`,
  `--client cursor` writes or merges `.cursor/mcp.json`, `--client
  codex` prints the TOML snippet. Existing configs are never clobbered:
  an unparseable config is left alone and the entry is printed to paste
  manually.
- **`larp verify` / `larp repair`:** verify CRC-checks every frame and
  reports a torn tail (nonzero exit, so scripts can gate on it); repair
  truncates the tail back to the last valid frame under the advisory
  lock. Healthy files are untouched by either command.
- **`larp import-md <file.md>`:** imports Markdown memory files —
  `CLAUDE.md`, `.cursorrules`, plain notes — one record per blank-line
  block, tagged with the heading it sat under; fenced code blocks are
  skipped and near-duplicates are not stored twice.
- **Shell completions** for the new commands in bash, zsh, and fish.

### Fixed
- **README corrections:** the MCP section now lists all five tools
  (`remember`, `recall`, `forget`, `list`, `stats`), the crates.io badge
  is replaced by a GitHub release badge, and the quickstart covers
  tags/meta, dedup, and the new commands.

---

## [1.2.0] — 2026-10-28

### Added
- **Benchmark regression gate:** the Benchmarks workflow now fails on
  regressions vs `docs/benchmark-baseline.txt` (sizes/tokens +10%,
  percentage points +2.0, latencies 3x, recall count must not drop),
  checked by `.github/scripts/check-bench.py`.
- **Shell completions** for bash, zsh, and fish in `completions/`.
- **Format v3: tags and metadata.** Records carry project/namespace
  tags (`--tag`, repeatable) and extensible key/value metadata
  (`--meta k=v`); `search` and `recall` accept a `--tag` filter, and
  the MCP `remember`/`recall` tools take `tags`/`meta`/`tag`.
- **MCP `list` and `stats` tools.** Recall lines now carry score,
  salience, and timestamp so callers can judge staleness.
- **Near-duplicate detection on store.** CLI append and MCP remember
  refuse near-duplicates of live records of the same type (identical
  normalized text, or word-set Jaccard >= 0.9) and report the existing
  id (`already stored as #N`) instead of storing twice.
- **Relevance tests** with curated queries and known right answers
  (including a deliberately ignored test documenting the semantic
  paraphrase gap).

### Fixed
- **Crash-damaged tails no longer eat later appends.** Appends truncate
  back to the last good frame before writing, so a record appended
  after a crash is reachable and ids never repeat (was: silently lost,
  same id twice).
- **NaN/infinite salience rejected on write** (CLI, MCP, library); a
  NaN record already on disk scores 0 instead of crashing recall's
  sort (was: empty-query recall panicked, and over MCP it took the
  server down every call).
- **Whole-file rewrites are atomic.** Compact, import, and migration
  write a temp file, fsync it, then rename it over the original (was:
  in-place overwrite — a crash mid-write lost everything).
- **Two writers are safe.** Mutations take an advisory exclusive lock
  on `<file>.lock` (new `fs2` dependency), so concurrent appends
  serialize instead of interleaving or losing records.
- **Appends are durable.** Appends fsync before returning (was: flush
  only, so "appended" did not mean on disk).
- **MCP corrections actually correct.** `remember` now accepts
  `supersedes` (was: offered `type: correction` with no way to name
  the target, so the old fact stayed live).
- **Forgetting a correction revives its target.** Liveness follows
  parity along supersession chains (was: a forgotten correction left
  its target dead forever).
- **MCP protocol version** is now the version the server implements
  (`2024-11-05`), not an echo of the client's version.

### Changed
- **Format v3** (readers still accept v1/v2; writers emit v3; appending
  to v1/v2 migrates): variable-length frame and record headers, record
  id moved into the frame, payload stored raw when compression would
  not shrink it. File size at 10k records: **76.8% of Markdown** (was
  91.0%), **72.7% of JSONL** (was 86.2%). Old binaries cannot read v3.
- **Recall ranking is BM25** (k1 = 1.2, b = 0.75) over whole-word
  matches — "rust" no longer matches "trust" — times salience, with
  recency decay on episodes only. Facts and preferences no longer fade
  against weak recent matches. Search at 10k records: 5.85 ms (was
  0.90 ms for a substring scan); the baseline was regenerated for
  this intentional change.
- **Appends are 16x faster** at 10k records (4 ms, was 65 ms): v3
  appends scan frame headers only, no decompression. The MCP server
  additionally caches records between calls.
- **Benchmarks refreshed** to a current run; the static shared
  dictionary idea was measured and rejected (see BENCHMARKS.md).

### Removed
- **All emojis** from README headings, the banner, and the benchmark
  chart (13 removed, verified zero remain).

---

## [1.1.0] — 2026-10-27
> **"From standalone CLI to native agent standard."**

### Added
- **Agent Skill:** Official [`skills/larp-memory/SKILL.md`](skills/larp-memory/SKILL.md) compatible with the Agent Skills standard (Claude Code, Antigravity, Cursor, Codex).
- **Memory Inspection:** New `larp stats` command displaying total/live/superseded counts, live record breakdown by type, estimated token footprint, and timestamp spans.
- **MCP Ecosystem Hub:** Ready-to-use client configurations for Claude Code, Cursor, VS Code, Codex, and OpenCode in `docs/MCP_CLIENTS.md`.
- **Reference MCP Client:** Dependency-free Python MCP client demonstration in `examples/larp_mcp_client.py`.
- **One-Liner Installers:** Automated `install.sh` (Linux/macOS) and `install.ps1` (Windows PowerShell) fetching prebuilt release binaries.
- **Documentation Hub & FAQ:** Added docs index and FAQ addressing vector DB differences, offline usage, and Windows tips.

### Changed
- Package renamed from `larp` to `larp-memory` on crates.io to avoid registry collisions (binary name remains `larp`).

---

## [1.0.0] — 2026-10-27
> **"First stable format freeze with CRC-checked zstd frames and stdio MCP."**

### Added
- **Format v2 Stabilization:** Header magic `LARP` + format version 2 frozen.
- **Compression & Safety:** Per-record zstd payload compression (level 3) with a strict 16 MiB per-record decompression limit (zip-bomb guard).
- **Deterministic Fuzz Testing:** Added `tests/fuzz_lite.rs` testing reader behavior against 500+ random byte mutations and pathological inputs (zero panics guarantee).
- **Crash Recovery:** Readers gracefully handle torn-tail appends and corrupt records.
- **CI / CD Matrix:** Multi-platform testing across Ubuntu, macOS, and Windows.

---

## [0.3.0] — 2026-10-26
> **"JSONL interoperability and first stdio MCP server."**

### Added
- **Lossless Interchange:** `larp import` and `larp export` with collision-safe ID remapping.
- **MCP Server:** Native stdio JSON-RPC 2.0 server (`larp mcp`) exposing `remember`, `recall`, and `forget`.
- **CLI Flags:** Global `--file <path>` flag and `--version` support.

---

## [0.2.0] — 2026-10-25
> **"Zstandard compression upgrade."**

### Added
- Implemented format v2 zstd compression.
- Automatic v1-to-v2 migration on subsequent appends.
- 10,000-record benchmark suite in `examples/bench.rs`.

---

## [0.1.0] — 2026-10-24
> **"Initial prototype of single-file agent memory."**

### Added
- Core binary file format: header, CRC32 checks, append-only records, and superseded status flags.
- Recency-decayed token-budgeted recall ranking (`keyword_match * salience * 0.5^(age_days/90)`).
- Basic CLI: `append`, `list`, `dump`, `search`, `recall`, `compact`.

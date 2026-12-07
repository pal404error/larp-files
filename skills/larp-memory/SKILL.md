---
name: larp-memory
description: Give the agent durable memory in a single .larp file — remember facts, preferences, and episodes across sessions, and recall only the memories that fit a token budget instead of re-reading a whole file. Use when starting a session that should remember earlier work, when the user says "remember this", or when a task needs context from past sessions. Works with any MCP client; no server, no database, no API key.
---

# larp-memory skill

## When to use this

- Lazy session start: do NOT recall at session start by default.
  Recall only when the first user message touches past sessions —
  and then use the session-start recall (`session_start: true`,
  preferences + corrections only, 500-token budget), not a full
  recall. Episodes are for "what happened", not for "hello".
- When the user states a durable fact or preference ("remember this",
  "I prefer..."), store it with `remember`.
- When a fact changes, supersede it — never silently rewrite history.

## Setup

Installing software changes the user's machine: ask the user before running
an installer. Install the binary (or build from source with
`cargo build --release`); the installer verifies the release checksum and
refuses mismatches:

```bash
curl -fsSL https://raw.githubusercontent.com/pal404error/larp-files/main/install.sh | sh
```

Point your MCP client at it (see `docs/MCP_CLIENTS.md` for Claude Code,
Cursor, VS Code, Codex, and opencode configs). The server command is
`larp`, with args `["mcp", "--file", "<path-to-memory.larp>"]`.

## Tools (via MCP)

- `remember` — store a memory. Arguments: `text` (required), `type`
  (`fact` | `preference` | `episode` | `correction`, default `fact`),
  `salience` (0–1, default 0.5), `ttl_secs` (0 = never expires),
  `supersedes` (id this correction replaces — only corrections
  supersede), `tags` (project/namespace tags), `meta` (extensible
  key/value metadata), `tldr` (one-line summary stored verbatim and
  shown by recall instead of the auto-computed TL;DR/lead). A
  near-duplicate of a live record is not stored twice; the existing id is returned instead. A near-duplicate scoring
  0.95–1.0 (word-set Jaccard, any type — a fact and an episode saying
  the same thing are duplicates) is merged instead: a correction record
  supersedes the old one, its text is the sentence union of the old and
  new text, and the reply is `merged #<old> into #<new>`. Exact
  duplicates still return the existing id. Text is normalised on
  write (trimmed, blank-line runs collapsed, trailing `...`/`!!!`
  collapsed to one mark); a leading question portion is also stripped
  when the split is unambiguous (`Q:`/`Question:` + `A:`/`Answer:`, or
  a first paragraph that is entirely one question followed by the
  answer — the question is already in the conversation, so only the
  answer is stored). Episodes expire after 30 days unless
  `ttl_secs` is given; facts, preferences and corrections live forever
  by default. A non-episode record over 500 characters gets a TL;DR
  (its first sentence, cut to 120 characters); an episode over 500
  characters gets a 2-sentence lead instead — recall shows the lead /
  TL;DR and `get` returns the full text. An episode over 2000
  characters earns a warning on the server's stderr (the record is
  still stored). Returns the id only (`stored #<id>`), never the text.
- `remember_batch` — store several memories in one call instead of
  one call per memory. Arguments: `records` (array of the same fields
  `remember` takes — `text`, `type`, `salience`, `ttl_secs`,
  `supersedes`, `tags`, `meta`, `tldr`). Each record goes through the
  same shared write path as a single `remember`; the reply is one line
  per record (`stored #<id>`, `already stored as #<id>`, `merged
  #<old> into #<new>`, or `error: <reason>` for a bad entry — a bad
  entry fails that entry, not the batch).
- `recall` — retrieve memories. Arguments: `query`, `max_tokens`
  (default: adapts to the query — ≤3 words 500, 4–10 words 1000, >10
  words 2000), `budget` (`small` 500 / `medium` 2000 / `large` 5000;
  cannot be combined with `max_tokens`), `tag` (restrict to one
  project/namespace), `types` (e.g. `["preference", "correction"]`),
  `max_record_chars` (cut long memories; read the rest with `get`),
  `truncate` (`head`, the default, or `head-tail`, which keeps the
  first half of the cap and the last half), `full` (return whole records
  instead of one-line summaries; default false), `semantic`
  (optional boolean, default false), `dry_run` (show what would be
  returned and its token cost without logging the spend; default
  false), `value_density` (rank by score per token instead of raw
  score; default false), `score_floor` (stop filling before the first
  memory below this raw score, even with budget left; default none),  `prune` (drop a picked tail memory whose query terms are all covered
  by higher picked memories; default false), `exclude_types` (never return memories of these types, e.g. `["episode"]` for a fact lookup; default none), `exclude_tags` (never return memories carrying any of these tags; default none), `recency_boost` (rank recent memories higher: each non-episode memory's score is multiplied by `1.0 + 0.5 * exp(-age_days / 30)`; default false — episodes are skipped, their recency already lives in the episode decay), `mmr` (re-order picked memories by maximal marginal relevance, so near-duplicates stop sitting next to each other; default false) with `mmr_lambda` (0–1, default 0.65: 1.0 is pure relevance, 0.0 is pure diversity), `chunk` (return only the best at-most-256-token chunk of a long memory, marked `[chunk i/n]`, instead of the whole memory; default false — `get` still returns the whole memory), `pin_top` (boost the 5 most-returned memories from the token ledger by 1.25x and stop the fill early once they cover every query term; default false, no-op with an empty ledger), `two_pass` (with `semantic: true`, run cheap BM25 first and load the embedding model only when BM25 finds nothing; default false), `qa_cache` (opt-in question-answering cache: when the exact same query was recalled before and the file has not changed since, return the records that recall returned — their current summaries, marked `(from earlier recall)` — instead of re-ranking; default false, falls through to normal ranking when there is no usable cached answer), `session_start` (session-start recall: preferences + corrections only, on a 500-token budget; default false — an explicit `types` or `max_tokens`/`budget` wins over both defaults; this is the recall to call at session start, see "When to use this"). A cap is rank- and
  type-scaled: the top memory gets the full cap, the second half, the
  third a third, and facts/preferences/corrections get half the room
  episodes get. Ranking is BM25 whole-word match x salience x episode-only recency
  decay x per-type salience (corrections 1.5x, facts 1.25x, preferences 1.1x, episodes 1.0x — at equal match strength a correction outranks a fact outranks a preference outranks an episode), fused with vector similarity when semantic. Short queries pick fewer memories by default: 1–2 words at most 3, 3–6 words at most 5, longer queries are capped by the token budget alone. By default each line is a one-line summary with the record id
  — call `get` with the ids you actually need instead of paying for
  whole records up front. A record cut short shows `… [+N…]`; the
  record line carries its `#<id>`, so `get <id>` reads the rest. Every
  recall ends with a receipt (`tokens used: X / Y, Z records, etag: <hex>`).
  Pass the etag back as `etag` and, when nothing changed since that
  recall, the server replies `unchanged (etag …)` instead of the recall
  text — zero tokens for a repeat that would have returned the same
  memories. A repeated identical recall in the same session returns the cached text,
  marked `(cached)`; the same recall with a different rendering
  (`full` on/off, a different cap) reuses the cached ranking instead
  of re-ranking. A standard session-start recall (no explicit types,
  budget, or other flags) is served from one cached bundle, marked
  `(bundle)` — computed once per file state, hot-pinned to the 20
  most-returned memories, recomputed on any write.
  With `semantic: true`, recall fuses BM25 with the local vector index, so
  it finds paraphrases with no shared words ("unpaid bill" for an
  unpaid-invoice record). Use it when plain recall comes back empty or the
  recall for exact keywords (cheaper, no model). The index is built by
  `larp index` (or auto-built on first semantic recall); rebuild it
  after a bulk import. Claude, Cursor and Codex all point at the same
  file (`larp init --client <each>` writes the same path for every
  client), so they share one `.vec` sidecar, not one per client. Returns the best memories that fit the budget,
  ranked as above, each line carrying
  score, salience, and timestamp so you can judge staleness. Falls back
  to BM25 with a note when the model or index is unavailable.

  Route by intent — the `types` filter is what keeps the wrong kind of
  memory out of the budget:

  | question | route |
  |---|---|
  | "what does the user like" | `types=[preference]` |
  | "what happened" | `types=[episode]` |
  | "what is true / what was decided" | `types=[fact]` |
  | "what changed / what was corrected" | `types=[correction]` |

  Examples: "what does the user like" → `recall` with `query: "likes", types: ["preference"]`; "what happened at the meeting" → `types: ["episode"]`; "what did we decide about pricing" → `types: ["fact"]`; "what changed in the invoice" → `types: ["correction"]`. When the intent is unclear, leave `types` unset (all types) rather than guessing.
- `forget` — supersede a memory by id. The old record stays in the file
  for audit; it just stops being live. Forgetting a correction revives
  the record it replaced. The marker it writes is hidden from recall.
  Returns one line (`superseded #<id>`), never the forgotten record.
- `get` — whole memories by id (`ids`), e.g. one that recall cut short.
- Keep each memory short (a few sentences). Put long plans in a file
  and remember the path; long memories crowd out everything else.
- `list` — list live memories, newest first, 20 at a time (`limit`,
  default 20; `cursor`, the id to continue after). The last line is
  `next cursor: <id>` or `next cursor: end`. The next page is
  prefetched when a page is served, so the follow-up call returns it
  with a `(cached)` first line.
- `stats` — counts, size, live vs superseded, token estimate. The MCP
  `stats` reply is cached for 60s; a file change recomputes it
  immediately, so a minute of staleness only applies when nothing
  changed.
  Records below salience 0.2 are hidden from recall, `list` and the
  live counts (`below_salience_floor: N` says how many); `get` by id
  still returns one.
- Every recall is logged to `<file>.ledger` (timestamp, query, budget,
  tokens used, record count, types, and the ids of the records returned — the ids are what `--pin-top` / `pin_top` reads back); dry runs and cached repeats are
  not logged. See the spend with `larp tokens` on the CLI.

## CLI equivalents

```bash
larp init --client claude   # create the file and write the MCP config
larp append --type fact --salience 0.9 "the user prefers rust"
larp append --type fact --tldr "custom one-liner" "long fact text…"   # explicit TL;DR, shown by recall instead of the auto one
larp recall --max-tokens 2000 rust
larp recall --session-start rust   # session start: preferences + corrections only, 500-token budget (explicit --type / --max-tokens wins)
larp remember-batch memories.json   # one JSON array of records from a file (or - for stdin); one outcome line per record
larp recall --full rust   # whole records; default is one-line summaries (TL;DR / episode lead / first line)
larp recall --qa-cache rust   # opt-in: reuse the earlier recall of this exact query while the file is unchanged, marked `(from earlier recall)`
larp summarise-session --tag sprint   # roll a session's episodes into one summary record (also `--since <unix-ts>`)
larp summarise-aged   # replace old (90d+) low-salience episodes with their first 1–2 sentences
larp extract-preferences   # mine preference sentences out of episodes into short preference records (also `--tag <t>`)
larp sleep   # nightly maintenance: aged summarisation + dedup-apply merge; safe to run repeatedly (second run is a no-op)
larp import-md --sentence-facts NOTES.md   # long blocks (>500 chars) become one fact per sentence
larp recall --budget small rust   # preset: small 500, medium 2000, large 5000
larp recall --dry-run --max-tokens 2000 rust   # same output, labelled, not logged
larp recall --max-record-chars 120 --truncate head-tail rust   # keep opening + ending
larp recall --value-density rust   # rank by score per token (opt-in; loses hit@1 on the bench)
larp recall --score-floor 0.1 rust   # stop before the first memory below 0.1
larp recall --prune rust   # drop a tail memory fully covered by higher ones
larp recall --type preference rust   # route by intent: only preferences
larp recall --exclude-type episode rust   # never return episodes
larp recall --recency-boost rust   # rank recent memories higher (opt-in)
larp recall --mmr rust   # re-order picks so near-duplicates don't sit together (opt-in; --mmr-lambda 0.65)
larp recall --chunk rust   # best ≤256-token chunk of a long memory, marked [chunk i/n] (opt-in)
larp recall --pin-top rust   # boost the 5 most-returned memories from the ledger (opt-in)
larp recall --semantic --two-pass rust   # BM25 first; semantic leg only on a miss (opt-in)
larp list --limit 20        # newest first; `next cursor: <id>` pages on
larp tokens                 # recall spend, last 7 days by day/type/query
larp index                   # build the vector index for semantic recall; reports new vs reused vectors, e.g. `indexed 1 new records (1 new chunks), reused 2 records` — re-indexing embeds only records missing from the sidecar, never the whole file again
larp index --quant int8      # same, with int8 vectors (4x smaller sidecar; fp16 is the default, fp32 is exact)
larp dict                    # train a shared zstd dictionary from this file's own records (<file>.dict); new records compress with it
larp recall --semantic --max-tokens 2000 unpaid bill   # finds paraphrases
larp stats        # counts, size, live vs superseded, token estimate
larp compact      # drop expired/superseded records
larp dedup        # dry run: duplicate clusters + vector duplicates + tokens they would save per recall (read-only)
larp dedup --apply    # merge the clusters: 2-record clusters keep the canonical + a hidden pointer; 3+ get one distilled sentence
larp dedup --compact  # drop merge pointers + their dead targets, saving the removed records to <file>.compacted-<ts> first
larp verify       # CRC-check every frame (nonzero exit if torn)
larp repair       # truncate a torn tail back to the last valid frame
larp import-md CLAUDE.md   # one record per block, tagged by heading; re-importing adds nothing (near-duplicates skipped, across files too)
```

## Rules

- Recall before assuming: if a question touches past sessions, call
  `recall` first.
- Prefer high salience (0.8+) for facts that change future decisions;
  keep routine notes at 0.5 or below. Never store below 0.2: a record
  under the salience floor is hidden from recall, `list` and the stats
  live counts (only `get` by id still returns it).
- Never store secrets, tokens, or credentials as memories.

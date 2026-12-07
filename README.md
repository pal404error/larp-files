<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner.svg">
    <img src="assets/banner.svg" alt=".larp banner" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/pal404error/larp-files/actions/workflows/tests.yml"><img src="https://github.com/pal404error/larp-files/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/pal404error/larp-files/actions/workflows/benchmarks.yml"><img src="https://github.com/pal404error/larp-files/actions/workflows/benchmarks.yml/badge.svg" alt="Benchmarks"></a>
  <a href="https://github.com/pal404error/larp-files/releases"><img src="https://img.shields.io/github/v/release/pal404error/larp-files" alt="latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/MCP-compatible-purple.svg" alt="Model Context Protocol">
  <img src="https://img.shields.io/badge/local--first-zero--daemon-brightgreen.svg" alt="Local First">
</p>

<p align="center">
  <strong>Single-file memory format for AI agents.</strong><br>
  Small on disk, cheap to recall, searchable, versioned, and crash-safe.
</p>

---

## The Problem

Agents today store long-term memory in one of two extremes:
1. **Flat Markdown / JSON files:** The agent re-reads the entire file at the start of every session. As history grows, token consumption and API costs skyrocket.
2. **Vector Databases:** Require background daemon processes, Docker containers, external embedding models, and ongoing operational maintenance.

## The Solution: `.larp`

`.larp` is the local-first file format in between. One portable file with:
- **Append-only CRC-checked blocks** with zstd compression (v4: 4 KiB blocks, manifest, in-file embeddings).
- **Audit preservation:** Corrections supersede older entries without rewriting history.
- **Budgeted Recall:** Returns the highest-scoring memories that fit strictly inside your token budget, saving up to **99.3% in token overhead**.
- **Native MCP Server:** Plug directly into Claude Code, Cursor, VS Code Copilot, or Codex via stdio.

---

## 60-Second Install

```bash
# Linux / macOS (installs the latest release binary)
curl -fsSL https://raw.githubusercontent.com/pal404error/larp-files/main/install.sh | sh

# Windows (PowerShell)
irm https://raw.githubusercontent.com/pal404error/larp-files/main/install.ps1 | iex

# Or install from source with Cargo
cargo install --path .
```

Both installers refuse to install unless the binary matches the `SHA256SUMS`
file published with the release. Releases also carry GitHub build-provenance
attestations; to verify one yourself:
`gh attestation verify ~/.local/bin/larp --repo pal404error/larp-files`.
Prefer downloading the script, reading it, then running it over piping it
straight into a shell.

*(Once published on crates.io: `cargo install larp-memory`)*

---

## Quickstart

Run real commands right away (defaults to `memory.larp` in the current directory, or use `--file <path>`):

```bash
# 0. Set up: create the file and wire up your agent in one step
larp init --client claude            # also: cursor, codex, or none

# 1. Store memories
larp append --type fact --salience 0.9 "the user prefers rust"
larp append --type preference "likes short answers"
larp append --type episode "configured production deployment"
larp append --type fact --tag project --meta source=cli "uses Rust 1.99"

# 2. Recall only what fits your token budget (scored by relevance & recency)
larp recall --max-tokens 2000 rust
larp recall --tag project rust       # filter by tag
larp recall --type preference --type correction   # filter by type
larp recall --max-record-chars 400  # cap long records; read one whole with: larp get <id>

# 2b. Semantic recall (finds paraphrases BM25 misses — "unpaid bill"
#     for an unpaid-invoice record). First run downloads a ~90 MB
#     model to ~/.cache/larp/models and builds a memory.vec sidecar.
larp index                           # build the vector index
larp recall --semantic --max-tokens 2000 unpaid bill

# 3. Supersede a previous memory with a correction (audit history preserved)
larp append --type correction --supersedes 1 "the user prefers rust and python"
larp forget 2                        # or just retire it (hidden from recall)

# 4. View statistics or export
larp stats                           # counts, sizes, live vs superseded
larp dump                            # render live memories as Markdown
larp compact                         # safely purge superseded/expired records
larp export > memory.jsonl           # JSONL interchange
larp import memory.jsonl             # merge or restore

# 5. Migrate from Markdown memory files, and check file health
larp import-md CLAUDE.md            # one record per block, tagged by heading
larp verify                          # CRC-check every frame
larp repair                          # truncate a torn tail back to valid data
```

Re-appending a memory you already stored is a no-op: `larp` reports `already stored as #N` instead of saving a duplicate.

---

## Shell Completions

Tab completion for bash, zsh, and fish lives in
[`completions/`](completions/):

```bash
# bash
cp completions/larp.bash ~/.local/share/bash-completion/completions/larp
# zsh (a directory on $fpath)
cp completions/_larp ~/.zsh/completions/
# fish
cp completions/larp.fish ~/.config/fish/completions/
```

## Connect to Your Agent

### Option A: As an MCP Server (Model Context Protocol)

`larp mcp` speaks standard JSON-RPC 2.0 over stdio and exposes six tools:
- `remember(text, type, salience, ttl_secs, supersedes, tags, meta)` — append a memory
- `recall(query, max_tokens, tag, types, max_record_chars, semantic)` — retrieve best memories within a token budget, optionally filtered by tag and record types; `max_record_chars` cuts long memories (marked, budgeted at the cut length) so one long note cannot fill the budget; `semantic: true` fuses BM25 with the local vector index (falls back to BM25 with a note when the model or index is unavailable)
- `get(ids)` — whole memories by id (e.g. one recall showed cut short)
- `forget(id)` — supersede a memory while keeping history auditable (the marker it writes is hidden from recall, list and stats)
- `list()` — all live memories
- `stats()` — counts, sizes, live vs superseded

Add it to your client configuration:

#### Claude Code (`~/.claude.json` or `.mcp.json`)
```bash
claude mcp add larp-memory -- larp mcp --file ./memory.larp
```

#### Cursor (`.cursor/mcp.json`) / VS Code (`.vscode/mcp.json`)
```json
{
  "mcpServers": {
    "larp-memory": {
      "command": "larp",
      "args": ["mcp", "--file", "memory.larp"]
    }
  }
}
```

#### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.larp-memory]
command = "larp"
args = ["mcp", "--file", "memory.larp"]
```

Full configuration snippets and options are in [docs/MCP_CLIENTS.md](docs/MCP_CLIENTS.md).

---

### Option B: As an Agent Skill

Drop the [`skills/larp-memory`](skills/larp-memory/SKILL.md) directory into your agent's skills directory. Compatible with the Agent Skills standard (Claude Code, Antigravity, Cursor, Codex). Your agent will automatically know when to `remember`, when to `recall`, and how to adhere to token budgets.

---

## Benchmarks (10,000 Records)

Tested using `cargo run --release --example bench` across 10,000 generated memories:

<p align="center">
  <img src="assets/benchmarks-chart.svg" alt=".larp 10,000 records benchmark" width="100%">
</p>

| Metric | Measured Value | What It Means |
|---|---|---|
| **Token Ingestion at 2k Budget** | **181 records in 1,991 tokens** | **99.3% fewer tokens** vs ~287,000 for raw Markdown |
| **Recall Latency** | **5.20 ms** | BM25 ranked scoring at 10k records |
| **Search Latency** | **5.85 ms** | BM25 whole-word search at 10k records |
| **Storage vs Markdown** | **76.8%** (0.88 MB vs 1.15 MB) | Varint headers, zstd or raw per record |
| **Storage vs JSONL** | **72.7%** (0.88 MB vs 1.21 MB) | Binary frame packing |

### Semantic recall (v1.4, fixed 9-query set)

`larp index` builds a local embedding sidecar (Xenova all-MiniLM-L6-v2,
~90 MB, downloaded once); `recall --semantic` fuses BM25 with the vector
leg (RRF 0.50/0.35/0.15). Measured with
`cargo run --release --example semantic_bench` (16 records, 9 queries:
4 keyword, 3 paraphrase with zero shared tokens, 2 traps):

| leg | hit@1 | any-hit@5 | R@10 |
|---|---|---|---|
| BM25 | 5/9 | 6/9 | 6/9 |
| vector | 7/9 | 9/9 | 9/9 |
| hybrid | 7/9 | 8/9 | 8/9 |

Vector wins every paraphrase outright (3/3 vs BM25 0/3); hybrid loses one
any-hit@5 because BM25 matches stopwords in a long debugging record and
drags the vector's correct #1 down. 9 queries is directional, not
paper-grade — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and
[docs/VECTORS.md](docs/VECTORS.md) for the full analysis.

> [!NOTE]
> **Radical Transparency:** Per-record framing (variable-length in v3) still adds overhead per record, which limits compression gains on tiny (60–100 char) strings, and per-record compression cannot exploit repetition across records — v4's block compression closes that gap when packed (600 bench-style records: 13,349 bytes packed vs 102,605 in v3), though the append path stays bigger than v3 at small scale. The true breakthrough is **token efficiency**: serving ranked memories within budget rather than dumping hundreds of thousands of tokens into your LLM prompt. Read the full analysis in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Feature & Architecture Comparison

| Feature | Flat Markdown File | Vector Database | SQLite | `.larp` File |
|---|---|---|---|---|
| **External Setup** | None | Server + Embeddings model | C/driver library | **None (Single binary)** |
| **Recall Cost** | Full file every session | Query cost + vector latency | SQL query | **Token budget you choose** |
| **Portability** | Yes | No | Yes | **Yes (Single portable file)** |
| **Crash Safety** | No | Yes | Yes (WAL) | **Yes (CRC32 frames, fsync, atomic rewrites)** |
| **Audit & Corrections** | Silent overwrites | Overwrites | Triggers / history tables | **Append-only supersedes** |
| **Latency at 10k records** | Read dependent | 10–50 ms | 1–5 ms | **Single-digit ms** |

See [docs/COMPARISON.md](docs/COMPARISON.md) for detailed evaluation criteria.

---

## Format & Specifications

- **Magic & Version:** Header with `LARP` magic bytes and format version (v4).
- **Framing:** CRC32-checked append-only blocks, manifest + segments, varint headers, zstd or raw per block.
- **Decompression Guard:** 16 MiB decompression limit prevents memory bombs.
- **Auto-Migration:** v1/v2/v3 files are seamlessly recognized and upgraded to v4.

Read the formal specification in [docs/FORMAT.md](docs/FORMAT.md).

---

## Documentation

Explore the complete [Documentation Hub](docs/README.md):
- [**FAQ**](docs/FAQ.md) — Answers to questions on vector DBs, ranking math, and offline usage.
- [**FORMAT.md**](docs/FORMAT.md) — Binary file format specification and record structure.
- [**BENCHMARKS.md**](docs/BENCHMARKS.md) — Reproducible benchmarks and performance analysis.
- [**VECTORS.md**](docs/VECTORS.md) — How semantic recall works: the `.vec` sidecar, chunking, hybrid RRF.
- [**ARCHITECTURE.md**](docs/ARCHITECTURE.md) — Codebase map for contributors.
- [**MCP_CLIENTS.md**](docs/MCP_CLIENTS.md) — Integration setup for all major agent tools.
- [**DEMO.md**](docs/DEMO.md) — Interactive session demo.

---

## Roadmap

- **v1.4 (shipped)** — Semantic recall: local embeddings + BM25 hybrid RRF.
- **Next** — crates.io publish (`cargo install larp-memory`), more MCP
  client guides, recall-ranking experiments (see "Good first issues" in
  [CONTRIBUTING.md](CONTRIBUTING.md)).
- **v2.0** — Format v4: block-compressed segments for the ≥50%-smaller
  storage target (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

Full history in [CHANGELOG.md](CHANGELOG.md).

If `.larp` saves you tokens, ⭐ the repo — it is the single biggest thing
that helps other agent builders find it.

---

## Contributing

Contributions are welcome!
1. Fork and clone the repository
2. Run tests: `cargo test`
3. Verify linting & formatting: `cargo clippy --all-targets -- -D warnings && cargo fmt --check`
4. Submit a Pull Request

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for details.

---

<p align="center">
  MIT Licensed • Created for the AI Agent Ecosystem
</p>

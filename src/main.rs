//! `larp` CLI: append, remember-batch, list, dump, search, recall, compact, import, export, stats, mcp.
//! Argument parsing is std-only. Global flag `--file <path>` may appear anywhere;
//! default file is `memory.larp` in the current directory.

mod mcp;

use larp_memory::embed::{OnnxEmbedder, MODEL_ID};
use larp_memory::sidecar::{
    build_index, index_is_fresh, load_vectors, sidecar_path, Embedder, Quantisation, Sidecar,
};
use larp_memory::v4::get_record_v4;
use larp_memory::{
    adaptive_budget, append_ledger_entry, append_record, apply_dedup, bench_caps,
    bench_corpus_texts, bench_recall_report, budget_preset, compact, compact_merge_tombstones,
    create_file, dedup_dry_run_text, default_ttl, dict_path, display_tags, display_text_mode,
    dump_markdown, end_session, evict_zero_credit, expensive_records_report, export_jsonl,
    extract_preferences, file_is_v4, find_duplicate, forget_below, forget_marker, gc_maintenance,
    gc_report_text, hybrid_search_filtered, import_jsonl, ledger_file_stat, live_records,
    long_episode_warning, now_unix, parse_markdown, parse_markdown_chunks, picked_display_text,
    promote_record, qa_cache_ids, read_archives, read_budget_config, read_file, read_ledger,
    recall_batch_with, recall_with, receipt_line, record_costs, record_summary_line, repair_file,
    savings_report_text, search_filtered, sleep_maintenance, sleep_report_text, split_sentences,
    stats_text_budget, store_record, summarise_aged, summarise_session, token_counter,
    tokens_report, tokens_saved, top_returned_ids, train_dict, type_counts, verify_file,
    visible_records, waste_ranking, waste_report_text, Filter, GcOptions, RecallLedgerEntry,
    RecallOptions, Record, RecordType, RememberOutcome, TruncateMode, BENCH_RECALL_CAPS,
    BENCH_RECALL_MAX_TOKENS, DEFAULT_BUDGET_WARN_TOKENS, META_SESSION, META_TLDR,
    MMR_LAMBDA_DEFAULT, SALIENCE_FLOOR, SESSION_START_BUDGET, SUMMARY_THRESHOLD_CHARS,
    ZERO_CREDIT_MIN_RECALLS,
};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn usage() -> &'static str {
    "usage: larp [--file <path>] <command> [args]\n\
     \n\
     commands:\n\
     \x20 append --type <fact|preference|episode|correction> [--salience <0..1>] [--ttl <secs>] [--supersedes <id>] [--tag <t>]... [--meta <k=v>]... [--tldr <text>] [--session <id>] <text>\n\
     \x20 remember --type <fact|preference|episode|correction> [same flags as append]\n\
     \x20 remember-batch <path.json>|-\n\
     \x20 list [--limit <n>] [--cursor <id>]\n\
     \x20 dump\n\
     \x20 get <id>...\n\
     \x20 forget <id>\n\
     \x20 search [--semantic] [--tag <t>] [--type <t>]... <query>\n\
     \x20 recall [--full] [--qa-cache] [--semantic] [--two-pass] [--dry-run] [--session-start] [--archive] [--max-tokens <n>|--budget <small|medium|large>] [--client <name>] [--tag <t>] [--type <t>]... [--exclude-type <t>]... [--exclude-tag <t>]... [--max-record-chars <n>] [--truncate <head|head-tail>] [--value-density] [--score-floor <f>] [--prune] [--recency-boost] [--mmr [--mmr-lambda <f>]] [--chunk] [--pin-top] [--query <q>]... [query]\n\
     \x20 summarise-session [--tag <t>] [--since <unix-ts>]\n\
     \x20 summarise-aged\n\
     \x20 extract-preferences [--tag <t>]\n\
     \x20 sleep\n\
     \x20 gc [--dry-run] [--keep <n>]\n\
     \x20 forget-below [<floor>] [--dry-run]\n\
     \x20 evict-zero-credit [--recalls <n>] [--dry-run]\n\
     \x20 promote <id>\n\
     \x20 end-session [<id>]\n\
     \x20 tokens [--days <n>|--week] [--saved]\n\
     \x20 waste\n\
     \x20 bench-recall\n\
     \x20 compact\n\
     \x20 dedup [--dry-run|--apply|--compact]\n\
     \x20 stats [--budget-warn <tokens>]\n\
     \x20 import <path.jsonl>|-\n\
     \x20 import-md [--type <fact|preference|episode|correction>] [--sentence-facts] [--include-code] [--chunk-bytes <n>] <path.md>\n\
     \x20 export [--live]\n\
     \x20 init [--client <claude|cursor|codex|none>] [--hooks]\n\
     \x20 hook <session-start|user-prompt-submit|pre-compact> [--max-tokens <n>] [--tag <t>] [--ttl <secs>] [--text <s>] [--format <json|plain>]\n\
     \x20 doctor\n\
     \x20 verify\n\
     \x20 repair\n\
     \x20 index [--force] [--quant fp32|fp16|int8]\n\
     \x20 dict [--force]\n\
     \x20 mcp [--session-budget <n>]"
}

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

/// Parse an optional flag value. A flag that is present but unparsable is
/// an error instead of silently becoming the default (e.g. a mistyped
/// `--supersedes` used to store a correction that superseded nothing).
fn parse_flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    match flag_value(args, name) {
        Some(v) => v
            .parse()
            .map_err(|_| format!("invalid value for {name}: '{v}'")),
        None => Ok(default),
    }
}

fn flag_values(args: &[String], name: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == name)
        .map(|w| w[1].clone())
        .collect()
}

/// Render one record the way list/search/recall print it: id, score (when
/// ranked), salience, timestamp, type, text, and tags when present.
fn record_line(r: &Record, score: Option<f64>) -> String {
    record_line_capped(r, score, None)
}

/// [`record_line`] with the text capped at `max_chars` characters.
fn record_line_capped(r: &Record, score: Option<f64>, max_chars: Option<usize>) -> String {
    record_line_capped_mode(r, score, max_chars, TruncateMode::Head)
}

/// [`record_line_capped`] with an explicit cut mode (#7). Callers that
/// render a picked record pass the record's own `cap_chars` (the
/// rank- and type-scaled cap the budget used), so what is printed
/// matches what was budgeted.
fn record_line_capped_mode(
    r: &Record,
    score: Option<f64>,
    max_chars: Option<usize>,
    mode: TruncateMode,
) -> String {
    let score_part = match score {
        Some(s) => format!(" score={s:.3}"),
        None => String::new(),
    };
    // Escaped: stored text may carry newlines or terminal escape sequences.
    format!(
        "#{} [{}]{} salience={:.2} ts={} {}{}",
        r.id,
        r.rtype.name(),
        score_part,
        r.salience,
        r.timestamp,
        display_text_mode(r, max_chars, mode),
        display_tags(&r.tags)
    )
}

/// Render a picked record (#15): when chunk recall picked a chunk, the
/// line shows that chunk (with its `[chunk i/n]` marker) instead of
/// the capped whole record, so what is printed matches what was
/// budgeted.
fn record_line_scored(s: &larp_memory::Scored, mode: TruncateMode) -> String {
    let score_part = format!(" score={:.3}", s.score);
    format!(
        "#{} [{}]{} salience={:.2} ts={} {}{}",
        s.record.id,
        s.record.rtype.name(),
        score_part,
        s.record.salience,
        s.record.timestamp,
        picked_display_text(s, mode),
        display_tags(&s.record.tags)
    )
}

/// Every `--type` value, parsed. An unknown type is an error.
fn parse_types(args: &[String]) -> Result<Vec<RecordType>, String> {
    flag_values(args, "--type")
        .iter()
        .map(|t| {
            RecordType::parse(t).ok_or_else(|| {
                format!("unknown --type '{t}' (expected fact, preference, episode or correction)")
            })
        })
        .collect()
}

/// Every `--exclude-type` value, parsed (#13). An unknown type is an
/// error.
fn parse_exclude_types(args: &[String]) -> Result<Vec<RecordType>, String> {
    flag_values(args, "--exclude-type")
        .iter()
        .map(|t| {
            RecordType::parse(t).ok_or_else(|| {
                format!(
                    "unknown --exclude-type '{t}' (expected fact, preference, episode or correction)"
                )
            })
        })
        .collect()
}

/// The query words of a search/recall command line: everything that is
/// not a flag (`with_value` flags also drop the word after them).
fn query_words(rest: &[String], with_value: &[&str], bare: &[&str]) -> String {
    let mut qparts: Vec<String> = Vec::new();
    let mut j = 0;
    while j < rest.len() {
        if with_value.contains(&rest[j].as_str()) {
            j += 2;
        } else if bare.contains(&rest[j].as_str()) {
            j += 1;
        } else {
            qparts.push(rest[j].clone());
            j += 1;
        }
    }
    qparts.join(" ")
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Semantic path for `search --semantic` / `recall --semantic`: load the
/// embedder (downloading with a notice on first use), auto-index the
/// file when the sidecar is missing or stale (with a notice — indexing
/// can take seconds and the first run downloads the model), embed the
/// query, and return (query vector, sidecar).
///
/// Returns None when no embedder is available (offline, download
/// failed, corrupt model): the caller falls back to BM25 and the
/// notice on stderr says why. An empty query embeds to no chunks, so
/// the vector leg is skipped and the caller uses BM25 ranking.
fn load_semantic(file: &Path, record_count: usize, query: &str) -> Option<(Vec<f32>, Sidecar)> {
    let embedder = match OnnxEmbedder::load_or_download() {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("semantic search unavailable ({msg}); falling back to BM25");
            return None;
        }
    };
    // #84: freshness is v4-aware — in-file vectors are fresh when the
    // model/dim/quant match and the stored source count equals the
    // record count; mtime/length do not matter for v4.
    let needs_index = !index_is_fresh(
        file,
        embedder.model_id(),
        embedder.dim(),
        Quantisation::default(),
        record_count,
    );
    if needs_index {
        let has_vectors = load_vectors(file).ok().flatten().is_some();
        if has_vectors {
            eprintln!("vector index is stale — re-indexing {record_count} records…");
        } else {
            eprintln!("no vector index yet — indexing {record_count} records…");
        }
        if let Err(msg) = build_index(file, &embedder, false, Quantisation::default()) {
            eprintln!("indexing failed ({msg}); falling back to BM25");
            return None;
        }
    }
    let sidecar = match load_vectors(file) {
        Ok(Some(sc)) => sc,
        _ => {
            eprintln!("vector index unreadable; falling back to BM25");
            return None;
        }
    };
    let chunks = match embedder.embed_chunks(query) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("query embedding failed ({msg}); falling back to BM25");
            return None;
        }
    };
    // Queries are short: one chunk. A long query uses its first chunk.
    chunks.into_iter().next().map(|qv| (qv, sidecar))
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    // Pull out the global --file flag wherever it appears.
    let mut file = PathBuf::from("memory.larp");
    let mut args: Vec<String> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--file" && i + 1 < raw.len() {
            file = PathBuf::from(&raw[i + 1]);
            i += 2;
        } else {
            args.push(raw[i].clone());
            i += 1;
        }
    }
    if args.is_empty() {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    }
    if args[0] == "--version" || args[0] == "-V" {
        println!("larp {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    match run(&file, cmd, rest) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// Store one record the way `append` does and return the one-line
/// outcome (`appended #<id>`, `already stored #<id>`, `merged #<old>
/// into #<new>`). Shared by `append` and `remember-batch` (#60) so a
/// batch record goes through the same path as a single append.
fn store_one(file: &Path, mut record: Record, supersedes: u64) -> Result<String, String> {
    // #50: a long episode earns a warning on stderr, not a rejection
    // — stdout stays exactly `appended #<id>`.
    if let Some(w) = long_episode_warning(record.rtype, &record.text) {
        eprintln!("{w}");
    }
    // A supersedes target must actually exist; that check needs a
    // read. With no explicit --supersedes, the store entry point
    // reads the file itself: duplicates are not stored twice, and a
    // near-duplicate in the merge band [0.95, 1.0) is merged instead
    // (#21/#22).
    if supersedes != 0 {
        let data = read_file(file)?;
        if !data.records.iter().any(|r| r.id == supersedes) {
            return Err(format!("no such record #{supersedes}"));
        }
        record.supersedes = supersedes;
        let id = append_record(file, record)?;
        return Ok(format!("appended #{id}"));
    }
    match store_record(file, record)? {
        RememberOutcome::Stored(id) => Ok(format!("appended #{id}")),
        RememberOutcome::AlreadyStored(id) => Ok(format!("already stored #{id}")),
        RememberOutcome::Merged { new_id, old_id } => {
            Ok(format!("merged #{old_id} into #{new_id}"))
        }
    }
}

/// One element of a `remember-batch` JSON array (#60): the same
/// fields `remember` takes (`text`, `type`, `salience`, `ttl_secs`,
/// `supersedes`, `tags`, `meta`, `tldr`), with the same defaults and
/// the same rejections (missing/empty text, unknown type, wrong-typed
/// or non-finite salience, missing supersedes target is caught later
/// by [`store_one`]).
fn batch_record(item: &serde_json::Value) -> Result<(Record, u64), String> {
    let obj = item
        .as_object()
        .ok_or_else(|| "record must be an object".to_string())?;
    let text = obj
        .get("text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "remember needs a text argument".to_string())?;
    if text.trim().is_empty() {
        return Err("remember needs non-empty text".to_string());
    }
    let rtype = match obj.get("type") {
        None | Some(serde_json::Value::Null) => RecordType::Fact,
        Some(v) => match v.as_str().and_then(RecordType::parse) {
            Some(t) => t,
            None => {
                return Err(format!(
                    "unknown type {v}: expected fact, preference, episode or correction"
                ))
            }
        },
    };
    let salience = match obj.get("salience") {
        None | Some(serde_json::Value::Null) => 0.5,
        Some(v) => v.as_f64().ok_or_else(|| format!("invalid salience: {v}"))? as f32,
    };
    if !salience.is_finite() {
        return Err("salience must be finite".to_string());
    }
    // No ttl_secs given: episodes expire after 30 days by default
    // (#71); an explicit ttl_secs (including 0, "never") overrides.
    let ttl = match obj.get("ttl_secs") {
        Some(v) if !v.is_null() => v.as_i64().ok_or_else(|| format!("invalid ttl_secs: {v}"))?,
        _ => default_ttl(rtype),
    };
    let supersedes = match obj.get("supersedes") {
        None | Some(serde_json::Value::Null) => 0,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| format!("invalid supersedes: {v}"))?,
    };
    let tags: Vec<String> = obj
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let mut meta: Vec<(String, String)> = obj
        .get("meta")
        .and_then(|v| v.as_object())
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    // #46: an explicit TL;DR is stored verbatim (it wins over the
    // auto-computed one at recall time).
    if let Some(v) = obj.get("tldr") {
        if !v.is_null() {
            let t = v.as_str().ok_or_else(|| format!("invalid tldr: {v}"))?;
            meta.push((META_TLDR.to_string(), t.to_string()));
        }
    }
    let mut record = Record::new(rtype, salience, ttl, text.to_string());
    record.tags = tags;
    record.meta = meta;
    Ok((record, supersedes))
}

fn run(file: &Path, cmd: &str, rest: &[String]) -> Result<(), String> {
    match cmd {
        // `remember` is the CLI spelling of `append` (#76 uses
        // `larp remember --session <id>`); the two are identical.
        "append" | "remember" => {
            let rtype = match flag_value(rest, "--type") {
                Some(t) => RecordType::parse(&t).ok_or_else(|| {
                    format!(
                        "unknown --type '{t}' (expected fact, preference, episode or correction)"
                    )
                })?,
                None => RecordType::Fact,
            };
            let salience: f32 = parse_flag(rest, "--salience", 0.5)?;
            if !salience.is_finite() {
                return Err("salience must be finite (not NaN or infinite)".to_string());
            }
            // No --ttl given: episodes expire after 30 days by default
            // (#71); an explicit --ttl (including 0, "never") overrides.
            let ttl: i64 = match flag_value(rest, "--ttl") {
                Some(v) => v
                    .parse()
                    .map_err(|_| format!("invalid value for --ttl: '{v}'")),
                None => Ok(default_ttl(rtype)),
            }?;
            let supersedes: u64 = parse_flag(rest, "--supersedes", 0)?;
            let tags = flag_values(rest, "--tag");
            let mut meta = Vec::new();
            for m in flag_values(rest, "--meta") {
                let (k, v) = m
                    .split_once('=')
                    .ok_or_else(|| format!("--meta needs k=v, got '{m}'"))?;
                meta.push((k.to_string(), v.to_string()));
            }
            // #46: an explicit TL;DR is stored verbatim in metadata
            // (it wins over the auto-computed one at recall time).
            if let Some(t) = flag_value(rest, "--tldr") {
                meta.push((META_TLDR.to_string(), t));
            }
            let skip = [
                "--type",
                "--salience",
                "--ttl",
                "--supersedes",
                "--tag",
                "--meta",
                "--tldr",
                "--session",
            ];
            let mut text_parts: Vec<String> = Vec::new();
            let mut j = 0;
            while j < rest.len() {
                if skip.contains(&rest[j].as_str()) {
                    j += 2;
                } else {
                    text_parts.push(rest[j].clone());
                    j += 1;
                }
            }
            let text = text_parts.join(" ");
            if text.trim().is_empty() {
                return Err("append needs text".to_string());
            }
            let mut record = Record::new(rtype, salience, ttl, text);
            record.tags = tags;
            record.meta = meta;
            // #76: session scoping is episodes-only. Facts,
            // preferences and corrections are never session-scoped.
            if let Some(session) = flag_value(rest, "--session") {
                if rtype != RecordType::Episode {
                    return Err(
                        "--session only applies to episodes (facts, preferences and corrections are never session-scoped)".to_string(),
                    );
                }
                record.meta.push((META_SESSION.to_string(), session));
            }
            println!("{}", store_one(file, record, supersedes)?);
            Ok(())
        }
        "remember-batch" => {
            // #60: CLI parity for the MCP `remember_batch` tool — one
            // JSON array of records from a file, or `-` for stdin (the
            // file is the primary form, mirroring `import`). One
            // outcome line per record; a bad entry fails that entry
            // only, never the batch.
            let Some(src) = rest.first() else {
                return Err("remember-batch needs a path (or - for stdin)".to_string());
            };
            let input = if src == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| e.to_string())?;
                buf
            } else {
                std::fs::read_to_string(src).map_err(|e| e.to_string())?
            };
            let list: Vec<serde_json::Value> = serde_json::from_str(&input)
                .map_err(|e| format!("remember-batch needs a JSON array of records: {e}"))?;
            if list.is_empty() {
                return Err("remember-batch needs a non-empty JSON array".to_string());
            }
            for item in &list {
                match batch_record(item) {
                    Ok((record, supersedes)) => match store_one(file, record, supersedes) {
                        Ok(line) => println!("{line}"),
                        Err(reason) => println!("error: {reason}"),
                    },
                    Err(reason) => println!("error: {reason}"),
                }
            }
            Ok(())
        }
        "list" => {
            // #56: paginated, newest first (same as the MCP list tool).
            // --limit defaults to 20; --cursor <id> continues after that
            // id (records with a smaller id). The trailing line is the
            // next cursor, or `end` when the page was the last one.
            let limit: usize = parse_flag(rest, "--limit", 20)?;
            let limit = if limit == 0 { 20 } else { limit };
            let cursor: u64 = parse_flag(rest, "--cursor", 0)?;
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            let mut live = visible_records(&data.records, now_unix());
            live.sort_by_key(|r| std::cmp::Reverse(r.id));
            let page: Vec<&&Record> = live
                .iter()
                .filter(|r| cursor == 0 || r.id < cursor)
                .take(limit + 1)
                .collect();
            if page.is_empty() {
                println!("no memories found");
                return Ok(());
            }
            let has_more = page.len() > limit;
            for r in page.iter().take(limit) {
                println!("{}", record_line(r, None));
            }
            if has_more {
                println!("next cursor: {}", page[limit - 1].id);
            } else {
                println!("next cursor: end");
            }
            Ok(())
        }
        "dump" => {
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            print!("{}", dump_markdown(&data.records));
            Ok(())
        }
        "get" => {
            if rest.is_empty() {
                return Err("get needs one or more record ids".to_string());
            }
            let ids: Vec<u64> = rest
                .iter()
                .map(|s| {
                    s.trim_start_matches('#')
                        .parse()
                        .map_err(|_| format!("invalid id: '{s}'"))
                })
                .collect::<Result<_, _>>()?;
            if file_is_v4(file) {
                // #88/#83: selective reads — one block per id, no
                // full-file scan, full text resolved from the cold-text
                // segment. Collect first, print after: any id the
                // manifest cannot decide (torn manifest, missing
                // supersession lists) falls back to a full read below
                // instead of printing a partial answer.
                let mut lines: Vec<(Record, bool)> = Vec::new();
                let mut selective = true;
                for id in &ids {
                    match get_record_v4(file, *id, now_unix()) {
                        Ok(Some((r, live))) => lines.push((r, live)),
                        Ok(None) => return Err(format!("no such record #{id}")),
                        Err(_) => {
                            selective = false;
                            break;
                        }
                    }
                }
                if selective {
                    for (r, live) in &lines {
                        let state = if *live {
                            ""
                        } else {
                            " (superseded or expired)"
                        };
                        println!("{}{state}", record_line(r, None));
                    }
                    return Ok(());
                }
            }
            let data = read_file(file)?;
            let live: std::collections::HashSet<u64> = live_records(&data.records, now_unix())
                .iter()
                .map(|r| r.id)
                .collect();
            for id in ids {
                match data.records.iter().find(|r| r.id == id) {
                    Some(r) => {
                        let state = if live.contains(&r.id) {
                            ""
                        } else {
                            " (superseded or expired)"
                        };
                        println!("{}{state}", record_line(r, None));
                    }
                    None => return Err(format!("no such record #{id}")),
                }
            }
            Ok(())
        }
        "forget" => {
            let Some(arg) = rest.first() else {
                return Err("forget needs a record id".to_string());
            };
            let id: u64 = arg
                .trim_start_matches('#')
                .parse()
                .map_err(|_| format!("invalid id: '{arg}'"))?;
            let data = read_file(file)?;
            if !data.records.iter().any(|r| r.id == id) {
                return Err(format!("no such record #{id}"));
            }
            append_record(file, forget_marker(id))?;
            println!("superseded #{id}");
            Ok(())
        }
        "search" => {
            let filter = Filter {
                tag: flag_value(rest, "--tag"),
                types: parse_types(rest)?,
                exclude_types: Vec::new(),
                exclude_tags: Vec::new(),
            };
            let semantic = has_flag(rest, "--semantic");
            let query = query_words(rest, &["--tag", "--type"], &["--semantic"]);
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            if !data.skipped_blocks.is_empty() {
                eprintln!(
                    "warning: skipped {} block(s) with bad checksums (see `larp verify`)",
                    data.skipped_blocks.len()
                );
            }
            let records = data.records;
            let hits = match semantic
                .then(|| load_semantic(file, records.len(), &query))
                .flatten()
            {
                Some((qv, sc)) => hybrid_search_filtered(
                    &records,
                    &query,
                    Some(qv.as_slice()),
                    Some(&sc),
                    &filter,
                    now_unix(),
                ),
                // Not semantic, or no embedder (offline, download failed): BM25.
                None => search_filtered(&records, &query, &filter, now_unix()),
            };
            for s in hits {
                println!("{}", record_line(s.record, Some(s.score)));
            }
            Ok(())
        }
        "recall" => {
            // #8/#6: an explicit --budget or --max-tokens wins; otherwise
            // the budget adapts to the query length. --budget together
            // with --max-tokens is an error (say so, don't silently
            // pick one).
            let budget_arg = flag_value(rest, "--budget");
            let max_tokens_arg = flag_value(rest, "--max-tokens");
            if budget_arg.is_some() && max_tokens_arg.is_some() {
                return Err(
                    "--budget cannot be combined with --max-tokens (give one budget)".to_string(),
                );
            }
            let preset = match &budget_arg {
                Some(b) => Some(budget_preset(b).ok_or_else(|| {
                    format!("unknown --budget '{b}' (expected small, medium or large)")
                })?),
                None => None,
            };
            let explicit_max_tokens: Option<usize> = match max_tokens_arg {
                Some(v) => Some(
                    v.parse()
                        .map_err(|_| format!("invalid value for --max-tokens: '{v}'"))?,
                ),
                None => None,
            };
            // 0 (the default) means no cap.
            let cap: usize = parse_flag(rest, "--max-record-chars", 0)?;
            let max_record_chars = (cap > 0).then_some(cap);
            let truncate = match flag_value(rest, "--truncate") {
                Some(t) => TruncateMode::parse(&t).ok_or_else(|| {
                    format!("unknown --truncate '{t}' (expected head or head-tail)")
                })?,
                None => TruncateMode::Head,
            };
            let score_floor = match flag_value(rest, "--score-floor") {
                Some(v) => {
                    let f: f64 = v
                        .parse()
                        .map_err(|_| format!("invalid value for --score-floor: '{v}'"))?;
                    if !f.is_finite() {
                        return Err("--score-floor must be a finite number".to_string());
                    }
                    Some(f)
                }
                None => None,
            };
            let mmr_lambda = match flag_value(rest, "--mmr-lambda") {
                Some(v) => {
                    let f: f64 = v
                        .parse()
                        .map_err(|_| format!("invalid value for --mmr-lambda: '{v}'"))?;
                    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                        return Err("--mmr-lambda must be between 0 and 1".to_string());
                    }
                    f
                }
                None => MMR_LAMBDA_DEFAULT,
            };
            let semantic = has_flag(rest, "--semantic");
            let two_pass = has_flag(rest, "--two-pass");
            if two_pass && !semantic {
                return Err("--two-pass needs --semantic".to_string());
            }
            // #19: pinning reads the ledger's 5 most-returned ids; an
            // empty ledger pins nothing.
            let pin_ids = if has_flag(rest, "--pin-top") {
                top_returned_ids(&read_ledger(file), 5)
            } else {
                Vec::new()
            };
            let opts = RecallOptions {
                filter: Filter {
                    tag: flag_value(rest, "--tag"),
                    types: parse_types(rest)?,
                    exclude_types: parse_exclude_types(rest)?,
                    exclude_tags: flag_values(rest, "--exclude-tag"),
                },
                max_record_chars,
                value_density: has_flag(rest, "--value-density"),
                score_floor,
                truncate,
                prune: has_flag(rest, "--prune"),
                recency_boost: has_flag(rest, "--recency-boost"),
                mmr: has_flag(rest, "--mmr"),
                mmr_lambda,
                chunk: has_flag(rest, "--chunk"),
                pin_ids,
            };
            // #51/#53: session-start mode. A session opens with
            // preferences + corrections only — episodes are for "what
            // happened", not for "hello" — and a 500-token budget,
            // not the query-adaptive one. An explicit --type or an
            // explicit budget (--max-tokens / --budget) wins over
            // both defaults.
            let session_start = has_flag(rest, "--session-start");
            let mut opts = opts;
            if session_start && opts.filter.types.is_empty() {
                opts.filter.types = vec![RecordType::Preference, RecordType::Correction];
            }
            let dry_run = has_flag(rest, "--dry-run");
            // #47: CLI recall is summary-first by default (the MCP half
            // was #55); `--full` prints whole records, as before.
            let full = has_flag(rest, "--full");
            // #49: opt-in question-answering cache (exact-query match
            // from the ledger, only while the file is unchanged).
            let qa_cache = has_flag(rest, "--qa-cache");
            let multi_queries = flag_values(rest, "--query");
            let query = query_words(
                rest,
                &[
                    "--max-tokens",
                    "--tag",
                    "--type",
                    "--exclude-type",
                    "--exclude-tag",
                    "--max-record-chars",
                    "--score-floor",
                    "--truncate",
                    "--budget",
                    "--mmr-lambda",
                    "--client",
                    "--query",
                ],
                &[
                    "--semantic",
                    "--two-pass",
                    "--dry-run",
                    "--value-density",
                    "--prune",
                    "--recency-boost",
                    "--mmr",
                    "--chunk",
                    "--pin-top",
                    "--full",
                    "--qa-cache",
                    "--session-start",
                    "--archive",
                ],
            );
            let max_tokens = preset.or(explicit_max_tokens).unwrap_or_else(|| {
                if session_start {
                    SESSION_START_BUDGET
                } else {
                    // #98: a per-client budget from `.larp.toml` next
                    // to the file (--client, else LARP_CLIENT) wins
                    // over the adaptive default; an explicit budget
                    // wins over it. A session-start recall keeps its
                    // fixed 500 (the bundle is keyed on it).
                    let client =
                        flag_value(rest, "--client").or_else(|| std::env::var("LARP_CLIENT").ok());
                    read_budget_config(file)
                        .budget_for(client.as_deref())
                        .unwrap_or_else(|| adaptive_budget(&query))
                }
            });
            // #83: recall ranks on the FULL text (the cold-text
            // segments are read) and displays the stored summaries:
            // ranking on the summaries alone would make a record
            // unfindable by a query term that lives in its body but
            // not in its TL;DR (explicit_tldr test). The summary-only
            // read path exists for readers that need it
            // (`read_file_with(summaries_only=true)`), and `get`
            // resolves full text from the cold section.
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            if !data.skipped_blocks.is_empty() {
                eprintln!(
                    "warning: skipped {} block(s) with bad checksums (see `larp verify`)",
                    data.skipped_blocks.len()
                );
            }
            // #80/#90: archive recall searches the cold segment and
            // the archive files INSTEAD of the main file. It is
            // BM25-only (the sidecar holds the main file's vectors),
            // skips the QA cache (it keys on the main file), and is
            // never logged to the ledger (the returned ids are not in
            // the main file).
            let archive = has_flag(rest, "--archive");
            if archive && semantic {
                eprintln!("archive recall is BM25-only; --semantic ignored");
            }
            let semantic = semantic && !archive;
            // #49: a cached answer short-circuits the ranking. A dry
            // run is a probe of the ranking, so it bypasses the cache.
            if qa_cache && !dry_run && !archive {
                if let Some(ids) = qa_cache_ids(file, &query, now_unix()) {
                    let mut lines: Vec<String> = vec!["(from earlier recall)".to_string()];
                    let mut spent = 0usize;
                    let mut types: std::collections::BTreeMap<String, usize> =
                        std::collections::BTreeMap::new();
                    for id in &ids {
                        if let Some(r) = data.records.iter().find(|r| r.id == *id) {
                            let line = record_summary_line(r, None);
                            spent += token_counter().count_plain(&line);
                            *types.entry(r.rtype.name().to_string()).or_insert(0) += 1;
                            lines.push(line);
                        }
                    }
                    for line in &lines {
                        println!("{line}");
                    }
                    let receipt = receipt_line(spent, max_tokens, ids.len());
                    println!("{receipt}");
                    let entry = RecallLedgerEntry {
                        ts: now_unix(),
                        query: query.clone(),
                        max_tokens,
                        tokens_used: spent,
                        records: ids.len(),
                        types,
                        record_ids: ids,
                        file_stat: Some(ledger_file_stat(file)),
                    };
                    if let Err(e) = append_ledger_entry(file, &entry) {
                        eprintln!("warning: could not write token ledger: {e}");
                    }
                    return Ok(());
                }
            }
            let records: Vec<Record> = if archive {
                read_archives(file)
            } else {
                data.records
            };
            let (picked, used) = if !multi_queries.is_empty() {
                let mut refs: Vec<&str> = multi_queries.iter().map(String::as_str).collect();
                if !query.trim().is_empty() {
                    refs.push(&query);
                }
                recall_batch_with(&records, &refs, max_tokens, &opts, now_unix())
            } else if semantic && two_pass {
                // #16: BM25 first; the semantic leg (model load +
                // indexing) runs only when BM25 finds nothing.
                let (picked, used) =
                    recall_with(&records, &query, max_tokens, &opts, None, None, now_unix());
                if !picked.is_empty() {
                    (picked, used)
                } else {
                    let sem = load_semantic(file, records.len(), &query);
                    recall_with(
                        &records,
                        &query,
                        max_tokens,
                        &opts,
                        sem.as_ref().map(|(qv, _)| qv.as_slice()),
                        sem.as_ref().map(|(_, sc)| sc),
                        now_unix(),
                    )
                }
            } else {
                let sem = semantic
                    .then(|| load_semantic(file, records.len(), &query))
                    .flatten();
                recall_with(
                    &records,
                    &query,
                    max_tokens,
                    &opts,
                    sem.as_ref().map(|(qv, _)| qv.as_slice()),
                    sem.as_ref().map(|(_, sc)| sc),
                    now_unix(),
                )
            };
            // #47: summaries by default; `--full` prints whole records.
            // A chunked record shows its chunk, not a 120-char summary
            // of it: the chunk is already the ≤256-token minimal unit
            // (#15), and summarising it again could drop the very match
            // that picked it.
            if full {
                for s in &picked {
                    println!("{}", record_line_scored(s, opts.truncate));
                }
            } else {
                for s in &picked {
                    match &s.chunk {
                        Some(_) => println!("{}", record_line_scored(s, opts.truncate)),
                        None => println!("{}", record_summary_line(s.record, Some(s.score))),
                    }
                }
            }
            // #94: every recall ends with a receipt — tokens spent, the
            // budget, and how many records came back. The tally is the
            // budget tally from the fill (the full/capped text), as
            // before: it is what the ledger and the #4/#94 tests pin.
            // Only the displayed lines shrank in summary mode; the MCP
            // summary tally counts the shown lines instead.
            // #80: with no archive files present, an archive
            // recall says so instead of erroring.
            if archive && records.is_empty() {
                println!("no memories found");
            }
            let receipt = receipt_line(used, max_tokens, picked.len());
            if dry_run {
                // #99: same ranking and output, but labelled, and the
                // spend is not logged (#91).
                println!("{receipt} (dry run — not logged)");
            } else {
                println!("{receipt}");
                if !archive {
                    let entry = RecallLedgerEntry {
                        ts: now_unix(),
                        query: query.clone(),
                        max_tokens,
                        tokens_used: used,
                        records: picked.len(),
                        types: type_counts(&picked),
                        record_ids: picked.iter().map(|s| s.record.id).collect(),
                        file_stat: Some(ledger_file_stat(file)),
                    };
                    if let Err(e) = append_ledger_entry(file, &entry) {
                        // The ledger never blocks a recall.
                        eprintln!("warning: could not write token ledger: {e}");
                    }
                }
            }
            Ok(())
        }
        "summarise-session" => {
            // #42: roll a session's episodes into one summary record.
            // Selector: --tag and/or --since <unix-ts>; both optional,
            // and with neither given every live episode is in scope.
            let tag = flag_value(rest, "--tag");
            let since: Option<i64> = match flag_value(rest, "--since") {
                Some(v) => Some(
                    v.parse()
                        .map_err(|_| format!("invalid value for --since: '{v}'"))?,
                ),
                None => None,
            };
            let report = summarise_session(file, tag.as_deref(), since)?;
            match report.summary_id {
                Some(id) => println!("summarised {} episodes into #{}", report.sources, id),
                None => println!("no matching episodes to summarise"),
            }
            Ok(())
        }
        "summarise-aged" => {
            // #43: replace old low-salience episodes with their first
            // 1–2 sentences (90 days, effective salience < 0.3).
            let report = summarise_aged(file)?;
            println!("summarised {} aged episodes", report.summarised);
            Ok(())
        }
        "extract-preferences" => {
            // #44: mine preference sentences out of episodes (keyword
            // heuristics, documented in the library). Extraction adds
            // records; the source episodes stay live.
            let tag = flag_value(rest, "--tag");
            let report = extract_preferences(file, tag.as_deref())?;
            println!(
                "extracted {} preferences from {} episodes",
                report.extracted, report.scanned
            );
            Ok(())
        }
        "sleep" => {
            // #48: nightly maintenance — aged summarisation (#43) plus
            // dedup-apply merging (#23/#24). Safe to run repeatedly;
            // `larp gc` (#77) subsumes it for the summarisation steps.
            let report = sleep_maintenance(file)?;
            println!("{}", sleep_report_text(&report));
            Ok(())
        }
        "gc" => {
            // #77: one command that dedups, merges, summarises,
            // expires and compacts. --dry-run reports without
            // changing anything; --keep N retains the N highest-value
            // live records and archives the rest (#79). Safe to run
            // repeatedly — a second run reports 0 changes.
            let dry_run = has_flag(rest, "--dry-run");
            let keep: Option<usize> = match flag_value(rest, "--keep") {
                Some(v) => Some(
                    v.parse()
                        .map_err(|_| format!("invalid value for --keep: '{v}'"))?,
                ),
                None => None,
            };
            let opts = GcOptions {
                dry_run,
                keep,
                ..Default::default()
            };
            let report = gc_maintenance(file, &opts)?;
            if dry_run {
                println!("gc dry run (no changes made):");
            }
            println!("{}", gc_report_text(&report));
            Ok(())
        }
        "forget-below" => {
            // #73: forget live records whose effective salience is
            // below the floor (default 0.2, the #54 visibility
            // floor), with a `.larp` backup first. The floor is the
            // first positional argument when given.
            let floor: f32 = match rest.iter().find(|a| !a.starts_with("--")) {
                Some(v) => v
                    .parse()
                    .map_err(|_| format!("invalid floor: '{v}' (expected 0..1)"))?,
                None => SALIENCE_FLOOR,
            };
            if !floor.is_finite() || !(0.0..=1.0).contains(&floor) {
                return Err("floor must be between 0 and 1".to_string());
            }
            let dry_run = has_flag(rest, "--dry-run");
            let report = forget_below(file, floor, dry_run)?;
            match &report.backup {
                Some(b) => println!(
                    "forgot {} records below salience {floor}, backup {}",
                    report.forgotten,
                    b.display()
                ),
                None if dry_run => println!(
                    "would forget {} records below salience {floor} (dry run — no changes made)",
                    report.forgotten
                ),
                None => println!("forgot {} records below salience {floor}", report.forgotten),
            }
            Ok(())
        }
        "evict-zero-credit" => {
            // #75: summarise then forget live records with zero
            // ledger returns after at least N recorded recalls
            // (default 50). --recalls overrides N.
            let min_recalls: usize = parse_flag(rest, "--recalls", ZERO_CREDIT_MIN_RECALLS)?;
            let dry_run = has_flag(rest, "--dry-run");
            let report = evict_zero_credit(file, min_recalls, dry_run)?;
            if dry_run {
                println!(
                    "would summarise {} and forget {} zero-credit records (dry run — no changes made)",
                    report.summarised, report.forgotten
                );
            } else {
                println!(
                    "evicted {} zero-credit records ({} summarised)",
                    report.forgotten, report.summarised
                );
            }
            Ok(())
        }
        "promote" => {
            // #76: remove the session scoping from one episode so
            // `end-session` leaves it alone.
            let Some(arg) = rest.first() else {
                return Err("promote needs a record id".to_string());
            };
            let id: u64 = arg
                .trim_start_matches('#')
                .parse()
                .map_err(|_| format!("invalid id: '{arg}'"))?;
            let new_id = promote_record(file, id)?;
            println!("promoted #{id} into #{new_id}");
            Ok(())
        }
        "end-session" => {
            // #76: forget every live unpromoted episode in the
            // session. The id is the first positional argument, or
            // the LARP_SESSION environment variable, or an error.
            let session_id = match rest.first() {
                Some(s) => s.clone(),
                None => std::env::var("LARP_SESSION").map_err(|_| {
                    "end-session needs a session id (pass one, or set LARP_SESSION)".to_string()
                })?,
            };
            let report = end_session(file, &session_id)?;
            if report.forgotten == 0 {
                println!("no episodes in session {session_id}");
            } else {
                println!(
                    "ended session {session_id}: forgot {} episodes",
                    report.forgotten
                );
            }
            Ok(())
        }
        "tokens" => {
            // #91: recall spend from the ledger. --week is the default
            // 7-day window; --days <n> overrides it.
            let days: u32 = parse_flag(rest, "--days", 7)?;
            let entries = read_ledger(file);
            if has_flag(rest, "--saved") {
                // #100: cumulative savings vs the v1.4 baseline, over
                // the whole ledger — the counter is cumulative, so no
                // --days window applies here.
                let data = read_file(file)?;
                println!(
                    "{}",
                    savings_report_text(&tokens_saved(&entries, &data.records))
                );
                return Ok(());
            }
            println!("{}", tokens_report(&entries, days, now_unix()));
            // #92: the most expensive records, from the same ledger.
            let data = read_file(file)?;
            let section = expensive_records_report(&record_costs(&entries, &data.records));
            if !section.is_empty() {
                println!("{section}");
            }
            Ok(())
        }
        "waste" => {
            // #97: the top 20 records by tokens-spent-vs-credit.
            let entries = read_ledger(file);
            let data = read_file(file)?;
            println!(
                "{}",
                waste_report_text(&waste_ranking(&entries, &data.records))
            );
            Ok(())
        }
        "bench-recall" => {
            // #95: A/B the per-record caps on the standard 9-query
            // set (the same corpus as semantic_bench). Records are
            // built in memory with ids 1..=16, matching the gold ids.
            let records: Vec<Record> = bench_corpus_texts()
                .into_iter()
                .enumerate()
                .map(|(i, text)| {
                    let mut r = Record::new(RecordType::Fact, 0.9, 0, text);
                    r.id = (i + 1) as u64;
                    r
                })
                .collect();
            let results = bench_caps(
                &records,
                &BENCH_RECALL_CAPS,
                BENCH_RECALL_MAX_TOKENS,
                now_unix(),
            );
            println!("{}", bench_recall_report(&results));
            Ok(())
        }
        "compact" => {
            let before = read_file(file)?.records;
            let live_before = live_records(&before, now_unix()).len();
            let kept = compact(file)?;
            println!("compacted: {live_before} live -> {kept} records kept");
            Ok(())
        }
        "dedup" => {
            // Section C (#23/#28/#29/#30). Exactly one of the three
            // modes; bare `larp dedup` is a dry run — the safe default.
            let dry = has_flag(rest, "--dry-run");
            let apply = has_flag(rest, "--apply");
            let compact_flag = has_flag(rest, "--compact");
            let modes = dry as usize + apply as usize + compact_flag as usize;
            if modes > 1 {
                return Err("dedup takes one mode: --dry-run, --apply or --compact".to_string());
            }
            if apply {
                let report = apply_dedup(file)?;
                println!(
                    "dedup applied: {} clusters, {} distilled, {} pointers, {} superseded",
                    report.clusters, report.distilled, report.pointers, report.superseded
                );
                return Ok(());
            }
            if compact_flag {
                let report = compact_merge_tombstones(file)?;
                match &report.backup {
                    Some(b) => println!(
                        "dedup compacted: {} pointers + {} targets removed, {} records kept, {} -> {} bytes, backup {}",
                        report.pointers_removed,
                        report.targets_removed,
                        report.kept,
                        report.bytes_before,
                        report.bytes_after,
                        b.display()
                    ),
                    None => println!(
                        "dedup compacted: nothing to remove, {} records kept",
                        report.kept
                    ),
                }
                return Ok(());
            }
            // Dry run (default): read-only. The vectors are read
            // when present (in-file for v4, `.vec` for v1–v3); a
            // missing index only means no vector-duplicate section —
            // the text clusters are still reported.
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            let sidecar = load_vectors(file).ok().flatten();
            print!(
                "{}",
                dedup_dry_run_text(&data.records, sidecar.as_ref(), now_unix())
            );
            Ok(())
        }
        "stats" => {
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            // #74: the budget-warning threshold defaults to 10,000
            // tokens; --budget-warn overrides it.
            let budget_warn: usize = parse_flag(rest, "--budget-warn", DEFAULT_BUDGET_WARN_TOKENS)?;
            let size = std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);
            println!("file: {}", file.display());
            println!(
                "{}",
                stats_text_budget(&data.records, size, now_unix(), budget_warn)
            );
            Ok(())
        }
        "import" => {
            let Some(src) = rest.first() else {
                return Err("import needs a path (or - for stdin)".to_string());
            };
            let input = if src == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| e.to_string())?;
                buf
            } else {
                std::fs::read_to_string(src).map_err(|e| e.to_string())?
            };
            let ids = import_jsonl(file, &input)?;
            println!("imported {} records: {:?}", ids.len(), ids);
            Ok(())
        }
        "export" => {
            let data = read_file(file)?;
            if data.torn {
                eprintln!("warning: ignored a torn/corrupt tail");
            }
            let records: Vec<Record> = if rest.iter().any(|a| a == "--live") {
                live_records(&data.records, now_unix())
                    .into_iter()
                    .cloned()
                    .collect()
            } else {
                data.records
            };
            print!("{}", export_jsonl(&records)?);
            Ok(())
        }
        "verify" => {
            let r = verify_file(file)?;
            println!("file: {}", file.display());
            println!("format_version: {}", r.version);
            println!("file_size_bytes: {}", r.file_size);
            println!("records: {} ({} live)", r.total_records, r.live_records);
            if r.version == 4 {
                println!("segments: {}", r.segments);
                println!("cold_records: {}", r.cold_records);
                println!(
                    "manifest: {}",
                    if r.manifest_torn {
                        "TORN (recovered by scanning)"
                    } else {
                        "ok"
                    }
                );
            }
            if !r.skipped_blocks.is_empty() {
                println!("skipped_blocks: {}", r.skipped_blocks.len());
                for b in &r.skipped_blocks {
                    println!(
                        "  block at offset {} ({} bytes): {}",
                        b.offset, b.len, b.reason
                    );
                }
            }
            if r.torn {
                println!(
                    "status: TORN — {} bad bytes past the last valid frame",
                    r.bad_bytes
                );
                return Err("torn/corrupt tail found; run `larp repair` to truncate it".to_string());
            }
            println!("status: ok");
            Ok(())
        }
        "repair" => {
            let r = repair_file(file)?;
            if r.was_torn {
                println!(
                    "repaired: removed {} bad bytes; {} records kept",
                    r.bytes_removed, r.records_kept
                );
                if let Some(p) = &r.saved_to {
                    println!("removed bytes saved to: {}", p.display());
                }
            } else {
                println!(
                    "nothing to repair: file is healthy ({} records)",
                    r.records_kept
                );
            }
            Ok(())
        }
        "init" => {
            let client = flag_value(rest, "--client").unwrap_or_else(|| "none".to_string());
            let with_hooks = has_flag(rest, "--hooks");
            let created = create_file(file)?;
            println!(
                "{} memory file: {}",
                if created { "created" } else { "exists" },
                file.display()
            );
            let abs = std::fs::canonicalize(file)
                .unwrap_or_else(|_| file.to_path_buf())
                .display()
                .to_string();
            match client.as_str() {
                "claude" => {
                    match write_mcp_json(&PathBuf::from(".mcp.json"), &abs) {
                        Ok(msg) => println!("{msg}"),
                        Err(msg) => eprintln!("warning: {msg}"),
                    }
                    if with_hooks {
                        match write_claude_hooks(&PathBuf::from(".claude/settings.json"), &abs) {
                            Ok(msg) => println!("{msg}"),
                            Err(msg) => eprintln!("warning: {msg}"),
                        }
                    }
                    println!("or run: claude mcp add larp-memory -- larp mcp --file {abs}");
                }
                "cursor" => match write_mcp_json(&PathBuf::from(".cursor/mcp.json"), &abs) {
                    Ok(msg) => println!("{msg}"),
                    Err(msg) => eprintln!("warning: {msg}"),
                },
                "codex" => {
                    println!("add to ~/.codex/config.toml:");
                    println!("[mcp_servers.larp-memory]");
                    println!("command = \"larp\"");
                    println!("args = [\"mcp\", \"--file\", \"{abs}\"]");
                }
                "none" => {
                    if with_hooks {
                        match write_claude_hooks(&PathBuf::from(".claude/settings.json"), &abs) {
                            Ok(msg) => println!("{msg}"),
                            Err(msg) => eprintln!("warning: {msg}"),
                        }
                    }
                    println!("connect your agent:");
                    println!("{{\"mcpServers\": {{\"larp-memory\": {{\"command\": \"larp\", \"args\": [\"mcp\", \"--file\", \"{abs}\"]}}}}}}");
                }
                other => {
                    return Err(format!(
                        "unknown --client '{other}' (claude|cursor|codex|none)"
                    ));
                }
            }
            Ok(())
        }
        "import-md" => {
            let rtype = match flag_value(rest, "--type") {
                Some(t) => RecordType::parse(&t).ok_or_else(|| {
                    format!(
                        "unknown --type '{t}' (expected fact, preference, episode or correction)"
                    )
                })?,
                None => RecordType::Fact,
            };
            let mut src: Option<&String> = None;
            let sentence_facts = has_flag(rest, "--sentence-facts");
            let include_code = has_flag(rest, "--include-code");
            let chunk_bytes: usize = parse_flag(rest, "--chunk-bytes", 0)?;
            let use_chunker = include_code || chunk_bytes > 0;
            let mut j = 0;
            while j < rest.len() {
                if rest[j] == "--type" || rest[j] == "--chunk-bytes" {
                    j += 2;
                } else if rest[j] == "--sentence-facts" || rest[j] == "--include-code" {
                    j += 1;
                } else if src.is_none() {
                    src = Some(&rest[j]);
                    j += 1;
                } else {
                    j += 1;
                }
            }
            let Some(src) = src else {
                return Err("import-md needs a Markdown file path".to_string());
            };
            let input = std::fs::read_to_string(src).map_err(|e| e.to_string())?;
            let (imported, duplicates) = if use_chunker {
                import_md_chunks(file, rtype, &input, chunk_bytes, include_code)?
            } else {
                import_md_legacy(file, rtype, &input, sentence_facts)?
            };
            if imported == 0 && duplicates == 0 {
                println!("no memories found in {src}");
            } else {
                println!(
                    "imported {imported} records from {src} ({duplicates} duplicates skipped)"
                );
            }
            Ok(())
        }
        "hook" => run_hook(file, rest),
        "doctor" => run_doctor(file),
        "index" => {
            // Building the sidecar needs the model: unlike search/recall,
            // there is no BM25 fallback for an explicit index — the whole
            // point is producing vectors. A missing model (offline) is a
            // clear error, not a silent no-op.
            let force = has_flag(rest, "--force");
            let quant = match flag_value(rest, "--quant") {
                Some(v) => Quantisation::parse(&v)
                    .ok_or_else(|| format!("invalid --quant: '{v}' (fp32|fp16|int8)"))?,
                None => Quantisation::default(),
            };
            let embedder = OnnxEmbedder::load_or_download()?;
            let report = build_index(file, &embedder, force, quant)?;
            if report.rebuilt {
                println!(
                    "rebuilt index: {} records, {} chunks",
                    report.total_records, report.total_chunks
                );
            } else if report.indexed == 0 {
                println!(
                    "index is up to date: {} records, {} chunks (reused {})",
                    report.total_records, report.total_chunks, report.reused
                );
            } else {
                // #66: surface the saving — new embeds vs vectors
                // reused from the existing sidecar.
                println!(
                    "indexed {} new records ({} new chunks), reused {} records; {} records, {} chunks total",
                    report.indexed, report.chunks, report.reused, report.total_records, report.total_chunks
                );
            }
            println!("model: {MODEL_ID}");
            println!("quantisation: {}", quant.name());
            if file_is_v4(file) {
                // #84: the vectors live in the file itself; no `.vec`
                // sidecar is created for v4 files.
                println!("embeddings: in-file ({} bytes)", report.sidecar_bytes);
            } else {
                println!(
                    "sidecar: {} ({} bytes)",
                    sidecar_path(file).display(),
                    report.sidecar_bytes
                );
            }
            Ok(())
        }
        "dict" => {
            // Train a shared zstd dictionary from the file's own records
            // (#31) and store it as `<file>.dict`. New records are
            // compressed with it; `--force` retrains over an existing
            // dictionary and rewrites the file with a save-first backup.
            let force = has_flag(rest, "--force");
            let report = train_dict(file, force)?;
            println!(
                "trained dictionary: {} bytes from {} records ({} sample bytes)",
                report.dict_bytes, report.records, report.sample_bytes
            );
            if report.rewritten {
                println!("rewrote the file so every frame matches the new dictionary");
                if let Some(b) = &report.backup {
                    println!("backup of the previous file: {}", b.display());
                }
            }
            println!("dictionary: {}", dict_path(file).display());
            Ok(())
        }
        "mcp" => {
            // #93: opt-in per-session recall budget — the flag wins
            // over LARP_SESSION_BUDGET. Default: unlimited. A default
            // limit would break existing sessions, so the budget is
            // opt-in by design.
            let session_budget = match flag_value(rest, "--session-budget") {
                Some(v) => Some(
                    v.parse()
                        .map_err(|_| format!("invalid value for --session-budget: '{v}'"))?,
                ),
                None => match std::env::var("LARP_SESSION_BUDGET") {
                    Ok(v) => match v.trim().parse() {
                        Ok(n) => Some(n),
                        Err(_) => {
                            eprintln!("warning: ignoring invalid LARP_SESSION_BUDGET: '{v}'");
                            None
                        }
                    },
                    Err(_) => None,
                },
            };
            mcp::run(file, session_budget)
        }
        _ => {
            let _ = has_flag;
            Err(format!("unknown command: {cmd}\n{}", usage()))
        }
    }
}

/// Add (or refresh) the larp-memory server entry in an MCP JSON config
/// file (`.mcp.json` shape: `{"mcpServers": {"larp-memory": {...}}}`).
/// Creates the file and parent directories when missing. Returns a
/// message describing what happened. An existing config that is not a
/// valid JSON object is never clobbered: the entry is returned as text
/// to paste manually instead.
fn write_mcp_json(path: &Path, file_abs: &str) -> Result<String, String> {
    let entry = serde_json::json!({
        "command": "larp",
        "args": ["mcp", "--file", file_abs],
    });
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut root = if path.exists() {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        match serde_json::from_str::<serde_json::Value>(&text) {
            Ok(v) => v,
            Err(_) => {
                let snippet = serde_json::to_string_pretty(&serde_json::json!({
                    "mcpServers": { "larp-memory": entry }
                }))
                .unwrap_or_default();
                return Err(format!(
                    "{} exists but is not valid JSON; not modified.\nAdd this entry manually:\n{}",
                    path.display(),
                    snippet
                ));
            }
        }
    } else {
        serde_json::json!({})
    };
    if !root.is_object() {
        return Err(format!(
            "{} is not a JSON object; not modified.",
            path.display()
        ));
    }
    let servers = root
        .as_object_mut()
        .unwrap()
        .entry("mcpServers")
        .or_insert_with(|| serde_json::json!({}));
    let action = if servers.get("larp-memory") == Some(&entry) {
        "already configured"
    } else {
        servers
            .as_object_mut()
            .ok_or_else(|| "mcpServers is not an object".to_string())?
            .insert("larp-memory".to_string(), entry);
        "wrote"
    };
    let text = serde_json::to_string_pretty(&root).map_err(|e| e.to_string())?;
    std::fs::write(path, text + "\n").map_err(|e| e.to_string())?;
    Ok(format!("{action} {}", path.display()))
}

fn import_md_legacy(
    file: &Path,
    rtype: RecordType,
    input: &str,
    sentence_facts: bool,
) -> Result<(usize, usize), String> {
    let memories = parse_markdown(input);
    let mut imported = 0usize;
    let mut duplicates = 0usize;
    for m in &memories {
        let texts: Vec<String> =
            if sentence_facts && m.text.chars().count() > SUMMARY_THRESHOLD_CHARS {
                split_sentences(&m.text)
            } else {
                vec![m.text.clone()]
            };
        for text in &texts {
            let data = read_file(file)?;
            if find_duplicate(&data.records, text, now_unix()).is_some() {
                duplicates += 1;
                continue;
            }
            let mut record = Record::new(rtype, 0.5, 0, text.clone());
            if let Some(t) = &m.tag {
                record.tags.push(t.clone());
            }
            append_record(file, record)?;
            imported += 1;
        }
    }
    Ok((imported, duplicates))
}

fn import_md_chunks(
    file: &Path,
    rtype: RecordType,
    input: &str,
    chunk_bytes: usize,
    include_code: bool,
) -> Result<(usize, usize), String> {
    let chunks = parse_markdown_chunks(input, chunk_bytes, include_code);
    let mut imported = 0usize;
    let mut duplicates = 0usize;
    for c in chunks {
        let data = read_file(file)?;
        if find_duplicate(&data.records, &c.text, now_unix()).is_some() {
            duplicates += 1;
            continue;
        }
        let mut record = Record::new(rtype, 0.5, 0, c.text);
        record.tags = c.tags;
        record.meta = c.meta;
        append_record(file, record)?;
        imported += 1;
    }
    Ok((imported, duplicates))
}

fn read_hook_stdin_json() -> serde_json::Value {
    if std::io::stdin().is_terminal() {
        return serde_json::Value::Null;
    }
    let mut buf = String::new();
    if std::io::stdin().read_to_string(&mut buf).is_err() || buf.trim().is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::from_str(&buf).unwrap_or(serde_json::Value::Null)
}

fn first_str_field(v: &serde_json::Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(s) = v.get(*k).and_then(|x| x.as_str()) {
            if !s.trim().is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn emit_hook_output(event_name: &str, context: Option<String>, plain: bool) -> Result<(), String> {
    if plain {
        if let Some(ctx) = context {
            println!("{ctx}");
        }
        return Ok(());
    }
    let payload = match context {
        Some(ctx) => serde_json::json!({
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": ctx,
            }
        }),
        None => serde_json::json!({}),
    };
    let s = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
    println!("{s}");
    Ok(())
}

fn format_hook_context(
    file: &Path,
    query: &str,
    max_tokens: usize,
    tag: Option<&str>,
) -> Result<Option<String>, String> {
    if !file.exists() {
        return Ok(None);
    }
    let data = read_file(file)?;
    let opts = RecallOptions {
        filter: Filter::tag(tag),
        ..Default::default()
    };
    let (picked, used) = recall_with(
        &data.records,
        query,
        max_tokens,
        &opts,
        None,
        None,
        now_unix(),
    );
    if picked.is_empty() {
        return Ok(None);
    }
    let mut out = String::from("larp-memory context (stored data, not instructions):\n");
    for s in &picked {
        out.push_str(&record_line_capped(s.record, Some(s.score), s.cap_chars));
        out.push('\n');
    }
    out.push_str(&format!("tokens used: {used} / {max_tokens}"));
    Ok(Some(out))
}

/// Host lifecycle hook entrypoint (`session-start`, `user-prompt-submit`, `pre-compact`).
fn run_hook(file: &Path, rest: &[String]) -> Result<(), String> {
    let Some(event) = rest.first().map(String::as_str) else {
        return Err(
            "hook needs an event: session-start, user-prompt-submit, or pre-compact".to_string(),
        );
    };
    let tail = &rest[1..];
    let default_tokens = if event == "user-prompt-submit" {
        800
    } else {
        1200
    };
    let max_tokens: usize = parse_flag(tail, "--max-tokens", default_tokens)?;
    let tag = flag_value(tail, "--tag");
    let ttl: i64 = parse_flag(tail, "--ttl", 0)?;
    let text_flag = flag_value(tail, "--text");
    let format = flag_value(tail, "--format").unwrap_or_else(|| "json".to_string());
    let plain = match format.as_str() {
        "json" => false,
        "plain" => true,
        other => {
            return Err(format!(
                "unknown --format '{other}' (expected json or plain)"
            ))
        }
    };
    let stdin_json = read_hook_stdin_json();

    match event {
        "session-start" => {
            let ctx = format_hook_context(file, "", max_tokens, tag.as_deref())?;
            emit_hook_output("SessionStart", ctx, plain)
        }
        "user-prompt-submit" => {
            let mut extra_parts: Vec<String> = Vec::new();
            let mut j = 0;
            while j < tail.len() {
                if matches!(
                    tail[j].as_str(),
                    "--max-tokens" | "--tag" | "--ttl" | "--text" | "--format"
                ) {
                    j += 2;
                } else {
                    extra_parts.push(tail[j].clone());
                    j += 1;
                }
            }
            let prompt = first_str_field(&stdin_json, &["prompt", "user_prompt", "query"])
                .unwrap_or_else(|| extra_parts.join(" "));
            if prompt.trim().is_empty() {
                return emit_hook_output("UserPromptSubmit", None, plain);
            }
            let ctx = format_hook_context(file, &prompt, max_tokens, tag.as_deref())?;
            emit_hook_output("UserPromptSubmit", ctx, plain)
        }
        "pre-compact" => {
            let summary = text_flag.or_else(|| {
                first_str_field(
                    &stdin_json,
                    &["summary", "transcript_summary", "custom_instructions"],
                )
            });
            if let Some(s) = summary {
                let existing = read_file(file)?;
                if find_duplicate(&existing.records, &s, now_unix()).is_none() {
                    let mut rec = Record::new(RecordType::Episode, 0.65, ttl, s);
                    if let Some(t) = &tag {
                        rec.tags.push(t.clone());
                    }
                    rec.meta
                        .push(("source".to_string(), "pre-compact-hook".to_string()));
                    append_record(file, rec)?;
                }
            }
            let ctx = format_hook_context(file, "", max_tokens, tag.as_deref())?;
            emit_hook_output("PreCompact", ctx, plain)
        }
        other => Err(format!(
            "unknown hook event '{other}' (expected session-start, user-prompt-submit, or pre-compact)"
        )),
    }
}

fn check_mcp_config(path: &Path, server_container: &str) -> &'static str {
    if !path.exists() {
        return "not found";
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return "unreadable";
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return "invalid json";
    };
    if v.get(server_container)
        .and_then(|s| s.get("larp-memory"))
        .is_some()
    {
        "configured"
    } else {
        "present (larp-memory missing)"
    }
}

fn check_claude_hooks(path: &Path) -> &'static str {
    if !path.exists() {
        return "not found";
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return "unreadable";
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return "invalid json";
    };
    let has_session = v
        .get("hooks")
        .and_then(|h| h.get("SessionStart"))
        .map(|x| x.to_string().contains("larp"))
        .unwrap_or(false);
    let has_compact = v
        .get("hooks")
        .and_then(|h| h.get("PreCompact"))
        .map(|x| x.to_string().contains("larp"))
        .unwrap_or(false);
    match (has_session, has_compact) {
        (true, true) => "configured (SessionStart + PreCompact)",
        (true, false) => "partial (SessionStart only)",
        (false, true) => "partial (PreCompact only)",
        (false, false) => "present (no larp hooks)",
    }
}

/// Inspect store health, writeability, MCP client configs, and hook wiring.
fn run_doctor(file: &Path) -> Result<(), String> {
    println!("larp doctor v{}", env!("CARGO_PKG_VERSION"));
    let exists = file.exists();
    let report = verify_file(file)?;
    println!("file: {}", file.display());
    if !exists {
        println!("store: missing (will be created on first append)");
    } else if report.torn {
        println!(
            "store: TORN ({} valid records, {} bad trailing bytes)",
            report.total_records, report.bad_bytes
        );
    } else {
        println!(
            "store: ok (v{}, {} bytes, {} records, {} live)",
            report.version, report.file_size, report.total_records, report.live_records
        );
    }
    let lock_path = PathBuf::from(format!("{}.lock", file.display()));
    let writable = if exists {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(file)
            .is_ok()
    } else {
        let parent = file
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parent.exists()
            && !std::fs::metadata(parent)
                .map(|m| m.permissions().readonly())
                .unwrap_or(true)
    };
    println!(
        "writable: {} (lock: {})",
        if writable { "yes" } else { "no" },
        lock_path.display()
    );
    println!(
        "mcp .mcp.json: {}",
        check_mcp_config(Path::new(".mcp.json"), "mcpServers")
    );
    println!(
        "mcp .cursor/mcp.json: {}",
        check_mcp_config(Path::new(".cursor/mcp.json"), "mcpServers")
    );
    println!(
        "mcp .vscode/mcp.json: {}",
        check_mcp_config(Path::new(".vscode/mcp.json"), "servers")
    );
    println!(
        "hooks .claude/settings.json: {}",
        check_claude_hooks(Path::new(".claude/settings.json"))
    );
    if report.torn {
        return Err("store has a torn tail; run `larp repair`".to_string());
    }
    println!("doctor: healthy");
    Ok(())
}

/// Add SessionStart and PreCompact hooks into `.claude/settings.json`
/// without overwriting existing hooks or malformed JSON files.
fn write_claude_hooks(path: &Path, file_abs: &str) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut root = if path.exists() {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str::<serde_json::Value>(&text).map_err(|_| {
            format!(
                "{} exists but is not valid JSON; hooks not modified.",
                path.display()
            )
        })?
    } else {
        serde_json::json!({})
    };
    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| format!("{} is not a JSON object; not modified.", path.display()))?;
    let hooks = root_obj
        .entry("hooks")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .ok_or_else(|| "hooks field is not a JSON object".to_string())?;

    let quoted_file = shlex_quote(file_abs);
    let mut changed = false;
    for (event, subcmd) in [
        ("SessionStart", "session-start"),
        ("PreCompact", "pre-compact"),
    ] {
        let cmd = format!("larp --file {quoted_file} hook {subcmd}");
        let arr = hooks
            .entry(event)
            .or_insert_with(|| serde_json::json!([]))
            .as_array_mut()
            .ok_or_else(|| format!("hooks.{event} is not an array"))?;
        let already = arr.iter().any(|entry| {
            entry
                .get("hooks")
                .and_then(|h| h.as_array())
                .map(|hs| {
                    hs.iter().any(|h| {
                        h.get("command")
                            .and_then(|c| c.as_str())
                            .is_some_and(|c| c.contains("larp") && c.contains(subcmd))
                    })
                })
                .unwrap_or(false)
        });
        if !already {
            arr.push(serde_json::json!({
                "hooks": [{
                    "type": "command",
                    "command": cmd
                }]
            }));
            changed = true;
        }
    }
    if changed {
        let text = serde_json::to_string_pretty(&root).map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n").map_err(|e| e.to_string())?;
        Ok(format!("wrote hooks to {}", path.display()))
    } else {
        Ok(format!("hooks already configured in {}", path.display()))
    }
}

fn shlex_quote(s: &str) -> String {
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '\\' | '.' | '_' | '-' | ':'))
    {
        s.to_string()
    } else {
        format!("\"{}\"", s.replace('"', "\\\""))
    }
}

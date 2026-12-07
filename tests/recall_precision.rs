//! Section B precision ranking (#11–#20).
//!
//! Lib-level tests use `recall_with` directly (deterministic, no
//! subprocess); CLI/MCP tests assert the flags end to end. Where a
//! test needs the embedding model it follows the same convention as
//! `recall_budget.rs`: run the model-dependent part only when a model
//! dir is configured here.

use larp_memory::v4::embedding_bytes;
use larp_memory::{
    append_record, best_chunk, mmr_reorder, now_unix, query_record_cap, read_file, recall_with,
    recency_factor, split_chunks, top_returned_ids, type_salience_multiplier, word_set_jaccard,
    Filter, RecallLedgerEntry, RecallOptions, Record, RecordType, MMR_LAMBDA_DEFAULT, PIN_BOOST,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-prec-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.ledger", p.display()));
    let _ = std::fs::remove_file(format!("{}.vec", p.display()));
    p
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

fn rec_at(rtype: RecordType, text: &str, salience: f32, ts: i64) -> Record {
    let mut r = Record::new(rtype, salience, 0, text.to_string());
    r.timestamp = ts;
    r
}

fn ledger_file(f: &Path) -> PathBuf {
    let mut s = f.to_path_buf().into_os_string();
    s.push(".ledger");
    PathBuf::from(s)
}

fn vec_file(f: &Path) -> PathBuf {
    let mut s = f.to_path_buf().into_os_string();
    s.push(".vec");
    PathBuf::from(s)
}

fn cli(f: &PathBuf, args: &[&str]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp"));
    cmd.arg("--file").arg(f).args(args);
    let out = cmd.output().unwrap();
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), s)
}

fn mcp(f: &PathBuf, calls: &[&str]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_larp"))
        .arg("--file")
        .arg(f)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = String::new();
    for (i, c) in calls.iter().enumerate() {
        input.push_str(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"tools/call\",\"params\":{c}}}\n",
            i + 1
        ));
    }
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| l.to_string())
        .collect()
}

/// The model dir holding tokenizer.json, if one is configured here
/// (`$LARP_MODEL_DIR`, else the cache dir); `None` when absent.
fn model_dir() -> Option<PathBuf> {
    let from_env = std::env::var("LARP_MODEL_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|d| d.join("tokenizer.json").is_file());
    if from_env.is_some() {
        return from_env;
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache").join("larp").join("models"))
        .filter(|d| d.join("tokenizer.json").is_file())
}

// ---------- #11 type-routed queries ----------

#[test]
fn type_routed_queries_work_as_documented() {
    // #11: one record per type sharing one term, so only the type
    // filter separates them. The routes are the ones the skill doc
    // teaches; the type filter itself is covered by
    // `recall_filters_by_type_and_tag` (recall_hygiene.rs).
    let f = tmpfile("routes");
    append_record(&f, rec(RecordType::Preference, "quokka likes tea", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Episode, "quokka happened tuesday", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "quokka is a marsupial", 0.9)).unwrap();
    append_record(
        &f,
        rec(RecordType::Correction, "quokka was mislabelled", 0.9),
    )
    .unwrap();
    let data = read_file(&f).unwrap();
    let route = |types: Vec<RecordType>| {
        let opts = RecallOptions {
            filter: Filter {
                types,
                ..Default::default()
            },
            ..Default::default()
        };
        let (picked, _) = recall_with(
            &data.records,
            "quokka",
            10_000,
            &opts,
            None,
            None,
            now_unix(),
        );
        picked.iter().map(|s| s.record.rtype).collect::<Vec<_>>()
    };
    // "what does the user like" -> preference; "what happened" ->
    // episode; "what is true / what was decided" -> fact; "what
    // changed / what was corrected" -> correction.
    assert_eq!(
        route(vec![RecordType::Preference]),
        vec![RecordType::Preference]
    );
    assert_eq!(route(vec![RecordType::Episode]), vec![RecordType::Episode]);
    assert_eq!(route(vec![RecordType::Fact]), vec![RecordType::Fact]);
    assert_eq!(
        route(vec![RecordType::Correction]),
        vec![RecordType::Correction]
    );
    // The skill doc teaches exactly these routes.
    let doc = std::fs::read_to_string(format!(
        "{}/skills/larp-memory/SKILL.md",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    assert!(doc.contains("types=[preference]"), "{doc}");
    assert!(doc.contains("types=[episode]"), "{doc}");
    assert!(doc.contains("types=[fact]"), "{doc}");
    assert!(doc.contains("types=[correction]"), "{doc}");
    let _ = std::fs::remove_file(&f);
}

// ---------- #12 recency-weighted salience ----------

#[test]
fn recency_boost_prefers_recent_over_older_higher_salience() {
    // #12: 1.0 + 0.5 * exp(-age_days / 30): age 0 -> 1.5x, 30 days ->
    // ~1.18x, 90 days -> ~1.02x.
    let now = now_unix();
    assert!((recency_factor(now, now) - 1.5).abs() < 1e-9);
    assert!((recency_factor(now - 30 * 86_400, now) - 1.1839).abs() < 1e-3);
    assert!((recency_factor(now - 90 * 86_400, now) - 1.0249).abs() < 1e-3);

    // Same BM25 (same structure, one shared term), so salience decides
    // without the flag: the 90-day-old record at 0.9 beats the fresh
    // one at 0.7. With the flag the fresh record's 1.5x beats the old
    // record's ~1.02x (0.7 * 1.5 > 0.9 * 1.02).
    let f = tmpfile("recency");
    append_record(
        &f,
        rec_at(RecordType::Fact, "rust alpha", 0.9, now - 90 * 86_400),
    )
    .unwrap();
    append_record(&f, rec_at(RecordType::Fact, "rust beta", 0.7, now)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "rust",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now,
    );
    assert_eq!(
        plain[0].record.id, 1,
        "without the flag the older record wins"
    );
    assert_eq!(plain[1].record.id, 2);
    let opts = RecallOptions {
        recency_boost: true,
        ..Default::default()
    };
    let (boosted, _) = recall_with(&data.records, "rust", 10_000, &opts, None, None, now);
    assert_eq!(
        boosted[0].record.id, 2,
        "with the flag the recent record wins"
    );
    assert_eq!(boosted[1].record.id, 1);
    let _ = std::fs::remove_file(&f);

    // Episodes are skipped by the boost (their recency already lives
    // in the type decay): same order and same scores with/without.
    let f = tmpfile("recency-ep");
    append_record(
        &f,
        rec_at(RecordType::Episode, "rust alpha", 0.9, now - 90 * 86_400),
    )
    .unwrap();
    append_record(&f, rec_at(RecordType::Episode, "rust beta", 0.7, now)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "rust",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now,
    );
    let (boosted, _) = recall_with(&data.records, "rust", 10_000, &opts, None, None, now);
    assert_eq!(plain[0].record.id, boosted[0].record.id);
    assert_eq!(plain[1].record.id, boosted[1].record.id);
    assert!((plain[0].score - boosted[0].score).abs() < 1e-12);
    assert!((plain[1].score - boosted[1].score).abs() < 1e-12);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn recency_boost_flag_on_cli() {
    // All records are fresh here, so the flag multiplies every score by
    // ~1.5x and the order is unchanged — this pins the flag wiring and
    // the factor, not the reordering (the lib test above does that).
    let f = tmpfile("recency-cli");
    append_record(&f, rec(RecordType::Fact, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust beta", 0.7)).unwrap();
    let (_, plain) = cli(&f, &["recall", "rust"]);
    let (_, boosted) = cli(&f, &["recall", "--recency-boost", "rust"]);
    let score = |out: &str| {
        out.lines()
            .next()
            .unwrap()
            .split("score=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    let ratio = score(&boosted) / score(&plain);
    assert!(
        (ratio - 1.5).abs() < 0.05,
        "plain={plain} boosted={boosted}"
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #13 negative filters ----------

#[test]
fn exclude_type_and_tag_drop_records_before_ranking() {
    // #13: excluded types/tags never reach the budget.
    let f = tmpfile("exclude");
    let mut a = rec(RecordType::Fact, "rust alpha", 0.9);
    a.tags = vec!["work".into()];
    append_record(&f, a).unwrap();
    let mut b = rec(RecordType::Episode, "rust beta", 0.9);
    b.tags = vec!["work".into()];
    append_record(&f, b).unwrap();
    let mut c = rec(RecordType::Fact, "rust gamma", 0.9);
    c.tags = vec!["personal".into()];
    append_record(&f, c).unwrap();
    let data = read_file(&f).unwrap();
    let ids = |opts: &RecallOptions| {
        let (picked, _) = recall_with(&data.records, "rust", 10_000, opts, None, None, now_unix());
        picked.iter().map(|s| s.record.id).collect::<Vec<_>>()
    };
    // Excluding episodes drops the episode from a fact lookup.
    let opts = RecallOptions {
        filter: Filter {
            exclude_types: vec![RecordType::Episode],
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(ids(&opts), vec![1, 3]);
    // Excluding a tag drops every record carrying it.
    let opts = RecallOptions {
        filter: Filter {
            exclude_tags: vec!["work".into()],
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(ids(&opts), vec![3]);
    // Excluding everything returns nothing.
    let opts = RecallOptions {
        filter: Filter {
            exclude_types: vec![
                RecordType::Fact,
                RecordType::Preference,
                RecordType::Episode,
                RecordType::Correction,
            ],
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(ids(&opts).is_empty());
    // Exclusion wins over inclusion: types=[fact] + exclude fact is empty.
    let opts = RecallOptions {
        filter: Filter {
            types: vec![RecordType::Fact],
            exclude_types: vec![RecordType::Fact],
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(ids(&opts).is_empty());
    let _ = std::fs::remove_file(&f);
}

#[test]
fn exclude_flags_on_cli_and_mcp() {
    let f = tmpfile("exclude-cli");
    let mut a = rec(RecordType::Fact, "rust alpha", 0.9);
    a.tags = vec!["work".into()];
    append_record(&f, a).unwrap();
    let mut b = rec(RecordType::Episode, "rust beta", 0.9);
    b.tags = vec!["work".into()];
    append_record(&f, b).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust gamma", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["recall", "--exclude-type", "episode", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("rust alpha") && out.contains("rust gamma"),
        "{out}"
    );
    assert!(!out.contains("rust beta"), "{out}");
    let (ok, out) = cli(&f, &["recall", "--exclude-tag", "work", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("rust gamma") && !out.contains("rust alpha"),
        "{out}"
    );
    assert!(!out.contains("rust beta"), "{out}");
    let (_, out) = cli(&f, &["recall", "--exclude-type", "bogus", "rust"]);
    assert!(out.contains("unknown --exclude-type"), "{out}");
    let (_, out) = cli(
        &f,
        &[
            "recall",
            "--exclude-type",
            "fact",
            "--exclude-type",
            "episode",
            "--exclude-type",
            "preference",
            "--exclude-type",
            "correction",
            "rust",
        ],
    );
    assert!(out.contains(", 0 records"), "{out}");
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust","exclude_types":["episode"]}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","exclude_tags":["work"]}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","exclude_types":["fact","preference","episode","correction"]}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","exclude_types":["bogus"]}}"#,
        ],
    );
    assert_eq!(out.len(), 4, "{out:?}");
    assert!(
        out[0].contains("rust alpha") && !out[0].contains("rust beta"),
        "{}",
        out[0]
    );
    assert!(
        out[1].contains("rust gamma") && !out[1].contains("rust alpha"),
        "{}",
        out[1]
    );
    assert!(out[2].contains("no memories found"), "{}", out[2]);
    assert!(out[3].contains("unknown type"), "{}", out[3]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #14 diversity (MMR) ----------

#[test]
fn word_set_jaccard_matches_find_duplicate_measure() {
    assert!((word_set_jaccard("rust programming", "rust programming") - 1.0).abs() < 1e-12);
    assert!(
        (word_set_jaccard("rust programming alpha", "rust programming beta") - 0.5).abs() < 1e-12
    );
    assert!((word_set_jaccard("a b c", "d e f") - 0.0).abs() < 1e-12);
    assert!((word_set_jaccard("", "") - 1.0).abs() < 1e-12);
    assert!((word_set_jaccard("a", "") - 0.0).abs() < 1e-12);
    // Case-insensitive, whole-word: "rust" does not match "trust".
    assert!((word_set_jaccard("Rust", "rust") - 1.0).abs() < 1e-12);
    assert!((word_set_jaccard("rust", "trust") - 0.0).abs() < 1e-12);
}

#[test]
fn mmr_puts_the_diverse_record_second() {
    // #14: r1 and r2 are near-duplicates (Jaccard 0.75), r3 is diverse
    // (Jaccard 0.4 with r1). Without MMR the duplicate is second; with
    // MMR (lambda 0.65) the diverse record is second and the duplicate
    // drops to third. The set is unchanged, only the order moves.
    let f = tmpfile("mmr");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust programming alpha beta", 0.85),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust programming omega theta", 0.8),
    )
    .unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        plain.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![1, 2, 3],
        "without MMR the duplicate is second"
    );
    let opts = RecallOptions {
        mmr: true,
        mmr_lambda: MMR_LAMBDA_DEFAULT,
        ..Default::default()
    };
    let (diverse, _) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        diverse.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![1, 3, 2],
        "with MMR the diverse record is second"
    );
    // Lambda 1.0 is pure relevance: the MMR order is the plain order.
    let opts = RecallOptions {
        mmr: true,
        mmr_lambda: 1.0,
        ..Default::default()
    };
    let (pure, _) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        pure.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    // The helper itself: one record is a no-op, and the tally is
    // untouched by re-ordering.
    let (picked, used) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    let reordered = mmr_reorder(picked, MMR_LAMBDA_DEFAULT);
    assert_eq!(reordered.iter().map(|s| s.cost_tokens).sum::<usize>(), used);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn mmr_flag_on_cli() {
    let f = tmpfile("mmr-cli");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust programming alpha beta", 0.85),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust programming omega theta", 0.8),
    )
    .unwrap();
    let (_, plain) = cli(&f, &["recall", "rust programming"]);
    let plain_order: Vec<&str> = plain.lines().take(3).collect();
    assert!(plain_order[1].contains("beta"), "{plain}");
    let (_, mmr) = cli(&f, &["recall", "--mmr", "rust programming"]);
    let mmr_order: Vec<&str> = mmr.lines().take(3).collect();
    assert!(mmr_order[1].contains("omega"), "{mmr}");
    assert!(mmr_order[2].contains("beta"), "{mmr}");
    let (_, out) = cli(&f, &["recall", "--mmr", "--mmr-lambda", "2", "rust"]);
    assert!(
        out.contains("--mmr-lambda must be between 0 and 1"),
        "{out}"
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #15 chunk-level recall ----------

/// One block of the long test record: a single sentence of ~140 common
/// words. Two blocks never fit in one 256-token chunk under either
/// token measure (exact or chars/4), so a chunk holds at most two
/// blocks — and the middle block can never share a chunk with the
/// first or last block, whatever the packing.
fn block(marker: &str, words: usize, extra: &str) -> String {
    const FILLER: [&str; 16] = [
        "red", "blue", "green", "tall", "fast", "slow", "warm", "cold", "soft", "hard", "long",
        "wide", "deep", "high", "near", "far",
    ];
    let mut s = format!("{marker} ");
    for i in 0..words {
        s.push_str(FILLER[i % FILLER.len()]);
        s.push(' ');
    }
    s.push_str(extra);
    s.push('.');
    s
}

fn long_record_text() -> String {
    [
        block("BLOCKONE", 140, ""),
        block("BLOCKTWO", 140, ""),
        block("BLOCKTHREE", 140, "quarktarget needleword"),
        block("BLOCKFOUR", 140, ""),
        block("BLOCKFIVE", 140, ""),
    ]
    .join("\n")
}

fn tokens_used(out: &str) -> usize {
    out.lines()
        .find(|l| l.contains("tokens used:"))
        .unwrap()
        .split("tokens used:")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn split_chunks_respects_sentences_and_never_splits_words() {
    // #15: a short text is one chunk; the long record splits into one
    // chunk per block; joining the chunks' words gives back the
    // original words (nothing is split mid-word or lost).
    assert_eq!(split_chunks("short one"), vec!["short one".to_string()]);
    let text = long_record_text();
    let chunks = split_chunks(&text);
    assert!(chunks.len() >= 2, "long record splits: {chunks:?}");
    assert!(chunks.iter().any(|c| c.contains("quarktarget")));
    // No chunk holds the first and last blocks together (a chunk holds
    // at most two blocks), so the best chunk cannot contain both.
    assert!(!chunks
        .iter()
        .any(|c| c.contains("BLOCKONE") && c.contains("BLOCKFIVE")));
    let orig_words: Vec<String> = text.split_whitespace().map(|w| w.to_string()).collect();
    let chunk_words: Vec<String> = chunks
        .iter()
        .flat_map(|c| c.split_whitespace().map(|w| w.to_string()))
        .collect();
    assert_eq!(chunk_words, orig_words, "no word split or lost");
    // The best chunk for the query is the one holding the query term —
    // never the first or last block.
    let best = best_chunk(&text, "quarktarget", now_unix());
    assert!(best.text.contains("needleword"));
    assert!(!best.text.contains("BLOCKONE") && !best.text.contains("BLOCKFIVE"));
    assert_eq!(best.total, chunks.len());
    // A query matching nothing still returns the first chunk.
    let first = best_chunk(&text, "zzzqqq", now_unix());
    assert_eq!(first.index, 1);
    assert!(first.text.contains("BLOCKONE"));
}

#[test]
fn chunk_recall_returns_only_the_best_chunk() {
    // #15: the query terms sit in the 3rd block; the recall shows only
    // that chunk (marked), not the other blocks, and budgets only the
    // chunk's tokens. `get` still returns the whole record.
    let f = tmpfile("chunk");
    let text = long_record_text();
    append_record(&f, rec(RecordType::Fact, &text, 0.9)).unwrap();
    let (ok, whole) = cli(
        &f,
        &["recall", "--full", "--max-tokens", "10000", "quarktarget"],
    );
    assert!(ok, "{whole}");
    assert!(
        whole.contains("BLOCKONE") && whole.contains("BLOCKFIVE"),
        "{whole}"
    );
    assert!(!whole.contains("[chunk"), "{whole}");
    let (ok, out) = cli(
        &f,
        &["recall", "--max-tokens", "10000", "--chunk", "quarktarget"],
    );
    assert!(ok, "{out}");
    assert!(
        out.contains("quarktarget") && out.contains("needleword"),
        "{out}"
    );
    assert!(out.contains("[chunk "), "{out}");
    assert!(
        !out.contains("BLOCKONE") && !out.contains("BLOCKFIVE"),
        "{out}"
    );
    // The budget counts only the chunk: far under the whole record.
    assert!(
        tokens_used(&out) < tokens_used(&whole),
        "chunk recall budgets the chunk only:\n{out}\nvs\n{whole}"
    );
    // A short record is unaffected: no chunk marker.
    append_record(&f, rec(RecordType::Fact, "rust is fast", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["recall", "--chunk", "rust"]);
    assert!(ok, "{out}");
    assert!(out.contains("rust is fast"), "{out}");
    assert!(!out.contains("[chunk"), "{out}");
    // `get` still returns the whole long record.
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("BLOCKONE") && out.contains("BLOCKFIVE"),
        "{out}"
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #16 two-pass recall ----------

#[test]
fn two_pass_recall_skips_the_semantic_leg_on_a_bm25_hit() {
    // #16: on a keyword query BM25 finds the record, so no vector
    // index is built and the result equals the BM25-only recall.
    // (v4: the index lives in the file, so "no index" means zero
    // in-file embedding bytes, not a missing `.vec` file.)
    let f = tmpfile("twopass");
    for text in [
        "client will not pay the outstanding invoice",
        "prefers rust",
        "home base is Ottawa",
    ] {
        assert!(cli(&f, &["append", text]).0);
    }
    assert_eq!(embedding_bytes(&f), 0);
    let (ok, plain) = cli(&f, &["recall", "outstanding invoice"]);
    assert!(ok, "{plain}");
    assert!(plain.contains("outstanding invoice"), "{plain}");
    let (ok, out) = cli(
        &f,
        &["recall", "--semantic", "--two-pass", "outstanding invoice"],
    );
    assert!(ok, "{out}");
    assert_eq!(out, plain, "two-pass with a BM25 hit == BM25-only recall");
    assert_eq!(
        embedding_bytes(&f),
        0,
        "two-pass must not build the index on a BM25 hit"
    );
    let (_, out) = cli(&f, &["recall", "--two-pass", "outstanding invoice"]);
    assert!(out.contains("--two-pass needs --semantic"), "{out}");
    // On a paraphrase BM25 misses, the semantic leg runs and finds it
    // (and the in-file index appears). Needs the model; without one
    // the leg cannot run, so this half is skipped there.
    if model_dir().is_some() {
        let (ok, out) = cli(&f, &["recall", "--semantic", "--two-pass", "unpaid bill"]);
        assert!(ok, "{out}");
        assert!(out.contains("outstanding invoice"), "{out}");
        assert!(
            embedding_bytes(&f) > 0,
            "semantic leg must index on a BM25 miss"
        );
    }
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
    let _ = std::fs::remove_file(vec_file(&f));
}

// ---------- #17 score floor (shares #5's mechanism) ----------

#[test]
fn score_floor_applies_on_the_mcp_path() {
    // #17: the floor is #5's mechanism, not a second one — this test
    // pins it on the MCP path (the #5 test is CLI-side). Two records
    // sharing one term score 0.205 / 0.114 (BM25 x salience x the
    // fact's 1.25x per-type multiplier, #18), so a floor of 0.12 keeps
    // only the first, even with budget remaining.
    let f = tmpfile("floor-mcp");
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"rust alpha","type":"fact","salience":0.9}}"#,
            r#"{"name":"remember","arguments":{"text":"rust beta","type":"fact","salience":0.5}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","score_floor":0.12}}"#,
            // The hybrid leg is floored the same way — the floor lives
            // in the budget fill, which both legs share — but on the
            // hybrid scale: RRF-fused scores are ~0.015 here, ~10x
            // smaller than BM25 scores, so the floor must be set on
            // that scale (0.01 keeps the first, drops the second).
            r#"{"name":"recall","arguments":{"query":"rust","semantic":true,"score_floor":0.01}}"#,
        ],
    );
    assert_eq!(out.len(), 4, "{out:?}");
    assert!(
        out[2].contains("rust alpha") && !out[2].contains("rust beta"),
        "{}",
        out[2]
    );
    assert!(out[2].contains(", 1 records"), "{}", out[2]);
    // The hybrid leg (semantic) is floored the same way: the floor
    // lives in the budget fill, which both legs share.
    assert!(
        out[3].contains("rust alpha") && !out[3].contains("rust beta"),
        "{}",
        out[3]
    );
    assert!(out[3].contains(", 1 records"), "{}", out[3]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #18 per-type salience defaults ----------

#[test]
fn per_type_salience_orders_correction_fact_preference_episode() {
    // #18: at equal BM25 score the order is correction > fact >
    // preference > episode.
    assert_eq!(type_salience_multiplier(RecordType::Correction), 1.5);
    assert_eq!(type_salience_multiplier(RecordType::Fact), 1.25);
    assert_eq!(type_salience_multiplier(RecordType::Preference), 1.1);
    assert_eq!(type_salience_multiplier(RecordType::Episode), 1.0);
    let f = tmpfile("type-order");
    // Appended in reverse order, so the ranking must come from the
    // multiplier, not file order.
    append_record(&f, rec(RecordType::Episode, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Preference, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Correction, "rust alpha", 0.9)).unwrap();
    let data = read_file(&f).unwrap();
    // A 3-word query (cap 5, #20) so all four records fit the fill.
    let (picked, _) = recall_with(
        &data.records,
        "rust alpha beta",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        picked.iter().map(|s| s.record.rtype).collect::<Vec<_>>(),
        vec![
            RecordType::Correction,
            RecordType::Fact,
            RecordType::Preference,
            RecordType::Episode,
        ]
    );
    // The same order on an empty query (salience ranking, no BM25).
    let (picked, _) = recall_with(
        &data.records,
        "",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        picked.iter().map(|s| s.record.rtype).collect::<Vec<_>>(),
        vec![
            RecordType::Correction,
            RecordType::Fact,
            RecordType::Preference,
            RecordType::Episode,
        ]
    );
    let _ = std::fs::remove_file(&f);
}

// ---------- #19 golden-record pinning ----------

#[test]
fn top_returned_ids_ranks_by_count_then_id() {
    // #19: most returns first; ties break by lowest id.
    let entry = |ids: Vec<u64>| RecallLedgerEntry {
        ts: 1_700_000_000,
        query: "q".to_string(),
        max_tokens: 2000,
        tokens_used: 10,
        records: ids.len(),
        types: BTreeMap::new(),
        record_ids: ids,
        file_stat: None,
    };
    let entries = vec![entry(vec![2, 1]), entry(vec![2]), entry(vec![3, 2])];
    assert_eq!(top_returned_ids(&entries, 2), vec![2, 1]);
    assert_eq!(top_returned_ids(&entries, 5), vec![2, 1, 3]);
    assert!(top_returned_ids(&[], 5).is_empty());
    assert_eq!(PIN_BOOST, 1.25);
}

#[test]
fn pin_boost_lifts_pinned_record_and_stops_early_when_it_covers() {
    // #19: record 2 is pinned. Without the flag the order is 1, 2, 3;
    // with it, 2 is boosted first and — because it covers every query
    // term — the fill stops there, returning only record 2.
    let f = tmpfile("pin");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming beta", 0.8)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming gamma", 0.7)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        plain.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    let opts = RecallOptions {
        pin_ids: vec![2],
        ..Default::default()
    };
    let (pinned, _) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        pinned.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![2],
        "pinned record first, and the fill stops once it covers the query"
    );
    // An empty query has no terms, so pinning never stops early — but
    // the boost still lifts the pinned record first.
    let (pinned, _) = recall_with(&data.records, "", 10_000, &opts, None, None, now_unix());
    assert_eq!(
        pinned.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![2, 1, 3]
    );
    let _ = std::fs::remove_file(&f);
}

#[test]
fn pin_top_flag_on_cli_reads_the_ledger() {
    // #19 end to end: three recalls of "beta" return only record 2, so
    // the ledger's most-returned id is 2. A later --pin-top recall of
    // "rust programming" returns only record 2; without the flag it
    // returns all three, in salience order.
    let f = tmpfile("pin-cli");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming beta", 0.8)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming gamma", 0.7)).unwrap();
    for _ in 0..3 {
        let (ok, out) = cli(&f, &["recall", "beta"]);
        assert!(ok, "{out}");
        assert!(out.contains(", 1 records"), "{out}");
    }
    let (ok, out) = cli(&f, &["recall", "--pin-top", "rust programming"]);
    assert!(ok, "{out}");
    assert!(out.contains("rust programming beta"), "{out}");
    assert!(!out.contains("alpha") && !out.contains("gamma"), "{out}");
    assert!(out.contains(", 1 records"), "{out}");
    let (ok, out) = cli(&f, &["recall", "rust programming"]);
    assert!(ok, "{out}");
    assert!(out.contains(", 3 records"), "{out}");
    assert!(out.lines().next().unwrap().contains("alpha"), "{out}");
    // An empty ledger pins nothing: same order as a plain recall.
    let g = tmpfile("pin-empty");
    append_record(&g, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&g, rec(RecordType::Fact, "rust programming beta", 0.8)).unwrap();
    append_record(&g, rec(RecordType::Fact, "rust programming gamma", 0.7)).unwrap();
    let (ok, pinned) = cli(&g, &["recall", "--pin-top", "rust programming"]);
    assert!(ok, "{pinned}");
    let (ok, plain) = cli(&g, &["recall", "rust programming"]);
    assert!(ok, "{plain}");
    assert_eq!(pinned, plain, "empty ledger: pinning is a no-op");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
    let _ = std::fs::remove_file(&g);
    let _ = std::fs::remove_file(ledger_file(&g));
}

// ---------- #20 query-length-aware k ----------

#[test]
fn query_record_cap_thresholds() {
    // #20: 1-2 words -> at most 3 records; 3-6 words -> at most 5;
    // more than 6 words, or an empty query, -> budget only.
    assert_eq!(query_record_cap("rust"), Some(3));
    assert_eq!(query_record_cap("rust programming"), Some(3));
    assert_eq!(query_record_cap("one two three rust"), Some(5));
    assert_eq!(query_record_cap("one two three four five rust"), Some(5));
    assert_eq!(query_record_cap("one two three four five six rust"), None);
    assert_eq!(query_record_cap(""), None);
}

#[test]
fn short_queries_pick_fewer_records_by_default() {
    // #20: 10 matching records, budget 10000. A 1-word query returns
    // at most 3, a 4-word query at most 5, a 7-word query all 10, and
    // an empty query all 10.
    let f = tmpfile("kcap");
    for i in 0..10 {
        append_record(&f, rec(RecordType::Fact, &format!("rust common{i}"), 0.9)).unwrap();
    }
    let data = read_file(&f).unwrap();
    let count = |query: &str| {
        let (picked, _) = recall_with(
            &data.records,
            query,
            10_000,
            &RecallOptions::default(),
            None,
            None,
            now_unix(),
        );
        picked.len()
    };
    assert_eq!(count("rust"), 3);
    assert_eq!(count("one two three rust"), 5);
    assert_eq!(count("one two three four five six rust"), 10);
    assert_eq!(count(""), 10);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn query_length_cap_on_cli() {
    let f = tmpfile("kcap-cli");
    for i in 0..10 {
        append_record(&f, rec(RecordType::Fact, &format!("rust common{i}"), 0.9)).unwrap();
    }
    let (_, out) = cli(&f, &["recall", "rust"]);
    assert!(out.contains(", 3 records"), "{out}");
    let (_, out) = cli(&f, &["recall", "one two three four five six rust"]);
    assert!(out.contains(", 10 records"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

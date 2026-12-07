//! Section E summarisation & distillation (#41–#50).
//!
//! Everything under test here is extractive/deterministic: first
//! sentences, medoid sentences, keyword heuristics — no model call.
//! CLI tests use the built binary; lib tests call the library
//! directly (timestamps are set by hand for the aged cases).

use larp_memory::{
    append_ledger_entry, append_record, forget_marker, ledger_file_stat, live_records, meta_value,
    now_unix, qa_cache_ids, read_file, visible_records, RecallLedgerEntry, Record, RecordType,
    META_EXTRACTED_FROM, META_LEAD, META_TLDR,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-sum-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.ledger", p.display()));
    p
}

fn ledger_file(f: &Path) -> PathBuf {
    PathBuf::from(format!("{}.ledger", f.display()))
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

/// CLI run, stdout and stderr merged (the convention of the other
/// test files).
fn cli(f: &PathBuf, args: &[&str]) -> (bool, String) {
    let (ok, out, err) = cli_split(f, args);
    (ok, format!("{out}{err}"))
}

/// CLI run with stdout and stderr kept apart (#50 needs stderr).
fn cli_split(f: &PathBuf, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_larp"))
        .arg("--file")
        .arg(f)
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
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
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

fn long_episode_text() -> String {
    format!(
        "Alpha meeting opened the quarter. Beta numbers were reviewed in detail. {} TAILMARKER-ZULU end of notes.",
        "Filler sentence about the roadmap and the launch plan and the hiring pipeline and the budget review. ".repeat(4)
    )
}

fn long_fact_text() -> String {
    format!(
        "The quarterly pricing decision was to keep the starter tier free for the first year and revisit it after the onboarding funnel stabilised and churn settled. SECOND-SENTENCE-MARKER follows here in the second sentence. {}",
        "Filler sentence about the pricing page and the onboarding flow and the invoice template. ".repeat(4)
    )
}

// ---------- #41 auto-summarise long episodes at write time ----------

#[test]
fn long_episode_gets_a_lead_and_recall_shows_it() {
    let f = tmpfile("lead");
    let text = long_episode_text();
    assert!(text.chars().count() > 500, "fixture must clear 500 chars");
    append_record(&f, rec(RecordType::Episode, &text, 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    let r = &data.records[0];
    assert_eq!(
        meta_value(r, META_LEAD),
        Some("Alpha meeting opened the quarter. Beta numbers were reviewed in detail."),
        "lead is the first two sentences: {r:?}"
    );
    // The lead is what recall returns: both lead sentences appear,
    // the tail marker never does.
    let (ok, out) = cli(&f, &["recall", "alpha"]);
    assert!(ok, "{out}");
    assert!(out.contains("Alpha meeting opened"), "{out}");
    assert!(out.contains("Beta numbers were reviewed"), "{out}");
    assert!(!out.contains("TAILMARKER-ZULU"), "{out}");
    // `get` still returns the full text.
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok && out.contains("TAILMARKER-ZULU"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn short_episode_gets_no_lead_and_mcp_remember_gets_one_too() {
    let f = tmpfile("lead-short");
    append_record(&f, rec(RecordType::Episode, "Short episode text.", 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(meta_value(&data.records[0], META_LEAD), None);
    assert_eq!(meta_value(&data.records[0], META_TLDR), None);
    // The shared append path means MCP remember gets a lead too.
    let text = long_episode_text();
    let out = mcp(
        &f,
        &[
            &format!(r#"{{"name":"remember","arguments":{{"text":"{text}","type":"episode"}}}}"#),
            r#"{"name":"recall","arguments":{"query":"alpha"}}"#,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[0].starts_with("stored #"), "{}", out[0]);
    assert!(out[1].contains("Alpha meeting opened"), "{}", out[1]);
    assert!(!out[1].contains("TAILMARKER-ZULU"), "{}", out[1]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #46 TL;DR field ----------

#[test]
fn long_fact_gets_a_tldr_and_recall_shows_it() {
    let f = tmpfile("tldr");
    let text = long_fact_text();
    assert!(text.chars().count() > 500, "fixture must clear 500 chars");
    append_record(&f, rec(RecordType::Fact, &text, 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    let r = &data.records[0];
    let tldr = meta_value(r, META_TLDR).expect("long fact gets a tldr");
    assert!(tldr.chars().count() <= 120, "tldr is cut to 120 chars");
    assert!(
        tldr.starts_with("The quarterly pricing decision was to keep the starter tier free"),
        "{tldr}"
    );
    // Recall shows the TL;DR, not the second sentence's marker.
    let (ok, out) = cli(&f, &["recall", "pricing"]);
    assert!(ok, "{out}");
    assert!(out.contains("The quarterly pricing decision"), "{out}");
    assert!(!out.contains("SECOND-SENTENCE-MARKER"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn explicit_tldr_is_used_verbatim_on_cli_and_mcp() {
    let f = tmpfile("tldr-explicit");
    let text = long_fact_text();
    let (ok, out) = cli(
        &f,
        &[
            "append",
            "--type",
            "fact",
            "--tldr",
            "custom one-liner",
            &text,
        ],
    );
    assert!(ok, "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(
        meta_value(&data.records[0], META_TLDR),
        Some("custom one-liner")
    );
    let (ok, out) = cli(&f, &["recall", "pricing"]);
    assert!(ok && out.contains("custom one-liner"), "{out}");
    // MCP `tldr` argument: same verbatim behaviour.
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"mcp long fact about rust macros and the borrow checker and lifetimes and traits and generics and modules and crates and cargo and rustfmt and clippy and docs and tests and benchmarks and profiling and more words to clear five hundred characters in total for this record yes indeed.","type":"fact","tldr":"mcp custom tldr"}}"#,
            r#"{"name":"recall","arguments":{"query":"macros"}}"#,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[1].contains("mcp custom tldr"), "{}", out[1]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #42 rolling session summaries ----------

#[test]
fn summarise_session_folds_five_episodes_into_one() {
    let f = tmpfile("session");
    let topics = [
        ("roadmap", "The team then debated the invoice template, the retry logic, and the onboarding funnel for an hour in exhaustive detail."),
        ("pricing", "Priya walked through the quarterly numbers, the churn report, and the trial conversion funnel in exhaustive detail."),
        ("hiring", "Marco described the interview loop, the take-home exercise, and the onboarding buddy plan in exhaustive detail."),
        ("launch", "Sam traced the flaky integration test, the backoff timer, and the connection pool race in exhaustive detail."),
        ("budget", "The group agreed to rehearse the rollback plan before the production database migration in exhaustive detail."),
    ];
    for (i, (topic, detail)) in topics.iter().enumerate() {
        let n = i + 1;
        let text = format!("Session {n} opened with the {topic} review. {detail}");
        assert!(
            cli(
                &f,
                &["append", "--type", "episode", "--tag", "sprint", &text]
            )
            .0,
            "append {n}"
        );
    }
    let (ok, out) = cli(&f, &["summarise-session", "--tag", "sprint"]);
    assert!(ok, "{out}");
    assert!(out.contains("summarised 5 episodes into #6"), "{out}");
    // Recall returns the summary, not the 5 blow-by-blow episodes.
    let (ok, out) = cli(&f, &["recall", "--full", "--max-tokens", "10000"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("Session 1 opened with the roadmap review"),
        "{out}"
    );
    assert!(
        out.contains("Session 5 opened with the budget review"),
        "{out}"
    );
    assert!(!out.contains("invoice template"), "{out}");
    assert!(out.contains(", 1 records"), "{out}");
    // The 5 sources are superseded but still readable via `get`.
    let (ok, out) = cli(&f, &["get", "3"]);
    assert!(ok, "{out}");
    assert!(out.contains("interview loop"), "{out}");
    assert!(out.contains("(superseded or expired)"), "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(visible_records(&data.records, now_unix()).len(), 1);
    assert_eq!(data.records.len(), 11, "5 sources + summary + 5 pointers");
    // No matching episodes: a no-op with a clear message, nothing written.
    let before = read_file(&f).unwrap().records.len();
    let (ok, out) = cli(&f, &["summarise-session", "--tag", "no-such-tag"]);
    assert!(ok, "{out}");
    assert!(out.contains("no matching episodes to summarise"), "{out}");
    assert_eq!(read_file(&f).unwrap().records.len(), before);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #43 salience-decayed summarisation ----------

fn aged_episode(f: &Path, text: &str, salience: f32, days_old: i64) {
    let mut r = rec(RecordType::Episode, text, salience);
    r.timestamp = now_unix() - days_old * 86_400;
    append_record(f, r).unwrap();
}

#[test]
fn summarise_aged_replaces_only_old_low_salience_episodes() {
    let f = tmpfile("aged");
    // Old (100 days) + low salience 0.5 -> effective ~0.23 < 0.3: summarised.
    aged_episode(
        &f,
        "Old low episode opened the quarter. Old low episode continued with the roadmap. Old low episode went on about the invoice template and the retry logic at length.",
        0.5,
        100,
    );
    // Old (100 days) + high salience 0.9 -> effective ~0.42: untouched.
    aged_episode(
        &f,
        "Old high episode opened the quarter. Old high episode continued with the roadmap.",
        0.9,
        100,
    );
    // Recent + low salience 0.2 -> effective 0.2 but not old: untouched.
    // (0.2 is the #54 floor: below it a record is hidden from
    // `visible_records` entirely, so the "untouched" records here sit
    // exactly at the floor.)
    aged_episode(
        &f,
        "Recent low episode opened the quarter. Recent low episode continued.",
        0.2,
        0,
    );
    // Old low-salience FACT: not an episode, untouched.
    // (0.3, not 0.2: a 100-day-old fact decays on the 365-day
    // half-life (#72), so at 0.2 its effective salience ~0.165 would
    // fall below the #54 floor and hide it from `visible_records`
    // entirely — the "untouched" records here must stay visible.)
    let mut fact = rec(
        RecordType::Fact,
        "Old low fact about the pricing page. Old low fact continued.",
        0.3,
    );
    fact.timestamp = now_unix() - 100 * 86_400;
    append_record(&f, fact).unwrap();
    let (ok, out) = cli(&f, &["summarise-aged"]);
    assert!(ok, "{out}");
    assert!(out.contains("summarised 1 aged episodes"), "{out}");
    let data = read_file(&f).unwrap();
    let live = visible_records(&data.records, now_unix());
    assert_eq!(live.len(), 4, "1 summary + 3 untouched: {live:?}");
    let summary = live
        .iter()
        .find(|r| r.rtype == RecordType::Correction)
        .expect("summary correction is live");
    assert_eq!(
        summary.text,
        "Old low episode opened the quarter. Old low episode continued with the roadmap."
    );
    assert_eq!(summary.supersedes, 1);
    // A second run is a no-op: the summary is a correction, not an episode.
    let (ok, out) = cli(&f, &["summarise-aged"]);
    assert!(ok, "{out}");
    assert!(out.contains("summarised 0 aged episodes"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #44 preference extraction ----------

#[test]
fn extract_preferences_mines_preferences_and_ignores_the_rest() {
    let f = tmpfile("prefs");
    append_record(
        &f,
        rec(
            RecordType::Episode,
            "The user prefers tea over coffee in the morning. The meeting ran long after that.",
            0.5,
        ),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Episode,
            "I always take the stairs. The lift was out of order again.",
            0.5,
        ),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Episode,
            "The server restarted at noon. The logs showed a timeout.",
            0.5,
        ),
    )
    .unwrap();
    // Non-preference uses of the same words: a question, a simile,
    // and "never" with no subject pronoun — none may false-positive.
    append_record(
        &f,
        rec(
            RecordType::Episode,
            "What does the new cafe look like? It looks like rain today. The weather is never predictable.",
            0.5,
        ),
    )
    .unwrap();
    let (ok, out) = cli(&f, &["extract-preferences"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("extracted 2 preferences from 4 episodes"),
        "{out}"
    );
    let data = read_file(&f).unwrap();
    let prefs: Vec<&Record> = data
        .records
        .iter()
        .filter(|r| r.rtype == RecordType::Preference)
        .collect();
    assert_eq!(prefs.len(), 2);
    assert!(
        prefs
            .iter()
            .any(|r| r.text.contains("prefers tea over coffee")
                && meta_value(r, META_EXTRACTED_FROM) == Some("1")),
        "{prefs:?}"
    );
    assert!(
        prefs
            .iter()
            .any(|r| r.text.contains("I always take the stairs")),
        "{prefs:?}"
    );
    // Extraction ADDS records: the source episodes stay live.
    assert_eq!(live_records(&data.records, now_unix()).len(), 6);
    // A second run extracts nothing new (already mined).
    let (ok, out) = cli(&f, &["extract-preferences"]);
    assert!(ok, "{out}");
    assert!(out.contains("extracted 0 preferences"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #45 sentence-level facts on import ----------

#[test]
fn import_md_sentence_facts_splits_long_blocks_only() {
    let dir = std::env::temp_dir();
    let md = dir.join(format!("larp-sum-import-{}.md", std::process::id()));
    let long_block = "Alpha sentence about the rust borrow checker and lifetimes and traits and generics and modules and crates and cargo and rustfmt and clippy and docs. Beta sentence about the pricing page and the onboarding funnel and the invoice template and the quarterly planning session and the call to action. Gamma sentence about the database migration runbook and the production tables and zero downtime and the rollback rehearsal and the on-call rotation. Delta sentence about the flight to Ahmedabad and the quarterly planning session and API rate limits and the departure lounge and the layover. Epsilon sentence about the flaky integration test and the race condition in the retry logic and the backoff timer and the connection pool.".to_string();
    assert!(
        long_block.chars().count() > 500,
        "long block must clear 500"
    );
    std::fs::write(&md, format!("{long_block}\n\nShort block here.\n")).unwrap();
    // With the flag: one record per sentence of the long block.
    let f = tmpfile("import-sent");
    let (ok, out) = cli(&f, &["import-md", "--sentence-facts", md.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 6 records"), "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 6);
    assert!(
        data.records
            .iter()
            .any(|r| r.text.starts_with("Alpha sentence")),
        "{:?}",
        data.records
    );
    // Without the flag: one record per block, unchanged.
    let g = tmpfile("import-block");
    let (ok, out) = cli(&g, &["import-md", md.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 2 records"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&g);
    let _ = std::fs::remove_file(&md);
    let _ = std::fs::remove_file(ledger_file(&f));
    let _ = std::fs::remove_file(ledger_file(&g));
}

// ---------- #47 summarise-then-recall (CLI half) ----------

#[test]
fn cli_recall_is_summary_first_and_full_shows_the_whole_record() {
    let f = tmpfile("summfirst");
    let text = long_fact_text();
    append_record(&f, rec(RecordType::Fact, &text, 0.9)).unwrap();
    // Default: the summary only — the tail marker never appears.
    let (ok, out) = cli(&f, &["recall", "pricing"]);
    assert!(ok, "{out}");
    assert!(out.contains("The quarterly pricing decision"), "{out}");
    assert!(!out.contains("SECOND-SENTENCE-MARKER"), "{out}");
    // --full: the whole record, as before.
    let (ok, out) = cli(&f, &["recall", "--full", "pricing"]);
    assert!(ok, "{out}");
    assert!(out.contains("SECOND-SENTENCE-MARKER"), "{out}");
    // The recall -> get flow works end to end on the CLI.
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok && out.contains("SECOND-SENTENCE-MARKER"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #48 summarisation as a `sleep` step ----------

#[test]
fn sleep_summarises_and_merges_then_is_a_noop() {
    let f = tmpfile("sleep");
    aged_episode(
        &f,
        "Old low episode opened the quarter. Old low episode continued with the roadmap. Old low episode went on about the invoice template and the retry logic at length.",
        0.5,
        100,
    );
    // A 3-record near-duplicate cluster (20-word sentences, one word
    // different each: Jaccard 19/21 ~= 0.905).
    let base = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango.";
    for variant in [
        base.to_string(),
        base.replace("tango.", "uniform."),
        base.replace("tango.", "victor."),
    ] {
        append_record(&f, rec(RecordType::Fact, &variant, 0.5)).unwrap();
    }
    let (ok, out) = cli(&f, &["sleep"]);
    assert!(ok, "{out}");
    assert!(out.contains("summarised 1 aged episodes"), "{out}");
    assert!(out.contains("merged 1 clusters"), "{out}");
    assert!(out.contains("tokens per recall"), "{out}");
    let count_after_first = read_file(&f).unwrap().records.len();
    // Second run: nothing left to summarise or merge.
    let (ok, out) = cli(&f, &["sleep"]);
    assert!(ok, "{out}");
    assert!(out.contains("summarised 0 aged episodes"), "{out}");
    assert!(out.contains("merged 0 clusters"), "{out}");
    assert_eq!(read_file(&f).unwrap().records.len(), count_after_first);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #49 question-answering cache ----------

#[test]
fn qa_cache_returns_the_earlier_answer_across_processes_until_the_file_changes() {
    let f = tmpfile("qacache");
    assert!(
        cli(
            &f,
            &["append", "--type", "fact", "rust is the systems language"]
        )
        .0
    );
    assert!(
        cli(
            &f,
            &["append", "--type", "fact", "rust macros are powerful"]
        )
        .0
    );
    // First recall seeds the ledger (no --qa-cache yet).
    let (ok, first) = cli(&f, &["recall", "rust"]);
    assert!(ok, "{first}");
    assert!(!first.contains("(from earlier recall)"), "{first}");
    // Second recall, a NEW process, with --qa-cache: the cached answer.
    let (ok, second) = cli(&f, &["recall", "--qa-cache", "rust"]);
    assert!(ok, "{second}");
    assert!(second.contains("(from earlier recall)"), "{second}");
    assert!(second.contains("rust is the systems language"), "{second}");
    assert!(second.contains("rust macros are powerful"), "{second}");
    // A new relevant record changes the file: the cache is bypassed.
    assert!(
        cli(
            &f,
            &["append", "--type", "fact", "rust async runtimes compared"]
        )
        .0
    );
    let (ok, third) = cli(&f, &["recall", "--qa-cache", "rust"]);
    assert!(ok, "{third}");
    assert!(!third.contains("(from earlier recall)"), "{third}");
    assert!(third.contains("rust async runtimes compared"), "{third}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn qa_cache_skips_a_superseded_id() {
    // Liveness is defence in depth: the stat check alone cannot catch
    // a superseded id, so the lookup checks liveness too. Craft the
    // ledger entry by hand with the CURRENT file stat so only the
    // liveness check can reject it.
    let f = tmpfile("qalive");
    append_record(&f, rec(RecordType::Fact, "rust is fast", 0.5)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust is safe", 0.5)).unwrap();
    append_record(&f, forget_marker(1)).unwrap();
    let (mtime, len) = ledger_file_stat(&f);
    let entry = RecallLedgerEntry {
        ts: now_unix(),
        query: "q-bad".to_string(),
        max_tokens: 500,
        tokens_used: 10,
        records: 2,
        types: BTreeMap::new(),
        record_ids: vec![1, 2],
        file_stat: Some((mtime, len)),
    };
    append_ledger_entry(&f, &entry).unwrap();
    assert_eq!(qa_cache_ids(&f, "q-bad", now_unix()), None);
    let good = RecallLedgerEntry {
        query: "q-good".to_string(),
        record_ids: vec![2],
        ..entry
    };
    append_ledger_entry(&f, &good).unwrap();
    assert_eq!(qa_cache_ids(&f, "q-good", now_unix()), Some(vec![2]));
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #50 soft cap on episode length at remember time ----------

#[test]
fn long_episode_warns_on_stderr_but_still_stores() {
    let f = tmpfile("warn");
    let long = format!(
        "Episode opening sentence. {}",
        "Filler sentence about the roadmap. ".repeat(80)
    );
    assert!(long.chars().count() > 2000, "fixture must clear 2000 chars");
    let (ok, stdout, stderr) = cli_split(&f, &["append", "--type", "episode", &long]);
    assert!(ok, "{stdout}{stderr}");
    assert!(stdout.contains("appended #1"), "{stdout}");
    assert!(stderr.contains("warning"), "{stderr}");
    assert!(stderr.contains("2000"), "{stderr}");
    assert!(stderr.contains("summaris"), "{stderr}");
    assert_eq!(read_file(&f).unwrap().records.len(), 1, "still stored");
    // A short episode prints nothing on stderr.
    let (ok, _, stderr) = cli_split(&f, &["append", "--type", "episode", "Short episode."]);
    assert!(ok, "{stderr}");
    assert!(stderr.is_empty(), "short episode must not warn: {stderr}");
    // The MCP reply stays exactly `stored #<id>`.
    let mcp_long = format!(
        "MCP episode opening sentence. {}",
        "Another filler sentence about the quarterly review. ".repeat(80)
    );
    let out = mcp(
        &f,
        &[&format!(
            r#"{{"name":"remember","arguments":{{"text":"{mcp_long}","type":"episode"}}}}"#
        )],
    );
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!(
        out[0], "stored #3",
        "MCP reply is exactly the id: {}",
        out[0]
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

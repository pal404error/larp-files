//! Section H eviction, TTL & lifecycle (#72–#80).
//!
//! CLI tests use the built binary; lib tests call the library
//! directly (timestamps are set by hand for the aged cases).

use larp_memory::{
    append_ledger_entry, append_record, decay_half_life_days, effective_salience, full_recall_cost,
    live_records, meta_value, now_unix, read_archives, read_file, recall, search, visible_records,
    RecallLedgerEntry, Record, RecordType, META_SESSION,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-gc-{name}-{}.larp", std::process::id()));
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

fn rec_at(rtype: RecordType, text: &str, salience: f32, days_old: i64) -> Record {
    let mut r = rec(rtype, text, salience);
    r.timestamp = now_unix() - days_old * 86_400;
    r
}

/// CLI run, stdout and stderr merged.
fn cli(f: &PathBuf, args: &[&str]) -> (bool, String) {
    let (ok, out, _err) = cli_env(f, args, &[]);
    (ok, out)
}

/// CLI run with extra environment variables (for LARP_SESSION).
fn cli_env(f: &PathBuf, args: &[&str], envs: &[(&str, &str)]) -> (bool, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp"));
    cmd.arg("--file").arg(f).args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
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

/// Sibling `.larp` files of `f` whose name starts with `prefix`
/// (e.g. the `.forgotten-<ts>.larp` backup or the
/// `.archive-<date>.larp` file). The `.larp` suffix matters: a
/// `write_file` lock file (`<archive>.lock`) is not an archive.
fn siblings(f: &Path, prefix: &str) -> Vec<PathBuf> {
    let name = f.file_name().unwrap().to_str().unwrap().to_string();
    let dir = f.parent().unwrap();
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Some(n) = e.file_name().to_str() {
                if n.starts_with(&format!("{name}.{prefix}")) && n.ends_with(".larp") {
                    out.push(e.path());
                }
            }
        }
    }
    out.sort();
    out
}

fn cleanup(f: &PathBuf) {
    let _ = std::fs::remove_file(f);
    let _ = std::fs::remove_file(ledger_file(f));
    for extra in siblings(f, "forgotten-")
        .into_iter()
        .chain(siblings(f, "archive-"))
        .chain(siblings(f, "compacted-"))
    {
        let _ = std::fs::remove_file(extra);
    }
}

// ---------- #72 salience decay for all types ----------

#[test]
fn decay_half_lives_are_documented_per_type() {
    assert_eq!(decay_half_life_days(RecordType::Episode), Some(90.0));
    assert_eq!(decay_half_life_days(RecordType::Fact), Some(365.0));
    assert_eq!(decay_half_life_days(RecordType::Preference), Some(365.0));
    // Corrections NEVER decay: they are authoritative.
    assert_eq!(decay_half_life_days(RecordType::Correction), None);
}

#[test]
fn old_fact_decays_but_old_correction_does_not() {
    let now = now_unix();
    let old_fact = rec_at(RecordType::Fact, "old fact about rust", 0.9, 400);
    let old_correction = rec_at(
        RecordType::Correction,
        "old correction about rust",
        0.9,
        400,
    );
    let old_episode = rec_at(RecordType::Episode, "old episode about rust", 0.9, 400);
    // Correction: no decay at all. (Epsilon 1e-6, not 1e-9: the
    // stored salience is an f32, so 0.9f32 as f64 is 0.89999997….)
    assert!((effective_salience(&old_correction, now) - 0.9).abs() < 1e-6);
    // Fact: 400 days on a 365-day half-life.
    let expected_fact = 0.9 * 0.5f64.powf(400.0 / 365.0);
    assert!((effective_salience(&old_fact, now) - expected_fact).abs() < 1e-6);
    // Episode: 400 days on a 90-day half-life — nearly gone.
    let expected_episode = 0.9 * 0.5f64.powf(400.0 / 90.0);
    assert!((effective_salience(&old_episode, now) - expected_episode).abs() < 1e-6);
    assert!(effective_salience(&old_episode, now) < effective_salience(&old_fact, now));
}

#[test]
fn old_fact_ranks_below_fresh_fact_at_equal_salience() {
    let f = tmpfile("decay-rank");
    append_record(&f, rec_at(RecordType::Fact, "rust alpha", 0.9, 400)).unwrap();
    append_record(&f, rec_at(RecordType::Fact, "rust alpha", 0.9, 0)).unwrap();
    let data = read_file(&f).unwrap();
    let hits = search(&data.records, "rust alpha", now_unix());
    assert_eq!(hits.len(), 2);
    // Identical text, identical stored salience: the fresh record
    // wins on the decay multiplier alone.
    assert_eq!(hits[0].record.id, 2);
    assert_eq!(hits[1].record.id, 1);
    cleanup(&f);
}

#[test]
fn decayed_fact_falls_below_floor_and_leaves_recall() {
    let f = tmpfile("decay-floor");
    // 0.5 at 500 days on a 365-day half-life: ~0.193 < 0.2 floor.
    append_record(
        &f,
        rec_at(RecordType::Fact, "stale fact about rust", 0.5, 500),
    )
    .unwrap();
    // 0.5 at 400 days: ~0.234, still above the floor.
    append_record(
        &f,
        rec_at(RecordType::Fact, "ageing fact about rust", 0.5, 400),
    )
    .unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    let visible: Vec<u64> = visible_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![2], "the 500-day fact decayed below the floor");
    let (picked, _) = recall(&data.records, "rust", 1000, now);
    assert_eq!(
        picked.iter().map(|s| s.record.id).collect::<Vec<_>>(),
        vec![2]
    );
    cleanup(&f);
}

// ---------- #73 auto-forget below a salience floor ----------

#[test]
fn forget_below_forgets_sub_floor_and_backs_up() {
    let f = tmpfile("forget-below");
    append_record(
        &f,
        rec(RecordType::Fact, "dreg below the floor about rust", 0.1),
    )
    .unwrap();
    // Decayed below the floor: 0.5 at 500 days is ~0.193.
    append_record(
        &f,
        rec_at(RecordType::Fact, "stale fact about rust", 0.5, 500),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "keeper fact about rust", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["forget-below"]);
    assert!(ok, "{out}");
    assert!(out.contains("forgot 2 records below salience 0.2"), "{out}");
    // The backup exists, reads back as a valid .larp file, and holds
    // exactly the two forgotten records.
    let backups = siblings(&f, "forgotten-");
    assert_eq!(backups.len(), 1, "one backup file");
    assert!(backups[0].extension().map(|e| e == "larp").unwrap_or(false));
    let saved = read_file(&backups[0]).unwrap();
    assert!(!saved.torn);
    let mut texts: Vec<&str> = saved.records.iter().map(|r| r.text.as_str()).collect();
    texts.sort_unstable();
    assert_eq!(
        texts,
        vec!["dreg below the floor about rust", "stale fact about rust"]
    );
    // The main file: only the keeper is visible; the forgotten two
    // are hidden from recall and list, kept only as markers.
    let data = read_file(&f).unwrap();
    let visible: Vec<u64> = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![3]);
    let markers = data.records.iter().filter(|r| r.is_forget_marker()).count();
    assert_eq!(markers, 2);
    let (ok, out) = cli(&f, &["forget-below"]);
    assert!(ok, "{out}");
    assert!(out.contains("forgot 0 records"), "{out}");
    cleanup(&f);
}

#[test]
fn forget_below_dry_run_changes_nothing() {
    let f = tmpfile("forget-below-dry");
    append_record(
        &f,
        rec(RecordType::Fact, "dreg below the floor about rust", 0.1),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "keeper fact about rust", 0.9)).unwrap();
    let before = std::fs::read(&f).unwrap();
    let (ok, out) = cli(&f, &["forget-below", "--dry-run"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("would forget 1 records below salience 0.2"),
        "{out}"
    );
    assert!(out.contains("dry run"), "{out}");
    assert_eq!(std::fs::read(&f).unwrap(), before, "dry run writes nothing");
    assert!(
        siblings(&f, "forgotten-").is_empty(),
        "dry run writes no backup"
    );
    cleanup(&f);
}

#[test]
fn forget_below_explicit_floor() {
    let f = tmpfile("forget-below-floor");
    append_record(&f, rec(RecordType::Fact, "middling fact about rust", 0.5)).unwrap();
    append_record(&f, rec(RecordType::Fact, "keeper fact about rust", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["forget-below", "0.6"]);
    assert!(ok, "{out}");
    assert!(out.contains("forgot 1 records below salience 0.6"), "{out}");
    let data = read_file(&f).unwrap();
    let visible: Vec<u64> = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![2]);
    cleanup(&f);
}

// ---------- #74 file-level budget warning ----------

#[test]
fn full_recall_cost_is_sum_of_live_token_estimates() {
    let f = tmpfile("full-cost");
    append_record(&f, rec(RecordType::Fact, "keeper one about rust", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "keeper two about rust", 0.9)).unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "dreg below the floor about rust", 0.1),
    )
    .unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    // Only the two visible records count; the dreg does not.
    let expected: usize = visible_records(&data.records, now)
        .iter()
        .map(|r| r.est_tokens())
        .sum();
    assert_eq!(full_recall_cost(&data.records, now), expected);
    assert!(expected > 0);
    cleanup(&f);
}

#[test]
fn stats_warns_over_threshold_and_not_under() {
    let f = tmpfile("budget-warn");
    // Three ~17500-char records: ~4150 tokens each by exact count,
    // ~12450 total — over the 10000 default threshold. (The exact
    // count is lower than chars/4 on this repetitive filler, so the
    // fixture is sized with margin; #82 stores the exact count.)
    for i in 0..3 {
        let text = format!(
            "Long budget fact number {i} about rust programming. {}",
            "filler sentence about the roadmap and the launch plan. ".repeat(320)
        );
        append_record(&f, rec(RecordType::Fact, &text, 0.9)).unwrap();
    }
    let cost = full_recall_cost(&read_file(&f).unwrap().records, now_unix());
    assert!(
        cost > 10_000,
        "fixture must clear the default threshold: {cost}"
    );
    let (ok, out) = cli(&f, &["stats"]);
    assert!(ok, "{out}");
    assert!(
        out.contains(&format!(
            "budget warning: full recall would cost {cost} tokens (over 10000)"
        )),
        "{out}"
    );
    // A higher threshold silences it.
    let (ok, out) = cli(&f, &["stats", "--budget-warn", "20000"]);
    assert!(ok, "{out}");
    assert!(!out.contains("budget warning"), "{out}");
    // A small file earns no warning at the default threshold.
    let g = tmpfile("budget-warn-small");
    append_record(&g, rec(RecordType::Fact, "small fact about rust", 0.9)).unwrap();
    let (ok, out) = cli(&g, &["stats"]);
    assert!(ok, "{out}");
    assert!(!out.contains("budget warning"), "{out}");
    // MCP stats: the same warning, and the threshold argument works.
    let replies = mcp(
        &f,
        &[
            r#"{"name":"stats","arguments":{"budget_warn":1}}"#,
            r#"{"name":"stats","arguments":{"budget_warn":20000}}"#,
        ],
    );
    assert!(
        replies[0].contains(&format!(
            "budget warning: full recall would cost {cost} tokens (over 1)"
        )),
        "{}",
        replies[0]
    );
    assert!(!replies[1].contains("budget warning"), "{}", replies[1]);
    cleanup(&f);
    cleanup(&g);
}

// ---------- #75 TRACE credit drives eviction ----------

fn write_ledger_returns(f: &Path, returned_id: u64, n: usize) {
    let now = now_unix();
    for _ in 0..n {
        append_ledger_entry(
            f,
            &RecallLedgerEntry {
                ts: now,
                query: "rust".to_string(),
                max_tokens: 1000,
                tokens_used: 10,
                records: 1,
                types: BTreeMap::new(),
                record_ids: vec![returned_id],
                file_stat: None,
            },
        )
        .unwrap();
    }
}

fn zero_credit_fixture(name: &str) -> PathBuf {
    let f = tmpfile(name);
    append_record(
        &f,
        rec(
            RecordType::Fact,
            "Alpha returned fact opened the ledger. Alpha returned fact continued with the roadmap. Alpha returned fact went on about the invoice template at length.",
            0.9,
        ),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Fact,
            "Bravo unreturned fact opened the ledger. Bravo unreturned fact continued with the roadmap. Bravo unreturned fact went on about the invoice template at length.",
            0.9,
        ),
    )
    .unwrap();
    f
}

#[test]
fn evict_zero_credit_summarises_and_forgets_only_the_unreturned() {
    let f = zero_credit_fixture("zero-credit");
    // 50 recalls, all returning #1; #2 never returned.
    write_ledger_returns(&f, 1, 50);
    let (ok, out) = cli(&f, &["evict-zero-credit"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("evicted 1 zero-credit records (1 summarised)"),
        "{out}"
    );
    let data = read_file(&f).unwrap();
    let now = now_unix();
    // #1 untouched and live.
    assert!(live_records(&data.records, now).iter().any(|r| r.id == 1));
    // #2 forgotten: not live.
    assert!(!live_records(&data.records, now).iter().any(|r| r.id == 2));
    // Its summary is live: a correction superseding #2 with the
    // first two sentences of #2's text.
    let summary = live_records(&data.records, now)
        .into_iter()
        .find(|r| r.supersedes == 2)
        .expect("summary correction is live");
    assert_eq!(summary.rtype, RecordType::Correction);
    assert_eq!(
        summary.text,
        "Bravo unreturned fact opened the ledger. Bravo unreturned fact continued with the roadmap."
    );
    assert_eq!(meta_value(summary, "larp.kind"), Some("summary"));
    // A second run is a no-op: the summary is a correction (never a
    // candidate) and #2 is already forgotten.
    let (ok, out) = cli(&f, &["evict-zero-credit"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("evicted 0 zero-credit records (0 summarised)"),
        "{out}"
    );
    cleanup(&f);
}

#[test]
fn evict_zero_credit_short_ledger_evicts_nothing() {
    let f = zero_credit_fixture("zero-credit-short");
    write_ledger_returns(&f, 1, 3);
    let before = std::fs::read(&f).unwrap();
    let (ok, out) = cli(&f, &["evict-zero-credit"]);
    assert!(ok, "{out}");
    assert!(out.contains("evicted 0 zero-credit records"), "{out}");
    assert_eq!(
        std::fs::read(&f).unwrap(),
        before,
        "short ledger: no changes"
    );
    cleanup(&f);
}

#[test]
fn evict_zero_credit_dry_run_changes_nothing() {
    let f = zero_credit_fixture("zero-credit-dry");
    write_ledger_returns(&f, 1, 50);
    let before = std::fs::read(&f).unwrap();
    let (ok, out) = cli(&f, &["evict-zero-credit", "--dry-run"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("would summarise 1 and forget 1 zero-credit records"),
        "{out}"
    );
    assert_eq!(std::fs::read(&f).unwrap(), before, "dry run writes nothing");
    cleanup(&f);
}

// ---------- #76 session-scoped episodes ----------

#[test]
fn session_episodes_expire_unless_promoted() {
    let f = tmpfile("session");
    // Two episodes in session S.
    let (ok, out) = cli(
        &f,
        &[
            "remember",
            "--type",
            "episode",
            "--session",
            "S",
            "first session episode about the launch",
        ],
    );
    assert!(ok, "{out}");
    let (ok, out) = cli(
        &f,
        &[
            "remember",
            "--type",
            "episode",
            "--session",
            "S",
            "second session episode about the launch",
        ],
    );
    assert!(ok, "{out}");
    // One episode in S, then promoted.
    let (ok, out) = cli(
        &f,
        &[
            "remember",
            "--type",
            "episode",
            "--session",
            "S",
            "promoted session episode about the launch",
        ],
    );
    assert!(ok, "{out}");
    let data = read_file(&f).unwrap();
    let promoted_id = data
        .records
        .iter()
        .find(|r| r.text.contains("promoted session episode"))
        .unwrap()
        .id;
    let (ok, out) = cli(&f, &["promote", &promoted_id.to_string()]);
    assert!(ok, "{out}");
    assert!(
        out.contains(&format!("promoted #{promoted_id} into #")),
        "{out}"
    );
    // A plain fact from the session is never session-scoped.
    let (ok, out) = cli(
        &f,
        &[
            "remember",
            "--type",
            "fact",
            "session fact about the launch",
        ],
    );
    assert!(ok, "{out}");
    // A fact cannot be session-scoped at all.
    let (ok, out) = cli(
        &f,
        &[
            "remember",
            "--type",
            "fact",
            "--session",
            "S",
            "fact that must not be scoped",
        ],
    );
    assert!(!ok, "facts are never session-scoped: {out}");
    // End the session: exactly the two unpromoted episodes go.
    let (ok, out) = cli(&f, &["end-session", "S"]);
    assert!(ok, "{out}");
    assert!(out.contains("ended session S: forgot 2 episodes"), "{out}");
    let data = read_file(&f).unwrap();
    let now = now_unix();
    let live: Vec<u64> = live_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert!(!live.contains(&1), "first episode forgotten");
    assert!(!live.contains(&2), "second episode forgotten");
    // The promoted episode survives as its correction, and the fact survives.
    let promoted = data
        .records
        .iter()
        .find(|r| r.text.contains("promoted session episode") && r.rtype == RecordType::Correction)
        .expect("promoted correction exists");
    assert!(live.contains(&promoted.id), "promoted record stays live");
    assert_eq!(
        meta_value(promoted, META_SESSION),
        None,
        "session tag cleared"
    );
    assert_eq!(meta_value(promoted, "larp.promoted_from"), Some("episode"));
    assert!(live.contains(&5), "the fact survives end-session");
    // Ending the session again is a no-op with a clear message.
    let (ok, out) = cli(&f, &["end-session", "S"]);
    assert!(ok, "{out}");
    assert!(out.contains("no episodes in session S"), "{out}");
    cleanup(&f);
}

#[test]
fn end_session_reads_larp_session_env_and_mcp_remember_tags_session() {
    let f = tmpfile("session-env");
    let replies = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"mcp session episode about the launch","type":"episode","session":"ENVSESS"}}"#,
        ],
    );
    assert!(replies[0].starts_with("stored #"), "{}", replies[0]);
    // The tag landed in the record's metadata.
    let data = read_file(&f).unwrap();
    assert_eq!(meta_value(&data.records[0], META_SESSION), Some("ENVSESS"));
    // MCP remember rejects a session on a non-episode.
    let replies = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"mcp session fact","type":"fact","session":"ENVSESS"}}"#,
        ],
    );
    assert!(
        replies[0].contains("session only applies to episodes"),
        "{}",
        replies[0]
    );
    // end-session with no argument reads LARP_SESSION.
    let (ok, out, _err) = cli_env(&f, &["end-session"], &[("LARP_SESSION", "ENVSESS")]);
    assert!(ok, "{out}");
    assert!(
        out.contains("ended session ENVSESS: forgot 1 episodes"),
        "{out}"
    );
    // No id and no env var is an error, not a silent no-op.
    let (ok, out) = cli(&f, &["end-session"]);
    assert!(!ok, "missing session id must fail: {out}");
    cleanup(&f);
}

// ---------- #77 larp gc (with #78 compaction) ----------

fn gc_fixture(name: &str) -> PathBuf {
    let f = tmpfile(name);
    // Cluster B (pre-merged tombstones) FIRST: dedup --apply before
    // gc, so only B is merged and A is left for gc's own dedup step.
    let base2 = "red orange yellow green blue indigo violet crimson scarlet maroon coral salmon peach amber ivory ebony silver golden copper bronze.";
    append_record(&f, rec(RecordType::Fact, base2, 0.5)).unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, &base2.replace("bronze.", "copper."), 0.5),
    )
    .unwrap();
    let (ok, out) = cli(&f, &["dedup", "--apply"]);
    assert!(ok, "{out}");
    // Cluster A (for gc's own dedup step): two near-duplicate facts.
    let base = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango.";
    append_record(&f, rec(RecordType::Fact, base, 0.5)).unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, &base.replace("tango.", "uniform."), 0.5),
    )
    .unwrap();
    // Aged low-salience episode (100 days, 0.5 -> effective ~0.23).
    let mut aged = rec(
        RecordType::Episode,
        "Old low episode opened the quarter. Old low episode continued with the roadmap. Old low episode went on about the invoice template and the retry logic at length.",
        0.5,
    );
    aged.timestamp = now_unix() - 100 * 86_400;
    append_record(&f, aged).unwrap();
    // Sub-floor record.
    append_record(
        &f,
        rec(RecordType::Fact, "dreg below the floor about rust", 0.1),
    )
    .unwrap();
    // Keeper.
    append_record(&f, rec(RecordType::Fact, "keeper fact about rust", 0.9)).unwrap();
    f
}

#[test]
fn gc_reduces_and_is_idempotent() {
    let f = gc_fixture("gc");
    let bytes_before = std::fs::metadata(&f).unwrap().len();
    let live_before = visible_records(&read_file(&f).unwrap().records, now_unix()).len();
    let (ok, out) = cli(&f, &["gc"]);
    assert!(ok, "{out}");
    assert!(out.contains("merged 1 clusters"), "{out}");
    assert!(out.contains("summarised 1 aged episodes"), "{out}");
    assert!(out.contains("forgot 1 below floor"), "{out}");
    assert!(
        out.contains("summarised 0 zero-credit, forgot 0 zero-credit"),
        "{out}"
    );
    // Compaction drops both clusters' tombstones: 2 pointers + 2 targets.
    assert!(out.contains("compacted 4 tombstones"), "{out}");
    assert!(out.contains("archived 0"), "{out}");
    let data = read_file(&f).unwrap();
    let now = now_unix();
    let live_after = visible_records(&data.records, now).len();
    assert!(
        live_after < live_before,
        "live {live_before} -> {live_after}"
    );
    let bytes_after = std::fs::metadata(&f).unwrap().len();
    assert!(
        bytes_after < bytes_before,
        "bytes {bytes_before} -> {bytes_after}"
    );
    // #78: merge tombstones are gone, forget markers are kept, and
    // the forgotten record stays forgotten.
    assert_eq!(
        data.records.iter().filter(|r| r.is_merge_pointer()).count(),
        0,
        "no merge pointers left"
    );
    assert_eq!(
        data.records.iter().filter(|r| r.is_forget_marker()).count(),
        1,
        "the below-floor forget marker is kept"
    );
    let visible: Vec<u64> = visible_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert!(!visible.contains(&7), "sub-floor record stays forgotten");
    // A below-floor backup was written by the gc run.
    assert_eq!(siblings(&f, "forgotten-").len(), 1);
    // Second run: a no-op — every count is 0, bytes unchanged.
    let bytes_after_first = std::fs::metadata(&f).unwrap().len();
    let (ok, out) = cli(&f, &["gc"]);
    assert!(ok, "{out}");
    assert!(out.contains("merged 0 clusters"), "{out}");
    assert!(out.contains("summarised 0 aged episodes"), "{out}");
    assert!(out.contains("forgot 0 below floor"), "{out}");
    assert!(out.contains("compacted 0 tombstones"), "{out}");
    assert!(out.contains("archived 0"), "{out}");
    assert_eq!(std::fs::metadata(&f).unwrap().len(), bytes_after_first);
    cleanup(&f);
}

#[test]
fn gc_dry_run_changes_nothing() {
    let f = gc_fixture("gc-dry");
    let before = std::fs::read(&f).unwrap();
    let (ok, out) = cli(&f, &["gc", "--dry-run"]);
    assert!(ok, "{out}");
    assert!(out.contains("gc dry run (no changes made)"), "{out}");
    assert!(out.contains("merged 1 clusters"), "{out}");
    assert!(out.contains("summarised 1 aged episodes"), "{out}");
    assert!(out.contains("forgot 1 below floor"), "{out}");
    assert_eq!(std::fs::read(&f).unwrap(), before, "dry run writes nothing");
    assert!(
        siblings(&f, "forgotten-").is_empty(),
        "dry run writes no backup"
    );
    assert!(
        siblings(&f, "compacted-").is_empty(),
        "dry run writes no backup"
    );
    cleanup(&f);
}

// ---------- #79 gc --keep + #80 archive search ----------

#[test]
fn gc_keep_archives_lowest_value_and_archive_recall_finds_them() {
    let f = tmpfile("gc-keep");
    // 10 facts; #1 returned 10 times, #2 8 times, #3 5 times, the
    // rest never.
    for i in 1..=10 {
        append_record(
            &f,
            rec(
                RecordType::Fact,
                &format!("Keep-test fact number {i} about zebras and quantum gardening"),
                0.5,
            ),
        )
        .unwrap();
    }
    write_ledger_returns(&f, 1, 10);
    write_ledger_returns(&f, 2, 8);
    write_ledger_returns(&f, 3, 5);
    let (ok, out) = cli(&f, &["gc", "--keep", "3"]);
    assert!(ok, "{out}");
    assert!(out.contains("archived 7"), "{out}");
    assert!(out.contains("3 live records kept"), "{out}");
    // Main file: exactly the 3 highest-value records live.
    let data = read_file(&f).unwrap();
    let live: Vec<u64> = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(live, vec![1, 2, 3]);
    // The archive file reads back as a valid .larp file holding
    // exactly the 7 archived records.
    let archives = siblings(&f, "archive-");
    assert_eq!(archives.len(), 1, "one dated archive file");
    let archived = read_file(&archives[0]).unwrap();
    assert!(!archived.torn);
    let mut ids: Vec<u64> = archived.records.iter().map(|r| r.id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![4, 5, 6, 7, 8, 9, 10]);
    // #80: a default recall never returns an archived record…
    let (ok, out) = cli(&f, &["recall", "zebras quantum gardening"]);
    assert!(ok, "{out}");
    assert!(!out.contains("fact number 7"), "{out}");
    // …but an archive recall does, with the same summary rendering
    // and budget receipt.
    let (ok, out) = cli(&f, &["recall", "--archive", "zebras quantum gardening"]);
    assert!(ok, "{out}");
    assert!(out.contains("fact number 7"), "{out}");
    assert!(out.contains("tokens used:"), "{out}");
    // MCP: archive:true finds it, the default does not.
    let replies = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"zebras quantum gardening"}}"#,
            r#"{"name":"recall","arguments":{"query":"zebras quantum gardening","archive":true}}"#,
        ],
    );
    assert!(!replies[0].contains("fact number 7"), "{}", replies[0]);
    assert!(replies[1].contains("fact number 7"), "{}", replies[1]);
    // A second gc --keep 3 is a no-op: nothing left to archive.
    let (ok, out) = cli(&f, &["gc", "--keep", "3"]);
    assert!(ok, "{out}");
    assert!(out.contains("archived 0"), "{out}");
    assert_eq!(siblings(&f, "archive-").len(), 1, "no second archive file");
    cleanup(&f);
}

#[test]
fn archive_recall_with_no_archives_says_so() {
    let f = tmpfile("archive-empty");
    append_record(&f, rec(RecordType::Fact, "plain fact about rust", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["recall", "--archive", "rust"]);
    assert!(ok, "{out}");
    assert!(out.contains("no memories found"), "{out}");
    let replies = mcp(
        &f,
        &[r#"{"name":"recall","arguments":{"query":"rust","archive":true}}"#],
    );
    assert!(replies[0].contains("no memories found"), "{}", replies[0]);
    // The archive helper sees no archive files at all.
    assert!(read_archives(&f).is_empty());
    cleanup(&f);
}

//! Section J measurement, budgets & policy (#92, #93, #95, #96, #97,
//! #98, #100).
//!
//! Lib-level tests cover the ranking/saving/config logic directly;
//! these tests assert the CLI and MCP surfaces end to end. Token
//! tallies are asserted as relationships or as values read back from
//! the ledger, never as absolute exact-token numbers, so the tests
//! hold whether or not the embedding model (and therefore exact
//! counting, #4) is present.

use larp_memory::{
    append_record, bench_caps, bench_corpus_texts, now_unix, read_file, recommend_cap,
    record_recall_tokens, Record, RecordType, BENCH_RECALL_CAPS, BENCH_RECALL_MAX_TOKENS,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpdir(name: &str) -> PathBuf {
    // A private directory per test (not just a file): the #98 config
    // (`.larp.toml`) lives next to the memory file, and tests run in
    // parallel, so a shared temp dir would race.
    let d = std::env::temp_dir().join(format!("larp-meas-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tmpfile(dir: &Path) -> PathBuf {
    dir.join("memory.larp")
}

fn cli(f: &PathBuf, args: &[&str]) -> (bool, String) {
    cli_env(f, args, &[])
}

fn cli_env(f: &PathBuf, args: &[&str], envs: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp"));
    cmd.arg("--file").arg(f).args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), s)
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

fn ledger_entries(f: &Path) -> Vec<serde_json::Value> {
    let mut s = f.to_path_buf().into_os_string();
    s.push(".ledger");
    match std::fs::read_to_string(PathBuf::from(s)) {
        Ok(text) => text
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Spawn `larp mcp` (plus `extra_args` / `envs`), optionally send an
/// `initialize` with `clientInfo.name`, then the `tools/call` lines.
/// Returns the parsed JSON responses in order.
fn mcp(
    f: &PathBuf,
    extra_args: &[&str],
    envs: &[(&str, &str)],
    client: Option<&str>,
    calls: &[&str],
) -> Vec<serde_json::Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp"));
    cmd.arg("--file").arg(f).arg("mcp").args(extra_args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = String::new();
    if let Some(name) = client {
        input.push_str(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"{name}\",\"version\":\"0\"}}}}}}\n"
        ));
        input.push_str("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n");
    }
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
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn tool_text(resp: &serde_json::Value) -> &str {
    resp["result"]["content"][0]["text"].as_str().unwrap()
}

#[test]
fn tokens_lists_most_expensive_records() {
    // #92: `larp tokens` ends with the top records by lifetime
    // recall tokens, most expensive first.
    let dir = tmpdir("expensive");
    let f = tmpfile(&dir);
    let long = "word ".repeat(80); // ~400 chars
    append_record(&f, rec(RecordType::Fact, &long, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "short note", 0.9)).unwrap();
    let (ok, out) = cli(&f, &["recall", "word"]);
    assert!(ok, "{out}");
    let (ok, out) = cli(&f, &["recall", "note"]);
    assert!(ok, "{out}");
    let (ok, out) = cli(&f, &["tokens"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("most expensive records (lifetime recall tokens):"),
        "{out}"
    );
    assert!(out.contains("#1: 1 returns"), "{out}");
    // The long record outranks the short one.
    let expensive = out.split("most expensive records").nth(1).unwrap();
    assert!(
        expensive.find("#1:").unwrap() < expensive.find("#2:").unwrap(),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn waste_lists_never_returned_long_first() {
    // #97: a long never-returned record outranks the same record
    // returned 5 times; the low-salience record suggests forget.
    let dir = tmpdir("waste");
    let f = tmpfile(&dir);
    let filler = "word ".repeat(110);
    append_record(
        &f,
        rec(
            RecordType::Fact,
            &format!("quokka facts for the field guide. {filler}"),
            0.9,
        ),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Fact,
            &format!("rust is the systems language for backend work. {filler}"),
            0.9,
        ),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Fact,
            "the user prefers tea in the afternoon",
            0.1,
        ),
    )
    .unwrap();
    for _ in 0..5 {
        let (ok, _) = cli(&f, &["recall", "rust"]);
        assert!(ok);
    }
    let (ok, out) = cli(&f, &["waste"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("waste = cost per recall / (1 + returns)"),
        "{out}"
    );
    let first = out.find("#1:").unwrap();
    let second = out.find("#2:").unwrap();
    assert!(first < second, "{out}");
    assert!(
        out.contains("#1:") && out.contains("action=summarise"),
        "{out}"
    );
    assert!(
        out.contains("#3:") && out.contains("action=forget"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tokens_saved_reports_capped_recall_savings() {
    // #100: a capped recall of a long record saves (baseline -
    // actual) tokens; the number is computed from the ledger entry
    // and the record's own cost, by hand, in the test.
    let dir = tmpdir("saved");
    let f = tmpfile(&dir);
    // Empty ledger: the counter is 0, not an error.
    let (ok, out) = cli(&f, &["tokens", "--saved"]);
    assert!(ok, "{out}");
    assert!(out.contains("saved: 0 tokens"), "{out}");
    let filler = "word ".repeat(110);
    append_record(
        &f,
        rec(
            RecordType::Fact,
            &format!("rust is the systems language for backend work. {filler}"),
            0.9,
        ),
    )
    .unwrap();
    let (ok, _) = cli(&f, &["recall", "--max-record-chars", "50", "rust"]);
    assert!(ok);
    let entries = ledger_entries(&f);
    assert_eq!(entries.len(), 1);
    let actual = entries[0]["tokens_used"].as_u64().unwrap() as usize;
    let records = read_file(&f).unwrap().records;
    let baseline = record_recall_tokens(&records[0]);
    let expected = baseline.saturating_sub(actual);
    assert!(expected > 0, "baseline {baseline} actual {actual}");
    let (ok, out) = cli(&f, &["tokens", "--saved"]);
    assert!(ok, "{out}");
    assert!(out.contains(&format!("saved: {expected} tokens")), "{out}");
    assert!(out.contains("100M"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bench_recall_outputs_table_and_recommendation() {
    // #95: the command runs on the bench corpus and prints a table
    // plus the recommendation the library computes for the same
    // corpus (so the asserted cap is estimator-independent).
    let dir = tmpdir("bench-recall");
    let f = tmpfile(&dir);
    let (ok, out) = cli(&f, &["bench-recall"]);
    assert!(ok, "{out}");
    assert!(out.contains("bench-recall: 9 questions"), "{out}");
    assert!(out.contains("tokens/correct"), "{out}");
    for cap in ["uncapped", "50", "120", "500"] {
        assert!(out.contains(cap), "{out}");
    }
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
    let i = recommend_cap(&results).expect("a cap answers a question");
    let label = match results[i].cap_chars {
        Some(n) => n.to_string(),
        None => "uncapped".to_string(),
    };
    assert!(
        out.contains(&format!("recommendation: cap {label}")),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn token_gate_cost_within_baseline() {
    // #96: the standard set's cost, computed in-process, is within
    // the baseline + 10% the CI gate enforces. The CI script is the
    // authoritative gate (it runs in the no-model environment, where
    // the cost is the chars/4 tally); this pins the same bound
    // in-suite so a gross regression fails `cargo test` too.
    let records: Vec<Record> = bench_corpus_texts()
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let mut r = Record::new(RecordType::Fact, 0.9, 0, text);
            r.id = (i + 1) as u64;
            r
        })
        .collect();
    let results = bench_caps(&records, &[None], BENCH_RECALL_MAX_TOKENS, now_unix());
    let current = results[0].tokens_used;
    let baseline_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/token-baseline.txt");
    let baseline_text = std::fs::read_to_string(&baseline_path).unwrap();
    let baseline: usize = baseline_text
        .lines()
        .find_map(|l| l.strip_prefix("recall_set_tokens:"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        current * 10 <= baseline * 11,
        "standard set costs {current} tokens, over baseline {baseline} + 10%"
    );
}

#[test]
fn cli_recall_uses_budget_config_for_named_client() {
    // #98: `.larp.toml` next to the file maps client names to
    // budgets; the config is the default when no explicit budget is
    // given, an explicit budget wins, and an unknown client falls
    // back (to `default`, then to the adaptive budget).
    let dir = tmpdir("config-cli");
    let f = tmpfile(&dir);
    std::fs::write(
        dir.join(".larp.toml"),
        "[budgets]\nclaude-code = 2000\ndefault = 1000\n",
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    let (ok, out) = cli(&f, &["recall", "--client", "claude-code", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("tokens used:") && out.contains("/ 2000,"),
        "{out}"
    );
    let (ok, out) = cli(&f, &["recall", "--client", "nobody", "rust"]);
    assert!(ok, "{out}");
    assert!(out.contains("/ 1000,"), "{out}");
    let (ok, out) = cli(
        &f,
        &[
            "recall",
            "--client",
            "claude-code",
            "--max-tokens",
            "300",
            "rust",
        ],
    );
    assert!(ok, "{out}");
    assert!(out.contains("/ 300,"), "{out}");
    // LARP_CLIENT names the client when no --client flag is given.
    let (ok, out) = cli_env(&f, &["recall", "rust"], &[("LARP_CLIENT", "claude-code")]);
    assert!(ok, "{out}");
    assert!(out.contains("/ 2000,"), "{out}");
    // No config file at all: unchanged behaviour (adaptive 500 for
    // a one-word query).
    let dir2 = tmpdir("config-none");
    let f2 = tmpfile(&dir2);
    append_record(
        &f2,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    let (ok, out) = cli(&f2, &["recall", "rust"]);
    assert!(ok, "{out}");
    assert!(out.contains("/ 500,"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn mcp_recall_uses_budget_config_for_client_info_name() {
    // #98: the MCP server reads the client name from `initialize`
    // and applies that client's `.larp.toml` budget as the default.
    let dir = tmpdir("config-mcp");
    let f = tmpfile(&dir);
    std::fs::write(
        dir.join(".larp.toml"),
        "[budgets]\nclaude-code = 2000\ndefault = 1000\n",
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    let recall = r#"{"name":"recall","arguments":{"query":"rust"}}"#;
    let resps = mcp(&f, &[], &[], Some("claude-code"), &[recall]);
    assert_eq!(resps.len(), 2);
    assert!(
        tool_text(&resps[1]).contains("/ 2000,"),
        "{}",
        tool_text(&resps[1])
    );
    let resps = mcp(&f, &[], &[], Some("other"), &[recall]);
    assert!(
        tool_text(&resps[1]).contains("/ 1000,"),
        "{}",
        tool_text(&resps[1])
    );
    // No initialize at all: no client name, so the `default` key.
    let resps = mcp(&f, &[], &[], None, &[recall]);
    assert_eq!(resps.len(), 1);
    assert!(
        tool_text(&resps[0]).contains("/ 1000,"),
        "{}",
        tool_text(&resps[0])
    );
    // An explicit max_tokens wins over the config.
    let explicit = r#"{"name":"recall","arguments":{"query":"rust","max_tokens":300}}"#;
    let resps = mcp(&f, &[], &[], Some("claude-code"), &[explicit]);
    assert!(
        tool_text(&resps[1]).contains("/ 300,"),
        "{}",
        tool_text(&resps[1])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// One long record whose MCP summary line costs 43–45 tokens either
/// way the counter runs (exact or chars/4), so a budget of 50 fits
/// exactly one fresh recall and refuses the second.
fn budget_record() -> Record {
    rec(
        RecordType::Fact,
        "rust is the systems language for building reliable concurrent services with fearless refactoring and zero cost abstractions",
        0.9,
    )
}

#[test]
fn mcp_session_budget_refuses_second_recall_but_not_cached_or_dry() {
    // #93: flag budget; fresh recalls accumulate until the next
    // would exceed the budget, then the server refuses with the
    // short error and returns no records. A cached repeat and a dry
    // run still work after the budget is hit (they cost nothing),
    // and the refused recall is never logged.
    let dir = tmpdir("budget-flag");
    let f = tmpfile(&dir);
    append_record(&f, budget_record()).unwrap();
    let calls = [
        r#"{"name":"recall","arguments":{"query":"rust"}}"#,
        r#"{"name":"recall","arguments":{"query":"systems"}}"#,
        r#"{"name":"recall","arguments":{"query":"rust","dry_run":true}}"#,
        r#"{"name":"recall","arguments":{"query":"rust"}}"#,
        // Same ranking, different rendering (full=true): a #62
        // ranking-cache re-render is a real return, so it IS
        // charged — and refused once the budget is hit.
        r#"{"name":"recall","arguments":{"query":"rust","full":true}}"#,
    ];
    let resps = mcp(&f, &["--session-budget", "50"], &[], Some("test"), &calls);
    assert_eq!(resps.len(), 6); // initialize + 5 calls
    assert!(
        tool_text(&resps[1]).contains("rust is the systems language"),
        "{}",
        tool_text(&resps[1])
    );
    // The refusal: short error, isError, no records.
    assert_eq!(resps[2]["result"]["isError"], true);
    let refused = tool_text(&resps[2]);
    assert!(
        refused.contains("session recall budget exceeded"),
        "{refused}"
    );
    assert!(
        !refused.contains("rust is the systems language"),
        "{refused}"
    );
    // The spent figure in the error is the first recall's cost, read
    // back from the ledger (estimator-independent).
    let entries = ledger_entries(&f);
    assert_eq!(entries.len(), 1, "{entries:?}");
    let spent = entries[0]["tokens_used"].as_u64().unwrap();
    assert!(
        refused.contains(&format!("used {spent} / 50 tokens")),
        "{refused}"
    );
    // A dry run still works after the budget is hit.
    assert!(
        tool_text(&resps[3]).contains("rust is the systems language"),
        "{}",
        tool_text(&resps[3])
    );
    assert!(
        tool_text(&resps[3]).contains("dry run"),
        "{}",
        tool_text(&resps[3])
    );
    // A cached repeat still returns the cached text.
    assert!(
        tool_text(&resps[4]).contains("(cached)"),
        "{}",
        tool_text(&resps[4])
    );
    assert_eq!(ledger_entries(&f).len(), 1);
    // A ranking-cache re-render (full=true) is also refused.
    assert_eq!(resps[5]["result"]["isError"], true);
    assert!(
        tool_text(&resps[5]).contains("session recall budget exceeded"),
        "{}",
        tool_text(&resps[5])
    );
    assert_eq!(ledger_entries(&f).len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_session_budget_from_env_var() {
    // #93: LARP_SESSION_BUDGET works the same as the flag; the flag
    // wins when both are given (checked by the flag test's 50 vs the
    // env's 50000 here — the env alone would allow both recalls).
    let dir = tmpdir("budget-env");
    let f = tmpfile(&dir);
    append_record(&f, budget_record()).unwrap();
    let calls = [
        r#"{"name":"recall","arguments":{"query":"rust"}}"#,
        r#"{"name":"recall","arguments":{"query":"language"}}"#,
    ];
    let resps = mcp(
        &f,
        &[],
        &[("LARP_SESSION_BUDGET", "50")],
        Some("test"),
        &calls,
    );
    assert_eq!(resps.len(), 3);
    assert!(
        tool_text(&resps[1]).contains("rust is the systems language"),
        "{}",
        tool_text(&resps[1])
    );
    assert_eq!(resps[2]["result"]["isError"], true);
    assert!(
        tool_text(&resps[2]).contains("session recall budget exceeded"),
        "{}",
        tool_text(&resps[2])
    );
    assert_eq!(ledger_entries(&f).len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

//! Forget markers stay out of the way, recall filters by type and caps long
//! records, and the LARP-05 / LARP-10 hardening.

use larp_memory::{
    append_record, display_text, forget_marker, live_records, now_unix, read_file, recall,
    recall_with, stats_text, visible_records, Filter, RecallOptions, Record, RecordType,
    MAX_TOTAL_DECODED_BYTES,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-hyg-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

fn cli(f: &PathBuf, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_larp"))
        .arg("--file")
        .arg(f)
        .args(args)
        .output()
        .unwrap();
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
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

#[test]
fn forget_marker_is_hidden_but_still_supersedes() {
    let f = tmpfile("marker");
    append_record(&f, rec(RecordType::Fact, "keep this fact", 0.5)).unwrap();
    append_record(&f, rec(RecordType::Fact, "drop this fact", 0.5)).unwrap();
    let marker = append_record(&f, forget_marker(2)).unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    assert!(data.records[2].is_forget_marker());
    // Liveness still counts the marker (it is what kills #2)...
    let live: Vec<u64> = live_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(live, vec![1, marker]);
    // ...but readers never see it.
    let visible: Vec<u64> = visible_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![1]);
    let (picked, _) = recall(&data.records, "", 1000, now);
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].record.id, 1);
    let stats = stats_text(&data.records, 0, now);
    assert!(stats.contains("live_records: 1\n"), "{stats}");
    assert!(stats.contains("forget_markers: 1\n"), "{stats}");
    assert!(stats.contains("superseded_or_expired: 1\n"), "{stats}");
    assert!(stats.contains("correction=0"), "{stats}");
    // Forgetting the marker revives #2, as before.
    append_record(&f, forget_marker(marker)).unwrap();
    let data = read_file(&f).unwrap();
    let visible: Vec<u64> = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![1, 2]);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn legacy_forget_text_is_recognised() {
    let f = tmpfile("legacy");
    append_record(&f, rec(RecordType::Fact, "old fact", 0.5)).unwrap();
    // What larp <= 1.4 wrote on forget: salience 1.0, no metadata.
    let mut old = rec(RecordType::Correction, "forgotten via mcp", 1.0);
    old.supersedes = 1;
    append_record(&f, old).unwrap();
    append_record(&f, rec(RecordType::Fact, "new fact", 0.2)).unwrap();
    let data = read_file(&f).unwrap();
    let (picked, _) = recall(&data.records, "", 1000, now_unix());
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert_eq!(ids, vec![3]);
    // A real correction is not a marker, even if it supersedes something.
    let mut real = rec(
        RecordType::Correction,
        "the fact is actually different",
        0.9,
    );
    real.supersedes = 3;
    assert!(!real.is_forget_marker());
    let _ = std::fs::remove_file(&f);
}

#[test]
fn recall_filters_by_type_and_tag() {
    let f = tmpfile("types");
    let mut p = rec(RecordType::Preference, "prefers short answers", 0.6);
    p.tags = vec!["global".into()];
    append_record(&f, p).unwrap();
    let mut e = rec(RecordType::Episode, "shipped release 2", 0.9);
    e.tags = vec!["proj".into()];
    append_record(&f, e).unwrap();
    let mut c = rec(RecordType::Correction, "release 2 is not pushed yet", 0.9);
    c.tags = vec!["proj".into()];
    append_record(&f, c).unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    let opts = RecallOptions {
        filter: Filter {
            tag: None,
            types: vec![RecordType::Preference],
            ..Default::default()
        },
        max_record_chars: None,
        ..Default::default()
    };
    let (picked, _) = recall_with(&data.records, "", 1000, &opts, None, None, now);
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].record.rtype, RecordType::Preference);
    let opts = RecallOptions {
        filter: Filter {
            tag: Some("proj".into()),
            types: vec![RecordType::Correction, RecordType::Episode],
            ..Default::default()
        },
        max_record_chars: None,
        ..Default::default()
    };
    let (picked, _) = recall_with(&data.records, "", 1000, &opts, None, None, now);
    let mut ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    ids.sort();
    assert_eq!(ids, vec![2, 3]);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn long_record_is_capped_instead_of_filling_the_budget() {
    let f = tmpfile("cap");
    // Spaced words on purpose (#4): the WordPiece tokenizer collapses
    // a >100-char run with no spaces to a single [UNK], so a 4000-char
    // "xxxx…" blob would count as 1 token and the uncapped case below
    // would no longer prove anything about the budget.
    let long = "word ".repeat(800);
    append_record(&f, rec(RecordType::Fact, &long, 1.0)).unwrap();
    append_record(&f, rec(RecordType::Fact, "short one", 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    // Uncapped: the 800-token record does not fit 300 tokens.
    let (picked, _) = recall(&data.records, "", 300, now);
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].record.id, 2);
    // Capped at 200 chars: both fit, best first, budget counts the cap.
    let opts = RecallOptions {
        filter: Filter::default(),
        max_record_chars: Some(200),
        ..Default::default()
    };
    let (picked, used) = recall_with(&data.records, "", 300, &opts, None, None, now);
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert_eq!(ids, vec![1, 2]);
    assert!(used < 100, "used {used}");
    let shown = display_text(picked[0].record, Some(200));
    // 39 whole "word " repeats: the 40th loses its trailing space to
    // display_text's trim_end, and the stored text is 3999 chars
    // (#35 trims the trailing space), so 3799 are omitted.
    assert!(shown.starts_with(&"word ".repeat(39)));
    // #9: the short marker "… [+N…]"; the id lives on the record line.
    assert!(shown.ends_with("… [+3799…]"), "{shown}");
    assert!(!shown.contains("larp get"), "{shown}");
    // Short text is untouched by the cap.
    assert_eq!(display_text(picked[1].record, Some(200)), "short one");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn cli_get_forget_type_and_cap() {
    let f = tmpfile("cli");
    let long = format!("plan {}", "y".repeat(300));
    assert!(cli(&f, &["append", "--type", "preference", "likes larp"]).0);
    assert!(cli(&f, &["append", "--type", "episode", &long]).0);
    let (ok, out) = cli(&f, &["recall", "--type", "preference"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("likes larp") && !out.contains("plan y"),
        "{out}"
    );
    let (ok, out) = cli(&f, &["recall", "--full", "--max-record-chars", "20"]);
    assert!(ok, "{out}");
    // #9: short cap marker; the record line still carries #2, so `get 2`
    // below reads the rest. #1: the episode ranks second (both records
    // have salience 0.5, so file order wins), so its cap is 20 / 2 = 10
    // and 295 chars are omitted.
    assert!(out.contains("… [+295…]"), "{out}");
    assert!(out.contains("#2 [episode]"), "{out}");
    let (ok, out) = cli(&f, &["get", "2"]);
    assert!(ok && out.contains(&"y".repeat(300)), "{out}");
    let (ok, out) = cli(&f, &["forget", "#2"]);
    assert!(ok && out.contains("superseded #2"), "{out}");
    let (_, out) = cli(&f, &["recall"]);
    assert!(!out.contains("forgot") && !out.contains("plan y"), "{out}");
    let (_, out) = cli(&f, &["get", "2"]);
    assert!(out.contains("(superseded or expired)"), "{out}");
    let (ok, out) = cli(&f, &["recall", "--type", "bogus"]);
    assert!(!ok && out.contains("unknown --type"), "{out}");
    let (ok, _) = cli(&f, &["forget", "99"]);
    assert!(!ok);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn mcp_forget_get_types_and_cap() {
    let f = tmpfile("mcp");
    let long = "z".repeat(500);
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"a lasting preference","type":"preference"}}"#,
            &format!(r#"{{"name":"remember","arguments":{{"text":"{long}","type":"fact"}}}}"#),
            r#"{"name":"remember","arguments":{"text":"to be forgotten","type":"fact"}}"#,
            r#"{"name":"forget","arguments":{"id":3}}"#,
            r#"{"name":"recall","arguments":{}}"#,
            r#"{"name":"recall","arguments":{"types":["preference"]}}"#,
            r#"{"name":"recall","arguments":{"max_record_chars":50,"full":true}}"#,
            r#"{"name":"get","arguments":{"ids":[2,3,9]}}"#,
            r#"{"name":"list","arguments":{}}"#,
            r#"{"name":"recall","arguments":{"types":"fact"}}"#,
        ],
    );
    assert_eq!(out.len(), 10, "{out:?}");
    assert!(out[3].contains("superseded #3"));
    // The marker never shows up, the forgotten memory neither.
    for o in [&out[4], &out[8]] {
        assert!(
            !o.contains("forgot") && !o.contains("to be forgotten"),
            "{o}"
        );
        assert!(o.contains("a lasting preference"), "{o}");
    }
    assert!(
        out[5].contains("a lasting preference") && !out[5].contains("zzz"),
        "{}",
        out[5]
    );
    // #1/#2/#18: the fact ranks first (equal salience, but the fact's
    // 1.25x per-type multiplier beats the preference's 1.1x), so its cap
    // is 50 × 0.5 / 1 = 25 chars and 475 of its 500 are omitted.
    assert!(out[6].contains("… [+475…]"), "{}", out[6]);
    assert!(out[7].contains(&long), "{}", out[7]);
    assert!(
        out[7].contains("to be forgotten (superseded or expired)"),
        "{}",
        out[7]
    );
    assert!(out[7].contains("#9 not found"), "{}", out[7]);
    assert!(out[9].contains("invalid types"), "{}", out[9]);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn remember_normalises_text_and_dedups_messy_repeats() {
    // #35: messy text is stored clean, and a messy re-remember is caught
    // as a duplicate.
    let f = tmpfile("norm");
    let messy = "  hello world!!!\n\n\n\nsecond line...  ";
    append_record(&f, rec(RecordType::Fact, messy, 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.records[0].text, "hello world!!!\n\nsecond line.");
    // Same words, messier: CLI append reports the existing id, no new record.
    let (ok, out) = cli(
        &f,
        &[
            "append",
            "--type",
            "fact",
            "  hello   world!!!\n\nsecond line.  ",
        ],
    );
    assert!(ok, "{out}");
    assert!(out.contains("already stored #1"), "{out}");
    // And via MCP remember with different whitespace/punctuation/case.
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"  HELLO world...\n\nsecond LINE!!  ","type":"fact"}}"#,
        ],
    );
    assert_eq!(out.len(), 1, "{out:?}");
    assert!(out[0].contains("already stored as #1"), "{}", out[0]);
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 1);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn remember_and_forget_return_id_only() {
    // #58/#59: verified already-done — neither surface echoes the text.
    let f = tmpfile("idonly");
    let (ok, out) = cli(
        &f,
        &["append", "--type", "fact", "zebra quokka unique text"],
    );
    assert!(ok, "{out}");
    assert_eq!(out.trim(), "appended #1");
    assert!(!out.contains("zebra"), "{out}");
    let (ok, out) = cli(&f, &["forget", "#1"]);
    assert!(ok, "{out}");
    assert_eq!(out.trim(), "superseded #1");
    assert!(!out.contains("zebra"), "{out}");
    // Same over MCP. (The CLI forget above wrote a marker as #2, so the
    // MCP remember is #3.)
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"mango falcon unique text","type":"fact"}}"#,
            r#"{"name":"forget","arguments":{"id":3}}"#,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert_eq!(out[0], "stored #3");
    assert_eq!(out[1], "superseded #3");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn list_paginates_with_cursor_mcp_and_cli() {
    // #56: 25 records, page 1 is 20 + a cursor, page 2 is the rest.
    let f = tmpfile("pages");
    for i in 1..=25 {
        append_record(
            &f,
            rec(RecordType::Fact, &format!("memory number {i}"), 0.5),
        )
        .unwrap();
    }
    let out = mcp(
        &f,
        &[
            r#"{"name":"list","arguments":{}}"#,
            r#"{"name":"list","arguments":{"cursor":6}}"#,
            r#"{"name":"list","arguments":{"limit":2}}"#,
        ],
    );
    assert_eq!(out.len(), 3, "{out:?}");
    let ids = |o: &str| -> Vec<u64> {
        o.lines()
            .filter_map(|l| {
                l.strip_prefix('#')
                    .and_then(|s| s.split(' ').next())
                    .and_then(|s| s.parse().ok())
            })
            .collect()
    };
    let page1 = ids(&out[0]);
    let page2 = ids(&out[1]);
    let page_small = ids(&out[2]);
    assert_eq!(page1, (6..=25).rev().collect::<Vec<u64>>(), "{}", out[0]);
    assert!(out[0].ends_with("next cursor: 6"), "{}", out[0]);
    assert_eq!(page2, vec![5, 4, 3, 2, 1], "{}", out[1]);
    assert!(out[1].ends_with("next cursor: end"), "{}", out[1]);
    assert_eq!(page_small, vec![25, 24], "{}", out[2]);
    assert!(out[2].ends_with("next cursor: 24"), "{}", out[2]);
    // No overlap, no gaps across the two default pages.
    let mut all = page1.clone();
    all.extend(page2.iter());
    all.sort_unstable();
    assert_eq!(all, (1..=25).collect::<Vec<u64>>());
    // Same over the CLI.
    let (ok, out) = cli(&f, &["list"]);
    assert!(ok, "{out}");
    assert_eq!(ids(&out), (6..=25).rev().collect::<Vec<u64>>(), "{out}");
    assert!(out.contains("next cursor: 6"), "{out}");
    let (ok, out) = cli(&f, &["list", "--cursor", "6"]);
    assert!(ok, "{out}");
    assert_eq!(ids(&out), vec![5, 4, 3, 2, 1], "{out}");
    assert!(out.contains("next cursor: end"), "{out}");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn episode_ttl_defaults_to_30_days() {
    // #71: fresh episodes get a 30-day ttl unless an explicit ttl is
    // given; facts and preferences are unaffected.
    let f = tmpfile("ttl");
    let (ok, _) = cli(&f, &["append", "--type", "episode", "episode one"]);
    assert!(ok);
    let (ok, _) = cli(
        &f,
        &[
            "append",
            "--type",
            "episode",
            "--ttl",
            "3600",
            "episode two",
        ],
    );
    assert!(ok);
    let (ok, _) = cli(&f, &["append", "--type", "fact", "plain fact"]);
    assert!(ok);
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"episode three","type":"episode"}}"#,
            r#"{"name":"remember","arguments":{"text":"episode four","type":"episode","ttl_secs":60}}"#,
            r#"{"name":"remember","arguments":{"text":"a preference","type":"preference"}}"#,
        ],
    );
    assert_eq!(out.len(), 3, "{out:?}");
    let (ok, out) = cli(&f, &["export"]);
    assert!(ok, "{out}");
    let mut ttls: Vec<(u64, String, i64)> = Vec::new();
    for line in out.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        ttls.push((
            v["id"].as_u64().unwrap(),
            v["type"].as_str().unwrap().to_string(),
            v["ttl_secs"].as_i64().unwrap(),
        ));
    }
    assert_eq!(
        ttls,
        vec![
            (1, "episode".into(), 30 * 24 * 3600),
            (2, "episode".into(), 3600),
            (3, "fact".into(), 0),
            (4, "episode".into(), 30 * 24 * 3600),
            (5, "episode".into(), 60),
            (6, "preference".into(), 0),
        ],
        "{ttls:?}"
    );
    let _ = std::fs::remove_file(&f);
}

fn ledger_file(f: &Path) -> PathBuf {
    let mut s = f.to_path_buf().into_os_string();
    s.push(".ledger");
    PathBuf::from(s)
}

fn ledger_entries(f: &Path) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(ledger_file(f)).unwrap_or_default();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn cli_recall_writes_ledger_and_tokens_reports_it() {
    // #91: a CLI recall appends one ledger entry; `larp tokens` reports it.
    let f = tmpfile("ledger");
    let ledger = ledger_file(&f);
    let _ = std::fs::remove_file(&ledger);
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "prefers tea over coffee", 0.5)).unwrap();
    let (ok, out) = cli(&f, &["recall", "rust"]);
    assert!(ok, "{out}");
    let entries = ledger_entries(&f);
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0]["query"], "rust");
    assert_eq!(entries[0]["records"], 1);
    assert!(entries[0]["tokens_used"].as_u64().unwrap() > 0);
    assert_eq!(entries[0]["types"]["fact"], 1);
    // #6: "rust" is one word, so the adaptive budget is 500, not the
    // old 2000 default.
    assert!(entries[0]["max_tokens"].as_u64().unwrap() == 500);
    let (ok, out) = cli(&f, &["tokens"]);
    assert!(ok, "{out}");
    assert!(out.contains("total: 1 recalls"), "{out}");
    assert!(out.contains("by type: fact=1"), "{out}");
    assert!(out.contains("by query: \"rust\": 1 recalls"), "{out}");
    let (ok, out) = cli(&f, &["tokens", "--days", "30"]);
    assert!(ok && out.contains("last 30 days"), "{out}");
    let (ok, out) = cli(&f, &["tokens", "--week"]);
    assert!(ok && out.contains("last 7 days"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&ledger);
}

#[test]
fn recall_receipt_includes_record_count() {
    // #94: the receipt ends with ", N records" on CLI and MCP recall,
    // including the summary-mode tally and the empty case.
    let f = tmpfile("receipt");
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "rust macros are powerful", 0.5)).unwrap();
    let (ok, out) = cli(&f, &["recall", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.lines().last().unwrap().starts_with("tokens used: "),
        "{out}"
    );
    assert!(out.contains(", 2 records"), "{out}");
    let (ok, out) = cli(&f, &["recall", "nothing matches this"]);
    assert!(ok, "{out}");
    // #6: a 3-word query gets the 500-token adaptive budget.
    assert!(out.contains("tokens used: 0 / 500, 0 records"), "{out}");
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","full":true}}"#,
            r#"{"name":"recall","arguments":{"query":"nothing matches this"}}"#,
        ],
    );
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(out[0].contains(", 2 records"), "{}", out[0]);
    assert!(out[1].contains(", 2 records"), "{}", out[1]);
    assert!(
        out[2].contains("tokens used: 0 / 500, 0 records"),
        "{}",
        out[2]
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn dry_run_recall_matches_real_and_writes_no_ledger() {
    // #99: dry-run output matches the real recall (minus the label) and
    // writes no ledger entry, on both the CLI and MCP.
    let f = tmpfile("dryrun");
    let ledger = ledger_file(&f);
    let _ = std::fs::remove_file(&ledger);
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "prefers tea over coffee", 0.5)).unwrap();
    let (ok, dry) = cli(&f, &["recall", "--dry-run", "rust"]);
    assert!(ok, "{dry}");
    assert!(dry.contains("(dry run — not logged)"), "{dry}");
    assert!(!ledger.exists(), "dry run must not create the ledger");
    let (ok, real) = cli(&f, &["recall", "rust"]);
    assert!(ok, "{real}");
    assert!(!real.contains("dry run"), "{real}");
    let dry_lines: Vec<&str> = dry.lines().collect();
    let real_lines: Vec<&str> = real.lines().collect();
    // Same record lines; only the receipt line differs (the label).
    assert_eq!(
        &dry_lines[..dry_lines.len() - 1],
        &real_lines[..real_lines.len() - 1]
    );
    assert_eq!(ledger_entries(&f).len(), 1);
    // MCP: dry_run:true likewise, then the real recall logs once.
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"tea","dry_run":true}}"#,
            r#"{"name":"recall","arguments":{"query":"tea"}}"#,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[0].contains("(dry run — not logged)"), "{}", out[0]);
    assert!(out[0].contains("prefers tea over coffee"), "{}", out[0]);
    assert!(!out[1].contains("dry run"), "{}", out[1]);
    let dry_body: Vec<&str> = out[0].lines().collect();
    let real_body: Vec<&str> = out[1].lines().collect();
    assert_eq!(
        &dry_body[..dry_body.len() - 1],
        &real_body[..real_body.len() - 1]
    );
    let entries = ledger_entries(&f);
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[0]["query"], "rust");
    assert_eq!(entries[1]["query"], "tea");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&ledger);
}

#[test]
fn append_after_midfile_damage_saves_the_cut_bytes() {
    // LARP-10, v4: one damaged block in the middle used to make the
    // next append truncate every later valid record with no copy. In
    // v4 the append rewrites the file without the bad block (its
    // bytes saved to a `<file>.torn-<ts>-blk<offset>` file first) and
    // the later records survive.
    let f = tmpfile("midfile");
    for i in 0..6 {
        append_record(
            &f,
            rec(RecordType::Fact, &format!("memory number {i}"), 0.5),
        )
        .unwrap();
    }
    let mut bytes = std::fs::read(&f).unwrap();
    // Flip a byte inside the FIRST block's stored payload (past the
    // manifest slot), breaking its CRC.
    let slot = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
    let start = 8 + slot;
    let mut blk = None;
    for i in start..bytes.len().saturating_sub(30) {
        if &bytes[i..i + 4] == b"BLCK" {
            blk = Some(i);
            break;
        }
    }
    let blk = blk.expect("a block past the manifest slot");
    let stored_len = u32::from_le_bytes(bytes[blk + 4..blk + 8].try_into().unwrap()) as usize;
    let mut p = blk + 16;
    while bytes[p] & 0x80 != 0 {
        p += 1;
    }
    p += 1; // min_id
    while bytes[p] & 0x80 != 0 {
        p += 1;
    }
    p += 1; // max_id
    p += 1; // flags
    while bytes[p] & 0x80 != 0 {
        p += 1;
    }
    p += 1; // new_tag_count (0 tags here)
    let payload_at = p;
    let block_len = payload_at - blk + stored_len;
    bytes[payload_at + 10] ^= 0xFF;
    let damaged_block = bytes[blk..blk + block_len].to_vec();
    std::fs::write(&f, &bytes).unwrap();
    let dir = f.parent().unwrap();
    let prefix = format!("{}.torn-", f.file_name().unwrap().to_string_lossy());
    let backups = || -> Vec<PathBuf> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(&prefix)
            })
            .collect()
    };
    for b in backups() {
        let _ = std::fs::remove_file(b);
    }
    append_record(&f, rec(RecordType::Fact, "after the damage", 0.5)).unwrap();
    let saved = backups();
    assert_eq!(saved.len(), 1, "expected one .torn backup");
    assert_eq!(
        std::fs::read(&saved[0]).unwrap(),
        damaged_block,
        "backup holds exactly the removed block's bytes"
    );
    let data = read_file(&f).unwrap();
    assert!(!data.torn);
    assert_eq!(data.records.len(), 6, "later records survive the repair");
    assert_eq!(data.records.last().unwrap().text, "after the damage");
    assert!(
        data.records.iter().any(|r| r.text == "memory number 5"),
        "the last pre-damage record survives"
    );
    let _ = std::fs::remove_file(&saved[0]);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn total_decompressed_size_is_capped() {
    // LARP-05: each record may decode to at most 16 MiB, but many records
    // could still add up to an out-of-memory. The file is now refused.
    let f = tmpfile("bomb");
    let big = "a".repeat(15 * 1024 * 1024);
    let n = (MAX_TOTAL_DECODED_BYTES / (15 * 1024 * 1024)) + 1;
    for _ in 0..n {
        append_record(&f, rec(RecordType::Fact, &big, 0.5)).unwrap();
    }
    // Small on disk, huge decoded.
    assert!(std::fs::metadata(&f).unwrap().len() < 1024 * 1024);
    let err = read_file(&f).err().expect("read must refuse");
    assert!(err.contains("decompresses to more than"), "{err}");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn mcp_recall_summaries_by_default_and_full() {
    // #55: MCP recall returns one-line summaries by default; full=true
    // returns whole records (with the cap marker when max_record_chars
    // is set). `get` still returns the whole record either way.
    let f = tmpfile("summaries");
    let long = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima \
        mike november oscar papa quebec romeo sierra tango uniform victor whisky xray yankee \
        zulu TAILMARKER-ONE\\nSECOND-LINE-MARKER";
    let out = mcp(
        &f,
        &[
            &format!(r#"{{"name":"remember","arguments":{{"text":"{long}","type":"fact"}}}}"#),
            r#"{"name":"remember","arguments":{"text":"prefers tea over coffee","type":"preference"}}"#,
            r#"{"name":"recall","arguments":{}}"#,
            r#"{"name":"recall","arguments":{"full":true}}"#,
            r#"{"name":"recall","arguments":{"full":true,"max_record_chars":50}}"#,
            r#"{"name":"recall","arguments":{"full":"yes"}}"#,
            r#"{"name":"get","arguments":{"ids":[1]}}"#,
        ],
    );
    assert_eq!(out.len(), 7, "{out:?}");
    // Default recall: first line only, cut at 120 chars; the tail marker
    // (past char 120) and the second line never reach the output.
    assert!(out[2].contains("alpha bravo"), "{}", out[2]);
    assert!(!out[2].contains("TAILMARKER-ONE"), "{}", out[2]);
    assert!(!out[2].contains("SECOND-LINE-MARKER"), "{}", out[2]);
    // A short record's summary is its whole text.
    assert!(out[2].contains("prefers tea over coffee"), "{}", out[2]);
    assert!(out[2].contains("tokens used:"), "{}", out[2]);
    // full=true: the whole record, both markers.
    assert!(out[3].contains("TAILMARKER-ONE"), "{}", out[3]);
    assert!(out[3].contains("SECOND-LINE-MARKER"), "{}", out[3]);
    // full=true with a cap: the short cap marker, as before; the id is
    // on the record line, so `get` still finds the rest.
    assert!(out[4].contains("… [+"), "{}", out[4]);
    assert!(out[4].contains("#1 [fact]"), "{}", out[4]);
    // A non-boolean `full` is an error, not a silent default.
    assert!(out[5].contains("invalid full"), "{}", out[5]);
    // get returns the whole record regardless.
    assert!(out[6].contains("TAILMARKER-ONE"), "{}", out[6]);
    assert!(out[6].contains("SECOND-LINE-MARKER"), "{}", out[6]);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn mcp_recall_cache() {
    // #61: the same recall twice in one server process returns the cached
    // text (marked); remember and forget invalidate it.
    let f = tmpfile("reccache");
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"rust is the systems language","type":"fact"}}"#,
            r#"{"name":"remember","arguments":{"text":"prefers tea over coffee","type":"preference"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"tea"}}"#,
            r#"{"name":"remember","arguments":{"text":"rust macros are powerful","type":"fact"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"forget","arguments":{"id":3}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
        ],
    );
    assert_eq!(out.len(), 10, "{out:?}");
    // First recall: fresh. Second, identical: cached.
    assert!(
        out[2].contains("rust is the systems language"),
        "{}",
        out[2]
    );
    assert!(!out[2].contains("(cached)"), "{}", out[2]);
    assert!(out[3].contains("(cached)"), "{}", out[3]);
    assert!(
        out[3].contains("rust is the systems language"),
        "{}",
        out[3]
    );
    // A different query is a different key: fresh.
    assert!(!out[4].contains("(cached)"), "{}", out[4]);
    assert!(out[4].contains("prefers tea over coffee"), "{}", out[4]);
    // Remember invalidates: fresh again, and the new record is there.
    assert!(!out[6].contains("(cached)"), "{}", out[6]);
    assert!(out[6].contains("rust macros are powerful"), "{}", out[6]);
    // …and the next identical recall is cached again.
    assert!(out[7].contains("(cached)"), "{}", out[7]);
    // Forget invalidates too: fresh, and the forgotten record is gone.
    assert!(out[8].contains("superseded #3"), "{}", out[8]);
    assert!(!out[9].contains("(cached)"), "{}", out[9]);
    assert!(!out[9].contains("rust macros are powerful"), "{}", out[9]);
    assert!(
        out[9].contains("rust is the systems language"),
        "{}",
        out[9]
    );
    let _ = std::fs::remove_file(&f);
}

// ---------- #54 salience floor ----------

#[test]
fn salience_floor_hides_from_recall_list_and_stats_but_not_get() {
    // #54: below 0.2 a record is hidden from every surface that
    // shows memories — recall ranking, `list`, stats live counts —
    // but `get` by explicit id still returns it. A superseded record
    // is hidden the same way (verify, not new: v1.5.0's live_records
    // already excluded it from list and stats).
    let f = tmpfile("floor");
    append_record(
        &f,
        rec(RecordType::Fact, "dreg below the floor about rust", 0.1),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "keeper at the floor about rust", 0.2),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "normal keeper about rust", 0.5)).unwrap();
    let mut fix = Record::new(
        RecordType::Correction,
        0.9,
        0,
        "corrected keeper about rust".to_string(),
    );
    fix.supersedes = 3;
    append_record(&f, fix).unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    // Lib level: recall ranking and visibility.
    let (picked, _) = recall(&data.records, "rust", 1000, now);
    let mut picked_ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    picked_ids.sort_unstable();
    assert_eq!(picked_ids, vec![2, 4], "0.1 dreg and superseded #3 hidden");
    let visible: Vec<u64> = visible_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(visible, vec![2, 4]);
    // Stats: the live counts reflect only >= 0.2 records, and the
    // exclusion is visible on its own line — not in the
    // superseded/expired bucket.
    let stats = stats_text(&data.records, 0, now);
    assert!(stats.contains("live_records: 2\n"), "{stats}");
    assert!(stats.contains("superseded_or_expired: 1\n"), "{stats}");
    assert!(stats.contains("below_salience_floor: 1\n"), "{stats}");
    assert!(
        stats.contains("live_by_type: fact=1 preference=0 episode=0 correction=1"),
        "{stats}"
    );
    // CLI level: `list` and `recall` hide #1 and #3; `get #1` still
    // returns the dreg, with no superseded/expired marker (it is
    // neither — just below the floor).
    let (ok, out) = cli(&f, &["list"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("#2 [fact]") && out.contains("#4 [correction]"),
        "{out}"
    );
    assert!(
        !out.contains("#1 [fact]") && !out.contains("#3 [fact]"),
        "{out}"
    );
    let (ok, out) = cli(&f, &["recall", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("keeper at the floor") && out.contains("corrected keeper"),
        "{out}"
    );
    assert!(
        !out.contains("dreg below the floor") && !out.contains("normal keeper"),
        "{out}"
    );
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok, "{out}");
    assert!(out.contains("dreg below the floor"), "{out}");
    assert!(!out.contains("superseded or expired"), "{out}");
    let (ok, out) = cli(&f, &["stats"]);
    assert!(ok, "{out}");
    assert!(out.contains("live_records: 2\n"), "{out}");
    assert!(out.contains("below_salience_floor: 1\n"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #57 counts-only audit ----------

#[test]
fn counts_only_paths_never_print_record_text() {
    // #57: audit — every path that reports counts must print counts
    // only. Seed records with distinctive marker strings, call each
    // counts-only path, and assert no marker appears in the output.
    let f = tmpfile("audit");
    append_record(
        &f,
        rec(RecordType::Fact, "MARKER_ALPHA_7f3a invoice fact", 0.9),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Preference, "MARKER_BETA_7f3a prefers rust", 0.9),
    )
    .unwrap();
    append_record(
        &f,
        rec(
            RecordType::Episode,
            "MARKER_GAMMA_7f3a debugged all day",
            0.9,
        ),
    )
    .unwrap();
    // A recall first, so `tokens` has a ledger entry to report (its
    // "by query" line prints the query, never record text).
    let (ok, out) = cli(&f, &["recall", "invoice"]);
    assert!(ok, "{out}");
    let markers = ["MARKER_ALPHA_7f3a", "MARKER_BETA_7f3a", "MARKER_GAMMA_7f3a"];
    let assert_clean = |label: &str, text: &str| {
        for m in markers {
            assert!(!text.contains(m), "{label} leaked {m}: {text}");
        }
    };
    let (ok, out) = cli(&f, &["stats"]);
    assert!(ok, "{out}");
    assert_clean("stats", &out);
    let (ok, out) = cli(&f, &["tokens"]);
    assert!(ok, "{out}");
    assert_clean("tokens", &out);
    let (ok, out) = cli(&f, &["dedup", "--dry-run"]);
    assert!(ok, "{out}");
    assert_clean("dedup --dry-run", &out);
    let (ok, out) = cli(&f, &["sleep"]);
    assert!(ok, "{out}");
    assert_clean("sleep", &out);
    let (ok, out) = cli(&f, &["dedup", "--compact"]);
    assert!(ok, "{out}");
    assert_clean("dedup --compact", &out);
    let (ok, out) = cli(&f, &["compact"]);
    assert!(ok, "{out}");
    assert_clean("compact", &out);
    let replies = mcp(&f, &[r#"{"name":"stats","arguments":{}}"#]);
    assert_clean("MCP stats", &replies[0]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// --- Section G: caching & reuse (#62, #64, #65, #68, #69, #70) ---

/// Record ids in a recall's output lines, in order.
fn recall_ids(o: &str) -> Vec<u64> {
    o.lines()
        .filter_map(|l| {
            l.strip_prefix('#')
                .and_then(|s| s.split(' ').next())
                .and_then(|s| s.parse().ok())
        })
        .collect()
}

/// The etag on a recall's receipt line (`tokens used: X / Y, N
/// records, etag: <hex>`), or empty when there is none.
fn etag_of(o: &str) -> String {
    o.lines()
        .find(|l| l.contains("etag: "))
        .and_then(|l| l.split("etag: ").nth(1))
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

#[test]
fn mcp_ranking_cache_reuses_ranking_across_renderings() {
    // #62: the same query with full=true then full=false must
    // return identical picked ids in identical order — the ranking
    // was reused — and the second call must NOT be a #61 text-cache
    // hit (the rendering differs, so the text cache cannot hit).
    let f = tmpfile("ranking-cache");
    append_record(
        &f,
        rec(RecordType::Fact, "rust ownership borrow checker", 0.9),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "rust cargo workspace modules", 0.9),
    )
    .unwrap();
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust","full":true}}"#,
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(!out[0].contains("(cached)"), "{}", out[0]);
    assert!(
        !out[1].contains("(cached)"),
        "second recall must be a ranking-cache hit, not a text-cache hit: {}",
        out[1]
    );
    assert_eq!(
        recall_ids(&out[0]),
        recall_ids(&out[1]),
        "picked ids must match across renderings:\n{}\n{}",
        out[0],
        out[1]
    );
    assert!(!etag_of(&out[1]).is_empty(), "{}", out[1]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn mcp_session_bundle_reused_and_recomputed_after_write() {
    // #64: two standard session-start recalls return identical
    // output, the second served from the bundle (marked `(bundle)`);
    // after a remember the next one recomputes and the new
    // preference appears, unmarked.
    let f = tmpfile("bundle");
    append_record(
        &f,
        rec(RecordType::Preference, "prefers rust for backend work", 0.9),
    )
    .unwrap();
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"","session_start":true}}"#,
            r#"{"name":"recall","arguments":{"query":"","session_start":true}}"#,
            r#"{"name":"remember","arguments":{"text":"prefers python for data scripts","type":"preference","salience":0.9}}"#,
            r#"{"name":"recall","arguments":{"query":"","session_start":true}}"#,
        ],
    );
    assert_eq!(out.len(), 4, "{out:?}");
    assert!(out[0].contains("prefers rust"), "{}", out[0]);
    assert!(
        !out[0].contains("(bundle)"),
        "first bundle computation is not a serve: {}",
        out[0]
    );
    assert_eq!(
        out[1],
        format!("{} (bundle)", out[0]),
        "second session-start recall must be the bundle, byte-identical plus the marker"
    );
    assert!(out[2].contains("stored #"), "{}", out[2]);
    assert!(out[3].contains("prefers python"), "{}", out[3]);
    assert!(out[3].contains("prefers rust"), "{}", out[3]);
    assert!(
        !out[3].contains("(bundle)"),
        "after a remember the bundle recomputes: {}",
        out[3]
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn mcp_hot_set_pins_most_returned_in_session_bundle() {
    // #65: after three recalls returning record #1 (each a distinct
    // query, so #61 does not swallow them), the session-start
    // bundle serves #1 first even though #2 has higher salience —
    // the hot set (top 20 most-returned) drives the ordering.
    let f = tmpfile("hotset");
    append_record(
        &f,
        rec(RecordType::Preference, "prefers rust for backend work", 0.9),
    )
    .unwrap();
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust backend"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust server"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust code"}}"#,
            r#"{"name":"remember","arguments":{"text":"prefers tea in the morning","type":"preference","salience":1.0}}"#,
            r#"{"name":"recall","arguments":{"query":"","session_start":true}}"#,
        ],
    );
    assert_eq!(out.len(), 5, "{out:?}");
    for (i, o) in out.iter().enumerate().take(3) {
        assert_eq!(
            recall_ids(o),
            vec![1],
            "recall {i} must return only #1: {o}"
        );
    }
    assert!(out[3].contains("stored #2"), "{}", out[3]);
    assert_eq!(
        recall_ids(&out[4]),
        vec![1, 2],
        "hot record #1 must come first despite lower salience (0.9 vs 1.0): {}",
        out[4]
    );
    assert!(
        !out[4].contains("(bundle)"),
        "this is the bundle's first computation: {}",
        out[4]
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn mcp_etag_returns_unchanged_then_fresh_after_write() {
    // #68: recall -> note the etag -> recall with that etag ->
    // `unchanged` and NO record text; a different query's etag
    // does not match; after a remember the same etag returns
    // fresh results. Each phase runs its own server process: the
    // etag depends only on the recall key + file stat, so it is
    // stable across processes.
    let f = tmpfile("etag");
    append_record(
        &f,
        rec(RecordType::Fact, "rust ownership borrow checker", 0.9),
    )
    .unwrap();
    let out = mcp(&f, &[r#"{"name":"recall","arguments":{"query":"rust"}}"#]);
    assert_eq!(out.len(), 1, "{out:?}");
    let etag = etag_of(&out[0]);
    assert_eq!(etag.len(), 16, "{}", out[0]);
    let same = format!(r#"{{"name":"recall","arguments":{{"query":"rust","etag":"{etag}"}}}}"#);
    let out = mcp(&f, &[&same]);
    assert_eq!(
        out[0],
        format!("unchanged (etag {etag})"),
        "matching etag must return unchanged with no record text: {}",
        out[0]
    );
    assert!(
        !out[0].contains("rust ownership"),
        "unchanged reply must carry no record text: {}",
        out[0]
    );
    // A different query's etag does not match.
    let other = format!(r#"{{"name":"recall","arguments":{{"query":"python","etag":"{etag}"}}}}"#);
    let out = mcp(&f, &[&other]);
    assert!(
        !out[0].starts_with("unchanged"),
        "another query's etag must not match: {}",
        out[0]
    );
    // After a remember the same etag returns fresh results.
    let out = mcp(
        &f,
        &[
            r#"{"name":"remember","arguments":{"text":"rust cargo workspace modules","type":"fact","salience":0.9}}"#,
            &same,
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(
        !out[1].starts_with("unchanged"),
        "after a write the etag must have changed: {}",
        out[1]
    );
    assert!(out[1].contains("rust cargo"), "{}", out[1]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn mcp_stats_cached_within_session_and_fresh_after_write() {
    // #69: two stats calls in one server process return identical
    // text; after a remember, stats reflects the new record
    // immediately (the file stat changed, so the 60s TTL does not
    // apply).
    let f = tmpfile("stats-cache");
    append_record(
        &f,
        rec(RecordType::Fact, "rust ownership borrow checker", 0.9),
    )
    .unwrap();
    let out = mcp(
        &f,
        &[
            r#"{"name":"stats","arguments":{}}"#,
            r#"{"name":"stats","arguments":{}}"#,
            r#"{"name":"remember","arguments":{"text":"rust cargo workspace modules","type":"fact","salience":0.9}}"#,
            r#"{"name":"stats","arguments":{}}"#,
        ],
    );
    assert_eq!(out.len(), 4, "{out:?}");
    assert_eq!(out[0], out[1], "two stats calls must be identical");
    assert!(out[0].contains("live_records: 1"), "{}", out[0]);
    assert!(out[2].contains("stored #2"), "{}", out[2]);
    assert!(out[3].contains("live_records: 2"), "{}", out[3]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn mcp_list_prefetch_serves_next_page_cached() {
    // #70: page 1 then page 2 of a 25-record list — page 2 is
    // served from the prefetch (marked `(cached)` on its first
    // line), with no overlap or gaps; a different page size
    // computes fresh.
    let f = tmpfile("pages-prefetch");
    for i in 1..=25 {
        append_record(
            &f,
            rec(RecordType::Fact, &format!("memory number {i}"), 0.5),
        )
        .unwrap();
    }
    let out = mcp(
        &f,
        &[
            r#"{"name":"list","arguments":{}}"#,
            r#"{"name":"list","arguments":{"cursor":6}}"#,
            r#"{"name":"list","arguments":{"limit":2}}"#,
        ],
    );
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(
        !out[0].starts_with("(cached)"),
        "page 1 is computed, not prefetched: {}",
        out[0]
    );
    assert!(
        out[1].starts_with("(cached)\n"),
        "page 2 must be served from the prefetch: {}",
        out[1]
    );
    assert!(out[1].ends_with("next cursor: end"), "{}", out[1]);
    assert_eq!(recall_ids(&out[0]), (6..=25).rev().collect::<Vec<u64>>());
    assert_eq!(recall_ids(&out[1]), vec![5, 4, 3, 2, 1]);
    assert!(
        !out[2].starts_with("(cached)"),
        "a different page size is a fresh compute: {}",
        out[2]
    );
    assert_eq!(recall_ids(&out[2]), vec![25, 24]);
    let mut all = recall_ids(&out[0]);
    all.extend(recall_ids(&out[1]));
    all.sort_unstable();
    assert_eq!(all, (1..=25).collect::<Vec<u64>>(), "no overlap, no gaps");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

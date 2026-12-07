//! Forget markers stay out of the way, recall filters by type and caps long
//! records, and the LARP-05 / LARP-10 hardening.

use larp_memory::{
    append_record, display_text, forget_marker, live_records, now_unix, read_file, recall,
    recall_with, stats_text, visible_records, Filter, RecallOptions, Record, RecordType,
    MAX_TOTAL_DECODED_BYTES,
};
use std::io::Write;
use std::path::PathBuf;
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
        },
        max_record_chars: None,
    };
    let (picked, _) = recall_with(&data.records, "", 1000, &opts, None, None, now);
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].record.rtype, RecordType::Preference);
    let opts = RecallOptions {
        filter: Filter {
            tag: Some("proj".into()),
            types: vec![RecordType::Correction, RecordType::Episode],
        },
        max_record_chars: None,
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
    let long = "x".repeat(4000);
    append_record(&f, rec(RecordType::Fact, &long, 1.0)).unwrap();
    append_record(&f, rec(RecordType::Fact, "short one", 0.5)).unwrap();
    let data = read_file(&f).unwrap();
    let now = now_unix();
    // Uncapped: the 1001-token record does not fit 300 tokens.
    let (picked, _) = recall(&data.records, "", 300, now);
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].record.id, 2);
    // Capped at 200 chars: both fit, best first, budget counts the cap.
    let opts = RecallOptions {
        filter: Filter::default(),
        max_record_chars: Some(200),
    };
    let (picked, used) = recall_with(&data.records, "", 300, &opts, None, None, now);
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert_eq!(ids, vec![1, 2]);
    assert!(used < 100, "used {used}");
    let shown = display_text(picked[0].record, Some(200));
    assert!(shown.starts_with(&"x".repeat(200)));
    assert!(
        shown.ends_with("… [+3800 chars; full text: larp get 1]"),
        "{shown}"
    );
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
    let (ok, out) = cli(&f, &["recall", "--max-record-chars", "20"]);
    assert!(ok, "{out}");
    assert!(out.contains("full text: larp get 2]"), "{out}");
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
    assert!(
        out[6].contains("[+450 chars; full text: larp get 2]"),
        "{}",
        out[6]
    );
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
fn append_after_midfile_damage_saves_the_cut_bytes() {
    // LARP-10: one damaged frame in the middle used to make the next append
    // truncate every later valid record with no copy.
    let f = tmpfile("midfile");
    for i in 0..6 {
        append_record(
            &f,
            rec(RecordType::Fact, &format!("memory number {i}"), 0.5),
        )
        .unwrap();
    }
    let mut bytes = std::fs::read(&f).unwrap();
    let mid = bytes.len() / 3;
    bytes[mid] ^= 0xFF;
    std::fs::write(&f, &bytes).unwrap();
    let good_len = read_file(&f).unwrap().good_len;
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
        bytes[good_len..].to_vec()
    );
    let data = read_file(&f).unwrap();
    assert!(!data.torn);
    assert_eq!(data.records.last().unwrap().text, "after the damage");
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
    // full=true with a cap: the cap marker, as before.
    assert!(out[4].contains("[+"), "{}", out[4]);
    assert!(out[4].contains("full text: larp get 1"), "{}", out[4]);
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

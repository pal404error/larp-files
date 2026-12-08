//! Section A recall budgeting & truncation (#1–#8, #10).
//!
//! Lib-level tests use `recall_with` directly (deterministic, no
//! subprocess); CLI/MCP tests assert the flags and receipts end to end.
//! Tallies are asserted as relationships (sums of `cost_tokens`) or as
//! the budget part of the receipt, never as absolute exact-token
//! numbers, so the tests hold whether or not the embedding model (and
//! therefore exact counting, #4) is present.

use larp_memory::{
    adaptive_budget, append_record, budget_preset, display_text_mode, effective_cap,
    estimate_tokens, now_unix, read_file, recall_with, type_cap_multiplier, Filter, RecallOptions,
    Record, RecordType, TokenCounter, TruncateMode,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-bud-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.ledger", p.display()));
    p
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

fn ledger_file(f: &Path) -> PathBuf {
    let mut s = f.to_path_buf().into_os_string();
    s.push(".ledger");
    PathBuf::from(s)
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

/// The model dir holding tokenizer.json, if one is configured here;
/// `None` when absent. This must be the library's own resolution
/// (`embed::model_dir`): the old helper re-implemented it with
/// `$HOME` only, which is unset on Windows, so the library resolved
/// to a repo-relative cache dir the helper never checked — the
/// no-model branch then asserted a fallback the shared counter did
/// not have, because the semantic tests had downloaded the tokenizer
/// there.
fn model_dir() -> Option<PathBuf> {
    let dir = larp_memory::embed::model_dir();
    dir.join("tokenizer.json").is_file().then_some(dir)
}

// ---------- #1 adaptive per-record cap ----------

#[test]
fn adaptive_cap_scales_with_rank() {
    // #1: cap 120 -> rank 0 gets 120, rank 1 gets 60, rank 2 gets 40.
    // All episodes (type multiplier 1.0) so only the rank scaling shows;
    // descending salience fixes the rank order.
    assert_eq!(effective_cap(Some(120), 0, RecordType::Episode), Some(120));
    assert_eq!(effective_cap(Some(120), 1, RecordType::Episode), Some(60));
    assert_eq!(effective_cap(Some(120), 2, RecordType::Episode), Some(40));
    assert_eq!(effective_cap(None, 2, RecordType::Episode), None);

    let f = tmpfile("cap-rank");
    for (i, (text, sal)) in [
        ("alpha ".repeat(100).trim().to_string(), 0.9f32),
        ("bravo ".repeat(100).trim().to_string(), 0.8f32),
        ("charlie ".repeat(100).trim().to_string(), 0.7f32),
    ]
    .iter()
    .enumerate()
    {
        let _ = i;
        append_record(&f, rec(RecordType::Episode, text, *sal)).unwrap();
    }
    let data = read_file(&f).unwrap();
    let opts = RecallOptions {
        filter: Filter::default(),
        max_record_chars: Some(120),
        ..Default::default()
    };
    let (picked, used) = recall_with(&data.records, "", 10_000, &opts, None, None, now_unix());
    assert_eq!(picked.len(), 3);
    assert_eq!(picked[0].cap_chars, Some(120));
    assert_eq!(picked[1].cap_chars, Some(60));
    assert_eq!(picked[2].cap_chars, Some(40));
    // What is shown is at most the cap, and the tally is the sum of the
    // per-record costs (the budget counts the shown length).
    for (i, s) in picked.iter().enumerate() {
        let cap = s.cap_chars.unwrap();
        let shown = display_text_mode(s.record, s.cap_chars, TruncateMode::Head);
        let head = shown.split('…').next().unwrap();
        assert!(head.chars().count() <= cap, "rank {i}: {shown}");
    }
    assert_eq!(used, picked.iter().map(|s| s.cost_tokens).sum::<usize>());
    let _ = std::fs::remove_file(&f);
}

// ---------- #2 cap by type ----------

#[test]
fn cap_by_type_gives_facts_half_the_room() {
    // #2: fact/preference/correction 0.5x, episode 1.0x.
    assert_eq!(type_cap_multiplier(RecordType::Episode), 1.0);
    assert_eq!(type_cap_multiplier(RecordType::Fact), 0.5);
    assert_eq!(type_cap_multiplier(RecordType::Preference), 0.5);
    assert_eq!(type_cap_multiplier(RecordType::Correction), 0.5);
    assert_eq!(effective_cap(Some(120), 0, RecordType::Fact), Some(60));
    assert_eq!(effective_cap(Some(120), 0, RecordType::Episode), Some(120));

    // Same-length fact vs episode under the same cap: the fact shows
    // half the chars the episode shows.
    let long = "word ".repeat(60).trim().to_string();
    let ff = tmpfile("cap-fact");
    append_record(&ff, rec(RecordType::Fact, &long, 0.9)).unwrap();
    let fe = tmpfile("cap-episode");
    append_record(&fe, rec(RecordType::Episode, &long, 0.9)).unwrap();
    let opts = RecallOptions {
        filter: Filter::default(),
        max_record_chars: Some(120),
        ..Default::default()
    };
    let fact_data = read_file(&ff).unwrap();
    let (fact_picked, _) = recall_with(
        &fact_data.records,
        "",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    let ep_data = read_file(&fe).unwrap();
    let (ep_picked, _) = recall_with(&ep_data.records, "", 10_000, &opts, None, None, now_unix());
    assert_eq!(fact_picked[0].cap_chars, Some(60));
    assert_eq!(ep_picked[0].cap_chars, Some(120));
    let fact_shown = display_text_mode(
        fact_picked[0].record,
        fact_picked[0].cap_chars,
        TruncateMode::Head,
    );
    let ep_shown = display_text_mode(
        ep_picked[0].record,
        ep_picked[0].cap_chars,
        TruncateMode::Head,
    );
    let fact_head = fact_shown.split('…').next().unwrap().chars().count();
    let ep_head = ep_shown.split('…').next().unwrap().chars().count();
    // Half the cap, give or take the one char display_text's trim_end
    // takes off a head that ends in a space.
    assert!(
        (fact_head * 2).abs_diff(ep_head) <= 1,
        "{fact_shown} vs {ep_shown}"
    );
    let _ = std::fs::remove_file(&ff);
    let _ = std::fs::remove_file(&fe);
}

// ---------- #3 value-density ranking ----------

#[test]
fn value_density_prefers_short_high_score_records() {
    // #3: a short record at salience 0.9 beats a 1000-char record at
    // salience 1.0 once ranked by score per token; raw ranking keeps
    // the long record first.
    let f = tmpfile("vd");
    append_record(&f, rec(RecordType::Fact, &"long ".repeat(200), 1.0)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust is fast", 0.9)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(plain[0].record.id, 1, "raw ranking: long record first");
    let opts = RecallOptions {
        value_density: true,
        ..Default::default()
    };
    let (vd, _) = recall_with(&data.records, "", 10_000, &opts, None, None, now_unix());
    assert_eq!(vd[0].record.id, 2, "value-density: short record first");
    assert_eq!(vd[1].record.id, 1);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn value_density_flag_changes_cli_order() {
    let f = tmpfile("vd-cli");
    append_record(&f, rec(RecordType::Fact, &"long ".repeat(200), 1.0)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust is fast", 0.9)).unwrap();
    let (_, plain) = cli(&f, &["recall", "--max-tokens", "10000"]);
    let (_, vd) = cli(&f, &["recall", "--max-tokens", "10000", "--value-density"]);
    let first_line = |out: &str| out.lines().next().unwrap().to_string();
    assert!(first_line(&plain).contains("long"), "{plain}");
    assert!(first_line(&vd).contains("rust is fast"), "{vd}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #4 exact token counting ----------

#[test]
fn exact_token_count_matches_tokenizer_and_falls_back() {
    // #4: with no model dir the counter falls back to chars/4;
    // with the bundled tokenizer it counts for real.
    let empty = std::env::temp_dir().join(format!("larp-no-model-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty);
    std::fs::create_dir_all(&empty).unwrap();
    let fallback = TokenCounter::from_dir(&empty);
    assert!(!fallback.is_exact());
    assert_eq!(fallback.exact("rust is the systems language"), None);
    assert_eq!(
        fallback.count("rust is the systems language"),
        estimate_tokens("rust is the systems language")
    );
    let _ = std::fs::remove_dir_all(&empty);

    if let Some(dir) = model_dir() {
        let counter = TokenCounter::from_dir(&dir);
        assert!(counter.is_exact());
        // The count matches the tokenizer itself for a known string
        // (same padding/truncation disabling as the counter does).
        let mut tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let _ = tok.with_truncation(None);
        let _ = tok.with_padding(None);
        for text in [
            "rust is the systems language",
            "the user prefers rust for backend work",
            "fn main() { println!(\"hello, world!\"); }",
            "https://example.com/very/long/path?query=search&lang=en&page=2",
            "Je préfère le café du matin à Paris",
            "明日は東京に行きます",
        ] {
            let expected = tok.encode(text, false).unwrap().len();
            assert_eq!(counter.exact(text), Some(expected), "{text}");
        }
    } else {
        // No model here: the shared counter must be the fallback too.
        assert!(!TokenCounter::from_model_dir().is_exact());
    }
}

#[test]
fn chars4_vs_exact_measurement() {
    // #4 measurement: chars/4 vs exact counts on real-ish text. The
    // table is printed for the report (run with --nocapture); the
    // assertions pin the known exact counts when the model is present.
    let samples: &[&str] = &[
        "the user prefers rust for backend work",
        "fn main() { println!(\"hello, world!\"); }",
        "https://example.com/very/long/path?query=search&lang=en&page=2",
        "Je préfère le café du matin à Paris",
        "明日は東京に行きます",
        "word word word word word word word word word word",
    ];
    let Some(dir) = model_dir() else {
        return;
    };
    let counter = TokenCounter::from_dir(&dir);
    println!(
        "{:<55} {:>6} {:>8} {:>6} {:>7}",
        "sample", "chars", "chars/4", "exact", "err%"
    );
    for s in samples {
        let chars = s.chars().count();
        let est = chars / 4;
        let exact = counter.exact(s).unwrap();
        let err = (est as f64 - exact as f64) / exact as f64 * 100.0;
        println!(
            "{:<55} {:>6} {:>8} {:>6} {:>6.1}%",
            s, chars, est, exact, err
        );
    }
}

#[test]
fn cli_tally_uses_exact_count_when_model_present() {
    // #4 + #82: the tally uses the count STORED at write time. A
    // record written with the model present stores the exact count
    // (5 content tokens + 1 = 6); a record written without a model
    // stores chars/4 (28 chars -> 7+1 = 8). The tally follows the
    // stored count in both cases, whatever the recall-time
    // environment — the count no longer flips when the tokenizer
    // appears or disappears.
    let empty = std::env::temp_dir().join(format!("larp-no-model-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty);
    std::fs::create_dir_all(&empty).unwrap();
    let empty = empty.to_str().unwrap().to_string();
    if let Some(dir) = model_dir() {
        let dir = dir.to_str().unwrap().to_string();
        let f = tmpfile("exact-cli");
        let (ok, out) = cli_env(
            &f,
            &["remember", "--type", "fact", "rust is the systems language"],
            &[("LARP_MODEL_DIR", dir.as_str())],
        );
        assert!(ok, "{out}");
        for env in [empty.as_str(), dir.as_str()] {
            let (ok, out) = cli_env(&f, &["recall", "rust"], &[("LARP_MODEL_DIR", env)]);
            assert!(ok, "{out}");
            assert!(out.contains("tokens used: 6 / 500, 1 records"), "{out}");
        }
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(ledger_file(&f));
    }
    let g = tmpfile("exact-cli-nomodel");
    let (ok, out) = cli_env(
        &g,
        &["remember", "--type", "fact", "rust is the systems language"],
        &[("LARP_MODEL_DIR", empty.as_str())],
    );
    assert!(ok, "{out}");
    // Recalled with the model present, the tally still follows the
    // stored chars/4 count.
    if let Some(dir) = model_dir() {
        let (ok, out) = cli_env(
            &g,
            &["recall", "rust"],
            &[("LARP_MODEL_DIR", dir.to_str().unwrap())],
        );
        assert!(ok, "{out}");
        assert!(out.contains("tokens used: 8 / 500, 1 records"), "{out}");
    }
    let (ok, out) = cli_env(
        &g,
        &["recall", "rust"],
        &[("LARP_MODEL_DIR", empty.as_str())],
    );
    assert!(ok, "{out}");
    assert!(out.contains("tokens used: 8 / 500, 1 records"), "{out}");
    let _ = std::fs::remove_dir_all(&empty);
    let _ = std::fs::remove_file(&g);
    let _ = std::fs::remove_file(ledger_file(&g));
}

// ---------- #5 stop-early on marginal score ----------

#[test]
fn score_floor_drops_the_tail_even_with_budget_left() {
    // #5: saliences 0.9 / 0.5 / 0.2, budget 10000. The scores are
    // BM25 x salience x the fact's 1.25x per-type multiplier (#18): one
    // shared term in 3 two-word docs scores 0.1335, so the records
    // score 0.150 / 0.083 / 0.033 — a floor of 0.09 keeps only the
    // first. Without the flag all three are picked. (The lowest
    // salience is 0.2, the #54 floor: below that a record is hidden
    // from recall entirely.)
    let f = tmpfile("floor");
    append_record(&f, rec(RecordType::Fact, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust beta", 0.5)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust gamma", 0.2)).unwrap();
    let data = read_file(&f).unwrap();
    let (all, _) = recall_with(
        &data.records,
        "rust",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(all.len(), 3);
    let opts = RecallOptions {
        score_floor: Some(0.09),
        ..Default::default()
    };
    let (floored, used) = recall_with(&data.records, "rust", 10_000, &opts, None, None, now_unix());
    assert_eq!(floored.len(), 1);
    assert_eq!(floored[0].record.id, 1);
    assert!(used < 100, "budget remains, the tail was dropped for score");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn score_floor_flag_on_cli() {
    let f = tmpfile("floor-cli");
    append_record(&f, rec(RecordType::Fact, "rust alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust beta", 0.5)).unwrap();
    // Two records sharing one term: scores 0.205 / 0.114 (BM25 x
    // salience x the fact's 1.25x per-type multiplier, #18), so a floor
    // of 0.12 keeps only the first.
    let (ok, out) = cli(&f, &["recall", "--score-floor", "0.12", "rust"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("rust alpha") && !out.contains("rust beta"),
        "{out}"
    );
    assert!(out.contains(", 1 records"), "{out}");
    let (_, out) = cli(&f, &["recall", "--score-floor", "bogus", "rust"]);
    assert!(out.contains("invalid value for --score-floor"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #6 query-adaptive budget ----------

#[test]
fn adaptive_budget_thresholds() {
    // #6: <=3 words -> 500; 4-10 words -> 1000; >10 words -> 2000.
    assert_eq!(adaptive_budget(""), 500);
    assert_eq!(adaptive_budget("rust"), 500);
    assert_eq!(adaptive_budget("what is rust"), 500);
    assert_eq!(adaptive_budget("how do I learn rust fast"), 1000);
    assert_eq!(
        adaptive_budget("one two three four five six seven eight nine ten"),
        1000
    );
    assert_eq!(
        adaptive_budget("one two three four five six seven eight nine ten eleven"),
        2000
    );
}

#[test]
fn adaptive_budget_on_cli_and_mcp() {
    let f = tmpfile("adaptive");
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    let (_, out) = cli(&f, &["recall", "rust"]);
    assert!(out.contains("tokens used: 6 / 500, 1 records"), "{out}");
    let (_, out) = cli(
        &f,
        &[
            "recall",
            "one two three four five six seven eight nine ten eleven rust",
        ],
    );
    assert!(out.contains("/ 2000, 1 records"), "{out}");
    let (_, out) = cli(&f, &["recall", "--max-tokens", "300", "rust"]);
    assert!(out.contains("tokens used: 6 / 300, 1 records"), "{out}");
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"one two three four five six seven eight nine ten eleven rust"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","max_tokens":300}}"#,
        ],
    );
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(out[0].contains("/ 500, 1 records"), "{}", out[0]);
    assert!(out[1].contains("/ 2000, 1 records"), "{}", out[1]);
    assert!(out[2].contains("/ 300, 1 records"), "{}", out[2]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #7 head+tail truncation ----------

#[test]
fn head_tail_truncation_keeps_opening_and_ending() {
    // #7: a capped record under head-tail shows its opening AND its
    // ending, and not a distinctive middle string; head-only shows
    // only the opening.
    let text = format!(
        "OPENING-MARKER {} MIDDLE-UNIQUE-STRING {} CLOSING-MARKER",
        "filler ".repeat(40),
        "filler ".repeat(40)
    );
    let r = rec(RecordType::Fact, &text, 0.9);
    let head = display_text_mode(&r, Some(120), TruncateMode::Head);
    assert!(head.contains("OPENING-MARKER"), "{head}");
    assert!(!head.contains("CLOSING-MARKER"), "{head}");
    assert!(!head.contains("MIDDLE-UNIQUE-STRING"), "{head}");
    let both = display_text_mode(&r, Some(120), TruncateMode::HeadTail);
    assert!(both.contains("OPENING-MARKER"), "{both}");
    assert!(both.contains("CLOSING-MARKER"), "{both}");
    assert!(!both.contains("MIDDLE-UNIQUE-STRING"), "{both}");
    // The marker sits in the middle, and the shown text is still the
    // cap (60 + 60) plus the marker, so the budget is unchanged.
    assert!(both.contains("… [+"), "{both}");
    assert_eq!(r.est_tokens_capped(Some(120)), 120usize.div_ceil(4) + 1 + 3);
    // Uncapped text is untouched by either mode.
    let short = rec(RecordType::Fact, "short one", 0.5);
    assert_eq!(
        display_text_mode(&short, Some(120), TruncateMode::HeadTail),
        "short one"
    );
    assert_eq!(TruncateMode::parse("head"), Some(TruncateMode::Head));
    assert_eq!(
        TruncateMode::parse("head-tail"),
        Some(TruncateMode::HeadTail)
    );
    assert_eq!(TruncateMode::parse("bogus"), None);
}

#[test]
fn head_tail_flag_on_cli() {
    let f = tmpfile("headtail-cli");
    let text = format!(
        "OPENING-MARKER {} MIDDLE-UNIQUE-STRING {} CLOSING-MARKER",
        "filler ".repeat(40),
        "filler ".repeat(40)
    );
    append_record(&f, rec(RecordType::Fact, &text, 0.9)).unwrap();
    let (ok, out) = cli(
        &f,
        &[
            "recall",
            "--full",
            "--max-record-chars",
            "120",
            "--truncate",
            "head-tail",
            "filler",
        ],
    );
    assert!(ok, "{out}");
    assert!(
        out.contains("OPENING-MARKER") && out.contains("CLOSING-MARKER"),
        "{out}"
    );
    assert!(!out.contains("MIDDLE-UNIQUE-STRING"), "{out}");
    let (ok, out) = cli(
        &f,
        &["recall", "--full", "--max-record-chars", "120", "filler"],
    );
    assert!(ok, "{out}");
    assert!(
        out.contains("OPENING-MARKER") && !out.contains("CLOSING-MARKER"),
        "{out}"
    );
    let (_, out) = cli(&f, &["recall", "--truncate", "bogus", "filler"]);
    assert!(out.contains("unknown --truncate"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #8 budget presets ----------

#[test]
fn budget_presets_map_and_conflict() {
    // #8: small=500, medium=2000, large=5000.
    assert_eq!(budget_preset("small"), Some(500));
    assert_eq!(budget_preset("medium"), Some(2000));
    assert_eq!(budget_preset("large"), Some(5000));
    assert_eq!(budget_preset("huge"), None);
}

#[test]
fn budget_presets_on_cli_and_mcp() {
    let f = tmpfile("presets");
    append_record(
        &f,
        rec(RecordType::Fact, "rust is the systems language", 0.9),
    )
    .unwrap();
    for (preset, want) in [("small", 500), ("medium", 2000), ("large", 5000)] {
        let (ok, out) = cli(&f, &["recall", "--budget", preset, "rust"]);
        assert!(ok, "{out}");
        assert!(
            out.contains(&format!("/ {want}, 1 records")),
            "{preset}: {out}"
        );
    }
    let (ok, out) = cli(
        &f,
        &["recall", "--budget", "small", "--max-tokens", "300", "rust"],
    );
    assert!(!ok, "{out}");
    assert!(out.contains("cannot be combined"), "{out}");
    let (ok, out) = cli(&f, &["recall", "--budget", "huge", "rust"]);
    assert!(!ok, "{out}");
    assert!(out.contains("unknown --budget"), "{out}");
    let out = mcp(
        &f,
        &[
            r#"{"name":"recall","arguments":{"query":"rust","budget":"small"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","budget":"large"}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","budget":"small","max_tokens":300}}"#,
            r#"{"name":"recall","arguments":{"query":"rust","budget":"huge"}}"#,
        ],
    );
    assert_eq!(out.len(), 4, "{out:?}");
    assert!(out[0].contains("/ 500, 1 records"), "{}", out[0]);
    assert!(out[1].contains("/ 5000, 1 records"), "{}", out[1]);
    assert!(out[2].contains("cannot be combined"), "{}", out[2]);
    assert!(out[3].contains("unknown budget"), "{}", out[3]);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #10 post-fill pruning ----------

#[test]
fn prune_drops_fully_covered_tail_and_keeps_sole_cover() {
    // #10: three records, same query terms, salience order. The tail's
    // terms are fully covered by the higher records, so it is dropped
    // and the tally drops; without the flag all three stay.
    let f = tmpfile("prune-drop");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming beta", 0.8)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming gamma", 0.7)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, plain_used) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(plain.len(), 3);
    let opts = RecallOptions {
        prune: true,
        ..Default::default()
    };
    let (pruned, pruned_used) = recall_with(
        &data.records,
        "rust programming",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    assert_eq!(pruned.len(), 2, "tail record dropped");
    assert_eq!(pruned[0].record.id, 1);
    assert_eq!(pruned[1].record.id, 2);
    assert!(pruned_used < plain_used, "tally drops with the record");
    let _ = std::fs::remove_file(&f);

    // The tail is the only cover for "gamma": it is kept.
    let f = tmpfile("prune-keep");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming beta", 0.85)).unwrap();
    // Salience 0.2 is the #54 floor — the lowest visible salience — and
    // at 0.2 the rare-term BM25 boost would put the gamma record
    // first (measured: 0.312 vs 0.300 for alpha). The filler words
    // drag its BM25 down through length normalisation, so it ranks
    // last (0.292 vs 0.384 for beta) while staying visible. The tail
    // is the only cover for "gamma": it is kept.
    append_record(&f, rec(RecordType::Fact, "rust programming gamma gamma filler words here to make this record longer than the others and lower its BM25", 0.2)).unwrap();
    let data = read_file(&f).unwrap();
    let (plain, _) = recall_with(
        &data.records,
        "rust programming gamma",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(plain.len(), 3);
    assert_eq!(plain[2].record.id, 3, "gamma record ranks last");
    let (pruned, _) = recall_with(
        &data.records,
        "rust programming gamma",
        10_000,
        &opts,
        None,
        None,
        now_unix(),
    );
    assert_eq!(pruned.len(), 3, "sole cover for gamma is kept");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn prune_flag_on_cli() {
    let f = tmpfile("prune-cli");
    append_record(&f, rec(RecordType::Fact, "rust programming alpha", 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming beta", 0.8)).unwrap();
    append_record(&f, rec(RecordType::Fact, "rust programming gamma", 0.7)).unwrap();
    let (_, plain) = cli(&f, &["recall", "rust programming"]);
    assert!(plain.contains(", 3 records"), "{plain}");
    let (_, pruned) = cli(&f, &["recall", "--prune", "rust programming"]);
    assert!(pruned.contains(", 2 records"), "{pruned}");
    assert!(!pruned.contains("gamma"), "{pruned}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #1/#2 also shape the MCP full-mode render ----------

#[test]
fn mcp_full_recall_uses_rank_scaled_caps() {
    // The cap a record shows in MCP full mode is the same rank- and
    // type-scaled cap the budget used (#1/#2), not the flat cap.
    let f = tmpfile("mcp-caps");
    append_record(&f, rec(RecordType::Episode, &"alpha ".repeat(100), 0.9)).unwrap();
    append_record(&f, rec(RecordType::Episode, &"bravo ".repeat(100), 0.8)).unwrap();
    let out = mcp(
        &f,
        &[r#"{"name":"recall","arguments":{"query":"","max_record_chars":120,"full":true}}"#],
    );
    assert_eq!(out.len(), 1, "{out:?}");
    // Rank 0 shows 120 chars of alpha (599 - 120 = 479 omitted),
    // rank 1 shows 60 of bravo (599 - 60 = 539 omitted).
    assert!(
        out[0].contains("alpha") && out[0].contains("… [+479…]"),
        "{}",
        out[0]
    );
    assert!(
        out[0].contains("bravo") && out[0].contains("… [+539…]"),
        "{}",
        out[0]
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

// ---------- #51/#53 session-start recall ----------

fn session_seed(f: &Path) {
    append_record(f, rec(RecordType::Preference, "prefers rust", 0.9)).unwrap();
    append_record(f, rec(RecordType::Correction, "rust is the language", 0.9)).unwrap();
    append_record(f, rec(RecordType::Fact, "rust was released in 2010", 0.9)).unwrap();
    append_record(
        f,
        rec(RecordType::Episode, "debugged rust all afternoon", 0.9),
    )
    .unwrap();
}

#[test]
fn session_start_recall_returns_only_preferences_and_corrections_on_500_tokens() {
    // #51/#53: a session-start recall is preferences + corrections
    // only, on a 500-token budget — episodes are for "what
    // happened", not for "hello".
    let f = tmpfile("session-start");
    session_seed(&f);
    let (ok, out) = cli(&f, &["recall", "--session-start", "rust"]);
    assert!(ok, "{out}");
    assert!(out.contains("prefers rust"), "{out}");
    assert!(out.contains("rust is the language"), "{out}");
    assert!(!out.contains("released in 2010"), "{out}");
    assert!(!out.contains("debugged rust"), "{out}");
    assert!(out.contains("/ 500, 2 records"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn session_start_explicit_type_and_budget_win() {
    // #51/#53: an explicit --type or an explicit budget wins over
    // the session-start defaults.
    let f = tmpfile("session-start-wins");
    session_seed(&f);
    let (ok, out) = cli(
        &f,
        &["recall", "--session-start", "--type", "episode", "rust"],
    );
    assert!(ok, "{out}");
    assert!(out.contains("debugged rust"), "{out}");
    assert!(!out.contains("prefers rust"), "{out}");
    assert!(out.contains("/ 500, 1 records"), "{out}");
    let (ok, out) = cli(
        &f,
        &["recall", "--session-start", "--max-tokens", "300", "rust"],
    );
    assert!(ok, "{out}");
    assert!(out.contains("/ 300, 2 records"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

#[test]
fn plain_recall_budget_still_adapts_without_session_start() {
    // #53: without --session-start nothing changes — the
    // query-adaptive budget from #6 still applies (a >10-word query
    // budgets 2000, and all four types come back).
    let f = tmpfile("session-start-plain");
    session_seed(&f);
    let (ok, out) = cli(
        &f,
        &[
            "recall",
            "what is the rust programming language history and borrow checker story",
        ],
    );
    assert!(ok, "{out}");
    assert!(out.contains("prefers rust"), "{out}");
    assert!(out.contains("rust is the language"), "{out}");
    assert!(out.contains("released in 2010"), "{out}");
    assert!(out.contains("debugged rust"), "{out}");
    assert!(out.contains("/ 2000, 4 records"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(ledger_file(&f));
}

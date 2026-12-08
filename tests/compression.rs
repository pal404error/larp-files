//! Section D compression: store less, send less (#31–#40).
//!
//! Lib-level tests use the library functions directly (deterministic,
//! no subprocess); CLI tests assert the surfaces end to end. Numbers
//! printed by these tests are the measured evidence for the CHANGELOG
//! entries — a test that asserts a ratio asserts the MEASURED outcome,
//! not the hoped-for one (notably #31's 512-byte dict and #39's
//! long-mode non-win).

use larp_memory::sidecar::{build_index, load_vectors, sidecar_path, Embedder, Quantisation};
use larp_memory::{
    append_record, dict_path, forget_marker, load_dict, read_file, train_dict, Record, RecordType,
};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-compress-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.dict", p.display()));
    let _ = std::fs::remove_file(format!("{}.vec", p.display()));
    let _ = std::fs::remove_file(format!("{}.ledger", p.display()));
    p
}

fn rec(rtype: RecordType, text: &str) -> Record {
    Record::new(rtype, 0.9, 0, text.to_string())
}

fn file_len(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// The in-file embedding size `larp index` reports for a v4 file
/// ("embeddings: in-file (N bytes)").
fn in_file_embedding_bytes(out: &std::process::Output) -> u64 {
    let text = String::from_utf8_lossy(&out.stdout);
    let marker = "embeddings: in-file (";
    let start = text
        .find(marker)
        .expect("index output must report in-file embeddings");
    let rest = &text[start + marker.len()..];
    let end = rest
        .find(" bytes)")
        .expect("index output must end the byte count");
    rest[..end]
        .parse()
        .expect("in-file embedding byte count must be a number")
}

/// Agent-memory-like text with a shared vocabulary: the "bench corpus"
/// for #31. 150 records train the dictionary; records 150.. are the
/// same-distribution held-out set (new records in the same file).
fn bench_like(i: usize) -> String {
    let topics = [
        "the user prefers rust for backend work and python for data scripts",
        "meeting notes discussed quarterly planning and the invoice template",
        "home base is Ottawa and the client will not pay the outstanding invoice",
        "the user debugged a flaky integration test and found a race condition in the retry logic",
        "the pricing page needs a clearer call to action for the onboarding flow",
        "the user drinks espresso every morning and likes tea in the afternoon",
        "flight to Ahmedabad departs January 7 and the quarterly planning session covered API rate limits",
        "the database migration runbook lists the steps for moving the production tables with zero downtime",
    ];
    format!(
        "{} — follow-up {}: {}",
        topics[i % topics.len()],
        i,
        topics[(i * 3 + 1) % topics.len()]
    )
}

/// Clearly different vocabulary (cooking + gardening + sailing): the
/// adversarial held-out set for #31.
fn held_out_vocab(i: usize) -> String {
    let topics = [
        "simmer the tomato sauce with basil garlic and olive oil for forty minutes",
        "prune the rose bushes before the first frost and mulch the beds with bark",
        "tack the mainsail into the wind and trim the jib sheet for the starboard leg",
        "fold the sourdough gently and proof the loaf overnight in the banneton basket",
        "deadhead the marigolds and water the seedlings at dawn to avoid mildew",
        "reef the sail when the gusts exceed twenty knots and secure the halyard",
    ];
    format!(
        "{} — batch {}: {}",
        topics[i % topics.len()],
        i,
        topics[(i * 5 + 2) % topics.len()]
    )
}

fn append_many(path: &Path, texts: impl Iterator<Item = String>) {
    for t in texts {
        append_record(path, rec(RecordType::Fact, &t)).unwrap();
    }
}

/// Deterministic stub embedder (same shape as the sidecar tests): one
/// fixed vector per `chunk_chars`-sized chunk.
struct StubEmbedder {
    dim: usize,
    chunk_chars: usize,
    calls: Cell<usize>,
}

impl Embedder for StubEmbedder {
    fn model_id(&self) -> &str {
        "test/stub-embedder"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_chunks(&self, text: &str) -> Result<Vec<Vec<f32>>, String> {
        self.calls.set(self.calls.get() + 1);
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let n = text.chars().count().div_ceil(self.chunk_chars).max(1);
        Ok((0..n).map(|i| vec![(i + 1) as f32; self.dim]).collect())
    }
}

#[test]
fn dict_wins_on_same_vocab_and_on_held_out_vocab() {
    // #31: the 512-byte dictionary trained on the file's own records
    // must win on BOTH corpora (the rule in the item). Measured here
    // end to end: growth of the file when 50 records are appended
    // with the dictionary vs without it.
    let train = tmpfile("dict-train");
    append_many(&train, (0..150).map(bench_like));
    let base = file_len(&train);
    let report = train_dict(&train, false).unwrap();
    assert_eq!(report.records, 150);
    assert!(report.dict_bytes > 0 && report.dict_bytes <= 512);
    assert!(dict_path(&train).is_file());

    // Same-vocabulary appends, with the dict.
    append_many(&train, (150..200).map(bench_like));
    let growth_dict_same = file_len(&train) - base;
    // Same appends, no dict (control).
    let control = tmpfile("dict-control-same");
    append_many(&control, (0..150).map(bench_like));
    let control_base = file_len(&control);
    append_many(&control, (150..200).map(bench_like));
    let growth_plain_same = file_len(&control) - control_base;
    println!(
        "#31 same-vocab growth: dict {growth_dict_same}B vs plain {growth_plain_same}B ({:.1}%)",
        100.0 * growth_dict_same as f64 / growth_plain_same as f64
    );
    assert!(
        growth_dict_same < growth_plain_same,
        "dictionary must win on same-vocab appends"
    );

    // Held-out vocabulary appends, with the dict.
    let held = tmpfile("dict-held");
    append_many(&held, (0..150).map(bench_like));
    let held_base = file_len(&held);
    train_dict(&held, false).unwrap();
    append_many(&held, (0..50).map(held_out_vocab));
    let growth_dict_held = file_len(&held) - held_base;
    // Same appends, no dict (control).
    let control_held = tmpfile("dict-control-held");
    append_many(&control_held, (0..150).map(bench_like));
    let control_held_base = file_len(&control_held);
    append_many(&control_held, (0..50).map(held_out_vocab));
    let growth_plain_held = file_len(&control_held) - control_held_base;
    println!(
        "#31 held-out growth: dict {growth_dict_held}B vs plain {growth_plain_held}B ({:.1}%)",
        100.0 * growth_dict_held as f64 / growth_plain_held as f64
    );
    assert!(
        growth_dict_held < growth_plain_held,
        "dictionary must win on held-out vocabulary too"
    );

    // Round-trip: every record decodes exactly with the dictionary.
    let data = read_file(&train).unwrap();
    assert_eq!(data.records.len(), 200);
    assert_eq!(data.records[0].text, bench_like(0));
    assert_eq!(data.records[199].text, bench_like(199));
    let held_data = read_file(&held).unwrap();
    assert_eq!(held_data.records.len(), 200);
    assert_eq!(held_data.records[199].text, held_out_vocab(49));

    for f in [&train, &control, &held, &control_held] {
        let _ = std::fs::remove_file(f);
        let _ = std::fs::remove_file(dict_path(f));
    }
}

#[test]
fn dict_retrain_force_rewrites_and_still_reads() {
    // #31: retraining over an existing dictionary rewrites the file so
    // every frame matches the new dictionary; the file still reads
    // exactly, and save-first backups exist.
    let f = tmpfile("dict-retrain");
    append_many(&f, (0..150).map(bench_like));
    train_dict(&f, false).unwrap();
    append_many(&f, (150..170).map(bench_like));
    // Retraining without --force refuses.
    assert!(train_dict(&f, false).is_err());
    let report = train_dict(&f, true).unwrap();
    assert!(report.rewritten);
    assert!(report.backup.is_some());
    assert!(report.backup.as_ref().unwrap().is_file());
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 170);
    assert_eq!(data.records[169].text, bench_like(169));
    assert!(load_dict(&f).is_some());
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(dict_path(&f));
    if let Some(b) = report.backup {
        let _ = std::fs::remove_file(b);
    }
}

#[test]
fn dict_too_small_file_refuses_to_train() {
    // #31: a file with too little record text cannot train a useful
    // dictionary; the command says so instead of writing a degenerate one.
    let f = tmpfile("dict-small");
    append_record(&f, rec(RecordType::Fact, "tiny")).unwrap();
    assert!(train_dict(&f, false).is_err());
    assert!(!dict_path(&f).exists());
    let _ = std::fs::remove_file(&f);
}

#[test]
fn episode_encodes_smaller_at_level_19_than_fact_at_level_3() {
    // #32, v4: compression levels are per SEGMENT now, not per
    // record — hot segments use zstd 3, cold segments zstd 19. The
    // same natural-prose episode therefore encodes smaller in a cold
    // segment than in a hot one (v3 measured L19 498B vs L3 517B of
    // payload on this text). Episodes reach cold segments through
    // `gc` (records older than a year), so the level-19 benefit
    // applies to aged prose, not to fresh records.
    let prose = "On Tuesday the team sat down to review the quarterly plan. Priya walked through the onboarding funnel numbers and pointed out that the drop-off after the second screen had grown since the pricing change. Marco suggested a shorter trial flow with the call to action moved above the fold, and the group agreed to test it on a quarter of new signups. After lunch, the conversation turned to the flaky integration test that had been failing on the retry path. Sam traced it to a race between the backoff timer and the connection pool, and sketched a fix that serialises the retry attempts. The database migration runbook came up last: the rollback plan needs a rehearsal before the production move, so the team booked a dry run for Thursday morning with the on-call rotation covering the window. Notes were filed and the owners for each workstream confirmed they would follow up next week.";
    let ep = rec(RecordType::Episode, prose);
    let hot =
        larp_memory::v4::build_file_bytes(std::slice::from_ref(&ep), &[], None, 0, None).unwrap();
    let cold =
        larp_memory::v4::build_file_bytes(&[], std::slice::from_ref(&ep), None, 0, None).unwrap();
    println!(
        "#32 file bytes: episode cold (L19) {} vs hot (L3) {}",
        cold.len(),
        hot.len()
    );
    assert!(
        cold.len() < hot.len(),
        "episode at level 19 (cold segment) must encode smaller than the same text at level 3 (hot segment)"
    );
    // Round-trip: both decode exactly.
    let f_hot = tmpfile("lvl-hot");
    std::fs::write(&f_hot, &hot).unwrap();
    let f_cold = tmpfile("lvl-cold");
    std::fs::write(&f_cold, &cold).unwrap();
    let hot_data = read_file(&f_hot).unwrap();
    assert_eq!(hot_data.records.len(), 1);
    assert_eq!(hot_data.records[0].text, prose);
    let cold_data = read_file(&f_cold).unwrap();
    assert_eq!(cold_data.cold.len(), 0, "cold needs include_cold to read");
    assert_eq!(cold_data.records.len(), 0);
    let cold_data = larp_memory::read_file_with(
        &f_cold,
        larp_memory::ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )
    .unwrap();
    assert_eq!(cold_data.cold.len(), 1);
    assert_eq!(cold_data.cold[0].text, prose);
    let _ = std::fs::remove_file(&f_hot);
    let _ = std::fs::remove_file(&f_cold);
}

#[test]
fn question_stripping_applies_on_the_append_path() {
    // #38: the normalise path is shared by CLI and MCP appends, so a
    // Q:/A: remember stores only the answer; a question-only memory
    // and ordinary text with a `?` are stored as-is.
    let f = tmpfile("qstrip");
    append_record(&f, rec(RecordType::Fact, "Q: what is X?\nA: it is Y")).unwrap();
    append_record(&f, rec(RecordType::Fact, "What is X?")).unwrap();
    append_record(
        &f,
        rec(
            RecordType::Fact,
            "Is this real? Probably not. The user likes rust.",
        ),
    )
    .unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.records[0].text, "it is Y");
    assert_eq!(data.records[1].text, "What is X?");
    assert_eq!(
        data.records[2].text,
        "Is this real? Probably not. The user likes rust."
    );
    let _ = std::fs::remove_file(&f);
}

#[test]
fn sidecar_sizes_fp16_half_int8_quarter_on_bench_corpus() {
    // #33/#34: the 9-query bench corpus shape — 16 records, dim 384,
    // 12 one-chunk + 4 two-chunk = 20 chunk vectors. Sizes are exact
    // (stub vectors are fixed), so the ratios are asserted, not
    // approximated.
    let f = tmpfile("quant-bench");
    let texts = [
        "the user prefers rust for backend work",
        "home base is Ottawa",
        "client will not pay the outstanding invoice",
        "the invoice template was updated last week",
        "the user drinks espresso every morning",
        "the user likes tea in the afternoon",
        "meeting notes: discussed quarterly planning and agreed to follow up next week",
        "the user debugged a flaky integration test for two hours and found a race condition in the retry logic",
        "pricing page needs a clearer call to action",
        "the user prefers python for data scripts",
        "the dog's name is Biscuit",
        "flight to Ahmedabad departs January 7",
    ];
    for t in texts {
        append_record(&f, rec(RecordType::Fact, t)).unwrap();
    }
    let long = "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. The team agreed to follow up next week with the owners of each workstream. ".repeat(10);
    for _ in 0..4 {
        append_record(&f, rec(RecordType::Fact, long.trim())).unwrap();
    }
    let embedder = StubEmbedder {
        dim: 384,
        chunk_chars: 1000,
        calls: Cell::new(0),
    };
    let fp32 = build_index(&f, &embedder, true, Quantisation::Fp32).unwrap();
    let fp32_enc = load_vectors(&f).unwrap().unwrap().encode().len();
    let fp16 = build_index(&f, &embedder, true, Quantisation::Fp16).unwrap();
    let fp16_enc = load_vectors(&f).unwrap().unwrap().encode().len();
    let int8 = build_index(&f, &embedder, true, Quantisation::Int8).unwrap();
    let int8_enc = load_vectors(&f).unwrap().unwrap().encode().len();
    println!(
        "#33/#34 bench-corpus sidecar bytes: fp32 {} fp16 {} int8 {} (in-file compressed: fp32 {} fp16 {} int8 {})",
        fp32_enc, fp16_enc, int8_enc, fp32.sidecar_bytes, fp16.sidecar_bytes, int8.sidecar_bytes
    );
    assert_eq!(fp32.total_chunks, 20);
    // Ratios, not exact bytes: fp16 is half of fp32, int8 is half of
    // fp16 and a quarter of fp32 (plus a fixed header and per-vector
    // scale bytes, hence the 55/30 bounds instead of 50/25).
    // Compared on the uncompressed sidecar encoding: in v4 the
    // in-file embedding segments are zstd-compressed, and compression
    // narrows the ratios (56% fp16/fp32 on this corpus), so the
    // compressed segment sizes cannot carry the 55% bound.
    assert!(fp16_enc * 100 < fp32_enc * 55);
    assert!(int8_enc * 100 < fp16_enc * 55);
    assert!(int8_enc * 100 < fp32_enc * 30);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(sidecar_path(&f));
}

#[test]
fn long_mode_does_not_win_on_repetitive_corpora() {
    // #39 NOT MET, pinned as a measurement: long-distance matching is
    // 14.5% worse on a 2.7 MB log-like corpus and 2.8% worse on an
    // 8 MB far-apart corpus than plain level 3 in one-shot compression
    // (the window already spans the input). The test asserts the
    // measured relation so a future zstd change that flips it is
    // noticed instead of silently assumed.
    let line = "2026-12-07T10:00:00Z INFO  request completed method=GET path=/api/v1/records status=200 duration_ms=12 user_id=4471 trace_id=9f3ac21e\n";
    let mut log = String::new();
    for i in 0..20000 {
        log.push_str(line);
        if i % 97 == 0 {
            log.push_str(&format!(
                "2026-12-07T10:00:00Z WARN  slow query on records table id={i} plan=seq_scan rows=18422\n"
            ));
        }
    }
    let log = log.into_bytes();
    let plain = compress_zstd(&log, 3, false);
    let long = compress_zstd(&log, 3, true);
    println!(
        "#39 log-like {}B: plain L3 {}B, long L3 {}B ({:.1}%)",
        log.len(),
        plain.len(),
        long.len(),
        100.0 * long.len() as f64 / plain.len() as f64
    );
    assert!(
        long.len() >= plain.len(),
        "long mode must not be claimed to win on the log-like corpus"
    );
    assert_eq!(zstd::bulk::decompress(&long, log.len()).unwrap(), log);
}

fn compress_zstd(payload: &[u8], level: i32, long: bool) -> Vec<u8> {
    let mut c = zstd::bulk::Compressor::new(level).unwrap();
    if long {
        c.set_parameter(zstd::zstd_safe::CParameter::EnableLongDistanceMatching(
            true,
        ))
        .unwrap();
    }
    c.compress(payload).unwrap()
}

#[test]
fn marker_frames_waste_is_measured() {
    // #40 PARTIAL, quantified: forget markers (and merge tombstones)
    // sit in their own frames, so their short repetitive text never
    // shares a frame with real text. On this fixture — 10 records,
    // 6 forgotten — the marker frames cost 6 × ~40 bytes, while the
    // same marker payloads compressed together cost a few bytes.
    let f = tmpfile("marker-waste");
    for i in 0..10 {
        append_record(
            &f,
            rec(
                RecordType::Fact,
                &format!("memory number {i} about rust and Ottawa"),
            ),
        )
        .unwrap();
    }
    let before = file_len(&f);
    for id in 1..=6u64 {
        append_record(&f, forget_marker(id)).unwrap();
    }
    let marker_bytes = file_len(&f) - before;
    // What the six marker payloads would cost sharing one frame:
    // the marker text is the same shape for every marker.
    let mut together = Vec::new();
    for id in 1..=6u64 {
        together.extend_from_slice(format!("forgot #{id}").as_bytes());
    }
    let together_compressed = zstd::bulk::compress(&together, 3).unwrap();
    println!(
        "#40 marker frames: {marker_bytes}B in own frames vs {}B compressed together ({}B of payload text)",
        together_compressed.len(),
        together.len()
    );
    assert!(marker_bytes > 0);
    assert!(marker_bytes as usize > together_compressed.len() * 2);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn cli_dict_trains_and_new_appends_use_it() {
    // #31 end to end over the CLI: `larp dict` trains, later appends
    // use the dictionary, and the file still reads exactly.
    let f = tmpfile("cli-dict");
    append_many(&f, (0..150).map(bench_like));
    let bin = env!("CARGO_BIN_EXE_larp");
    let out = Command::new(bin)
        .arg("--file")
        .arg(&f)
        .arg("dict")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("trained dictionary"), "{stdout}");
    assert!(dict_path(&f).is_file());
    let before = file_len(&f);
    append_many(&f, (150..200).map(bench_like));
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 200);
    assert_eq!(data.records[199].text, bench_like(199));
    println!(
        "#31 CLI: 50 dict appends grew the file by {}B",
        file_len(&f) - before
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(dict_path(&f));
}

#[test]
fn cli_index_quant_flag_controls_sidecar_size() {
    // #34 end to end over the CLI: `larp index --quant int8` produces
    // a smaller sidecar than `--quant fp16`. Needs the embedding model;
    // skipped when no model dir is configured (same convention as
    // recall_budget.rs). The check must use the library's own
    // resolution: `$HOME` is unset on Windows, so an env-only check
    // would skip here while the library sees a model in its
    // repo-relative cache dir.
    let dir = larp_memory::embed::model_dir();
    let Some(_dir) = dir.join("tokenizer.json").is_file().then_some(dir) else {
        eprintln!("skipping cli_index_quant_flag_controls_sidecar_size: no model dir");
        return;
    };
    let f = tmpfile("cli-quant");
    append_record(
        &f,
        rec(RecordType::Fact, "the user prefers rust for backend work"),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "home base is Ottawa")).unwrap();
    let bin = env!("CARGO_BIN_EXE_larp");
    let out = Command::new(bin)
        .arg("--file")
        .arg(&f)
        .arg("index")
        .arg("--quant")
        .arg("fp16")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let fp16_bytes = in_file_embedding_bytes(&out);
    let out = Command::new(bin)
        .arg("--file")
        .arg(&f)
        .arg("index")
        .arg("--quant")
        .arg("int8")
        .arg("--force")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let int8_bytes = in_file_embedding_bytes(&out);
    println!("#34 CLI embeddings: fp16 {fp16_bytes}B, int8 {int8_bytes}B");
    assert!(int8_bytes < fp16_bytes);
    let out = Command::new(bin)
        .arg("--file")
        .arg(&f)
        .arg("index")
        .arg("--quant")
        .arg("bogus")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(sidecar_path(&f));
}

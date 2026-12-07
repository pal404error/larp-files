//! Section C dedup & merge (#21–#30).
//!
//! Lib-level tests use the library functions directly (deterministic,
//! no subprocess); CLI/MCP tests assert the surfaces end to end.
//! Where a test needs the embedding model it follows the same
//! convention as `recall_budget.rs`: run the model-dependent part
//! only when a model dir is configured here.

use larp_memory::embed::{cosine, model_dir, OnnxEmbedder};
use larp_memory::sidecar::{Embedder, Quantisation, Sidecar, SidecarHeader};
use larp_memory::{
    append_record, apply_dedup, compact_merge_tombstones, dedup_dry_run, distill_medoid,
    find_clusters, find_duplicate_scored, forget_marker, live_records, now_unix, read_file,
    recall_with, record_recall_tokens, sentence_union, sidecar as sidecar_mod, store_record,
    visible_records, word_set_jaccard, RecallOptions, Record, RecordType, RememberOutcome,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-dedup-{name}-{}.larp", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.ledger", p.display()));
    let _ = std::fs::remove_file(format!("{}.vec", p.display()));
    p
}

fn rec(rtype: RecordType, text: &str, salience: f32) -> Record {
    Record::new(rtype, salience, 0, text.to_string())
}

/// The model dir holding tokenizer.json, if one is configured here
/// (`$LARP_MODEL_DIR`, else the cache dir); `None` when absent.
fn model_dir_opt() -> Option<PathBuf> {
    let from_env = std::env::var("LARP_MODEL_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|d| d.join("tokenizer.json").is_file());
    if from_env.is_some() {
        return from_env;
    }
    let d = model_dir();
    if d.join("tokenizer.json").is_file() {
        Some(d)
    } else {
        None
    }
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
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

/// 19 distinct words. `RIVER_B` adds one word (Jaccard 19/20 = 0.95,
/// the merge band); `RIVER_C` adds two (19/21 ≈ 0.905, below it).
const RIVER_A: &str = "The river flows north through the valley past the old mill quietly. The bridge crosses it near the stone tower above the village daily.";
const RIVER_B: &str = "The river flows north through the valley past the old mill quietly. The bridge crosses it near the stone tower above the village daily slowly.";
const RIVER_C: &str = "The river flows north through the valley past the old mill quietly. The bridge crosses it near the stone tower above the village daily slowly gently.";

/// A 3-record cluster: each step adds one word, so every adjacent
/// pair is ≥0.9 Jaccard (RIVER_A~RIVER_B 0.95, RIVER_B~RIVER_C
/// 20/21 ≈ 0.952, RIVER_A~RIVER_C 19/21 ≈ 0.905).
const UNRELATED: &str = "Quantum physics explains particle behavior in accelerators.";

// ---------- #21 auto-merge on remember at ≥0.95 ----------

#[test]
fn auto_merge_merges_095_near_duplicate_on_remember() {
    // Jaccard of the pair is exactly 0.95: in the merge band.
    assert!((word_set_jaccard(RIVER_A, RIVER_B) - 0.95).abs() < 1e-9);
    let f = tmpfile("merge21");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    let out = store_record(&f, rec(RecordType::Fact, RIVER_B, 0.5)).unwrap();
    assert_eq!(
        out,
        RememberOutcome::Merged {
            new_id: 2,
            old_id: 1
        }
    );
    let data = read_file(&f).unwrap();
    // One live record: the merged union text. The old one is superseded.
    let live = visible_records(&data.records, now_unix());
    assert_eq!(
        live.len(),
        1,
        "live: {:?}",
        live.iter().map(|r| r.id).collect::<Vec<_>>()
    );
    let merged = live[0];
    assert_eq!(merged.id, 2);
    assert_eq!(merged.rtype, RecordType::Correction);
    assert_eq!(merged.supersedes, 1);
    assert_eq!(merged.text, sentence_union(RIVER_A, RIVER_B));
    assert!(merged.text.contains("slowly"), "{}", merged.text);
    // The new type is preserved in metadata, not in the type field
    // (SPEC: only corrections supersede).
    assert!(merged
        .meta
        .iter()
        .any(|(k, v)| k == "larp.kind" && v == "merge"));
    assert!(merged
        .meta
        .iter()
        .any(|(k, v)| k == "larp.merged_type" && v == "fact"));
    // The old record is still in the file, superseded, for audit.
    assert_eq!(data.records.len(), 2);
    assert!(live_records(&data.records, now_unix())
        .iter()
        .all(|r| r.id != 1));
    let _ = std::fs::remove_file(&f);
}

#[test]
fn auto_merge_below_095_still_reports_already_stored() {
    // Jaccard 19/21 ≈ 0.905: a duplicate, but below the merge band.
    assert!((word_set_jaccard(RIVER_A, RIVER_C) - 19.0 / 21.0).abs() < 1e-9);
    let f = tmpfile("merge21low");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    let out = store_record(&f, rec(RecordType::Fact, RIVER_C, 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::AlreadyStored(1));
    assert_eq!(read_file(&f).unwrap().records.len(), 1);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn auto_merge_exact_duplicate_still_reports_already_stored() {
    let f = tmpfile("merge21exact");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    // Exact re-remember: score 1.0, above the merge band.
    let out = store_record(&f, rec(RecordType::Fact, RIVER_A, 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::AlreadyStored(1));
    // A case/whitespace variant normalises to the same text: also 1.0.
    let out = store_record(&f, rec(RecordType::Fact, "  the RIVER flows north through the valley past the old mill quietly. The bridge crosses it near the stone tower above the village daily.  ", 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::AlreadyStored(1));
    assert_eq!(read_file(&f).unwrap().records.len(), 1);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn auto_merge_nondup_still_appends() {
    let f = tmpfile("merge21new");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    let out = store_record(&f, rec(RecordType::Fact, UNRELATED, 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::Stored(2));
    assert_eq!(read_file(&f).unwrap().records.len(), 2);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn auto_merge_works_on_cli_append_and_mcp_remember() {
    let f = tmpfile("merge21cli");
    let (ok, out) = cli(&f, &["append", "--type", "fact", RIVER_A]);
    assert!(ok, "{out}");
    assert!(out.contains("appended #1"), "{out}");
    let (ok, out) = cli(&f, &["append", "--type", "fact", RIVER_B]);
    assert!(ok, "{out}");
    assert!(out.contains("merged #1 into #2"), "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(visible_records(&data.records, now_unix()).len(), 1);
    // Same over MCP: a fresh file, remember A then remember B.
    let g = tmpfile("merge21mcp");
    let out = mcp(
        &g,
        &[
            &format!(
                r#"{{"name":"remember","arguments":{{"text":{},"type":"fact"}}}}"#,
                serde_json::to_string(RIVER_A).unwrap()
            ),
            &format!(
                r#"{{"name":"remember","arguments":{{"text":{},"type":"fact"}}}}"#,
                serde_json::to_string(RIVER_B).unwrap()
            ),
        ],
    );
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[0].contains("stored #1"), "{}", out[0]);
    assert!(out[1].contains("merged #1 into #2"), "{}", out[1]);
    let data = read_file(&g).unwrap();
    assert_eq!(visible_records(&data.records, now_unix()).len(), 1);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&g);
}

// ---------- #22 cross-type dedup ----------

#[test]
fn cross_type_dedup_merges_fact_and_episode() {
    let f = tmpfile("xtype");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    // Same text as an episode: an exact duplicate across types.
    let out = store_record(&f, rec(RecordType::Episode, RIVER_A, 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::AlreadyStored(1));
    // A 0.95 near-duplicate across types merges, and the merged
    // record says which type it came from.
    let out = store_record(&f, rec(RecordType::Episode, RIVER_B, 0.5)).unwrap();
    assert_eq!(
        out,
        RememberOutcome::Merged {
            new_id: 2,
            old_id: 1
        }
    );
    let data = read_file(&f).unwrap();
    let live = visible_records(&data.records, now_unix());
    assert_eq!(live.len(), 1);
    assert!(live[0]
        .meta
        .iter()
        .any(|(k, v)| k == "larp.merged_type" && v == "episode"));
    let _ = std::fs::remove_file(&f);
}

#[test]
fn cross_type_different_text_unaffected() {
    let f = tmpfile("xtype2");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.7)).unwrap();
    let out = store_record(&f, rec(RecordType::Episode, UNRELATED, 0.5)).unwrap();
    assert_eq!(out, RememberOutcome::Stored(2));
    let out = store_record(
        &f,
        rec(
            RecordType::Preference,
            "The chef simmers tomato sauce with basil.",
            0.5,
        ),
    )
    .unwrap();
    assert_eq!(out, RememberOutcome::Stored(3));
    let _ = std::fs::remove_file(&f);
}

// ---------- #23 clustering, #24 medoid distillation ----------

#[test]
fn find_clusters_groups_transitively() {
    // A~B 0.952, B~C 0.913, A~C 0.870: one cluster via transitivity,
    // even though A~C is under 0.9 on its own.
    let a = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon";
    let b = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon omega";
    let c = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon omega first second";
    assert!((word_set_jaccard(a, b) - 20.0 / 21.0).abs() < 1e-9);
    assert!((word_set_jaccard(b, c) - 21.0 / 23.0).abs() < 1e-9);
    assert!(word_set_jaccard(a, c) < 0.9);
    let records = vec![
        rec(RecordType::Fact, a, 0.9),
        rec(RecordType::Fact, b, 0.9),
        rec(RecordType::Fact, c, 0.9),
        rec(RecordType::Fact, UNRELATED, 0.9),
    ];
    let numbered: Vec<Record> = records
        .into_iter()
        .enumerate()
        .map(|(i, mut r)| {
            r.id = (i + 1) as u64;
            r
        })
        .collect();
    let clusters = find_clusters(&numbered, now_unix());
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].canonical_id, 1);
    assert_eq!(clusters[0].member_ids, vec![1, 2, 3]);
}

#[test]
fn distill_medoid_picks_the_most_covering_sentence() {
    // The shared sentence covers 5 shared words; the others cover ≤1.
    let texts = [
        "The cat sat on the mat. Dogs bark at night.",
        "The cat sat on the mat. Birds sing at dawn.",
        "The cat sat on the mat. Fish swim in ponds.",
    ];
    let refs: Vec<&str> = texts.iter().map(|s| s as &str).collect();
    assert_eq!(distill_medoid(&refs), "The cat sat on the mat.");
}

#[test]
fn dedup_apply_size2_keeps_canonical_and_hides_pointer() {
    let f = tmpfile("dedup2");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_B, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, UNRELATED, 0.9)).unwrap();
    let report = apply_dedup(&f).unwrap();
    assert_eq!(report.clusters, 1);
    assert_eq!(report.distilled, 0);
    assert_eq!(report.pointers, 1);
    assert_eq!(report.superseded, 1);
    let data = read_file(&f).unwrap();
    // The canonical stays live; the member is superseded by a hidden
    // pointer; the unrelated record is untouched.
    let live = visible_records(&data.records, now_unix());
    assert_eq!(live.iter().map(|r| r.id).collect::<Vec<_>>(), vec![1, 3]);
    let pointer = data.records.iter().find(|r| r.id == 4).unwrap();
    assert!(pointer.is_merge_pointer());
    assert_eq!(pointer.supersedes, 2);
    assert_eq!(data.records.len(), 4);
    // Recall sees the canonical + the unrelated record only.
    let (picked, _) = recall_with(
        &data.records,
        "",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&1) && ids.contains(&3), "{ids:?}");
    // Stats counts the pointer on its own line, not as a live memory.
    let stats = larp_memory::stats_text(&data.records, 0, now_unix());
    assert!(stats.contains("merge_pointers: 1\n"), "{stats}");
    assert!(stats.contains("live_records: 2\n"), "{stats}");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn dedup_apply_size3_distills_to_one_sentence() {
    let f = tmpfile("dedup3");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_B, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_C, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, UNRELATED, 0.9)).unwrap();
    let report = apply_dedup(&f).unwrap();
    assert_eq!(report.clusters, 1);
    assert_eq!(report.distilled, 1);
    assert_eq!(report.pointers, 2);
    assert_eq!(report.superseded, 3);
    let data = read_file(&f).unwrap();
    // One live record per cluster: the distilled record + the unrelated one.
    let live = visible_records(&data.records, now_unix());
    assert_eq!(live.iter().map(|r| r.id).collect::<Vec<_>>(), vec![4, 5]);
    let distilled = live.iter().find(|r| r.id == 5).unwrap();
    // Extractive medoid selection, not LLM summarisation: the text is
    // a single sentence drawn verbatim from the cluster.
    assert_eq!(
        distilled.text,
        "The bridge crosses it near the stone tower above the village daily slowly gently."
    );
    assert_eq!(distilled.rtype, RecordType::Correction);
    assert_eq!(distilled.supersedes, 1);
    assert!(distilled.is_merge_record());
    // The members are superseded: the canonical by the distilled
    // record, the others by hidden pointers.
    for r in &data.records {
        if [1, 2, 3].contains(&r.id) {
            assert!(
                !live_records(&data.records, now_unix())
                    .iter()
                    .any(|l| l.id == r.id),
                "record {} should be superseded",
                r.id
            );
        }
    }
    let (picked, _) = recall_with(
        &data.records,
        "",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&4) && ids.contains(&5), "{ids:?}");
    let _ = std::fs::remove_file(&f);
}

// ---------- #25 superseded records never reach recall ----------

#[test]
fn superseded_records_never_reach_recall() {
    // Fixture: 10 facts, 4 superseded — recall must return exactly
    // the 6 live ones, and the superseded 4 must cost 0 tokens.
    let f = tmpfile("superseded25");
    let mut texts: Vec<String> = Vec::new();
    for i in 0..10 {
        let t = format!("quokka habitat note number {i} about rivers and stones");
        texts.push(t);
    }
    for t in &texts {
        append_record(&f, rec(RecordType::Fact, t, 0.9)).unwrap();
    }
    // Supersede #2, #4, #6, #8 with forget markers (corrections):
    // markers are hidden, so they cannot leak into the recall either.
    for id in [2u64, 4, 6, 8] {
        append_record(&f, forget_marker(id)).unwrap();
    }
    let data = read_file(&f).unwrap();
    assert_eq!(visible_records(&data.records, now_unix()).len(), 6);
    let (picked, used) = recall_with(
        &data.records,
        "",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    assert_eq!(
        picked.len(),
        6,
        "picked: {:?}",
        picked.iter().map(|s| s.record.id).collect::<Vec<_>>()
    );
    let picked_ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    for dead in [2u64, 4, 6, 8] {
        assert!(
            !picked_ids.contains(&dead),
            "superseded #{dead} reached recall"
        );
    }
    // MEASUREMENT: the 6 live records cost exactly their token count;
    // the 4 superseded ones cost 0 (they are not picked at all).
    let live_tokens: usize = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| record_recall_tokens(r))
        .sum();
    assert_eq!(used, live_tokens, "used {used} vs live {live_tokens}");
    // `list` (visible records) never shows them either.
    let listed: Vec<u64> = visible_records(&data.records, now_unix())
        .iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(listed.len(), 6);
    for dead in [2u64, 4, 6, 8] {
        assert!(!listed.contains(&dead));
    }
    let _ = std::fs::remove_file(&f);
}

#[test]
fn plain_correction_hides_its_target_from_recall() {
    let f = tmpfile("superseded25b");
    append_record(
        &f,
        rec(RecordType::Fact, "quokka likes tea in the morning", 0.9),
    )
    .unwrap();
    append_record(
        &f,
        rec(RecordType::Fact, "quokka habitat note about rivers", 0.9),
    )
    .unwrap();
    let mut corr = rec(
        RecordType::Correction,
        "quokka prefers coffee in the morning",
        0.9,
    );
    corr.supersedes = 1;
    append_record(&f, corr).unwrap();
    let data = read_file(&f).unwrap();
    let (picked, _) = recall_with(
        &data.records,
        "quokka",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now_unix(),
    );
    let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
    assert!(!ids.contains(&1), "superseded #1 reached recall: {ids:?}");
    assert!(ids.contains(&2), "{ids:?}");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn superseded_records_never_reach_recall_semantic_and_full() {
    let Some(dir) = model_dir_opt() else {
        return;
    };
    let _ = dir;
    let f = tmpfile("superseded25c");
    for i in 0..10 {
        append_record(
            &f,
            rec(
                RecordType::Fact,
                &format!("quokka habitat note number {i} about rivers and stones"),
                0.9,
            ),
        )
        .unwrap();
    }
    for id in [2u64, 4, 6, 8] {
        append_record(&f, forget_marker(id)).unwrap();
    }
    // Semantic leg (needs the sidecar): no superseded text may appear.
    // Superseded records are #2/#4/#6/#8, whose texts say "number 1/3/5/7".
    let (ok, out) = cli(&f, &["index"]);
    assert!(ok, "{out}");
    let (ok, out) = cli(&f, &["recall", "--semantic", "quokka"]);
    assert!(ok, "{out}");
    for dead in ["number 1", "number 3", "number 5", "number 7"] {
        assert!(
            !out.contains(dead),
            "superseded {dead} leaked into semantic recall: {out}"
        );
    }
    // MCP recall with full=true: whole records, still no superseded ones.
    // Live records are #1/#3/#5/#7/#9, whose texts say "number 0/2/4/6/8".
    let out = mcp(
        &f,
        &[r#"{"name":"recall","arguments":{"query":"","full":true}}"#],
    );
    assert_eq!(out.len(), 1, "{out:?}");
    for i in [0u64, 2, 4, 6, 8] {
        assert!(
            out[0].contains(&format!("number {i}")),
            "live number {i} missing: {}",
            out[0]
        );
    }
    for dead in ["number 1", "number 3", "number 5", "number 7"] {
        assert!(
            !out[0].contains(dead),
            "superseded {dead} leaked into full recall: {}",
            out[0]
        );
    }
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(format!("{}.vec", f.display()));
    let _ = std::fs::remove_file(format!("{}.ledger", f.display()));
}

// ---------- #26 dedup across tags ----------

#[test]
fn dedup_ignores_tags() {
    // `find_duplicate` never looks at tags: the same text under two
    // tags (and two different tag sets) is still a duplicate.
    let f = tmpfile("tags26");
    let mut a = rec(RecordType::Fact, RIVER_A, 0.7);
    a.tags = vec!["alpha".to_string()];
    append_record(&f, a).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(
        find_duplicate_scored(&data.records, RIVER_A, now_unix()),
        Some((1, 1.0))
    );
    // Same text, different tags → already stored, nothing appended.
    let mut b = rec(RecordType::Fact, RIVER_A, 0.5);
    b.tags = vec!["beta".to_string(), "gamma".to_string()];
    let out = store_record(&f, b).unwrap();
    assert_eq!(out, RememberOutcome::AlreadyStored(1));
    // Same for the 0.95 near-duplicate under different tags: it merges.
    let mut c = rec(RecordType::Fact, RIVER_B, 0.5);
    c.tags = vec!["delta".to_string()];
    let out = store_record(&f, c).unwrap();
    assert_eq!(
        out,
        RememberOutcome::Merged {
            new_id: 2,
            old_id: 1
        }
    );
    assert_eq!(read_file(&f).unwrap().records.len(), 2);
    let _ = std::fs::remove_file(&f);
}

// ---------- #27 import-time dedup across files ----------

fn write_md(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
}

#[test]
fn import_md_second_import_adds_zero() {
    let f = tmpfile("import27");
    let md = tmpfile("import27md");
    let md = md.with_extension("md");
    write_md(
        &md,
        "# notes\n- the river flows north through the valley\n- quantum physics explains particle behavior\n\n# more\n- the chef simmers tomato sauce with basil\n",
    );
    let (ok, out) = cli(&f, &["import-md", md.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 3 records"), "{out}");
    assert_eq!(read_file(&f).unwrap().records.len(), 3);
    // Second import of the same file adds zero: import-md re-reads
    // the destination per candidate, so the cross-file check already
    // holds — this test pins it.
    let (ok, out) = cli(&f, &["import-md", md.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 0 records"), "{out}");
    assert!(out.contains("3 duplicates skipped"), "{out}");
    assert_eq!(read_file(&f).unwrap().records.len(), 3);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&md);
}

#[test]
fn import_md_overlapping_second_file_adds_only_new_blocks() {
    let f = tmpfile("import27b");
    let md1 = tmpfile("import27b1").with_extension("md");
    let md2 = tmpfile("import27b2").with_extension("md");
    write_md(
        &md1,
        "# notes\n- the river flows north through the valley\n- quantum physics explains particle behavior\n",
    );
    write_md(
        &md2,
        "# notes\n- the river flows north through the valley\n- a brand new fact about ottawa winters\n",
    );
    let (ok, out) = cli(&f, &["import-md", md1.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 2 records"), "{out}");
    let (ok, out) = cli(&f, &["import-md", md2.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("imported 1 records"), "{out}");
    assert!(out.contains("1 duplicates skipped"), "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 3);
    assert!(data
        .records
        .iter()
        .any(|r| r.text.contains("ottawa winters")));
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&md1);
    let _ = std::fs::remove_file(&md2);
}

// ---------- #28 duplicate embeddings flagged for merge ----------

#[test]
fn find_vector_duplicates_flags_near_identical_vectors() {
    // Synthetic sidecar: no model needed — the vectors are crafted.
    let header = SidecarHeader {
        dim: 4,
        quant: Quantisation::Fp32,
        model_id: "test".to_string(),
        source_mtime_ns: 0,
        source_len: 0,
        source_count: 4,
    };
    let mut sidecar = Sidecar::new(header);
    sidecar.vectors.insert(1, vec![vec![1.0, 0.0, 0.0, 0.0]]);
    sidecar.vectors.insert(2, vec![vec![1.0, 0.0, 0.0, 0.0]]);
    // Cosine 0.9975 with #1 (and with #2): above the 0.99 threshold.
    sidecar
        .vectors
        .insert(3, vec![vec![0.9975, 0.0707, 0.0, 0.0]]);
    sidecar.vectors.insert(4, vec![vec![0.0, 1.0, 0.0, 0.0]]);
    let pairs = sidecar_mod::find_vector_duplicates(&sidecar, 0.99);
    assert_eq!(pairs.len(), 3, "{pairs:?}");
    assert_eq!(pairs[0].a, 1);
    assert_eq!(pairs[0].b, 2);
    assert!((pairs[0].cosine - 1.0).abs() < 1e-6);
    // Records with no vectors are never flagged.
    let mut empty = Sidecar::new(SidecarHeader {
        dim: 4,
        quant: Quantisation::Fp32,
        model_id: "test".to_string(),
        source_mtime_ns: 0,
        source_len: 0,
        source_count: 0,
    });
    empty.vectors.insert(1, vec![]);
    assert!(sidecar_mod::find_vector_duplicates(&empty, 0.99).is_empty());
}

#[test]
fn minilm_cosines_for_realistic_pairs_stay_below_099() {
    // MEASUREMENT (#28): real MiniLM cosines for pairs the text
    // dedup misses. No realistic pair reaches 0.99 — the threshold
    // stays 0.99 and is NOT lowered to make the item pass.
    let Some(dir) = model_dir_opt() else {
        return;
    };
    let emb = OnnxEmbedder::load(&dir).expect("load embedder");
    let pairs: &[(&str, &str)] = &[
        ("the cat sat on the mat", "on the mat sat the cat"),
        (
            "the user prefers short answers",
            "the user likes brief replies",
        ),
        (
            "buy milk eggs bread and butter from the store",
            "from the store buy butter and bread eggs milk",
        ),
        (
            "the capital of France is Paris",
            "the capital of France is Paris and the city is beautiful",
        ),
        (
            "the meeting is on Tuesday at three in the afternoon in room four",
            "room four on Tuesday at three in the afternoon is when the meeting is",
        ),
        (
            "the user prefers short answers",
            "the user prefers brief answers",
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            "theta eta zeta epsilon delta gamma beta alpha",
        ),
        ("the cat sat on the mat", "the cat sat on the mat."),
    ];
    let mut max_missed: f32 = 0.0;
    for (a, b) in pairs {
        let va = emb.embed_chunks(a).unwrap();
        let vb = emb.embed_chunks(b).unwrap();
        let c = cosine(&va[0], &vb[0]);
        let j = word_set_jaccard(a, b);
        println!("MEASURED cosine={c:.4} jaccard={j:.3} | {a:?} | {b:?}");
        // Only pairs the text dedup misses (Jaccard < 0.9) count
        // toward the item's purpose; the rest are already caught.
        if j < 0.9 {
            max_missed = max_missed.max(c);
        }
    }
    println!("MEASURED max cosine among pairs text dedup misses: {max_missed:.4}");
    assert!(
        max_missed < 0.99,
        "a realistic missed pair reached 0.99: {max_missed}"
    );
}

#[test]
fn dedup_dry_run_lists_vector_duplicates() {
    // End-to-end wiring (#28/#29): two identical-text records stored
    // before dedup existed (direct appends, bypassing remember) get
    // indexed, and the dry run flags them at cosine 1.000.
    let Some(dir) = model_dir_opt() else {
        return;
    };
    let _ = dir;
    let f = tmpfile("vecdup28");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, UNRELATED, 0.9)).unwrap();
    let (ok, out) = cli(&f, &["index"]);
    assert!(ok, "{out}");
    let (ok, out) = cli(&f, &["dedup", "--dry-run"]);
    assert!(ok, "{out}");
    assert!(
        out.contains("vector duplicates (cosine >= 0.99): 1"),
        "{out}"
    );
    assert!(out.contains("#1 ~ #2 cosine 1.000"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(format!("{}.vec", f.display()));
    let _ = std::fs::remove_file(format!("{}.ledger", f.display()));
}

// ---------- #29 `larp dedup --dry-run` ----------

#[test]
fn dedup_dry_run_reports_token_savings_and_changes_nothing() {
    let f = tmpfile("dry29");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_B, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, UNRELATED, 0.9)).unwrap();
    let before = std::fs::read(&f).unwrap();
    // Expected saving: the non-canonical member's token cost, exact
    // when the tokenizer is available, else the chars/4 estimate.
    let member = rec(RecordType::Fact, RIVER_B, 0.9);
    let expected = record_recall_tokens(&member);
    let (ok, out) = cli(&f, &["dedup", "--dry-run"]);
    assert!(ok, "{out}");
    assert!(out.contains("clusters: 1"), "{out}");
    assert!(
        out.contains(&format!(
            "cluster canonical #1 members #1 #2 would save {expected} tokens per recall"
        )),
        "{out}"
    );
    assert!(
        out.contains(&format!("would save ~{expected} tokens per recall")),
        "{out}"
    );
    assert!(out.contains("vector duplicates: no sidecar"), "{out}");
    // Dry run means read-only: the file is byte-identical after.
    assert_eq!(std::fs::read(&f).unwrap(), before);
    // Bare `larp dedup` is the same dry run.
    let (ok, out) = cli(&f, &["dedup"]);
    assert!(ok, "{out}");
    assert!(
        out.contains(&format!("would save ~{expected} tokens per recall")),
        "{out}"
    );
    assert_eq!(std::fs::read(&f).unwrap(), before);
    // Lib-level: the dry-run struct carries the same total.
    let data = read_file(&f).unwrap();
    let run = dedup_dry_run(&data.records, None, now_unix());
    assert_eq!(run.total_tokens_saved, expected);
    assert_eq!(run.clusters.len(), 1);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn dedup_rejects_two_modes() {
    let f = tmpfile("dedup29modes");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    let (ok, out) = cli(&f, &["dedup", "--dry-run", "--apply"]);
    assert!(!ok, "{out}");
    assert!(out.contains("one mode"), "{out}");
    let _ = std::fs::remove_file(&f);
}

// ---------- #30 compact merge tombstones ----------

fn compacted_backups(f: &Path) -> Vec<PathBuf> {
    let dir = f.parent().unwrap();
    let prefix = format!("{}.compacted-", f.file_name().unwrap().to_str().unwrap());
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(&prefix)
        })
        .collect();
    out.sort();
    out
}

#[test]
fn dedup_compact_removes_pointers_and_targets_with_backup() {
    let f = tmpfile("compact30");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_B, 0.9)).unwrap();
    let m1 = "The chef simmers tomato sauce with basil and garlic slowly. The kitchen smells rich and warm all afternoon.";
    let m2 = "The chef simmers tomato sauce with basil and garlic slowly. The kitchen smells rich and warm all afternoon today.";
    let m3 = "The chef simmers tomato sauce with basil and garlic slowly. The kitchen smells rich and warm all afternoon today gently.";
    append_record(&f, rec(RecordType::Fact, m1, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, m2, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, m3, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, UNRELATED, 0.9)).unwrap();
    append_record(
        &f,
        rec(
            RecordType::Fact,
            "A fact that will be forgotten, not merged.",
            0.9,
        ),
    )
    .unwrap();
    // Records: 1,2 = size-2 cluster; 3,4,5 = size-3 cluster; 6 =
    // unrelated; 7 = forget target.
    let report = apply_dedup(&f).unwrap();
    assert_eq!(report.clusters, 2);
    // Forget #7: its marker and target must survive compaction.
    append_record(&f, forget_marker(7)).unwrap();
    let before = read_file(&f).unwrap();
    assert_eq!(before.records.len(), 12);
    let live_before: Vec<(u64, String)> = visible_records(&before.records, now_unix())
        .iter()
        .map(|r| (r.id, r.text.clone()))
        .collect();
    let bytes_before = std::fs::metadata(&f).unwrap().len();
    let report = compact_merge_tombstones(&f).unwrap();
    // 3 live pointers (1 size-2 + 2 size-3) are removed, but only 3
    // of their 4 dead targets: the size-3 cluster's canonical member
    // survives — the distilled medoid record is a delta against it
    // (#37: compaction must not drop a base a live delta references),
    // so the canonical stays as the medoid's base and the file keeps
    // 6 records instead of 5.
    assert_eq!(report.pointers_removed, 3, "{report:?}");
    assert_eq!(report.targets_removed, 3, "{report:?}");
    assert_eq!(report.kept, 6, "{report:?}");
    assert!(report.bytes_after < bytes_before, "{report:?}");
    let backup = report.backup.clone().expect("backup must exist");
    assert!(backup.exists());
    // The backup is a valid .larp file holding exactly the removed records.
    let saved = read_file(&backup).unwrap();
    let mut saved_ids: Vec<u64> = saved.records.iter().map(|r| r.id).collect();
    saved_ids.sort_unstable();
    assert_eq!(saved_ids.len(), 6, "{saved_ids:?}");
    // Every live record survives byte-identically (text + id).
    let after = read_file(&f).unwrap();
    let live_after: Vec<(u64, String)> = visible_records(&after.records, now_unix())
        .iter()
        .map(|r| (r.id, r.text.clone()))
        .collect();
    assert_eq!(live_after, live_before);
    // The forgotten record and its marker are untouched.
    assert!(after.records.iter().any(|r| r.id == 7));
    assert!(after
        .records
        .iter()
        .any(|r| r.is_forget_marker() && r.supersedes == 7));
    assert_eq!(after.records.len(), 6);
    // A second compaction is a no-op and creates no new backup.
    let backups_before = compacted_backups(&f).len();
    let report2 = compact_merge_tombstones(&f).unwrap();
    assert_eq!(report2.pointers_removed, 0);
    assert_eq!(report2.targets_removed, 0);
    assert!(report2.backup.is_none());
    assert_eq!(compacted_backups(&f).len(), backups_before);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&backup);
}

#[test]
fn dedup_compact_cli_reports_counts() {
    let f = tmpfile("compact30cli");
    append_record(&f, rec(RecordType::Fact, RIVER_A, 0.9)).unwrap();
    append_record(&f, rec(RecordType::Fact, RIVER_B, 0.9)).unwrap();
    let (ok, out) = cli(&f, &["dedup", "--apply"]);
    assert!(ok, "{out}");
    assert!(out.contains("dedup applied: 1 clusters"), "{out}");
    let (ok, out) = cli(&f, &["dedup", "--compact"]);
    assert!(ok, "{out}");
    assert!(out.contains("1 pointers + 1 targets removed"), "{out}");
    assert!(out.contains("backup"), "{out}");
    let (ok, out) = cli(&f, &["dedup", "--compact"]);
    assert!(ok, "{out}");
    assert!(out.contains("nothing to remove"), "{out}");
    for b in compacted_backups(&f) {
        let _ = std::fs::remove_file(b);
    }
    let _ = std::fs::remove_file(&f);
}

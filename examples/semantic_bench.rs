//! Fixed-set semantic benchmark (v1.4): BM25 vs vector vs hybrid on a
//! small corpus shipped in-repo, so the numbers are reproducible and the
//! table in `docs/BENCHMARKS.md` can be re-measured by anyone.
//!
//! Run: `cargo run --release --example semantic_bench` (needs the
//! embedding model: `LARP_MODEL_DIR` locally, lazy download on CI).
//!
//! Corpus: 12 short records + 4 long records (~300 tokens each, so the
//! sidecar holds 2 chunks and the best-chunk rule is exercised).
//! Queries have known gold record ids (a set when two records answer):
//! keyword queries share tokens with the gold, paraphrase queries share
//! none, trap queries share a token with a distractor that outranks the
//! gold on keywords alone.

use larp_memory::embed::OnnxEmbedder;
use larp_memory::sidecar::{build_index, read_sidecar, sidecar_path, Embedder, Quantisation};
use larp_memory::{
    append_record, hybrid_search, now_unix, read_file, recall_with, search, vector_search,
    RecallOptions, Record, RecordType,
};

fn long_record(base: &str, repeats: usize) -> String {
    std::iter::repeat_n(format!("{base} "), repeats)
        .collect::<String>()
        .trim()
        .to_string()
}

fn main() {
    let dir = std::env::temp_dir().join(format!("larp-sem-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("memory.larp");

    let texts: Vec<String> = vec![
        "the user prefers rust for backend work".into(),
        "home base is Ottawa".into(),
        "client will not pay the outstanding invoice".into(),
        "the invoice template was updated last week".into(),
        "the user drinks espresso every morning".into(),
        "the user likes tea in the afternoon".into(),
        "meeting notes: discussed quarterly planning and agreed to follow up next week".into(),
        "the user debugged a flaky integration test for two hours and found a race condition in the retry logic".into(),
        "pricing page needs a clearer call to action".into(),
        "the user prefers python for data scripts".into(),
        "the dog's name is Biscuit".into(),
        "flight to Ahmedabad departs January 7".into(),
        long_record(
            "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. The team agreed to follow up next week with the owners of each workstream.",
            10,
        ),
        long_record(
            "The flaky integration test failed intermittently for two hours before the race condition in the retry logic was found and fixed with a backoff.",
            12,
        ),
        long_record(
            "The database migration runbook lists the steps for moving the production tables with zero downtime, including the rollback plan.",
            12,
        ),
        long_record(
            "The onboarding flow for new hires covers the codebase tour, the on-call rotation, and the first-week checklist.",
            12,
        ),
    ];
    for (i, text) in texts.iter().enumerate() {
        let id = append_record(&file, Record::new(RecordType::Fact, 0.9, 0, text.clone())).unwrap();
        assert_eq!(id, (i + 1) as u64, "record ids must match the list order");
    }

    let embedder = match OnnxEmbedder::load_or_download() {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("semantic_bench needs the embedding model: {msg}");
            std::process::exit(1);
        }
    };
    // Sidecar quantisation for this run (#33/#34): LARP_BENCH_QUANT
    // fp32|fp16|int8, default fp16 — the `larp index` default.
    let quant = std::env::var("LARP_BENCH_QUANT")
        .ok()
        .and_then(|v| Quantisation::parse(&v))
        .unwrap_or_default();
    build_index(&file, &embedder, false, quant).unwrap();
    let sidecar = read_sidecar(&sidecar_path(&file)).unwrap().unwrap();
    let data = read_file(&file).unwrap();
    let records = &data.records;
    let now = now_unix();

    // (class, query, gold record ids)
    let queries: Vec<(&str, &str, &[u64])> = vec![
        ("keyword", "rust", &[1]),
        ("keyword", "invoice template", &[4]),
        ("keyword", "quarterly planning", &[7, 13]),
        ("keyword", "race condition", &[8, 14]),
        ("paraphrase", "unpaid bill", &[3]),
        ("paraphrase", "early caffeine", &[5]),
        ("paraphrase", "lives in the capital", &[2]),
        ("trap", "the user likes coffee", &[5]),
        ("trap", "tea every morning", &[5]),
    ];

    let mut bm25_hit1 = 0usize;
    let mut vec_hit1 = 0usize;
    let mut hyb_hit1 = 0usize;
    let mut bm25_hit5 = 0usize;
    let mut vec_hit5 = 0usize;
    let mut hyb_hit5 = 0usize;
    let mut bm25_hit10 = 0usize;
    let mut vec_hit10 = 0usize;
    let mut hyb_hit10 = 0usize;
    let n = queries.len();

    println!(
        "{:<11} {:<24} {:<8} {:<8} {:<8} {:<8}",
        "class", "query", "gold", "bm25@1", "vec@1", "hyb@1"
    );
    for (class, query, gold) in &queries {
        let qv = embedder
            .embed_chunks(query)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let bm25 = search(records, query, now);
        let vec = vector_search(records, &qv, &sidecar, None, now);
        let hyb = hybrid_search(records, query, Some(&qv), Some(&sidecar), None, now);
        let top = |hits: &[larp_memory::Scored]| -> u64 {
            hits.first().map(|s| s.record.id).unwrap_or(0)
        };
        let in_top = |hits: &[larp_memory::Scored], k: usize| -> bool {
            hits.iter().take(k).any(|s| gold.contains(&s.record.id))
        };
        if gold.contains(&top(&bm25)) {
            bm25_hit1 += 1;
        }
        if gold.contains(&top(&vec)) {
            vec_hit1 += 1;
        }
        if gold.contains(&top(&hyb)) {
            hyb_hit1 += 1;
        }
        if in_top(&bm25, 5) {
            bm25_hit5 += 1;
        }
        if in_top(&vec, 5) {
            vec_hit5 += 1;
        }
        if in_top(&hyb, 5) {
            hyb_hit5 += 1;
        }
        if in_top(&bm25, 10) {
            bm25_hit10 += 1;
        }
        if in_top(&vec, 10) {
            vec_hit10 += 1;
        }
        if in_top(&hyb, 10) {
            hyb_hit10 += 1;
        }
        println!(
            "{:<11} {:<24} {:<8} {:<8} {:<8} {:<8}",
            class,
            query,
            gold.iter()
                .map(|g| g.to_string())
                .collect::<Vec<_>>()
                .join(","),
            top(&bm25),
            top(&vec),
            top(&hyb)
        );
    }
    println!();
    println!(
        "queries: {n} (4 keyword, 3 paraphrase, 2 trap), records: 16 (12 short, 4 long), sidecar quantisation: {}",
        quant.name()
    );
    println!("| leg    | hit@1 | any-hit@5 | R@10 |");
    println!("|--------|-------|-----------|------|");
    println!("| BM25   | {bm25_hit1}/{n} | {bm25_hit5}/{n} | {bm25_hit10}/{n} |");
    println!("| vector | {vec_hit1}/{n} | {vec_hit5}/{n} | {vec_hit10}/{n} |");
    println!("| hybrid | {hyb_hit1}/{n} | {hyb_hit5}/{n} | {hyb_hit10}/{n} |");
    // #3 (value-density ranking): the same hybrid ranking, but the fill
    // order is score-per-token. Budget 10,000 tokens, so the fill takes
    // every ranked record and the numbers compare directly with the
    // hybrid row above — only the order changes.
    let mut plain_hit1 = 0usize;
    let mut plain_hit5 = 0usize;
    let mut vd_hit1 = 0usize;
    let mut vd_hit5 = 0usize;
    for (_, query, gold) in &queries {
        let qv = embedder
            .embed_chunks(query)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let (plain, _) = recall_with(
            records,
            query,
            10_000,
            &RecallOptions::default(),
            Some(&qv),
            Some(&sidecar),
            now,
        );
        let opts_vd = RecallOptions {
            value_density: true,
            ..Default::default()
        };
        let (vd, _) = recall_with(
            records,
            query,
            10_000,
            &opts_vd,
            Some(&qv),
            Some(&sidecar),
            now,
        );
        let top = |hits: &[larp_memory::Scored]| -> u64 {
            hits.first().map(|s| s.record.id).unwrap_or(0)
        };
        let in_top = |hits: &[larp_memory::Scored], k: usize| -> bool {
            hits.iter().take(k).any(|s| gold.contains(&s.record.id))
        };
        if gold.contains(&top(&plain)) {
            plain_hit1 += 1;
        }
        if in_top(&plain, 5) {
            plain_hit5 += 1;
        }
        if gold.contains(&top(&vd)) {
            vd_hit1 += 1;
        }
        if in_top(&vd, 5) {
            vd_hit5 += 1;
        }
    }
    println!("| hybrid recall (fill order) | {plain_hit1}/{n} | {plain_hit5}/{n} |");
    println!("| hybrid + value-density     | {vd_hit1}/{n} | {vd_hit5}/{n} |");
    // #12 (recency boost) and #18 (per-type salience): the main bench
    // corpus cannot measure either — all 16 records are facts written
    // at the same time, so the boost is a no-op and the multipliers
    // cancel. These two scenarios use crafted records instead.
    println!();
    println!("| scenario | no flag | with flag / order |");
    println!("|----------|---------|-------------------|");
    // #12: an old record at salience 0.9 vs a fresh record at 0.7,
    // same BM25. Without the flag the old record wins; with the flag
    // the fresh record's 1.5x beats the old record's ~1.02x.
    let mut old_rec = Record::new(RecordType::Fact, 0.9, 0, "rust alpha".to_string());
    old_rec.timestamp = now - 90 * 86_400;
    let mut new_rec = Record::new(RecordType::Fact, 0.7, 0, "rust beta".to_string());
    new_rec.timestamp = now;
    let recency_records = vec![old_rec, new_rec];
    let (plain, _) = recall_with(
        &recency_records,
        "rust",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now,
    );
    let plain_top = plain.first().map(|s| s.record.text.as_str()).unwrap_or("");
    let (boosted, _) = recall_with(
        &recency_records,
        "rust",
        10_000,
        &RecallOptions {
            recency_boost: true,
            ..Default::default()
        },
        None,
        None,
        now,
    );
    let boosted_top = boosted
        .first()
        .map(|s| s.record.text.as_str())
        .unwrap_or("");
    println!("| recency top (gold: fresh) | {plain_top} | {boosted_top} |");
    // #18: equal text, equal salience, one record per type (a 3-word
    // query, so the #20 cap of 5 does not cut the four records).
    let mut type_records = Vec::new();
    for t in [
        RecordType::Episode,
        RecordType::Preference,
        RecordType::Fact,
        RecordType::Correction,
    ] {
        type_records.push(Record::new(t, 0.9, 0, "rust alpha".to_string()));
    }
    let (picked, _) = recall_with(
        &type_records,
        "rust alpha beta",
        10_000,
        &RecallOptions::default(),
        None,
        None,
        now,
    );
    let order: Vec<&str> = picked.iter().map(|s| s.record.rtype.name()).collect();
    println!(
        "| type order (gold: correction fact preference episode) | {} |",
        order.join(" ")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

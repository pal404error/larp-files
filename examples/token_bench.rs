//! Token-cost gate input (#96): the standard 9-query recall set at
//! fixed settings (BM25, 500-token budget, uncapped), printed as
//! `recall_set_tokens: N` for `.github/scripts/check-tokens.py`.
//!
//! Run: `cargo run --release --example token_bench` (no embedding
//! model needed — BM25 only, so the number is the same on CI, where
//! no model is cached, and locally). The gate fails when the cost
//! exceeds the baseline in `docs/token-baseline.txt` + 10% headroom.

use larp_memory::{
    append_record, bench_cap_detail, bench_corpus_queries, bench_corpus_texts, now_unix, Record,
    RecordType, BENCH_RECALL_MAX_TOKENS,
};

fn main() {
    let dir = std::env::temp_dir().join(format!("larp-token-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("memory.larp");

    // The standard corpus (#95/#96), shared with `larp bench-recall`
    // and `examples/semantic_bench.rs`.
    for (i, text) in bench_corpus_texts().iter().enumerate() {
        let id = append_record(&file, Record::new(RecordType::Fact, 0.9, 0, text.clone())).unwrap();
        assert_eq!(id, (i + 1) as u64, "record ids must match the list order");
    }
    let data = larp_memory::read_file(&file).unwrap();
    assert_eq!(bench_corpus_queries().len(), 9);

    let detail = bench_cap_detail(&data.records, None, BENCH_RECALL_MAX_TOKENS, now_unix());
    let mut total = 0usize;
    for d in &detail {
        println!(
            "{}: {} tokens, {} records",
            d.query, d.tokens_used, d.records
        );
        total += d.tokens_used;
    }
    println!("recall_set_tokens: {total}");
}

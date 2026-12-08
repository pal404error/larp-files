//! Format v4 (#81–#90, #36, #37, #40): blocks, checksums, tag table,
//! compact frames, stored token counts, summary split, in-file vectors,
//! segments + manifest, cold segment, selective reads, delta corrections,
//! markers in blocks. Migration from v1/v2/v3 is covered here too.

use larp_memory::sidecar::{build_index, load_vectors, Embedder, Quantisation};
use larp_memory::v4::{
    build_file_bytes, embedding_bytes, encode_record_v4, get_record_v4, read_record_by_id_counted,
    COLD_AGE_DAYS,
};
use larp_memory::{
    append_record, compact, crc32, forget_marker, gc_maintenance, live_records, move_old_to_cold,
    now_unix, read_file, read_file_with, GcOptions, ReadOptions, Record, RecordType,
};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmpfile(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("larp-v4-{name}-{}.larp", std::process::id()));
    for suffix in ["", ".dict", ".vec", ".ledger"] {
        let _ = std::fs::remove_file(format!("{}{suffix}", p.display()));
    }
    // Torn backups from an earlier run of the same test.
    if let Ok(dir) = std::fs::read_dir(std::env::temp_dir()) {
        for e in dir.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with(&format!("larp-v4-{name}-")) && n.contains(".torn-") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    p
}

fn rec(rtype: RecordType, text: &str) -> Record {
    Record::new(rtype, 0.9, 0, text.to_string())
}

fn cli(f: &Path, args: &[&str]) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp"));
    cmd.arg("--file").arg(f).args(args);
    let out = cmd.output().unwrap();
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), s)
}

fn model_dir() -> Option<PathBuf> {
    // The library's own resolution (see recall_budget.rs): `$HOME`
    // is unset on Windows, so a hand-rolled `$HOME`-only check would
    // miss a model the library can see and silently skip this test.
    let dir = larp_memory::embed::model_dir();
    dir.join("tokenizer.json").is_file().then_some(dir)
}

// ---------- test-local v3 writer (mirrors the documented v3 layout) ----------

fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn put_svarint(out: &mut Vec<u8>, v: i64) {
    put_uvarint(out, ((v << 1) ^ (v >> 63)) as u64);
}

fn get_uvarint(bytes: &[u8], off: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *bytes.get(*off)?;
        *off += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift >= 70 {
            return None;
        }
    }
}

/// v3 payload: type, timestamp svarint, salience f32, TTL svarint,
/// supersedes uvarint, text, tags, meta (SPEC.md, v3 layout).
fn encode_record_v3(r: &Record) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(r.rtype.tag());
    put_svarint(&mut out, r.timestamp);
    out.extend_from_slice(&r.salience.to_le_bytes());
    put_svarint(&mut out, r.ttl_secs);
    put_uvarint(&mut out, r.supersedes);
    put_uvarint(&mut out, r.text.len() as u64);
    out.extend_from_slice(r.text.as_bytes());
    put_uvarint(&mut out, r.tags.len() as u64);
    for t in &r.tags {
        put_uvarint(&mut out, t.len() as u64);
        out.extend_from_slice(t.as_bytes());
    }
    put_uvarint(&mut out, r.meta.len() as u64);
    for (k, v) in &r.meta {
        put_uvarint(&mut out, k.len() as u64);
        out.extend_from_slice(k.as_bytes());
        put_uvarint(&mut out, v.len() as u64);
        out.extend_from_slice(v.as_bytes());
    }
    out
}

/// A whole v3 file, raw (uncompressed) frames, ids assigned 1..=n.
fn write_v3_file(path: &Path, records: &[Record]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"LARP");
    bytes.extend_from_slice(&3u16.to_le_bytes());
    bytes.extend_from_slice(&[0u8, 0u8]);
    // The real v3 writer compresses each frame at level 3 when it
    // shrinks it (flags bit 0) and stores it raw otherwise — the
    // baseline must do the same, or v3 looks bigger than it is.
    let mut compressor = zstd::bulk::Compressor::new(3).unwrap();
    for (i, r) in records.iter().enumerate() {
        let mut r = r.clone();
        r.id = i as u64 + 1;
        let payload = encode_record_v3(&r);
        let compressed = compressor.compress(&payload).unwrap();
        let (stored, flags) = if compressed.len() < payload.len() {
            (compressed, 1u8)
        } else {
            (payload, 0u8)
        };
        // The v3 frame CRC covers the id varint + flags + the STORED
        // payload (not the payload alone).
        let mut id_bytes = Vec::new();
        put_uvarint(&mut id_bytes, r.id);
        let mut crc_data = Vec::new();
        crc_data.extend_from_slice(&id_bytes);
        crc_data.push(flags);
        crc_data.extend_from_slice(&stored);
        let mut frame = Vec::new();
        put_uvarint(&mut frame, stored.len() as u64);
        frame.extend_from_slice(&crc32(&crc_data).to_le_bytes());
        frame.extend_from_slice(&id_bytes);
        frame.push(flags);
        frame.extend_from_slice(&stored);
        bytes.extend_from_slice(&frame);
    }
    std::fs::write(path, bytes).unwrap();
}

/// A legacy v1 file (raw, uncompressed payloads) by hand.
fn write_v1_file(path: &Path, texts: &[&str]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"LARP");
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&[0u8, 0u8]);
    for (i, text) in texts.iter().enumerate() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(i as u64 + 1).to_le_bytes());
        payload.push(0u8); // fact
        payload.extend_from_slice(&now_unix().to_le_bytes());
        payload.extend_from_slice(&0.9f32.to_le_bytes());
        payload.extend_from_slice(&0i64.to_le_bytes());
        payload.extend_from_slice(&0u64.to_le_bytes());
        payload.extend_from_slice(&(text.len() as u32).to_le_bytes());
        payload.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&crc32(&payload).to_le_bytes());
        bytes.extend_from_slice(&payload);
    }
    std::fs::write(path, bytes).unwrap();
}

// ---------- test-local v4 layout scanners (SPEC.md) ----------

/// One v4 block: (block offset, payload offset, stored length).
struct BlockInfo {
    offset: usize,
    payload_off: usize,
    stored_len: usize,
}

/// Walk a v4 file's blocks in order, jumping over each block's stored
/// bytes (so a "BLCK" byte sequence inside compressed data is never
/// mistaken for a header).
fn scan_blocks(bytes: &[u8]) -> Vec<BlockInfo> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if &bytes[i..i + 4] == b"BLCK" {
            let stored_len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
            let mut p = i + 16; // magic + stored_len + raw_len + crc32
            let _min = get_uvarint(bytes, &mut p).unwrap();
            let _max = get_uvarint(bytes, &mut p).unwrap();
            p += 1; // flags
            let new_tags = get_uvarint(bytes, &mut p).unwrap() as usize;
            for _ in 0..new_tags {
                let len = get_uvarint(bytes, &mut p).unwrap() as usize;
                p += len;
            }
            out.push(BlockInfo {
                offset: i,
                payload_off: p,
                stored_len,
            });
            i = p + stored_len;
        } else {
            i += 1;
        }
    }
    out
}

/// Deterministic stub embedder (same shape as the sidecar tests): one
/// fixed vector per chunk, counts embed calls.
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

// ---------- #81/#85/#86/#82 round-trip and migration ----------

#[test]
fn v4_roundtrip_all_types() {
    let f = tmpfile("roundtrip");
    let mut fact = rec(RecordType::Fact, "the user prefers rust for backend work");
    fact.tags = vec!["work".to_string(), "rust".to_string()];
    fact.meta = vec![("source".to_string(), "chat".to_string())];
    append_record(&f, fact).unwrap();
    let mut pref = rec(RecordType::Preference, "likes strong coffee in the morning");
    pref.tags = vec!["work".to_string()];
    append_record(&f, pref).unwrap();
    let mut ep = rec(
        RecordType::Episode,
        "today the team discussed the quarterly plan and agreed to follow up next week with the owners of each workstream",
    );
    ep.ttl_secs = 30 * 86400;
    append_record(&f, ep).unwrap();
    let mut fix = Record::new(
        RecordType::Correction,
        1.0,
        0,
        "the user prefers rust for backend work and python for data scripts".to_string(),
    );
    fix.supersedes = 1;
    append_record(&f, fix).unwrap();

    let data = read_file(&f).unwrap();
    assert_eq!(data.version, 4);
    assert_eq!(data.records.len(), 4);
    assert_eq!(data.records[0].tags, vec!["work", "rust"]);
    assert_eq!(
        data.records[0].meta,
        vec![("source".to_string(), "chat".to_string())]
    );
    assert_eq!(data.records[1].tags, vec!["work"]);
    assert_eq!(data.records[2].ttl_secs, 30 * 86400);
    assert_eq!(data.records[3].supersedes, 1);
    assert_eq!(
        data.records[3].text,
        "the user prefers rust for backend work and python for data scripts"
    );
    // The correction supersedes the fact: only 3 live records.
    assert_eq!(live_records(&data.records, now_unix()).len(), 3);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn v3_file_migrates_to_v4_with_all_records_intact() {
    let f = tmpfile("v3mig");
    let mut a = rec(RecordType::Fact, "v3 fact one");
    a.tags = vec!["shared".to_string()];
    let mut b = rec(RecordType::Preference, "v3 preference two");
    b.tags = vec!["shared".to_string(), "other".to_string()];
    let mut c = rec(RecordType::Episode, "v3 episode three");
    c.meta = vec![("k".to_string(), "v".to_string())];
    write_v3_file(&f, &[a, b, c]);
    let before = read_file(&f).unwrap();
    assert_eq!(before.version, 3);
    assert_eq!(before.records.len(), 3);

    // Appending migrates the file to v4.
    append_record(&f, rec(RecordType::Fact, "v4 fact four")).unwrap();
    let after = read_file(&f).unwrap();
    assert_eq!(after.version, 4);
    assert_eq!(after.records.len(), 4);
    assert_eq!(after.records[0].text, "v3 fact one");
    assert_eq!(after.records[0].tags, vec!["shared"]);
    assert_eq!(after.records[1].tags, vec!["shared", "other"]);
    assert_eq!(
        after.records[2].meta,
        vec![("k".to_string(), "v".to_string())]
    );
    assert_eq!(after.records[3].text, "v4 fact four");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn v1_file_migrates_to_v4() {
    let f = tmpfile("v1mig");
    write_v1_file(&f, &["legacy memory one", "legacy memory two"]);
    assert_eq!(read_file(&f).unwrap().version, 1);
    append_record(&f, rec(RecordType::Fact, "new v4 fact")).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.version, 4);
    assert_eq!(data.records.len(), 3);
    assert_eq!(data.records[0].text, "legacy memory one");
    assert_eq!(data.records[1].text, "legacy memory two");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn tags_roundtrip_and_shared_tag_file_is_smaller_in_v4() {
    // 600 records sharing the same two tags: v4 stores the strings
    // once in the tag table and a bitmap per record; v3 repeats the
    // strings in every record. Compared on the PACKED build (what
    // compaction produces): the append path pays the 4 KiB manifest
    // slot plus one block per record, so it is bigger than v3 at
    // this scale — reported, not hidden.
    let mut records: Vec<Record> = Vec::new();
    for i in 0..600 {
        let mut r = rec(RecordType::Fact, &format!("shared-tag fact number {i}"));
        r.tags = vec!["project-alpha".to_string(), "work".to_string()];
        records.push(r);
    }
    let v3f = tmpfile("tags-v3");
    write_v3_file(&v3f, &records);
    let v3_bytes = std::fs::metadata(&v3f).unwrap().len();
    let mut with_ids = records.clone();
    for (i, r) in with_ids.iter_mut().enumerate() {
        r.id = i as u64 + 1;
    }
    let packed = build_file_bytes(&with_ids, &[], None, 0, None).unwrap();
    let v4_packed = packed.len() as u64;
    let v4f = tmpfile("tags-v4");
    for r in &records {
        append_record(&v4f, r.clone()).unwrap();
    }
    let v4_append = std::fs::metadata(&v4f).unwrap().len();
    println!("#85 shared-tags file (600 records): v3 {v3_bytes} bytes, v4 packed {v4_packed} bytes, v4 appended {v4_append} bytes");
    assert!(
        v4_packed < v3_bytes,
        "packed v4 {v4_packed} must beat v3 {v3_bytes}"
    );
    let data = read_file(&v4f).unwrap();
    assert_eq!(data.records.len(), 600);
    assert!(data
        .records
        .iter()
        .all(|r| r.tags == vec!["project-alpha", "work"]));
    let _ = std::fs::remove_file(&v3f);
    let _ = std::fs::remove_file(&v4f);
}

#[test]
fn record_with_more_than_64_tags_roundtrips() {
    // #85: the bitmap is variable-length — no silent truncation past
    // 64 tags.
    let f = tmpfile("manytags");
    let mut r = rec(RecordType::Fact, "a record with very many tags");
    r.tags = (0..100).map(|i| format!("tag-{i:03}")).collect();
    append_record(&f, r).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 1);
    assert_eq!(data.records[0].tags.len(), 100);
    assert_eq!(data.records[0].tags[99], "tag-099");
    let _ = std::fs::remove_file(&f);
}

#[test]
fn minimal_preference_frame_is_smaller_in_v4_than_v3() {
    // #86: presence flags omit every empty/default field, so a
    // minimal preference compacts hardest.
    let pref = rec(RecordType::Preference, "likes tea");
    let v3 = encode_record_v3(&pref);
    // A v3 frame is payload_len + crc32 + id + flags + payload.
    let v3_frame_len = 1 + 4 + 1 + 1 + v3.len();
    let enc = encode_record_v4(&pref, &[], None).unwrap();
    println!(
        "#86 minimal preference frame: v3 {v3_frame_len} bytes, v4 {} bytes",
        enc.frame.len()
    );
    assert!(enc.frame.len() < v3_frame_len);
    // And a record with every field present still round-trips exactly.
    let full_text = "long fact text. ".repeat(40);
    let mut full = rec(RecordType::Fact, full_text.trim_end());
    full.tags = vec!["a".to_string(), "b".to_string()];
    full.meta = vec![("k".to_string(), "v".to_string())];
    full.ttl_secs = 3600;
    full.supersedes = 0;
    let f = tmpfile("fullfields");
    append_record(&f, full.clone()).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.records[0].text, full.text);
    assert_eq!(data.records[0].tags, full.tags);
    // Meta round-trips plus the derived summary, which the decoder
    // re-adds as larp.tldr so record_summary works (see #83).
    assert!(data.records[0]
        .meta
        .iter()
        .any(|(k, v)| k == "k" && v == "v"));
    assert!(data.records[0]
        .meta
        .iter()
        .any(|(k, v)| k == "larp.tldr" && v == "long fact text."));
    assert_eq!(data.records[0].ttl_secs, 3600);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn stored_token_count_matches_computed_and_tally_sums_stored() {
    // #82: the stored count is the computed count for the same text,
    // and a recall's tally is the sum of the stored counts.
    let f = tmpfile("tokens");
    for text in [
        "short fact one",
        "another short fact with a few more words in it",
        "the user prefers rust for backend work and python for data scripts, a fact",
    ] {
        append_record(&f, rec(RecordType::Fact, text)).unwrap();
    }
    let data = read_file(&f).unwrap();
    let mut expected_sum = 0usize;
    for r in &data.records {
        // The exact tokenizer when available, else chars/4 — the same
        // estimator the writer used, so the counts agree in both envs.
        let computed = larp_memory::token_counter().count(&r.text);
        assert_eq!(
            r.stored_tokens,
            Some(computed),
            "stored count for {:?}",
            r.text
        );
        expected_sum += computed;
    }
    let opts = larp_memory::RecallOptions::default();
    let (picked, used) =
        larp_memory::recall_with(&data.records, "fact", 10_000, &opts, None, None, now_unix());
    assert_eq!(picked.len(), 3);
    let stored_sum: usize = picked.iter().map(|s| s.record.stored_tokens.unwrap()).sum();
    assert_eq!(stored_sum, expected_sum);
    assert_eq!(used, expected_sum, "tally must be the sum of stored counts");
    // The tally is the same number the CLI receipt prints.
    let (ok, out) = cli(&f, &["recall", "fact"]);
    assert!(ok, "{out}");
    assert!(
        out.contains(&format!("tokens used: {expected_sum} /")),
        "{out}"
    );
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(format!("{}.ledger", f.display()));
}

// ---------- #81/#87/#88 selective reads and checksums ----------

fn three_block_file(name: &str) -> (PathBuf, Vec<u8>) {
    // 120 short records (no split, no text segment): the appends
    // share one hot segment, so the fixture spans many blocks and
    // corrupting one loses exactly one record. Each caller passes
    // its own name: the tests run in parallel and must not share
    // one file.
    let f = tmpfile(name);
    for i in 0..120 {
        let text =
            format!("block record {i} lorem ipsum dolor sit amet, consectetur adipiscing elit");
        append_record(&f, rec(RecordType::Fact, &text)).unwrap();
    }
    let bytes = std::fs::read(&f).unwrap();
    assert!(
        scan_blocks(&bytes).len() >= 3,
        "fixture must span 3+ blocks"
    );
    (f, bytes)
}

#[test]
fn selective_read_reads_only_the_needed_block() {
    // #81/#88: reading one record out of a 3-block file touches far
    // fewer bytes than the whole file.
    let (f, bytes) = three_block_file("threeblock-sel");
    let file_len = bytes.len() as u64;
    let (record, read_bytes) = read_record_by_id_counted(&f, 100).unwrap();
    let record = record.expect("record 100 must exist");
    assert!(record.text.starts_with("block record 99"));
    println!("#88 selective read of record 100: {read_bytes} bytes of a {file_len}-byte file");
    assert!(
        read_bytes < file_len,
        "selective read must not read the whole file"
    );
    assert!(
        read_bytes * 2 < file_len + 4096,
        "selective read must stay near one block + the manifest slot"
    );
    let _ = std::fs::remove_file(&f);
}

#[test]
fn corrupt_middle_block_is_skipped_and_its_bytes_saved() {
    // #87: a bad-CRC block is skipped, its bytes saved, the rest stays
    // readable, and `larp verify` reports it.
    let (f, bytes) = three_block_file("threeblock-corrupt");
    let blocks = scan_blocks(&bytes);
    let middle = &blocks[blocks.len() / 2];
    let mut damaged = bytes.clone();
    damaged[middle.payload_off + middle.stored_len / 2] ^= 0xff;
    std::fs::write(&f, &damaged).unwrap();

    let data = read_file(&f).unwrap();
    assert!(data.torn);
    assert_eq!(data.skipped_blocks.len(), 1, "{:?}", data.skipped_blocks);
    // The other blocks' records survive: 120 records minus the one
    // in the skipped block (block-atomic loss, nothing else).
    assert!(data.records.len() >= 100, "{}", data.records.len());
    assert!(
        data.records
            .iter()
            .any(|r| r.text.starts_with("block record 119")),
        "the last block's record must survive"
    );
    // The skipped block's bytes were saved, byte for byte.
    let torn: Vec<PathBuf> = std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().contains(".torn-"))
                .unwrap_or(false)
                && p.to_string_lossy().contains(&format!(
                    "larp-v4-threeblock-corrupt-{}",
                    std::process::id()
                ))
        })
        .collect();
    assert_eq!(torn.len(), 1, "{torn:?}");
    let saved = std::fs::read(&torn[0]).unwrap();
    assert_eq!(
        saved,
        damaged[middle.offset
            ..middle.offset + (middle.payload_off - middle.offset) + middle.stored_len]
    );
    // `larp verify` reports the bad block and exits non-zero.
    let (ok, out) = cli(&f, &["verify"]);
    assert!(!ok, "verify must fail on a skipped block");
    assert!(out.contains("skipped_blocks: 1"), "{out}");
    assert!(out.contains("block at offset"), "{out}");
    for p in torn {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_file(&f);
}

#[test]
fn torn_manifest_recovers_by_scanning() {
    // #89: a manifest whose CRC fails falls back to scanning segment
    // headers — every record comes back.
    let f = tmpfile("tornman");
    for i in 0..5 {
        append_record(&f, rec(RecordType::Fact, &format!("manifest record {i}"))).unwrap();
    }
    let mut bytes = std::fs::read(&f).unwrap();
    // Corrupt a byte inside the manifest payload (the blob is len +
    // generation + crc + payload, so offset 8+12 is inside the
    // payload for any non-trivial manifest): the CRC check must fail
    // and the reader must fall back to scanning segment headers.
    bytes[8 + 12] ^= 0xff;
    std::fs::write(&f, &bytes).unwrap();
    let data = read_file(&f).unwrap();
    assert!(data.manifest_torn, "manifest must be reported torn");
    assert_eq!(data.records.len(), 5);
    for (i, record) in data.records.iter().enumerate().take(5) {
        assert_eq!(record.text, format!("manifest record {i}"));
    }
    let _ = std::fs::remove_file(&f);
}

// ---------- #83 summary split ----------

fn long_text(marker: &str) -> String {
    // A long fact: first sentence is the summary, the marker lives in
    // a later sentence (so only the full text contains it).
    format!(
        "The quarterly pricing decision was to keep the starter tier free for small teams. \
         The team then reviewed the {marker} numbers in detail and agreed the launch \
         window should move to the second week of March, with the announcement going out \
         on a Tuesday morning. The pricing page needs a clearer call to action above the \
         fold, and the onboarding flow should ask for the company size before the trial \
         starts. The team agreed to follow up next week with the owners of each workstream. "
    )
    .repeat(3)
    .trim_end()
    .to_string()
}

#[test]
fn summary_mode_read_returns_summaries_and_never_opens_cold_text() {
    // #83: a summary-mode read returns the stored summary as the
    // record text (cold_text=true). Proof the cold section is never
    // touched: corrupt the text segment's block, and the summary
    // read still returns every summary — while a full read loses the
    // record whose full text lived there.
    let f = tmpfile("summary-split");
    let text = long_text("SECOND-SENTENCE-MARKER");
    assert!(text.chars().count() > 500);
    append_record(&f, rec(RecordType::Fact, &text)).unwrap();
    append_record(&f, rec(RecordType::Fact, "short fact, no summary needed")).unwrap();

    let summary_data = read_file_with(
        &f,
        ReadOptions {
            include_cold: false,
            summaries_only: true,
        },
    )
    .unwrap();
    let long = &summary_data.records[0];
    assert!(long.cold_text, "long record must be marked split");
    assert!(
        long.text.starts_with("The quarterly pricing decision"),
        "summary read returns the stored summary: {:?}",
        long.text
    );
    assert!(!long.text.contains("SECOND-SENTENCE-MARKER"));
    assert!(
        !summary_data.records[1].cold_text,
        "short record stays inline"
    );
    assert_eq!(
        summary_data.records[1].text,
        "short fact, no summary needed"
    );

    // Corrupt the text segment. In a single-record file the layout
    // is [hot][text], so the LAST block is the full-text block (in
    // the two-record file above it is the second hot segment).
    let f2 = tmpfile("summary-split-2");
    append_record(&f2, rec(RecordType::Fact, &text)).unwrap();
    let bytes = std::fs::read(&f2).unwrap();
    let blocks = scan_blocks(&bytes);
    assert!(blocks.len() >= 2, "hot + text segments must both exist");
    let last = blocks.last().unwrap();
    let mut damaged = bytes.clone();
    damaged[last.payload_off + last.stored_len / 2] ^= 0xff;
    std::fs::write(&f2, &damaged).unwrap();

    // The summary read is unaffected by the damaged cold section.
    let summary_after = read_file_with(
        &f2,
        ReadOptions {
            include_cold: false,
            summaries_only: true,
        },
    )
    .unwrap();
    assert_eq!(summary_after.records.len(), 1);
    assert!(summary_after.records[0]
        .text
        .starts_with("The quarterly pricing decision"));
    // The full read loses the record whose full text was damaged.
    let full_after = read_file(&f2).unwrap();
    assert_eq!(full_after.records.len(), 0);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&f2);
}

#[test]
fn get_returns_full_text_via_selective_read() {
    // #83/#88: `larp get` returns the whole long text (resolved from
    // the cold-text segment by a selective read), including for a
    // superseded record, which carries the annotation.
    let f = tmpfile("get-full");
    let text = long_text("GET-MARKER");
    append_record(&f, rec(RecordType::Fact, &text)).unwrap();
    let (rec, read_bytes) = read_record_by_id_counted(&f, 1).unwrap();
    let rec = rec.expect("record 1 must exist");
    assert_eq!(rec.text, text, "selective read resolves the full text");
    assert!(!rec.cold_text);
    println!("#88 selective get of record 1: {read_bytes} bytes");
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok, "{out}");
    assert!(out.contains("GET-MARKER"), "{out}");
    assert!(out.contains("quarterly pricing decision"), "{out}");
    // Superseded record: the annotation comes from the manifest.
    let mut fix = Record::new(
        RecordType::Correction,
        1.0,
        0,
        "the pricing decision changed".to_string(),
    );
    fix.supersedes = 1;
    append_record(&f, fix).unwrap();
    let (ok, out) = cli(&f, &["get", "1"]);
    assert!(ok, "{out}");
    assert!(out.contains("(superseded or expired)"), "{out}");
    assert!(out.contains("GET-MARKER"), "{out}");
    // And `get` still finds a live record through the selective path.
    let (r, live) = get_record_v4(&f, 2, now_unix()).unwrap().unwrap();
    assert!(live);
    assert_eq!(r.text, "the pricing decision changed");
    let _ = std::fs::remove_file(&f);
}

// ---------- #84 in-file vectors ----------

#[test]
fn index_v4_creates_no_vec_file_and_semantic_recall_works() {
    // #84: `larp index` on a v4 file writes vectors into the file;
    // no `.vec` appears, and semantic recall works from them. Needs
    // the model; skipped without one.
    let Some(_dir) = model_dir() else {
        eprintln!("skipping index_v4_creates_no_vec_file: no model dir");
        return;
    };
    let f = tmpfile("index-v4");
    append_record(
        &f,
        rec(RecordType::Fact, "the user prefers rust for backend work"),
    )
    .unwrap();
    append_record(&f, rec(RecordType::Fact, "home base is Ottawa")).unwrap();
    let (ok, out) = cli(&f, &["index"]);
    assert!(ok, "{out}");
    assert!(out.contains("embeddings: in-file"), "{out}");
    assert!(
        !Path::new(&format!("{}.vec", f.display())).exists(),
        "no .vec sidecar for a v4 file"
    );
    assert!(embedding_bytes(&f) > 0);
    let (ok, out) = cli(&f, &["recall", "--semantic", "rust programming"]);
    assert!(ok, "{out}");
    assert!(out.contains("prefers rust"), "{out}");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(format!("{}.ledger", f.display()));
}

#[test]
fn migrate_v3_with_sidecar_folds_vectors_into_the_file() {
    // #84: a v3 file with a `.vec` sidecar migrates to v4 with the
    // vectors folded in; the stale `.vec` stays on disk, ignored.
    let f = tmpfile("fold-vec");
    let mut a = rec(RecordType::Fact, "folded vector fact about rust");
    a.tags = vec!["fold".to_string()];
    let b = rec(RecordType::Fact, "folded vector fact about ottawa");
    write_v3_file(&f, &[a, b]);
    let embedder = StubEmbedder {
        dim: 8,
        chunk_chars: 1000,
        calls: Cell::new(0),
    };
    let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
    assert!(report.rebuilt);
    let vec_path = format!("{}.vec", f.display());
    assert!(Path::new(&vec_path).exists(), "v3 index must write a .vec");
    let before = load_vectors(&f).unwrap().unwrap();
    assert_eq!(before.vectors.len(), 2);

    // Appending migrates to v4 and folds the sidecar in.
    append_record(&f, rec(RecordType::Fact, "a new v4 fact")).unwrap();
    assert_eq!(read_file(&f).unwrap().version, 4);
    assert!(
        Path::new(&vec_path).exists(),
        "the stale .vec is left on disk, never deleted silently"
    );
    let folded = load_vectors(&f).unwrap().unwrap();
    assert_eq!(folded.vectors.len(), 2, "folded vectors survive migration");
    assert_eq!(folded.vectors_for(1)[0], vec![1.0; 8]);
    assert_eq!(folded.vectors_for(2)[0], vec![1.0; 8]);
    assert!(embedding_bytes(&f) > 0);
    // Semantic ranking still finds the same records from in-file vectors.
    let data = read_file(&f).unwrap();
    let qv = embedder
        .embed_chunks("rust")
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let hits = larp_memory::hybrid_search_filtered(
        &data.records,
        "rust",
        Some(qv.as_slice()),
        Some(&folded),
        &larp_memory::Filter::default(),
        now_unix(),
    );
    assert!(!hits.is_empty());
    assert_eq!(hits[0].record.id, 1);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(&vec_path);
}

#[test]
fn v4_without_embeddings_auto_indexes_into_the_file() {
    // #84: a v4 file with no vectors builds them into the file on
    // first index — still no `.vec`.
    let f = tmpfile("auto-index");
    append_record(&f, rec(RecordType::Fact, "auto-index fact about rust")).unwrap();
    assert!(load_vectors(&f).unwrap().is_none());
    let embedder = StubEmbedder {
        dim: 4,
        chunk_chars: 1000,
        calls: Cell::new(0),
    };
    let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
    assert!(report.rebuilt);
    assert!(!Path::new(&format!("{}.vec", f.display())).exists());
    let sc = load_vectors(&f).unwrap().unwrap();
    assert_eq!(sc.vectors.len(), 1);
    assert_eq!(sc.vectors_for(1)[0], vec![1.0; 4]);
    let _ = std::fs::remove_file(&f);
}

// ---------- #89 segments + manifest ----------

#[test]
fn append_600_records_creates_multiple_segments_in_id_order() {
    // #89: 600 appends fill 256-record segments (3 of them); recall
    // returns all of them in id order.
    let f = tmpfile("segments600");
    for i in 0..600 {
        append_record(&f, rec(RecordType::Fact, &format!("segment record {i}"))).unwrap();
    }
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 600);
    assert_eq!(
        data.segments, 3,
        "600 records / 256 per segment = 3 segments"
    );
    for (i, r) in data.records.iter().enumerate() {
        assert_eq!(r.id, i as u64 + 1);
        assert_eq!(r.text, format!("segment record {i}"));
    }
    let _ = std::fs::remove_file(&f);
}

#[test]
fn compaction_reduces_segment_count() {
    // #89: repeated append+index cycles fragment the file (a new hot
    // segment starts after every embedding segment, plus one embedding
    // segment per incremental index); compaction rewrites it into one
    // hot segment + one embedding segment.
    let f = tmpfile("compact-segs");
    let embedder = StubEmbedder {
        dim: 4,
        chunk_chars: 1000,
        calls: Cell::new(0),
    };
    for i in 0..3 {
        append_record(
            &f,
            rec(RecordType::Fact, &format!("compact segment fact {i}")),
        )
        .unwrap();
        build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
    }
    let before = read_file(&f).unwrap();
    println!("#89 segments before compaction: {}", before.segments);
    assert!(before.segments >= 4, "cycles must fragment the file");
    let kept = compact(&f).unwrap();
    assert_eq!(kept, 3);
    let after = read_file(&f).unwrap();
    println!("#89 segments after compaction: {}", after.segments);
    assert_eq!(after.segments, 2, "one hot + one embedding segment");
    assert!(after.segments < before.segments);
    // The vectors survive compaction.
    assert_eq!(load_vectors(&f).unwrap().unwrap().vectors.len(), 3);
    let _ = std::fs::remove_file(&f);
}

// ---------- #90 cold segment ----------

#[test]
fn gc_moves_old_record_to_cold_segment() {
    // #90: a 400-day-old record moves to the cold segment on `gc`;
    // default recall misses it, `recall --archive` finds it, and a
    // recent record is unaffected.
    let f = tmpfile("cold-gc");
    let mut old = rec(
        RecordType::Fact,
        "old fact from more than a year ago, still useful context",
    );
    old.timestamp = now_unix() - (COLD_AGE_DAYS + 35) * 86400;
    append_record(&f, old).unwrap();
    append_record(&f, rec(RecordType::Fact, "recent fact about rust")).unwrap();
    let (ok, out) = cli(&f, &["gc"]);
    assert!(ok, "{out}");
    assert!(out.contains("moved 1 to cold"), "{out}");
    // The cold record lives in the file's cold segment now.
    let data = read_file_with(
        &f,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )
    .unwrap();
    assert_eq!(data.cold.len(), 1);
    assert_eq!(
        data.cold[0].text,
        "old fact from more than a year ago, still useful context"
    );
    assert_eq!(data.cold_records, 1);
    assert_eq!(data.records.len(), 1);
    // Default recall misses it; archive recall finds it.
    let (ok, out) = cli(&f, &["recall", "old fact"]);
    assert!(ok, "{out}");
    assert!(!out.contains("old fact"), "{out}");
    let (ok, out) = cli(&f, &["recall", "--archive", "old fact"]);
    assert!(ok && out.contains("old fact"), "{out}");
    // The recent record is unaffected by the move.
    let (ok, out) = cli(&f, &["recall", "recent fact"]);
    assert!(ok && out.contains("recent fact"), "{out}");
    // A second gc moves nothing (idempotent).
    let report = gc_maintenance(&f, &GcOptions::default()).unwrap();
    assert_eq!(report.cold_moved, 0);
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_file(format!("{}.ledger", f.display()));
}

#[test]
fn cold_move_keeps_a_mixed_age_chain_hot() {
    // #90 chain rule: a correction chain moves only when EVERY member
    // is older than a year — an old fact with a recent correction
    // stays hot, so hot-only liveness stays correct.
    let f = tmpfile("cold-chain");
    let mut old = rec(RecordType::Fact, "old chained fact");
    old.timestamp = now_unix() - (COLD_AGE_DAYS + 35) * 86400;
    append_record(&f, old).unwrap();
    let mut fix = Record::new(
        RecordType::Correction,
        1.0,
        0,
        "recent correction to the old chained fact".to_string(),
    );
    fix.supersedes = 1;
    append_record(&f, fix).unwrap();
    let report = move_old_to_cold(&f, false).unwrap();
    assert_eq!(report.moved, 0, "mixed-age chain must stay hot");
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 2);
    let _ = std::fs::remove_file(&f);
}

// ---------- #37 delta corrections ----------

fn long_base_text() -> String {
    "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. \
     The team agreed to follow up next week with the owners of each workstream. \
     The pricing page needs a clearer call to action above the fold. \
     The onboarding flow should ask for the company size before the trial starts. "
        .repeat(6)
        .trim_end()
        .to_string()
}

/// A ~310-char base: long enough for a delta to matter, short enough
/// (< 500) that the record never splits — so a correction CAN
/// delta-encode against it. A split base declines the delta: its
/// full text lives in a cold-text segment a summary-mode read never
/// opens, so a delta against it would be unreconstructable there.
fn short_base_text() -> String {
    "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. \
     The team agreed to follow up next week with the owners of each workstream. \
     The pricing page needs a clearer call to action above the fold. \
     The onboarding flow should ask for the company size before the trial starts. "
        .trim_end()
        .to_string()
}

#[test]
fn small_correction_to_long_record_stores_a_delta() {
    // #37: a small correction to a long record stores a prefix/suffix
    // delta, far fewer bytes than the full copy, and reconstructs
    // byte-exactly.
    let base = short_base_text();
    assert!(base.chars().count() > 200);
    assert!(base.chars().count() < 500, "the base must not split");
    // A small real change: replace one word near the middle.
    let corrected = base.replacen("pricing page", "billing page", 1);
    assert_ne!(corrected, base);
    let mut fix = Record::new(RecordType::Correction, 1.0, 0, corrected.clone());
    fix.supersedes = 1;

    let tags: Vec<String> = Vec::new();
    let delta = encode_record_v4(&fix, &tags, Some(&base)).unwrap();
    let full = encode_record_v4(&fix, &tags, None).unwrap();
    println!(
        "#37 small correction: delta frame {} bytes vs full frame {} bytes (base {} chars)",
        delta.frame.len(),
        full.frame.len(),
        base.chars().count()
    );
    assert!(delta.is_delta, "a small change must delta-encode");
    assert!(
        delta.frame.len() * 3 < full.frame.len(),
        "delta must be far smaller than the full copy"
    );

    // End to end: the stored delta reconstructs byte-exactly.
    let f = tmpfile("delta");
    let mut b = rec(RecordType::Fact, &base);
    b.id = 1;
    append_record(&f, b).unwrap();
    let mut c = fix.clone();
    c.supersedes = 1;
    append_record(&f, c).unwrap();
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 2);
    assert!(data.records[1].is_delta, "the stored correction is a delta");
    assert_eq!(data.records[1].text, corrected);
    let _ = std::fs::remove_file(&f);
}

#[test]
fn totally_different_correction_falls_back_to_full_text() {
    // #37: when the delta would not save bytes, the correction stores
    // the full text instead.
    let base = long_base_text();
    let mut fix = Record::new(
        RecordType::Correction,
        1.0,
        0,
        "a completely unrelated replacement text with no shared words at all xyzzy".to_string(),
    );
    fix.supersedes = 1;
    let enc = encode_record_v4(&fix, &[], Some(&base)).unwrap();
    assert!(
        !enc.is_delta,
        "a totally different correction must store full text"
    );
    let f = tmpfile("delta-full");
    append_record(&f, rec(RecordType::Fact, &base)).unwrap();
    append_record(&f, fix).unwrap();
    let data = read_file(&f).unwrap();
    assert!(!data.records[1].is_delta);
    assert_eq!(
        data.records[1].text,
        "a completely unrelated replacement text with no shared words at all xyzzy"
    );
    let _ = std::fs::remove_file(&f);
}

#[test]
fn delta_base_survives_compaction() {
    // #37: compaction must not drop a base a live delta references —
    // the delta still reconstructs afterwards.
    let f = tmpfile("delta-compact");
    let base = short_base_text();
    append_record(&f, rec(RecordType::Fact, &base)).unwrap();
    let corrected = base.replacen("pricing page", "billing page", 1);
    let mut fix = Record::new(RecordType::Correction, 1.0, 0, corrected.clone());
    fix.supersedes = 1;
    append_record(&f, fix).unwrap();
    let kept = compact(&f).unwrap();
    assert_eq!(kept, 2, "the delta base survives compaction");
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 2);
    assert_eq!(data.records[1].text, corrected, "delta still reconstructs");
    let _ = std::fs::remove_file(&f);
}

// ---------- #40 markers share blocks ----------

#[test]
fn forget_markers_share_blocks_when_packed_but_not_on_append() {
    // #40 (section D measured 6 markers at 288B in their own frames
    // vs 34B compressed together): in v4, markers are ordinary
    // records — but the append path writes ONE block per record, so
    // appended markers each sit in their own block and compress
    // alone. Only a packed build (`build_file_bytes`, as compaction
    // does) puts several frames in one block, where the markers
    // share compression with the real records. Both numbers measured:
    let facts: Vec<Record> = (0..6)
        .map(|i| {
            let mut r = rec(
                RecordType::Fact,
                &format!("real memory number {i} about rust and ottawa"),
            );
            r.id = i as u64 + 1;
            r
        })
        .collect();
    let mut markers: Vec<Record> = (1..=6u64)
        .map(|id| {
            let mut m = forget_marker(id);
            m.id = 6 + id;
            m
        })
        .collect();
    let mut all = facts.clone();
    all.append(&mut markers);

    // Packed (bulk build / post-compaction): the markers share blocks.
    let packed_without = build_file_bytes(&facts, &[], None, 0, None).unwrap().len();
    let packed_with = build_file_bytes(&all, &[], None, 0, None).unwrap().len();
    let packed_marginal = packed_with - packed_without;
    println!(
        "#40 six forget markers packed: {packed_marginal} marginal bytes (section D: 288B own frames, 34B together)"
    );
    assert!(
        packed_marginal < 100,
        "packed markers must compress together, near the 34B section-D number"
    );

    // Append path: one block per record, so the markers cost their
    // own blocks — each pays a block header + a zstd frame, MORE than
    // v3's 288B of own frames. That is the measured #40 PARTIAL:
    // sharing holds only when packed (compaction), not on append.
    let f = tmpfile("markers");
    for r in &facts {
        append_record(&f, r.clone()).unwrap();
    }
    let before = std::fs::metadata(&f).unwrap().len();
    for id in 1..=6u64 {
        append_record(&f, forget_marker(id)).unwrap();
    }
    let appended_marginal = std::fs::metadata(&f).unwrap().len() - before;
    println!("#40 six forget markers appended: {appended_marginal} marginal bytes (own blocks)");
    assert!(
        packed_marginal as u64 <= appended_marginal,
        "packing must beat one-block-per-append"
    );
    // The markers are there, and the records they supersede are hidden.
    let data = read_file(&f).unwrap();
    assert_eq!(data.records.len(), 12);
    assert_eq!(live_records(&data.records, now_unix()).len(), 6);
    assert_eq!(
        data.records.iter().filter(|r| r.is_forget_marker()).count(),
        6
    );
    let _ = std::fs::remove_file(&f);
}

// ---------- misc: init, verify ----------

#[test]
fn larp_init_creates_a_v4_file() {
    let dir = std::env::temp_dir().join(format!("larp-v4-init-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("memory.larp");
    let (ok, out) = cli(&f, &["init"]);
    assert!(ok, "{out}");
    let data = read_file(&f).unwrap();
    assert_eq!(data.version, 4);
    assert_eq!(data.records.len(), 0);
    assert_eq!(data.segments, 0);
    let (ok, out) = cli(&f, &["verify"]);
    assert!(ok, "{out}");
    assert!(out.contains("format_version: 4"), "{out}");
    assert!(out.contains("segments: 0"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v4_file_size_beats_v3_on_the_bench_corpus() {
    // Docs number: bench-style records as a v3 file vs a v4 file
    // (tag table, bitmaps, presence flags, block packing). Compared
    // on the PACKED build: the append path pays the 4 KiB manifest
    // slot plus one block per record, so it is bigger than v3 at
    // this scale — reported, not hidden.
    let texts: Vec<String> = (0..600)
        .map(|i| {
            format!(
                "bench corpus record {i}: the user prefers rust for backend work and python for data scripts, meeting notes discussed quarterly planning and the invoice template"
            )
        })
        .collect();
    let records: Vec<Record> = texts
        .iter()
        .map(|t| {
            let mut r = rec(RecordType::Fact, t);
            r.tags = vec!["bench".to_string(), "work".to_string()];
            r
        })
        .collect();
    let v3f = tmpfile("bench-v3");
    write_v3_file(&v3f, &records);
    let v3_bytes = std::fs::metadata(&v3f).unwrap().len();
    let mut with_ids: Vec<Record> = records.clone();
    for (i, r) in with_ids.iter_mut().enumerate() {
        r.id = i as u64 + 1;
    }
    let packed = build_file_bytes(&with_ids, &[], None, 0, None).unwrap();
    let v4_packed = packed.len() as u64;
    let v4f = tmpfile("bench-v4");
    for r in &records {
        append_record(&v4f, r.clone()).unwrap();
    }
    let v4_append = std::fs::metadata(&v4f).unwrap().len();
    println!("#81/#85/#86 bench corpus (600 records): v3 {v3_bytes} bytes, v4 packed {v4_packed} bytes, v4 appended {v4_append} bytes");
    assert!(
        v4_packed < v3_bytes,
        "packed v4 {v4_packed} must beat v3 {v3_bytes}"
    );
    // The packed build round-trips every record.
    let data = read_file(&v4f).unwrap();
    assert_eq!(data.records.len(), 600);
    let _ = std::fs::remove_file(&v3f);
    let _ = std::fs::remove_file(&v4f);
}

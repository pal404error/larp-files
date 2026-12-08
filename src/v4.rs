//! Format v4: block-compressed segments with a manifest (#81–#90,
//! #36, #37, #40).
//!
//! Layout (see SPEC.md for the full spec):
//! ```text
//! header:        "LARP" | version u16 LE (=4) | slot_size u16 LE
//! manifest slot: len u32 | generation u64 | crc32 u32 | entries | tag table
//! segments*:     "SEGM" header + blocks ("BLCK" header + stored bytes)
//! ```
//! A block holds complete v4 frames and is compressed as a unit; a
//! frame is never split across blocks. The manifest (segment table +
//! tag table + per-segment supersession lists) is rewritten in place
//! on every append, after the segment bytes it describes are written
//! and fsynced; a torn manifest falls back to scanning segment
//! headers, and segments written but not yet in the manifest are
//! adopted by the scan.
//!
//! What this module owns: the v4 on-disk encoding (manifest,
//! segments, blocks, record payloads, delta frames, tag bitmaps,
//! summaries, in-file embeddings), the v4 reader (full and
//! summary-only), the append-only writer, migration (v3 -> v4, via
//! `build_file_bytes`), selective reads (`read_record_by_id`), and
//! the in-file index builder. The library (`lib.rs`) owns the
//! dispatch: `read_file`/`append_record`/`write_file` call in here
//! when the file is v4.
//!
//! No `mmap` here: that needs the `memmap2` crate (a new dependency),
//! so selective reads use positioned `read_at` instead — see
//! [`read_record_by_id_counted`] and the note in CHANGELOG.md.

use crate::sidecar::{file_stat, Embedder, IndexReport, Quantisation, Sidecar, SidecarHeader};
use crate::{
    crc32, first_sentences, get_bytes, get_string, get_svarint, get_uvarint, load_dict, now_unix,
    put_svarint, put_uvarint, read_file, read_file_with, stored_token_count, FileData, ReadOptions,
    Record, RecordType, SkippedBlock, MAGIC, MAX_RECORD_BYTES, MAX_TOTAL_DECODED_BYTES, META_LEAD,
    META_TLDR, SUMMARY_THRESHOLD_CHARS, TLDR_MAX_CHARS,
};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

// ---------- Constants ----------

/// Initial manifest slot size in bytes (#89). The slot doubles when
/// a manifest no longer fits (whole-file rewrite).
pub const MANIFEST_SLOT_BYTES: usize = 4096;
/// A segment fills at this many records (#89).
pub const SEGMENT_MAX_RECORDS: u32 = 256;
/// A segment fills at this many bytes (#89).
pub const SEGMENT_MAX_BYTES: u32 = 64 * 1024;
/// Block packing target in raw (decompressed) bytes (#81). A single
/// frame larger than this gets a block of its own.
pub const BLOCK_TARGET_BYTES: usize = 4096;
/// Age at which `larp gc` moves a record (with its whole chain) to
/// the cold segment (#90).
pub const COLD_AGE_DAYS: i64 = 365;

/// Segment kinds (#89/#90/#84/#83).
pub const SEGMENT_KIND_HOT: u8 = 0;
pub const SEGMENT_KIND_COLD: u8 = 1;
pub const SEGMENT_KIND_EMBEDDING: u8 = 2;
pub const SEGMENT_KIND_TEXT: u8 = 3;

/// One packed block: (payload, min id, max id, record count, new tags).
type PackedBlock = (Vec<u8>, u64, u64, u32, Vec<String>);
/// What `build_record_segments` returns: built segments, the
/// full-text entries for the cold-text segment, and the next
/// segment id.
type BuiltRecordSegments = (Vec<BuiltSegment>, Vec<(u64, String)>, u64);
/// One frame to pack: (record id, frame bytes, newly-introduced tags).
type FrameToPack = (u64, Vec<u8>, Vec<String>);

/// zstd level for hot / embedding / full-text segment blocks (#81).
/// Cold-archive segments use level 19 (see `compression_level`).
pub const BLOCK_LEVEL_HOT: i32 = 3;
pub const BLOCK_LEVEL_COLD: i32 = 19;

const SEGMENT_MAGIC: &[u8; 4] = b"SEGM";
const BLOCK_MAGIC: &[u8; 4] = b"BLCK";
/// Block flags bit 0: the stored bytes are zstd-compressed.
const BLOCK_FLAG_COMPRESSED: u8 = 0x01;

// Presence bits for the v4 record payload (#86/#82/#83/#85/#37).
const PRES_HAS_TOKENS: u8 = 0x01;
const PRES_HAS_SUMMARY: u8 = 0x02;
const PRES_HAS_TAGS: u8 = 0x04;
const PRES_HAS_META: u8 = 0x08;
const PRES_IS_DELTA: u8 = 0x10;
const PRES_HAS_COLD_TEXT: u8 = 0x20;
const PRES_HAS_TTL: u8 = 0x40;
const PRES_HAS_SUPERSEDES: u8 = 0x80;

// ---------- Manifest ----------

/// One supersession entry in a manifest segment: the correction
/// (`killer`) that supersedes `target`, with the killer's timestamp
/// and ttl — everything `get` needs to decide liveness from the
/// manifest alone (#88, no decompression).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Supersession {
    pub target: u64,
    pub killer: u64,
    pub killer_ts: i64,
    pub killer_ttl: i64,
}

/// One segment's row in the manifest (#89).
#[derive(Debug, Clone, Default)]
pub struct ManifestEntry {
    pub seg_id: u64,
    pub kind: u8,
    pub offset: u64,
    pub length: u32,
    pub record_count: u32,
    pub min_id: u64,
    pub max_id: u64,
    pub level: u8,
    pub supersessions: Vec<Supersession>,
}

/// The manifest: segment table + tag table (#89/#85).
#[derive(Debug, Clone, Default)]
pub struct Manifest {
    pub generation: u64,
    pub entries: Vec<ManifestEntry>,
    pub tags: Vec<String>,
}

impl Manifest {
    /// End of the last segment's bytes (== the file length when the
    /// manifest covers everything).
    fn covered_end(&self) -> u64 {
        self.entries
            .iter()
            .map(|e| e.offset + e.length as u64)
            .max()
            .unwrap_or(0)
    }
}

fn encode_manifest(m: &Manifest) -> Vec<u8> {
    let mut payload = Vec::new();
    put_uvarint(&mut payload, m.entries.len() as u64);
    for e in &m.entries {
        put_uvarint(&mut payload, e.seg_id);
        payload.push(e.kind);
        payload.extend_from_slice(&e.offset.to_le_bytes());
        payload.extend_from_slice(&e.length.to_le_bytes());
        payload.extend_from_slice(&e.record_count.to_le_bytes());
        put_uvarint(&mut payload, e.min_id);
        put_uvarint(&mut payload, e.max_id);
        payload.push(e.level);
        put_uvarint(&mut payload, e.supersessions.len() as u64);
        for s in &e.supersessions {
            put_uvarint(&mut payload, s.target);
            put_uvarint(&mut payload, s.killer);
            put_svarint(&mut payload, s.killer_ts);
            put_svarint(&mut payload, s.killer_ttl);
        }
    }
    put_uvarint(&mut payload, m.tags.len() as u64);
    for t in &m.tags {
        put_uvarint(&mut payload, t.len() as u64);
        payload.extend_from_slice(t.as_bytes());
    }
    let total = 4 + 8 + 4 + payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&m.generation.to_le_bytes());
    let mut crc_data = Vec::with_capacity(8 + payload.len());
    crc_data.extend_from_slice(&m.generation.to_le_bytes());
    crc_data.extend_from_slice(&payload);
    out.extend_from_slice(&crc32(&crc_data).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn decode_manifest(bytes: &[u8], slot_size: usize) -> Option<Manifest> {
    if bytes.len() < 16 || slot_size < 16 {
        return None;
    }
    let len = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
    if len < 16 || len > slot_size || len > bytes.len() {
        return None;
    }
    let generation = u64::from_le_bytes(bytes[4..12].try_into().ok()?);
    let crc = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let payload = &bytes[16..len];
    let mut crc_data = Vec::with_capacity(8 + payload.len());
    crc_data.extend_from_slice(&generation.to_le_bytes());
    crc_data.extend_from_slice(payload);
    if crc32(&crc_data) != crc {
        return None;
    }
    let mut off = 0usize;
    let entry_count = get_uvarint(payload, &mut off)? as usize;
    let mut entries = Vec::with_capacity(entry_count.min(1024));
    for _ in 0..entry_count {
        let seg_id = get_uvarint(payload, &mut off)?;
        let kind = *payload.get(off)?;
        off += 1;
        let offset = u64::from_le_bytes(get_bytes(payload, &mut off, 8)?.try_into().ok()?);
        let length = u32::from_le_bytes(get_bytes(payload, &mut off, 4)?.try_into().ok()?);
        let record_count = u32::from_le_bytes(get_bytes(payload, &mut off, 4)?.try_into().ok()?);
        let min_id = get_uvarint(payload, &mut off)?;
        let max_id = get_uvarint(payload, &mut off)?;
        let level = *payload.get(off)?;
        off += 1;
        let sup_count = get_uvarint(payload, &mut off)? as usize;
        let mut supersessions = Vec::with_capacity(sup_count.min(4096));
        for _ in 0..sup_count {
            let target = get_uvarint(payload, &mut off)?;
            let killer = get_uvarint(payload, &mut off)?;
            let killer_ts = get_svarint(payload, &mut off)?;
            let killer_ttl = get_svarint(payload, &mut off)?;
            supersessions.push(Supersession {
                target,
                killer,
                killer_ts,
                killer_ttl,
            });
        }
        entries.push(ManifestEntry {
            seg_id,
            kind,
            offset,
            length,
            record_count,
            min_id,
            max_id,
            level,
            supersessions,
        });
    }
    let tag_count = get_uvarint(payload, &mut off)? as usize;
    let mut tags = Vec::with_capacity(tag_count.min(4096));
    for _ in 0..tag_count {
        tags.push(get_string(payload, &mut off)?);
    }
    if off != payload.len() {
        return None;
    }
    Some(Manifest {
        generation,
        entries,
        tags,
    })
}

// ---------- Segment / block headers ----------

/// A parsed segment header (immutable fields only — everything that
/// changes lives in the manifest).
struct SegmentHeader {
    seg_id: u64,
    kind: u8,
    level: u8,
    meta: Vec<u8>,
}

fn encode_segment_header(seg_id: u64, kind: u8, level: u8, meta: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(SEGMENT_MAGIC);
    put_uvarint(&mut out, seg_id);
    out.push(kind);
    out.push(level);
    put_uvarint(&mut out, meta.len() as u64);
    out.extend_from_slice(meta);
    out
}

fn decode_segment_header(bytes: &[u8], off: usize) -> Option<(SegmentHeader, usize)> {
    if bytes.len() - off < 4 || &bytes[off..off + 4] != SEGMENT_MAGIC {
        return None;
    }
    let mut p = off + 4;
    let seg_id = get_uvarint(bytes, &mut p)?;
    let kind = *bytes.get(p)?;
    p += 1;
    let level = *bytes.get(p)?;
    p += 1;
    let meta_len = get_uvarint(bytes, &mut p)? as usize;
    let meta = get_bytes(bytes, &mut p, meta_len)?.to_vec();
    Some((
        SegmentHeader {
            seg_id,
            kind,
            level,
            meta,
        },
        p,
    ))
}

/// A parsed block header.
#[derive(Debug, Clone)]
struct BlockHeader {
    stored_len: u32,
    raw_len: u32,
    crc: u32,
    min_id: u64,
    max_id: u64,
    flags: u8,
    /// Tags first introduced by the records in this block, in
    /// first-seen order (#85 recovery): the file tag table is the
    /// concatenation of every block's `new_tags` in file order, so a
    /// torn manifest can rebuild the table by scanning block headers
    /// (the manifest's own copy is the fast path). Empty for
    /// text/embedding blocks.
    new_tags: Vec<String>,
}

fn encode_block_header(
    stored_len: u32,
    raw_len: u32,
    crc: u32,
    min_id: u64,
    max_id: u64,
    flags: u8,
    new_tags: &[String],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(BLOCK_MAGIC);
    out.extend_from_slice(&stored_len.to_le_bytes());
    out.extend_from_slice(&raw_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    put_uvarint(&mut out, min_id);
    put_uvarint(&mut out, max_id);
    out.push(flags);
    put_uvarint(&mut out, new_tags.len() as u64);
    for t in new_tags {
        put_uvarint(&mut out, t.len() as u64);
        out.extend_from_slice(t.as_bytes());
    }
    out
}

fn decode_block_header(bytes: &[u8], off: usize) -> Option<(BlockHeader, usize)> {
    if bytes.len() - off < 4 + 4 + 4 + 4 || &bytes[off..off + 4] != BLOCK_MAGIC {
        return None;
    }
    let mut p = off + 4;
    let stored_len = u32::from_le_bytes(bytes[p..p + 4].try_into().ok()?);
    p += 4;
    let raw_len = u32::from_le_bytes(bytes[p..p + 4].try_into().ok()?);
    p += 4;
    let crc = u32::from_le_bytes(bytes[p..p + 4].try_into().ok()?);
    p += 4;
    let min_id = get_uvarint(bytes, &mut p)?;
    let max_id = get_uvarint(bytes, &mut p)?;
    let flags = *bytes.get(p)?;
    p += 1;
    let tag_count = get_uvarint(bytes, &mut p)? as usize;
    if tag_count > 4096 {
        return None;
    }
    let mut new_tags = Vec::with_capacity(tag_count.min(64));
    for _ in 0..tag_count {
        new_tags.push(get_string(bytes, &mut p)?);
    }
    Some((
        BlockHeader {
            stored_len,
            raw_len,
            crc,
            min_id,
            max_id,
            flags,
            new_tags,
        },
        p,
    ))
}

/// Walk the blocks of one segment in `bytes`, calling `f` for each
/// block header + stored-bytes range. Stops at the first block that
/// does not parse (returns false) or at the segment end.
fn walk_blocks<F>(bytes: &[u8], seg_start: usize, seg_end: usize, mut f: F) -> bool
where
    F: FnMut(usize, &BlockHeader, &[u8]) -> bool,
{
    let mut off = seg_start;
    while off < seg_end {
        let Some((h, payload_off)) = decode_block_header(bytes, off) else {
            return false;
        };
        let end = payload_off + h.stored_len as usize;
        if end > seg_end || end > bytes.len() {
            return false;
        }
        if !f(off, &h, &bytes[payload_off..end]) {
            return false;
        }
        off = end;
    }
    off == seg_end
}

// ---------- Record payload (v4) ----------

/// The summary a record carries inline (#83): the record's own
/// `summary` field first, then stored TL;DR / lead metadata, else —
/// for a long record — the same derivation `add_summary_meta` uses
/// (first sentence, cut to 120 chars, for non-episodes; first two
/// sentences for episodes). Short records get no summary.
fn record_summary_for(r: &Record) -> Option<String> {
    if let Some(s) = &r.summary {
        if !s.is_empty() {
            return Some(s.clone());
        }
    }
    for (k, v) in &r.meta {
        if k == META_TLDR || k == META_LEAD {
            return Some(v.clone());
        }
    }
    if r.text.chars().count() <= SUMMARY_THRESHOLD_CHARS {
        return None;
    }
    if r.rtype == RecordType::Episode {
        let lead = first_sentences(&r.text, 2);
        if lead.is_empty() {
            None
        } else {
            Some(lead)
        }
    } else {
        let first = first_sentences(&r.text, 1);
        let tldr: String = first.chars().take(TLDR_MAX_CHARS).collect();
        let tldr = tldr.trim_end().to_string();
        if tldr.is_empty() {
            None
        } else {
            Some(tldr)
        }
    }
}

/// Whether byte index `n` is a UTF-8 character boundary in
/// `bytes` (valid UTF-8 assumed): the byte there is not a
/// continuation byte (0x80..0xBF).
fn is_boundary(bytes: &[u8], n: usize) -> bool {
    n == 0 || n >= bytes.len() || (bytes[n] & 0xC0) != 0x80
}

/// Longest common byte prefix of `a` and `b`, clamped down to a
/// UTF-8 character boundary (the shared prefix has the same
/// boundaries in both).
fn common_prefix_len(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut n = 0;
    while n < a.len() && n < b.len() && a[n] == b[n] {
        n += 1;
    }
    while n > 0 && !is_boundary(a, n) {
        n -= 1;
    }
    n
}

/// Longest common byte suffix of `a` and `b` (not overlapping the
/// `prefix_len` bytes already claimed), clamped to a character
/// boundary.
fn common_suffix_len(a: &str, b: &str, prefix_len: usize) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut n = 0;
    while n < a.len() - prefix_len
        && n < b.len() - prefix_len
        && a[a.len() - 1 - n] == b[b.len() - 1 - n]
    {
        n += 1;
    }
    // Clamp the suffix start to a boundary in `a` (the shared suffix
    // has the same boundaries in both).
    let mut start = a.len() - n;
    while start < a.len() && !is_boundary(a, start) {
        start += 1;
    }
    a.len() - start
}

/// Delta-split `text` against `base` (#37): (prefix_len,
/// suffix_len, middle). Returns None when the delta would not save
/// bytes over storing the full text.
fn delta_parts(base: &str, text: &str) -> Option<(u64, u64, Vec<u8>)> {
    if base == text {
        return None;
    }
    let prefix = common_prefix_len(base, text);
    let suffix = common_suffix_len(base, text, prefix);
    let middle = &text.as_bytes()[prefix..text.len() - suffix];
    // Byte cost of the delta fields vs the full-text field, both as
    // they would be encoded (varint lengths + bytes).
    let mut delta_cost = Vec::new();
    put_uvarint(&mut delta_cost, prefix as u64);
    put_uvarint(&mut delta_cost, suffix as u64);
    put_uvarint(&mut delta_cost, middle.len() as u64);
    let mut full_cost = Vec::new();
    put_uvarint(&mut full_cost, text.len() as u64);
    if delta_cost.len() + middle.len() >= full_cost.len() + text.len() {
        return None;
    }
    Some((prefix as u64, suffix as u64, middle.to_vec()))
}

/// One encoded v4 record: the complete frame, whether it was stored
/// as a delta, and the full-text entry for the cold-text segment
/// when the record was split (#83).
pub struct EncodedRecord {
    pub frame: Vec<u8>,
    pub is_delta: bool,
    pub text_entry: Option<(u64, String)>,
}

fn bitmap_for(tags: &[String], table: &[String]) -> Result<Vec<u8>, String> {
    let mut max_bit = 0usize;
    let mut bits: Vec<usize> = Vec::with_capacity(tags.len());
    for t in tags {
        let idx = table
            .iter()
            .position(|x| x == t)
            .ok_or_else(|| format!("tag '{t}' is not in the file tag table"))?;
        bits.push(idx);
        max_bit = max_bit.max(idx);
    }
    let mut out = vec![0u8; max_bit / 8 + 1];
    for idx in bits {
        out[idx / 8] |= 1 << (idx % 8);
    }
    Ok(out)
}

/// The record payload inside a v4 frame (everything after the
/// `payload_len | id | flags` header). Used by `train_dict`, which
/// trains the shared dictionary on payload bytes.
pub fn frame_payload(frame: &[u8]) -> Option<&[u8]> {
    let mut p = 0usize;
    let _len = get_uvarint(frame, &mut p)?;
    let _id = get_uvarint(frame, &mut p)?;
    let _flags = *frame.get(p)?;
    p += 1;
    Some(&frame[p..])
}

/// Encode one record as a v4 frame (#86/#82/#83/#85/#37). `tags` is
/// the file tag table (the record's tags must already be in it).
/// `base_text` is the superseded record's full text when this is a
/// correction that may delta-encode against it (None otherwise).
pub fn encode_record_v4(
    r: &Record,
    tags: &[String],
    base_text: Option<&str>,
) -> Result<EncodedRecord, String> {
    if r.text.len() as u64 > MAX_RECORD_BYTES {
        return Err(format!(
            "record is {} bytes encoded; the per-record limit is {} bytes (16 MiB)",
            r.text.len(),
            MAX_RECORD_BYTES
        ));
    }
    let summary = record_summary_for(r);
    // #82: token count of the FULL text — the exact tokenizer when
    // available and the text is small, the chars/4 estimate above
    // 16 KiB (the exact tokenizer is superlinear on very long
    // inputs; see `stored_token_count`).
    let stored = r
        .stored_tokens
        .unwrap_or_else(|| stored_token_count(&r.text));
    // #37: a correction may store a delta against its base.
    let mut delta: Option<(u64, u64, Vec<u8>)> = None;
    if r.rtype == RecordType::Correction && r.supersedes != 0 {
        if let Some(base) = base_text {
            delta = delta_parts(base, &r.text);
        }
    }
    let is_delta = delta.is_some();
    // #83: split when there is a summary worth showing inline and
    // the full text is longer than it. A delta record never splits
    // (its inline field holds the delta middle, not the summary).
    let split = !is_delta
        && summary.is_some()
        && r.text.chars().count() > SUMMARY_THRESHOLD_CHARS
        && summary.as_deref() != Some(r.text.as_str());
    let inline_text: &str = if split {
        summary.as_deref().unwrap()
    } else {
        &r.text
    };
    // Meta without the lead/TL;DR: they live in the summary field
    // now, and the reader re-adds them (see decode_record_v4).
    let stored_meta: Vec<&(String, String)> = r
        .meta
        .iter()
        .filter(|(k, _)| k != META_TLDR && k != META_LEAD)
        .collect();
    let mut presence: u8 = PRES_HAS_TOKENS;
    if summary.is_some() {
        presence |= PRES_HAS_SUMMARY;
    }
    if !r.tags.is_empty() {
        presence |= PRES_HAS_TAGS;
    }
    if !stored_meta.is_empty() {
        presence |= PRES_HAS_META;
    }
    if is_delta {
        presence |= PRES_IS_DELTA;
    }
    if split {
        presence |= PRES_HAS_COLD_TEXT;
    }
    if r.ttl_secs != 0 {
        presence |= PRES_HAS_TTL;
    }
    if r.supersedes != 0 {
        presence |= PRES_HAS_SUPERSEDES;
    }
    let mut payload = Vec::new();
    payload.push(r.rtype.tag());
    put_svarint(&mut payload, r.timestamp);
    payload.extend_from_slice(&r.salience.to_le_bytes());
    payload.push(presence);
    if r.ttl_secs != 0 {
        put_svarint(&mut payload, r.ttl_secs);
    }
    if r.supersedes != 0 {
        put_uvarint(&mut payload, r.supersedes);
    }
    put_uvarint(&mut payload, stored as u64);
    if let Some(s) = &summary {
        put_uvarint(&mut payload, s.len() as u64);
        payload.extend_from_slice(s.as_bytes());
    }
    match &delta {
        Some((prefix, suffix, middle)) => {
            put_uvarint(&mut payload, *prefix);
            put_uvarint(&mut payload, *suffix);
            put_uvarint(&mut payload, middle.len() as u64);
            payload.extend_from_slice(middle);
        }
        None => {
            put_uvarint(&mut payload, inline_text.len() as u64);
            payload.extend_from_slice(inline_text.as_bytes());
        }
    }
    if !r.tags.is_empty() {
        let bitmap = bitmap_for(&r.tags, tags)?;
        put_uvarint(&mut payload, bitmap.len() as u64);
        payload.extend_from_slice(&bitmap);
    }
    if !stored_meta.is_empty() {
        put_uvarint(&mut payload, stored_meta.len() as u64);
        for (k, v) in stored_meta {
            put_uvarint(&mut payload, k.len() as u64);
            payload.extend_from_slice(k.as_bytes());
            put_uvarint(&mut payload, v.len() as u64);
            payload.extend_from_slice(v.as_bytes());
        }
    }
    if payload.len() as u64 > MAX_RECORD_BYTES {
        return Err(format!(
            "record is {} bytes encoded; the per-record limit is {} bytes (16 MiB)",
            payload.len(),
            MAX_RECORD_BYTES
        ));
    }
    let mut frame = Vec::new();
    put_uvarint(&mut frame, payload.len() as u64);
    put_uvarint(&mut frame, r.id);
    frame.push(0u8); // flags: reserved, must be 0
    frame.extend_from_slice(&payload);
    Ok(EncodedRecord {
        frame,
        is_delta,
        text_entry: if split {
            Some((r.id, r.text.clone()))
        } else {
            None
        },
    })
}

/// A decoded v4 record before delta/cold-text resolution: `record`
/// holds the INLINE text (the summary when split), `delta` the
/// delta parts when the frame was a delta, `split` whether the full
/// text lives in the cold-text segment.
struct RawV4Record {
    record: Record,
    delta: Option<(u64, u64, Vec<u8>)>,
    split: bool,
    /// File offset / byte length of the block this record came from
    /// (for skipping the block when its delta cannot be
    /// reconstructed or its full text is missing).
    block_offset: u64,
    block_len: u32,
}

fn decode_record_v4(payload: &[u8], id: u64, tags: &[String]) -> Option<RawV4Record> {
    let mut off = 0usize;
    let rtype = RecordType::from_tag(*payload.get(off)?)?;
    off += 1;
    let timestamp = get_svarint(payload, &mut off)?;
    let salience = f32::from_le_bytes(get_bytes(payload, &mut off, 4)?.try_into().ok()?);
    let presence = *payload.get(off)?;
    off += 1;
    let ttl_secs = if presence & PRES_HAS_TTL != 0 {
        get_svarint(payload, &mut off)?
    } else {
        0
    };
    let supersedes = if presence & PRES_HAS_SUPERSEDES != 0 {
        get_uvarint(payload, &mut off)?
    } else {
        0
    };
    let stored_tokens = if presence & PRES_HAS_TOKENS != 0 {
        Some(get_uvarint(payload, &mut off)? as usize)
    } else {
        None
    };
    let summary = if presence & PRES_HAS_SUMMARY != 0 {
        Some(get_string(payload, &mut off)?)
    } else {
        None
    };
    let is_delta = presence & PRES_IS_DELTA != 0;
    let split = presence & PRES_HAS_COLD_TEXT != 0;
    if is_delta && split {
        return None;
    }
    let (text, delta) = if is_delta {
        let prefix = get_uvarint(payload, &mut off)?;
        let suffix = get_uvarint(payload, &mut off)?;
        let middle_len = get_uvarint(payload, &mut off)? as usize;
        let middle = get_bytes(payload, &mut off, middle_len)?.to_vec();
        (String::new(), Some((prefix, suffix, middle)))
    } else {
        (get_string(payload, &mut off)?, None)
    };
    let record_tags = if presence & PRES_HAS_TAGS != 0 {
        let bitmap_len = get_uvarint(payload, &mut off)? as usize;
        let bitmap = get_bytes(payload, &mut off, bitmap_len)?;
        let mut out = Vec::new();
        for (byte_idx, byte) in bitmap.iter().enumerate() {
            for bit in 0..8u8 {
                if byte & (1 << bit) != 0 {
                    let idx = byte_idx * 8 + bit as usize;
                    out.push(tags.get(idx)?.clone());
                }
            }
        }
        out
    } else {
        Vec::new()
    };
    let mut meta = Vec::new();
    // The summary is re-added to metadata so every downstream path
    // that reads `larp.tldr` / `larp.lead` (recall rendering, `get`,
    // the ledger baseline) behaves exactly as it did on v3 files.
    // Episodes re-add as a lead, everything else as a TL;DR — the
    // display path (`record_summary`) checks TL;DR first, then the
    // lead, so the shown summary is the same either way.
    if let Some(s) = &summary {
        let key = if rtype == RecordType::Episode {
            META_LEAD
        } else {
            META_TLDR
        };
        meta.push((key.to_string(), s.clone()));
    }
    if presence & PRES_HAS_META != 0 {
        let meta_count = get_uvarint(payload, &mut off)? as usize;
        for _ in 0..meta_count {
            let k = get_string(payload, &mut off)?;
            let v = get_string(payload, &mut off)?;
            meta.push((k, v));
        }
    }
    if off != payload.len() {
        return None;
    }
    Some(RawV4Record {
        record: Record {
            id,
            rtype,
            timestamp,
            salience,
            ttl_secs,
            supersedes,
            text,
            tags: record_tags,
            meta,
            stored_tokens,
            summary: summary.clone(),
            cold_text: split,
            is_delta,
        },
        delta,
        split,
        block_offset: 0,
        block_len: 0,
    })
}

// ---------- Cold-text segment entries (#83) ----------

/// Encode one full-text entry: `id uvarint | len uvarint | text`.
pub fn encode_text_entry(id: u64, text: &str) -> Vec<u8> {
    let mut out = Vec::new();
    put_uvarint(&mut out, id);
    put_uvarint(&mut out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
    out
}

fn decode_text_entries(payload: &[u8]) -> Option<Vec<(u64, String)>> {
    let mut off = 0usize;
    let mut out = Vec::new();
    while off < payload.len() {
        let id = get_uvarint(payload, &mut off)?;
        let text = get_string(payload, &mut off)?;
        out.push((id, text));
    }
    Some(out)
}

// ---------- Block compression (#81) ----------

fn compress_block(raw: &[u8], level: i32, dict: Option<&[u8]>) -> Result<(Vec<u8>, u8), String> {
    let compressed = match dict {
        Some(d) => {
            let mut c =
                zstd::bulk::Compressor::with_dictionary(level, d).map_err(|e| e.to_string())?;
            c.compress(raw).map_err(|e| e.to_string())?
        }
        None => zstd::bulk::compress(raw, level).map_err(|e| e.to_string())?,
    };
    if compressed.len() < raw.len() {
        Ok((compressed, BLOCK_FLAG_COMPRESSED))
    } else {
        Ok((raw.to_vec(), 0u8))
    }
}

/// Decompress one block's stored bytes. None on a bad flags byte, a
/// length mismatch, or a decompression failure / over-capacity
/// decode (the caller treats the block as torn).
fn decompress_block(
    stored: &[u8],
    raw_len: u32,
    flags: u8,
    dict: Option<&[u8]>,
) -> Option<Vec<u8>> {
    if flags & !BLOCK_FLAG_COMPRESSED != 0 {
        return None;
    }
    if raw_len as u64 > MAX_RECORD_BYTES {
        return None;
    }
    if flags & BLOCK_FLAG_COMPRESSED != 0 {
        let out = crate::decompress_capped_with(stored, dict)?;
        if out.len() as u64 != raw_len as u64 {
            return None;
        }
        Some(out)
    } else {
        if stored.len() as u64 != raw_len as u64 {
            return None;
        }
        Some(stored.to_vec())
    }
}

/// Encode one block: compress the raw block payload (concatenated
/// frames or text entries), then the block header + stored bytes.
fn encode_block(
    raw_payload: &[u8],
    min_id: u64,
    max_id: u64,
    level: i32,
    dict: Option<&[u8]>,
    new_tags: &[String],
) -> Result<Vec<u8>, String> {
    let (stored, flags) = compress_block(raw_payload, level, dict)?;
    let crc = crc32(&stored);
    let mut out = encode_block_header(
        stored.len() as u32,
        raw_payload.len() as u32,
        crc,
        min_id,
        max_id,
        flags,
        new_tags,
    );
    out.extend_from_slice(&stored);
    Ok(out)
}

/// Pack frames into block payloads of at most [`BLOCK_TARGET_BYTES`]
/// raw bytes each. A single frame larger than the target gets a
/// block of its own — frames are never split across blocks.
/// Frames carry their newly-introduced tags; a block's `new_tags`
/// is the concatenation of its frames', in order. Returns (block
/// payload, min id, max id, frame count, new tags) per block.
fn pack_frames(frames: &[FrameToPack]) -> Vec<PackedBlock> {
    let mut blocks: Vec<PackedBlock> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut cur_min = u64::MAX;
    let mut cur_max = 0u64;
    let mut cur_count = 0u32;
    let mut cur_tags: Vec<String> = Vec::new();
    for (id, f, tags) in frames {
        if !cur.is_empty() && cur.len() + f.len() > BLOCK_TARGET_BYTES {
            blocks.push((
                std::mem::take(&mut cur),
                cur_min,
                cur_max,
                cur_count,
                std::mem::take(&mut cur_tags),
            ));
            cur_min = u64::MAX;
            cur_max = 0;
            cur_count = 0;
        }
        cur.extend_from_slice(f);
        cur_min = cur_min.min(*id);
        cur_max = cur_max.max(*id);
        cur_count += 1;
        cur_tags.extend(tags.iter().cloned());
    }
    if !cur.is_empty() {
        blocks.push((cur, cur_min, cur_max, cur_count, cur_tags));
    }
    blocks
}

// ---------- File building ----------

/// One built segment: its bytes and its manifest entry (offset
/// filled in when the file is assembled).
struct BuiltSegment {
    bytes: Vec<u8>,
    entry: ManifestEntry,
}

/// Group block payloads into segments of at most
/// [`SEGMENT_MAX_RECORDS`] records / [`SEGMENT_MAX_BYTES`] bytes.
/// `blocks` are (payload, min id, max id, record count, new tags);
/// `meta` is the segment-header meta (empty except for embedding
/// segments).
fn group_blocks_into_segments(
    blocks: Vec<PackedBlock>,
    kind: u8,
    level: i32,
    meta: &[u8],
    seg_id_start: u64,
    dict: Option<&[u8]>,
) -> Result<(Vec<BuiltSegment>, u64), String> {
    let mut out: Vec<BuiltSegment> = Vec::new();
    let mut seg_id = seg_id_start;
    let mut cur_blocks: Vec<Vec<u8>> = Vec::new();
    let mut cur_records = 0u32;
    let mut cur_bytes = 0u32;
    let mut cur_min = u64::MAX;
    let mut cur_max = 0u64;
    let flush = |cur_blocks: &mut Vec<Vec<u8>>,
                 cur_records: &mut u32,
                 cur_bytes: &mut u32,
                 cur_min: &mut u64,
                 cur_max: &mut u64,
                 out: &mut Vec<BuiltSegment>,
                 seg_id: &mut u64| {
        if cur_blocks.is_empty() {
            return;
        }
        let header = encode_segment_header(*seg_id, kind, level as u8, meta);
        let mut bytes = header;
        for b in cur_blocks.drain(..) {
            bytes.extend_from_slice(&b);
        }
        out.push(BuiltSegment {
            bytes: bytes.clone(),
            entry: ManifestEntry {
                seg_id: *seg_id,
                kind,
                offset: 0,
                length: bytes.len() as u32,
                record_count: *cur_records,
                min_id: *cur_min,
                max_id: *cur_max,
                level: level as u8,
                supersessions: Vec::new(),
            },
        });
        *seg_id += 1;
        *cur_records = 0;
        *cur_bytes = 0;
        *cur_min = u64::MAX;
        *cur_max = 0;
    };
    for (payload, min_id, max_id, count, new_tags) in blocks {
        let block = encode_block(&payload, min_id, max_id, level, dict, &new_tags)?;
        let block_len = block.len() as u32;
        if !cur_blocks.is_empty()
            && (cur_records + count > SEGMENT_MAX_RECORDS
                || cur_bytes + block_len > SEGMENT_MAX_BYTES)
        {
            flush(
                &mut cur_blocks,
                &mut cur_records,
                &mut cur_bytes,
                &mut cur_min,
                &mut cur_max,
                &mut out,
                &mut seg_id,
            );
        }
        cur_blocks.push(block);
        cur_records += count;
        cur_bytes += block_len;
        cur_min = cur_min.min(min_id);
        cur_max = cur_max.max(max_id);
    }
    flush(
        &mut cur_blocks,
        &mut cur_records,
        &mut cur_bytes,
        &mut cur_min,
        &mut cur_max,
        &mut out,
        &mut seg_id,
    );
    Ok((out, seg_id))
}

/// Build segments for records: encode each record (delta-encoding
/// against the write set's bases), pack frames into blocks, group
/// into segments. Returns the segments and the full-text entries
/// (for the cold-text segment).
fn build_record_segments(
    records: &[Record],
    kind: u8,
    level: i32,
    tags: &[String],
    by_id: &HashMap<u64, &Record>,
    seg_id_start: u64,
    dict: Option<&[u8]>,
) -> Result<BuiltRecordSegments, String> {
    let mut frames: Vec<FrameToPack> = Vec::with_capacity(records.len());
    let mut text_entries: Vec<(u64, String)> = Vec::new();
    // Supersessions per record id, filled in as segments are built.
    let mut supers: HashMap<u64, Supersession> = HashMap::new();
    // First occurrence of each tag in this write set (record index):
    // the block holding that record carries the tag in its header.
    let mut first_seen: HashMap<&str, usize> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        for t in &r.tags {
            first_seen.entry(t.as_str()).or_insert(i);
        }
    }
    for (i, r) in records.iter().enumerate() {
        if r.cold_text {
            return Err(
                "cannot write a record whose full text was not loaded (summary-mode read)"
                    .to_string(),
            );
        }
        let base_text = if r.rtype == RecordType::Correction && r.supersedes != 0 {
            by_id.get(&r.supersedes).map(|b| b.text.as_str())
        } else {
            None
        };
        // #37: a delta's base must not itself be split — a split
        // base's full text lives in the cold-text segment, which a
        // summary-mode read never opens, so the delta could not be
        // reconstructed there. Store the full text instead.
        let base_text = match base_text {
            Some(_) if would_split(by_id.get(&r.supersedes).unwrap()) => None,
            other => other,
        };
        let enc = encode_record_v4(r, tags, base_text)?;
        if r.rtype == RecordType::Correction && r.supersedes != 0 {
            supers.insert(
                r.id,
                Supersession {
                    target: r.supersedes,
                    killer: r.id,
                    killer_ts: r.timestamp,
                    killer_ttl: r.ttl_secs,
                },
            );
        }
        if let Some(entry) = enc.text_entry {
            text_entries.push(entry);
        }
        let new_tags: Vec<String> = r
            .tags
            .iter()
            .filter(|t| first_seen.get(t.as_str()) == Some(&i))
            .cloned()
            .collect();
        frames.push((r.id, enc.frame, new_tags));
    }
    let blocks = pack_frames(&frames);
    let (mut segments, next_seg) =
        group_blocks_into_segments(blocks, kind, level, &[], seg_id_start, dict)?;
    // Attach each segment's supersessions (from the records it
    // holds — segments are built in record order, so walk the
    // records in the same grouping).
    {
        let mut rec_iter = records.iter();
        for seg in segments.iter_mut() {
            let mut ss = Vec::new();
            for _ in 0..seg.entry.record_count {
                if let Some(r) = rec_iter.next() {
                    if let Some(s) = supers.get(&r.id) {
                        ss.push(s.clone());
                    }
                }
            }
            seg.entry.supersessions = ss;
        }
    }
    Ok((segments, text_entries, next_seg))
}

/// Whether `r` would be stored split (#83): it has a summary, its
/// full text is longer than the summary, and it is long enough to
/// split. Mirrors the encoder's split decision.
fn would_split(r: &Record) -> bool {
    if r.is_delta {
        return false;
    }
    match record_summary_for(r) {
        Some(s) => r.text.chars().count() > SUMMARY_THRESHOLD_CHARS && s != r.text,
        None => false,
    }
}

/// Build full-text segment blocks from entries (#83): entries packed
/// into <=4096-byte payloads, each entry `id uvarint | len uvarint |
/// text bytes`. Returns (payload, min id, max id, count, no new tags).
fn text_blocks(entries: &[(u64, String)]) -> Vec<PackedBlock> {
    let mut blocks = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut cur_min = u64::MAX;
    let mut cur_max = 0u64;
    let mut cur_count = 0u32;
    for (id, text) in entries {
        let enc = encode_text_entry(*id, text);
        if !cur.is_empty() && cur.len() + enc.len() > BLOCK_TARGET_BYTES {
            blocks.push((
                std::mem::take(&mut cur),
                cur_min,
                cur_max,
                cur_count,
                Vec::new(),
            ));
            cur_min = u64::MAX;
            cur_max = 0;
            cur_count = 0;
        }
        cur.extend_from_slice(&enc);
        cur_min = cur_min.min(*id);
        cur_max = cur_max.max(*id);
        cur_count += 1;
    }
    if !cur.is_empty() {
        blocks.push((cur, cur_min, cur_max, cur_count, Vec::new()));
    }
    blocks
}

/// Build embedding-segment blocks from a sidecar (#84): entries
/// partitioned so each block payload is one sidecar encoding (header
/// plus a subset of entries) of at most ~4096 bytes. Returns
/// (payload, min id, max id, count, no new tags).
fn embedding_blocks(sidecar: &Sidecar) -> Vec<PackedBlock> {
    let mut ids: Vec<u64> = sidecar.vectors.keys().copied().collect();
    ids.sort_unstable();
    let mut blocks = Vec::new();
    let mut cur_ids: Vec<u64> = Vec::new();
    let mut cur_len = 0usize;
    let header_len = sidecar.header.encode().len();
    for id in ids {
        let chunks = &sidecar.vectors[&id];
        // Encoded size of this id's entries (id + chunk idx varints
        // + vector bytes at the segment's quantisation).
        let per_chunk = match sidecar.header.quant {
            Quantisation::Fp32 => sidecar.header.dim as usize * 4,
            Quantisation::Fp16 => sidecar.header.dim as usize * 2,
            Quantisation::Int8 => 4 + sidecar.header.dim as usize,
        };
        let entry_len = chunks.len() * (4 + per_chunk);
        if !cur_ids.is_empty() && header_len + cur_len + entry_len > BLOCK_TARGET_BYTES {
            let mut sub = Sidecar::new(sidecar.header.clone());
            for cid in &cur_ids {
                sub.vectors.insert(*cid, sidecar.vectors[cid].clone());
            }
            let payload = sub.encode();
            let min = *cur_ids.iter().min().unwrap();
            let max = *cur_ids.iter().max().unwrap();
            let count = cur_ids.len() as u32;
            blocks.push((payload, min, max, count, Vec::new()));
            cur_ids = Vec::new();
            cur_len = 0;
        }
        cur_ids.push(id);
        cur_len += entry_len;
    }
    if !cur_ids.is_empty() {
        let mut sub = Sidecar::new(sidecar.header.clone());
        for cid in &cur_ids {
            sub.vectors.insert(*cid, sidecar.vectors[cid].clone());
        }
        let payload = sub.encode();
        let min = *cur_ids.iter().min().unwrap();
        let max = *cur_ids.iter().max().unwrap();
        let count = cur_ids.len() as u32;
        blocks.push((payload, min, max, count, Vec::new()));
    }
    blocks
}

/// Build a complete v4 file in memory: hot segments, cold segments,
/// a full-text segment when any record split, and an embedding
/// segment when `vectors` is given. `min_slot` forces the manifest
/// slot to at least that size (used when growing the slot).
pub fn build_file_bytes(
    hot: &[Record],
    cold: &[Record],
    vectors: Option<&Sidecar>,
    min_slot: usize,
    dict: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    // Tag table: first-seen order over hot then cold records.
    let mut tags: Vec<String> = Vec::new();
    for r in hot.iter().chain(cold.iter()) {
        for t in &r.tags {
            if !tags.contains(t) {
                tags.push(t.clone());
            }
        }
    }
    let by_id: HashMap<u64, &Record> = hot.iter().chain(cold.iter()).map(|r| (r.id, r)).collect();
    let mut segments: Vec<BuiltSegment> = Vec::new();
    let mut seg_id = 1u64;
    let mut hot_text_entries: Vec<(u64, String)> = Vec::new();
    let mut cold_text_entries: Vec<(u64, String)> = Vec::new();
    if !hot.is_empty() {
        let (mut segs, entries, next) = build_record_segments(
            hot,
            SEGMENT_KIND_HOT,
            BLOCK_LEVEL_HOT,
            &tags,
            &by_id,
            seg_id,
            dict,
        )?;
        segments.append(&mut segs);
        hot_text_entries.extend(entries);
        seg_id = next;
    }
    if !cold.is_empty() {
        let (mut segs, entries, next) = build_record_segments(
            cold,
            SEGMENT_KIND_COLD,
            BLOCK_LEVEL_COLD,
            &tags,
            &by_id,
            seg_id,
            dict,
        )?;
        segments.append(&mut segs);
        cold_text_entries.extend(entries);
        seg_id = next;
    }
    // Full-text segments, one per temperature (#83/#32): hot texts at
    // level 3, cold texts at level 19 — a cold record's full text
    // gets the same hard compression as its frame.
    for (entries, level) in [
        (hot_text_entries, BLOCK_LEVEL_HOT),
        (cold_text_entries, BLOCK_LEVEL_COLD),
    ] {
        if entries.is_empty() {
            continue;
        }
        let mut entries = entries;
        entries.sort_by_key(|(id, _)| *id);
        let blocks = text_blocks(&entries);
        let (mut segs, next) =
            group_blocks_into_segments(blocks, SEGMENT_KIND_TEXT, level, &[], seg_id, dict)?;
        segments.append(&mut segs);
        seg_id = next;
    }
    if let Some(sc) = vectors {
        if !sc.vectors.is_empty() {
            let blocks = embedding_blocks(sc);
            let meta = sc.header.encode();
            let (mut segs, next) = group_blocks_into_segments(
                blocks,
                SEGMENT_KIND_EMBEDDING,
                BLOCK_LEVEL_HOT,
                &meta,
                seg_id,
                dict,
            )?;
            segments.append(&mut segs);
            seg_id = next;
        }
    }
    let _ = seg_id;
    // Manifest slot sizing: segments start after the slot, so the
    // slot size shifts the offsets; iterate until stable.
    let mut slot = MANIFEST_SLOT_BYTES.max(min_slot);
    let manifest = loop {
        let mut off = 8u64 + slot as u64;
        let mut entries: Vec<ManifestEntry> = Vec::with_capacity(segments.len());
        for s in &segments {
            let mut e = s.entry.clone();
            e.offset = off;
            entries.push(e);
            off += s.entry.length as u64;
        }
        let m = Manifest {
            generation: 1,
            entries,
            tags: tags.clone(),
        };
        let blob = encode_manifest(&m);
        if blob.len() <= slot {
            break m;
        }
        slot *= 2;
        if slot > 1 << 20 {
            return Err("manifest slot would exceed 1 MiB (too many segments/tags)".to_string());
        }
    };
    let blob = encode_manifest(&manifest);
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&(slot as u16).to_le_bytes());
    out.extend_from_slice(&blob);
    out.resize(8 + slot, 0);
    for s in &segments {
        out.extend_from_slice(&s.bytes);
    }
    Ok(out)
}

/// An empty v4 file: header + an empty manifest slot.
pub fn empty_file_bytes() -> Vec<u8> {
    let m = Manifest::default();
    let blob = encode_manifest(&m);
    let slot = MANIFEST_SLOT_BYTES;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&(slot as u16).to_le_bytes());
    out.extend_from_slice(&blob);
    out.resize(8 + slot, 0);
    out
}

/// Manifest slot size recorded in a v4 file's header (0 = absent,
/// treated as the initial size).
fn slot_size_of(bytes: &[u8]) -> usize {
    if bytes.len() < 8 {
        return MANIFEST_SLOT_BYTES;
    }
    let n = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
    if n == 0 {
        MANIFEST_SLOT_BYTES
    } else {
        n
    }
}

// ---------- Scanning (torn manifest / orphan segments) ----------

/// One segment found by scanning (not from the manifest).
struct ScannedSegment {
    entry: ManifestEntry,
}

/// Scan segments starting at `off`: returns the segments found and
/// the offset where unparseable bytes start (None when the scan ran
/// exactly to EOF). Block CRCs are NOT checked here — the reader
/// checks them when it decodes; the scan only needs block
/// boundaries to find segment ends.
fn scan_segments(bytes: &[u8], mut off: usize) -> (Vec<ScannedSegment>, Option<usize>) {
    let mut out = Vec::new();
    while off < bytes.len() {
        let Some((header, mut p)) = decode_segment_header(bytes, off) else {
            return (out, Some(off));
        };
        let seg_start = off;
        let mut min_id = u64::MAX;
        let mut max_id = 0u64;
        let mut ok = true;
        while p < bytes.len() {
            // A new segment header ends this segment.
            if bytes.len() - p >= 4 && &bytes[p..p + 4] == SEGMENT_MAGIC {
                break;
            }
            let Some((h, payload_off)) = decode_block_header(bytes, p) else {
                ok = false;
                break;
            };
            let end = payload_off + h.stored_len as usize;
            if end > bytes.len() {
                ok = false;
                break;
            }
            min_id = min_id.min(h.min_id);
            max_id = max_id.max(h.max_id);
            p = end;
        }
        if !ok {
            return (out, Some(seg_start));
        }
        out.push(ScannedSegment {
            entry: ManifestEntry {
                seg_id: header.seg_id,
                kind: header.kind,
                offset: seg_start as u64,
                length: (p - seg_start) as u32,
                record_count: 0,
                min_id: if min_id == u64::MAX { 0 } else { min_id },
                max_id,
                level: header.level,
                supersessions: Vec::new(),
            },
        });
        off = p;
    }
    (out, None)
}

// ---------- Reading ----------

/// Save one skipped block's bytes (header + stored bytes) to
/// `<file>.torn-<ts>-blk<offset>` (LARP-10 save-first, #87).
/// Best-effort: a failed save never fails the read. The name is
/// deterministic per block, so repeated reads reuse the same backup
/// instead of littering.
fn save_torn_block_bytes(path: &Path, offset: u64, bytes: &[u8]) -> Option<PathBuf> {
    let name = format!("{}.torn-{}-blk{}", path.display(), now_unix(), offset);
    let candidate = PathBuf::from(name);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(&candidate) {
        Ok(mut f) => {
            if f.write_all(bytes).is_err() {
                return None;
            }
            let _ = f.sync_data();
            Some(candidate)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Some(candidate),
        Err(_) => None,
    }
}

/// Decode the frames of one decompressed block payload into raw
/// records. None when any frame fails to parse (the caller treats
/// the whole block as torn — the block is the recovery unit).
fn decode_block_frames(
    payload: &[u8],
    tags: &[String],
    block_offset: u64,
    block_len: u32,
) -> Option<Vec<RawV4Record>> {
    let mut off = 0usize;
    let mut out = Vec::new();
    while off < payload.len() {
        let payload_len = get_uvarint(payload, &mut off)? as usize;
        let id = get_uvarint(payload, &mut off)?;
        let flags = *payload.get(off)?;
        off += 1;
        if flags != 0 {
            return None;
        }
        let frame_payload = get_bytes(payload, &mut off, payload_len)?;
        let mut raw = decode_record_v4(frame_payload, id, tags)?;
        raw.block_offset = block_offset;
        raw.block_len = block_len;
        out.push(raw);
    }
    Some(out)
}

/// Read a v4 file's bytes into records. `bytes` is the whole file
/// (the caller read it); `opts` selects cold segments and the
/// summary-only mode (#83/#90).
pub fn read_v4(path: &Path, bytes: &[u8], opts: ReadOptions) -> Result<FileData, String> {
    let slot_size = slot_size_of(bytes);
    // Manifest: the blob at offset 8, or a scan when it is torn.
    let (mut manifest, manifest_torn) =
        match decode_manifest(bytes.get(8..).unwrap_or(&[]), slot_size) {
            Some(m) => (m, false),
            None => (Manifest::default(), true),
        };
    let mut entries: Vec<ManifestEntry> = Vec::new();
    let mut recovered = 0usize;
    let mut torn_off: Option<usize> = None;
    if manifest_torn {
        // No manifest: every segment comes from the scan, and the
        // tag table is rebuilt from block headers' new_tags.
        let (scanned, torn) = scan_segments(bytes, 8 + slot_size);
        recovered = scanned.len();
        torn_off = torn;
        let mut tags: Vec<String> = Vec::new();
        for s in &scanned {
            entries.push(s.entry.clone());
            // Rebuild the tag table from the blocks' new_tags, in
            // file order (see the block header docs).
            let seg_start = s.entry.offset as usize;
            let seg_end = seg_start + s.entry.length as usize;
            let _ = walk_blocks(bytes, seg_start, seg_end, |_, h, _| {
                for t in &h.new_tags {
                    if !tags.contains(t) {
                        tags.push(t.clone());
                    }
                }
                true
            });
        }
        manifest.tags = tags;
    } else {
        entries = manifest.entries.clone();
        let covered = manifest.covered_end() as usize;
        let start = if covered == 0 { 8 + slot_size } else { covered };
        if start < bytes.len() {
            let (scanned, torn) = scan_segments(bytes, start);
            recovered = scanned.len();
            torn_off = torn;
            for s in scanned {
                entries.push(s.entry);
            }
        }
    }
    let good_len = torn_off.unwrap_or(bytes.len());
    let cold_records: usize = entries
        .iter()
        .filter(|e| e.kind == SEGMENT_KIND_COLD)
        .map(|e| e.record_count as usize)
        .sum();
    let dict = load_dict(path);
    let mut decoded_total: u64 = 0;
    let mut bad_segment_header = false;
    let mut skipped_blocks: Vec<SkippedBlock> = Vec::new();
    let mut torn_saved: Vec<PathBuf> = Vec::new();
    let skip_block = |skipped: &mut Vec<SkippedBlock>,
                      saved: &mut Vec<PathBuf>,
                      offset: u64,
                      len: u32,
                      reason: &str| {
        skipped.push(SkippedBlock {
            offset,
            len,
            reason: reason.to_string(),
        });
        let end = (offset as usize + len as usize).min(bytes.len());
        if offset as usize <= bytes.len() {
            if let Some(p) = save_torn_block_bytes(path, offset, &bytes[offset as usize..end]) {
                saved.push(p);
            }
        }
    };
    // Decode every hot/cold segment's blocks into per-block raw
    // record lists; text segments into the id -> full-text map.
    let mut hot_blocks: Vec<Vec<RawV4Record>> = Vec::new();
    let mut cold_blocks: Vec<Vec<RawV4Record>> = Vec::new();
    let mut text_map: HashMap<u64, String> = HashMap::new();
    for entry in &entries {
        let seg_start = entry.offset as usize;
        let seg_end = (seg_start + entry.length as usize).min(bytes.len());
        if seg_start >= bytes.len() || seg_end <= seg_start {
            continue;
        }
        match entry.kind {
            SEGMENT_KIND_HOT | SEGMENT_KIND_COLD => {
                let want = entry.kind == SEGMENT_KIND_HOT
                    || (entry.kind == SEGMENT_KIND_COLD && opts.include_cold);
                if !want {
                    continue;
                }
                // Skip the segment header.
                let Some((_, body)) = decode_segment_header(bytes, seg_start) else {
                    bad_segment_header = true;
                    continue;
                };
                let mut off = body;
                while off < seg_end {
                    let Some((h, payload_off)) = decode_block_header(bytes, off) else {
                        // Unparseable block header mid-segment: the
                        // rest of the segment is unreachable.
                        skip_block(
                            &mut skipped_blocks,
                            &mut torn_saved,
                            off as u64,
                            (seg_end - off) as u32,
                            "unparseable block header",
                        );
                        break;
                    };
                    let block_len = (payload_off + h.stored_len as usize - off) as u32;
                    let block_end = payload_off + h.stored_len as usize;
                    if block_end > seg_end {
                        skip_block(
                            &mut skipped_blocks,
                            &mut torn_saved,
                            off as u64,
                            (seg_end - off) as u32,
                            "block overruns its segment",
                        );
                        break;
                    }
                    let stored = &bytes[payload_off..block_end];
                    let mut bad: Option<&str> = None;
                    if crc32(stored) != h.crc {
                        bad = Some("block CRC mismatch");
                    }
                    let payload = if bad.is_none() {
                        match decompress_block(stored, h.raw_len, h.flags, dict.as_deref()) {
                            Some(p) => {
                                decoded_total = decoded_total.saturating_add(p.len() as u64);
                                if decoded_total > MAX_TOTAL_DECODED_BYTES {
                                    return Err(
                                        "file decompresses to more than 256 MiB in total; refusing to load it"
                                            .to_string(),
                                    );
                                }
                                Some(p)
                            }
                            None => {
                                bad = Some("block decompression failed");
                                None
                            }
                        }
                    } else {
                        None
                    };
                    match payload {
                        Some(p) => {
                            match decode_block_frames(&p, &manifest.tags, off as u64, block_len) {
                                Some(raws) => {
                                    if entry.kind == SEGMENT_KIND_HOT {
                                        hot_blocks.push(raws);
                                    } else {
                                        cold_blocks.push(raws);
                                    }
                                }
                                None => {
                                    skip_block(
                                        &mut skipped_blocks,
                                        &mut torn_saved,
                                        off as u64,
                                        block_len,
                                        "undecodable frame in block",
                                    );
                                }
                            }
                        }
                        None => {
                            skip_block(
                                &mut skipped_blocks,
                                &mut torn_saved,
                                off as u64,
                                block_len,
                                bad.unwrap_or("bad block"),
                            );
                        }
                    }
                    off = block_end;
                }
            }
            SEGMENT_KIND_TEXT => {
                if opts.summaries_only {
                    continue;
                }
                let Some((_, body)) = decode_segment_header(bytes, seg_start) else {
                    bad_segment_header = true;
                    continue;
                };
                let mut off = body;
                while off < seg_end {
                    let Some((h, payload_off)) = decode_block_header(bytes, off) else {
                        skip_block(
                            &mut skipped_blocks,
                            &mut torn_saved,
                            off as u64,
                            (seg_end - off) as u32,
                            "unparseable block header",
                        );
                        break;
                    };
                    let block_len = (payload_off + h.stored_len as usize - off) as u32;
                    let block_end = payload_off + h.stored_len as usize;
                    if block_end > seg_end {
                        skip_block(
                            &mut skipped_blocks,
                            &mut torn_saved,
                            off as u64,
                            (seg_end - off) as u32,
                            "block overruns its segment",
                        );
                        break;
                    }
                    let stored = &bytes[payload_off..block_end];
                    if crc32(stored) != h.crc {
                        skip_block(
                            &mut skipped_blocks,
                            &mut torn_saved,
                            off as u64,
                            block_len,
                            "block CRC mismatch",
                        );
                        off = block_end;
                        continue;
                    }
                    match decompress_block(stored, h.raw_len, h.flags, dict.as_deref()) {
                        Some(p) => {
                            decoded_total = decoded_total.saturating_add(p.len() as u64);
                            if decoded_total > MAX_TOTAL_DECODED_BYTES {
                                return Err(
                                    "file decompresses to more than 256 MiB in total; refusing to load it"
                                        .to_string(),
                                );
                            }
                            match decode_text_entries(&p) {
                                Some(entries) => {
                                    for (id, text) in entries {
                                        text_map.insert(id, text);
                                    }
                                }
                                None => {
                                    skip_block(
                                        &mut skipped_blocks,
                                        &mut torn_saved,
                                        off as u64,
                                        block_len,
                                        "undecodable full-text entries",
                                    );
                                }
                            }
                        }
                        None => {
                            skip_block(
                                &mut skipped_blocks,
                                &mut torn_saved,
                                off as u64,
                                block_len,
                                "block decompression failed",
                            );
                        }
                    }
                    off = block_end;
                }
            }
            SEGMENT_KIND_EMBEDDING => {
                // Vectors are read by `read_vectors`, never here.
            }
            _ => {}
        }
    }
    // Resolve deltas (#37) to a fixpoint over all decoded records:
    // a delta's base may itself be a delta (a chain of corrections).
    // Unresolved deltas (base missing — its block was skipped) fail
    // their whole block.
    let mut all_raws: Vec<&mut RawV4Record> = hot_blocks
        .iter_mut()
        .chain(cold_blocks.iter_mut())
        .flatten()
        .collect();
    let mut resolved: HashMap<u64, String> = HashMap::new();
    for r in all_raws.iter() {
        if r.delta.is_none() {
            resolved.insert(r.record.id, r.record.text.clone());
        }
    }
    let mut failed_blocks: HashSet<(u64, u32)> = HashSet::new();
    let delta_count = all_raws.iter().filter(|r| r.delta.is_some()).count();
    for _ in 0..=delta_count {
        let mut progress = false;
        for r in all_raws.iter_mut() {
            if r.delta.is_none() || resolved.contains_key(&r.record.id) {
                continue;
            }
            let base_id = r.record.supersedes;
            if let Some(base_text) = resolved.get(&base_id) {
                let (prefix, suffix, middle) = r.delta.as_ref().unwrap();
                let prefix = *prefix as usize;
                let suffix = *suffix as usize;
                if prefix > base_text.len() || suffix > base_text.len() - prefix {
                    failed_blocks.insert((r.block_offset, r.block_len));
                    continue;
                }
                let mut text = String::with_capacity(prefix + middle.len() + suffix);
                text.push_str(&base_text[..prefix]);
                text.push_str(&String::from_utf8_lossy(middle));
                text.push_str(&base_text[base_text.len() - suffix..]);
                r.record.text = text.clone();
                resolved.insert(r.record.id, text);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    for r in all_raws.iter() {
        if r.delta.is_some() && !resolved.contains_key(&r.record.id) {
            failed_blocks.insert((r.block_offset, r.block_len));
        }
    }
    // Drop failed blocks (and record them as skipped).
    let drop_block = |blocks: &mut Vec<Vec<RawV4Record>>,
                      skipped: &mut Vec<SkippedBlock>,
                      saved: &mut Vec<PathBuf>| {
        let mut kept: Vec<Vec<RawV4Record>> = Vec::new();
        for b in blocks.drain(..) {
            if b.is_empty() {
                continue;
            }
            let key = (b[0].block_offset, b[0].block_len);
            if failed_blocks.contains(&key) {
                let already = skipped.iter().any(|s| s.offset == key.0 && s.len == key.1);
                if !already {
                    skip_block(
                        skipped,
                        saved,
                        key.0,
                        key.1,
                        "delta base missing (its block was skipped)",
                    );
                }
            } else {
                kept.push(b);
            }
        }
        *blocks = kept;
    };
    drop_block(&mut hot_blocks, &mut skipped_blocks, &mut torn_saved);
    drop_block(&mut cold_blocks, &mut skipped_blocks, &mut torn_saved);
    // Resolve the summary split (#83): full mode joins the cold
    // text back in; summary mode keeps the inline summary and marks
    // the record (writers refuse such records).
    let finish_blocks = |blocks: Vec<Vec<RawV4Record>>,
                         skipped: &mut Vec<SkippedBlock>,
                         saved: &mut Vec<PathBuf>|
     -> Vec<Record> {
        let mut out: Vec<Record> = Vec::new();
        for b in blocks {
            if b.is_empty() {
                continue;
            }
            let (off, len) = (b[0].block_offset, b[0].block_len);
            let mut recs: Vec<Record> = Vec::new();
            let mut failed = false;
            for mut raw in b {
                if raw.split && !opts.summaries_only {
                    match text_map.get(&raw.record.id) {
                        Some(full) => {
                            raw.record.text = full.clone();
                            raw.record.cold_text = false;
                        }
                        None => {
                            failed = true;
                            break;
                        }
                    }
                }
                recs.push(raw.record);
            }
            if failed {
                skip_block(
                    skipped,
                    saved,
                    off,
                    len,
                    "full text missing from cold-text segment",
                );
            } else {
                out.extend(recs);
            }
        }
        out
    };
    let mut records = finish_blocks(hot_blocks, &mut skipped_blocks, &mut torn_saved);
    let mut cold = finish_blocks(cold_blocks, &mut skipped_blocks, &mut torn_saved);
    records.sort_by_key(|r| r.id);
    cold.sort_by_key(|r| r.id);
    let torn =
        manifest_torn || torn_off.is_some() || bad_segment_header || !skipped_blocks.is_empty();
    Ok(FileData {
        version: 4,
        records,
        torn,
        good_len,
        cold,
        skipped_blocks,
        cold_records,
        recovered_segments: recovered,
        manifest_torn,
        torn_saved,
        segments: entries.len(),
    })
}

// ---------- Appending ----------

/// Decode one segment's blocks best-effort (bad blocks contribute
/// nothing). Used for adopted segments (supersession recovery) and
/// selective reads.
fn decode_segment_raws(
    bytes: &[u8],
    entry: &ManifestEntry,
    tags: &[String],
    dict: Option<&[u8]>,
) -> Vec<RawV4Record> {
    let seg_start = entry.offset as usize;
    let seg_end = (seg_start + entry.length as usize).min(bytes.len());
    let Some((_, mut off)) = decode_segment_header(bytes, seg_start) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    while off < seg_end {
        let Some((h, payload_off)) = decode_block_header(bytes, off) else {
            break;
        };
        let block_end = payload_off + h.stored_len as usize;
        if block_end > seg_end {
            break;
        }
        let block_len = (block_end - off) as u32;
        let stored = &bytes[payload_off..block_end];
        if crc32(stored) == h.crc {
            if let Some(p) = decompress_block(stored, h.raw_len, h.flags, dict) {
                if let Some(mut raws) = decode_block_frames(&p, tags, off as u64, block_len) {
                    out.append(&mut raws);
                }
            }
        }
        off = block_end;
    }
    out
}

/// Find one record's raw form in the in-memory file bytes,
/// decompressing only the block that holds it (#88). Returns None
/// when the id is not in any segment.
fn find_raw_record(
    bytes: &[u8],
    entries: &[ManifestEntry],
    tags: &[String],
    dict: Option<&[u8]>,
    id: u64,
) -> Option<RawV4Record> {
    for entry in entries {
        if entry.kind != SEGMENT_KIND_HOT && entry.kind != SEGMENT_KIND_COLD {
            continue;
        }
        if id < entry.min_id || id > entry.max_id {
            continue;
        }
        let seg_start = entry.offset as usize;
        let seg_end = (seg_start + entry.length as usize).min(bytes.len());
        let Some((_, mut off)) = decode_segment_header(bytes, seg_start) else {
            continue;
        };
        while off < seg_end {
            let Some((h, payload_off)) = decode_block_header(bytes, off) else {
                break;
            };
            let block_end = payload_off + h.stored_len as usize;
            if block_end > seg_end {
                break;
            }
            if id >= h.min_id && id <= h.max_id {
                let stored = &bytes[payload_off..block_end];
                if crc32(stored) != h.crc {
                    return None;
                }
                let p = decompress_block(stored, h.raw_len, h.flags, dict)?;
                let raws = decode_block_frames(&p, tags, off as u64, (block_end - off) as u32)?;
                return raws.into_iter().find(|r| r.record.id == id);
            }
            off = block_end;
        }
    }
    None
}

/// Verify every block's CRC in `bytes` (no decompression) and
/// return the (offset, len) of the bad ones. The append path runs
/// this on every append — the same O(file) cost as the v3 header
/// scan it replaces.
fn bad_blocks_in(bytes: &[u8], entries: &[ManifestEntry]) -> Vec<(u64, u32)> {
    let mut bad = Vec::new();
    for entry in entries {
        let seg_start = entry.offset as usize;
        let seg_end = (seg_start + entry.length as usize).min(bytes.len());
        let Some((_, mut off)) = decode_segment_header(bytes, seg_start) else {
            continue;
        };
        while off < seg_end {
            let Some((h, payload_off)) = decode_block_header(bytes, off) else {
                break;
            };
            let block_end = payload_off + h.stored_len as usize;
            if block_end > seg_end {
                break;
            }
            if crc32(&bytes[payload_off..block_end]) != h.crc {
                bad.push((off as u64, (block_end - off) as u32));
            }
            off = block_end;
        }
    }
    bad
}

/// Append one record to a v4 file, assigning the next id. The
/// caller (lib.rs `append_inner`) holds the advisory lock.
/// Purely append-only in the common case: a new block at EOF, then
/// a manifest rewrite. Falls back to a whole-file rewrite when a
/// repair is needed (bad blocks), the manifest slot is full, or the
/// file is not yet a v4 file.
pub fn append_v4(path: &Path, mut record: Record) -> Result<u64, String> {
    let mut bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e.to_string()),
    };
    // Empty / missing file: build it from scratch with this record.
    if bytes.is_empty() {
        record.id = 1;
        let dict = load_dict(path);
        let out = build_file_bytes(&[record], &[], None, 0, dict.as_deref())?;
        crate::write_bytes_atomic(path, &out)?;
        return Ok(1);
    }
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Err("not a .larp file (bad magic)".to_string());
    }
    let mut repaired = false;
    loop {
        // Parse the manifest (or scan when torn) and adopt orphan
        // segments past the manifest's coverage.
        let slot_size = slot_size_of(&bytes);
        let (mut manifest, mut entries, _manifest_torn, torn_off) = parse_manifest_or_scan(&bytes);
        // A torn tail past the last good segment: save it, truncate.
        if let Some(off) = torn_off {
            if off < bytes.len() {
                crate::save_removed_tail(path, &bytes[off..])?;
                let f = OpenOptions::new()
                    .write(true)
                    .open(path)
                    .map_err(|e| e.to_string())?;
                f.set_len(off as u64).map_err(|e| e.to_string())?;
                f.sync_data().map_err(|e| e.to_string())?;
                bytes.truncate(off);
            }
        }
        // Bad blocks: repair by rewriting the file without them
        // (a full read saves their bytes first), then retry once.
        let bad = bad_blocks_in(&bytes, &entries);
        if !bad.is_empty() {
            if repaired {
                return Err("bad blocks remain after repair; refusing to append".to_string());
            }
            repaired = true;
            let data = read_v4(path, &bytes, ReadOptions::default())?;
            let vectors = read_vectors(path).ok().flatten();
            let dict = load_dict(path);
            let out = build_file_bytes(
                &data.records,
                &data.cold,
                vectors.as_ref(),
                0,
                dict.as_deref(),
            )?;
            crate::write_bytes_atomic(path, &out)?;
            bytes = out;
            continue;
        }
        // Adopted segments (written but not in the manifest): decode
        // them to recover record counts, supersessions and tags, so
        // the manifest rewrite below covers them exactly.
        let dict = load_dict(path);
        manifest = enrich_adopted(&bytes, manifest, entries.clone(), dict.as_deref());
        entries = manifest.entries.clone();
        // Next id and the record's new tags (tags it introduces to
        // the file table, in order). The id space is checked: an
        // id of u64::MAX is an error, never a wrap.
        let next_id = crate::next_record_id(entries.iter().map(|e| e.max_id).max().unwrap_or(0))?;
        record.id = next_id;
        let mut new_tags: Vec<String> = Vec::new();
        for t in &record.tags {
            if !manifest.tags.contains(t) && !new_tags.contains(t) {
                new_tags.push(t.clone());
            }
        }
        // Delta base, fetched with one selective block read (#37).
        // A split base (full text in the cold-text segment) or a
        // base that is itself a delta cannot be diffed against
        // from the selective read — fall back to a full read for
        // those, and decline the delta when the base would split
        // (a summary-mode read could not reconstruct it).
        let base_for_delta: Option<String> =
            if record.rtype == RecordType::Correction && record.supersedes != 0 {
                let selective = find_raw_record(
                    &bytes,
                    &entries,
                    &manifest.tags,
                    dict.as_deref(),
                    record.supersedes,
                )
                .and_then(|raw| {
                    if raw.split || raw.delta.is_some() {
                        None
                    } else {
                        Some(raw.record)
                    }
                });
                match selective {
                    Some(base) => Some(base.text),
                    None => {
                        let data = read_v4(path, &bytes, ReadOptions::default())?;
                        data.records
                            .iter()
                            .chain(data.cold.iter())
                            .find(|r| r.id == record.supersedes)
                            .and_then(|base| {
                                if would_split(base) {
                                    None
                                } else {
                                    Some(base.text.clone())
                                }
                            })
                    }
                }
            } else {
                None
            };
        let base_text = base_for_delta.as_deref();
        // Encode the frame. The tag table for the bitmap is the
        // manifest table plus this record's new tags.
        let mut full_tags = manifest.tags.clone();
        full_tags.extend(new_tags.iter().cloned());
        let enc = encode_record_v4(&record, &full_tags, base_text)?;
        let block = encode_block(
            &enc.frame,
            record.id,
            record.id,
            BLOCK_LEVEL_HOT,
            dict.as_deref(),
            &new_tags,
        )?;
        // Target segment: the last segment overall, when it is hot
        // and has room; otherwise a new hot segment at EOF.
        let file_len = bytes.len() as u64;
        let last = entries.last().cloned();
        let append_to_existing = match &last {
            Some(e) => {
                e.kind == SEGMENT_KIND_HOT
                    && e.offset + e.length as u64 == file_len
                    && e.record_count < SEGMENT_MAX_RECORDS
                    && e.length < SEGMENT_MAX_BYTES
            }
            None => false,
        };
        let mut seg_bytes: Vec<u8> = Vec::new();
        let target_seg_id: u64;
        if append_to_existing {
            target_seg_id = last.as_ref().unwrap().seg_id;
        } else {
            target_seg_id = entries.iter().map(|e| e.seg_id).max().unwrap_or(0) + 1;
            seg_bytes =
                encode_segment_header(target_seg_id, SEGMENT_KIND_HOT, BLOCK_LEVEL_HOT as u8, &[]);
        }
        // The record's full text, when it split off (#83): it goes
        // into a full-text segment — the last one when it is at EOF
        // with room, else a new text segment after the hot block.
        // (Without this, a split record's full text would be lost:
        // the frame carries only the summary.)
        //
        // Ordering matters: a grown text segment sits at the old EOF,
        // so its block must be written BEFORE the hot bytes — the hot
        // block would otherwise land between the text segment's old
        // end and the new text block, breaking contiguity. A new text
        // segment goes after the hot bytes.
        let mut text_block: Vec<u8> = Vec::new();
        let mut grow_text_seg: Option<u64> = None;
        let mut new_text_seg: Option<u64> = None;
        let mut new_text_header: Vec<u8> = Vec::new();
        if let Some((tid, text)) = &enc.text_entry {
            let entry_bytes = encode_text_entry(*tid, text);
            text_block = encode_block(
                &entry_bytes,
                *tid,
                *tid,
                BLOCK_LEVEL_HOT,
                dict.as_deref(),
                &[],
            )?;
            let can_grow_text = match &last {
                Some(e) => {
                    e.kind == SEGMENT_KIND_TEXT
                        && e.offset + e.length as u64 == file_len
                        && e.record_count < SEGMENT_MAX_RECORDS
                        && e.length < SEGMENT_MAX_BYTES
                }
                None => false,
            };
            if can_grow_text {
                grow_text_seg = Some(last.as_ref().unwrap().seg_id);
            } else {
                // New text segment id: after the hot segment id when
                // the hot append creates a new segment, else after
                // the last segment id.
                let base = if append_to_existing {
                    entries.iter().map(|e| e.seg_id).max().unwrap_or(0)
                } else {
                    target_seg_id
                };
                new_text_seg = Some(base + 1);
                new_text_header = encode_segment_header(
                    new_text_seg.unwrap(),
                    SEGMENT_KIND_TEXT,
                    BLOCK_LEVEL_HOT as u8,
                    &[],
                );
            }
        }
        // Write the new bytes at EOF, fsync, then the manifest.
        let mut f = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        if grow_text_seg.is_some() {
            f.write_all(&text_block).map_err(|e| e.to_string())?;
        }
        f.write_all(&seg_bytes).map_err(|e| e.to_string())?;
        f.write_all(&block).map_err(|e| e.to_string())?;
        if new_text_seg.is_some() {
            f.write_all(&new_text_header).map_err(|e| e.to_string())?;
            f.write_all(&text_block).map_err(|e| e.to_string())?;
        }
        f.sync_data().map_err(|e| e.to_string())?;
        drop(f);
        // Manifest update: generation + 1, tag table, target entries.
        manifest.generation += 1;
        manifest.tags = full_tags;
        // Bytes written before the hot segment (a grown text block).
        let pre_hot = if grow_text_seg.is_some() {
            text_block.len() as u64
        } else {
            0
        };
        if let Some(text_seg) = grow_text_seg {
            for e in manifest.entries.iter_mut() {
                if e.seg_id == text_seg {
                    e.length += text_block.len() as u32;
                    e.record_count += 1;
                    e.max_id = e.max_id.max(record.id);
                }
            }
        }
        if let Some(text_seg) = new_text_seg {
            let text_off = file_len + pre_hot + seg_bytes.len() as u64 + block.len() as u64;
            manifest.entries.push(ManifestEntry {
                seg_id: text_seg,
                kind: SEGMENT_KIND_TEXT,
                offset: text_off,
                length: (new_text_header.len() + text_block.len()) as u32,
                record_count: 1,
                min_id: record.id,
                max_id: record.id,
                level: BLOCK_LEVEL_HOT as u8,
                supersessions: Vec::new(),
            });
        }
        // Hot segment: grow the target entry, or add the new one.
        if append_to_existing {
            for e in manifest.entries.iter_mut() {
                if e.seg_id == target_seg_id {
                    e.length += block.len() as u32;
                    e.record_count += 1;
                    e.max_id = e.max_id.max(record.id);
                    if record.rtype == RecordType::Correction && record.supersedes != 0 {
                        e.supersessions.push(Supersession {
                            target: record.supersedes,
                            killer: record.id,
                            killer_ts: record.timestamp,
                            killer_ttl: record.ttl_secs,
                        });
                    }
                }
            }
        } else {
            manifest.entries.push(ManifestEntry {
                seg_id: target_seg_id,
                kind: SEGMENT_KIND_HOT,
                offset: file_len + pre_hot,
                length: (seg_bytes.len() + block.len()) as u32,
                record_count: 1,
                min_id: record.id,
                max_id: record.id,
                level: BLOCK_LEVEL_HOT as u8,
                supersessions: if record.rtype == RecordType::Correction && record.supersedes != 0 {
                    vec![Supersession {
                        target: record.supersedes,
                        killer: record.id,
                        killer_ts: record.timestamp,
                        killer_ttl: record.ttl_secs,
                    }]
                } else {
                    Vec::new()
                },
            });
        }
        let blob = encode_manifest(&manifest);
        if blob.len() > slot_size {
            // Manifest slot full: grow by rewriting the whole file
            // with a doubled slot. The bytes on disk already hold
            // the new record (written above); re-read from disk.
            let disk = std::fs::read(path).map_err(|e| e.to_string())?;
            let data = read_v4(path, &disk, ReadOptions::default())?;
            let vectors = read_vectors(path).ok().flatten();
            let dict = load_dict(path);
            let out = build_file_bytes(
                &data.records,
                &data.cold,
                vectors.as_ref(),
                slot_size * 2,
                dict.as_deref(),
            )?;
            crate::write_bytes_atomic(path, &out)?;
            return Ok(record.id);
        }
        let mut mf = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        use std::io::{Seek, SeekFrom};
        mf.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
        mf.write_all(&blob).map_err(|e| e.to_string())?;
        mf.sync_data().map_err(|e| e.to_string())?;
        return Ok(record.id);
    }
}

/// Read the `.vec` sidecar next to `path` for folding into a v4
/// file on migration (#84). The stale `.vec` is left on disk,
/// ignored afterwards — never deleted silently. Returns None when
/// there is no sidecar or it does not parse.
pub fn fold_sidecar(path: &Path) -> Option<Sidecar> {
    let vec_path = crate::sidecar::sidecar_path(path);
    let mut sc = crate::sidecar::read_sidecar(&vec_path).ok().flatten()?;
    // Source-stat fields are ignored for in-file vectors; keep the
    // count (used for the freshness check against record count).
    sc.header.source_mtime_ns = 0;
    sc.header.source_len = 0;
    Some(sc)
}

// ---------- Manifest parsing (shared by append / index / reads) ----------

/// Parse a v4 file's bytes into its manifest and full segment list.
/// Returns (manifest, all entries in file order, manifest torn?,
/// torn-tail offset). Adopted segments (past the manifest's
/// coverage) come with record_count 0 and no supersessions — call
/// [`enrich_adopted`] to fill those in by decoding them.
fn parse_manifest_or_scan(bytes: &[u8]) -> (Manifest, Vec<ManifestEntry>, bool, Option<usize>) {
    let slot_size = slot_size_of(bytes);
    let (mut manifest, manifest_torn) =
        match decode_manifest(bytes.get(8..).unwrap_or(&[]), slot_size) {
            Some(m) => (m, false),
            None => (Manifest::default(), true),
        };
    let mut entries: Vec<ManifestEntry> = Vec::new();
    let mut torn_off: Option<usize> = None;
    if manifest_torn {
        let (scanned, torn) = scan_segments(bytes, 8 + slot_size);
        torn_off = torn;
        let mut tags: Vec<String> = Vec::new();
        for s in &scanned {
            entries.push(s.entry.clone());
            let seg_start = s.entry.offset as usize;
            let seg_end = seg_start + s.entry.length as usize;
            let _ = walk_blocks(bytes, seg_start, seg_end, |_, h, _| {
                for t in &h.new_tags {
                    if !tags.contains(t) {
                        tags.push(t.clone());
                    }
                }
                true
            });
        }
        manifest.tags = tags;
        manifest.entries = entries.clone();
    } else {
        entries = manifest.entries.clone();
        let covered = manifest.covered_end() as usize;
        let start = if covered == 0 { 8 + slot_size } else { covered };
        if start < bytes.len() {
            let (scanned, torn) = scan_segments(bytes, start);
            torn_off = torn;
            for s in scanned {
                entries.push(s.entry);
            }
        }
    }
    (manifest, entries, manifest_torn, torn_off)
}

/// Fill in adopted segments (entries past the manifest's own list):
/// decode them to recover record counts, supersessions and tags, so
/// the next manifest rewrite covers them exactly. `entries` is the
/// full list from [`parse_manifest_or_scan`]; returns the manifest
/// with the adopted entries merged in.
fn enrich_adopted(
    bytes: &[u8],
    mut manifest: Manifest,
    mut entries: Vec<ManifestEntry>,
    dict: Option<&[u8]>,
) -> Manifest {
    let manifest_len = manifest.entries.len();
    if entries.len() <= manifest_len {
        return manifest;
    }
    let mut adopted_tags: Vec<String> = Vec::new();
    for entry in entries.iter_mut().skip(manifest_len) {
        let raws = decode_segment_raws(bytes, entry, &manifest.tags, dict);
        entry.record_count = raws.len() as u32;
        let seg_start = entry.offset as usize;
        let seg_end = seg_start + entry.length as usize;
        let _ = walk_blocks(bytes, seg_start, seg_end, |_, h, _| {
            for t in &h.new_tags {
                if !manifest.tags.contains(t) && !adopted_tags.contains(t) {
                    adopted_tags.push(t.clone());
                }
            }
            true
        });
        entry.supersessions = raws
            .iter()
            .filter(|r| r.record.rtype == RecordType::Correction && r.record.supersedes != 0)
            .map(|r| Supersession {
                target: r.record.supersedes,
                killer: r.record.id,
                killer_ts: r.record.timestamp,
                killer_ttl: r.record.ttl_secs,
            })
            .collect();
    }
    manifest.tags.extend(adopted_tags);
    manifest.entries = entries;
    manifest
}

// ---------- Selective reads (#88) ----------

/// Positioned read: `read_at` on Unix, `seek_read` on Windows (same
/// signature, same semantics). v4 selective reads need it on every
/// platform — the Unix-only `FileExt::read_at` did not compile on
/// Windows at all.
#[cfg(unix)]
fn positioned_read(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn positioned_read(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(not(any(unix, windows)))]
fn positioned_read(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    // Best-effort fallback: seek + read on a cloned handle.
    use std::io::Read;
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read(buf)
}

/// Read `len` bytes at `offset` from `file`, counting them in
/// `counter`. A short read is an error (the file changed under us).
fn read_at_counted(
    file: &File,
    counter: &mut u64,
    buf: &mut [u8],
    offset: u64,
) -> Result<(), String> {
    let mut read = 0usize;
    while read < buf.len() {
        match positioned_read(file, &mut buf[read..], offset + read as u64) {
            Ok(0) => return Err("unexpected end of file".to_string()),
            Ok(n) => {
                read += n;
                *counter += n as u64;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}

/// Read one block header at `offset` via positioned reads (the
/// header is variable-length, so read a chunk and grow it until the
/// parse succeeds or the chunk cap is hit).
fn read_block_header_at(
    file: &File,
    counter: &mut u64,
    offset: u64,
    end: u64,
) -> Result<(BlockHeader, usize), String> {
    // The last block in a file can be shorter than the first read
    // size: never read past the segment end (a short read there is
    // EOF, not a bigger header). Start small: a block header is
    // ~20 bytes with no new tags, and a selective read walks every
    // block header in the segment before the one it wants — starting
    // at 128 bytes would read most of a segment full of small
    // blocks. Grow only when the header does not parse.
    let available = end.saturating_sub(offset) as usize;
    if available == 0 {
        return Err("block header past the end of its segment".to_string());
    }
    let mut size = 32usize.min(available);
    loop {
        let mut buf = vec![0u8; size];
        read_at_counted(file, counter, &mut buf, offset)?;
        match decode_block_header(&buf, 0) {
            Some((h, payload_off)) => return Ok((h, payload_off)),
            None => {
                if size >= available {
                    return Err("block header does not parse".to_string());
                }
                size = (size * 2).min(available);
            }
        }
    }
}

/// Positioned-read context for one selective lookup (#88): the
/// open file, the byte counter, the manifest (with its tag table),
/// and the optional dictionary. Bundled so the recursive record
/// read does not need eight parameters (clippy::too_many_arguments).
struct SelectiveReader<'a> {
    file: &'a File,
    counter: &'a mut u64,
    manifest: &'a Manifest,
    tags: &'a [String],
    dict: Option<&'a [u8]>,
}

impl<'a> SelectiveReader<'a> {
    /// Find and decode one record by id with positioned reads only:
    /// manifest + block headers + the one block that holds it.
    /// Returns the record (full text joined back in when split).
    /// `depth` caps delta-chain recursion.
    fn read_record(
        &mut self,
        id: u64,
        depth: usize,
        visited: &mut HashSet<u64>,
    ) -> Result<Option<Record>, String> {
        if depth > 64 || !visited.insert(id) {
            return Err("delta chain too deep or cyclic".to_string());
        }
        for entry in &self.manifest.entries {
            if entry.kind != SEGMENT_KIND_HOT && entry.kind != SEGMENT_KIND_COLD {
                continue;
            }
            if id < entry.min_id || id > entry.max_id {
                continue;
            }
            let seg_start = entry.offset;
            let seg_end = seg_start + entry.length as u64;
            // Segment header (fixed small read; its length is variable
            // because of the meta, so read generously and parse). Capped
            // at the segment length: a segment near EOF can be shorter
            // than the read size.
            let seg_len = (seg_end - seg_start) as usize;
            let mut seg_buf = vec![0u8; seg_len.min(512)];
            read_at_counted(self.file, self.counter, &mut seg_buf, seg_start)?;
            let Some((_, body)) = decode_segment_header(&seg_buf, 0) else {
                return Err("segment header does not parse".to_string());
            };
            let mut off = seg_start + body as u64;
            while off < seg_end {
                let (h, payload_off) = read_block_header_at(self.file, self.counter, off, seg_end)?;
                let block_end = off + payload_off as u64 + h.stored_len as u64;
                if block_end > seg_end {
                    return Err("block overruns its segment".to_string());
                }
                if id >= h.min_id && id <= h.max_id {
                    let mut stored = vec![0u8; h.stored_len as usize];
                    read_at_counted(
                        self.file,
                        self.counter,
                        &mut stored,
                        off + payload_off as u64,
                    )?;
                    if crc32(&stored) != h.crc {
                        return Ok(None);
                    }
                    let payload = decompress_block(&stored, h.raw_len, h.flags, self.dict)
                        .ok_or_else(|| "block decompression failed".to_string())?;
                    let raws =
                        decode_block_frames(&payload, self.tags, off, (block_end - off) as u32)
                            .ok_or_else(|| "undecodable frame in block".to_string())?;
                    let Some(raw) = raws.into_iter().find(|r| r.record.id == id) else {
                        return Ok(None);
                    };
                    let mut record = raw.record;
                    if let Some((prefix, suffix, middle)) = raw.delta {
                        let base = self
                            .read_record(record.supersedes, depth + 1, visited)?
                            .ok_or_else(|| "delta base not found".to_string())?;
                        let prefix = prefix as usize;
                        let suffix = suffix as usize;
                        let base_text = base.text;
                        if prefix > base_text.len() || suffix > base_text.len() - prefix {
                            return Err("delta out of range for its base".to_string());
                        }
                        let mut text = String::with_capacity(prefix + middle.len() + suffix);
                        text.push_str(&base_text[..prefix]);
                        text.push_str(&String::from_utf8_lossy(&middle));
                        text.push_str(&base_text[base_text.len() - suffix..]);
                        record.text = text;
                        record.is_delta = true;
                    }
                    if raw.split {
                        // Full text lives in a full-text segment: find
                        // the block holding this id there, same way.
                        let full = self
                            .read_text(id)?
                            .ok_or_else(|| "full text not found".to_string())?;
                        record.text = full;
                        record.cold_text = false;
                    }
                    return Ok(Some(record));
                }
                off = block_end;
            }
        }
        Ok(None)
    }

    /// Read one full text from the full-text segments by id
    /// (positioned reads only). Ok(None) when no full-text segment
    /// holds the id.
    fn read_text(&mut self, id: u64) -> Result<Option<String>, String> {
        for entry in &self.manifest.entries {
            if entry.kind != SEGMENT_KIND_TEXT {
                continue;
            }
            if id < entry.min_id || id > entry.max_id {
                continue;
            }
            let seg_start = entry.offset;
            let seg_end = seg_start + entry.length as u64;
            let seg_len = (seg_end - seg_start) as usize;
            let mut seg_buf = vec![0u8; seg_len.min(512)];
            read_at_counted(self.file, self.counter, &mut seg_buf, seg_start)?;
            let Some((_, body)) = decode_segment_header(&seg_buf, 0) else {
                return Err("segment header does not parse".to_string());
            };
            let mut off = seg_start + body as u64;
            while off < seg_end {
                let (h, payload_off) = read_block_header_at(self.file, self.counter, off, seg_end)?;
                let block_end = off + payload_off as u64 + h.stored_len as u64;
                if block_end > seg_end {
                    return Err("block overruns its segment".to_string());
                }
                if id >= h.min_id && id <= h.max_id {
                    let mut stored = vec![0u8; h.stored_len as usize];
                    read_at_counted(
                        self.file,
                        self.counter,
                        &mut stored,
                        off + payload_off as u64,
                    )?;
                    if crc32(&stored) != h.crc {
                        return Ok(None);
                    }
                    let payload = decompress_block(&stored, h.raw_len, h.flags, self.dict)
                        .ok_or_else(|| "block decompression failed".to_string())?;
                    let entries = decode_text_entries(&payload)
                        .ok_or_else(|| "undecodable full-text entries".to_string())?;
                    return Ok(entries
                        .into_iter()
                        .find(|(eid, _)| *eid == id)
                        .map(|(_, t)| t));
                }
                off = block_end;
            }
        }
        Ok(None)
    }
}

/// Liveness of one record from the manifest's supersession lists
/// alone (#88): the same parity fixpoint `live_records` computes,
/// restricted to the record's killer chain. `record` supplies the
/// target's own timestamp/ttl; killer timestamps/ttls come from
/// the supersession entries. Returns None when the chain cannot be
/// decided from the manifest (torn manifest — supersessions empty).
fn record_is_live_manifest(
    manifest: &Manifest,
    id: u64,
    record: &Record,
    now: i64,
) -> Option<bool> {
    // killer map: target -> (killer, killer_ts, killer_ttl).
    let mut killers: HashMap<u64, Vec<(u64, i64, i64)>> = HashMap::new();
    for e in &manifest.entries {
        for s in &e.supersessions {
            killers
                .entry(s.target)
                .or_default()
                .push((s.killer, s.killer_ts, s.killer_ttl));
        }
    }
    if killers.is_empty() {
        return None;
    }
    // Reachable set: the record, its killers, their killers, ...
    let mut set: HashSet<u64> = HashSet::new();
    let mut stack = vec![id];
    let mut own: HashMap<u64, (i64, i64)> = HashMap::new();
    own.insert(id, (record.timestamp, record.ttl_secs));
    while let Some(cur) = stack.pop() {
        if !set.insert(cur) {
            continue;
        }
        if let Some(ks) = killers.get(&cur) {
            for (k, ts, ttl) in ks {
                own.entry(*k).or_insert((*ts, *ttl));
                stack.push(*k);
            }
        }
    }
    let expired = |rid: u64| -> bool {
        let (ts, ttl) = own.get(&rid).copied().unwrap_or((0, 0));
        ttl > 0 && now > ts.saturating_add(ttl)
    };
    // Fixpoint from "all unexpired live", like `live_records`.
    let mut live: HashSet<u64> = set.iter().copied().filter(|r| !expired(*r)).collect();
    for _ in 0..=set.len() {
        let next: HashSet<u64> = set
            .iter()
            .copied()
            .filter(|r| {
                !expired(*r)
                    && killers
                        .get(r)
                        .map(|ks| ks.iter().all(|(k, _, _)| !live.contains(k)))
                        .unwrap_or(true)
            })
            .collect();
        if next == live {
            break;
        }
        live = next;
    }
    Some(live.contains(&id))
}

/// Read one record by id with positioned reads only (#88). Returns
/// the record (full text) and the bytes read. Ok(None) when the id
/// is not in the file. Err on a torn manifest or an undecodable
/// block (the caller falls back to a full read).
pub fn read_record_by_id_counted(path: &Path, id: u64) -> Result<(Option<Record>, u64), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut counter = 0u64;
    let mut header = [0u8; 8];
    read_at_counted(&file, &mut counter, &mut header, 0)?;
    if &header[0..4] != MAGIC || u16::from_le_bytes(header[4..6].try_into().unwrap()) != 4 {
        return Err("not a v4 file".to_string());
    }
    let slot_size = slot_size_of(&header);
    let mut slot = vec![0u8; slot_size];
    read_at_counted(&file, &mut counter, &mut slot, 8)?;
    let manifest = decode_manifest(&slot, slot_size)
        .ok_or_else(|| "manifest torn — use a full read".to_string())?;
    let dict = load_dict(path);
    let mut visited = HashSet::new();
    let record = {
        let mut reader = SelectiveReader {
            file: &file,
            counter: &mut counter,
            manifest: &manifest,
            tags: &manifest.tags,
            dict: dict.as_deref(),
        };
        reader.read_record(id, 0, &mut visited)?
    };
    Ok((record, counter))
}

/// As [`read_record_by_id_counted`], without the byte count.
pub fn read_record_by_id(path: &Path, id: u64) -> Result<Option<Record>, String> {
    Ok(read_record_by_id_counted(path, id)?.0)
}

/// Read one record by id with positioned reads, plus its liveness
/// (#88): the `get` path. Returns None when the id is not in the
/// file; Err on a torn manifest or an undecodable block (the caller
/// falls back to a full read, which is always correct).
pub fn get_record_v4_counted(
    path: &Path,
    id: u64,
    now: i64,
) -> Result<(Option<(Record, bool)>, u64), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut counter = 0u64;
    let mut header = [0u8; 8];
    read_at_counted(&file, &mut counter, &mut header, 0)?;
    if &header[0..4] != MAGIC || u16::from_le_bytes(header[4..6].try_into().unwrap()) != 4 {
        return Err("not a v4 file".to_string());
    }
    let slot_size = slot_size_of(&header);
    let mut slot = vec![0u8; slot_size];
    read_at_counted(&file, &mut counter, &mut slot, 8)?;
    let manifest = decode_manifest(&slot, slot_size)
        .ok_or_else(|| "manifest torn — use a full read".to_string())?;
    let dict = load_dict(path);
    let mut visited = HashSet::new();
    let record = {
        let mut reader = SelectiveReader {
            file: &file,
            counter: &mut counter,
            manifest: &manifest,
            tags: &manifest.tags,
            dict: dict.as_deref(),
        };
        reader.read_record(id, 0, &mut visited)?
    };
    match record {
        None => Ok((None, counter)),
        Some(r) => {
            let live = record_is_live_manifest(&manifest, id, &r, now)
                .ok_or_else(|| "liveness not decidable from the manifest".to_string())?;
            Ok((Some((r, live)), counter))
        }
    }
}

/// As [`get_record_v4_counted`], without the byte count.
pub fn get_record_v4(path: &Path, id: u64, now: i64) -> Result<Option<(Record, bool)>, String> {
    Ok(get_record_v4_counted(path, id, now)?.0)
}

// ---------- In-file embeddings (#84) ----------

/// Read the merged in-file vectors from a v4 file: every embedding
/// segment's blocks decoded in manifest order, later segments
/// winning per id. The canonical header comes from the LAST
/// embedding segment's meta, its source_count the merged count.
/// Ok(None) when the file has no embedding segments, is not v4, or
/// the segments do not parse — vectors are a cache, so a bad one
/// means "rebuild", never data loss.
pub fn read_vectors(path: &Path) -> Result<Option<Sidecar>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Ok(None);
    }
    if u16::from_le_bytes(bytes[4..6].try_into().unwrap()) != 4 {
        return Ok(None);
    }
    let (_, entries, _, _) = parse_manifest_or_scan(&bytes);
    let mut merged: Option<Sidecar> = None;
    let mut canonical: Option<SidecarHeader> = None;
    let mut last_source_count: u64 = 0;
    for entry in &entries {
        if entry.kind != SEGMENT_KIND_EMBEDDING {
            continue;
        }
        // The segment header carries the sidecar header as its meta;
        // `body` is the absolute offset of the first block.
        let Some((seg_header, body)) = decode_segment_header(&bytes, entry.offset as usize) else {
            continue;
        };
        let Some((h, _)) = SidecarHeader::decode(&seg_header.meta) else {
            continue;
        };
        match &canonical {
            None => {
                canonical = Some(h.clone());
                last_source_count = h.source_count;
            }
            Some(canon) => {
                if h.model_id != canon.model_id || h.dim != canon.dim || h.quant != canon.quant {
                    continue; // stale segment from before a model change
                }
                last_source_count = h.source_count;
            }
        }
        let seg_start = entry.offset as usize;
        let seg_end = seg_start + entry.length as usize;
        let dict = load_dict(path);
        let mut off = body;
        while off < seg_end {
            let Some((bh, payload_off)) = decode_block_header(&bytes, off) else {
                break;
            };
            // `payload_off` is the absolute offset past the header.
            let block_end = payload_off + bh.stored_len as usize;
            if block_end > seg_end {
                break;
            }
            if crc32(&bytes[payload_off..block_end]) != bh.crc {
                off = block_end;
                continue;
            }
            let Some(payload) = decompress_block(
                &bytes[payload_off..block_end],
                bh.raw_len,
                bh.flags,
                dict.as_deref(),
            ) else {
                off = block_end;
                continue;
            };
            if let Ok(part) = Sidecar::decode(&payload) {
                let target = merged.get_or_insert_with(|| Sidecar {
                    header: h.clone(),
                    vectors: HashMap::new(),
                });
                for (id, chunks) in part.vectors {
                    target.vectors.insert(id, chunks);
                }
            }
            off = block_end;
        }
    }
    match (merged, canonical) {
        (Some(mut sidecar), Some(mut header)) => {
            header.source_count = last_source_count;
            sidecar.header = header;
            Ok(Some(sidecar))
        }
        _ => Ok(None),
    }
}

/// Total bytes the embedding segments occupy in a v4 file (0 for
/// v1–v3 and for v4 files without embeddings). The `index` command
/// reports this instead of a `.vec` size.
pub fn embedding_bytes(path: &Path) -> u64 {
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    if bytes.len() < 8
        || &bytes[0..4] != MAGIC
        || u16::from_le_bytes(bytes[4..6].try_into().unwrap()) != 4
    {
        return 0;
    }
    let (_, entries, _, _) = parse_manifest_or_scan(&bytes);
    entries
        .iter()
        .filter(|e| e.kind == SEGMENT_KIND_EMBEDDING)
        .map(|e| e.length as u64)
        .sum()
}

/// Append already-built segments at EOF and add them to the
/// manifest (generation + 1). The caller holds the file lock and
/// has verified the file did not change since its snapshot. Err on
/// a torn manifest (the caller rebuilds instead) or when the
/// manifest blob would outgrow its slot (the caller rewrites the
/// whole file with a bigger slot).
fn append_built_segments(
    path: &Path,
    segments: &[BuiltSegment],
    dict: Option<&[u8]>,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let slot_size = slot_size_of(&bytes);
    let (manifest, entries, manifest_torn, _) = parse_manifest_or_scan(&bytes);
    if manifest_torn {
        return Err("manifest torn — rebuild instead".to_string());
    }
    let mut manifest = enrich_adopted(&bytes, manifest, entries, dict);
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let mut off = bytes.len() as u64;
    for seg in segments {
        file.write_all(&seg.bytes).map_err(|e| e.to_string())?;
        let mut entry = seg.entry.clone();
        entry.offset = off;
        manifest.entries.push(entry);
        off += seg.bytes.len() as u64;
    }
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    manifest.generation = manifest.generation.wrapping_add(1);
    let blob = encode_manifest(&manifest);
    if blob.len() > slot_size {
        return Err("manifest slot full — rewrite the file".to_string());
    }
    let mut file = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
    file.write_all(&blob).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

/// Build the in-file index for a v4 file (#84). Mirrors
/// [`crate::sidecar::build_index`] case-for-case, with the writes
/// landing in the `.larp` file instead of a `.vec`:
///
/// * fresh (model/dim/quant match and source_count == record
///   count) — return early, nothing embedded;
/// * incremental (same model/dim/quant, records added or removed)
///   — embed only the missing ids, append one embedding segment;
/// * quant change (same model/dim) — re-encode the kept vectors at
///   the new quant, embed the missing ids, rewrite the whole file
///   with the merged sidecar;
/// * model change, `--force`, or no/corrupt vectors — embed every
///   record, rewrite the whole file.
///
/// The snapshot/write dance (lock, re-stat, retry up to 3 times)
/// is the same as `build_index`: a writer that moved the file
/// between snapshot and write is detected by the stat check and
/// retried, never overwritten.
pub fn build_index_v4(
    larp_path: &Path,
    embedder: &dyn Embedder,
    force: bool,
    quant: Quantisation,
) -> Result<IndexReport, String> {
    let dim = embedder.dim();
    if dim == 0 || dim > u16::MAX as usize {
        return Err(format!("embedder dimension {dim} out of range"));
    }
    let dim = dim as u16;
    for _attempt in 0..3 {
        // Snapshot under the lock.
        let (records, mtime_ns, len) = {
            let _guard = crate::acquire_lock(larp_path)?;
            let data = read_file(larp_path)?;
            let (mtime_ns, len) = file_stat(larp_path)?;
            (data.records, mtime_ns, len)
        };
        let count = records.len() as u64;
        let header = SidecarHeader {
            dim,
            quant,
            model_id: embedder.model_id().to_string(),
            source_mtime_ns: 0, // unused for v4: freshness is per-id + count
            source_len: 0,
            source_count: count,
        };
        let mut sidecar = Sidecar {
            header: header.clone(),
            vectors: HashMap::new(),
        };
        let existing = if force {
            None
        } else {
            read_vectors(larp_path).ok().flatten()
        };
        // Case: fresh.
        if let Some(e) = &existing {
            if e.header.model_id == embedder.model_id()
                && e.header.dim == dim
                && e.header.quant == quant
                && e.header.source_count == count
            {
                let total_chunks: usize = e.vectors.values().map(|chunks| chunks.len()).sum();
                return Ok(IndexReport {
                    indexed: 0,
                    reused: records.len(),
                    chunks: 0,
                    total_records: records.len(),
                    total_chunks,
                    sidecar_bytes: embedding_bytes(larp_path),
                    rebuilt: false,
                });
            }
        }
        // Case: quant change (same model/dim, DIFFERENT quant) — keep
        // the old vectors, re-encoded at the new quant, embed the
        // missing ids, and rewrite the whole file with the merged
        // sidecar. The quant must actually differ: without the check
        // this branch also matches the incremental case (same quant)
        // and the incremental append below would be unreachable.
        if let Some(e) = &existing {
            if e.header.model_id == embedder.model_id()
                && e.header.dim == dim
                && e.header.quant != quant
            {
                let mut kept = Sidecar {
                    header: header.clone(),
                    vectors: HashMap::new(),
                };
                for r in &records {
                    if let Some(chunks) = e.vectors.get(&r.id) {
                        kept.vectors.insert(r.id, chunks.clone());
                    }
                }
                let missing: Vec<&Record> = records
                    .iter()
                    .filter(|r| !kept.vectors.contains_key(&r.id))
                    .collect();
                let (indexed, chunks) = embed_records(embedder, &missing, &mut kept)?;
                let _ = indexed;
                match write_index_v4(
                    larp_path,
                    kept,
                    indexed,
                    records.len(),
                    chunks,
                    mtime_ns,
                    len,
                    false,
                ) {
                    Ok(report) => return Ok(report),
                    // The file moved: retake the snapshot (next attempt).
                    Err(e) if e == FILE_CHANGED_MSG => continue,
                    Err(e) => return Err(e),
                }
            }
        }
        // Case: incremental (same model/dim/quant, records changed).
        if let Some(e) = &existing {
            if e.header.model_id == embedder.model_id()
                && e.header.dim == dim
                && e.header.quant == quant
            {
                let mut fresh = Sidecar {
                    header: header.clone(),
                    vectors: HashMap::new(),
                };
                let missing: Vec<&Record> = records
                    .iter()
                    .filter(|r| !e.vectors.contains_key(&r.id))
                    .collect();
                let (indexed, chunks) = embed_records(embedder, &missing, &mut fresh)?;
                // Append one segment with the new entries; if the
                // manifest slot is full, fall through to the
                // whole-file rewrite with the merged sidecar.
                let _guard = crate::acquire_lock(larp_path)?;
                let (mtime2, len2) = file_stat(larp_path)?;
                if (mtime2, len2) == (mtime_ns, len) {
                    let dict = load_dict(larp_path);
                    let max_id = entries_max_id(larp_path);
                    let (segments, _) = group_blocks_into_segments(
                        embedding_blocks(&fresh),
                        SEGMENT_KIND_EMBEDDING,
                        BLOCK_LEVEL_HOT,
                        &header.encode(),
                        max_id + 1,
                        dict.as_deref(),
                    )?;
                    if !segments.is_empty()
                        && append_built_segments(larp_path, &segments, dict.as_deref()).is_ok()
                    {
                        let total_chunks: usize =
                            e.vectors.values().map(|c| c.len()).sum::<usize>() + chunks;
                        return Ok(IndexReport {
                            indexed,
                            reused: records.len() - indexed,
                            chunks,
                            total_records: records.len(),
                            total_chunks,
                            sidecar_bytes: embedding_bytes(larp_path),
                            rebuilt: false,
                        });
                    }
                }
                // Append failed: if the file moved, the rewrite
                // below fails its stat check and the loop retries from
                // a fresh snapshot; if the slot is full, the rewrite
                // below grows it.
                let mut merged = e.clone();
                merged.header = header.clone();
                merged.header.source_count = count;
                for (id, chunks) in fresh.vectors {
                    merged.vectors.insert(id, chunks);
                }
                match write_index_v4(
                    larp_path,
                    merged,
                    indexed,
                    records.len(),
                    chunks,
                    mtime_ns,
                    len,
                    false,
                ) {
                    Ok(report) => return Ok(report),
                    Err(e) if e == FILE_CHANGED_MSG => continue,
                    Err(e) => return Err(e),
                }
            }
        }
        // Case: full rebuild (model change, --force, no vectors, or
        // corrupt vectors) — embed every record.
        let (indexed, chunks) =
            embed_records(embedder, &records.iter().collect::<Vec<_>>(), &mut sidecar)?;
        match write_index_v4(
            larp_path,
            sidecar,
            indexed,
            records.len(),
            chunks,
            mtime_ns,
            len,
            true,
        ) {
            Ok(report) => return Ok(report),
            Err(e) if e == FILE_CHANGED_MSG => continue,
            Err(e) => return Err(e),
        }
    }
    Err("could not index: the file kept changing under us (3 attempts)".to_string())
}

/// Embed `records` into `sidecar` (appended to its vectors map) and
/// return (records embedded, chunks embedded).
fn embed_records(
    embedder: &dyn Embedder,
    records: &[&Record],
    sidecar: &mut Sidecar,
) -> Result<(usize, usize), String> {
    let mut indexed = 0usize;
    let mut chunks = 0usize;
    for record in records {
        let text = if record.cold_text {
            // A summary-mode record's inline text is only the
            // summary; embedding it would index the summary, not
            // the record. `build_index` snapshots with a full read,
            // so this is unreachable in practice — refuse loudly
            // rather than indexing the wrong text.
            return Err("cannot embed a summary-mode record".to_string());
        } else {
            &record.text
        };
        let vectors = embedder
            .embed_chunks(text)
            .map_err(|e| format!("embedder failed for record {}: {e}", record.id))?;
        chunks += vectors.len();
        sidecar.vectors.insert(record.id, vectors);
        indexed += 1;
    }
    Ok((indexed, chunks))
}

/// The error `write_index_v4` returns when the file moved under
/// it: callers treat this as "retake the snapshot" (next attempt),
/// not as a failure.
const FILE_CHANGED_MSG: &str = "file changed under us — retry";

/// Write `sidecar` into the file with a whole-file rewrite, after
/// re-checking the file stat against the snapshot. Returns the
/// report, or Err when the file moved (the caller retries).
#[allow(clippy::too_many_arguments)]
fn write_index_v4(
    larp_path: &Path,
    sidecar: Sidecar,
    indexed: usize,
    total_records: usize,
    chunks: usize,
    mtime_ns: u64,
    len: u64,
    rebuilt: bool,
) -> Result<IndexReport, String> {
    let _guard = crate::acquire_lock(larp_path)?;
    let (mtime2, len2) = file_stat(larp_path)?;
    if (mtime2, len2) != (mtime_ns, len) {
        return Err(FILE_CHANGED_MSG.to_string());
    }
    let data = read_file_with(
        larp_path,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )?;
    let total_chunks: usize = sidecar.vectors.values().map(|c| c.len()).sum();
    let dict = load_dict(larp_path);
    let bytes = build_file_bytes(
        &data.records,
        &data.cold,
        Some(&sidecar),
        0,
        dict.as_deref(),
    )?;
    crate::write_bytes_atomic(larp_path, &bytes)?;
    Ok(IndexReport {
        indexed,
        reused: total_records.saturating_sub(indexed),
        chunks,
        total_records,
        total_chunks,
        sidecar_bytes: embedding_bytes(larp_path),
        rebuilt,
    })
}

/// Highest segment id in the file's manifest (0 for an empty file).
fn entries_max_id(path: &Path) -> u64 {
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return 0;
    }
    let (_, entries, _, _) = parse_manifest_or_scan(&bytes);
    entries.iter().map(|e| e.seg_id).max().unwrap_or(0)
}

// ---------- unit tests (chunk 8) ----------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{now_unix, Record, RecordType};

    fn rec(rtype: RecordType, text: &str) -> Record {
        Record::new(rtype, 0.9, 0, text.to_string())
    }

    fn decode_frame(enc: &EncodedRecord, id: u64, tags: &[String]) -> RawV4Record {
        let payload = frame_payload(&enc.frame).expect("frame must parse");
        decode_record_v4(payload, id, tags).expect("payload must decode")
    }

    #[test]
    fn delta_parts_reconstructs_byte_exact() {
        let base = "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. The team agreed to follow up next week.";
        let text = base.replacen("pricing page", "billing page", 1);
        let (prefix, suffix, middle) = delta_parts(base, &text).expect("must delta-encode");
        let rebuilt = format!(
            "{}{}{}",
            &base[..prefix as usize],
            String::from_utf8_lossy(&middle),
            &base[base.len() - suffix as usize..]
        );
        assert_eq!(rebuilt, text);
        assert!(prefix > 0 && suffix > 0, "both ends must share text");
    }

    #[test]
    fn delta_parts_falls_back_when_no_saving() {
        let base = "The quarterly planning session covered API rate limits.";
        // Totally different: no shared prefix/suffix worth encoding.
        assert!(delta_parts(base, "a completely unrelated replacement xyzzy").is_none());
        // Identical: nothing to correct.
        assert!(delta_parts(base, base).is_none());
        // One-char change in a tiny string: the delta fields cost
        // more than the full text.
        assert!(delta_parts("abc", "abd").is_none());
    }

    #[test]
    fn delta_parts_stays_on_utf8_boundaries() {
        let base = "Le café ☕ coûte trois euros — le croissant aussi. Fin.";
        let text = base.replacen("trois euros", "quatre euros", 1);
        let (prefix, suffix, middle) = delta_parts(base, &text).expect("must delta-encode");
        assert!(base.is_char_boundary(prefix as usize));
        assert!(base.is_char_boundary(base.len() - suffix as usize));
        let rebuilt = format!(
            "{}{}{}",
            &base[..prefix as usize],
            String::from_utf8_lossy(&middle),
            &base[base.len() - suffix as usize..]
        );
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn encode_decode_roundtrip_all_types() {
        let tags = vec!["work".to_string(), "rust".to_string()];
        let mut cases: Vec<Record> = vec![
            rec(RecordType::Fact, "short fact about rust"),
            rec(RecordType::Preference, "likes strong coffee"),
            rec(RecordType::Episode, "met the team at the cafe"),
        ];
        let mut fix = rec(RecordType::Correction, "the fact is now different");
        fix.supersedes = 1;
        fix.ttl_secs = 3600;
        fix.meta = vec![("k".to_string(), "v".to_string())];
        cases.push(fix);
        let base_text = cases[0].text.clone();
        for (i, r) in cases.iter_mut().enumerate() {
            r.id = i as u64 + 1;
            if i < 2 {
                r.tags = vec!["work".to_string()];
            }
            let base = if r.rtype == RecordType::Correction {
                Some(base_text.as_str())
            } else {
                None
            };
            let enc = encode_record_v4(r, &tags, base).unwrap();
            let raw = decode_frame(&enc, r.id, &tags);
            assert_eq!(raw.record.text, r.text);
            assert_eq!(raw.record.rtype, r.rtype);
            assert_eq!(raw.record.tags, r.tags);
            assert_eq!(raw.record.meta, r.meta);
            assert_eq!(raw.record.ttl_secs, r.ttl_secs);
            assert_eq!(raw.record.supersedes, r.supersedes);
        }
    }

    #[test]
    fn minimal_preference_frame_smaller_than_v3() {
        // #86: presence flags omit every empty field. The v3 frame
        // for the same record is payload + len varint + crc32 + id
        // varint + flags; the v3 payload carries ttl/supersedes/tag
        // and meta counts even when they are empty.
        let pref = rec(RecordType::Preference, "likes tea");
        let mut v3_payload = Vec::new();
        v3_payload.push(pref.rtype.tag());
        put_svarint(&mut v3_payload, pref.timestamp);
        v3_payload.extend_from_slice(&pref.salience.to_le_bytes());
        put_svarint(&mut v3_payload, pref.ttl_secs);
        put_uvarint(&mut v3_payload, pref.supersedes);
        put_uvarint(&mut v3_payload, pref.text.len() as u64);
        v3_payload.extend_from_slice(pref.text.as_bytes());
        put_uvarint(&mut v3_payload, 0); // no tags
        put_uvarint(&mut v3_payload, 0); // no meta
        assert!(v3_payload.len() < 128, "length varint must be 1 byte");
        let v3_frame_len = 1 + 4 + 1 + 1 + v3_payload.len();
        let enc = encode_record_v4(&pref, &[], None).unwrap();
        println!(
            "#86 unit: minimal preference v3 frame {v3_frame_len} bytes, v4 frame {} bytes",
            enc.frame.len()
        );
        assert!(enc.frame.len() < v3_frame_len);
    }

    #[test]
    fn tag_bitmap_beyond_64_tags() {
        // #85: the bitmap is variable-length — 100 tags round-trip
        // with no silent truncation past the 64-bit width.
        let table: Vec<String> = (0..100).map(|i| format!("tag-{i:03}")).collect();
        let mut r = rec(RecordType::Fact, "a record with very many tags");
        r.tags = table.clone();
        r.id = 1;
        let enc = encode_record_v4(&r, &table, None).unwrap();
        let raw = decode_frame(&enc, 1, &table);
        assert_eq!(raw.record.tags.len(), 100);
        assert_eq!(raw.record.tags[99], "tag-099");
    }

    #[test]
    fn split_record_carries_summary_inline_and_text_entry() {
        // #83: a long fact splits — the frame carries the summary
        // inline, the full text goes to a cold-text entry.
        let text = format!(
            "The quarterly pricing decision was to keep the starter tier free. {}",
            "detail sentence about the launch window. ".repeat(30)
        );
        let mut r = rec(RecordType::Fact, &text);
        r.id = 1;
        let enc = encode_record_v4(&r, &[], None).unwrap();
        assert!(enc.text_entry.is_some(), "long text must split");
        assert_eq!(enc.text_entry.as_ref().unwrap().1, text);
        let raw = decode_frame(&enc, 1, &[]);
        assert!(raw.split);
        assert!(raw.record.cold_text);
        assert_eq!(
            raw.record.text,
            "The quarterly pricing decision was to keep the starter tier free."
        );
        // A short record never splits.
        let short = rec(RecordType::Fact, "short fact");
        let enc = encode_record_v4(&short, &[], None).unwrap();
        assert!(enc.text_entry.is_none());
    }

    #[test]
    fn blocks_decompress_independently() {
        // #81: each block is its own zstd frame — corrupting one
        // block's bytes is detectable by CRC and leaves the other
        // block fully readable.
        let mut a = rec(RecordType::Fact, "first block record");
        a.id = 1;
        let mut b = rec(RecordType::Fact, "second block record");
        b.id = 2;
        let fa = encode_record_v4(&a, &[], None).unwrap().frame;
        let fb = encode_record_v4(&b, &[], None).unwrap().frame;
        let block_a = encode_block(&fa, 1, 1, BLOCK_LEVEL_HOT, None, &[]).unwrap();
        let block_b = encode_block(&fb, 2, 2, BLOCK_LEVEL_HOT, None, &[]).unwrap();
        let (ha, pa) = decode_block_header(&block_a, 0).unwrap();
        let (hb, pb) = decode_block_header(&block_b, 0).unwrap();
        assert_eq!(crc32(&block_a[pa..]), ha.crc);
        // Corrupt block A: the CRC no longer matches.
        let mut damaged = block_a.clone();
        damaged[pa + 1] ^= 0xff;
        assert_ne!(crc32(&damaged[pa..]), ha.crc);
        // Block B is untouched and still decompresses to its frame.
        let out = decompress_block(&block_b[pb..], hb.raw_len, hb.flags, None).unwrap();
        assert_eq!(out, fb);
    }

    #[test]
    fn manifest_roundtrip_and_crc_failure() {
        // #89: the manifest survives an encode/decode round-trip,
        // and a flipped payload byte fails the CRC.
        let m = Manifest {
            generation: 7,
            entries: vec![ManifestEntry {
                seg_id: 1,
                kind: SEGMENT_KIND_HOT,
                offset: 4104,
                length: 512,
                record_count: 3,
                min_id: 1,
                max_id: 3,
                level: BLOCK_LEVEL_HOT as u8,
                supersessions: vec![Supersession {
                    target: 1,
                    killer: 2,
                    killer_ts: now_unix(),
                    killer_ttl: 0,
                }],
            }],
            tags: vec!["work".to_string(), "rust".to_string()],
        };
        let blob = encode_manifest(&m);
        let back = decode_manifest(&blob, blob.len()).expect("must decode");
        assert_eq!(back.generation, 7);
        assert_eq!(back.tags, m.tags);
        assert_eq!(back.entries.len(), 1);
        assert_eq!(back.entries[0].seg_id, 1);
        assert_eq!(back.entries[0].record_count, 3);
        assert_eq!(back.entries[0].supersessions.len(), 1);
        assert_eq!(back.entries[0].supersessions[0].target, 1);
        let mut damaged = blob.clone();
        damaged[20] ^= 0xff;
        assert!(decode_manifest(&damaged, damaged.len()).is_none());
    }

    #[test]
    fn scan_recovery_finds_segments_after_manifest_damage() {
        // #89: a torn manifest falls back to scanning segment
        // headers — the segments (and, after enrichment, their
        // record counts) are recovered.
        let mut records: Vec<Record> = (0..3)
            .map(|i| {
                let mut r = rec(RecordType::Fact, &format!("scan record {i}"));
                r.id = i as u64 + 1;
                r
            })
            .collect();
        let bytes = build_file_bytes(&records, &[], None, 0, None).unwrap();
        let mut damaged = bytes.clone();
        damaged[8 + 12] ^= 0xff; // inside the manifest payload: CRC fails
        let (_manifest, entries, torn, _off) = parse_manifest_or_scan(&damaged);
        assert!(torn, "manifest must be reported torn");
        assert!(!entries.is_empty(), "scan must find the segments");
        let enriched = enrich_adopted(&damaged, Manifest::default(), entries, None);
        assert_eq!(enriched.entries.len(), 1);
        assert_eq!(enriched.entries[0].record_count, 3);
        assert_eq!(enriched.tags.len(), 0);
        let _ = &mut records;
    }
}

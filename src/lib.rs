//! .larp — agent memory file format (v0.4).
//!
//! Layout: header (`LARP` magic + u16 version + u16 reserved) followed by
//! a manifest slot and append-only segments of 4 KiB blocks.
//!
//! Format v4 (writers always emit v4): see SPEC.md for the full layout —
//! header, manifest slot (segment table + tag table, CRC + generation),
//! segments (`SEGM` header + blocks), blocks (`BLCK` header + CRC +
//! zstd-compressed frames), and v4 frames/records (presence flags,
//! tag bitmap, stored token counts, summaries, delta corrections).
//! The reader accepts v1, v2, v3, and v4. Appending to a v1/v2/v3 file
//! migrates it to v4.
//!
//! Format v3 frames (read-only now):
//! `[payload_len uvarint][crc32 u32 LE][id uvarint][flags u8][payload]`
//! where flags bit 0 means zstd-compressed; when compression would not
//! shrink a payload it is stored raw instead. The CRC covers the id bytes,
//! the flags byte, and the stored payload bytes.
//!
//! Format v3 payload:
//! `[type u8][timestamp svarint][salience f32 LE][ttl svarint]`
//! `[supersedes uvarint][text_len uvarint][text]`
//! `[tag_count uvarint][tag_len uvarint + tag bytes]*`
//! `[meta_count uvarint][key_len uvarint + key + val_len uvarint + val]*`
//! Variable-length integers keep the common cases small: ttl and supersedes
//! are almost always 0, so they cost one byte each instead of eight.
//!
//! Format v1 payloads are stored raw and v2 payloads zstd-compressed, both
//! with the old 41-byte fixed header. The reader accepts v1, v2, and v3.
//! Appending to a v1/v2 file migrates it to v3.
//!
//! Safety properties:
//! - A torn or corrupt tail is detected via length/CRC checks and ignored
//!   on read, and **truncated before the next append**, so a crash
//!   mid-write can never make later appends silently unreachable.
//! - Whole-file rewrites (compact, import, migration) write a temp file,
//!   fsync it, then rename it over the original, so a crash mid-rewrite
//!   leaves the old file intact.
//! - Appends fsync before returning, so "appended" means durable.
//! - All mutations take an advisory exclusive lock on `<file>.lock`, so
//!   two writers cannot interleave or lose each other's records. (Advisory:
//!   it coordinates larp writers; it cannot stop other programs editing
//!   the file by hand.)

pub mod embed;
pub mod sidecar;
pub mod v4;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAGIC: &[u8; 4] = b"LARP";
pub const FORMAT_VERSION: u16 = 4;
/// Oldest format version the reader still accepts.
pub const MIN_READER_VERSION: u16 = 1;
/// Refuse to decompress a single record beyond this (zip-bomb guard).
const MAX_RECORD_BYTES: u64 = 16 * 1024 * 1024;
/// v3 frame flags bit: payload is zstd-compressed (clear = stored raw).
const FLAG_COMPRESSED: u8 = 0x01;

/// CRC-32 (IEEE) table, built at compile time. std-only, no crates needed.
const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = make_crc_table();

pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

// ---------- Variable-length integers (LEB128, unsigned + zigzag signed) ----------

fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Parse a uvarint starting at `*off`, advancing it past the value.
/// Returns None on truncation or on an overlong/non-canonical encoding
/// (more than 10 bytes, or a 10th byte above 1).
fn get_uvarint(bytes: &[u8], off: &mut usize) -> Option<u64> {
    let mut result: u64 = 0;
    for i in 0..10 {
        let b = *bytes.get(*off)?;
        *off += 1;
        if i == 9 {
            if b > 1 {
                return None;
            }
            result |= (b as u64) << 63;
            return Some(result);
        }
        result |= ((b & 0x7F) as u64) << (i * 7);
        if b & 0x80 == 0 {
            return Some(result);
        }
    }
    None
}

fn put_svarint(out: &mut Vec<u8>, v: i64) {
    put_uvarint(out, ((v << 1) ^ (v >> 63)) as u64);
}

fn get_svarint(bytes: &[u8], off: &mut usize) -> Option<i64> {
    let u = get_uvarint(bytes, off)?;
    Some(((u >> 1) as i64) ^ -((u & 1) as i64))
}

fn get_bytes<'a>(bytes: &'a [u8], off: &mut usize, len: usize) -> Option<&'a [u8]> {
    let start = *off;
    let end = start.checked_add(len)?;
    if end > bytes.len() {
        return None;
    }
    *off = end;
    Some(&bytes[start..end])
}

fn get_string(bytes: &[u8], off: &mut usize) -> Option<String> {
    let len = get_uvarint(bytes, off)? as usize;
    let raw = get_bytes(bytes, off, len)?;
    String::from_utf8(raw.to_vec()).ok()
}

// ---------- Records ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordType {
    Fact,
    Preference,
    Episode,
    Correction,
}

impl RecordType {
    pub fn tag(self) -> u8 {
        match self {
            RecordType::Fact => 0,
            RecordType::Preference => 1,
            RecordType::Episode => 2,
            RecordType::Correction => 3,
        }
    }

    pub fn from_tag(tag: u8) -> Option<RecordType> {
        match tag {
            0 => Some(RecordType::Fact),
            1 => Some(RecordType::Preference),
            2 => Some(RecordType::Episode),
            3 => Some(RecordType::Correction),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RecordType::Fact => "fact",
            RecordType::Preference => "preference",
            RecordType::Episode => "episode",
            RecordType::Correction => "correction",
        }
    }

    pub fn parse(s: &str) -> Option<RecordType> {
        match s.to_ascii_lowercase().as_str() {
            "fact" => Some(RecordType::Fact),
            "preference" => Some(RecordType::Preference),
            "episode" => Some(RecordType::Episode),
            "correction" => Some(RecordType::Correction),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Record {
    pub id: u64,
    pub rtype: RecordType,
    pub timestamp: i64,
    pub salience: f32,
    /// Seconds after `timestamp` when this record expires. 0 = never.
    pub ttl_secs: i64,
    /// For corrections: id of the record this one supersedes. 0 = none.
    /// Only correction records supersede; the field is inert on other types.
    pub supersedes: u64,
    pub text: String,
    /// Project/namespace tags (v3 only; empty on v1/v2 records).
    pub tags: Vec<String>,
    /// Extensible key/value metadata (v3 only; empty on v1/v2 records).
    pub meta: Vec<(String, String)>,
    /// #82 (v4 only): token count of the record's FULL text, computed
    /// at write time with the exact tokenizer when available, else
    /// chars/4 + 1. `None` on v1/v2/v3 records (no stored count).
    /// Recall and the ledger use this instead of recomputing.
    pub stored_tokens: Option<usize>,
    /// #83 (v4 only): the record's inline summary (TL;DR / episode
    /// lead / first line), stored explicitly in the frame. `None`
    /// when the record has no summary (short records, v1/v2/v3
    /// records without lead/TL;DR metadata).
    pub summary: Option<String>,
    /// #83: true when this record's full text lives in the v4
    /// cold-text segment and this in-memory copy holds only the
    /// inline summary (a summary-mode read). Writers refuse such
    /// records, so a summary read can never silently drop full text
    /// on a rewrite.
    pub cold_text: bool,
    /// #37 (v4 only): true when this record was stored as a delta
    /// frame against the record it supersedes. Compaction uses it
    /// to retain delta bases (see [`delta_base_ids`]).
    pub is_delta: bool,
}

impl Record {
    pub fn new(rtype: RecordType, salience: f32, ttl_secs: i64, text: String) -> Record {
        // f32::clamp passes NaN through (all comparisons are false), so
        // sanitize non-finite values explicitly: a NaN salience used to
        // crash recall's sort. 0.5 is the neutral default.
        let salience = if salience.is_finite() {
            salience.clamp(0.0, 1.0)
        } else {
            0.5
        };
        Record {
            id: 0,
            rtype,
            timestamp: now_unix(),
            salience,
            ttl_secs,
            supersedes: 0,
            text,
            tags: Vec::new(),
            meta: Vec::new(),
            stored_tokens: None,
            summary: None,
            cold_text: false,
            is_delta: false,
        }
    }

    pub fn expired(&self, now: i64) -> bool {
        // Saturating: timestamp and ttl come from files, imports and MCP
        // input. A plain `+` panicked in debug builds (crashing the MCP
        // server on every later call) and wrapped negative in release
        // (a "keep forever" memory became instantly expired).
        self.ttl_secs > 0 && now > self.timestamp.saturating_add(self.ttl_secs)
    }

    /// Rough token estimate for budgeting: ~4 chars per token.
    /// #82: a v4 record's stored count (exact tokenizer at write
    /// time when available) wins over the recomputation.
    pub fn est_tokens(&self) -> usize {
        self.stored_tokens
            .unwrap_or_else(|| self.text.chars().count().div_ceil(4) + 1)
    }

    /// Token estimate when the text is shown capped at `max_chars`
    /// characters (see [`display_text`]). `None` means uncapped.
    /// #82: uncapped, a stored count wins; capped, the cap governs
    /// (the stored count is for the whole text, not the shown part).
    pub fn est_tokens_capped(&self, max_chars: Option<usize>) -> usize {
        let n = self.text.chars().count();
        match max_chars {
            Some(cap) if n > cap => cap.div_ceil(4) + 1 + TRUNCATION_MARKER_TOKENS,
            _ => self.stored_tokens.unwrap_or_else(|| n.div_ceil(4) + 1),
        }
    }

    /// True for the correction record a `forget` writes. It is kept for
    /// liveness (it is what supersedes the forgotten record, and forgetting
    /// it revives the target), but it carries no knowledge of its own, so
    /// search, recall, list and the live counts hide it.
    ///
    /// Recognised by `larp.kind=forget` metadata, or by the fixed text
    /// earlier versions wrote ("forgotten via mcp").
    pub fn is_forget_marker(&self) -> bool {
        self.rtype == RecordType::Correction
            && self.supersedes != 0
            && (self
                .meta
                .iter()
                .any(|(k, v)| k == META_KIND && v == KIND_FORGET)
                || self.text == LEGACY_FORGET_TEXT)
    }

    /// True for a merge pointer (#23/#24): the correction a dedup run
    /// appends to supersede one member of a near-duplicate cluster.
    /// Like a forget marker it carries no knowledge of its own — its
    /// text is just `merged into #<id>` — so it is hidden from
    /// [`visible_records`] and never reaches recall or list. It is NOT
    /// a forget marker: compaction (#30) treats merge pointers and
    /// forget markers differently, so the two kinds stay distinct.
    ///
    /// A merged record itself (#21's sentence-union record, #24's
    /// distilled record) is also a correction with `larp.kind=merge`,
    /// but it carries real text and has no `larp.merged_into` entry,
    /// so it stays visible.
    pub fn is_merge_pointer(&self) -> bool {
        self.rtype == RecordType::Correction
            && self.supersedes != 0
            && self
                .meta
                .iter()
                .any(|(k, v)| k == META_KIND && v == KIND_MERGE)
            && self.meta.iter().any(|(k, _)| k == META_MERGED_INTO)
    }

    /// True for a merged record (#21/#24): a correction with
    /// `larp.kind=merge` that carries the merged text (sentence union
    /// or distilled medoid sentence) instead of pointing at another
    /// record. Merged records are live knowledge and stay visible;
    /// only pointers are hidden.
    pub fn is_merge_record(&self) -> bool {
        self.rtype == RecordType::Correction
            && self.supersedes != 0
            && self
                .meta
                .iter()
                .any(|(k, v)| k == META_KIND && v == KIND_MERGE)
            && !self.is_merge_pointer()
    }
}

/// Metadata key larp itself uses to label special records.
pub const META_KIND: &str = "larp.kind";
/// `larp.kind` value of a forget marker.
pub const KIND_FORGET: &str = "forget";
/// `larp.kind` value of a merge record or merge pointer (#21/#23/#24).
pub const KIND_MERGE: &str = "merge";
/// Metadata key on a merged record (#21/#24): the type the incoming
/// record had before it was merged into a correction. Only corrections
/// supersede (SPEC), so the merged record is always a correction and
/// the original type survives here instead of in the type field.
pub const META_MERGED_TYPE: &str = "larp.merged_type";
/// Metadata key on a merge pointer (#23/#24): the id of the surviving
/// record (the canonical, or the distilled record) the member merged
/// into. Its presence is what makes a `larp.kind=merge` correction a
/// hidden pointer rather than a visible merged record.
pub const META_MERGED_INTO: &str = "larp.merged_into";
/// Metadata key holding a long episode's 2-sentence lead (#41): the
/// lead is what recall shows; the full text stays behind `get`.
pub const META_LEAD: &str = "larp.lead";
/// Metadata key holding a long record's 1-line summary (#46): the
/// first sentence, truncated to 120 characters. Recall shows it;
/// `get` returns the full text.
pub const META_TLDR: &str = "larp.tldr";
/// Metadata key on a preference record mined from an episode (#44):
/// the id of the source episode. Extraction ADDS records; the source
/// episode stays live as history.
pub const META_EXTRACTED_FROM: &str = "larp.extracted_from";
/// Metadata key on a session-summary record (#42): the ids of the
/// source episodes it replaces, comma-separated.
pub const META_SESSION_SOURCES: &str = "larp.session_sources";
/// Metadata key tagging a session-scoped episode (#76): the session
/// id it belongs to. Only episodes carry it — facts, preferences and
/// corrections are never session-scoped. `larp end-session <id>`
/// forgets every live episode carrying this tag.
pub const META_SESSION: &str = "larp.session";
/// Metadata key on the correction a `larp promote` (#76) writes: the
/// type the promoted record had before promotion (always `episode` —
/// only episodes are session-scoped, so only they can be promoted).
pub const META_PROMOTED_FROM: &str = "larp.promoted_from";
/// `larp.kind` value of an aged-episode summary (#43) and of a
/// session summary (#42, value `session-summary`): a correction (or,
/// for a session summary, an episode) carrying distilled text that
/// supersedes / replaces longer source records.
pub const KIND_SUMMARY: &str = "summary";
/// `larp.kind` value of a session-summary record (#42).
pub const KIND_SESSION_SUMMARY: &str = "session-summary";
/// Character threshold for auto-summarisation at write time (#41/#46):
/// records over this many characters get a lead (episodes) and a
/// TL;DR (any type).
pub const SUMMARY_THRESHOLD_CHARS: usize = 500;
/// Maximum characters of a TL;DR (#46): the first sentence, cut here.
pub const TLDR_MAX_CHARS: usize = 120;
/// Episode length at remember time that earns a warning, not a
/// rejection (#50). The nudge is worth more than the enforcement.
pub const EPISODE_WARN_CHARS: usize = 2000;
/// Age after which a low-salience episode is a candidate for
/// summarisation (#43): 90 days, the same schedule the episode
/// salience decay halves on.
pub const AGED_SUMMARY_DAYS: i64 = 90;
/// Effective-salience threshold for aged summarisation (#43): an
/// episode older than [`AGED_SUMMARY_DAYS`] whose salience after the
/// 90-day halving decay is below this is replaced by its first 1–2
/// sentences.
pub const AGED_SALIENCE_THRESHOLD: f64 = 0.3;
/// Salience floor (#54): a live record whose EFFECTIVE salience
/// (stored salience after the per-type age decay, #72) is below this
/// is hidden from every surface that shows memories — recall ranking,
/// `list` and the stats live counts all read [`visible_records`], so
/// the floor lives there. 0.2 keeps routine notes (usually stored at
/// 0.5) visible while hiding the dregs. `get` by explicit id still
/// returns a below-floor record: an explicit fetch is not a surface
/// scan. Note the decay interaction: a record stored at 0.5 leaves
/// recall after ~119 days as an episode, ~482 days as a fact or
/// preference — that staleness surfacing is the point of #72.
pub const SALIENCE_FLOOR: f32 = 0.2;
/// Duplicate score at or above which a remember auto-merges instead of
/// reporting "already stored" (#21). Exact duplicates (score 1.0)
/// still report "already stored"; the merge band is [0.95, 1.0).
pub const MERGE_SCORE_THRESHOLD: f64 = 0.95;
/// Word-set Jaccard at or above which two texts count as duplicates
/// (#21–#23): the same measure MMR (#14) uses.
pub const DUPLICATE_JACCARD_THRESHOLD: f64 = 0.9;
/// Text that forget markers carried before they were labelled in metadata.
pub const LEGACY_FORGET_TEXT: &str = "forgotten via mcp";
/// Tokens budgeted for the "… [+N…]" marker on a capped record (#9).
/// The marker is 6 chars plus the digits of N (`…`, space, `[+`, digits,
/// `…`, `]`), so at ~4 chars per token it costs 3 tokens for any N under
/// 1,000,000 (12 chars); a record over a million chars past the cap
/// under-budgets by one token, which the cap itself dwarfs.
const TRUNCATION_MARKER_TOKENS: usize = 3;

/// Episodes expire 30 days after they are written unless an explicit
/// ttl was given (#71). They are the bulkiest type and the least re-read,
/// so they get a default TTL; facts, preferences and corrections live
/// forever by default (ttl 0).
pub const EPISODE_DEFAULT_TTL_SECS: i64 = 30 * 24 * 3600;

/// The ttl a fresh record gets when the caller gave none: 30 days for
/// episodes, never for everything else. An explicit ttl (including an
/// explicit 0, "never expires") overrides this — callers must only use
/// it when no ttl was supplied.
pub fn default_ttl(rtype: RecordType) -> i64 {
    match rtype {
        RecordType::Episode => EPISODE_DEFAULT_TTL_SECS,
        _ => 0,
    }
}

/// The correction a `forget` appends: supersedes `id`, labelled as a forget
/// marker, salience 0 so that even older larp versions (which do not hide
/// markers) rank it last instead of first.
pub fn forget_marker(id: u64) -> Record {
    let mut r = Record::new(RecordType::Correction, 0.0, 0, format!("forgot #{id}"));
    r.supersedes = id;
    r.meta
        .push((META_KIND.to_string(), KIND_FORGET.to_string()));
    r
}

/// How a capped record is cut (#7): `Head` keeps only the opening
/// (the behaviour since v1.5.0); `HeadTail` keeps the first half of the
/// cap and the last half, joined by the `… [+N…]` marker — the middle
/// is usually filler and the ending often holds the conclusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TruncateMode {
    #[default]
    Head,
    HeadTail,
}

impl TruncateMode {
    /// Parse `head` / `head-tail` (CLI `--truncate`, MCP `truncate`).
    pub fn parse(s: &str) -> Option<TruncateMode> {
        match s {
            "head" => Some(TruncateMode::Head),
            "head-tail" => Some(TruncateMode::HeadTail),
            _ => None,
        }
    }
}

/// Per-type cap multiplier (#2): facts, preferences and corrections
/// are usually a sentence or two and get half the room; episodes are
/// the budget hogs and the ones that need the room, so they keep the
/// full cap.
pub fn type_cap_multiplier(rtype: RecordType) -> f64 {
    match rtype {
        RecordType::Episode => 1.0,
        _ => 0.5,
    }
}

/// The cap that actually applies to one record (#1, #2): the base cap
/// scaled by the record's type multiplier, then divided by its rank
/// (0-based, best first), so the top record gets the full cap, the
/// second half, the third a third… `None` stays uncapped. Floored at
/// 1 character so a deep tail record still shows something.
pub fn effective_cap(base: Option<usize>, rank: usize, rtype: RecordType) -> Option<usize> {
    base.map(|cap| {
        ((cap as f64 * type_cap_multiplier(rtype)) / (rank + 1) as f64)
            .floor()
            .max(1.0) as usize
    })
}

/// Rough token estimate for budgeting: ~4 chars per token. Kept as the
/// fallback when the real tokenizer is unavailable (#4).
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4) + 1
}

/// Exact token counting via the bundled MiniLM tokenizer (#4).
/// `est_tokens()` is chars/4 — a rough estimate that over/under-budgets
/// by ~20–30% on code, URLs and non-English text. This counter counts
/// for real with the same `tokenizer.json` the embedder loads
/// (`resolve_model_dir` / the model cache); it never downloads
/// anything, and never fails: a missing or unparsable `tokenizer.json`
/// means the counter falls back to [`estimate_tokens`] and
/// [`TokenCounter::exact`] returns `None`.
pub struct TokenCounter {
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl TokenCounter {
    /// Load the tokenizer from `dir/tokenizer.json`. Never fails (see
    /// the struct docs).
    pub fn from_dir(dir: &Path) -> TokenCounter {
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .ok()
            .map(|mut t| {
                // The Xenova tokenizer.json ships with padding/truncation
                // to 128 (the embedder disables both on load); without
                // this every input counts as 128 tokens.
                let _ = t.with_truncation(None);
                let _ = t.with_padding(None);
                t
            });
        TokenCounter { tokenizer }
    }

    /// Load from the resolved model dir (`$LARP_MODEL_DIR`, else the
    /// cache dir — see `embed::model_dir`). Same never-fails rule.
    pub fn from_model_dir() -> TokenCounter {
        Self::from_dir(&crate::embed::model_dir())
    }

    /// True when the real tokenizer loaded (exact counts available).
    pub fn is_exact(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Exact token count of `text`, or `None` when no tokenizer is
    /// available. Counts content tokens only (no CLS/SEP pair).
    pub fn exact(&self, text: &str) -> Option<usize> {
        self.tokenizer
            .as_ref()
            .and_then(|t| t.encode(text, false).ok().map(|e| e.len()))
    }

    /// Tokens for budgeting: the exact count when available, else the
    /// chars/4 estimate. The +1 covers the record-line wrapper
    /// (`#id [type] score=…`), the same fudge `Record::est_tokens`
    /// has always carried.
    pub fn count(&self, text: &str) -> usize {
        match self.exact(text) {
            Some(n) => n + 1,
            None => estimate_tokens(text),
        }
    }

    /// Tokens of a bare line (no wrapper fudge): exact when available,
    /// else chars/4. Used for MCP summary lines, whose old formula was
    /// exactly chars/4.
    pub fn count_plain(&self, text: &str) -> usize {
        match self.exact(text) {
            Some(n) => n,
            None => text.chars().count().div_ceil(4),
        }
    }
}

/// Token count to STORE at write time (#82): the exact count when the
/// bundled tokenizer is available and the text is short enough to
/// tokenize quickly, else the chars/4 estimate. The exact tokenizer
/// (BPE) is superlinear on very long inputs — measured 2026-12-08:
/// 1M chars of prose 5.4s, 'a'×1M 4.2s — so tokenizing a 15 MiB
/// record at write time would take minutes. Above 16 KiB the stored
/// count is the estimate (SPEC.md documents the stored count as an
/// estimate in that case); normal records are far below the bound,
/// so their stored count is exact.
pub(crate) fn stored_token_count(text: &str) -> usize {
    if text.len() <= 16 * 1024 {
        token_counter().count(text)
    } else {
        estimate_tokens(text)
    }
}

/// Process-wide token counter (#4): the tokenizer is loaded once from
/// the model dir on first use (a few MB of JSON; a missing model dir
/// means the fallback). `tokenizers::Tokenizer` is `Send + Sync`, so a
/// plain `OnceLock` works.
static TOKEN_COUNTER: std::sync::OnceLock<TokenCounter> = std::sync::OnceLock::new();

/// The shared counter the recall budget path uses.
pub fn token_counter() -> &'static TokenCounter {
    TOKEN_COUNTER.get_or_init(TokenCounter::from_model_dir)
}

/// Recall budget presets (#8): small=500, medium=2000 (the old
/// default), large=5000.
pub const BUDGET_SMALL: usize = 500;
pub const BUDGET_MEDIUM: usize = 2000;
pub const BUDGET_LARGE: usize = 5000;

/// Parse a `--budget` / `budget` preset name.
pub fn budget_preset(name: &str) -> Option<usize> {
    match name {
        "small" => Some(BUDGET_SMALL),
        "medium" => Some(BUDGET_MEDIUM),
        "large" => Some(BUDGET_LARGE),
        _ => None,
    }
}

/// Query-adaptive budget (#6): when the caller gives no explicit
/// budget, the query's length decides — ≤3 words is a lookup (500
/// tokens), 4–10 words a normal question (1000), more than 10 a survey
/// (2000, the old default). An explicit `--max-tokens` / `max_tokens`
/// or `--budget` / `budget` always wins over this.
///
/// Session-start budget (#53): the default budget for a session-start
/// recall — 500 tokens, not 2000. Most sessions never need more; the
/// agent can ask for more with an explicit budget, which wins.
pub const SESSION_START_BUDGET: usize = 500;

pub fn adaptive_budget(query: &str) -> usize {
    match tokenize(query).len() {
        0..=3 => 500,
        4..=10 => 1000,
        _ => 2000,
    }
}

/// Record text for display, escaped (see [`escape_display`]) and, when
/// `max_chars` is set and the text is longer, cut at a character boundary
/// with a short marker saying how much was left out (`… [+N…]`, #9).
/// The marker carries no id and no instruction: the record line already
/// carries `#<id>`, and the skill doc says once to read the rest with
/// `larp get <id>`.
pub fn display_text(r: &Record, max_chars: Option<usize>) -> String {
    display_text_mode(r, max_chars, TruncateMode::Head)
}

/// [`display_text`] with an explicit cut mode (#7). `Head` is
/// [`display_text`]; `HeadTail` keeps the first half of the cap and the
/// last half, joined by the `… [+N…]` marker in the middle, so a capped
/// record shows its opening and its ending. Either way the shown text
/// is `cap` characters plus the marker, so the budget
/// ([`Record::est_tokens_capped`]) is the same for both modes.
pub fn display_text_mode(r: &Record, max_chars: Option<usize>, mode: TruncateMode) -> String {
    let n = r.text.chars().count();
    match max_chars {
        Some(cap) if n > cap => match mode {
            TruncateMode::Head => {
                let head: String = r.text.chars().take(cap).collect();
                format!("{}… [+{}…]", escape_display(head.trim_end()), n - cap)
            }
            TruncateMode::HeadTail => {
                let head_n = cap / 2;
                let tail_n = cap - head_n;
                let head: String = r.text.chars().take(head_n).collect();
                let tail: String = r.text.chars().skip(n - tail_n).collect();
                format!(
                    "{}… [+{}…]{}",
                    escape_display(head.trim_end()),
                    n - cap,
                    escape_display(tail.trim_start())
                )
            }
        },
        _ => escape_display(&r.text),
    }
}

/// The first `n` sentences of a text, joined with spaces (#41/#43):
/// the extractive lead / aged summary. An empty string when the text
/// has no sentence at all.
pub fn first_sentences(text: &str, n: usize) -> String {
    split_sentences(text)
        .into_iter()
        .take(n)
        .collect::<Vec<_>>()
        .join(" ")
}

/// A record's effective salience for the aged-summarisation rule
/// (#43) and the visibility floor (#54/#72): its stored salience
/// times the per-type age decay (episodes halve every 90 days, facts
/// and preferences every 365 days, corrections never — see
/// [`decay_half_life_days`]).
pub fn effective_salience(r: &Record, now: i64) -> f64 {
    salience_for_score(r) * type_decay(r.rtype, r.timestamp, now)
}

/// Add the write-time summary metadata (#41/#46) to a record that is
/// about to be appended. Deterministic and extractive — no model call:
///
/// - a non-episode record over [`SUMMARY_THRESHOLD_CHARS`]
///   characters gets a `larp.tldr` holding its first sentence, cut to
///   [`TLDR_MAX_CHARS`] characters;
/// - an episode over the same threshold gets a `larp.lead` holding
///   its first two sentences instead of an auto-TL;DR (the lead is
///   the episode's summary; an explicit TL;DR still wins at recall
///   time — see [`record_summary`]).
///
/// A TL;DR already present (e.g. an explicit `larp remember --tldr`
/// / MCP `tldr`) is kept verbatim and never overwritten; likewise a
/// lead already present is kept. Short records get neither. Called
/// from [`append_record`], so the CLI and the MCP server both get it.
fn add_summary_meta(record: &mut Record) {
    if record.text.chars().count() <= SUMMARY_THRESHOLD_CHARS {
        return;
    }
    if record.rtype != RecordType::Episode && meta_value(record, META_TLDR).is_none() {
        let first = first_sentences(&record.text, 1);
        let tldr: String = first.chars().take(TLDR_MAX_CHARS).collect();
        record
            .meta
            .push((META_TLDR.to_string(), tldr.trim_end().to_string()));
    }
    if record.rtype == RecordType::Episode && meta_value(record, META_LEAD).is_none() {
        let lead = first_sentences(&record.text, 2);
        if !lead.is_empty() {
            record.meta.push((META_LEAD.to_string(), lead));
        }
    }
}

/// Clean text at write time (#35), applied in the append path so both
/// the CLI and the MCP `remember` store the same canonical form:
///
/// - leading/trailing whitespace trimmed;
/// - a leading question portion stripped when the split is unambiguous
///   (#38 — see `strip_leading_question`);
/// - runs of blank lines collapsed to a single blank line (each line's
///   trailing whitespace trimmed; leading indentation kept);
/// - a trailing run of two or more of `.` `!` `?` collapsed to its last
///   character (`wow!!!` -> `wow!`, `hmm...` -> `hmm.`).
///
/// A single trailing `.` / `!` / `?` is untouched, and so is punctuation
/// anywhere but the end. Normalising also helps dedup: a messy
/// re-remember of the same text now matches the stored one.
pub fn normalise_text(text: &str) -> String {
    let trimmed = text.trim();
    let trimmed = strip_leading_question(trimmed);
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_blank = false;
    for line in trimmed.lines() {
        let line = line.trim_end();
        let blank = line.trim().is_empty();
        if blank && prev_blank {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
        prev_blank = blank;
    }
    // Collapse a trailing run of . ! ? to its last character.
    let bytes = out.as_bytes();
    let mut i = bytes.len();
    while i > 0 && matches!(bytes[i - 1], b'.' | b'!' | b'?') {
        i -= 1;
    }
    if bytes.len() - i >= 2 {
        let last = bytes[bytes.len() - 1];
        out.truncate(i);
        out.push(last as char);
    }
    out
}

/// The text after an `A:` / `Answer:` marker on one line, when the marker
/// is at the start of the line or follows the question on the same line
/// (`Q: what is X? A: it is Y`). Returns the byte offset just past the
/// marker (and its following whitespace), or None.
///
/// A mid-line marker only counts after the line's first `?`, so a
/// question that itself contains " a: " (`Q: what is a: test?`) is not
/// mistaken for a question-plus-answer line.
fn answer_marker_rest(line: &str) -> Option<usize> {
    // At the start of the line: `A: ...` or `Answer: ...`.
    let lower = line.to_ascii_lowercase();
    for prefix in ["a:", "answer:"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            return Some(line.len() - rest.len());
        }
    }
    // After the question on the same line: `...? A: ...`. Only the exact
    // ` A: ` / ` Answer: ` spellings count, so a word ending in "a"
    // followed by a colon elsewhere in the text cannot false-positive.
    let after_q = line.find('?').map_or("", |i| &line[i + 1..]);
    let after_q_lower = after_q.to_ascii_lowercase();
    for marker in [" a: ", " answer: "] {
        if let Some(pos) = after_q_lower.find(marker) {
            return Some(line.len() - after_q.len() + pos + marker.len());
        }
    }
    None
}

/// Strip a leading question portion (#38): MCP `remember` sometimes
/// stores question + answer, and the question is already in the
/// conversation, so only the answer is kept. CONSERVATIVE — the text is
/// returned unchanged unless the split is unambiguous:
///
/// - an explicit `Q:` / `Question:` first line, with the answer after an
///   `A:` / `Answer:` marker (same line or a later line) or after the
///   first blank line;
/// - otherwise, a first paragraph that is entirely a single question
///   (ends with `?`, no `.` / `!` / other `?` before it) followed by
///   another paragraph.
///
/// A memory that IS only a question has no answer to keep and is stored
/// as-is; ordinary text with a `?` mid-text never matches either shape.
fn strip_leading_question(text: &str) -> &str {
    let first_end = text.find('\n').unwrap_or(text.len());
    let first_line = &text[..first_end];
    let first_lower = first_line.to_ascii_lowercase();
    let q_start = first_lower
        .strip_prefix("q:")
        .or_else(|| first_lower.strip_prefix("question:"))
        .map(|rest| first_line.len() - rest.len());
    if let Some(q_start) = q_start {
        let q_rest = &first_line[q_start..];
        // Same-line answer: `Q: what is X? A: it is Y`.
        if let Some(at) = answer_marker_rest(q_rest) {
            if !q_rest[at..].trim().is_empty() {
                return text[q_start + at..].trim();
            }
        }
        // Answer on a later line, after an `A:` / `Answer:` line.
        // Start past the newline that ends the first line, so the
        // remainder's leading empty line is not mistaken for a
        // blank-line separator.
        let rest_start = (first_end + 1).min(text.len());
        let mut off = rest_start;
        for line in text[rest_start..].lines() {
            let line_start = off;
            off += line.len() + 1;
            if let Some(at) = answer_marker_rest(line) {
                let ans = line[at..].trim();
                let tail = if ans.is_empty() {
                    text[off.min(text.len())..].trim()
                } else {
                    text[line_start + at..].trim()
                };
                if !tail.is_empty() {
                    return tail;
                }
                return text;
            }
            if line.trim().is_empty() {
                let tail = text[off.min(text.len())..].trim();
                if !tail.is_empty() {
                    return tail;
                }
                return text;
            }
        }
        return text;
    }
    // No explicit prefix: the first paragraph must be entirely a single
    // question, with an answer paragraph after it.
    let Some(para_end) = first_paragraph_end(text) else {
        return text;
    };
    let para = text[..para_end].trim();
    let tail = text[para_end..].trim();
    if tail.is_empty() || !para.ends_with('?') {
        return text;
    }
    let body = &para[..para.len() - 1];
    if body.contains(['.', '!', '?']) {
        return text;
    }
    tail
}

/// Byte offset of the end of the first paragraph: the start of the first
/// blank line (an empty line, or a line with only whitespace), or None
/// when the text is a single paragraph.
fn first_paragraph_end(text: &str) -> Option<usize> {
    let mut off = 0;
    while let Some(nl) = text[off..].find('\n') {
        let line_end = off + nl;
        let next_start = line_end + 1;
        let next_end = text[next_start..]
            .find('\n')
            .map_or(text.len(), |i| next_start + i);
        if text[next_start..next_end].trim().is_empty() {
            return Some(line_end);
        }
        off = next_start;
    }
    None
}

/// The value of metadata key `key` on a record, if present.
pub fn meta_value<'a>(r: &'a Record, key: &str) -> Option<&'a str> {
    r.meta
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// One-line summary of a record's text, for recall that returns summaries
/// by default: the first line, trimmed, cut to 120 characters, escaped like
/// display text. A "…" marks a summary that left text out (a longer first
/// line, or more lines after the first); read the whole record with `get`.
pub fn summary_line(text: &str) -> String {
    const MAX_SUMMARY_CHARS: usize = 120;
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("").trim();
    let more = lines.next().is_some() || first.chars().count() > MAX_SUMMARY_CHARS;
    let head: String = first.chars().take(MAX_SUMMARY_CHARS).collect();
    let mut out = escape_display(head.trim_end());
    if more {
        out.push('…');
    }
    out
}

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// The summary recall shows for a record (#41/#46/#47): the explicit
/// TL;DR when one was stored (verbatim, cut to 120 characters like
/// [`summary_line`]), else the episode lead when one was stored, else
/// the first line of the text. Everything here is extractive — a
/// stored first sentence / first two sentences, never LLM output.
/// The full text is always behind `get`.
///
/// Priority is deliberate: an episode's lead (two sentences) is its
/// summary, so the auto-TL;DR is only computed for non-episodes (see
/// `add_summary_meta`) — the lead is what an episode's recall
/// shows. An explicit TL;DR still wins over the lead, because the
/// caller chose it.
pub fn record_summary(r: &Record) -> String {
    if let Some(tldr) = meta_value(r, META_TLDR) {
        return summary_line(tldr);
    }
    if let Some(lead) = meta_value(r, META_LEAD) {
        return summary_line(lead);
    }
    summary_line(&r.text)
}

/// One recall line in summary form (#47): id, type, score (when
/// ranked), salience, timestamp and the record's summary (see
/// [`record_summary`]), never the whole text. Shared by the CLI and
/// the MCP server so both render summaries the same way.
pub fn record_summary_line(r: &Record, score: Option<f64>) -> String {
    let score_part = match score {
        Some(s) => format!(" score={s:.3}"),
        None => String::new(),
    };
    format!(
        "#{} [{}]{} salience={:.2} ts={} {}{}",
        r.id,
        r.rtype.name(),
        score_part,
        r.salience,
        r.timestamp,
        record_summary(r),
        display_tags(&r.tags)
    )
}

/// Warning for a too-long episode at remember time (#50): a nudge,
/// not a rejection. `None` for anything that is not an episode over
/// [`EPISODE_WARN_CHARS`] characters. Callers print it to stderr;
/// the record is still stored.
pub fn long_episode_warning(rtype: RecordType, text: &str) -> Option<String> {
    if rtype != RecordType::Episode {
        return None;
    }
    let n = text.chars().count();
    if n <= EPISODE_WARN_CHARS {
        return None;
    }
    Some(format!(
        "warning: episode is {n} chars (over {EPISODE_WARN_CHARS}); consider summarising it — `larp summarise-session` rolls a session's episodes into one summary record"
    ))
}

/// Legacy v1/v2 payload encoding (41-byte fixed header + text).
/// Only used by tests now (writers emit v3); kept so the legacy path
/// stays roundtrip-tested.
#[cfg(test)]
fn encode_record_legacy(r: &Record) -> Vec<u8> {
    let text = r.text.as_bytes();
    let mut out = Vec::with_capacity(41 + text.len());
    out.extend_from_slice(&r.id.to_le_bytes());
    out.push(r.rtype.tag());
    out.extend_from_slice(&r.timestamp.to_le_bytes());
    out.extend_from_slice(&r.salience.to_le_bytes());
    out.extend_from_slice(&r.ttl_secs.to_le_bytes());
    out.extend_from_slice(&r.supersedes.to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text);
    out
}

fn decode_record_legacy(payload: &[u8]) -> Option<Record> {
    if payload.len() < 41 {
        return None;
    }
    let id = u64::from_le_bytes(payload[0..8].try_into().ok()?);
    let rtype = RecordType::from_tag(payload[8])?;
    let timestamp = i64::from_le_bytes(payload[9..17].try_into().ok()?);
    let salience = f32::from_le_bytes(payload[17..21].try_into().ok()?);
    let ttl_secs = i64::from_le_bytes(payload[21..29].try_into().ok()?);
    let supersedes = u64::from_le_bytes(payload[29..37].try_into().ok()?);
    let text_len = u32::from_le_bytes(payload[37..41].try_into().ok()?) as usize;
    if payload.len() != 41 + text_len {
        return None;
    }
    let text = String::from_utf8(payload[41..].to_vec()).ok()?;
    Some(Record {
        id,
        rtype,
        timestamp,
        salience,
        ttl_secs,
        supersedes,
        text,
        tags: Vec::new(),
        meta: Vec::new(),
        stored_tokens: None,
        summary: None,
        cold_text: false,
        is_delta: false,
    })
}

/// v3 payload encoding (record id lives in the frame, not the payload).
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

fn decode_record_v3(payload: &[u8], id: u64) -> Option<Record> {
    let mut off = 0usize;
    let rtype = RecordType::from_tag(*payload.get(off)?)?;
    off += 1;
    let timestamp = get_svarint(payload, &mut off)?;
    let salience = f32::from_le_bytes(get_bytes(payload, &mut off, 4)?.try_into().ok()?);
    let ttl_secs = get_svarint(payload, &mut off)?;
    let supersedes = get_uvarint(payload, &mut off)?;
    let text = get_string(payload, &mut off)?;
    let tag_count = get_uvarint(payload, &mut off)? as usize;
    let mut tags = Vec::with_capacity(tag_count.min(1024));
    for _ in 0..tag_count {
        tags.push(get_string(payload, &mut off)?);
    }
    let meta_count = get_uvarint(payload, &mut off)? as usize;
    let mut meta = Vec::with_capacity(meta_count.min(1024));
    for _ in 0..meta_count {
        let k = get_string(payload, &mut off)?;
        let v = get_string(payload, &mut off)?;
        meta.push((k, v));
    }
    if off != payload.len() {
        return None;
    }
    Some(Record {
        id,
        rtype,
        timestamp,
        salience,
        ttl_secs,
        supersedes,
        text,
        tags,
        meta,
        stored_tokens: None,
        summary: None,
        cold_text: false,
        is_delta: false,
    })
}

/// Compression level by record type (#32): cold episodes get zstd 19,
/// everything else level 3. Decompression cost is level-independent
/// (measured on a natural-prose episode: 742 µs vs 789 µs per 100
/// decodes, noise), so the extra encode time is paid once at write.
/// No format change: the zstd frame header carries the level, so the
/// reader never needs it stored. "Cold" is the episode type here —
/// age-based coldness would need extra tracking.
pub fn compression_level(rtype: RecordType) -> i32 {
    match rtype {
        RecordType::Episode => 19,
        _ => 3,
    }
}

/// Compress one record payload at the record's level (#32), with the
/// file's shared dictionary when one exists (#31). Long-distance
/// matching (#39) is deliberately NOT enabled here: measured on
/// log-like, 8 MB far-apart and 16 MB far-apart corpora it is 2.8–14.5%
/// worse than plain level 3 in one-shot compression, where the window
/// already spans the input.
///
/// Test-only since v4: the writer emits v4, and the v3 compressor
/// survives only for the v3 frame encoder used by the tests below.
#[cfg(test)]
fn compress_payload(payload: &[u8], level: i32, dict: Option<&[u8]>) -> Result<Vec<u8>, String> {
    match dict {
        Some(d) => {
            let mut c =
                zstd::bulk::Compressor::with_dictionary(level, d).map_err(|e| e.to_string())?;
            c.compress(payload).map_err(|e| e.to_string())
        }
        None => zstd::bulk::compress(payload, level).map_err(|e| e.to_string()),
    }
}

/// Encode one record as a v3 frame. The payload is zstd-compressed unless
/// compression would not shrink it, in which case it is stored raw.
/// `dict` is the file's shared dictionary (#31), or None: a frame
/// compressed with a dictionary carries its dict id in the zstd header,
/// so the reader knows to load it — the `.larp` format itself is
/// unchanged (no SPEC change, no version bump).
///
/// Test-only since v4: the writer emits v4, and the v3 encoder survives
/// only for the v3 round-trip / migration tests below.
#[cfg(test)]
fn encode_frame_v3(r: &Record) -> Result<Vec<u8>, String> {
    encode_frame_v3_with(r, None)
}

#[cfg(test)]
fn encode_frame_v3_with(r: &Record, dict: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let payload = encode_record_v3(r);
    // The reader rejects any record decoding beyond MAX_RECORD_BYTES and
    // treats it as a torn tail, which hides every later record. Never
    // write a frame our own reader would refuse.
    if payload.len() as u64 > MAX_RECORD_BYTES {
        return Err(format!(
            "record is {} bytes encoded; the per-record limit is {} bytes (16 MiB)",
            payload.len(),
            MAX_RECORD_BYTES
        ));
    }
    let compressed = compress_payload(&payload, compression_level(r.rtype), dict)?;
    let (stored, flags) = if compressed.len() < payload.len() {
        (compressed, FLAG_COMPRESSED)
    } else {
        (payload, 0u8)
    };
    let mut id_bytes = Vec::new();
    put_uvarint(&mut id_bytes, r.id);
    let mut crc_data = Vec::with_capacity(id_bytes.len() + 1 + stored.len());
    crc_data.extend_from_slice(&id_bytes);
    crc_data.push(flags);
    crc_data.extend_from_slice(&stored);
    let mut out = Vec::new();
    put_uvarint(&mut out, stored.len() as u64);
    out.extend_from_slice(&crc32(&crc_data).to_le_bytes());
    out.extend_from_slice(&id_bytes);
    out.push(flags);
    out.extend_from_slice(&stored);
    Ok(out)
}

/// Total bytes all compressed records of one file may decompress to
/// (LARP-05). The per-record cap alone allowed a ~1 MB hostile file to
/// decode to tens of GB. Exceeding it is an error, not a torn tail: treating
/// it as torn would make the next append truncate valid data.
pub const MAX_TOTAL_DECODED_BYTES: u64 = 256 * 1024 * 1024;

fn decoded_budget_error() -> String {
    format!(
        "file decompresses to more than {} MiB in total; refusing to load it",
        MAX_TOTAL_DECODED_BYTES / (1024 * 1024)
    )
}

/// Sibling path of a file's shared dictionary: `memory.larp` ->
/// `memory.larp.dict` (#31).
pub fn dict_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".dict");
    PathBuf::from(s)
}

/// Size of a trained per-file dictionary (#31), in bytes. MEASURED, not
/// tuned by feel: a 512-byte dictionary wins on both the file's own
/// vocabulary (54.4% of plain zstd at level 3 on held-out records from
/// the same distribution) and on clearly different vocabularies
/// (87.5% on cooking/gardening/sailing text, 90.7% on medical/legal
/// text). A 1 KiB dictionary wins bigger on the file's own text
/// (~19% of plain) but LOSES on held-out text (~117% of plain) — the
/// longer file-specific substrings mislead the matcher on foreign
/// text — so the small dictionary is the one that ships.
pub const DICT_SIZE: usize = 512;

/// Minimum total record-payload bytes a file needs before a dictionary
/// can be trained from it (#31).
pub const DICT_MIN_SAMPLE_BYTES: usize = 8192;

/// zstd dictionary magic, little-endian (0xEC30A437).
const ZSTD_DICT_MAGIC: [u8; 4] = [0x37, 0xA4, 0x30, 0xEC];

/// Load the file's shared dictionary sidecar (#31), when it exists and
/// parses as a zstd dictionary. A missing or unparsable sidecar loads
/// as None, so files without a dictionary read and write exactly as
/// before.
///
/// NOTE the asymmetry with the `.vec` sidecar: the `.vec` is a
/// rebuildable cache, but the `.dict` is load-bearing — a frame
/// compressed with a dictionary needs that dictionary to decode. Keep
/// the `.dict` next to the `.larp` file; `larp dict --force` retrains
/// only with a save-first backup and a full rewrite, so no frame is
/// ever left pointing at a dictionary that no longer exists.
pub fn load_dict(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(dict_path(path)).ok()?;
    if bytes.len() < 4 || bytes[..4] != ZSTD_DICT_MAGIC {
        return None;
    }
    // A magic prefix alone is not a dictionary: refuse bytes zstd
    // itself cannot load, so a corrupt sidecar degrades to "no dict"
    // instead of breaking every later read.
    zstd::dict::DecoderDictionary::try_copy(&bytes).ok()?;
    Some(bytes)
}

/// Result of training a per-file dictionary (#31).
pub struct DictReport {
    /// Dictionary bytes written.
    pub dict_bytes: usize,
    /// Records the dictionary was trained on.
    pub records: usize,
    /// Total sample (record payload) bytes trained on.
    pub sample_bytes: usize,
    /// True when an existing dictionary was replaced and the file was
    /// rewritten so every frame matches the new dictionary.
    pub rewritten: bool,
    /// Save-first backup of the `.larp` file before a rewrite, if any.
    pub backup: Option<PathBuf>,
}

/// Train a shared zstd dictionary from the file's own records (#31)
/// and store it as the `<file>.dict` sidecar. New records are then
/// compressed with it; files without a dictionary keep working
/// exactly as before, and existing frames are left untouched.
///
/// The dictionary is trained on the file's own record payloads, so
/// the vocabulary it learns IS the file's vocabulary — the held-out
/// penalty that killed the v1.2 static dictionary does not apply to
/// records from the same distribution, and the 512-byte cap keeps it
/// winning even on foreign vocabulary (see [`DICT_SIZE`]).
///
/// Retraining over an existing dictionary (`force`) rewrites the whole
/// file so every frame matches the new dictionary: old frames would
/// otherwise point at a dictionary that no longer exists. The old
/// `.larp` and old `.dict` are saved first (`<file>.pre-dict-<ts>`,
/// `<file>.dict-backup-<ts>`), and the rewrite is verified by
/// re-reading the file before success is reported. The two-file
/// update is not crash-atomic — a crash between the dictionary write
/// and the file rewrite leaves the backups as the recovery path —
/// which is why retraining is an explicit `--force`, never automatic.
pub fn train_dict(path: &Path, force: bool) -> Result<DictReport, String> {
    let data = read_file(path)?;
    if data.records.is_empty() {
        return Err("no records to train a dictionary from".to_string());
    }
    let mut samples = Vec::new();
    let mut sizes = Vec::with_capacity(data.records.len());
    if data.version == 4 {
        // v4 payloads (presence-flag frames, tag bitmaps, delta
        // middles) — the dictionary must train on what v4 blocks
        // actually contain, not on v3 payloads. The tag table is
        // rebuilt first-seen over the records, as the writer does.
        let mut tags: Vec<String> = Vec::new();
        for r in &data.records {
            for t in &r.tags {
                if !tags.contains(t) {
                    tags.push(t.clone());
                }
            }
        }
        let by_id: HashMap<u64, &Record> = data.records.iter().map(|r| (r.id, r)).collect();
        for r in &data.records {
            let base = if r.rtype == RecordType::Correction && r.supersedes != 0 {
                by_id.get(&r.supersedes).map(|b| b.text.as_str())
            } else {
                None
            };
            let enc = crate::v4::encode_record_v4(r, &tags, base)?;
            let payload = crate::v4::frame_payload(&enc.frame)
                .ok_or_else(|| "bad v4 frame while sampling".to_string())?;
            sizes.push(payload.len());
            samples.extend_from_slice(payload);
            // A split record's full text lives in the cold-text
            // segment (a block like any other); include it so the
            // dictionary covers those bytes too.
            if let Some((_, text)) = &enc.text_entry {
                let entry = crate::v4::encode_text_entry(r.id, text);
                sizes.push(entry.len());
                samples.extend_from_slice(&entry);
            }
        }
    } else {
        for r in &data.records {
            let payload = encode_record_v3(r);
            sizes.push(payload.len());
            samples.extend_from_slice(&payload);
        }
    }
    let sample_bytes = samples.len();
    if sample_bytes < DICT_MIN_SAMPLE_BYTES {
        return Err(format!(
            "not enough record text to train a dictionary: {sample_bytes} bytes, need at least {DICT_MIN_SAMPLE_BYTES}"
        ));
    }
    let mut dict_buf = vec![0u8; DICT_SIZE];
    let trained = zstd::zstd_safe::train_from_buffer(&mut dict_buf, &samples, &sizes)
        .map_err(|e| format!("dictionary training failed: {e}"))?;
    let dict = dict_buf[..trained].to_vec();
    let existing = load_dict(path);
    if existing.is_some() && !force {
        return Err(
            "a dictionary already exists for this file; use --force to retrain (rewrites the file with a save-first backup)".to_string(),
        );
    }
    let mut backup = None;
    let mut rewritten = false;
    if existing.is_some() {
        let old_larp = std::fs::read(path).map_err(|e| e.to_string())?;
        let pre_dict = save_sibling_backup(path, "pre-dict", &old_larp)?;
        let old_dict = std::fs::read(dict_path(path)).map_err(|e| e.to_string())?;
        let dict_backup = save_sibling_backup(path, "dict-backup", &old_dict)?;
        backup = Some(pre_dict);
        write_bytes_atomic(&dict_path(path), &dict)?;
        write_file(path, &data.records)?;
        // Verify the rewrite decodes with the new dictionary before
        // reporting success; on failure restore the backups.
        match read_file(path) {
            Ok(check) if check.records.len() == data.records.len() => {
                rewritten = true;
            }
            _ => {
                if let Some(b) = &backup {
                    let _ = std::fs::copy(b, path);
                    let _ = std::fs::copy(&dict_backup, dict_path(path));
                }
                return Err(
                    "rewrite with the new dictionary failed verification; backups restored"
                        .to_string(),
                );
            }
        }
    } else {
        write_bytes_atomic(&dict_path(path), &dict)?;
    }
    Ok(DictReport {
        dict_bytes: trained,
        records: data.records.len(),
        sample_bytes,
        rewritten,
        backup,
    })
}

fn decompress_capped(data: &[u8]) -> Option<Vec<u8>> {
    decompress_capped_with(data, None)
}

/// As [`decompress_capped`], but with the file's shared dictionary (#31)
/// when one exists. A frame compressed without a dictionary ignores the
/// loaded dictionary (the zstd header carries no dict id for it), so
/// passing the dict for every v3 frame is safe; a frame compressed WITH
/// a dictionary fails without it, which the caller treats as torn.
fn decompress_capped_with(data: &[u8], dict: Option<&[u8]>) -> Option<Vec<u8>> {
    // `with_dictionary` with an empty dictionary is the plain decoder
    // (an empty dict means "no dictionary"), and it keeps both arms the
    // same type — `Decoder::new` wraps the reader in a BufReader and
    // `with_dictionary` does not.
    let decoder =
        zstd::stream::Decoder::with_dictionary(std::io::Cursor::new(data), dict.unwrap_or(&[]))
            .ok()?;
    let mut out = Vec::new();
    decoder
        .take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut out)
        .ok()?;
    if out.len() as u64 > MAX_RECORD_BYTES {
        return None;
    }
    Some(out)
}

/// One block a v4 read skipped (#87): its file offset, byte length
/// (header + stored bytes) and why. The bytes are saved to a
/// `<file>.torn-<ts>-blk<offset>` file first (see [`FileData::torn_saved`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedBlock {
    pub offset: u64,
    pub len: u32,
    pub reason: String,
}

/// Options for [`read_file_with`]. The defaults (both false) are the
/// historic `read_file` behaviour: hot records, full texts.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadOptions {
    /// v4: include records from cold-archive segments, returned in
    /// [`FileData::cold`] (and counted in `cold_records` either way).
    pub include_cold: bool,
    /// v4: summary-only read (#83) — never opens full-text segments,
    /// so recall never decompresses the cold text. Records whose full
    /// text was not loaded come back with `cold_text: true` and
    /// `text` holding the inline summary.
    pub summaries_only: bool,
}

pub struct FileData {
    pub version: u16,
    pub records: Vec<Record>,
    /// True when a trailing partial/corrupt frame was found and ignored.
    pub torn: bool,
    /// Byte offset just past the last valid frame (== file length when
    /// not torn). Appends truncate back to this offset when torn is true.
    pub good_len: usize,
    /// v4: records from cold-archive segments, only when read with
    /// `include_cold` (empty otherwise — cold records never leak into
    /// `records`, so default recall never sees them).
    pub cold: Vec<Record>,
    /// v4: blocks skipped for a bad CRC or undecodable frames (#87).
    pub skipped_blocks: Vec<SkippedBlock>,
    /// v4: records in cold-archive segments, whether or not they were
    /// read (from the manifest's record counts).
    pub cold_records: usize,
    /// v4: segments adopted by scanning past the manifest's coverage
    /// (a crash between the segment write and the manifest update).
    pub recovered_segments: usize,
    /// v4: true when the manifest failed its CRC/length check and was
    /// rebuilt by scanning segment headers.
    pub manifest_torn: bool,
    /// v4: where skipped blocks' bytes were saved on this read
    /// (`<file>.torn-<ts>-blk<offset>`, one per skipped block).
    pub torn_saved: Vec<PathBuf>,
    /// v4: segments in the file (manifest entries plus adopted ones).
    pub segments: usize,
}

/// Read all records from a file. Accepts format v1 (raw payloads), v2
/// (zstd payloads), v3 (varint frames, compressed or raw payloads) and
/// v4 (block-compressed segments, see SPEC.md). Hot records only, full
/// texts — the historic behaviour; see [`read_file_with`] for the v4
/// cold/summary options.
pub fn read_file(path: &Path) -> Result<FileData, String> {
    read_file_with(path, ReadOptions::default())
}

/// As [`read_file`], with the v4 options from [`ReadOptions`]
/// (cold-archive segments, summary-only reads). On v1/v2/v3 files the
/// options are inert (there are no cold segments and no split texts).
pub fn read_file_with(path: &Path, opts: ReadOptions) -> Result<FileData, String> {
    let mut bytes = Vec::new();
    match File::open(path) {
        Ok(mut f) => {
            f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(FileData {
                version: FORMAT_VERSION,
                records: Vec::new(),
                torn: false,
                good_len: 0,
                cold: Vec::new(),
                skipped_blocks: Vec::new(),
                cold_records: 0,
                recovered_segments: 0,
                manifest_torn: false,
                torn_saved: Vec::new(),
                segments: 0,
            });
        }
        Err(e) => return Err(e.to_string()),
    }
    if bytes.is_empty() {
        return Ok(FileData {
            version: FORMAT_VERSION,
            records: Vec::new(),
            torn: false,
            good_len: 0,
            cold: Vec::new(),
            skipped_blocks: Vec::new(),
            cold_records: 0,
            recovered_segments: 0,
            manifest_torn: false,
            torn_saved: Vec::new(),
            segments: 0,
        });
    }
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Err("not a .larp file (bad magic)".to_string());
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version == 4 {
        return crate::v4::read_v4(path, &bytes, opts);
    }
    if !(MIN_READER_VERSION..=3).contains(&version) {
        return Err(format!("unsupported .larp format version: {version}"));
    }
    // The file's shared dictionary (#31), when one exists: v3 frames
    // compressed with it need it to decode. A missing or unparsable
    // sidecar loads as None, so files without a dict read exactly as
    // before — but a dict-compressed frame whose dict is gone reads as
    // torn, which is why `larp dict` retrains only with a save-first
    // backup and a rewrite (see `train_dict`).
    let dict = load_dict(path);
    let mut records = Vec::new();
    let mut torn = false;
    let mut off = 8usize;
    let mut good_len = 8usize;
    let mut decoded_total: u64 = 0;
    if version == 3 {
        while off < bytes.len() {
            let mut p = off;
            let len = match get_uvarint(&bytes, &mut p) {
                Some(v) => v as usize,
                None => {
                    torn = true;
                    break;
                }
            };
            if bytes.len() - p < 4 {
                torn = true;
                break;
            }
            let crc = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 4;
            let id_start = p;
            let id = match get_uvarint(&bytes, &mut p) {
                Some(v) => v,
                None => {
                    torn = true;
                    break;
                }
            };
            let flags = match bytes.get(p) {
                Some(b) => *b,
                None => {
                    torn = true;
                    break;
                }
            };
            p += 1;
            if flags & !FLAG_COMPRESSED != 0 {
                torn = true;
                break;
            }
            if bytes.len() - p < len {
                torn = true;
                break;
            }
            let stored = &bytes[p..p + len];
            let mut crc_data = Vec::with_capacity((p - id_start) + 1 + len);
            crc_data.extend_from_slice(&bytes[id_start..p - 1]);
            crc_data.push(flags);
            crc_data.extend_from_slice(stored);
            if crc32(&crc_data) != crc {
                torn = true;
                break;
            }
            let payload = if flags & FLAG_COMPRESSED != 0 {
                match decompress_capped_with(stored, dict.as_deref()) {
                    Some(p) => {
                        decoded_total = decoded_total.saturating_add(p.len() as u64);
                        if decoded_total > MAX_TOTAL_DECODED_BYTES {
                            return Err(decoded_budget_error());
                        }
                        p
                    }
                    None => {
                        torn = true;
                        break;
                    }
                }
            } else {
                stored.to_vec()
            };
            match decode_record_v3(&payload, id) {
                Some(r) => records.push(r),
                None => {
                    torn = true;
                    break;
                }
            }
            off = p + len;
            good_len = off;
        }
    } else {
        while off < bytes.len() {
            if bytes.len() - off < 8 {
                torn = true;
                break;
            }
            let len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            if bytes.len() - off - 8 < len {
                torn = true;
                break;
            }
            let stored = &bytes[off + 8..off + 8 + len];
            if crc32(stored) != crc {
                torn = true;
                break;
            }
            let payload = if version == 1 {
                stored.to_vec()
            } else {
                match decompress_capped(stored) {
                    Some(p) => {
                        decoded_total = decoded_total.saturating_add(p.len() as u64);
                        if decoded_total > MAX_TOTAL_DECODED_BYTES {
                            return Err(decoded_budget_error());
                        }
                        p
                    }
                    None => {
                        torn = true;
                        break;
                    }
                }
            };
            match decode_record_legacy(&payload) {
                Some(r) => records.push(r),
                None => {
                    torn = true;
                    break;
                }
            }
            off += 8 + len;
            good_len = off;
        }
    }
    Ok(FileData {
        version,
        records,
        torn,
        good_len,
        cold: Vec::new(),
        skipped_blocks: Vec::new(),
        cold_records: 0,
        recovered_segments: 0,
        manifest_torn: false,
        torn_saved: Vec::new(),
        segments: 0,
    })
}

/// The id after `max_id`, or an error once the id space is exhausted
/// (a hostile or hand-edited file can hold id u64::MAX).
fn next_record_id(max_id: u64) -> Result<u64, String> {
    max_id
        .checked_add(1)
        .ok_or_else(|| "record id space exhausted (an id is u64::MAX)".to_string())
}

// ---------- Durable, locked writes ----------

/// Sibling lock file for a data file: `memory.larp` -> `memory.larp.lock`.
/// The lock file is created on first mutation and left behind (empty);
/// it is never read as data.
fn lock_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".lock");
    PathBuf::from(s)
}

/// An advisory exclusive lock held for one mutation. Dropping it unlocks
/// (and closing the fd would too). The guard owns the lock file, so there
/// is no leak even in a long-lived server process doing many mutations.
struct LockGuard(File);

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.0);
    }
}

/// Take the advisory exclusive lock for one mutation. Blocking: a second
/// writer waits instead of interleaving. Callers must hold the guard for
/// the whole mutation.
fn acquire_lock(path: &Path) -> Result<LockGuard, String> {
    use fs2::FileExt;
    let f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(lock_path(path))
        .map_err(|e| e.to_string())?;
    f.lock_exclusive().map_err(|e| e.to_string())?;
    Ok(LockGuard(f))
}

/// Create the temp file for an atomic rewrite. A stale file or link at
/// that name (a crashed earlier run with the same pid, or one planted by
/// another user in a shared directory) is removed, never written through:
/// `create_new` (O_EXCL) fails instead of following a symlink or hard link,
/// so nobody can make larp overwrite another file. New files are 0600 on
/// Unix, since memories are personal data.
fn create_private_tmp(tmp: &Path) -> Result<File, String> {
    let _ = std::fs::remove_file(tmp);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(tmp).map_err(|e| e.to_string())
}

/// Write bytes atomically: temp file in the same directory, fsync, rename
/// over the original, best-effort directory fsync so the rename survives
/// a crash. A crash mid-write leaves the old file intact.
fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let dir: PathBuf = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("larp"),
        std::process::id()
    );
    let tmp = dir.join(tmp_name);
    let result = (|| -> Result<(), String> {
        let mut f = create_private_tmp(&tmp)?;
        // A rewrite keeps the permissions the user gave the original file
        // (rename would otherwise replace e.g. 0600 with the default mode).
        #[cfg(unix)]
        {
            if let Ok(meta) = std::fs::metadata(path) {
                f.set_permissions(meta.permissions())
                    .map_err(|e| e.to_string())?;
            }
        }
        f.write_all(bytes).map_err(|e| e.to_string())?;
        f.sync_data().map_err(|e| e.to_string())?;
        drop(f);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    } else if let Ok(d) = File::open(&dir) {
        let _ = d.sync_all();
    }
    result
}

/// Rewrite the whole file in v3 format with exactly these records.
/// Locked: callers must not hold the lock already (see write_file_inner).
pub fn write_file(path: &Path, records: &[Record]) -> Result<(), String> {
    let _guard = acquire_lock(path)?;
    write_file_inner(path, records)
}

/// Rewrite the whole file in v4 format with exactly these records.
/// Locked: callers must not hold the lock already (see write_file_inner).
/// Cold records and in-file vectors from the existing file are
/// preserved (vectors filtered to the surviving ids), so a rewrite
/// never drops the cold archive or the index.
fn write_file_inner(path: &Path, records: &[Record]) -> Result<(), String> {
    let (cold, vectors) = preserved_parts(path, records, &[])?;
    let dict = load_dict(path);
    let bytes = crate::v4::build_file_bytes(records, &cold, vectors.as_ref(), 0, dict.as_deref())?;
    write_bytes_atomic(path, &bytes)
}

/// Rewrite the whole file in v4 with exactly these hot records and
/// these cold records (#90). Vectors from the existing file are
/// preserved, filtered to the surviving ids.
fn write_file_split(path: &Path, hot: &[Record], cold: &[Record]) -> Result<(), String> {
    let (_, vectors) = preserved_parts(path, hot, cold)?;
    let dict = load_dict(path);
    let bytes = crate::v4::build_file_bytes(hot, cold, vectors.as_ref(), 0, dict.as_deref())?;
    write_bytes_atomic(path, &bytes)
}

/// Cold records + in-file vectors to carry across a whole-file
/// rewrite: the existing file's cold records (empty for v1–v3), and
/// its vectors — in-file for v4, or the `.vec` sidecar folded in for
/// v1–v3 (the stale `.vec` stays on disk, ignored afterwards) —
/// filtered to the ids that survive the rewrite. The surviving
/// vectors' `source_count` is reset to the hot record count, which
/// is what the index-freshness check compares against.
fn preserved_parts(
    path: &Path,
    hot: &[Record],
    cold: &[Record],
) -> Result<(Vec<Record>, Option<crate::sidecar::Sidecar>), String> {
    let existing = read_file_with(
        path,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )?;
    let mut vectors = crate::v4::read_vectors(path)
        .ok()
        .flatten()
        .or_else(|| crate::v4::fold_sidecar(path));
    if let Some(sc) = &mut vectors {
        let keep: HashSet<u64> = hot
            .iter()
            .map(|r| r.id)
            .chain(cold.iter().map(|r| r.id))
            .collect();
        sc.vectors.retain(|id, _| keep.contains(id));
        sc.header.source_count = hot.len() as u64;
        if sc.vectors.is_empty() {
            vectors = None;
        }
    }
    Ok((existing.cold, vectors))
}

/// Append a record, assigning the next id. Creates the file (with header)
/// if it does not exist yet. Appending to a v1/v2/v3 file migrates the whole
/// file to v4 (a torn tail, if any, is dropped — it was already
/// unrecoverable — and an existing `.vec` sidecar is folded into the
/// file). A torn v4 tail is truncated to the last good segment first, so
/// the new record is reachable and ids never repeat.
/// Rejects non-finite salience and blank text: both used to corrupt
/// later reads (NaN salience crashed recall's sort).
/// The text is normalised first (see [`normalise_text`]), so both the
/// CLI and MCP store the same canonical form.
pub fn append_record(path: &Path, mut record: Record) -> Result<u64, String> {
    if !record.salience.is_finite() {
        return Err("salience must be finite (not NaN or infinite)".to_string());
    }
    record.text = normalise_text(&record.text);
    if record.text.trim().is_empty() {
        return Err("append needs text".to_string());
    }
    // #41/#46: long records carry their lead / TL;DR in metadata, so
    // recall can show the summary and `get` still returns the full text.
    add_summary_meta(&mut record);
    let _guard = acquire_lock(path)?;
    append_inner(path, record)
}

fn append_inner(path: &Path, mut record: Record) -> Result<u64, String> {
    let raw = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e.to_string()),
    };
    if raw.is_empty() {
        return crate::v4::append_v4(path, record);
    }
    if raw.len() < 8 || &raw[0..4] != MAGIC {
        return Err("not a .larp file (bad magic)".to_string());
    }
    let version = u16::from_le_bytes(raw[4..6].try_into().unwrap());
    if !(MIN_READER_VERSION..=FORMAT_VERSION).contains(&version) {
        return Err(format!("unsupported .larp format version: {version}"));
    }
    if version == 4 {
        return crate::v4::append_v4(path, record);
    }
    // v1/v2/v3: full read, then rewrite everything as v4 (torn tail
    // dropped, after saving it next to the file; an existing `.vec`
    // sidecar is folded into the file by `write_file_inner`).
    let data = read_file(path)?;
    if data.torn && data.good_len < raw.len() {
        save_removed_tail(path, &raw[data.good_len..])?;
    }
    let next_id = next_record_id(data.records.iter().map(|r| r.id).max().unwrap_or(0))?;
    record.id = next_id;
    let mut all = data.records;
    all.push(record);
    write_file_inner(path, &all)?;
    Ok(next_id)
}

// ---------- Liveness (with forget-of-forget revival) ----------

/// Records that are currently live: not expired, and not superseded by a
/// live correction record.
///
/// Supersession is evaluated by parity along each chain: a correction
/// supersedes its target, but if that correction is itself superseded
/// (e.g. forgotten), the target revives. So forgetting a correction
/// undoes the forget. Expired corrections stop superseding too.
pub fn live_records(records: &[Record], now: i64) -> Vec<&Record> {
    // victim id -> killer (correction) ids.
    let mut killers: HashMap<u64, Vec<u64>> = HashMap::new();
    for r in records {
        if r.rtype == RecordType::Correction && r.supersedes != 0 {
            killers.entry(r.supersedes).or_default().push(r.id);
        }
    }
    let is_live = |id: u64, live: &HashSet<u64>| -> bool {
        killers
            .get(&id)
            .map(|ks| ks.iter().all(|k| !live.contains(k)))
            .unwrap_or(true)
    };
    // Fast path: killers normally have higher ids than their victims, so
    // one descending pass decides every record.
    let mut live: HashSet<u64> = HashSet::new();
    let mut killed_by_live: HashSet<u64> = HashSet::new();
    let mut sorted: Vec<&Record> = records.iter().collect();
    sorted.sort_by_key(|r| std::cmp::Reverse(r.id));
    for r in &sorted {
        if !r.expired(now) && !killed_by_live.contains(&r.id) {
            live.insert(r.id);
            if r.rtype == RecordType::Correction && r.supersedes != 0 {
                killed_by_live.insert(r.supersedes);
            }
        }
    }
    // Verify; if any record disagrees (forward references from imports),
    // iterate to the fixpoint. Cyclic supersession can only come from
    // hand-crafted files; the loop is capped and the last iterate wins,
    // deterministically, and the records stay in the file either way.
    let mut verified = true;
    for r in records {
        let expected = !r.expired(now) && is_live(r.id, &live);
        if expected != live.contains(&r.id) {
            verified = false;
            break;
        }
    }
    if !verified {
        let mut cur: HashSet<u64> = records
            .iter()
            .filter(|r| !r.expired(now))
            .map(|r| r.id)
            .collect();
        for _ in 0..=records.len() {
            let next: HashSet<u64> = records
                .iter()
                .filter(|r| !r.expired(now) && is_live(r.id, &cur))
                .map(|r| r.id)
                .collect();
            if next == cur {
                break;
            }
            cur = next;
        }
        live = cur;
    }
    records.iter().filter(|r| live.contains(&r.id)).collect()
}

/// Live records minus forget markers and merge pointers: the memories
/// a reader should see. Search, recall, list and stats use this;
/// liveness itself still counts the markers (see [`live_records`]).
/// Merge pointers (#23/#24) are hidden the same way forget markers
/// are: they carry no knowledge, only a pointer to the survivor.
/// Records whose EFFECTIVE salience (#72: stored salience after the
/// per-type age decay) is below the floor (#54, [`SALIENCE_FLOOR`])
/// are hidden too: a record stored under 0.2 is a dreg, and a record
/// decayed under 0.2 is stale — neither is worth spending recall
/// budget on. `get` does NOT use this — an explicit id fetch still
/// returns a below-floor record.
pub fn visible_records(records: &[Record], now: i64) -> Vec<&Record> {
    live_records(records, now)
        .into_iter()
        .filter(|r| !r.is_forget_marker() && !r.is_merge_pointer())
        .filter(|r| effective_salience(r, now) >= SALIENCE_FLOOR as f64)
        .collect()
}

/// Which records a search or recall may return. The default matches
/// everything visible.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    /// Only records carrying this tag.
    pub tag: Option<String>,
    /// Only records of these types; empty means every type.
    pub types: Vec<RecordType>,
    /// Never records of these types (#13); exclusion wins over
    /// `types` — an excluded type is removed before ranking and never
    /// reaches the budget.
    pub exclude_types: Vec<RecordType>,
    /// Never records carrying any of these tags (#13).
    pub exclude_tags: Vec<String>,
}

impl Filter {
    pub fn tag(tag: Option<&str>) -> Filter {
        Filter {
            tag: tag.map(|t| t.to_string()),
            types: Vec::new(),
            exclude_types: Vec::new(),
            exclude_tags: Vec::new(),
        }
    }

    pub fn matches(&self, r: &Record) -> bool {
        if self.exclude_types.contains(&r.rtype) {
            return false;
        }
        if self
            .exclude_tags
            .iter()
            .any(|t| r.tags.iter().any(|x| x == t))
        {
            return false;
        }
        self.tag
            .as_deref()
            .map(|t| r.tags.iter().any(|x| x == t))
            .unwrap_or(true)
            && (self.types.is_empty() || self.types.contains(&r.rtype))
    }
}

/// Options for [`recall_with`].
#[derive(Debug, Clone, Default)]
pub struct RecallOptions {
    pub filter: Filter,
    /// Show at most this many characters of each record (the rest is
    /// replaced by a marker, see [`display_text`]) and budget tokens for
    /// the capped length, so one long record cannot use the whole budget.
    /// The cap each record actually gets is rank- and type-scaled
    /// (see [`effective_cap`]).
    pub max_record_chars: Option<usize>,
    /// Rank by score ÷ tokens instead of raw score (#3, opt-in). The
    /// denominator is the flat-cap estimate; the rank-scaled cap (#1)
    /// depends on the final rank, so it cannot feed the sort.
    pub value_density: bool,
    /// Stop filling before the first record below this score (#5,
    /// opt-in; `None` means no floor, today's behaviour). Records are
    /// ranked, so everything after the first below-floor record is
    /// below it too.
    pub score_floor: Option<f64>,
    /// How a capped record is cut (#7); `Head` is today's behaviour.
    pub truncate: TruncateMode,
    /// Drop a picked tail record whose query terms are all covered by
    /// higher picked records (#10, opt-in). Default-on was tried and
    /// reverted: with it on, a plain two-record recall for one shared
    /// term loses its second record, so the flag stays opt-in.
    pub prune: bool,
    /// Multiply non-episode records' ranking scores by a recency factor
    /// (#12, opt-in; see [`recency_factor`]). Episodes are skipped:
    /// their recency already lives in the type decay, and applying both
    /// would double-count it.
    pub recency_boost: bool,
    /// Re-order the picked records by maximal marginal relevance (#14,
    /// opt-in): at each step the remaining record maximising
    /// `lambda * score - (1 - lambda) * max Jaccard similarity to an
    /// already-picked record` comes next, so near-duplicates stop
    /// sitting next to each other. Scores are normalised by the top
    /// picked score first, so the two terms are on the same 0–1 scale.
    pub mmr: bool,
    /// The MMR trade-off (#14): 1.0 is pure relevance, 0.0 is pure
    /// diversity. Default 0.65.
    pub mmr_lambda: f64,
    /// Return only the best ≤256-token chunk of a long record (#15,
    /// opt-in; see [`split_chunks`] and [`best_chunk`]). The budget
    /// counts only the chunk's tokens. `get` still returns the whole
    /// record.
    pub chunk: bool,
    /// Ids of pinned records (#19): the most-returned records from the
    /// ledger (see [`top_returned_ids`]). Empty means no pinning.
    /// Pinned records get a score boost ([`PIN_BOOST`]) and the fill
    /// stops early once the pinned records picked so far cover every
    /// query term (same "covered" definition as `prune_covered`).
    pub pin_ids: Vec<u64>,
}

/// Score multiplier for pinned records (#19): modest, so a pinned
/// record outranks near-ties but a clearly more relevant record still
/// wins.
pub const PIN_BOOST: f64 = 1.25;

/// Max tokens in one chunk (#15), matching the embedder's chunk size
/// (see `embed::MAX_TOKENS_PER_CHUNK`).
pub const CHUNK_MAX_TOKENS: usize = 256;

/// Default MMR lambda (#14).
pub const MMR_LAMBDA_DEFAULT: f64 = 0.65;

/// Max records picked, by query word count (#20): a 1–2 word query
/// needs at most 3 records, 3–6 words at most 5, longer queries are
/// capped by the token budget alone. An empty query has no terms to
/// rank by, so it is uncapped — it is a "show me everything" recall,
/// not a short query.
pub fn query_record_cap(query: &str) -> Option<usize> {
    match tokenize(query).len() {
        0 => None,
        1..=2 => Some(3),
        3..=6 => Some(5),
        _ => None,
    }
}

/// Word-set Jaccard similarity of two texts: |A ∩ B| / |A ∪ B| over
/// the lowercased word sets ([`tokenize`]). The same measure
/// [`find_duplicate`] uses for its ≥0.9 near-duplicate rule, and MMR
/// (#14) uses for redundancy. 1.0 for two empty texts, 0.0 when only
/// one is empty.
pub fn word_set_jaccard(a: &str, b: &str) -> f64 {
    let words_a = tokenize(a);
    let words_b = tokenize(b);
    let set_a: HashSet<&str> = words_a.iter().map(|s| s.as_str()).collect();
    let set_b: HashSet<&str> = words_b.iter().map(|s| s.as_str()).collect();
    let union = set_a.union(&set_b).count();
    if union == 0 {
        return 1.0;
    }
    set_a.intersection(&set_b).count() as f64 / union as f64
}

/// Greedy MMR re-ordering (#14) of already-picked records: the first
/// record stays first (it is the best match); each next record is the
/// remaining one maximising lambda times its normalised score minus
/// (1 - lambda) times its max Jaccard similarity to an already-picked
/// record, where scores are normalised by the top picked score. The set
/// is unchanged — only the order moves, so the budget tally is
/// untouched. The sort is stable, so equal MMR values keep their fill
/// order.
pub fn mmr_reorder(mut picked: Vec<Scored<'_>>, lambda: f64) -> Vec<Scored<'_>> {
    if picked.len() < 2 {
        return picked;
    }
    let top = picked
        .iter()
        .map(|s| s.score)
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut ordered: Vec<Scored> = Vec::with_capacity(picked.len());
    let mut rest = std::mem::take(&mut picked);
    // The top record first, by definition: its normalised score is 1.0
    // and its redundancy is 0.
    ordered.push(rest.remove(0));
    while !rest.is_empty() {
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, s) in rest.iter().enumerate() {
            let relevance = lambda * (s.score / top);
            let redundancy = ordered
                .iter()
                .map(|p| word_set_jaccard(&s.record.text, &p.record.text))
                .fold(0.0f64, f64::max);
            let val = relevance - (1.0 - lambda) * redundancy;
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }
        ordered.push(rest.remove(best_idx));
    }
    ordered
}

// ---------- Ranking: whole-word BM25 + salience + type-based decay ----------

/// Split text into lowercase alphanumeric words. Matching is whole-word:
/// "rust" no longer matches "trust" or "frustrated".
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Word spans of a text (alphanumeric runs), borrowed, no allocation.
/// Query terms are pre-lowercased, so matching is case-insensitive here
/// instead of lowercasing every document. ASCII text (the common case)
/// takes the byte-table fast path; only non-ASCII text pays for Unicode
/// alphanumeric checks.
fn word_spans(text: &str) -> impl Iterator<Item = &str> {
    let pred: fn(char) -> bool = if text.is_ascii() {
        |c| !c.is_ascii_alphanumeric()
    } else {
        |c| !c.is_alphanumeric()
    };
    text.split(pred).filter(|s| !s.is_empty())
}

/// Case-insensitive span match against a lowercase query term. ASCII
/// spans compare without allocating; only non-ASCII spans are folded.
fn span_matches(span: &str, term: &str) -> bool {
    if span.is_ascii() {
        span.eq_ignore_ascii_case(term)
    } else {
        span.to_lowercase() == term
    }
}

// ---------- Zero-allocation ASCII Porter Stemmer ----------

const MAX_STEM_WORD: usize = 64;

fn is_cons(b: &[u8], i: usize) -> bool {
    match b[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_cons(b, i - 1),
        _ => true,
    }
}

/// Number of VC (vowel-consonant) transitions in `b[..end]`.
fn measure(b: &[u8], end: usize) -> usize {
    let mut m = 0usize;
    let mut i = 0usize;
    while i < end && is_cons(b, i) {
        i += 1;
    }
    while i < end {
        while i < end && !is_cons(b, i) {
            i += 1;
        }
        if i >= end {
            break;
        }
        while i < end && is_cons(b, i) {
            i += 1;
        }
        m += 1;
    }
    m
}

fn has_vowel(b: &[u8], end: usize) -> bool {
    (0..end).any(|i| !is_cons(b, i))
}

fn ends_double_cons(b: &[u8], end: usize) -> bool {
    end >= 2 && b[end - 1] == b[end - 2] && is_cons(b, end - 1)
}

fn is_cvc(b: &[u8], end: usize) -> bool {
    end >= 3
        && is_cons(b, end - 1)
        && !is_cons(b, end - 2)
        && is_cons(b, end - 3)
        && !matches!(b[end - 1], b'w' | b'x' | b'y')
}

fn ends_with(b: &[u8], end: usize, suf: &[u8]) -> bool {
    end >= suf.len() && &b[end - suf.len()..end] == suf
}

fn replace_suffix(b: &mut [u8], end: &mut usize, suf_len: usize, rep: &[u8]) {
    let stem_len = *end - suf_len;
    b[stem_len..stem_len + rep.len()].copy_from_slice(rep);
    *end = stem_len + rep.len();
}

fn porter_step1ab(b: &mut [u8], end: &mut usize) {
    if ends_with(b, *end, b"sses") {
        *end -= 2;
    } else if ends_with(b, *end, b"ies") {
        replace_suffix(b, end, 3, b"i");
    } else if !ends_with(b, *end, b"ss") && ends_with(b, *end, b"s") {
        *end -= 1;
    }
    let mut second_or_third = false;
    if ends_with(b, *end, b"eed") {
        if measure(b, *end - 3) > 0 {
            *end -= 1;
        }
    } else if ends_with(b, *end, b"ed") && has_vowel(b, *end - 2) {
        *end -= 2;
        second_or_third = true;
    } else if ends_with(b, *end, b"ing") && has_vowel(b, *end - 3) {
        *end -= 3;
        second_or_third = true;
    }
    if second_or_third {
        if ends_with(b, *end, b"at") || ends_with(b, *end, b"bl") || ends_with(b, *end, b"iz") {
            b[*end] = b'e';
            *end += 1;
        } else if ends_double_cons(b, *end) && !matches!(b[*end - 1], b'l' | b's' | b'z') {
            *end -= 1;
        } else if measure(b, *end) == 1 && is_cvc(b, *end) {
            b[*end] = b'e';
            *end += 1;
        }
    }
    // Step 1c: y -> i only when preceded by a consonant (Snowball/Porter2 fix,
    // so "deploy"/"deployment" and "play"/"player" stay aligned).
    if ends_with(b, *end, b"y") && *end >= 2 && is_cons(b, *end - 2) && has_vowel(b, *end - 1) {
        b[*end - 1] = b'i';
    }
}

fn apply_suffix_table(b: &mut [u8], end: &mut usize, min_measure: usize, rules: &[(&[u8], &[u8])]) {
    for &(suf, rep) in rules {
        if ends_with(b, *end, suf) {
            let stem_len = *end - suf.len();
            if measure(b, stem_len) > min_measure {
                replace_suffix(b, end, suf.len(), rep);
            }
            return;
        }
    }
}

fn porter_step2_to_5(b: &mut [u8], end: &mut usize) {
    const STEP2: &[(&[u8], &[u8])] = &[
        (b"ational", b"ate"),
        (b"tional", b"tion"),
        (b"enci", b"ence"),
        (b"anci", b"ance"),
        (b"izer", b"ize"),
        (b"abli", b"able"),
        (b"alli", b"al"),
        (b"entli", b"ent"),
        (b"eli", b"e"),
        (b"ousli", b"ous"),
        (b"ization", b"ize"),
        (b"ation", b"ate"),
        (b"ator", b"ate"),
        (b"alism", b"al"),
        (b"iveness", b"ive"),
        (b"fulness", b"ful"),
        (b"ousness", b"ous"),
        (b"aliti", b"al"),
        (b"iviti", b"ive"),
        (b"biliti", b"ble"),
    ];
    apply_suffix_table(b, end, 0, STEP2);

    const STEP3: &[(&[u8], &[u8])] = &[
        (b"icate", b"ic"),
        (b"ative", b""),
        (b"alize", b"al"),
        (b"iciti", b"ic"),
        (b"ical", b"ic"),
        (b"ful", b""),
        (b"ness", b""),
    ];
    apply_suffix_table(b, end, 0, STEP3);

    const STEP4: &[&[u8]] = &[
        b"al", b"ance", b"ence", b"er", b"ic", b"able", b"ible", b"ant", b"ement", b"ment", b"ent",
        b"ou", b"ism", b"ate", b"iti", b"ous", b"ive", b"ize",
    ];
    let mut handled4 = false;
    for &suf in STEP4 {
        if ends_with(b, *end, suf) {
            let stem_len = *end - suf.len();
            if measure(b, stem_len) > 1 {
                *end = stem_len;
            }
            handled4 = true;
            break;
        }
    }
    if !handled4 && ends_with(b, *end, b"ion") {
        let stem_len = *end - 3;
        if stem_len > 0 && matches!(b[stem_len - 1], b's' | b't') && measure(b, stem_len) > 1 {
            *end = stem_len;
        }
    }

    if ends_with(b, *end, b"e") {
        let m = measure(b, *end - 1);
        if m > 1 || (m == 1 && !is_cvc(b, *end - 1)) {
            *end -= 1;
        }
    }
    if *end >= 2 && b[*end - 1] == b'l' && ends_double_cons(b, *end) && measure(b, *end) > 1 {
        *end -= 1;
    }
}

/// Compute an ASCII lowercase Porter stem into a fixed stack buffer.
/// Returns `None` for non-ASCII, non-alphabetic, <3-char, or >64-char words.
pub fn porter_stem_ascii(word: &str) -> Option<([u8; MAX_STEM_WORD], usize)> {
    let bytes = word.as_bytes();
    if bytes.len() < 3 || bytes.len() > MAX_STEM_WORD || !bytes.iter().all(u8::is_ascii_alphabetic)
    {
        return None;
    }
    let mut buf = [0u8; MAX_STEM_WORD];
    for (dst, &src) in buf.iter_mut().zip(bytes.iter()) {
        *dst = src.to_ascii_lowercase();
    }
    let mut end = bytes.len();
    porter_step1ab(&mut buf, &mut end);
    porter_step2_to_5(&mut buf, &mut end);
    Some((buf, end))
}

#[derive(Clone, Copy)]
enum SpanMatch {
    None,
    Exact,
    Stem,
}

fn classify_span_match(
    span: &str,
    term: &str,
    term_stem: Option<&([u8; MAX_STEM_WORD], usize)>,
) -> SpanMatch {
    if span_matches(span, term) {
        return SpanMatch::Exact;
    }
    if let Some((t_buf, t_len)) = term_stem {
        let sb = span.as_bytes();
        // Fast pre-filter: Porter stemming never alters the first ASCII letter,
        // and for words >= 4 chars it never alters the second ASCII letter either.
        if sb.len() >= 3 && sb[0].to_ascii_lowercase() == term.as_bytes()[0] {
            if sb.len() >= 4 && term.len() >= 4 && sb[1].to_ascii_lowercase() != term.as_bytes()[1]
            {
                return SpanMatch::None;
            }
            if let Some((s_buf, s_len)) = porter_stem_ascii(span) {
                if s_buf[..s_len] == t_buf[..*t_len] {
                    return SpanMatch::Stem;
                }
            }
        }
    }
    SpanMatch::None
}

/// Per-type salience half-life in days (#72): how long it takes a
/// record's ranking salience to halve from age alone. Episodes fade
/// fastest (90 days, as before — most episode detail is never needed
/// again); facts and preferences fade slowly (365 days — a fact
/// unrecalled for a year is probably dead, and the decay is what
/// surfaces that); corrections NEVER decay (`None`) — they are
/// authoritative, the record of what changed, so age alone must not
/// demote them. The decay is ranking-time only (see `type_decay`),
/// never a stored mutation.
pub fn decay_half_life_days(rtype: RecordType) -> Option<f64> {
    match rtype {
        RecordType::Episode => Some(90.0),
        RecordType::Fact | RecordType::Preference => Some(365.0),
        RecordType::Correction => None,
    }
}

/// Age-based salience decay (#72, ranking-time only — the stored
/// salience never changes): a record's effective salience is its
/// stored salience times `0.5 ^ (age_days / half_life)`, with the
/// per-type half-life from [`decay_half_life_days`]. Corrections
/// never decay. Age is counted in WHOLE days: a record written today
/// has decay exactly 1.0 until tomorrow, so the #54 floor is stable
/// within the day a record is written (a fresh record stored at
/// exactly 0.2 stays visible; under continuous decay a second of age
/// would already push it under the floor). Because the #54 floor
/// ([`SALIENCE_FLOOR`]) applies to the EFFECTIVE salience (see
/// [`visible_records`]), a decayed record can fall below the floor
/// and leave recall entirely — a fact at 0.5 is invisible after ~482
/// days unrecalled (365 × log2(2.5)), an episode at 0.5 after ~119
/// days. That is the intended surfacing: decay is what retires stale
/// knowledge, and the floor is where it leaves.
fn type_decay(rtype: RecordType, timestamp: i64, now: i64) -> f64 {
    match decay_half_life_days(rtype) {
        Some(half_life) => {
            let age_days = (now.saturating_sub(timestamp).max(0) / 86_400) as f64;
            0.5f64.powf(age_days / half_life)
        }
        None => 1.0,
    }
}

/// Per-type salience multiplier (#18): at equal BM25 score the order is
/// correction > fact > preference > episode. Corrections are the most
/// decision-relevant (they say what changed), facts next, preferences
/// next, and episodes — the bulkiest type and the one that used to
/// outrank short corrections on length alone — last. The multipliers
/// are small (1.5 / 1.25 / 1.1 / 1.0) so a strong episode match still
/// beats a weak correction; they break ties and near-ties, not strong
/// relevance gaps. The 9-query bench is all-fact, so it cannot move
/// on this change (measured: hybrid hit@1 7/9 before and after).
pub fn type_salience_multiplier(rtype: RecordType) -> f64 {
    match rtype {
        RecordType::Correction => 1.5,
        RecordType::Fact => 1.25,
        RecordType::Preference => 1.1,
        RecordType::Episode => 1.0,
    }
}

/// Recency boost factor (#12, opt-in): `1.0 + 0.5 * exp(-age_days /
/// 30)` — a record written today gets 1.5×, at 30 days ~1.18×, at 90
/// days ~1.02×, and older records ~1.0×. It applies to facts,
/// preferences and corrections only: episodes already carry recency
/// in `type_decay`, and applying both would double-count recency
/// for episodes. (Facts and preferences also decay now, #72, but on
/// a 365-day half-life — the 30-day boost and the 365-day decay
/// barely overlap, so the double-count there is negligible.)
pub fn recency_factor(timestamp: i64, now: i64) -> f64 {
    let age_days = (now.saturating_sub(timestamp).max(0) as f64) / 86_400.0;
    1.0 + 0.5 * (-age_days / 30.0).exp()
}

/// Salience as a finite multiplier. Records from damaged old files may
/// carry NaN; they score 0 instead of crashing the sort.
fn salience_for_score(r: &Record) -> f64 {
    if r.salience.is_finite() {
        r.salience as f64
    } else {
        0.0
    }
}

/// The per-record ranking multiplier, shared by the BM25, hybrid and
/// vector legs so the three rankings stay consistent: salience ×
/// per-type age decay (#72) × per-type salience (#18).
fn rank_multiplier(r: &Record, now: i64) -> f64 {
    salience_for_score(r)
        * type_decay(r.rtype, r.timestamp, now)
        * type_salience_multiplier(r.rtype)
}

/// A record's best chunk (#15): the 1-based index of the chunk within
/// the record, the total chunk count, and the chunk text.
#[derive(Debug, Clone)]
pub struct BestChunk {
    pub index: usize,
    pub total: usize,
    pub text: String,
}

pub struct Scored<'a> {
    pub record: &'a Record,
    pub score: f64,
    /// The cap that applied to this record in the recall that picked it
    /// (#1/#2: rank- and type-scaled); `None` when uncapped, or when
    /// this score came from `search` rather than a budget fill.
    pub cap_chars: Option<usize>,
    /// Tokens budgeted for the text as shown (see [`display_text`]
    /// at `cap_chars`); 0 when not filled.
    pub cost_tokens: usize,
    /// The best chunk (#15) when chunk recall picked one: only this
    /// chunk is shown and budgeted, not the whole record. `None` when
    /// chunk recall is off or the record fits in one chunk.
    pub chunk: Option<BestChunk>,
}

fn search_impl<'a>(
    records: &'a [Record],
    query: &str,
    filter: &Filter,
    now: i64,
) -> Vec<Scored<'a>> {
    let terms = tokenize(query);
    let mut unique_terms: Vec<String> = Vec::new();
    for t in terms {
        if !unique_terms.contains(&t) {
            unique_terms.push(t);
        }
    }
    let live: Vec<&Record> = visible_records(records, now)
        .into_iter()
        .filter(|r| filter.matches(r))
        .collect();
    let empty = unique_terms.is_empty();
    if empty {
        let mut out: Vec<Scored> = live
            .into_iter()
            .map(|r| Scored {
                record: r,
                score: rank_multiplier(r, now),
                cap_chars: None,
                cost_tokens: 0,
                chunk: None,
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        return out;
    }
    // BM25 (k1 = 1.2, b = 0.75). Rare terms score higher than common
    // ones, so "zstd" outweighs "the". Exact word matches score 1.0,
    // while Porter-stemmed morphological matches score 0.75 so exact
    // wording always ranks ahead of inflections. One pass over the
    // documents collects per-document weighted term counts, document
    // lengths, and document frequencies for the query terms only.
    let n = unique_terms.len();
    let term_stems: Vec<Option<([u8; MAX_STEM_WORD], usize)>> =
        unique_terms.iter().map(|t| porter_stem_ascii(t)).collect();
    let mut doc_lens: Vec<usize> = Vec::with_capacity(live.len());
    let mut counts: Vec<f64> = vec![0.0; live.len() * n];
    let mut df: Vec<usize> = vec![0; n];
    let mut seen = vec![false; n];
    let mut total_len = 0usize;
    for (i, r) in live.iter().enumerate() {
        let mut len = 0usize;
        let mut touched: Vec<usize> = Vec::new();
        for span in word_spans(&r.text) {
            len += 1;
            for (j, term) in unique_terms.iter().enumerate() {
                let w = match classify_span_match(span, term, term_stems[j].as_ref()) {
                    SpanMatch::None => 0.0,
                    SpanMatch::Exact => 1.0,
                    SpanMatch::Stem => 0.75,
                };
                if w > 0.0 {
                    counts[i * n + j] += w;
                    if !seen[j] {
                        seen[j] = true;
                        touched.push(j);
                    }
                }
            }
        }
        for j in touched {
            df[j] += 1;
            seen[j] = false;
        }
        doc_lens.push(len);
        total_len += len;
    }
    let doc_count = live.len() as f64;
    let avg_len = if live.is_empty() {
        0.0
    } else {
        total_len as f64 / live.len() as f64
    };
    let k1 = 1.2f64;
    let b = 0.75f64;
    let mut out: Vec<Scored> = Vec::new();
    for (i, r) in live.into_iter().enumerate() {
        let doc_len = doc_lens[i] as f64;
        let mut bm = 0.0;
        for j in 0..n {
            let count = counts[i * n + j];
            if count == 0.0 {
                continue;
            }
            let dfj = df[j] as f64;
            let idf = (1.0 + (doc_count - dfj + 0.5) / (dfj + 0.5)).ln();
            let denom = count + k1 * (1.0 - b + b * doc_len / avg_len.max(1.0));
            bm += idf * (count * (k1 + 1.0)) / denom;
        }
        let score = bm * rank_multiplier(r, now);
        if score > 0.0 {
            out.push(Scored {
                record: r,
                score,
                cap_chars: None,
                cost_tokens: 0,
                chunk: None,
            });
        }
    }
    // total_cmp: NaN can never appear (salience sanitized, BM25 finite),
    // but sort must not panic even on hostile old files.
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// Search live records, best first. Empty query returns everything ranked
/// by salience (episodes decayed).
pub fn search<'a>(records: &'a [Record], query: &str, now: i64) -> Vec<Scored<'a>> {
    search_impl(records, query, &Filter::default(), now)
}

/// Search visible records matching `filter` (tag and/or types), best first.
pub fn search_filtered<'a>(
    records: &'a [Record],
    query: &str,
    filter: &Filter,
    now: i64,
) -> Vec<Scored<'a>> {
    search_impl(records, query, filter, now)
}

/// Search live records carrying a given tag, best first.
pub fn search_tagged<'a>(
    records: &'a [Record],
    query: &str,
    tag: &str,
    now: i64,
) -> Vec<Scored<'a>> {
    search_impl(records, query, &Filter::tag(Some(tag)), now)
}

/// Split text into sentences (#15): a sentence ends after `.` `!`
/// `?` followed by whitespace (or end of text), or at a newline. The
/// boundaries are heuristic — "e.g." splits, "3.14" does not (the digit
/// after the dot is not whitespace) — which is fine for chunking: a
/// wrong split only moves a chunk edge.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur = String::new();
        } else {
            cur.push(c);
            if matches!(c, '.' | '!' | '?') && chars.peek().is_none_or(|n| n.is_whitespace()) {
                while chars.peek().is_some_and(|n| n.is_whitespace()) {
                    chars.next();
                }
                out.push(cur.trim().to_string());
                cur = String::new();
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Tokens of a text for chunking (#15): the exact count when the
/// bundled tokenizer is available, else the chars/4 estimate — the
/// same measure the budget uses.
fn chunk_tokens(text: &str) -> usize {
    token_counter().count_plain(text)
}

/// Split one sentence that is itself over the chunk token limit into
/// word runs that fit, never splitting mid-word. A single word longer
/// than the limit stays whole (and the chunk it lands in exceeds the
/// limit): splitting mid-word would corrupt the text.
fn split_long_sentence(sentence: &str) -> Vec<String> {
    if chunk_tokens(sentence) <= CHUNK_MAX_TOKENS {
        return vec![sentence.to_string()];
    }
    let mut pieces = Vec::new();
    let mut cur = String::new();
    for word in sentence.split_whitespace() {
        if cur.is_empty() {
            cur = word.to_string();
        } else if chunk_tokens(&format!("{cur} {word}")) <= CHUNK_MAX_TOKENS {
            cur.push(' ');
            cur.push_str(word);
        } else {
            pieces.push(std::mem::take(&mut cur));
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        pieces.push(cur);
    }
    if pieces.is_empty() {
        pieces.push(sentence.to_string());
    }
    pieces
}

/// Split text into ≤256-token chunks (#15), on sentence/line boundaries
/// where possible, never mid-word. Sentences are packed greedily while
/// the chunk stays within the token limit (exact count when the bundled
/// tokenizer is available, else chars/4); a sentence over the limit is
/// split on word boundaries. This is a text splitter, not the sidecar's
/// chunking: the sidecar stores vectors only, no spans, so recall
/// cannot reuse its spans. One chunk per line of the splitter's output
/// is what [`best_chunk`] scores.
pub fn split_chunks(text: &str) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for sentence in split_sentences(text) {
        for piece in split_long_sentence(&sentence) {
            if cur.is_empty() {
                cur = piece;
            } else if chunk_tokens(&format!("{cur} {piece}")) <= CHUNK_MAX_TOKENS {
                cur.push(' ');
                cur.push_str(&piece);
            } else {
                chunks.push(std::mem::take(&mut cur));
                cur = piece;
            }
        }
    }
    if !cur.is_empty() || chunks.is_empty() {
        chunks.push(cur);
    }
    chunks
}

/// The best chunk of a record for a query (#15): the chunk with the
/// best BM25 score against the query — the same scorer recall uses,
/// run over the record's chunks as a mini-corpus (all chunks share the
/// record's salience, so the ranking is purely by term match). When no
/// chunk shares a query term (possible from the vector leg, which can
/// match paraphrases with no shared words), the first chunk is
/// returned.
pub fn best_chunk(text: &str, query: &str, now: i64) -> BestChunk {
    let chunks = split_chunks(text);
    let total = chunks.len();
    let temps: Vec<Record> = chunks
        .iter()
        .map(|c| {
            let mut r = Record::new(RecordType::Fact, 1.0, 0, c.clone());
            r.timestamp = now;
            r
        })
        .collect();
    if let Some(top) = search_impl(&temps, query, &Filter::default(), now)
        .into_iter()
        .next()
    {
        if let Some(idx) = chunks.iter().position(|c| c == &top.record.text) {
            return BestChunk {
                index: idx + 1,
                total,
                text: chunks[idx].clone(),
            };
        }
    }
    BestChunk {
        index: 1,
        total,
        text: chunks.into_iter().next().unwrap_or_default(),
    }
}

/// Text of a picked record as shown (#15): the best chunk with its
/// `[chunk i/n]` marker when chunk recall picked one, else the capped
/// display text at the record's own cap.
pub fn picked_display_text(s: &Scored, truncate: TruncateMode) -> String {
    match &s.chunk {
        Some(c) => format!(
            "{} [chunk {}/{}]",
            escape_display(&c.text),
            c.index,
            c.total
        ),
        None => display_text_mode(s.record, s.cap_chars, truncate),
    }
}

/// Greedy budget fill: take ranked records best first while they fit.
/// Records larger than the remaining budget are skipped. The cap each
/// record gets is rank- and type-scaled (#1, #2), and the cost is the
/// tokens of the text as shown — counted exactly when the bundled
/// tokenizer is available, else the chars/4 estimate (#4). With a
/// score floor (#5) the fill stops before the first record below it
/// (records are ranked, so everything after is below it too). Short
/// queries pick fewer records (#20), and with chunk recall (#15) a
/// record over 256 tokens contributes only its best chunk.
fn fill_budget<'a>(
    ranked: Vec<Scored<'a>>,
    max_tokens: usize,
    opts: &RecallOptions,
    query: &str,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    let counter = token_counter();
    let mut picked = Vec::new();
    let mut used = 0usize;
    // #20: short queries pick fewer records (None = budget only).
    let max_records = query_record_cap(query);
    // #19: the query terms, for the pinned early stop.
    let mut terms: Vec<String> = Vec::new();
    for w in tokenize(query) {
        if !terms.contains(&w) {
            terms.push(w);
        }
    }
    let mut pinned_covered: HashSet<&str> = HashSet::new();
    for (rank, mut s) in ranked.into_iter().enumerate() {
        if let Some(cap) = max_records {
            if picked.len() >= cap {
                break;
            }
        }
        if let Some(floor) = opts.score_floor {
            if s.score < floor {
                break;
            }
        }
        let cap = effective_cap(opts.max_record_chars, rank, s.record.rtype);
        s.cap_chars = cap;
        // #15: a record over 256 tokens shows only its best chunk.
        if opts.chunk && chunk_tokens(&s.record.text) > CHUNK_MAX_TOKENS {
            let best = best_chunk(&s.record.text, query, now);
            s.chunk = Some(best);
        }
        let shown = picked_display_text(&s, opts.truncate);
        // #82: a stored count replaces recomputation when the shown
        // text is the whole text (no chunk, no cap cut it short).
        // The stored count is the full-text count from write time,
        // so the tally is the full-text tally even in summary mode —
        // the same rule the CLI receipt has always used.
        let t = if s.chunk.is_some() {
            if counter.is_exact() {
                counter.count(&shown)
            } else {
                estimate_tokens(&shown)
            }
        } else if let Some(stored) = s.record.stored_tokens {
            match cap {
                Some(c) if s.record.text.chars().count() > c => s.record.est_tokens_capped(cap),
                _ => stored,
            }
        } else if counter.is_exact() {
            counter.count(&shown)
        } else {
            s.record.est_tokens_capped(cap)
        };
        if used + t <= max_tokens {
            used += t;
            s.cost_tokens = t;
            let is_pinned = opts.pin_ids.contains(&s.record.id);
            picked.push(s);
            // #19: stop early once the pinned records picked so far
            // cover every query term. An empty query has no terms, so
            // it never stops early.
            if is_pinned && !terms.is_empty() {
                let last = picked.last().unwrap();
                for w in tokenize(&last.record.text) {
                    if let Some(t) = terms.iter().find(|t| **t == w) {
                        pinned_covered.insert(t.as_str());
                    }
                }
                if pinned_covered.len() == terms.len() {
                    break;
                }
            }
        }
    }
    (picked, used)
}

/// Post-fill pruning (#10): drop the lowest-value (last) picked record
/// when every query term it covers is also covered by another picked
/// record — the greedy fill overbuys at the tail. At most one record is
/// dropped: the rule is the tail check, not a minimisation to a minimal
/// cover. "Covered" is defined precisely: tokenise the query with the
/// same tokeniser as BM25 ([`tokenize`]); a record covers the query
/// terms it contains as whole words. A record covering no query term at
/// all (possible from the vector leg of a semantic recall, which can
/// match paraphrases with no shared words) is covered vacuously, so it
/// is dropped too. An empty query has no terms, so nothing is pruned,
/// and the single picked record is never pruned: there is no other
/// record to cover for it.
fn prune_covered<'a>(mut picked: Vec<Scored<'a>>, query: &str) -> Vec<Scored<'a>> {
    let mut terms: Vec<String> = Vec::new();
    for t in tokenize(query) {
        if !terms.contains(&t) {
            terms.push(t);
        }
    }
    if terms.is_empty() || picked.len() < 2 {
        return picked;
    }
    let covers: Vec<HashSet<String>> = picked
        .iter()
        .map(|s| {
            tokenize(&s.record.text)
                .into_iter()
                .filter(|w| terms.contains(w))
                .collect()
        })
        .collect();
    let tail = picked.len() - 1;
    let covered_elsewhere: HashSet<&str> = covers[..tail]
        .iter()
        .flatten()
        .map(|t| t.as_str())
        .collect();
    if covers[tail]
        .iter()
        .all(|t| covered_elsewhere.contains(t.as_str()))
    {
        picked.pop();
    }
    picked
}

fn recall_impl<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    tag: Option<&str>,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    fill_budget(
        search_impl(records, query, &Filter::tag(tag), now),
        max_tokens,
        &RecallOptions {
            filter: Filter::tag(tag),
            ..Default::default()
        },
        query,
        now,
    )
}

/// Recall with options: filter by tag and/or types, cap each record's
/// shown length, and rank hybrid (BM25 + vectors) when a query vector and
/// sidecar are given, BM25 otherwise. Render picked records with
/// [`display_text`] and the same `max_record_chars`, so what is printed
/// matches what was budgeted.
pub fn recall_with<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    opts: &RecallOptions,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    let mut ranked = match (query_vec, sidecar) {
        (Some(_), Some(_)) => {
            hybrid_search_filtered(records, query, query_vec, sidecar, &opts.filter, now)
        }
        _ => search_impl(records, query, &opts.filter, now),
    };
    // #12/#19: ranking boosts, applied before the fill and re-sorted
    // (the sort is stable, so equal scores keep their BM25/hybrid
    // order). The recency boost skips episodes — their recency already
    // lives in the type decay.
    if opts.recency_boost || !opts.pin_ids.is_empty() {
        for s in ranked.iter_mut() {
            if opts.recency_boost && s.record.rtype != RecordType::Episode {
                s.score *= recency_factor(s.record.timestamp, now);
            }
            if opts.pin_ids.contains(&s.record.id) {
                s.score *= PIN_BOOST;
            }
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    // #3: value-density ranking re-sorts by score per token. The
    // denominator is the flat-cap estimate: the rank-scaled cap (#1)
    // depends on the final rank, so it cannot feed the sort. The sort
    // is stable, so equal densities keep their BM25/hybrid order.
    if opts.value_density {
        ranked.sort_by(|a, b| {
            let da = a.score / a.record.est_tokens_capped(opts.max_record_chars).max(1) as f64;
            let db = b.score / b.record.est_tokens_capped(opts.max_record_chars).max(1) as f64;
            db.total_cmp(&da)
        });
    }
    let (mut picked, mut used) = fill_budget(ranked, max_tokens, opts, query, now);
    // #10: post-fill pruning drops a tail record whose query terms are
    // all covered by higher picked records.
    if opts.prune {
        let before = picked.len();
        picked = prune_covered(picked, query);
        if picked.len() != before {
            used = picked.iter().map(|s| s.cost_tokens).sum();
        }
    }
    // #14: MMR re-orders the picked set (the set and the tally are
    // unchanged, only the order moves). A zero or out-of-range lambda
    // — e.g. a direct lib caller that left the Default 0.0 — falls
    // back to the default.
    if opts.mmr {
        let lambda = if (0.0..=1.0).contains(&opts.mmr_lambda) && opts.mmr_lambda > 0.0 {
            opts.mmr_lambda
        } else {
            MMR_LAMBDA_DEFAULT
        };
        picked = mmr_reorder(picked, lambda);
    }
    (picked, used)
}

/// Recall records fitting a token budget, best first. Records larger than
/// the remaining budget are skipped, not truncated.
pub fn recall<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    recall_impl(records, query, max_tokens, None, now)
}

/// Recall records carrying a given tag, fitting a token budget.
pub fn recall_tagged<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    tag: &str,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    recall_impl(records, query, max_tokens, Some(tag), now)
}

/// Recall records matching any of `queries`, deduplicated by record id and
/// ranked by combined score within a single shared token budget while
/// respecting `opts` (filters, truncation, chunking, MMR, pruning, etc.).
pub fn recall_batch_with<'a>(
    records: &'a [Record],
    queries: &[&str],
    max_tokens: usize,
    opts: &RecallOptions,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    let non_empty: Vec<&str> = queries
        .iter()
        .copied()
        .filter(|q| !tokenize(q).is_empty())
        .collect();
    if non_empty.is_empty() {
        return recall_with(records, "", max_tokens, opts, None, None, now);
    }
    if non_empty.len() == 1 {
        return recall_with(records, non_empty[0], max_tokens, opts, None, None, now);
    }
    let mut by_id: HashMap<u64, (&'a Record, f64)> = HashMap::new();
    for &q in &non_empty {
        for s in search_impl(records, q, &opts.filter, now) {
            by_id
                .entry(s.record.id)
                .and_modify(|e| e.1 += s.score)
                .or_insert((s.record, s.score));
        }
    }
    let mut ranked: Vec<Scored<'a>> = by_id
        .into_values()
        .map(|(record, score)| Scored {
            record,
            score,
            cap_chars: None,
            cost_tokens: 0,
            chunk: None,
        })
        .collect();
    if opts.recency_boost || !opts.pin_ids.is_empty() {
        for s in ranked.iter_mut() {
            if opts.recency_boost && s.record.rtype != RecordType::Episode {
                s.score *= recency_factor(s.record.timestamp, now);
            }
            if opts.pin_ids.contains(&s.record.id) {
                s.score *= PIN_BOOST;
            }
        }
    }
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.record.id.cmp(&a.record.id))
    });
    if opts.value_density {
        ranked.sort_by(|a, b| {
            let da = a.score / a.record.est_tokens_capped(opts.max_record_chars).max(1) as f64;
            let db = b.score / b.record.est_tokens_capped(opts.max_record_chars).max(1) as f64;
            db.total_cmp(&da)
        });
    }
    let combined_query = non_empty.join(" ");
    let (mut picked, mut used) = fill_budget(ranked, max_tokens, opts, &combined_query, now);
    if opts.prune {
        let before = picked.len();
        picked = prune_covered(picked, &combined_query);
        if picked.len() != before {
            used = picked.iter().map(|s| s.cost_tokens).sum();
        }
    }
    if opts.mmr {
        let lambda = if (0.0..=1.0).contains(&opts.mmr_lambda) && opts.mmr_lambda > 0.0 {
            opts.mmr_lambda
        } else {
            MMR_LAMBDA_DEFAULT
        };
        picked = mmr_reorder(picked, lambda);
    }
    (picked, used)
}

/// Simple batch recall wrapper with optional tag filter.
pub fn recall_batch<'a>(
    records: &'a [Record],
    queries: &[&str],
    max_tokens: usize,
    tag: Option<&str>,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    let opts = RecallOptions {
        filter: Filter::tag(tag),
        ..Default::default()
    };
    recall_batch_with(records, queries, max_tokens, &opts, now)
}

// --- Hybrid recall (v1.4): BM25 + vector, fused by RRF -----------------

/// Hybrid RRF weights — the paper defaults, NOT renormalized. The graph
/// leg (0.15) is empty in v1.4 (co-recall graph is a lifecycle
/// follow-up), so it contributes nothing; the weights stay as stated.
pub const RRF_BM25_WEIGHT: f64 = 0.50;
pub const RRF_VECTOR_WEIGHT: f64 = 0.35;
pub const RRF_GRAPH_WEIGHT: f64 = 0.15;
pub const RRF_K: f64 = 60.0;

/// Pure reciprocal rank fusion: each leg is (weight, ranked record ids,
/// 1-based); a record at rank `r` in a leg contributes `w / (k + r)`.
/// Legs that return nothing contribute nothing. Output sorted best
/// first. Ties (same fused score) keep insertion order.
pub fn rrf_fuse(rankings: &[(f64, Vec<u64>)], k: f64) -> Vec<(u64, f64)> {
    let mut scores: Vec<(u64, f64)> = Vec::new();
    for (weight, ids) in rankings {
        if *weight == 0.0 {
            continue;
        }
        for (i, id) in ids.iter().enumerate() {
            let rank = (i + 1) as f64;
            let contrib = weight / (k + rank);
            match scores.iter_mut().find(|(x, _)| x == id) {
                Some((_, s)) => *s += contrib,
                None => scores.push((*id, contrib)),
            }
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores
}

/// The vector leg: rank live records (tag-filtered) by their best-chunk
/// cosine against the query vector. Cosine ≤ 0 rows are dropped, so the
/// leg never returns the whole store on a no-overlap query. Records with
/// no vectors (never indexed) are skipped — BM25 can still rank them.
fn vector_leg(
    records: &[Record],
    query_vec: &[f32],
    sidecar: &sidecar::Sidecar,
    filter: &Filter,
    now: i64,
) -> Vec<u64> {
    let mut scored: Vec<(u64, f32)> = Vec::new();
    for r in visible_records(records, now) {
        if filter.matches(r) {
            let chunks = sidecar.vectors_for(r.id);
            let mut best = 0.0f32;
            for chunk in chunks {
                let sim = embed::cosine(query_vec, chunk);
                if sim > best {
                    best = sim;
                }
            }
            if best > 0.0 {
                scored.push((r.id, best));
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().map(|(id, _)| id).collect()
}

/// Hybrid search: BM25 leg + vector leg fused by RRF, then the same
/// salience × type-decay multiplier `search_impl` applies, so the fused
/// ranking stays consistent with BM25-only ranking. `query_vec` is the
/// L2-normalized query embedding (first chunk for long queries); None
/// (or an all-zero vector, or no sidecar) skips the vector leg.
pub fn hybrid_search<'a>(
    records: &'a [Record],
    query: &str,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    tag: Option<&str>,
    now: i64,
) -> Vec<Scored<'a>> {
    hybrid_search_filtered(records, query, query_vec, sidecar, &Filter::tag(tag), now)
}

/// Hybrid search over visible records matching `filter`.
pub fn hybrid_search_filtered<'a>(
    records: &'a [Record],
    query: &str,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    filter: &Filter,
    now: i64,
) -> Vec<Scored<'a>> {
    let bm25 = search_impl(records, query, filter, now);
    let bm25_ids: Vec<u64> = bm25.iter().map(|s| s.record.id).collect();
    let vec_ids = match (query_vec, sidecar) {
        (Some(qv), Some(sc)) if !qv.is_empty() && !qv.iter().all(|&x| x == 0.0) => {
            vector_leg(records, qv, sc, filter, now)
        }
        _ => Vec::new(),
    };
    let fused = rrf_fuse(
        &[(RRF_BM25_WEIGHT, bm25_ids), (RRF_VECTOR_WEIGHT, vec_ids)],
        RRF_K,
    );
    let live: std::collections::HashMap<u64, &Record> = visible_records(records, now)
        .into_iter()
        .filter(|r| filter.matches(r))
        .map(|r| (r.id, r))
        .collect();
    let mut out: Vec<Scored> = Vec::new();
    for (id, score) in fused {
        if let Some(r) = live.get(&id) {
            out.push(Scored {
                record: r,
                score: score * rank_multiplier(r, now),
                cap_chars: None,
                cost_tokens: 0,
                chunk: None,
            });
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// Hybrid search restricted to a tag.
pub fn hybrid_search_tagged<'a>(
    records: &'a [Record],
    query: &str,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    tag: &str,
    now: i64,
) -> Vec<Scored<'a>> {
    hybrid_search(records, query, query_vec, sidecar, Some(tag), now)
}

/// Vector-only search: the vector leg alone, best chunk per record,
/// cosine ≤ 0 dropped, with the same salience × type-decay multiplier.
/// Used by the fixed-set benchmark to compare the legs head to head;
/// callers that want the fused ranking use `hybrid_search`.
pub fn vector_search<'a>(
    records: &'a [Record],
    query_vec: &[f32],
    sidecar: &sidecar::Sidecar,
    tag: Option<&str>,
    now: i64,
) -> Vec<Scored<'a>> {
    if query_vec.is_empty() || query_vec.iter().all(|&x| x == 0.0) {
        return Vec::new();
    }
    let filter = Filter::tag(tag);
    let ids = vector_leg(records, query_vec, sidecar, &filter, now);
    let live: std::collections::HashMap<u64, &Record> = visible_records(records, now)
        .into_iter()
        .filter(|r| filter.matches(r))
        .map(|r| (r.id, r))
        .collect();
    let mut out: Vec<Scored> = Vec::new();
    for id in ids {
        if let Some(r) = live.get(&id) {
            // Recompute the best-chunk cosine for the score (the leg
            // returns ids only). Cheap: one record's chunks.
            let mut best = 0.0f32;
            for chunk in sidecar.vectors_for(id) {
                let sim = embed::cosine(query_vec, chunk);
                if sim > best {
                    best = sim;
                }
            }
            out.push(Scored {
                record: r,
                score: best as f64 * rank_multiplier(r, now),
                cap_chars: None,
                cost_tokens: 0,
                chunk: None,
            });
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

fn hybrid_recall_impl<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    tag: Option<&str>,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    fill_budget(
        hybrid_search(records, query, query_vec, sidecar, tag, now),
        max_tokens,
        &RecallOptions {
            filter: Filter::tag(tag),
            ..Default::default()
        },
        query,
        now,
    )
}

/// Hybrid recall fitting a token budget, best first.
pub fn hybrid_recall<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    hybrid_recall_impl(records, query, max_tokens, query_vec, sidecar, None, now)
}

/// Hybrid recall restricted to a tag, fitting a token budget.
pub fn hybrid_recall_tagged<'a>(
    records: &'a [Record],
    query: &str,
    max_tokens: usize,
    query_vec: Option<&[f32]>,
    sidecar: Option<&sidecar::Sidecar>,
    tag: &str,
    now: i64,
) -> (Vec<Scored<'a>>, usize) {
    hybrid_recall_impl(
        records,
        query,
        max_tokens,
        query_vec,
        sidecar,
        Some(tag),
        now,
    )
}

/// Find the best live duplicate of `text`: identical after
/// normalization (score 1.0), or word-set Jaccard >= 0.9. Returns the
/// existing record's id and its score. The best-scoring match wins,
/// not the first hit — the auto-merge band (#21) is decided on the
/// score, so a 0.91 hit must not shadow a 0.97 one.
///
/// Cross-type (#22): the comparison ignores record type, so a fact
/// and an episode saying the same thing are duplicates. Tags are
/// never part of the comparison (#26): the same text under two tags
/// is still a duplicate. Only live, visible records are candidates —
/// superseded records and merge pointers can never be "the duplicate".
pub fn find_duplicate_scored(records: &[Record], text: &str, now: i64) -> Option<(u64, f64)> {
    let norm = tokenize(text).join(" ");
    if norm.is_empty() {
        return None;
    }
    let mut best: Option<(u64, f64)> = None;
    for r in visible_records(records, now) {
        let other = tokenize(&r.text).join(" ");
        let score = if other == norm {
            1.0
        } else {
            // Same measure MMR (#14) uses, via the shared helper.
            word_set_jaccard(text, &r.text)
        };
        if score >= DUPLICATE_JACCARD_THRESHOLD && best.map(|(_, s)| score > s).unwrap_or(true) {
            best = Some((r.id, score));
        }
    }
    best
}

/// [`find_duplicate_scored`] without the score: the existing record's
/// id, if any. Kept for the call sites that only need the id
/// (`import-md`); the type argument is gone — dedup is cross-type
/// (#22), so there is no type to pass.
pub fn find_duplicate(records: &[Record], text: &str, now: i64) -> Option<u64> {
    find_duplicate_scored(records, text, now).map(|(id, _)| id)
}

// ---------- Dedup & merge (section C, #21–#30) ----------

/// Split a text into distinct sentences, in order: the sentences of
/// `a` first, then the sentences of `b` that are not already present.
/// Two sentences count as the same when their word sets match
/// (case-insensitive, punctuation-insensitive — the same normalisation
/// dedup uses), so "Hello world!" and "hello world." collapse to one.
/// A sentence with no words (punctuation only) keys on its raw text.
/// No LLM: this is the P2 judge-gated merge's sentence-union pattern,
/// reused for the #21 auto-merge.
pub fn sentence_union(a: &str, b: &str) -> String {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for s in split_sentences(a).into_iter().chain(split_sentences(b)) {
        let words = tokenize(&s).join(" ");
        let key = if words.is_empty() { s.clone() } else { words };
        if seen.insert(key) {
            out.push(s);
        }
    }
    out.join(" ")
}

/// The correction record a #21 auto-merge appends: type correction
/// (SPEC: only corrections supersede), superseding `old`, whose text
/// is the sentence union of the old and new text. The new record's
/// type is preserved in `larp.merged_type` metadata — the merged
/// record cannot literally take the new type and still supersede.
/// Salience is the higher of the two (the merge must not demote the
/// survivor below either source); tags are the union of both, old
/// order first.
pub fn merge_correction(old: &Record, new: &Record) -> Record {
    let mut r = Record::new(
        RecordType::Correction,
        old.salience.max(new.salience),
        0,
        sentence_union(&old.text, &new.text),
    );
    r.supersedes = old.id;
    for t in old.tags.iter().chain(new.tags.iter()) {
        if !r.tags.contains(t) {
            r.tags.push(t.clone());
        }
    }
    r.meta.push((META_KIND.to_string(), KIND_MERGE.to_string()));
    r.meta
        .push((META_MERGED_TYPE.to_string(), new.rtype.name().to_string()));
    r
}

/// The correction record a dedup run appends to supersede one member
/// of a cluster (#23/#24): it points at the surviving record and
/// carries no knowledge of its own, so [`Record::is_merge_pointer`]
/// hides it from recall and list. Salience 0, like a forget marker,
/// so even a reader that does not hide pointers ranks it last.
pub fn merge_pointer(member_id: u64, survivor_id: u64) -> Record {
    let mut r = Record::new(
        RecordType::Correction,
        0.0,
        0,
        format!("merged into #{survivor_id}"),
    );
    r.supersedes = member_id;
    r.meta.push((META_KIND.to_string(), KIND_MERGE.to_string()));
    r.meta
        .push((META_MERGED_INTO.to_string(), survivor_id.to_string()));
    r
}

/// What [`plan_store`] decided for one incoming record.
#[derive(Debug, Clone)]
pub enum StorePlan {
    /// No duplicate: append this record as-is.
    Append(Record),
    /// Duplicate below the merge band, or an exact duplicate (score
    /// 1.0): do not store; the existing record's id.
    AlreadyStored(u64),
    /// Duplicate in the merge band [0.95, 1.0): append this merged
    /// correction instead of the incoming record. The old id is the
    /// record's `supersedes`.
    Merge(Record),
}

/// What [`store_record`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RememberOutcome {
    /// Appended as a new record.
    Stored(u64),
    /// Not stored: duplicate of this existing record.
    AlreadyStored(u64),
    /// Merged: the new merged record's id, and the id it supersedes.
    Merged { new_id: u64, old_id: u64 },
}

/// Decide what storing `record` should do (#21/#22), without touching
/// the file. The incoming text is normalised first (the append path
/// normalises too, so the decision sees the stored form).
///
/// - No duplicate (or an empty text, which the append rejects) →
///   `Append`.
/// - Duplicate with score in [0.95, 1.0) → `Merge`, but only when the
///   incoming record is itself mergeable: a plain record with no
///   explicit `supersedes`. Corrections and explicit-supersedes
///   records keep today's behaviour and report `AlreadyStored` even
///   in the merge band — a correction's supersession is the caller's
///   decision, not the merger's.
/// - Any other duplicate (score 1.0, or 0.90–0.95) → `AlreadyStored`.
pub fn plan_store(records: &[Record], mut record: Record, now: i64) -> StorePlan {
    record.text = normalise_text(&record.text);
    let mergeable = record.rtype != RecordType::Correction && record.supersedes == 0;
    if let Some((id, score)) = find_duplicate_scored(records, &record.text, now) {
        if mergeable && (MERGE_SCORE_THRESHOLD..1.0).contains(&score) {
            if let Some(old) = records.iter().find(|r| r.id == id) {
                return StorePlan::Merge(merge_correction(old, &record));
            }
        }
        return StorePlan::AlreadyStored(id);
    }
    StorePlan::Append(record)
}

/// Store one record in `path` (#21/#22): the file-level entry point
/// both the CLI append and the MCP `remember` tool call, so both
/// surfaces auto-merge the same way. See [`plan_store`] for the
/// decision; this only reads the file, plans, and appends once.
pub fn store_record(path: &Path, record: Record) -> Result<RememberOutcome, String> {
    let data = read_file(path)?;
    match plan_store(&data.records, record, now_unix()) {
        StorePlan::Append(r) => Ok(RememberOutcome::Stored(append_record(path, r)?)),
        StorePlan::AlreadyStored(id) => Ok(RememberOutcome::AlreadyStored(id)),
        StorePlan::Merge(m) => {
            let old_id = m.supersedes;
            let new_id = append_record(path, m)?;
            Ok(RememberOutcome::Merged { new_id, old_id })
        }
    }
}

/// One near-duplicate cluster (#23): records whose pairwise word-set
/// Jaccard is ≥0.9, grouped transitively. `canonical_id` is the
/// lowest member id (the earliest record); `member_ids` holds every
/// member, sorted ascending, canonical first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cluster {
    pub canonical_id: u64,
    pub member_ids: Vec<u64>,
}

/// Group the live, visible records into near-duplicate clusters
/// (#23): an edge between two records when their word-set Jaccard is
/// ≥0.9, grouped transitively (union-find), so A~B and B~C put all
/// three together even when A~C is just under 0.9. Only clusters of
/// size ≥2 are returned, ordered by canonical id. O(n²) Jaccard
/// comparisons — the same cost `find_duplicate` pays per remember,
/// but over the whole file, so this runs on demand (`larp dedup`),
/// not on every recall.
pub fn find_clusters(records: &[Record], now: i64) -> Vec<Cluster> {
    let live = visible_records(records, now);
    let n = live.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if word_set_jaccard(&live[i].text, &live[j].text) >= DUPLICATE_JACCARD_THRESHOLD {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut groups: HashMap<usize, Vec<u64>> = HashMap::new();
    for (i, r) in live.iter().enumerate() {
        groups.entry(find(&mut parent, i)).or_default().push(r.id);
    }
    let mut clusters: Vec<Cluster> = groups
        .into_values()
        .filter(|ids| ids.len() >= 2)
        .map(|mut ids| {
            ids.sort_unstable();
            Cluster {
                canonical_id: ids[0],
                member_ids: ids,
            }
        })
        .collect();
    clusters.sort_by_key(|c| c.canonical_id);
    clusters
}

/// Extractive distillation (#24): the single sentence (medoid) that
/// covers the most of the cluster's shared terms. A word is "shared"
/// when it appears in at least two member texts; each distinct
/// sentence scores the number of its distinct words that are shared,
/// ties broken by more distinct words, then by earliest occurrence.
/// This is sentence selection, not LLM summarisation — the distilled
/// record's text is always a sentence drawn verbatim from the cluster.
/// Returns an empty string when no member has a sentence.
pub fn distill_medoid(texts: &[&str]) -> String {
    let mut word_docs: HashMap<String, usize> = HashMap::new();
    for t in texts {
        let words: HashSet<String> = tokenize(t).into_iter().collect();
        for w in words {
            *word_docs.entry(w).or_default() += 1;
        }
    }
    let shared: HashSet<&str> = word_docs
        .iter()
        .filter(|(_, &n)| n >= 2)
        .map(|(w, _)| w.as_str())
        .collect();
    let mut best: Option<(usize, usize, String)> = None;
    let mut seen: HashSet<String> = HashSet::new();
    for t in texts {
        for s in split_sentences(t) {
            let key = tokenize(&s).join(" ");
            if !seen.insert(key) {
                continue;
            }
            let sentence_words = tokenize(&s);
            let words: HashSet<&str> = sentence_words.iter().map(|w| w.as_str()).collect();
            let covered = words.intersection(&shared).count();
            let total = words.len();
            let better = match &best {
                None => true,
                Some((c, tot, _)) => covered > *c || (covered == *c && total > *tot),
            };
            if better {
                best = Some((covered, total, s));
            }
        }
    }
    best.map(|(_, _, s)| s).unwrap_or_default()
}

/// What a `larp dedup --apply` run did.
#[derive(Debug, Clone, Default)]
pub struct DedupReport {
    /// Clusters found (size ≥2).
    pub clusters: usize,
    /// Size-3+ clusters distilled into one medoid record (#24).
    pub distilled: usize,
    /// Merge pointers appended (#23/#24).
    pub pointers: usize,
    /// Cluster members superseded (canonicals by distilled records,
    /// other members by pointers).
    pub superseded: usize,
}

/// Apply the dedup merge (#23/#24) to the file: for each cluster,
/// size-2 keeps the canonical live and appends one hidden merge
/// pointer superseding the member; size-3+ appends one distilled
/// medoid-sentence record superseding the canonical, plus a hidden
/// pointer per other member. Nothing is rewritten or deleted — every
/// merge is a new correction record, so the old text stays in the
/// file for audit and the merge is reversible by forgetting the
/// pointer/distilled record. Returns what the run did.
pub fn apply_dedup(path: &Path) -> Result<DedupReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let clusters = find_clusters(&data.records, now);
    let by_id: HashMap<u64, &Record> = data.records.iter().map(|r| (r.id, r)).collect();
    let mut report = DedupReport {
        clusters: clusters.len(),
        ..Default::default()
    };
    for cluster in &clusters {
        if cluster.member_ids.len() == 2 {
            let member = cluster.member_ids[1];
            append_record(path, merge_pointer(member, cluster.canonical_id))?;
            report.pointers += 1;
            report.superseded += 1;
        } else {
            let texts: Vec<&str> = cluster
                .member_ids
                .iter()
                .filter_map(|id| by_id.get(id).map(|r| r.text.as_str()))
                .collect();
            let canonical = by_id[&cluster.canonical_id];
            let mut distilled = Record::new(
                RecordType::Correction,
                cluster
                    .member_ids
                    .iter()
                    .filter_map(|id| by_id.get(id).map(|r| r.salience))
                    .fold(0.0f32, f32::max),
                0,
                distill_medoid(&texts),
            );
            distilled.supersedes = cluster.canonical_id;
            distilled.tags = canonical.tags.clone();
            distilled
                .meta
                .push((META_KIND.to_string(), KIND_MERGE.to_string()));
            distilled.meta.push((
                META_MERGED_TYPE.to_string(),
                canonical.rtype.name().to_string(),
            ));
            let distilled_id = append_record(path, distilled)?;
            report.distilled += 1;
            report.superseded += 1;
            for member in cluster.member_ids.iter().skip(1) {
                append_record(path, merge_pointer(*member, distilled_id))?;
                report.pointers += 1;
                report.superseded += 1;
            }
        }
    }
    Ok(report)
}

// ---------- Summarisation & distillation (section E, #41–#50) ----------
//
// Everything here is EXTRACTIVE and deterministic: first sentences,
// medoid sentences, keyword heuristics. No model call, no new
// dependency, no LLM summarisation anywhere in this section. A record
// that is summarised is never rewritten in place — the summary is a
// new record that supersedes the old one (the repo rule), so the old
// text stays in the file for audit and the summary is reversible by
// forgetting the summary record.

/// What a `larp summarise-aged` run (#43) did.
#[derive(Debug, Clone, Default)]
pub struct AgedSummaryReport {
    /// Episodes replaced by their 1–2 sentence summary.
    pub summarised: usize,
    /// Ids of the new summary records, in source order.
    pub summary_ids: Vec<u64>,
}

/// The ids `summarise_aged` would summarise (#43): live episodes
/// older than [`AGED_SUMMARY_DAYS`] days whose effective salience is
/// below [`AGED_SALIENCE_THRESHOLD`], and whose first 1–2 sentences
/// are not already the whole text. Shared by `summarise_aged` and
/// by `larp gc` (#77), which needs the count without writing.
pub fn aged_summary_candidates(records: &[Record], now: i64) -> Vec<u64> {
    let aged_cutoff = now - AGED_SUMMARY_DAYS * 86_400;
    visible_records(records, now)
        .into_iter()
        .filter(|r| r.rtype == RecordType::Episode)
        .filter(|r| r.timestamp <= aged_cutoff)
        .filter(|r| effective_salience(r, now) < AGED_SALIENCE_THRESHOLD)
        .filter(|r| {
            let summary = first_sentences(&r.text, 2);
            !summary.is_empty() && summary != r.text
        })
        .map(|r| r.id)
        .collect()
}

/// Replace low-salience old episodes with a short summary (#43): a
/// live episode older than [`AGED_SUMMARY_DAYS`] days whose effective
/// salience (stored salience after the 90-day halving decay — see
/// [`effective_salience`]) is below [`AGED_SALIENCE_THRESHOLD`] is
/// superseded by a correction record carrying its first 1–2 sentences
/// (`larp.kind=summary`). Facts, preferences, corrections, recent
/// episodes and high-salience old episodes are untouched, and an
/// episode whose first two sentences already ARE its whole text is
/// skipped (summarising it would save nothing). Safe to run
/// repeatedly: a summarised episode is superseded, so the next run
/// does not see it, and the summary itself is a correction, not an
/// episode, so it is never re-summarised.
pub fn summarise_aged(path: &Path) -> Result<AgedSummaryReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let by_id: HashMap<u64, &Record> = data.records.iter().map(|r| (r.id, r)).collect();
    let mut report = AgedSummaryReport::default();
    for id in aged_summary_candidates(&data.records, now) {
        let Some(r) = by_id.get(&id) else {
            continue;
        };
        let summary = first_sentences(&r.text, 2);
        let mut replacement = Record::new(RecordType::Correction, r.salience, 0, summary);
        replacement.supersedes = r.id;
        replacement.tags = r.tags.clone();
        replacement
            .meta
            .push((META_KIND.to_string(), KIND_SUMMARY.to_string()));
        let id = append_record(path, replacement)?;
        report.summary_ids.push(id);
        report.summarised += 1;
    }
    Ok(report)
}

/// What a `larp summarise-session` run (#42) did.
#[derive(Debug, Clone, Default)]
pub struct SessionSummaryReport {
    /// Id of the summary record, or `None` when no episode matched
    /// (a no-op: nothing was written).
    pub summary_id: Option<u64>,
    /// Source episodes folded into the summary.
    pub sources: usize,
    /// Ids of the source episodes, in id order.
    pub source_ids: Vec<u64>,
}

/// Roll a session's episodes into one summary record (#42). The
/// selector is a tag and/or a time window: only live episodes
/// carrying `tag` (when given) and written at or after `since` (a
/// unix timestamp, when given) are collected. The summary's text is
/// the distinct first sentence of each source episode, in id order
/// (extractive — the session's facts survive, its blow-by-blow
/// doesn't); it is stored as one episode record tagged
/// `larp.kind=session-summary` with `larp.session_sources` listing
/// the source ids, and each source is superseded by a hidden merge
/// pointer at the summary (the sources stay in the file for audit
/// and stay readable via `get`, they just stop being live). With no
/// matching episode the run is a no-op: no record is written and
/// `summary_id` is `None`.
pub fn summarise_session(
    path: &Path,
    tag: Option<&str>,
    since: Option<i64>,
) -> Result<SessionSummaryReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let mut sources: Vec<&Record> = visible_records(&data.records, now)
        .into_iter()
        .filter(|r| r.rtype == RecordType::Episode)
        .filter(|r| tag.map(|t| r.tags.iter().any(|x| x == t)).unwrap_or(true))
        .filter(|r| since.map(|s| r.timestamp >= s).unwrap_or(true))
        .collect();
    sources.sort_by_key(|r| r.id);
    if sources.is_empty() {
        return Ok(SessionSummaryReport::default());
    }
    // Distinct first sentences, in source order: two episodes that
    // open on the same sentence contribute it once.
    let mut seen: HashSet<String> = HashSet::new();
    let mut parts: Vec<String> = Vec::new();
    for r in &sources {
        let first = first_sentences(&r.text, 1);
        if first.is_empty() {
            continue;
        }
        let key = tokenize(&first).join(" ");
        let key = if key.is_empty() { first.clone() } else { key };
        if seen.insert(key) {
            parts.push(first);
        }
    }
    if parts.is_empty() {
        return Ok(SessionSummaryReport::default());
    }
    let text = parts.join(" ");
    let salience = sources.iter().map(|r| r.salience).fold(0.0f32, f32::max);
    let mut tags: Vec<String> = Vec::new();
    for r in &sources {
        for t in &r.tags {
            if !tags.contains(t) {
                tags.push(t.clone());
            }
        }
    }
    if let Some(t) = tag {
        if !tags.contains(&t.to_string()) {
            tags.push(t.to_string());
        }
    }
    let source_ids: Vec<u64> = sources.iter().map(|r| r.id).collect();
    let mut summary = Record::new(RecordType::Episode, salience, 0, text);
    summary.tags = tags;
    summary
        .meta
        .push((META_KIND.to_string(), KIND_SESSION_SUMMARY.to_string()));
    summary.meta.push((
        META_SESSION_SOURCES.to_string(),
        source_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(","),
    ));
    let summary_id = append_record(path, summary)?;
    for id in &source_ids {
        append_record(path, merge_pointer(*id, summary_id))?;
    }
    Ok(SessionSummaryReport {
        summary_id: Some(summary_id),
        sources: source_ids.len(),
        source_ids,
    })
}

/// A sentence that carries a preference, found by keyword heuristic
/// (#44). The patterns are explicit and deliberately narrow — see
/// [`extract_preferences`] — so ordinary text does not false-positive.
fn preference_sentence(sentence: &str) -> bool {
    // A question is never a preference, however it is phrased.
    if sentence.trim_end().ends_with('?') {
        return false;
    }
    let lower = sentence.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    // "prefer(s|red)" anywhere: "prefers tea over coffee".
    if words
        .iter()
        .any(|w| matches!(*w, "prefer" | "prefers" | "preferred" | "preferring"))
    {
        return true;
    }
    // "I/he/she/they/we/you like(s)/love(s)/hate(s)/dislike(s) …":
    // the pronoun subject is what separates a preference ("I like
    // tea") from a simile or a comparison ("looks like rain",
    // "tastes like coffee", "a bike like mine").
    const SUBJECTS: [&str; 7] = ["i", "he", "she", "they", "we", "you", "user"];
    const VERBS: [&str; 8] = [
        "like", "likes", "love", "loves", "hate", "hates", "dislike", "dislikes",
    ];
    for w in words.windows(2) {
        if SUBJECTS.contains(&w[0]) && VERBS.contains(&w[1]) {
            return true;
        }
    }
    // "I always …" / "I never …": a standing habit stated by the
    // subject. The pronoun anchor is the same guard as above — "the
    // weather is never predictable" has no subject pronoun and does
    // not match.
    words.len() >= 3 && SUBJECTS.contains(&words[0]) && matches!(words[1], "always" | "never")
}

/// What a `larp extract-preferences` run (#44) did.
#[derive(Debug, Clone, Default)]
pub struct ExtractReport {
    /// Episodes scanned.
    pub scanned: usize,
    /// Preference records appended.
    pub extracted: usize,
    /// Ids of the new preference records, in source order.
    pub ids: Vec<u64>,
}

/// Mine stable preferences out of episodes into short preference
/// records (#44). Each episode sentence is scanned for the explicit
/// preference patterns in `preference_sentence` — `prefer(s|red)`,
/// a subject pronoun + `like(s)/love(s)/hate(s)/dislike(s)`, or a
/// subject pronoun + `always/never` — and each matching sentence
/// becomes one short preference record (`larp.extracted_from` naming
/// the source episode). Extraction ADDS records: the source episode
/// stays live as history. A sentence that is already stored as a
/// live preference (exact or near-duplicate) is skipped, so re-running
/// extracts nothing new. Deterministic keyword heuristics, not a
/// model: a sentence either matches the documented patterns or it
/// does not.
pub fn extract_preferences(path: &Path, tag: Option<&str>) -> Result<ExtractReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let mut report = ExtractReport::default();
    for r in visible_records(&data.records, now) {
        if r.rtype != RecordType::Episode {
            continue;
        }
        if let Some(t) = tag {
            if !r.tags.iter().any(|x| x == t) {
                continue;
            }
        }
        report.scanned += 1;
        for sentence in split_sentences(&r.text) {
            if !preference_sentence(&sentence) {
                continue;
            }
            // Already mined: skip, so a second run is a no-op.
            if find_duplicate(&data.records, &sentence, now).is_some() {
                continue;
            }
            let mut pref = Record::new(RecordType::Preference, r.salience, 0, sentence);
            pref.tags = r.tags.clone();
            pref.meta
                .push((META_EXTRACTED_FROM.to_string(), r.id.to_string()));
            let id = append_record(path, pref)?;
            report.ids.push(id);
            report.extracted += 1;
        }
    }
    Ok(report)
}

/// What a `larp sleep` run (#48) did.
#[derive(Debug, Clone, Default)]
pub struct SleepReport {
    /// Aged episodes summarised (#43).
    pub summarised_aged: usize,
    /// Dedup clusters merged (#23/#24).
    pub clusters: usize,
    /// Size-3+ clusters distilled into one medoid record (#24).
    pub distilled: usize,
    /// Merge pointers appended (#23/#24).
    pub pointers: usize,
    /// Cluster members superseded.
    pub superseded: usize,
    /// Estimated tokens saved per recall: the aged episodes' old
    /// text minus their summaries, plus the dedup dry-run saving
    /// measured before the merge.
    pub tokens_saved: usize,
}

/// Nightly maintenance (#48): aged summarisation (#43) plus
/// dedup-apply merging (#23/#24), in one command designed to be run
/// by cron. Safe to run repeatedly: the second run finds no aged
/// episode left (summaries are corrections, not episodes) and no
/// cluster left (members are superseded), so it changes nothing and
/// reports zeros. `larp gc` (#77, a later batch) will subsume this
/// command; until then this is the nightly entry point.
pub fn sleep_maintenance(path: &Path) -> Result<SleepReport, String> {
    let before = read_file(path)?;
    let now = now_unix();
    // Tokens the aged summaries will save: old text minus the
    // 1–2 sentence summary, measured before the rewrite.
    let aged_cutoff = now - AGED_SUMMARY_DAYS * 86_400;
    let mut tokens_saved = 0usize;
    for r in visible_records(&before.records, now) {
        if r.rtype != RecordType::Episode
            || r.timestamp > aged_cutoff
            || effective_salience(r, now) >= AGED_SALIENCE_THRESHOLD
        {
            continue;
        }
        let summary = first_sentences(&r.text, 2);
        if summary.is_empty() || summary == r.text {
            continue;
        }
        tokens_saved += record_recall_tokens(r).saturating_sub(record_recall_tokens(&Record::new(
            RecordType::Correction,
            r.salience,
            0,
            summary,
        )));
    }
    let dedup = dedup_dry_run(&before.records, None, now);
    tokens_saved += dedup.total_tokens_saved;
    let aged = summarise_aged(path)?;
    let merged = apply_dedup(path)?;
    Ok(SleepReport {
        summarised_aged: aged.summarised,
        clusters: merged.clusters,
        distilled: merged.distilled,
        pointers: merged.pointers,
        superseded: merged.superseded,
        tokens_saved,
    })
}

/// Render a [`SleepReport`] as the `larp sleep` output (#48).
pub fn sleep_report_text(report: &SleepReport) -> String {
    format!(
        "sleep: summarised {} aged episodes, merged {} clusters ({} distilled, {} pointers, {} superseded), saved ~{} tokens per recall",
        report.summarised_aged,
        report.clusters,
        report.distilled,
        report.pointers,
        report.superseded,
        report.tokens_saved
    )
}

/// Look up the question-answering cache (#49): the most recent ledger
/// entry for exactly this query string, when the file has not changed
/// since that recall and every record it returned is still visible.
/// Returns the previously returned record ids, in recall order, or
/// `None` when there is no usable cached answer (no entry, an entry
/// from before file-stat tracking, a changed file, or a superseded,
/// expired or below-floor id) — the caller then falls through to
/// normal ranking. The file stat check is what makes the cross-session
/// cache safe: any append changes the file's length/mtime and
/// invalidates the cached answer. Visibility (not just liveness) is
/// checked so a cached answer can never resurface a record the
/// current rules hide (#54: superseded, expired, below the salience
/// floor).
pub fn qa_cache_ids(path: &Path, query: &str, now: i64) -> Option<Vec<u64>> {
    let entries = read_ledger(path);
    let entry = entries.iter().rev().find(|e| e.query == query)?;
    if entry.record_ids.is_empty() {
        return None;
    }
    let (mtime_ns, len) = match entry.file_stat {
        Some((m, l)) => (m, l),
        None => return None,
    };
    let (cur_mtime, cur_len) = crate::sidecar::file_stat(path).ok()?;
    if cur_mtime != mtime_ns || cur_len != len {
        return None;
    }
    let data = read_file(path).ok()?;
    let visible: HashSet<u64> = visible_records(&data.records, now)
        .iter()
        .map(|r| r.id)
        .collect();
    if !entry.record_ids.iter().all(|id| visible.contains(id)) {
        return None;
    }
    Some(entry.record_ids.clone())
}

/// One cluster in a [`DedupDryRun`]: the canonical that would survive
/// and the tokens the other members would cost per recall.
#[derive(Debug, Clone)]
pub struct DedupClusterReport {
    pub canonical_id: u64,
    pub member_ids: Vec<u64>,
    /// Sum of the non-canonical members' token costs, exact count
    /// when the bundled tokenizer is available, else the chars/4
    /// estimate — the same measure the recall budget uses.
    pub tokens_saved: usize,
}

/// What `larp dedup --dry-run` (#29) found: duplicate clusters and
/// vector-duplicate pairs, and the tokens the clusters would save
/// per recall. Vector pairs are listed but NOT added to the total:
/// a pair the text dedup missed may still overlap a text cluster,
/// and counting it twice would overstate the saving.
#[derive(Debug, Clone, Default)]
pub struct DedupDryRun {
    pub clusters: Vec<DedupClusterReport>,
    pub vector_pairs: Vec<sidecar::VectorDuplicate>,
    pub total_tokens_saved: usize,
}

/// Tokens one record costs in a recall: the exact count when the
/// bundled tokenizer is available, else the chars/4 estimate
/// ([`Record::est_tokens`]). #82: a v4 record's stored count (the
/// full-text count from write time) wins over recomputing.
pub fn record_recall_tokens(record: &Record) -> usize {
    record
        .stored_tokens
        .unwrap_or_else(|| token_counter().count(&record.text))
}

/// True when the file at `path` is a v4 file (reads only the 8-byte
/// header; a missing or unreadable file reads as "not v4").
pub fn file_is_v4(path: &Path) -> bool {
    match std::fs::read(path) {
        Ok(bytes) => {
            bytes.len() >= 8
                && &bytes[0..4] == MAGIC
                && u16::from_le_bytes(bytes[4..6].try_into().unwrap()) == 4
        }
        Err(_) => false,
    }
}

/// Ids of records that are the base of a live delta frame (#37): the
/// supersedes targets of live records stored as deltas. Compaction
/// must never drop these — a delta without its base cannot be
/// reconstructed.
pub fn delta_base_ids(records: &[Record], now: i64) -> HashSet<u64> {
    live_records(records, now)
        .iter()
        .filter(|r| r.is_delta && r.supersedes != 0)
        .map(|r| r.supersedes)
        .collect()
}

/// Compute a [`DedupDryRun`] without touching the file (#29).
/// `sidecar` is `None` when no `.vec` exists — vector duplicates
/// are then simply absent, and the caller says so.
pub fn dedup_dry_run(
    records: &[Record],
    sidecar: Option<&sidecar::Sidecar>,
    now: i64,
) -> DedupDryRun {
    let by_id: HashMap<u64, &Record> = records.iter().map(|r| (r.id, r)).collect();
    let mut out = DedupDryRun::default();
    for cluster in find_clusters(records, now) {
        let tokens_saved: usize = cluster
            .member_ids
            .iter()
            .skip(1)
            .filter_map(|id| by_id.get(id).map(|r| record_recall_tokens(r)))
            .sum();
        out.total_tokens_saved += tokens_saved;
        out.clusters.push(DedupClusterReport {
            canonical_id: cluster.canonical_id,
            member_ids: cluster.member_ids,
            tokens_saved,
        });
    }
    if let Some(s) = sidecar {
        out.vector_pairs = sidecar::find_vector_duplicates(s, VECTOR_DUPLICATE_COSINE);
    }
    out
}

/// Cosine at or above which two sidecar vectors count as duplicates
/// (#28). Deliberately high: MiniLM gives near-identical vectors to
/// paraphrases, so a lower threshold would flag records the text
/// dedup already handles.
pub const VECTOR_DUPLICATE_COSINE: f32 = 0.99;

/// Render a [`DedupDryRun`] as the `larp dedup --dry-run` output
/// (#29): clusters with their per-recall token cost, vector-duplicate
/// pairs, and the grand total. Read-only by construction — it takes
/// already-loaded records and an optional sidecar.
pub fn dedup_dry_run_text(
    records: &[Record],
    sidecar: Option<&sidecar::Sidecar>,
    now: i64,
) -> String {
    let run = dedup_dry_run(records, sidecar, now);
    let mut out = String::from("dedup dry run (no changes made):\n");
    out.push_str(&format!("clusters: {}\n", run.clusters.len()));
    for c in &run.clusters {
        let members: Vec<String> = c.member_ids.iter().map(|id| format!("#{id}")).collect();
        out.push_str(&format!(
            "  cluster canonical #{} members {} would save {} tokens per recall\n",
            c.canonical_id,
            members.join(" "),
            c.tokens_saved
        ));
    }
    match sidecar {
        None => out.push_str("vector duplicates: no sidecar — run `larp index` first\n"),
        Some(_) => {
            out.push_str(&format!(
                "vector duplicates (cosine >= {}): {}\n",
                VECTOR_DUPLICATE_COSINE,
                run.vector_pairs.len()
            ));
            let by_id: HashMap<u64, &Record> = records.iter().map(|r| (r.id, r)).collect();
            for p in &run.vector_pairs {
                let cost = by_id
                    .get(&p.b)
                    .map(|r| record_recall_tokens(r))
                    .unwrap_or(0);
                out.push_str(&format!(
                    "  #{} ~ #{} cosine {:.3} ({} tokens, not counted in the total — may overlap a text cluster)\n",
                    p.a, p.b, p.cosine, cost
                ));
            }
        }
    }
    out.push_str(&format!(
        "would save ~{} tokens per recall\n",
        run.total_tokens_saved
    ));
    out
}

/// What a `larp dedup --compact` run (#30) did.
#[derive(Debug, Clone, Default)]
pub struct CompactReport {
    /// Merge pointers removed.
    pub pointers_removed: usize,
    /// Dead records superseded by a merge that were removed with
    /// their pointer/merged record.
    pub targets_removed: usize,
    /// Records left in the file.
    pub kept: usize,
    /// File bytes before / after.
    pub bytes_before: u64,
    pub bytes_after: u64,
    /// Where the removed records were saved first (a valid `.larp`
    /// file holding exactly the removed records), or `None` when
    /// nothing was removed.
    pub backup: Option<PathBuf>,
}

/// Compact merge tombstones (#30): rewrite the file without the
/// merge pointers and their dead targets. A pointer and its target go
/// together — removing a live pointer's target alone would revive
/// nothing (the pointer is what kills it), but removing the pointer
/// without the target would leave a dead record behind; removing
/// both keeps the file consistent. Dead targets of live merged
/// records (#21's union, #24's distilled sentence) go too: their
/// content survives in the merged record.
///
/// Never removed: live records, forget markers (they are not merge
/// tombstones — leave them alone), records superseded by a non-merge
/// correction, and dead merge pointers (a pointer superseded by a
/// later correction may have a revived target; `larp gc` #77 owns
/// the general case). Save-first (LARP-10's rule): the removed
/// records are written to a `<file>.compacted-<ts>` backup — a valid
/// `.larp` file holding exactly those records — before anything is
/// dropped. When nothing is removable the file is left untouched and
/// no backup is created.
/// The record ids `compact_merge_tombstones` would remove (#30):
/// live merge pointers plus their dead targets, and dead records
/// superseded by a live merged record. Forget markers are never in
/// the set — removing one would revive its target (liveness depends
/// on the marker superseding), so compaction keeps them. Shared by
/// `compact_merge_tombstones` and by `larp gc` (#77/#78), which
/// needs the count without writing.
fn merge_tombstone_removal(records: &[Record], now: i64) -> HashSet<u64> {
    let live_ids: HashSet<u64> = live_records(records, now).iter().map(|r| r.id).collect();
    // Live merge corrections (pointers and merged records) and the
    // dead records they supersede.
    let live_merge_targets: HashSet<u64> = records
        .iter()
        .filter(|r| live_ids.contains(&r.id) && (r.is_merge_pointer() || r.is_merge_record()))
        .map(|r| r.supersedes)
        .collect();
    let mut remove: HashSet<u64> = HashSet::new();
    for r in records {
        if r.is_forget_marker() {
            continue;
        }
        // A live merge pointer goes with its dead target; a dead
        // record superseded by a live merged record goes with it.
        let live_pointer = r.is_merge_pointer() && live_ids.contains(&r.id);
        let dead_target = !live_ids.contains(&r.id) && live_merge_targets.contains(&r.id);
        if live_pointer || dead_target {
            remove.insert(r.id);
        }
    }
    remove
}

pub fn compact_merge_tombstones(path: &Path) -> Result<CompactReport, String> {
    let _guard = acquire_lock(path)?;
    let bytes_before = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let data = read_file(path)?;
    let now = now_unix();
    let mut remove = merge_tombstone_removal(&data.records, now);
    // #37: a live delta's base must survive compaction (the delta
    // reconstructs from it). Keep the base AND the merge pointer
    // that points at it — removing the pointer alone would revive
    // the target, so the whole pointer+target pair stays.
    let bases = delta_base_ids(&data.records, now);
    remove.retain(|id| !bases.contains(id));
    for r in &data.records {
        if r.is_merge_pointer() && bases.contains(&r.supersedes) {
            remove.remove(&r.id);
        }
    }
    let pointers_removed = data
        .records
        .iter()
        .filter(|r| remove.contains(&r.id) && r.is_merge_pointer())
        .count();
    let targets_removed = remove.len() - pointers_removed;
    if remove.is_empty() {
        return Ok(CompactReport {
            kept: data.records.len(),
            bytes_before,
            bytes_after: bytes_before,
            ..Default::default()
        });
    }
    let removed: Vec<&Record> = data
        .records
        .iter()
        .filter(|r| remove.contains(&r.id))
        .collect();
    let removed_owned: Vec<Record> = removed.iter().map(|r| (*r).clone()).collect();
    let backup_bytes = crate::v4::build_file_bytes(&removed_owned, &[], None, 0, None)?;
    let backup = save_sibling_backup(path, "compacted", &backup_bytes)?;
    let kept: Vec<Record> = data
        .records
        .iter()
        .filter(|r| !remove.contains(&r.id))
        .cloned()
        .collect();
    let kept_len = kept.len();
    write_file_inner(path, &kept)?;
    let bytes_after = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(CompactReport {
        pointers_removed,
        targets_removed,
        kept: kept_len,
        bytes_before,
        bytes_after,
        backup: Some(backup),
    })
}

// ---------- Eviction, TTL & lifecycle (section H, #72–#80) ----------
//
// Every eviction step archives first or backs up first — the LARP-10
// save-first rule applies to deletions. Forgetting via markers is
// audit-preserving (the record stays in the file); anything that
// actually removes bytes from the file saves those bytes to a
// backup/archive file first. A live record's bytes are never deleted
// without a backup.

/// Copy whole records into a sibling file `<file>.<tag>-<unix_ts>.larp`
/// (created exclusively, never overwriting), as a valid `.larp` file
/// holding exactly those records — the `.larp` sibling of
/// [`save_sibling_backup`], whose backups carry no suffix. Used by
/// the eviction steps that must keep a readable copy of what they
/// removed (`forget-below` #73).
fn save_sibling_larp(path: &Path, tag: &str, records: &[&Record]) -> Result<PathBuf, String> {
    let owned: Vec<Record> = records.iter().map(|r| (*r).clone()).collect();
    let bytes = crate::v4::build_file_bytes(&owned, &[], None, 0, None)?;
    let base = format!("{}.{}-{}.larp", path.display(), tag, now_unix());
    for n in 0..100u32 {
        let candidate = if n == 0 {
            PathBuf::from(&base)
        } else {
            PathBuf::from(format!(
                "{}.{}-{}-{}.larp",
                path.display(),
                tag,
                now_unix(),
                n
            ))
        };
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(mut f) => {
                f.write_all(&bytes).map_err(|e| e.to_string())?;
                f.sync_data().map_err(|e| e.to_string())?;
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    Err(format!(
        "could not create a unique backup for {tag} next to {}",
        path.display()
    ))
}

/// Live records whose effective salience is below `floor` (#73): the
/// eviction candidates. Markers and merge pointers are never
/// candidates (they carry no knowledge), and neither are superseded
/// or expired records (already dead — nothing to forget). A record
/// is below the floor either because it was stored low or because
/// #72's decay dragged it there.
pub fn below_floor_candidates(records: &[Record], now: i64, floor: f32) -> Vec<u64> {
    live_records(records, now)
        .into_iter()
        .filter(|r| !r.is_forget_marker() && !r.is_merge_pointer())
        .filter(|r| effective_salience(r, now) < floor as f64)
        .map(|r| r.id)
        .collect()
}

/// What a `larp forget-below` run (#73) did.
#[derive(Debug, Clone, Default)]
pub struct ForgetBelowReport {
    /// Records forgotten (forget markers appended).
    pub forgotten: usize,
    /// Ids of the forgotten records, in file order.
    pub forgotten_ids: Vec<u64>,
    /// Where the forgotten records were saved first — a valid
    /// `.larp` file holding exactly them — or `None` when nothing
    /// was forgotten (or on a dry run).
    pub backup: Option<PathBuf>,
}

/// Auto-forget below a salience floor (#73): live records whose
/// effective salience (after #72's decay) is below `floor` are
/// forgotten — their full data is saved first to a
/// `<file>.forgotten-<ts>.larp` backup (a valid readable `.larp`
/// file, not a text dump), then each is forgotten by appending a
/// forget marker (audit-preserving: the record stays in the file,
/// hidden, and forgetting the marker would revive it). The default
/// floor is [`SALIENCE_FLOOR`] (0.2) — the #54 visibility floor, so
/// the candidates are exactly the records already invisible.
/// `--dry-run` reports what would be forgotten without changing
/// anything (and writes no backup). Safe to run repeatedly: a
/// forgotten record is not live, so the next run does not see it.
pub fn forget_below(path: &Path, floor: f32, dry_run: bool) -> Result<ForgetBelowReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let ids = below_floor_candidates(&data.records, now, floor);
    if dry_run || ids.is_empty() {
        return Ok(ForgetBelowReport {
            forgotten: ids.len(),
            forgotten_ids: ids,
            backup: None,
        });
    }
    let victims: Vec<&Record> = data
        .records
        .iter()
        .filter(|r| ids.contains(&r.id))
        .collect();
    let backup = save_sibling_larp(path, "forgotten", &victims)?;
    for id in &ids {
        append_record(path, forget_marker(*id))?;
    }
    Ok(ForgetBelowReport {
        forgotten: ids.len(),
        forgotten_ids: ids,
        backup: Some(backup),
    })
}

/// Minimum recorded recalls before zero-credit eviction (#75) may
/// evict anything: 50. A fresh file with no history evicts nothing.
pub const ZERO_CREDIT_MIN_RECALLS: usize = 50;

/// How many times each record id was returned, across ledger
/// entries — the ledger return count (#75/#79). The honest
/// "was this useful" measure we have: a record returned 20 times
/// earned its keep, one returned never did not.
pub fn ledger_return_counts(entries: &[RecallLedgerEntry]) -> HashMap<u64, usize> {
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for e in entries {
        for id in &e.record_ids {
            *counts.entry(*id).or_insert(0) += 1;
        }
    }
    counts
}

/// Zero-credit eviction candidates (#75): live, visible, non-marker,
/// non-pointer records with zero ledger returns that have had their
/// chance — at least `min_recalls` recalls recorded since the record
/// was created. The "since creation" gate is what makes this honest
/// and idempotent: a record created after the recall history has had
/// no chance yet (a fresh file evicts nothing), and a summary a `gc`
/// run just created has had zero recalls since its creation, so the
/// next `gc` does not evict its own summaries. Corrections are never
/// candidates: forgetting a correction revives the record it
/// supersedes, so evicting one would resurrect the knowledge it
/// replaced — a correction's usefulness is inherited from the record
/// it corrects. Below-floor records are not candidates either
/// (visible_records already excludes them; #73 owns that floor).
pub fn zero_credit_candidates(
    records: &[Record],
    entries: &[RecallLedgerEntry],
    min_recalls: usize,
    now: i64,
) -> Vec<u64> {
    let returns = ledger_return_counts(entries);
    visible_records(records, now)
        .into_iter()
        .filter(|r| r.rtype != RecordType::Correction)
        .filter(|r| returns.get(&r.id).copied().unwrap_or(0) == 0)
        .filter(|r| entries.iter().filter(|e| e.ts >= r.timestamp).count() >= min_recalls)
        .map(|r| r.id)
        .collect()
}

/// What a `larp evict-zero-credit` run (#75) did.
#[derive(Debug, Clone, Default)]
pub struct ZeroCreditReport {
    /// Records summarised (a summary correction now supersedes them).
    pub summarised: usize,
    /// Records forgotten (forget markers appended).
    pub forgotten: usize,
    /// Ids of the new summary records, in source order.
    pub summary_ids: Vec<u64>,
    /// Ids of the forgotten records, in source order.
    pub forgotten_ids: Vec<u64>,
}

/// Summarise a record the way #43 does: its first 1–2 sentences as a
/// correction superseding it (`larp.kind=summary`), same salience,
/// same tags. Returns the new summary's id, or `None` when the
/// summary would be the whole text already (nothing to shrink — the
/// caller still forgets the original; the eviction is the point).
fn summarise_one(path: &Path, r: &Record) -> Result<Option<u64>, String> {
    let summary = first_sentences(&r.text, 2);
    if summary.is_empty() || summary == r.text {
        return Ok(None);
    }
    let mut replacement = Record::new(RecordType::Correction, r.salience, 0, summary);
    replacement.supersedes = r.id;
    replacement.tags = r.tags.clone();
    replacement
        .meta
        .push((META_KIND.to_string(), KIND_SUMMARY.to_string()));
    let id = append_record(path, replacement)?;
    Ok(Some(id))
}

/// TRACE credit drives eviction (#75): live records with zero ledger
/// returns after at least `min_recalls` recorded recalls are
/// summarised first (extractive 1–2 sentence summary via a
/// superseding correction, like #43 — the summary stays live) and
/// the original is then forgotten (a forget marker on top of the
/// summary, so the eviction sticks even if the summary is later
/// forgotten: the marker keeps the original dead). A record whose
/// summary would be its whole text is forgotten without a summary.
/// `--dry-run` reports without changing anything. Safe to run
/// repeatedly: a forgotten record is not live, and a summary is a
/// correction (never a candidate), so the next run finds nothing
/// new — and the per-record "recalls since creation" gate means a
/// summary created by this run can never be a candidate in the next.
pub fn evict_zero_credit(
    path: &Path,
    min_recalls: usize,
    dry_run: bool,
) -> Result<ZeroCreditReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let entries = read_ledger(path);
    let ids = zero_credit_candidates(&data.records, &entries, min_recalls, now);
    if dry_run {
        // Count the summaries a real run would write (a record whose
        // first 1–2 sentences already are its whole text gets none).
        let by_id: HashMap<u64, &Record> = data.records.iter().map(|r| (r.id, r)).collect();
        let summarised = ids
            .iter()
            .filter(|id| {
                by_id.get(id).is_some_and(|r| {
                    let s = first_sentences(&r.text, 2);
                    !s.is_empty() && s != r.text
                })
            })
            .count();
        return Ok(ZeroCreditReport {
            summarised,
            forgotten: ids.len(),
            forgotten_ids: ids,
            ..Default::default()
        });
    }
    let mut report = ZeroCreditReport::default();
    let by_id: HashMap<u64, &Record> = data.records.iter().map(|r| (r.id, r)).collect();
    for id in &ids {
        let Some(r) = by_id.get(id) else {
            continue;
        };
        if let Some(summary_id) = summarise_one(path, r)? {
            report.summary_ids.push(summary_id);
            report.summarised += 1;
        }
        append_record(path, forget_marker(*id))?;
        report.forgotten_ids.push(*id);
        report.forgotten += 1;
    }
    Ok(report)
}

/// What a `larp end-session` run (#76) did.
#[derive(Debug, Clone, Default)]
pub struct EndSessionReport {
    /// Episodes forgotten (forget markers appended).
    pub forgotten: usize,
    /// Ids of the forgotten episodes, in file order.
    pub forgotten_ids: Vec<u64>,
}

/// Promote a session-scoped episode (#76): remove its session
/// scoping so a later `larp end-session` leaves it alone. larp has
/// no in-place rewrite (corrections are new records that supersede
/// old ones), so promotion appends a correction carrying the
/// episode's text, salience, TTL and tags, with all its metadata
/// except `larp.session`, marked `larp.promoted_from=episode` — and
/// superseding the episode. The episode itself is then superseded
/// (not live), and the correction is a correction, not an episode,
/// so `end-session` (episodes only) skips it on both counts. The
/// text is preserved verbatim, so recall shows the same memory
/// under its new id; the full history stays in the file for audit.
/// Errors when the record does not exist, is not live, is not an
/// episode, or carries no session tag.
pub fn promote_record(path: &Path, id: u64) -> Result<u64, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let r = data
        .records
        .iter()
        .find(|r| r.id == id)
        .ok_or_else(|| format!("no such record #{id}"))?;
    if r.rtype != RecordType::Episode {
        return Err(format!(
            "record #{id} is a {}, not an episode (only episodes are session-scoped)",
            r.rtype.name()
        ));
    }
    if meta_value(r, META_SESSION).is_none() {
        return Err(format!("record #{id} is not session-scoped"));
    }
    if !live_records(&data.records, now)
        .iter()
        .any(|live| live.id == id)
    {
        return Err(format!("record #{id} is not live"));
    }
    let mut replacement = Record::new(
        RecordType::Correction,
        r.salience,
        r.ttl_secs,
        r.text.clone(),
    );
    replacement.supersedes = id;
    replacement.tags = r.tags.clone();
    replacement.meta = r
        .meta
        .iter()
        .filter(|(k, _)| k != META_SESSION)
        .cloned()
        .collect();
    replacement.meta.push((
        META_PROMOTED_FROM.to_string(),
        RecordType::Episode.name().to_string(),
    ));
    append_record(path, replacement)
}

/// End a session (#76): forget every live episode carrying the
/// session tag `larp.session=<session_id>` that was NOT promoted.
/// Promotion supersedes the episode with a correction, so a promoted
/// episode is not live (and is not an episode any more) — the live
/// episodes carrying the tag are by definition the unpromoted ones.
/// Facts, preferences and corrections are never session-scoped, so
/// they are untouched even when they carry the tag by hand. Ending a
/// session with no live episodes is a no-op with an empty report.
/// Safe to run repeatedly: a forgotten episode is not live, so the
/// next run finds nothing.
pub fn end_session(path: &Path, session_id: &str) -> Result<EndSessionReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let ids: Vec<u64> = live_records(&data.records, now)
        .into_iter()
        .filter(|r| r.rtype == RecordType::Episode)
        .filter(|r| meta_value(r, META_SESSION) == Some(session_id))
        .map(|r| r.id)
        .collect();
    let mut report = EndSessionReport::default();
    for id in &ids {
        append_record(path, forget_marker(*id))?;
        report.forgotten_ids.push(*id);
        report.forgotten += 1;
    }
    Ok(report)
}

// ---------- Archives (#79/#80) ----------

/// Archive files next to a data file (#80): `<file>.archive-*.larp`,
/// sorted by name (so the oldest archive's copy of a record wins on
/// an id collision). A relative file with no directory component
/// searches the current directory.
pub fn archive_paths(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let parent = path.parent().unwrap_or(Path::new("."));
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let prefix = format!("{name}.archive-");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(parent) {
        for e in rd.flatten() {
            if let Some(n) = e.file_name().to_str() {
                if n.starts_with(&prefix) && n.ends_with(".larp") {
                    out.push(e.path());
                }
            }
        }
    }
    out.sort();
    out
}

/// All records in the archive files (#80), merged, deduped by id
/// (first occurrence wins). A file that cannot be read is skipped:
/// archives are backups, and a torn one must not break an archive
/// search. Default recall never calls this — only `recall --archive`.
pub fn read_archives(path: &Path) -> Vec<Record> {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out: Vec<Record> = Vec::new();
    // #90: the main file's cold segment is the newest archive — its
    // records come first; the `<file>.archive-*.larp` files follow.
    // A record in both places is returned once (the cold copy wins).
    if let Ok(data) = read_file_with(
        path,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    ) {
        for r in data.cold {
            if seen.insert(r.id) {
                out.push(r);
            }
        }
    }
    for ap in archive_paths(path) {
        if let Ok(data) = read_file(&ap) {
            for r in data.records {
                if seen.insert(r.id) {
                    out.push(r);
                }
            }
        }
    }
    out
}

/// The archive file for a date (#79): `<file>.archive-<YYYY-MM-DD>.larp`.
fn archive_path_for(path: &Path, date: (i64, u32, u32)) -> PathBuf {
    let (y, m, d) = date;
    PathBuf::from(format!(
        "{}.archive-{y:04}-{m:02}-{d:02}.larp",
        path.display()
    ))
}

/// What a `larp gc --keep N` step (#79) did.
#[derive(Debug, Clone, Default)]
pub struct ArchiveReport {
    /// Records archived (and forgotten in the main file).
    pub archived: usize,
    /// Ids of the archived records, in value order (lowest first).
    pub archived_ids: Vec<u64>,
    /// The archive file they were written to, or `None` when
    /// nothing was archived (or on a dry run).
    pub archive_path: Option<PathBuf>,
    /// Live records kept in the main file.
    pub kept: usize,
}

/// Retain the `keep` highest-value live records, archive the rest
/// (#79). VALUE is defined explicitly: ledger return count first
/// (the honest "was this useful" measure — see
/// [`ledger_return_counts`]), effective salience as the tiebreak,
/// lowest id last for determinism. With an empty ledger there are no
/// return counts, so the ranking falls back to effective salience
/// alone. The archived records are written to a dated file
/// `<file>.archive-<YYYY-MM-DD>.larp` — a valid readable `.larp`
/// file holding them with their original ids — merging into today's
/// archive when one already exists (ids already archived are not
/// duplicated), and then forgotten in the main file via markers
/// (audit-preserving: the record stays in the file, hidden).
/// `--dry-run` reports without changing anything. Safe to run
/// repeatedly: an archived record is not live, so the next run does
/// not see it.
pub fn archive_low_value(path: &Path, keep: usize, dry_run: bool) -> Result<ArchiveReport, String> {
    let data = read_file(path)?;
    let now = now_unix();
    let entries = read_ledger(path);
    let returns = ledger_return_counts(&entries);
    let mut ranked: Vec<&Record> = live_records(&data.records, now)
        .into_iter()
        .filter(|r| !r.is_forget_marker() && !r.is_merge_pointer())
        .collect();
    ranked.sort_by(|a, b| {
        returns
            .get(&b.id)
            .copied()
            .unwrap_or(0)
            .cmp(&returns.get(&a.id).copied().unwrap_or(0))
            .then(
                effective_salience(b, now)
                    .partial_cmp(&effective_salience(a, now))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.id.cmp(&b.id))
    });
    if ranked.len() <= keep {
        return Ok(ArchiveReport {
            kept: ranked.len(),
            ..Default::default()
        });
    }
    let victims: Vec<&Record> = ranked[keep..].to_vec();
    let victim_ids: Vec<u64> = victims.iter().map(|r| r.id).collect();
    if dry_run {
        return Ok(ArchiveReport {
            archived: victims.len(),
            archived_ids: victim_ids,
            kept: keep,
            ..Default::default()
        });
    }
    let archive_path = archive_path_for(path, civil_from_unix(now));
    let mut all: Vec<Record> = match read_file(&archive_path) {
        Ok(existing) => existing.records,
        Err(_) => Vec::new(),
    };
    let have: HashSet<u64> = all.iter().map(|r| r.id).collect();
    for r in &victims {
        if !have.contains(&r.id) {
            all.push((*r).clone());
        }
    }
    write_file(&archive_path, &all)?;
    for id in &victim_ids {
        append_record(path, forget_marker(*id))?;
    }
    Ok(ArchiveReport {
        archived: victims.len(),
        archived_ids: victim_ids,
        archive_path: Some(archive_path),
        kept: keep,
    })
}

// ---------- Garbage collection (#77) ----------

/// Options for [`gc_maintenance`].
#[derive(Debug, Clone)]
pub struct GcOptions {
    /// Report what would happen without changing anything.
    pub dry_run: bool,
    /// Retain this many highest-value live records, archive the
    /// rest (#79). `None` skips the archive step.
    pub keep: Option<usize>,
    /// Minimum recorded recalls before zero-credit eviction (#75).
    pub min_recalls: usize,
    /// Salience floor for the auto-forget step (#73).
    pub floor: f32,
}

impl Default for GcOptions {
    fn default() -> Self {
        GcOptions {
            dry_run: false,
            keep: None,
            min_recalls: ZERO_CREDIT_MIN_RECALLS,
            floor: SALIENCE_FLOOR,
        }
    }
}

/// What a `larp gc` run (#77) did.
#[derive(Debug, Clone, Default)]
pub struct GcReport {
    /// Dedup clusters merged (#23/#24).
    pub merged_clusters: usize,
    /// Size-3+ clusters distilled into one medoid record (#24).
    pub distilled: usize,
    /// Merge pointers appended (#23/#24).
    pub pointers: usize,
    /// Cluster members superseded.
    pub superseded: usize,
    /// Aged episodes summarised (#43).
    pub summarised_aged: usize,
    /// Records forgotten below the floor (#73).
    pub forgotten_below_floor: usize,
    /// Ids forgotten below the floor.
    pub forgotten_below_floor_ids: Vec<u64>,
    /// Backup holding the below-floor records, if any (#73).
    pub below_floor_backup: Option<PathBuf>,
    /// Zero-credit records summarised (#75).
    pub zero_credit_summarised: usize,
    /// Zero-credit records forgotten (#75).
    pub zero_credit_forgotten: usize,
    /// Ids of the zero-credit summary records.
    pub zero_credit_summary_ids: Vec<u64>,
    /// Merge tombstones removed by compaction (#78): pointers +
    /// targets.
    pub tombstones_removed: usize,
    /// Backup holding the compacted tombstones, if any (#30).
    pub tombstone_backup: Option<PathBuf>,
    /// Records archived by the `--keep` step (#79).
    pub archived: usize,
    /// Archive file, if the `--keep` step archived anything.
    pub archive_path: Option<PathBuf>,
    /// Records moved to the cold segment by this run (#90).
    pub cold_moved: usize,
    /// Live records left in the file.
    pub kept_live: usize,
    /// File bytes before / after.
    pub bytes_before: u64,
    pub bytes_after: u64,
    /// Estimated tokens saved per recall (aged-summary + dedup
    /// savings, measured before the run like `larp sleep` does).
    /// Forgotten records save no recall tokens — below-floor and
    /// zero-credit records were already invisible or never
    /// returned — they save load and scan cost instead.
    pub tokens_saved: usize,
}

/// Tokens one `gc` run saves per recall, measured before the run
/// like [`sleep_maintenance`] does: aged-summary savings (old text
/// minus the 1–2 sentence summary) plus the dedup dry-run saving.
fn gc_tokens_saved_estimate(records: &[Record], now: i64) -> usize {
    let mut saved = 0usize;
    for id in aged_summary_candidates(records, now) {
        if let Some(r) = records.iter().find(|r| r.id == id) {
            let summary = first_sentences(&r.text, 2);
            saved += record_recall_tokens(r).saturating_sub(record_recall_tokens(&Record::new(
                RecordType::Correction,
                r.salience,
                0,
                summary,
            )));
        }
    }
    saved += dedup_dry_run(records, None, now).total_tokens_saved;
    saved
}

/// One command that dedups, merges, summarises, expires and compacts
/// (#77), in a safe order:
///
/// 1. dedup-apply merging (#23/#24),
/// 2. aged summarisation (#43),
/// 3. auto-forget below the floor (#73),
/// 4. zero-credit summarise-and-forget (#75),
/// 5. tombstone compaction (#30/#78),
/// 6. `--keep` archiving (#79, only when `keep` is set).
///
/// Every step archives first or backs up first (see the section
/// header): forgetting is marker-based, compaction saves a backup.
/// `larp gc` subsumes `larp sleep` (#48) for the summarisation
/// steps — sleep stays as the lighter nightly entry point.
/// Idempotent: a second run reports 0 changes — dedup finds no live
/// cluster left, aged summarisation finds no old low-salience
/// episode left, forget-below finds no live below-floor record, the
/// zero-credit gate (recalls since creation) never fires on a summary
/// this run just created, and compaction finds no tombstone left.
/// `--dry-run` reports the same numbers without changing anything.
/// What a cold move did (#90).
pub struct ColdReport {
    /// Hot records moved to the cold segment.
    pub moved: usize,
    /// Their ids, ascending.
    pub moved_ids: Vec<u64>,
}

/// Move records older than a year into the cold segment (#90), where
/// default recall never looks. A record moves only with its whole
/// supersession chain, and only when EVERY member of the chain is
/// older than a year — otherwise hot-only liveness would be wrong
/// (a live correction in the hot file could not supersede a cold
/// target, and a cold killer could not be revived by a hot forget).
/// Records already cold stay cold. Idempotent: a second run moves 0.
/// `dry_run` predicts without writing.
pub fn move_old_to_cold(path: &Path, dry_run: bool) -> Result<ColdReport, String> {
    let _guard = acquire_lock(path)?;
    let data = read_file_with(
        path,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )?;
    let now = now_unix();
    let cutoff = now - crate::v4::COLD_AGE_DAYS * 86400;
    // Undirected supersession graph over all records (hot + cold):
    // edges between a correction and its target.
    let all: Vec<&Record> = data.records.iter().chain(data.cold.iter()).collect();
    let by_id: HashMap<u64, &Record> = all.iter().map(|r| (r.id, *r)).collect();
    let mut edges: HashMap<u64, Vec<u64>> = HashMap::new();
    for r in &all {
        if r.rtype == RecordType::Correction && r.supersedes != 0 {
            edges.entry(r.id).or_default().push(r.supersedes);
            edges.entry(r.supersedes).or_default().push(r.id);
        }
    }
    let hot_ids: HashSet<u64> = data.records.iter().map(|r| r.id).collect();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut moved_ids: Vec<u64> = Vec::new();
    for r in &all {
        if seen.contains(&r.id) {
            continue;
        }
        // One connected component (one supersession chain).
        let mut comp: Vec<u64> = Vec::new();
        let mut stack = vec![r.id];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            comp.push(id);
            if let Some(ns) = edges.get(&id) {
                for n in ns {
                    if !seen.contains(n) {
                        stack.push(*n);
                    }
                }
            }
        }
        // The chain moves only when every member is older than a
        // year (a missing member — a dangling supersedes — cannot
        // block the move).
        let all_old = comp.iter().all(|id| {
            by_id
                .get(id)
                .map(|rec| rec.timestamp < cutoff)
                .unwrap_or(true)
        });
        if all_old {
            for id in comp {
                if hot_ids.contains(&id) {
                    moved_ids.push(id);
                }
            }
        }
    }
    moved_ids.sort_unstable();
    if dry_run || moved_ids.is_empty() {
        return Ok(ColdReport {
            moved: moved_ids.len(),
            moved_ids,
        });
    }
    let moved_set: HashSet<u64> = moved_ids.iter().copied().collect();
    let hot: Vec<Record> = data
        .records
        .iter()
        .filter(|r| !moved_set.contains(&r.id))
        .cloned()
        .collect();
    let mut cold: Vec<Record> = data.cold.clone();
    cold.extend(
        data.records
            .iter()
            .filter(|r| moved_set.contains(&r.id))
            .cloned(),
    );
    cold.sort_by_key(|r| r.id);
    write_file_split(path, &hot, &cold)?;
    Ok(ColdReport {
        moved: moved_ids.len(),
        moved_ids,
    })
}

pub fn gc_maintenance(path: &Path, opts: &GcOptions) -> Result<GcReport, String> {
    let bytes_before = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let before = read_file(path)?;
    let now = now_unix();
    let tokens_saved = gc_tokens_saved_estimate(&before.records, now);
    if opts.dry_run {
        let dry = dedup_dry_run(&before.records, None, now);
        let (merged_clusters, distilled, pointers, superseded) = dedup_plan_counts(&dry.clusters);
        let summarised_aged = aged_summary_candidates(&before.records, now).len();
        let below_ids = below_floor_candidates(&before.records, now, opts.floor);
        let entries = read_ledger(path);
        let zero_ids = zero_credit_candidates(&before.records, &entries, opts.min_recalls, now);
        let zero_summarised = zero_ids
            .iter()
            .filter(|id| {
                before
                    .records
                    .iter()
                    .find(|r| &r.id == *id)
                    .is_some_and(|r| {
                        let s = first_sentences(&r.text, 2);
                        !s.is_empty() && s != r.text
                    })
            })
            .count();
        let tombstones = merge_tombstone_removal(&before.records, now).len();
        let cold = move_old_to_cold(path, true)?;
        // Predicted live count after the run, computed on the
        // pre-run file: dedup folds each cluster to one live record
        // (net -superseded +distilled); aged summarisation replaces
        // one live record with one (net 0); forget-below removes
        // records that were already invisible, so it does not move
        // the visible count; zero-credit removes visible records;
        // the keep step archives down to `keep`. Steps can overlap
        // on the same record (a dedup member can also be a
        // zero-credit candidate), so this is a prediction, not a
        // promise — the real run re-reads the file at every step.
        let visible_now = visible_records(&before.records, now).len();
        let after_steps = visible_now
            .saturating_sub(superseded)
            .saturating_add(distilled)
            .saturating_sub(zero_ids.len());
        let archived = match opts.keep {
            Some(keep) => after_steps.saturating_sub(keep),
            None => 0,
        };
        let kept_live = after_steps.saturating_sub(archived);
        return Ok(GcReport {
            merged_clusters,
            distilled,
            pointers,
            superseded,
            summarised_aged,
            forgotten_below_floor: below_ids.len(),
            forgotten_below_floor_ids: below_ids,
            zero_credit_summarised: zero_summarised,
            zero_credit_forgotten: zero_ids.len(),
            tombstones_removed: tombstones,
            archived,
            cold_moved: cold.moved,
            kept_live,
            bytes_before,
            bytes_after: bytes_before,
            tokens_saved,
            ..Default::default()
        });
    }
    let merged = apply_dedup(path)?;
    let aged = summarise_aged(path)?;
    let below = forget_below(path, opts.floor, false)?;
    let zero = evict_zero_credit(path, opts.min_recalls, false)?;
    let compacted = compact_merge_tombstones(path)?;
    let archived_report = match opts.keep {
        Some(keep) => archive_low_value(path, keep, false)?,
        None => ArchiveReport::default(),
    };
    // Step 7 (#90): old records move to the cold segment, after the
    // `--keep` archiving step (an archived record is gone from the
    // file, so it cannot move to cold as well).
    let cold = move_old_to_cold(path, false)?;
    let bytes_after = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let after = read_file(path)?;
    let kept_live = visible_records(&after.records, now_unix()).len();
    Ok(GcReport {
        merged_clusters: merged.clusters,
        distilled: merged.distilled,
        pointers: merged.pointers,
        superseded: merged.superseded,
        summarised_aged: aged.summarised,
        forgotten_below_floor: below.forgotten,
        forgotten_below_floor_ids: below.forgotten_ids,
        below_floor_backup: below.backup,
        zero_credit_summarised: zero.summarised,
        zero_credit_forgotten: zero.forgotten,
        zero_credit_summary_ids: zero.summary_ids,
        tombstones_removed: compacted.pointers_removed + compacted.targets_removed,
        tombstone_backup: compacted.backup,
        archived: archived_report.archived,
        archive_path: archived_report.archive_path,
        cold_moved: cold.moved,
        kept_live,
        bytes_before,
        bytes_after,
        tokens_saved,
    })
}

/// Dedup plan counts (#77 dry-run): from the dry-run clusters,
/// how many clusters / distilled records / pointers / superseded
/// members an apply would produce. Size-2 keeps the canonical live
/// (1 pointer, 1 superseded); size-k≥3 distills one medoid record
/// (1 distilled, k−1 pointers, k superseded).
fn dedup_plan_counts(clusters: &[DedupClusterReport]) -> (usize, usize, usize, usize) {
    let mut distilled = 0usize;
    let mut pointers = 0usize;
    let mut superseded = 0usize;
    for c in clusters {
        let k = c.member_ids.len();
        if k >= 3 {
            distilled += 1;
        }
        pointers += k - 1;
        superseded += if k == 2 { 1 } else { k };
    }
    (clusters.len(), distilled, pointers, superseded)
}

/// Render a [`GcReport`] as the `larp gc` output (#77).
pub fn gc_report_text(report: &GcReport) -> String {
    let mut out = format!(
        "gc: merged {} clusters ({} distilled, {} pointers, {} superseded), summarised {} aged episodes, forgot {} below floor, summarised {} zero-credit, forgot {} zero-credit, compacted {} tombstones, archived {}, moved {} to cold, {} live records kept, {} -> {} bytes, saved ~{} tokens per recall",
        report.merged_clusters,
        report.distilled,
        report.pointers,
        report.superseded,
        report.summarised_aged,
        report.forgotten_below_floor,
        report.zero_credit_summarised,
        report.zero_credit_forgotten,
        report.tombstones_removed,
        report.archived,
        report.cold_moved,
        report.kept_live,
        report.bytes_before,
        report.bytes_after,
        report.tokens_saved
    );
    if let Some(b) = &report.below_floor_backup {
        out.push_str(&format!(
            "
  below-floor backup: {}",
            b.display()
        ));
    }
    if let Some(b) = &report.tombstone_backup {
        out.push_str(&format!(
            "
  tombstone backup: {}",
            b.display()
        ));
    }
    if let Some(a) = &report.archive_path {
        out.push_str(&format!(
            "
  archive: {}",
            a.display()
        ));
    }
    out
}

// ---------- Maintenance ----------

/// Rewrite the file dropping expired and superseded records (correction
/// records themselves are folded away with their targets, except live
/// corrections, which stay).
pub fn compact(path: &Path) -> Result<usize, String> {
    let _guard = acquire_lock(path)?;
    let data = read_file(path)?;
    let now = now_unix();
    let live = live_records(&data.records, now);
    let mut keep_ids: HashSet<u64> = live.iter().map(|r| r.id).collect();
    // #37: a live delta reconstructs from its base, so the base
    // survives compaction even though the delta supersedes it (the
    // base is not live, but dropping it would orphan the delta).
    keep_ids.extend(delta_base_ids(&data.records, now));
    let kept: Vec<Record> = data
        .records
        .iter()
        .filter(|r| keep_ids.contains(&r.id))
        .cloned()
        .collect();
    let n = kept.len();
    write_file_inner(path, &kept)?;
    Ok(n)
}

/// One-line-per-record stats body (the `file:` line is added by callers
/// that know the path). Shared by the CLI `stats` command and the MCP
/// `stats` tool so they can never disagree. The budget warning uses
/// the default threshold (see [`stats_text_budget`]).
pub fn stats_text(records: &[Record], size: u64, now: i64) -> String {
    stats_text_budget(records, size, now, DEFAULT_BUDGET_WARN_TOKENS)
}

/// Default file-level budget-warning threshold (#74): 10,000 tokens.
/// A file whose full recall would cost more than this earns a warning
/// line in `stats` — the growth is visible before it hurts. Override
/// with `larp stats --budget-warn <tokens>` or the MCP `stats`
/// `budget_warn` argument.
pub const DEFAULT_BUDGET_WARN_TOKENS: usize = 10_000;

/// What a full recall of the file would cost (#74): the sum of
/// [`Record::est_tokens`] over the records a recall would actually
/// return ([`visible_records`] — live, not superseded/expired, not
/// markers or pointers, at or above the salience floor). This is the
/// same number `stats` prints as `live_tokens_est`.
pub fn full_recall_cost(records: &[Record], now: i64) -> usize {
    visible_records(records, now)
        .iter()
        .map(|r| r.est_tokens())
        .sum()
}

/// The budget-warning line (#74), or `None` when the file is under
/// the threshold: `budget warning: full recall would cost N tokens
/// (over X)`. The cost is [`full_recall_cost`]; the comparison is
/// strict — exactly at the threshold earns no warning.
pub fn budget_warning_line(cost: usize, threshold: usize) -> Option<String> {
    if cost > threshold {
        Some(format!(
            "budget warning: full recall would cost {cost} tokens (over {threshold})"
        ))
    } else {
        None
    }
}

/// [`stats_text`] with an explicit budget-warning threshold (#74).
/// When the full-recall cost exceeds `budget_warn`, the warning line
/// from [`budget_warning_line`] is appended after `live_range_ts`.
pub fn stats_text_budget(records: &[Record], size: u64, now: i64, budget_warn: usize) -> String {
    let stats = stats_text_inner(records, size, now);
    match budget_warning_line(full_recall_cost(records, now), budget_warn) {
        Some(w) => format!("{stats}\n{w}"),
        None => stats,
    }
}

fn stats_text_inner(records: &[Record], size: u64, now: i64) -> String {
    let all_live = live_records(records, now);
    let markers = all_live.iter().filter(|r| r.is_forget_marker()).count();
    // Merge pointers (#23/#24) are live corrections, but like forget
    // markers they carry no knowledge — they are counted on their own
    // line, not as live memories and not as superseded records.
    let pointers = all_live.iter().filter(|r| r.is_merge_pointer()).count();
    let live: Vec<&Record> = visible_records(records, now);
    // #54/#72: below-floor records are live but hidden from every
    // surface (see `visible_records`); they get their own line, not
    // the superseded/expired bucket — they are neither superseded nor
    // expired, just too low-salience (stored or decayed) to show.
    // Computed as live non-marker non-pointer records outside the
    // visible set, so the counts still partition the file exactly.
    let visible_ids: HashSet<u64> = live.iter().map(|r| r.id).collect();
    let below_floor = all_live
        .iter()
        .filter(|r| !r.is_forget_marker() && !r.is_merge_pointer() && !visible_ids.contains(&r.id))
        .count();
    let total = records.len();
    let mut by_type = [0usize; 4];
    for r in &live {
        by_type[r.rtype.tag() as usize] += 1;
    }
    let tokens: usize = live.iter().map(|r| r.est_tokens()).sum();
    let oldest = live.iter().map(|r| r.timestamp).min();
    let newest = live.iter().map(|r| r.timestamp).max();
    let range = match (oldest, newest) {
        (Some(a), Some(b)) => format!("{a}..{b}"),
        _ => "none".to_string(),
    };
    format!(
        "size_bytes: {size}\n\
         total_records: {total}\n\
         live_records: {}\n\
         superseded_or_expired: {}\n\
         forget_markers: {markers}\n\
         merge_pointers: {pointers}\n\
         below_salience_floor: {below_floor}\n\
         live_by_type: fact={} preference={} episode={} correction={}\n\
         live_tokens_est: {tokens}\n\
         live_range_ts: {range}",
        live.len(),
        total - live.len() - markers - pointers - below_floor,
        by_type[0],
        by_type[1],
        by_type[2],
        by_type[3],
    )
}

/// The receipt every recall response ends with (#94): tokens actually
/// spent, the budget, and how many records were returned. The words
/// `tokens used:` are kept so old assertions still match.
pub fn receipt_line(used: usize, max_tokens: usize, n: usize) -> String {
    format!("tokens used: {used} / {max_tokens}, {n} records")
}

/// How many of the picked records are of each type, for the ledger.
pub fn type_counts(picked: &[Scored]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for s in picked {
        *counts.entry(s.record.rtype.name().to_string()).or_insert(0) += 1;
    }
    counts
}

// ---------- Token ledger (#91) ----------

/// One recall's spend, as one JSONL line in `<file>.ledger` next to the
/// memory file. Append-only; a recall that cannot write its entry still
/// succeeds (callers log the failure to stderr and carry on).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallLedgerEntry {
    /// Unix timestamp of the recall.
    pub ts: i64,
    pub query: String,
    pub max_tokens: usize,
    pub tokens_used: usize,
    pub records: usize,
    /// Records returned, by type name (empty when none were returned).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub types: BTreeMap<String, usize>,
    /// Ids of the records returned, in recall order (#19: pinning reads
    /// them back). Old ledger lines without the field parse as empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_ids: Vec<u64>,
    /// The data file's stat (mtime nanoseconds, byte length) at the
    /// time of this recall (#49: the question-answering cache). A
    /// cached answer is only reused while the file's stat still
    /// matches — any append changes it. Old ledger lines without the
    /// field parse as `None` and never serve a cached answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_stat: Option<(u64, u64)>,
}

/// The data file's stat for a ledger entry (#49): (mtime nanoseconds
/// since the epoch, byte length). A missing file reads as (0, 0).
pub fn ledger_file_stat(path: &Path) -> (u64, u64) {
    crate::sidecar::file_stat(path).unwrap_or((0, 0))
}

/// The `n` most-returned record ids across ledger entries (#19),
/// most returns first; ties break by lowest id, so the result is
/// deterministic. The recall that writes its own entry does not count
/// itself — pinning reads past recalls only.
pub fn top_returned_ids(entries: &[RecallLedgerEntry], n: usize) -> Vec<u64> {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for e in entries {
        for id in &e.record_ids {
            *counts.entry(*id).or_insert(0) += 1;
        }
    }
    let mut ranked: Vec<(u64, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.into_iter().take(n).map(|(id, _)| id).collect()
}

/// Sibling ledger path for a data file: `memory.larp` -> `memory.larp.ledger`.
pub fn ledger_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".ledger");
    PathBuf::from(s)
}

/// Append one entry to the ledger (creating it when missing). Best-effort:
/// on failure the caller logs to stderr and the recall still succeeds.
pub fn append_ledger_entry(path: &Path, entry: &RecallLedgerEntry) -> Result<(), String> {
    let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger_path(path))
        .map_err(|e| e.to_string())?;
    f.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())?;
    Ok(())
}

/// Read the ledger, skipping lines that do not parse (a hand-edited or
/// half-written line must not break `larp tokens`). A missing ledger
/// reads as empty.
pub fn read_ledger(path: &Path) -> Vec<RecallLedgerEntry> {
    match std::fs::read_to_string(ledger_path(path)) {
        Ok(text) => text
            .lines()
            .filter_map(|l| serde_json::from_str(l.trim()).ok())
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Civil date (UTC) for a unix timestamp: (year, month, day).
/// Howard Hinnant's civil-from-days algorithm, std-only.
fn civil_from_unix(ts: i64) -> (i64, u32, u32) {
    let z = ts.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The `larp tokens` report: the last `days` days grouped by day (newest
/// first, only days with recalls), then totals, a by-type breakdown and
/// the top 5 queries by tokens. `now` is the current unix time, so the
/// window is testable.
pub fn tokens_report(entries: &[RecallLedgerEntry], days: u32, now: i64) -> String {
    let window_start = now - i64::from(days) * 86_400;
    let in_window: Vec<&RecallLedgerEntry> = entries
        .iter()
        .filter(|e| e.ts >= window_start && e.ts <= now)
        .collect();
    if in_window.is_empty() {
        return format!("no recall data in the last {days} days");
    }
    let mut by_day: BTreeMap<(i64, u32, u32), (usize, usize, usize)> = BTreeMap::new();
    let mut total_recalls = 0usize;
    let mut total_tokens = 0usize;
    let mut total_records = 0usize;
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_query: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for e in &in_window {
        let day = civil_from_unix(e.ts);
        let slot = by_day.entry(day).or_default();
        slot.0 += 1;
        slot.1 += e.tokens_used;
        slot.2 += e.records;
        total_recalls += 1;
        total_tokens += e.tokens_used;
        total_records += e.records;
        for (t, n) in &e.types {
            *by_type.entry(t.clone()).or_insert(0) += n;
        }
        let q = by_query.entry(e.query.clone()).or_default();
        q.0 += 1;
        q.1 += e.tokens_used;
    }
    let mut out = format!("tokens: last {days} days\n");
    // BTreeMap iterates in key order; newest day first is its reverse.
    for ((y, m, d), (recalls, tokens, records)) in by_day.iter().rev() {
        out.push_str(&format!(
            "{y:04}-{m:02}-{d:02}: {recalls} recalls, {tokens} tokens, {records} records\n"
        ));
    }
    out.push_str(&format!(
        "total: {total_recalls} recalls, {total_tokens} tokens, {total_records} records\n"
    ));
    if !by_type.is_empty() {
        let parts: Vec<String> = by_type.iter().map(|(t, n)| format!("{t}={n}")).collect();
        out.push_str(&format!("by type: {}\n", parts.join(", ")));
    }
    let mut queries: Vec<(&String, &(usize, usize))> = by_query.iter().collect();
    queries.sort_by(|a, b| b.1 .1.cmp(&a.1 .1).then(a.0.cmp(b.0)));
    let mut query_parts: Vec<String> = Vec::new();
    for (q, (recalls, tokens)) in queries.iter().take(5) {
        let shown: String = q.chars().take(40).collect();
        let shown = if shown.is_empty() {
            "(empty query)".to_string()
        } else {
            shown
        };
        query_parts.push(format!("\"{shown}\": {recalls} recalls, {tokens} tokens"));
    }
    if !query_parts.is_empty() {
        out.push_str(&format!("by query: {}\n", query_parts.join("; ")));
    }
    out.trim_end().to_string()
}

// ---------- Per-record cost accounting (#92) ----------

/// One record's lifetime recall cost (#92): how many times the ledger
/// says it was returned, what one return costs now, and the product.
/// `cost_per_recall` is [`record_recall_tokens`] on the record's
/// CURRENT text (exact when the bundled tokenizer is available, else
/// the chars/4 estimate) — an approximation in two ways: the text
/// may have changed since the recall, and a recall budgets the SHOWN
/// (possibly capped or chunked) text, not the full text. A record the
/// ledger returned but the file no longer holds has cost 0: its
/// returns are counted, its price is unknowable.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordCost {
    pub id: u64,
    pub returns: usize,
    pub cost_per_recall: usize,
    pub lifetime_tokens: usize,
}

/// Per-record lifetime recall costs (#92), most expensive first.
/// Every record in `records` appears (a never-returned record costs
/// 0), plus any id the ledger returned that the file no longer holds
/// (returns counted, cost 0). Ties break by more returns, then lowest
/// id, so the order is deterministic.
pub fn record_costs(entries: &[RecallLedgerEntry], records: &[Record]) -> Vec<RecordCost> {
    let mut returns: BTreeMap<u64, usize> = BTreeMap::new();
    for e in entries {
        for id in &e.record_ids {
            *returns.entry(*id).or_insert(0) += 1;
        }
    }
    let mut costs: Vec<RecordCost> = Vec::new();
    for r in records {
        let n = returns.get(&r.id).copied().unwrap_or(0);
        let per = record_recall_tokens(r);
        costs.push(RecordCost {
            id: r.id,
            returns: n,
            cost_per_recall: per,
            lifetime_tokens: n * per,
        });
    }
    for (id, n) in &returns {
        if !records.iter().any(|r| r.id == *id) {
            costs.push(RecordCost {
                id: *id,
                returns: *n,
                cost_per_recall: 0,
                lifetime_tokens: 0,
            });
        }
    }
    costs.sort_by(|a, b| {
        b.lifetime_tokens
            .cmp(&a.lifetime_tokens)
            .then(b.returns.cmp(&a.returns))
            .then(a.id.cmp(&b.id))
    });
    costs
}

/// The "most expensive records" section of `larp tokens` (#92): the
/// top 10 by lifetime tokens. Empty when nothing was ever returned
/// (so `larp tokens` on a fresh file prints nothing extra).
pub fn expensive_records_report(costs: &[RecordCost]) -> String {
    let top: Vec<&RecordCost> = costs
        .iter()
        .filter(|c| c.lifetime_tokens > 0)
        .take(10)
        .collect();
    if top.is_empty() {
        return String::new();
    }
    let mut out = String::from("most expensive records (lifetime recall tokens):\n");
    for c in top {
        out.push_str(&format!(
            "#{}: {} returns x {} tokens = {} tokens\n",
            c.id, c.returns, c.cost_per_recall, c.lifetime_tokens
        ));
    }
    out.trim_end().to_string()
}

// ---------- Waste report (#97) ----------

/// How many top waste records `larp waste` lists.
pub const WASTE_TOP_N: usize = 20;
/// Salience below this is "low" for the waste action (#97): the same
/// 0.3 threshold aged summarisation (#43) uses for "not worth keeping
/// long".
pub const WASTE_FORGET_SALIENCE: f32 = 0.3;
/// A record costing more than this many tokens per recall is "long"
/// for the waste action (#97): worth summarising rather than
/// returning whole.
pub const WASTE_SUMMARISE_TOKENS: usize = 120;

/// What `larp waste` suggests doing with a record (#97).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasteAction {
    /// Low salience: the record is rarely recalled AND not valued —
    /// forget it first.
    Forget,
    /// Long and valued: keep the knowledge, shorten the record.
    Summarise,
    /// Short and valued: nothing to do yet, but it is on the list
    /// because it is rarely recalled.
    Review,
}

impl WasteAction {
    pub fn name(self) -> &'static str {
        match self {
            WasteAction::Forget => "forget",
            WasteAction::Summarise => "summarise",
            WasteAction::Review => "review",
        }
    }
}

/// One line of the waste ranking (#97).
#[derive(Debug, Clone, PartialEq)]
pub struct WasteEntry {
    pub id: u64,
    pub returns: usize,
    pub lifetime_tokens: usize,
    pub cost_per_recall: usize,
    /// Waste: the record's own cost discounted by how often it is
    /// actually used. See [`waste_ranking`] for why this is the
    /// record's cost, not its lifetime tokens.
    pub waste: f64,
    pub action: WasteAction,
}

/// The top-`WASTE_TOP_N` records by waste (#97) — the exact list of
/// what to summarise or forget first.
///
/// Waste is `cost_per_recall / (1 + returns)`: a long record nobody
/// recalls scores its full cost, a record recalled 100 times scores
/// ~1% of its cost. The obvious formula, `lifetime_tokens /
/// (1 + returns)`, was NOT used: lifetime is returns x cost, so a
/// never-returned record has lifetime 0 and would score 0 — exactly
/// the records that should be forgotten first would vanish from the
/// list. Records the file no longer holds are excluded (nothing to
/// summarise or forget). Ties break by lowest id.
pub fn waste_ranking(entries: &[RecallLedgerEntry], records: &[Record]) -> Vec<WasteEntry> {
    let costs = record_costs(entries, records);
    let by_id: BTreeMap<u64, &Record> = records.iter().map(|r| (r.id, r)).collect();
    let mut out: Vec<WasteEntry> = Vec::new();
    for c in costs {
        let Some(r) = by_id.get(&c.id) else {
            continue; // gone from the file: nothing to do with it
        };
        let waste = c.cost_per_recall as f64 / (1 + c.returns) as f64;
        let action = if r.salience < WASTE_FORGET_SALIENCE {
            WasteAction::Forget
        } else if c.cost_per_recall > WASTE_SUMMARISE_TOKENS {
            WasteAction::Summarise
        } else {
            WasteAction::Review
        };
        out.push(WasteEntry {
            id: c.id,
            returns: c.returns,
            lifetime_tokens: c.lifetime_tokens,
            cost_per_recall: c.cost_per_recall,
            waste,
            action,
        });
    }
    out.sort_by(|a, b| b.waste.total_cmp(&a.waste).then(a.id.cmp(&b.id)));
    out.truncate(WASTE_TOP_N);
    out
}

/// Render a waste ranking as `larp waste` prints it (#97).
pub fn waste_report_text(entries: &[WasteEntry]) -> String {
    if entries.is_empty() {
        return "no records to rank".to_string();
    }
    let mut out = String::from(
        "waste: top records by tokens-spent-vs-credit (waste = cost per recall / (1 + returns)):\n",
    );
    for e in entries {
        out.push_str(&format!(
            "#{}: waste={:.1} lifetime={} tokens returns={} cost={} tokens action={}\n",
            e.id,
            e.waste,
            e.lifetime_tokens,
            e.returns,
            e.cost_per_recall,
            e.action.name()
        ));
    }
    out.trim_end().to_string()
}

// ---------- The 100M counter (#100) ----------

/// The cumulative-savings goal `larp tokens --saved` measures
/// progress toward (#100).
pub const SAVINGS_GOAL_TOKENS: usize = 100_000_000;

/// Cumulative recall savings vs the v1.4 baseline (#100).
#[derive(Debug, Clone, PartialEq)]
pub struct SavingsReport {
    /// What the same recalls would have cost under the baseline.
    pub baseline_tokens: usize,
    /// What they actually cost (the ledger's `tokens_used` sums).
    pub actual_tokens: usize,
    /// Baseline minus actual, per recall, floored at 0.
    pub saved_tokens: usize,
}

/// Cumulative estimated savings vs the v1.4 baseline (#100).
///
/// The baseline is naive full recall: for each ledger entry, the full
/// uncapped text of every record that recall returned, counted with
/// [`record_recall_tokens`] (the same estimator the actuals use).
/// Saving per recall is baseline minus actual, floored at 0 — a
/// recall whose returned records have since been deleted contributes
/// nothing (their baseline cost is unknowable), never a negative
/// saving. The total is an ESTIMATE, not an audit: record texts may
/// have changed since the recall, so the baseline is recomputed from
/// current texts. If a saving cannot be shown in the ledger, it does
/// not count — that is the rule this counter is built on.
pub fn tokens_saved(entries: &[RecallLedgerEntry], records: &[Record]) -> SavingsReport {
    let by_id: BTreeMap<u64, &Record> = records.iter().map(|r| (r.id, r)).collect();
    let mut baseline = 0usize;
    let mut actual = 0usize;
    let mut saved = 0usize;
    for e in entries {
        let base: usize = e
            .record_ids
            .iter()
            .filter_map(|id| by_id.get(id).map(|r| record_recall_tokens(r)))
            .sum();
        baseline += base;
        actual += e.tokens_used;
        saved += base.saturating_sub(e.tokens_used);
    }
    SavingsReport {
        baseline_tokens: baseline,
        actual_tokens: actual,
        saved_tokens: saved,
    }
}

/// Render a [`SavingsReport`] as `larp tokens --saved` prints it
/// (#100): baseline, actual, saved, and progress toward 100M.
pub fn savings_report_text(report: &SavingsReport) -> String {
    let pct = report.saved_tokens as f64 / SAVINGS_GOAL_TOKENS as f64 * 100.0;
    format!(
        "baseline: {} tokens (v1.4 naive full recall — full text of every returned record, recomputed from current texts; estimate)\nactual: {} tokens\nsaved: {} tokens ({:.2}% of 100M)",
        report.baseline_tokens, report.actual_tokens, report.saved_tokens, pct
    )
}

// ---------- Budget config file (#98) ----------

/// Per-client recall budgets from `.larp.toml` (#98).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BudgetConfig {
    /// Client name -> budget in tokens, from the `[budgets]` table.
    pub budgets: BTreeMap<String, usize>,
}

impl BudgetConfig {
    /// The budget for a client: an exact name match first, then the
    /// `default` key, else `None` (the caller falls back to the
    /// adaptive default, #6). Names match exactly — no case folding.
    pub fn budget_for(&self, client: Option<&str>) -> Option<usize> {
        if let Some(name) = client {
            if let Some(n) = self.budgets.get(name) {
                return Some(*n);
            }
        }
        self.budgets.get("default").copied()
    }
}

/// The config path for a memory file (#98): `.larp.toml` next to it.
pub fn budget_config_path(file: &Path) -> PathBuf {
    match file.parent() {
        Some(dir) => dir.join(".larp.toml"),
        None => PathBuf::from(".larp.toml"),
    }
}

/// Parse `.larp.toml` text (#98). Minimal hand parser — no new crates:
/// only the `[budgets]` table is read, as `name = <integer>` lines.
/// `#` starts a comment; other sections and malformed lines are
/// ignored, so a bad config never breaks a recall. Format:
/// ```toml
/// [budgets]
/// claude-code = 2000
/// cron = 500
/// default = 1000
/// ```
pub fn parse_budget_config(text: &str) -> BudgetConfig {
    let mut budgets = BTreeMap::new();
    let mut in_budgets = false;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_budgets = line == "[budgets]";
            continue;
        }
        if !in_budgets {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let Ok(n) = v.trim().parse::<usize>() else {
            continue;
        };
        if !key.is_empty() {
            budgets.insert(key.to_string(), n);
        }
    }
    BudgetConfig { budgets }
}

/// Read the `.larp.toml` next to a memory file (#98). A missing or
/// unreadable file reads as no budgets — never an error.
pub fn read_budget_config(file: &Path) -> BudgetConfig {
    match std::fs::read_to_string(budget_config_path(file)) {
        Ok(text) => parse_budget_config(&text),
        Err(_) => BudgetConfig::default(),
    }
}

// ---------- Standard recall set: bench-recall (#95) and the CI token gate (#96) ----------

/// One query of the standard recall set (#95/#96): the class the
/// semantic bench uses (keyword / paraphrase / trap), the query, and
/// the record ids that answer it.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchQuery {
    pub class: &'static str,
    pub query: &'static str,
    pub gold: &'static [u64],
}

fn bench_long_record(base: &str, repeats: usize) -> String {
    std::iter::repeat_n(format!("{base} "), repeats)
        .collect::<String>()
        .trim()
        .to_string()
}

/// The standard recall corpus (#95/#96): the same 16 records
/// `examples/semantic_bench.rs` uses, in the same order, so record
/// ids 1..=16 match the gold ids in [`bench_corpus_queries`]. Twelve
/// short records plus 4 long ones (~300 tokens each, so the sidecar
/// holds 2 chunks and the best-chunk rule is exercised by the
/// semantic bench).
pub fn bench_corpus_texts() -> Vec<String> {
    vec![
        "the user prefers rust for backend work".to_string(),
        "home base is Ottawa".to_string(),
        "client will not pay the outstanding invoice".to_string(),
        "the invoice template was updated last week".to_string(),
        "the user drinks espresso every morning".to_string(),
        "the user likes tea in the afternoon".to_string(),
        "meeting notes: discussed quarterly planning and agreed to follow up next week"
            .to_string(),
        "the user debugged a flaky integration test for two hours and found a race condition in the retry logic".to_string(),
        "pricing page needs a clearer call to action".to_string(),
        "the user prefers python for data scripts".to_string(),
        "the dog's name is Biscuit".to_string(),
        "flight to Ahmedabad departs January 7".to_string(),
        bench_long_record(
            "The quarterly planning session covered API rate limits, onboarding flow, and the pricing page. The team agreed to follow up next week with the owners of each workstream.",
            10,
        ),
        bench_long_record(
            "The flaky integration test failed intermittently for two hours before the race condition in the retry logic was found and fixed with a backoff.",
            12,
        ),
        bench_long_record(
            "The database migration runbook lists the steps for moving the production tables with zero downtime, including the rollback plan.",
            12,
        ),
        bench_long_record(
            "The onboarding flow for new hires covers the codebase tour, the on-call rotation, and the first-week checklist.",
            12,
        ),
    ]
}

/// The standard 9-query recall set (#95/#96): keyword queries share
/// tokens with the gold, paraphrase queries share none, trap queries
/// share a token with a distractor that outranks the gold on keywords
/// alone.
pub fn bench_corpus_queries() -> Vec<BenchQuery> {
    vec![
        BenchQuery {
            class: "keyword",
            query: "rust",
            gold: &[1],
        },
        BenchQuery {
            class: "keyword",
            query: "invoice template",
            gold: &[4],
        },
        BenchQuery {
            class: "keyword",
            query: "quarterly planning",
            gold: &[7, 13],
        },
        BenchQuery {
            class: "keyword",
            query: "race condition",
            gold: &[8, 14],
        },
        BenchQuery {
            class: "paraphrase",
            query: "unpaid bill",
            gold: &[3],
        },
        BenchQuery {
            class: "paraphrase",
            query: "early caffeine",
            gold: &[5],
        },
        BenchQuery {
            class: "paraphrase",
            query: "lives in the capital",
            gold: &[2],
        },
        BenchQuery {
            class: "trap",
            query: "the user likes coffee",
            gold: &[5],
        },
        BenchQuery {
            class: "trap",
            query: "tea every morning",
            gold: &[5],
        },
    ]
}

/// The cap settings `larp bench-recall` A/Bs (#95): uncapped, then
/// 50 / 120 / 500 characters per record. 0 on the CLI means uncapped
/// (`None` here).
pub const BENCH_RECALL_CAPS: [Option<usize>; 4] = [None, Some(50), Some(120), Some(500)];
/// The fixed token budget the standard set runs under (#95/#96):
/// 500, the small preset and the adaptive budget for a short query.
pub const BENCH_RECALL_MAX_TOKENS: usize = 500;

/// One query's result at one cap (#95/#96).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchQueryResult {
    pub query: &'static str,
    pub tokens_used: usize,
    pub records: usize,
    pub hit1: bool,
    pub hit5: bool,
}

/// Run the standard 9-query set at one cap (#95/#96): BM25 recall
/// (`recall_with`, no vectors), fixed budget, one [`BenchQueryResult`]
/// per query in corpus order. Hit@1 is the gold in the first returned
/// record; any-hit@5 is the gold in the first five.
pub fn bench_cap_detail(
    records: &[Record],
    cap_chars: Option<usize>,
    max_tokens: usize,
    now: i64,
) -> Vec<BenchQueryResult> {
    let opts = RecallOptions {
        max_record_chars: cap_chars,
        ..Default::default()
    };
    bench_corpus_queries()
        .iter()
        .map(|q| {
            let (picked, used) = recall_with(records, q.query, max_tokens, &opts, None, None, now);
            let ids: Vec<u64> = picked.iter().map(|s| s.record.id).collect();
            BenchQueryResult {
                query: q.query,
                tokens_used: used,
                records: picked.len(),
                hit1: ids.first().is_some_and(|id| q.gold.contains(id)),
                hit5: ids.iter().take(5).any(|id| q.gold.contains(id)),
            }
        })
        .collect()
}

/// One cap's totals over the standard set (#95).
#[derive(Debug, Clone, PartialEq)]
pub struct CapBench {
    pub cap_chars: Option<usize>,
    pub max_tokens: usize,
    pub questions: usize,
    pub tokens_used: usize,
    pub hit1: usize,
    pub hit5: usize,
}

impl CapBench {
    /// Tokens per answered question (#95): total tokens divided by
    /// questions answered correctly (hit@1). `None` when no question
    /// was answered — a cap that answers nothing has no
    /// tokens-per-answer, however cheap it is.
    pub fn tokens_per_correct(&self) -> Option<f64> {
        if self.hit1 == 0 {
            None
        } else {
            Some(self.tokens_used as f64 / self.hit1 as f64)
        }
    }
}

/// Run the standard set at each cap (#95): one [`CapBench`] per cap,
/// in the order given.
pub fn bench_caps(
    records: &[Record],
    caps: &[Option<usize>],
    max_tokens: usize,
    now: i64,
) -> Vec<CapBench> {
    caps.iter()
        .map(|cap| {
            let detail = bench_cap_detail(records, *cap, max_tokens, now);
            CapBench {
                cap_chars: *cap,
                max_tokens,
                questions: detail.len(),
                tokens_used: detail.iter().map(|d| d.tokens_used).sum(),
                hit1: detail.iter().filter(|d| d.hit1).count(),
                hit5: detail.iter().filter(|d| d.hit5).count(),
            }
        })
        .collect()
}

/// Pick the recommended cap (#95): the cheapest (fewest tokens) cap
/// whose hit@1 is within 1 of the best hit@1. A cap that drops
/// accuracy below that bar is never recommended, however cheap it is.
/// Returns the index into `results`, or `None` when no cap answered
/// any question (there is nothing to recommend then).
pub fn recommend_cap(results: &[CapBench]) -> Option<usize> {
    let best = results.iter().map(|r| r.hit1).max()?;
    if best == 0 {
        return None;
    }
    let threshold = best.saturating_sub(1);
    results
        .iter()
        .enumerate()
        .filter(|(_, r)| r.hit1 >= threshold)
        .min_by_key(|(i, r)| (r.tokens_used, *i))
        .map(|(i, _)| i)
}

/// Render the bench-recall table plus recommendation (#95). Accuracy
/// sits next to tokens on every row: a cap that saves tokens by
/// losing answers is visible as a hit@1 drop, not a win.
pub fn bench_recall_report(results: &[CapBench]) -> String {
    if results.is_empty() {
        return "bench-recall: no caps measured".to_string();
    }
    let max_tokens = results[0].max_tokens;
    let questions = results[0].questions;
    // The tally is the fill tally: exact counts when the bundled
    // tokenizer is available, else the chars/4 estimate — the same
    // dependence `larp recall` has, so the header says which.
    let estimator = if token_counter().is_exact() {
        "exact token counts"
    } else {
        "chars/4 estimates"
    };
    let mut out = format!(
        "bench-recall: {questions} questions, {max_tokens}-token budget, BM25 recall ({estimator})\n"
    );
    out.push_str("cap        tokens  hit@1  hit@5  tokens/correct\n");
    for r in results {
        let cap = match r.cap_chars {
            Some(n) => n.to_string(),
            None => "uncapped".to_string(),
        };
        let per = match r.tokens_per_correct() {
            Some(v) => format!("{v:.1}"),
            None => "-".to_string(),
        };
        out.push_str(&format!(
            "{cap:<11}{:>6}  {:>5}  {:>5}  {:>14}\n",
            r.tokens_used, r.hit1, r.hit5, per
        ));
    }
    match recommend_cap(results) {
        Some(i) => {
            let r = &results[i];
            let best = results.iter().map(|r| r.hit1).max().unwrap_or(0);
            let cap = match r.cap_chars {
                Some(n) => n.to_string(),
                None => "uncapped".to_string(),
            };
            let per = r
                .tokens_per_correct()
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".to_string());
            out.push_str(&format!(
                "recommendation: cap {cap} (cheapest with hit@1 >= best - 1 = {}; {} tokens per correct answer)",
                best.saturating_sub(1),
                per
            ));
        }
        None => out.push_str("recommendation: none — no cap answered any question"),
    }
    out.trim_end().to_string()
}

/// The #96 CI gate predicate: the current token cost passes when it
/// is at most the baseline + 10% headroom (inclusive). The Python
/// gate (`.github/scripts/check-tokens.py`) implements the same rule;
/// this is the unit-testable copy.
pub fn token_gate_allows(current: usize, baseline: usize) -> bool {
    (current as u128) * 10 <= (baseline as u128) * 11
}

/// Make stored text safe to print on one line for a human or an agent.
///
/// Memory text and tags are untrusted data: they may come from a hostile
/// file or from content an agent was tricked into remembering. Newlines
/// let a memory forge extra `"#id [type] score=..."` lines in recall output,
/// terminal escape sequences can rewrite the screen, and bidi overrides
/// can reorder what is displayed. All of them are shown as visible
/// escapes instead (`\n`, `\r`, `\t`, `\u{..}`). Stored data is unchanged.
pub fn escape_display(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control()
                || matches!(
                    c,
                    '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
                ) =>
            {
                out.push_str(&format!("\\u{{{:04x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Tags rendered as ` [tags: a, b]` (escaped), or empty when there are none.
pub fn display_tags(tags: &[String]) -> String {
    if tags.is_empty() {
        String::new()
    } else {
        let escaped: Vec<String> = tags.iter().map(|t| escape_display(t)).collect();
        format!(" [tags: {}]", escaped.join(", "))
    }
}

/// Render records as Markdown (human-debuggable dump). Text and tags are
/// escaped with [`escape_display`], so each record stays on one line.
pub fn dump_markdown(records: &[Record]) -> String {
    let mut out = String::new();
    for r in records {
        let tags = display_tags(&r.tags);
        out.push_str(&format!(
            "- [{}] #{} (salience {:.2}, ts {}) {}{}\n",
            r.rtype.name(),
            r.id,
            r.salience,
            r.timestamp,
            escape_display(&r.text),
            tags
        ));
    }
    out
}

// ---------- Verify, repair, create ----------

/// Result of a full integrity check of a .larp file.
pub struct VerifyReport {
    /// Format version found in the header (current version when the
    /// file does not exist yet).
    pub version: u16,
    pub file_size: u64,
    pub total_records: usize,
    pub live_records: usize,
    /// True when bytes past the last valid frame failed to parse.
    pub torn: bool,
    /// Bytes past the last valid frame (0 unless torn).
    pub bad_bytes: u64,
    /// v4: blocks skipped for a bad CRC / undecodable frames (#87).
    pub skipped_blocks: Vec<SkippedBlock>,
    /// v4: the manifest failed its CRC and was rebuilt by scanning.
    pub manifest_torn: bool,
    /// v4: records in the cold segment.
    pub cold_records: usize,
    /// v4: segments in the file (manifest entries plus adopted ones).
    pub segments: usize,
}

/// Check a file end to end: header, every frame's CRC, and that every
/// payload decodes. Read-only; never modifies the file. A missing file
/// verifies as an empty, healthy one (appends would create it).
pub fn verify_file(path: &Path) -> Result<VerifyReport, String> {
    let size = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(VerifyReport {
                version: FORMAT_VERSION,
                file_size: 0,
                total_records: 0,
                live_records: 0,
                torn: false,
                bad_bytes: 0,
                skipped_blocks: Vec::new(),
                manifest_torn: false,
                cold_records: 0,
                segments: 0,
            });
        }
        Err(e) => return Err(e.to_string()),
    };
    let data = read_file(path)?;
    // v4: bad bytes are the skipped blocks plus any torn tail; v1–v3:
    // the bytes past the last good frame.
    let bad_bytes = if data.version == 4 {
        data.skipped_blocks
            .iter()
            .map(|b| b.len as u64)
            .sum::<u64>()
            + size.saturating_sub(data.good_len as u64)
    } else if data.torn {
        size.saturating_sub(data.good_len as u64)
    } else {
        0
    };
    Ok(VerifyReport {
        version: data.version,
        file_size: size,
        total_records: data.records.len(),
        live_records: live_records(&data.records, now_unix()).len(),
        torn: data.torn,
        bad_bytes,
        skipped_blocks: data.skipped_blocks,
        manifest_torn: data.manifest_torn,
        cold_records: data.cold_records,
        segments: data.segments,
    })
}

/// Result of a repair: how much was cut away and what remains.
pub struct RepairReport {
    pub bytes_removed: u64,
    pub records_kept: usize,
    pub was_torn: bool,
    /// Where the removed bytes were saved before truncating (None when
    /// nothing was removed).
    pub saved_to: Option<PathBuf>,
}

/// Copy the bytes a repair is about to cut off into a sibling file
/// `<file>.torn-<unix_ts>[-n]`, created exclusively (never overwriting).
/// "Torn" bytes are not always a crash fragment: a single corrupt frame in
/// the middle of a file, or a frame that passes its CRC but does not
/// decode, makes every later (valid) record part of the tail. Keeping a
/// copy means repair can never be the step that destroys them.
fn save_removed_tail(path: &Path, tail: &[u8]) -> Result<PathBuf, String> {
    save_sibling_backup(path, "torn", tail)
}

/// Copy bytes a repair or compaction is about to cut off into a sibling
/// file `<file>.<tag>-<unix_ts>[-n]`, created exclusively (never
/// overwriting). The bytes are not always a crash fragment: a single
/// corrupt frame in the middle of a file, or a frame that passes its
/// CRC but does not decode, makes every later (valid) record part of
/// the tail; and a compaction drops records whose content only
/// survives in a merged record. Keeping a copy means repair and
/// compaction can never be the step that destroys them.
fn save_sibling_backup(path: &Path, tag: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    let base = format!("{}.{}-{}", path.display(), tag, now_unix());
    for n in 0..100u32 {
        let candidate = if n == 0 {
            PathBuf::from(&base)
        } else {
            PathBuf::from(format!("{base}-{n}"))
        };
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(mut f) => {
                f.write_all(bytes).map_err(|e| e.to_string())?;
                f.sync_data().map_err(|e| e.to_string())?;
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    Err(format!(
        "could not create a backup file next to {}",
        path.display()
    ))
}

/// Truncate a torn/corrupt tail back to the last valid frame, under the
/// same advisory lock appends take. A healthy file is left untouched.
/// The records in the tail were already unreadable; repair makes the
/// file end exactly where the valid data ends, so the file's state is
/// explicit instead of depending on the next append to clean it up.
///
/// v4: there is no single tail to truncate — a bad block sits mid-file
/// and a torn manifest is rebuilt by scanning — so repair rewrites
/// the file from the good records (hot + cold) instead. The read
/// above already saved every skipped block's bytes to
/// `<file>.torn-<ts>-blk<offset>` (save-first); a torn tail past the
/// last good segment is saved here before the rewrite.
pub fn repair_file(path: &Path) -> Result<RepairReport, String> {
    let _guard = acquire_lock(path)?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    // Cold-inclusive: a v4 rewrite must carry the cold records across
    // (a plain `read_file` leaves `data.cold` empty, which would drop
    // them). The option is inert on v1–v3 files.
    let data = read_file_with(
        path,
        ReadOptions {
            include_cold: true,
            summaries_only: false,
        },
    )?;
    if !data.torn {
        return Ok(RepairReport {
            bytes_removed: 0,
            records_kept: data.records.len() + data.cold.len(),
            was_torn: false,
            saved_to: None,
        });
    }
    if data.version == 4 {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let mut saved_to = data.torn_saved.first().cloned();
        let mut removed = data
            .skipped_blocks
            .iter()
            .map(|b| b.len as u64)
            .sum::<u64>();
        if data.good_len < bytes.len() {
            let tail = &bytes[data.good_len..];
            if !tail.is_empty() {
                let saved = save_removed_tail(path, tail)?;
                if saved_to.is_none() {
                    saved_to = Some(saved);
                }
                removed += tail.len() as u64;
            }
        }
        let kept = data.records.len() + data.cold.len();
        write_file_split(path, &data.records, &data.cold)?;
        return Ok(RepairReport {
            bytes_removed: removed,
            records_kept: kept,
            was_torn: true,
            saved_to,
        });
    }
    // Back up what is about to be cut off; abort the repair if that fails.
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let saved_to = save_removed_tail(path, bytes.get(data.good_len..).unwrap_or(&[]))?;
    let f = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.set_len(data.good_len as u64).map_err(|e| e.to_string())?;
    f.sync_data().map_err(|e| e.to_string())?;
    Ok(RepairReport {
        bytes_removed: size.saturating_sub(data.good_len as u64),
        records_kept: data.records.len(),
        was_torn: true,
        saved_to: Some(saved_to),
    })
}

/// Create an empty v4 file (header + manifest slot) if none exists yet. Returns
/// true when the file was created, false when a valid file was already
/// there (left untouched). Errors when an existing non-empty file is
/// not a readable .larp file, so `init` fails loudly instead of
/// papering over someone else's data.
pub fn create_file(path: &Path) -> Result<bool, String> {
    let _guard = acquire_lock(path)?;
    match std::fs::metadata(path) {
        Ok(m) if m.len() > 0 => {
            read_file(path)?;
            return Ok(false);
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    write_bytes_atomic(path, &crate::v4::empty_file_bytes())?;
    Ok(true)
}

// ---------- Markdown import ----------

/// One memory extracted from a Markdown document: the block text and the
/// tag derived from the heading it sat under (None before any heading).
pub struct MarkdownMemory {
    pub text: String,
    pub tag: Option<String>,
}

/// Slugify a heading into a tag: lowercase, runs of non-alphanumerics
/// become single dashes, edges trimmed. "Project Notes!" -> "project-notes".
fn heading_tag(heading: &str) -> Option<String> {
    let mut slug = String::new();
    let mut last_dash = true; // also trims leading dashes
    for c in heading.chars() {
        if c.is_alphanumeric() {
            slug.extend(c.to_lowercase());
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        None
    } else {
        Some(slug)
    }
}

fn flush_block(block: &mut Vec<String>, tag: &Option<String>, out: &mut Vec<MarkdownMemory>) {
    if block.is_empty() {
        return;
    }
    let text = block.join(" ").trim().to_string();
    block.clear();
    if text.is_empty() || ["---", "***", "___"].contains(&text.as_str()) {
        return;
    }
    out.push(MarkdownMemory {
        text,
        tag: tag.clone(),
    });
}

/// Split a Markdown document into memories. Each blank-line-separated
/// block becomes one memory, tagged with the current heading; each list
/// item is its own memory. Fenced code blocks, horizontal rules, and
/// the headings themselves are skipped; one level of list or blockquote
/// marker is stripped. Plain text works too (e.g. .cursorrules): with
/// no headings, blocks simply carry no tag.
pub fn parse_markdown(md: &str) -> Vec<MarkdownMemory> {
    let mut out = Vec::new();
    let mut tag: Option<String> = None;
    let mut in_fence = false;
    let mut block: Vec<String> = Vec::new();
    for line in md.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            flush_block(&mut block, &tag, &mut out);
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if trimmed.starts_with('#') {
            flush_block(&mut block, &tag, &mut out);
            tag = heading_tag(trimmed.trim_start_matches('#').trim());
            continue;
        }
        if trimmed.is_empty() {
            flush_block(&mut block, &tag, &mut out);
            continue;
        }
        let mut s = trimmed;
        let mut is_list = false;
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = s.strip_prefix(marker) {
                s = rest;
                is_list = true;
                break;
            }
        }
        if let Some(rest) = s.strip_prefix("> ") {
            s = rest;
        }
        if is_list {
            // Each list item is its own memory; it never joins the
            // surrounding prose block.
            flush_block(&mut block, &tag, &mut out);
            block.push(s.to_string());
            flush_block(&mut block, &tag, &mut out);
        } else {
            block.push(s.to_string());
        }
    }
    flush_block(&mut block, &tag, &mut out);
    out
}

/// Structure-aware Markdown chunk with heading breadcrumb metadata and
/// optional fenced code blocks, bounded by `max_chunk_bytes`.
pub struct MarkdownChunk {
    pub text: String,
    pub tags: Vec<String>,
    pub meta: Vec<(String, String)>,
}

fn split_to_byte_limit(text: &str, max_bytes: usize, by_lines: bool) -> Vec<String> {
    if max_bytes == 0 || text.len() <= max_bytes {
        return vec![text.to_string()];
    }
    let sep = if by_lines { '\n' } else { ' ' };
    let mut parts = Vec::new();
    let mut cur = String::new();
    for piece in text.split(sep) {
        let extra = if cur.is_empty() { 0 } else { 1 };
        if !cur.is_empty() && cur.len() + extra + piece.len() > max_bytes {
            parts.push(std::mem::take(&mut cur));
        }
        if piece.len() > max_bytes {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
            let mut start = 0usize;
            while start < piece.len() {
                let mut end = (start + max_bytes).min(piece.len());
                while end > start && !piece.is_char_boundary(end) {
                    end -= 1;
                }
                if end == start {
                    end = piece[start..]
                        .char_indices()
                        .nth(1)
                        .map(|(i, _)| start + i)
                        .unwrap_or(piece.len());
                }
                parts.push(piece[start..end].to_string());
                start = end;
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push(sep);
        }
        cur.push_str(piece);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn push_chunk(
    text: &str,
    headings: &[(usize, String, Option<String>)],
    code_lang: Option<&str>,
    max_chunk_bytes: usize,
    out: &mut Vec<MarkdownChunk>,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() || ["---", "***", "___"].contains(&trimmed) {
        return;
    }
    let mut tags = Vec::new();
    if let Some((_, _, Some(slug))) = headings.last() {
        tags.push(slug.clone());
    }
    let mut meta = Vec::new();
    if !headings.is_empty() {
        let section: Vec<&str> = headings
            .iter()
            .map(|(_, title, _)| title.as_str())
            .collect();
        meta.push(("section".to_string(), section.join(" > ")));
    }
    if let Some(lang) = code_lang {
        tags.push("code".to_string());
        if let Some(l) = heading_tag(lang) {
            if !tags.contains(&l) {
                tags.push(l);
            }
        }
        meta.push(("kind".to_string(), "code".to_string()));
        if !lang.is_empty() {
            meta.push(("lang".to_string(), lang.to_string()));
        }
    }
    for part in split_to_byte_limit(trimmed, max_chunk_bytes, code_lang.is_some()) {
        if !part.trim().is_empty() {
            out.push(MarkdownChunk {
                text: part,
                tags: tags.clone(),
                meta: meta.clone(),
            });
        }
    }
}

/// Parse Markdown into structure-aware chunks, preserving heading
/// hierarchy breadcrumbs (`section` metadata) and optionally indexing
/// fenced code blocks while capping each chunk to `max_chunk_bytes`
/// (`0` disables size splitting).
pub fn parse_markdown_chunks(
    md: &str,
    max_chunk_bytes: usize,
    include_code: bool,
) -> Vec<MarkdownChunk> {
    let mut out = Vec::new();
    let mut headings: Vec<(usize, String, Option<String>)> = Vec::new();
    let mut in_fence = false;
    let mut fence_lang = String::new();
    let mut code_lines: Vec<String> = Vec::new();
    let mut block: Vec<String> = Vec::new();

    for line in md.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("```")
            .or_else(|| trimmed.strip_prefix("~~~"))
        {
            if !in_fence {
                if !block.is_empty() {
                    push_chunk(&block.join(" "), &headings, None, max_chunk_bytes, &mut out);
                    block.clear();
                }
                in_fence = true;
                fence_lang = rest.trim().to_string();
                code_lines.clear();
            } else {
                if include_code && !code_lines.is_empty() {
                    push_chunk(
                        &code_lines.join("\n"),
                        &headings,
                        Some(&fence_lang),
                        max_chunk_bytes,
                        &mut out,
                    );
                }
                in_fence = false;
                fence_lang.clear();
                code_lines.clear();
            }
            continue;
        }
        if in_fence {
            if include_code {
                code_lines.push(line.to_string());
            }
            continue;
        }
        if trimmed.starts_with('#') {
            if !block.is_empty() {
                push_chunk(&block.join(" "), &headings, None, max_chunk_bytes, &mut out);
                block.clear();
            }
            let level = trimmed.bytes().take_while(|&b| b == b'#').count();
            let title = trimmed[level..].trim().to_string();
            while headings.last().is_some_and(|(l, _, _)| *l >= level) {
                headings.pop();
            }
            if !title.is_empty() {
                let slug = heading_tag(&title);
                headings.push((level, title, slug));
            }
            continue;
        }
        if trimmed.is_empty() {
            if !block.is_empty() {
                push_chunk(&block.join(" "), &headings, None, max_chunk_bytes, &mut out);
                block.clear();
            }
            continue;
        }
        let mut s = trimmed;
        let mut is_list = false;
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = s.strip_prefix(marker) {
                s = rest;
                is_list = true;
                break;
            }
        }
        if let Some(rest) = s.strip_prefix("> ") {
            s = rest;
        }
        if is_list {
            if !block.is_empty() {
                push_chunk(&block.join(" "), &headings, None, max_chunk_bytes, &mut out);
                block.clear();
            }
            push_chunk(s, &headings, None, max_chunk_bytes, &mut out);
        } else {
            block.push(s.to_string());
        }
    }
    if !block.is_empty() {
        push_chunk(&block.join(" "), &headings, None, max_chunk_bytes, &mut out);
    }
    if in_fence && include_code && !code_lines.is_empty() {
        push_chunk(
            &code_lines.join("\n"),
            &headings,
            Some(&fence_lang),
            max_chunk_bytes,
            &mut out,
        );
    }
    out
}

// ---------- JSONL interchange ----------

use serde::{Deserialize, Serialize};

/// One record as it appears in JSONL interchange. `id` is optional on import
/// (fresh ids are assigned); it is always present on export. `tags` and
/// `meta` are omitted when empty, so old interchange files still parse.
#[derive(Debug, Serialize, Deserialize)]
pub struct JsonRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(rename = "type")]
    pub rtype: String,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default)]
    pub salience: f32,
    #[serde(default)]
    pub ttl_secs: i64,
    #[serde(default)]
    pub supersedes: u64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub meta: std::collections::BTreeMap<String, String>,
}

pub fn export_jsonl(records: &[Record]) -> Result<String, String> {
    let mut out = String::new();
    for r in records {
        let jr = JsonRecord {
            id: Some(r.id),
            rtype: r.rtype.name().to_string(),
            timestamp: r.timestamp,
            salience: r.salience,
            ttl_secs: r.ttl_secs,
            supersedes: r.supersedes,
            text: r.text.clone(),
            tags: r.tags.clone(),
            meta: r.meta.iter().cloned().collect(),
        };
        out.push_str(&serde_json::to_string(&jr).map_err(|e| e.to_string())?);
        out.push('\n');
    }
    Ok(out)
}

/// Import JSONL into a file. Ids are preserved when they do not collide with
/// existing records or each other; otherwise fresh ids are assigned, and
/// `supersedes` references inside the same batch are remapped to match.
/// Returns the ids of the imported records.
pub fn import_jsonl(path: &Path, input: &str) -> Result<Vec<u64>, String> {
    let mut parsed: Vec<Record> = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let jr: JsonRecord =
            serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        let rtype = RecordType::parse(&jr.rtype)
            .ok_or_else(|| format!("line {}: unknown type '{}'", i + 1, jr.rtype))?;
        let salience = if jr.salience.is_finite() {
            jr.salience.clamp(0.0, 1.0)
        } else {
            0.5
        };
        parsed.push(Record {
            id: jr.id.unwrap_or(0),
            rtype,
            timestamp: if jr.timestamp != 0 {
                jr.timestamp
            } else {
                now_unix()
            },
            salience,
            ttl_secs: jr.ttl_secs,
            supersedes: jr.supersedes,
            text: jr.text,
            tags: jr.tags,
            meta: jr.meta.into_iter().collect(),
            stored_tokens: None,
            summary: None,
            cold_text: false,
            is_delta: false,
        });
    }
    let _guard = acquire_lock(path)?;
    let existing = read_file(path)?;
    let mut used: HashSet<u64> = existing.records.iter().map(|r| r.id).collect();
    let mut next_id = next_record_id(used.iter().max().copied().unwrap_or(0))?;
    let mut id_map: HashMap<u64, u64> = HashMap::new();
    for r in &mut parsed {
        let old = r.id;
        if old == 0 || used.contains(&old) {
            let fresh = next_id;
            next_id = next_record_id(next_id)?;
            if old != 0 {
                id_map.insert(old, fresh);
            }
            r.id = fresh;
        }
        used.insert(r.id);
    }
    for r in &mut parsed {
        if r.supersedes != 0 {
            if let Some(new) = id_map.get(&r.supersedes) {
                r.supersedes = *new;
            }
        }
    }
    let new_ids: Vec<u64> = parsed.iter().map(|r| r.id).collect();
    let mut all = existing.records;
    all.extend(parsed);
    write_file_inner(path, &all)?;
    Ok(new_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_line_first_line_truncated_and_escaped() {
        assert_eq!(summary_line("short text"), "short text");
        // Multi-line text: only the first line, marked as cut short.
        assert_eq!(summary_line("first line\nsecond line"), "first line…");
        let long = "x".repeat(200);
        let s = summary_line(&long);
        assert_eq!(s.chars().count(), 121); // 120 chars + …
        assert!(s.ends_with('…'));
        // Control characters are escaped, never raw newlines in the line.
        assert_eq!(summary_line("a\tb"), "a\\tb");
        assert_eq!(summary_line(""), "");
    }

    #[test]
    fn normalise_text_trims_collapses_and_dedups_punctuation() {
        // #35: trim, collapse blank-line runs, collapse trailing
        // punctuation runs.
        assert_eq!(normalise_text("  hello world  "), "hello world");
        assert_eq!(normalise_text("a\n\n\n\nb"), "a\n\nb");
        assert_eq!(normalise_text("a\n\nb"), "a\n\nb");
        assert_eq!(normalise_text("wow!!!"), "wow!");
        assert_eq!(normalise_text("hmm..."), "hmm.");
        assert_eq!(normalise_text("really?!?!"), "really!");
        // A single trailing mark is untouched, as is mid-text punctuation.
        assert_eq!(normalise_text("wow!"), "wow!");
        assert_eq!(normalise_text("wait... what?"), "wait... what?");
        // Trailing whitespace per line goes; leading indentation stays.
        assert_eq!(
            normalise_text("  code\n    indented  \n"),
            "code\n    indented"
        );
        assert_eq!(normalise_text("   \n\n  "), "");
    }

    #[test]
    fn normalise_text_strips_leading_question_only_when_unambiguous() {
        // #38: explicit Q:/A: markers.
        assert_eq!(normalise_text("Q: what is X?\nA: it is Y"), "it is Y");
        assert_eq!(
            normalise_text("Question: what is X?\n\nIt is Y."),
            "It is Y."
        );
        assert_eq!(normalise_text("Q: what is X? A: it is Y"), "it is Y");
        assert_eq!(normalise_text("Q: what is X?\nAnswer: it is Y"), "it is Y");
        // First paragraph entirely a single question, answer follows.
        assert_eq!(
            normalise_text("What is the capital of France?\n\nParis."),
            "Paris."
        );
        // A memory that IS only a question is stored as-is.
        assert_eq!(normalise_text("What is X?"), "What is X?");
        assert_eq!(normalise_text("Q: what is X?"), "Q: what is X?");
        // Ordinary text with a `?` mid-text is untouched.
        assert_eq!(
            normalise_text("Is this real? Probably not. The user likes rust."),
            "Is this real? Probably not. The user likes rust."
        );
        assert_eq!(
            normalise_text("The user asked: what is rust? The answer is a language."),
            "The user asked: what is rust? The answer is a language."
        );
        // Two questions in the first paragraph: not a single question.
        assert_eq!(
            normalise_text("What is X? And what is Y?\n\nBoth are Z."),
            "What is X? And what is Y?\n\nBoth are Z."
        );
        // Q: with no answer after it: untouched.
        assert_eq!(
            normalise_text("Q: what is X?\nStill the same question, continued."),
            "Q: what is X?\nStill the same question, continued."
        );
        // " a: " inside the question itself is not an answer marker.
        assert_eq!(normalise_text("Q: what is a: test?"), "Q: what is a: test?");
    }

    #[test]
    fn cap_marker_is_short_and_budgeted_at_three_tokens() {
        // #9: "… [+N…]" replaces the old "~10 token" marker; the record
        // line still carries #<id>, so `get` stays discoverable.
        let mut r = Record::new(RecordType::Fact, 0.5, 0, "x".repeat(4000));
        r.id = 7;
        assert_eq!(
            display_text(&r, Some(200)),
            format!("{}… [+3800…]", "x".repeat(200))
        );
        assert_eq!(TRUNCATION_MARKER_TOKENS, 3);
        // Budget: 200 chars = 50 tokens + 1 + 3 marker tokens.
        assert_eq!(r.est_tokens_capped(Some(200)), 54);
        assert_eq!(r.est_tokens_capped(None), 1001);
    }

    #[test]
    fn tokens_report_groups_by_day_type_and_query() {
        // #91: last-7-days report, newest day first, top queries by tokens.
        let entries = vec![
            RecallLedgerEntry {
                ts: 1_700_000_000,
                query: "rust".to_string(),
                max_tokens: 2000,
                tokens_used: 100,
                records: 2,
                types: BTreeMap::from([("fact".to_string(), 2)]),
                record_ids: vec![1, 2],
                file_stat: None,
            },
            RecallLedgerEntry {
                ts: 1_700_000_000 + 86_400,
                query: "rust".to_string(),
                max_tokens: 2000,
                tokens_used: 50,
                records: 1,
                types: BTreeMap::from([("episode".to_string(), 1)]),
                record_ids: vec![3],
                file_stat: None,
            },
            RecallLedgerEntry {
                ts: 1_700_000_000 - 10 * 86_400,
                query: "old".to_string(),
                max_tokens: 2000,
                tokens_used: 999,
                records: 9,
                types: BTreeMap::new(),
                record_ids: vec![],
                file_stat: None,
            },
        ];
        let now = 1_700_000_000 + 86_400;
        let report = tokens_report(&entries, 7, now);
        // 2023-11-14 and 2023-11-15 (UTC); the 10-day-old entry is out.
        assert!(
            report.contains("2023-11-15: 1 recalls, 50 tokens, 1 records"),
            "{report}"
        );
        assert!(
            report.contains("2023-11-14: 1 recalls, 100 tokens, 2 records"),
            "{report}"
        );
        assert!(!report.contains("999"), "{report}");
        assert!(
            report.contains("total: 2 recalls, 150 tokens, 3 records"),
            "{report}"
        );
        assert!(report.contains("by type: episode=1, fact=2"), "{report}");
        assert!(
            report.contains("by query: \"rust\": 2 recalls, 150 tokens"),
            "{report}"
        );
        assert_eq!(
            tokens_report(&entries, 7, 1_700_000_000 - 20 * 86_400),
            "no recall data in the last 7 days"
        );
    }

    fn cost_entry(query: &str, tokens_used: usize, record_ids: Vec<u64>) -> RecallLedgerEntry {
        RecallLedgerEntry {
            ts: 1_700_000_000,
            query: query.to_string(),
            max_tokens: 500,
            tokens_used,
            records: record_ids.len(),
            types: BTreeMap::new(),
            record_ids,
            file_stat: None,
        }
    }

    fn cost_record(id: u64, salience: f32, text: &str) -> Record {
        let mut r = Record::new(RecordType::Fact, salience, 0, text.to_string());
        r.id = id;
        r
    }

    #[test]
    fn record_costs_ranks_most_returned_times_most_expensive_first() {
        // #92: lifetime = returns x cost; most expensive first; a
        // never-returned record costs 0; a ledger id the file no
        // longer holds keeps its returns but costs 0.
        let long = "word ".repeat(150); // ~750 chars, ~190 tokens
        let records = vec![
            cost_record(1, 0.9, &long),
            cost_record(2, 0.9, &long),
            cost_record(3, 0.9, "short note"),
            cost_record(4, 0.9, &long), // never returned
        ];
        let entries = vec![
            cost_entry("a", 10, vec![1]),
            cost_entry("a", 10, vec![1]),
            cost_entry("a", 10, vec![1]),
            cost_entry("b", 10, vec![2]),
            cost_entry("c", 10, vec![3]),
            cost_entry("d", 10, vec![99]), // deleted record, 1 return
        ];
        let costs = record_costs(&entries, &records);
        assert_eq!(costs[0].id, 1); // 3 returns x long = most expensive
        assert_eq!(costs[0].returns, 3);
        assert_eq!(
            costs[0].lifetime_tokens,
            costs[0].returns * costs[0].cost_per_recall
        );
        assert_eq!(costs[1].id, 2); // 1 return x long
        assert_eq!(costs[2].id, 3); // 1 return x short
        assert_eq!(costs[3].id, 99); // 1 return, record gone: 0
        assert_eq!(costs[3].returns, 1);
        assert_eq!(costs[3].lifetime_tokens, 0);
        assert_eq!(costs[4].id, 4); // never returned: 0
        assert_eq!(costs[4].returns, 0);
        assert_eq!(costs[4].lifetime_tokens, 0);
        let gone = costs.iter().find(|c| c.id == 99).unwrap();
        assert_eq!(gone.returns, 1);
        assert_eq!(gone.cost_per_recall, 0);
        assert_eq!(gone.lifetime_tokens, 0);
        // The report lists the top 10 with returns, and is empty
        // when nothing was ever returned.
        let report = expensive_records_report(&costs);
        assert!(report.contains("most expensive records"), "{report}");
        assert!(report.contains("#1: 3 returns"), "{report}");
        assert!(!report.contains("#4:"), "{report}");
        assert!(!report.contains("#99:"), "{report}");
        assert_eq!(expensive_records_report(&[]), "");
    }

    #[test]
    fn waste_ranking_never_returned_long_outranks_often_returned_long() {
        // #97: waste = cost / (1 + returns). A long never-returned
        // record scores its full cost; the same record returned 100
        // times scores ~1% of it.
        let long = "word ".repeat(120); // ~600 chars, >120 tokens
        let records = vec![
            cost_record(1, 0.9, &long),  // long, never returned
            cost_record(2, 0.9, &long),  // long, returned 100 times
            cost_record(3, 0.1, "tiny"), // short, low salience
        ];
        let mut entries = Vec::new();
        for _ in 0..100 {
            entries.push(cost_entry("q", 10, vec![2]));
        }
        let waste = waste_ranking(&entries, &records);
        assert_eq!(waste[0].id, 1, "{waste:?}");
        assert_eq!(waste[0].action, WasteAction::Summarise);
        assert_eq!(waste[1].id, 3, "{waste:?}");
        assert_eq!(waste[1].action, WasteAction::Forget);
        assert_eq!(waste[2].id, 2, "{waste:?}");
        assert!(waste[2].waste < waste[0].waste / 50.0, "{waste:?}");
        let text = waste_report_text(&waste);
        assert!(text.contains("action=summarise"), "{text}");
        assert!(text.contains("action=forget"), "{text}");
        assert_eq!(waste_report_text(&[]), "no records to rank");
    }

    #[test]
    fn tokens_saved_sums_baseline_minus_actual_and_zero_for_empty_ledger() {
        // #100: baseline = full text of every returned record
        // (current texts, same estimator); saving per recall is
        // floored at 0; a deleted record contributes nothing.
        let records = vec![
            cost_record(1, 0.9, "rust is the systems language for backend work"),
            cost_record(2, 0.9, "the user prefers tea in the afternoon"),
        ];
        let entries = vec![
            cost_entry("rust", 10, vec![1, 2]),
            cost_entry("tea", 5, vec![2]),
            cost_entry("gone", 7, vec![99]),
        ];
        let report = tokens_saved(&entries, &records);
        let c1 = record_recall_tokens(&records[0]);
        let c2 = record_recall_tokens(&records[1]);
        assert_eq!(report.baseline_tokens, c1 + 2 * c2);
        assert_eq!(report.actual_tokens, 22);
        assert_eq!(
            report.saved_tokens,
            (c1 + c2).saturating_sub(10) + c2.saturating_sub(5)
        );
        let text = savings_report_text(&report);
        assert!(
            text.contains(&format!("saved: {} tokens", report.saved_tokens)),
            "{text}"
        );
        assert!(text.contains("100M"), "{text}");
        let empty = tokens_saved(&[], &records);
        assert_eq!(empty.saved_tokens, 0);
        assert_eq!(empty.baseline_tokens, 0);
        assert_eq!(empty.actual_tokens, 0);
    }

    #[test]
    fn budget_config_parses_budgets_table_and_falls_back() {
        // #98: [budgets] only; comments and other sections ignored;
        // malformed lines ignored; exact name, then `default`.
        let cfg = parse_budget_config(
            "# comment\n[budgets]\nclaude-code = 2000\ncron = 500\ndefault = 1000\nbad = nope\n[other]\nclaude-code = 1\n",
        );
        assert_eq!(cfg.budget_for(Some("claude-code")), Some(2000));
        assert_eq!(cfg.budget_for(Some("cron")), Some(500));
        assert_eq!(cfg.budget_for(Some("unknown")), Some(1000));
        assert_eq!(cfg.budget_for(None), Some(1000));
        assert_eq!(
            parse_budget_config("[budgets]\nclaude-code = 2000\n").budget_for(Some("other")),
            None
        );
        assert_eq!(parse_budget_config("").budget_for(None), None);
        assert_eq!(
            budget_config_path(Path::new("/tmp/x/memory.larp")),
            PathBuf::from("/tmp/x/.larp.toml")
        );
        assert_eq!(
            read_budget_config(Path::new("/tmp/does-not-exist/memory.larp")),
            BudgetConfig::default()
        );
    }

    fn bench_record(id: u64, text: String) -> Record {
        let mut r = Record::new(RecordType::Fact, 0.9, 0, text);
        r.id = id;
        r
    }

    #[test]
    fn bench_caps_runs_the_standard_set() {
        // #95/#96: 9 questions at each of the 4 caps; hit@5 is never
        // below hit@1; every cap spends tokens.
        let records: Vec<Record> = bench_corpus_texts()
            .into_iter()
            .enumerate()
            .map(|(i, t)| bench_record((i + 1) as u64, t))
            .collect();
        assert_eq!(bench_corpus_queries().len(), 9);
        let results = bench_caps(
            &records,
            &BENCH_RECALL_CAPS,
            BENCH_RECALL_MAX_TOKENS,
            now_unix(),
        );
        assert_eq!(results.len(), 4);
        for r in &results {
            assert_eq!(r.questions, 9);
            assert!(r.tokens_used > 0, "{r:?}");
            assert!(r.hit5 >= r.hit1, "{r:?}");
        }
        assert!(recommend_cap(&results).is_some());
        let report = bench_recall_report(&results);
        assert!(report.contains("bench-recall: 9 questions"), "{report}");
        assert!(report.contains("recommendation: cap"), "{report}");
    }

    #[test]
    fn recommend_cap_picks_cheapest_accurate_cap() {
        // #95: cheapest cap with hit@1 >= best - 1 wins; a cheaper
        // cap that drops accuracy below the bar is not recommended;
        // no correct answers means no recommendation.
        let cap = |c: Option<usize>, tokens: usize, hit1: usize| CapBench {
            cap_chars: c,
            max_tokens: 500,
            questions: 9,
            tokens_used: tokens,
            hit1,
            hit5: hit1,
        };
        let results = vec![
            cap(None, 1000, 5),
            cap(Some(50), 400, 5),
            cap(Some(120), 600, 4),
            cap(Some(500), 900, 3),
        ];
        assert_eq!(recommend_cap(&results), Some(1)); // cap 50
                                                      // Cap 50 is cheaper still but drops to hit@1 3 < 4: not it.
        let results = vec![
            cap(None, 1000, 5),
            cap(Some(50), 100, 3),
            cap(Some(120), 600, 4),
            cap(Some(500), 900, 5),
        ];
        assert_eq!(recommend_cap(&results), Some(2)); // cap 120
        assert_eq!(
            recommend_cap(&[cap(None, 10, 0), cap(Some(50), 5, 0)]),
            None
        );
        assert_eq!(cap(Some(50), 400, 5).tokens_per_correct(), Some(80.0));
        assert_eq!(cap(Some(50), 400, 0).tokens_per_correct(), None);
        assert_eq!(bench_recall_report(&[]), "bench-recall: no caps measured");
    }

    #[test]
    fn token_gate_allows_ten_percent_headroom() {
        // #96: at most baseline + 10%, inclusive.
        assert!(token_gate_allows(1000, 1000));
        assert!(token_gate_allows(1100, 1000));
        assert!(!token_gate_allows(1101, 1000));
        assert!(token_gate_allows(0, 0));
    }

    #[test]
    fn crc_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn legacy_record_roundtrip() {
        let mut r = Record::new(RecordType::Fact, 0.8, 0, "hello world".to_string());
        r.id = 7;
        let decoded = decode_record_legacy(&encode_record_legacy(&r)).unwrap();
        assert_eq!(decoded.id, 7);
        assert_eq!(decoded.text, "hello world");
        assert!((decoded.salience - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn v3_record_roundtrip_with_tags_and_meta() {
        let mut r = Record::new(RecordType::Fact, 0.8, 0, "hello world".to_string());
        r.id = 7;
        r.tags = vec!["work".to_string(), "rust".to_string()];
        r.meta = vec![("source".to_string(), "cli".to_string())];
        let frame = encode_frame_v3(&r).unwrap();
        // Decode the frame the way the reader does.
        let mut p = 0usize;
        let len = get_uvarint(&frame, &mut p).unwrap() as usize;
        p += 4; // crc
        let id = get_uvarint(&frame, &mut p).unwrap();
        let flags = frame[p];
        p += 1;
        let stored = &frame[p..p + len];
        let payload = if flags & FLAG_COMPRESSED != 0 {
            decompress_capped(stored).unwrap()
        } else {
            stored.to_vec()
        };
        let decoded = decode_record_v3(&payload, id).unwrap();
        assert_eq!(decoded.id, 7);
        assert_eq!(decoded.text, "hello world");
        assert_eq!(decoded.tags, vec!["work", "rust"]);
        assert_eq!(
            decoded.meta,
            vec![("source".to_string(), "cli".to_string())]
        );
    }

    #[test]
    fn nan_salience_is_sanitized() {
        let r = Record::new(RecordType::Fact, f32::NAN, 0, "x".to_string());
        assert!(r.salience.is_finite());
        assert!((r.salience - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn varint_roundtrip() {
        for v in [0u64, 1, 127, 128, 300, 16384, u64::MAX] {
            let mut buf = Vec::new();
            put_uvarint(&mut buf, v);
            let mut off = 0;
            assert_eq!(get_uvarint(&buf, &mut off).unwrap(), v);
            assert_eq!(off, buf.len());
        }
        for v in [0i64, -1, 1, -300, 1_793_000_000, i64::MIN, i64::MAX] {
            let mut buf = Vec::new();
            put_svarint(&mut buf, v);
            let mut off = 0;
            assert_eq!(get_svarint(&buf, &mut off).unwrap(), v);
        }
        // Overlong encodings are rejected, not read past the buffer.
        let mut off = 0;
        assert!(get_uvarint(&[0xFF; 12], &mut off).is_none());
    }

    fn stub_sidecar(pairs: &[(u64, Vec<Vec<f32>>)]) -> sidecar::Sidecar {
        let header = sidecar::SidecarHeader {
            dim: 2,
            quant: sidecar::Quantisation::Fp32,
            model_id: "test/stub".to_string(),
            source_mtime_ns: 0,
            source_len: 0,
            source_count: 0,
        };
        let mut s = sidecar::Sidecar::new(header);
        for (id, chunks) in pairs {
            s.vectors.insert(*id, chunks.clone());
        }
        s
    }

    fn rec_with_id(id: u64, text: &str) -> Record {
        let mut r = Record::new(RecordType::Fact, 0.9, 0, text.to_string());
        r.id = id;
        r
    }

    #[test]
    fn rrf_fuse_weights_ranks() {
        let fused = rrf_fuse(&[(0.5, vec![1, 2, 3]), (0.35, vec![2, 1])], 60.0);
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].0, 1);
        assert_eq!(fused[1].0, 2);
        assert_eq!(fused[2].0, 3);
        // Rank 1 in a leg contributes w/(k+1); rank 2 contributes w/(k+2).
        assert!((fused[0].1 - (0.5 / 61.0 + 0.35 / 62.0)).abs() < 1e-12);
        assert!((fused[1].1 - (0.5 / 62.0 + 0.35 / 61.0)).abs() < 1e-12);
        assert!((fused[2].1 - (0.5 / 63.0)).abs() < 1e-12);
        // Empty legs and zero-weight legs contribute nothing.
        assert!(rrf_fuse(&[], 60.0).is_empty());
        assert!(rrf_fuse(&[(0.0, vec![1]), (0.5, vec![])], 60.0).is_empty());
    }

    #[test]
    fn vector_leg_drops_nonpositive_cosine() {
        let records = vec![
            rec_with_id(1, "alpha"),
            rec_with_id(2, "beta"),
            rec_with_id(3, "gamma"),
        ];
        let sc = stub_sidecar(&[
            (1, vec![vec![1.0, 0.0]]),
            (2, vec![vec![0.0, 1.0]]),
            (3, vec![vec![-1.0, 0.0]]),
        ]);
        // Query [1,0]: record 1 cosine 1, record 2 cosine 0 (dropped),
        // record 3 cosine -1 (dropped).
        assert_eq!(
            vector_leg(&records, &[1.0, 0.0], &sc, &Filter::default(), 0),
            vec![1]
        );
        // A record with no vectors is skipped, not ranked.
        let sc2 = stub_sidecar(&[(1, vec![vec![1.0, 0.0]])]);
        assert_eq!(
            vector_leg(&records, &[1.0, 0.0], &sc2, &Filter::default(), 0),
            vec![1]
        );
    }

    #[test]
    fn hybrid_search_finds_paraphrase_bm25_misses() {
        let records = vec![
            rec_with_id(1, "client will not pay the outstanding invoice"),
            rec_with_id(2, "prefers rust"),
            rec_with_id(3, "home base is Ottawa"),
        ];
        // The query vector matches the invoice record exactly; the
        // others are orthogonal, so their cosine is 0 and they drop out.
        let sc = stub_sidecar(&[
            (1, vec![vec![1.0, 0.0]]),
            (2, vec![vec![0.0, 1.0]]),
            (3, vec![vec![0.0, 1.0]]),
        ]);
        // BM25 alone finds nothing: "unpaid bill" shares no token with
        // any record. This is the gap the vector leg closes.
        assert!(search(&records, "unpaid bill", 0).is_empty());
        let hits = hybrid_search(
            &records,
            "unpaid bill",
            Some(&[1.0, 0.0]),
            Some(&sc),
            None,
            0,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.id, 1);
        // Fused score = RRF (0.35/61) x salience (0.9, stored as f32)
        // x decay (1.0) x per-type salience (1.25 for a fact, #18). The
        // f32->f64 cast matters: 0.9f32 is not 0.9f64.
        assert!((hits[0].score - (0.35 / 61.0 * 0.9f32 as f64 * 1.25)).abs() < 1e-12);
        // No query vector / no sidecar: hybrid degrades to BM25.
        assert!(hybrid_search(&records, "unpaid bill", None, Some(&sc), None, 0).is_empty());
        assert!(
            hybrid_search(&records, "unpaid bill", Some(&[1.0, 0.0]), None, None, 0).is_empty()
        );
        assert!(
            hybrid_search(&records, "rust", Some(&[1.0, 0.0]), Some(&sc), None, 0)
                .iter()
                .any(|s| s.record.id == 2)
        );
    }

    #[test]
    fn porter_stemmer_vectors() {
        let stem = |w: &str| {
            let (b, len) = porter_stem_ascii(w).unwrap();
            std::str::from_utf8(&b[..len]).unwrap().to_string()
        };
        assert_eq!(stem("deploy"), "deploy");
        assert_eq!(stem("deployed"), "deploy");
        assert_eq!(stem("deploying"), "deploy");
        assert_eq!(stem("deployment"), "deploy");
        assert_eq!(stem("caching"), "cach");
        assert_eq!(stem("cached"), "cach");
        assert_eq!(stem("cache"), "cach");
        assert_eq!(stem("migrating"), "migrat");
        assert_eq!(stem("migration"), "migrat");
        assert_eq!(stem("retries"), "retri");
        assert_eq!(stem("retry"), "retri");
        assert_eq!(stem("rust"), "rust");
        assert_eq!(stem("trust"), "trust");
        assert_ne!(stem("rust"), stem("trust"));
    }
}

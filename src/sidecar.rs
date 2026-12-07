//! Semantic-vector sidecar (`<file>.vec`) for v1.4.
//!
//! The `.larp` file is never touched by semantic recall. Vectors live in a
//! rebuildable sidecar next to it: record id -> one float32 vector per
//! text chunk (see `docs/VECTORS.md` for the full spec). A lost or corrupt
//! sidecar is never data loss — `larp index` rebuilds it.
//!
//! The sidecar is a cache, so it carries no CRC and no repair path: a
//! sidecar that fails to parse, or whose header disagrees with the
//! `.larp` file, is stale and gets rebuilt.

use crate::embed::cosine;
use crate::{get_bytes, get_uvarint, put_uvarint, read_file, Record};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const SIDECAR_MAGIC: &[u8; 4] = b"LARV";
/// Sidecar version 2 (#33/#34): v1 stored fp32 vectors only; v2 adds a
/// quantisation byte to the header (0 = fp32, 1 = fp16, 2 = int8). A v1
/// sidecar fails the version check in `SidecarHeader::decode` and is
/// treated as stale — rebuilt automatically, the same as any other
/// stale sidecar. The sidecar is a cache, so no migration is needed.
pub const SIDECAR_VERSION: u16 = 2;

/// How chunk vectors are stored in a v2 sidecar (#33/#34). The in-memory
/// representation stays f32; quantisation applies only at encode/decode
/// time, so an incremental build can re-encode existing vectors at a new
/// quantisation without re-embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quantisation {
    /// 2 bytes per component (default, #33): halves the sidecar vs fp32.
    #[default]
    Fp16,
    /// 4 bytes per component (v1 layout, kept for exactness).
    Fp32,
    /// 1 byte per component + one f32 scale per vector (#34): a quarter
    /// of fp32. Opt-in: the ranking is robust to it at 384 dimensions,
    /// but the 9-query bench shows a small hit (see `docs/BENCHMARKS.md`).
    Int8,
}

impl Quantisation {
    pub fn code(self) -> u8 {
        match self {
            Quantisation::Fp32 => 0,
            Quantisation::Fp16 => 1,
            Quantisation::Int8 => 2,
        }
    }

    pub fn from_code(code: u8) -> Option<Quantisation> {
        match code {
            0 => Some(Quantisation::Fp32),
            1 => Some(Quantisation::Fp16),
            2 => Some(Quantisation::Int8),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Quantisation::Fp32 => "fp32",
            Quantisation::Fp16 => "fp16",
            Quantisation::Int8 => "int8",
        }
    }

    pub fn parse(s: &str) -> Option<Quantisation> {
        match s.to_ascii_lowercase().as_str() {
            "fp32" => Some(Quantisation::Fp32),
            "fp16" => Some(Quantisation::Fp16),
            "int8" => Some(Quantisation::Int8),
            _ => None,
        }
    }
}

/// f32 -> IEEE 754 binary16 bits, round-to-nearest-even (#33).
/// Implemented by hand: the `half` crate is not in the dependency tree,
/// and this batch adds no new crates. Inf maps to inf, NaN to a
/// canonical quiet NaN, overflow to inf, underflow to (signed) zero.
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00 // inf
        } else {
            sign | 0x7E00 // canonical quiet NaN
        };
    }
    let e = exp - 112; // fp16 bias is 15, f32 bias is 127: 127 - 15
    if e >= 31 {
        return sign | 0x7C00; // overflow -> inf
    }
    if e <= 0 {
        // Subnormal fp16 (or zero).
        if e < -10 {
            return sign; // too small even for the smallest subnormal
        }
        let m = mant | 0x0080_0000; // restore the hidden bit
        let shift = (14 - e) as u32;
        // Round-to-nearest-even: add half-minus-one plus the lsb of
        // the kept part, then shift. A tie rounds to even.
        let lsb = (m >> shift) & 1;
        let rounded = (m + (1u32 << (shift - 1)) - 1 + lsb) >> shift;
        if rounded == 0x400 {
            return sign | 0x0400; // rounded up to the smallest normal
        }
        return sign | rounded as u16;
    }
    // Normal: round the 23-bit mantissa to 10 bits, nearest-even.
    let rounded = (mant + 0xFFF + ((mant >> 13) & 1)) >> 13;
    if rounded == 0x400 {
        // Mantissa overflow carries into the exponent.
        if e + 1 >= 31 {
            return sign | 0x7C00;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | rounded as u16
}

/// IEEE 754 binary16 bits -> f32 (#33). Exact for every fp16 value.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x3FF) as u32;
    let out = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                // Subnormal: normalise. Value is mant * 2^-24.
                let mut e = -14i32;
                let mut m = mant;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        }
        31 => sign | 0x7F80_0000 | (mant << 13), // inf / NaN
        _ => sign | (((exp as u32) + 112) << 23) | (mant << 13),
    };
    f32::from_bits(out)
}

/// Quantise one vector to int8 (#34): per-vector scale `max_abs / 127`,
/// values rounded to the nearest integer in [-127, 127]. An all-zero
/// vector gets scale 0 and all-zero codes.
fn quantise_int8(vec: &[f32]) -> (f32, Vec<i8>) {
    let max = vec.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    if max == 0.0 {
        return (0.0, vec![0i8; vec.len()]);
    }
    let scale = max / 127.0;
    let codes = vec
        .iter()
        .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, codes)
}

/// Dequantise one int8 vector (#34): `code * scale`.
fn dequantise_int8(scale: f32, codes: &[i8]) -> Vec<f32> {
    codes.iter().map(|&c| c as f32 * scale).collect()
}

/// The embedder a sidecar build needs. Implemented by the ONNX runtime in
/// `embed.rs` (Phase 2); tests use a stub. Chunking lives here: the
/// embedder splits text into at most-256-token chunks and returns one
/// vector per chunk.
pub trait Embedder {
    fn model_id(&self) -> &str;
    fn dim(&self) -> usize;
    /// One vector per chunk, in chunk order. An empty text embeds to no
    /// chunks; the record simply gets no vector.
    fn embed_chunks(&self, text: &str) -> Result<Vec<Vec<f32>>, String>;
}

/// Sibling sidecar path for a memory file: `memory.larp` -> `memory.larp.vec`.
pub fn sidecar_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".vec");
    PathBuf::from(s)
}

/// (mtime in nanoseconds since the Unix epoch, byte length) for a file.
pub fn file_stat(path: &Path) -> Result<(u64, u64), String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() * 1_000_000_000 + d.subsec_nanos() as u64)
        .unwrap_or(0);
    Ok((mtime_ns, meta.len()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarHeader {
    pub dim: u16,
    /// v2 only: how vectors are stored (0 = fp32, 1 = fp16, 2 = int8).
    pub quant: Quantisation,
    pub model_id: String,
    pub source_mtime_ns: u64,
    pub source_len: u64,
    pub source_count: u64,
}

impl SidecarHeader {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SIDECAR_MAGIC);
        out.extend_from_slice(&SIDECAR_VERSION.to_le_bytes());
        out.extend_from_slice(&self.dim.to_le_bytes());
        out.push(self.quant.code());
        put_uvarint(&mut out, self.model_id.len() as u64);
        out.extend_from_slice(self.model_id.as_bytes());
        out.extend_from_slice(&self.source_mtime_ns.to_le_bytes());
        out.extend_from_slice(&self.source_len.to_le_bytes());
        out.extend_from_slice(&self.source_count.to_le_bytes());
        out
    }

    /// Parse a header at the start of `bytes`, returning the header and
    /// the offset just past it. None on bad magic, unsupported version,
    /// or truncation. `pub(crate)`: the v4 format stores the same
    /// header as an embedding segment's meta.
    pub(crate) fn decode(bytes: &[u8]) -> Option<(SidecarHeader, usize)> {
        if bytes.len() < 9 || &bytes[0..4] != SIDECAR_MAGIC {
            return None;
        }
        let version = u16::from_le_bytes(bytes[4..6].try_into().ok()?);
        if version != SIDECAR_VERSION {
            return None;
        }
        let dim = u16::from_le_bytes(bytes[6..8].try_into().ok()?);
        let quant = Quantisation::from_code(bytes[8])?;
        let mut off = 9usize;
        let model_len = get_uvarint(bytes, &mut off)? as usize;
        let model_bytes = get_bytes(bytes, &mut off, model_len)?;
        let model_id = String::from_utf8(model_bytes.to_vec()).ok()?;
        let mtime = u64::from_le_bytes(get_bytes(bytes, &mut off, 8)?.try_into().ok()?);
        let len = u64::from_le_bytes(get_bytes(bytes, &mut off, 8)?.try_into().ok()?);
        let count = u64::from_le_bytes(get_bytes(bytes, &mut off, 8)?.try_into().ok()?);
        Some((
            SidecarHeader {
                dim,
                quant,
                model_id,
                source_mtime_ns: mtime,
                source_len: len,
                source_count: count,
            },
            off,
        ))
    }
}

/// A parsed sidecar: header plus record id -> chunk vectors in order.
#[derive(Debug, Clone)]
pub struct Sidecar {
    pub header: SidecarHeader,
    /// Record id -> one vector per chunk, chunk order preserved.
    pub vectors: HashMap<u64, Vec<Vec<f32>>>,
}

impl Sidecar {
    pub fn new(header: SidecarHeader) -> Sidecar {
        Sidecar {
            header,
            vectors: HashMap::new(),
        }
    }

    /// True when this sidecar matches the given embedder, `.larp`
    /// file state, and quantisation. Any mismatch means stale: rebuild,
    /// never repair. (A quantisation mismatch rebuilds by re-encoding
    /// the kept vectors, not by re-embedding — see `build_index`.)
    pub fn is_fresh(
        &self,
        model_id: &str,
        dim: usize,
        quant: Quantisation,
        source_mtime_ns: u64,
        source_len: u64,
        source_count: u64,
    ) -> bool {
        self.header.model_id == model_id
            && self.header.dim as usize == dim
            && self.header.quant == quant
            && self.header.source_mtime_ns == source_mtime_ns
            && self.header.source_len == source_len
            && self.header.source_count == source_count
    }

    /// Chunk vectors for one record, in chunk order. Empty when the
    /// record has no vectors (never indexed, or empty text).
    pub fn vectors_for(&self, id: u64) -> &[Vec<f32>] {
        self.vectors.get(&id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Encode the whole sidecar (header + entries, sorted by id).
    /// Public so callers can measure the stored encoding (e.g. the
    /// quantisation size ratios) without writing a `.vec` file.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.header.encode();
        let mut ids: Vec<u64> = self.vectors.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let chunks = &self.vectors[&id];
            for (chunk_idx, vec) in chunks.iter().enumerate() {
                put_uvarint(&mut out, id);
                put_uvarint(&mut out, chunk_idx as u64);
                match self.header.quant {
                    Quantisation::Fp32 => {
                        for v in vec {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    Quantisation::Fp16 => {
                        for v in vec {
                            out.extend_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
                        }
                    }
                    Quantisation::Int8 => {
                        let (scale, codes) = quantise_int8(vec);
                        out.extend_from_slice(&scale.to_le_bytes());
                        out.extend_from_slice(&codes.iter().map(|c| *c as u8).collect::<Vec<u8>>());
                    }
                }
            }
        }
        out
    }

    /// Parse a whole sidecar file. Err on bad magic, unsupported version,
    /// truncation, or a vector whose length disagrees with the header dim.
    /// Callers treat Err as "stale, rebuild". `pub(crate)`: v4
    /// embedding-segment blocks decode the same way.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Sidecar, String> {
        let (header, mut off) = SidecarHeader::decode(bytes)
            .ok_or_else(|| "bad sidecar header (magic/version/truncated)".to_string())?;
        let dim = header.dim as usize;
        let mut vectors: HashMap<u64, Vec<Vec<f32>>> = HashMap::new();
        while off < bytes.len() {
            let id = get_uvarint(bytes, &mut off)
                .ok_or_else(|| "truncated sidecar entry (id)".to_string())?;
            let chunk = get_uvarint(bytes, &mut off)
                .ok_or_else(|| "truncated sidecar entry (chunk)".to_string())?
                as usize;
            let vec = match header.quant {
                Quantisation::Fp32 => {
                    let raw = get_bytes(bytes, &mut off, dim * 4)
                        .ok_or_else(|| "truncated sidecar entry (vector)".to_string())?;
                    let mut vec = Vec::with_capacity(dim);
                    for i in 0..dim {
                        vec.push(f32::from_le_bytes(
                            raw[i * 4..i * 4 + 4].try_into().unwrap(),
                        ));
                    }
                    vec
                }
                Quantisation::Fp16 => {
                    let raw = get_bytes(bytes, &mut off, dim * 2)
                        .ok_or_else(|| "truncated sidecar entry (vector)".to_string())?;
                    let mut vec = Vec::with_capacity(dim);
                    for i in 0..dim {
                        vec.push(f16_bits_to_f32(u16::from_le_bytes(
                            raw[i * 2..i * 2 + 2].try_into().unwrap(),
                        )));
                    }
                    vec
                }
                Quantisation::Int8 => {
                    let scale_bytes = get_bytes(bytes, &mut off, 4)
                        .ok_or_else(|| "truncated sidecar entry (scale)".to_string())?;
                    let scale = f32::from_le_bytes(scale_bytes.try_into().unwrap());
                    if !scale.is_finite() || scale < 0.0 {
                        return Err("bad sidecar entry (int8 scale)".to_string());
                    }
                    let raw = get_bytes(bytes, &mut off, dim)
                        .ok_or_else(|| "truncated sidecar entry (vector)".to_string())?;
                    let codes: Vec<i8> = raw.iter().map(|b| *b as i8).collect();
                    dequantise_int8(scale, &codes)
                }
            };
            let chunks = vectors.entry(id).or_default();
            // Entries are written sorted by (id, chunk); a chunk index
            // that is not the next one means the file is not ours.
            if chunks.len() != chunk {
                return Err(format!(
                    "sidecar entries out of order (record {id} chunk {chunk})"
                ));
            }
            chunks.push(vec);
        }
        Ok(Sidecar { header, vectors })
    }
}

/// Read a sidecar file. Ok(None) when it does not exist yet; Err when it
/// exists but cannot be parsed (caller rebuilds).
pub fn read_sidecar(path: &Path) -> Result<Option<Sidecar>, String> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(Sidecar::decode(&bytes)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// Load the vectors for a `.larp` file, wherever they live (#84):
/// in-file embedding segments for v4, the `.vec` sidecar for v1–v3.
/// Ok(None) when there are no vectors yet. A corrupt cache reads as
/// None (the caller rebuilds), never as an error.
pub fn load_vectors(path: &Path) -> Result<Option<Sidecar>, String> {
    if crate::file_is_v4(path) {
        crate::v4::read_vectors(path)
    } else {
        read_sidecar(&sidecar_path(path))
    }
}

/// True when the stored vectors are fresh for this embedder and
/// record count (#84): v4 compares model/dim/quant plus the stored
/// source count against the record count (the file's own stat fields
/// are unused for in-file vectors); v1–v3 use the `.vec` freshness
/// check against the file's mtime/length/count.
pub fn index_is_fresh(
    path: &Path,
    model_id: &str,
    dim: usize,
    quant: Quantisation,
    record_count: usize,
) -> bool {
    match load_vectors(path).ok().flatten() {
        Some(sc) => {
            if crate::file_is_v4(path) {
                sc.header.model_id == model_id
                    && sc.header.dim as usize == dim
                    && sc.header.quant == quant
                    && sc.header.source_count == record_count as u64
            } else {
                match file_stat(path) {
                    Ok((mtime_ns, len)) => {
                        sc.is_fresh(model_id, dim, quant, mtime_ns, len, record_count as u64)
                    }
                    Err(_) => false,
                }
            }
        }
        None => false,
    }
}

/// One pair of records whose stored vectors are near-identical (#28):
/// the lower id first, with the cosine between their first chunk
/// vectors. A record's first chunk carries its opening text; records
/// are usually one chunk, and a multi-chunk record's later chunks are
/// continuations, so the first chunk is the representative vector.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorDuplicate {
    pub a: u64,
    pub b: u64,
    pub cosine: f32,
}

/// Scan the sidecar's stored vectors pairwise for duplicates (#28):
/// pairs whose first-chunk cosine is at or above `threshold`
/// (0.99 in `larp dedup --dry-run`). These are duplicates the text
/// dedup missed — same meaning, different words, e.g. a paraphrase
/// or a word-order swap. O(n²) cosine comparisons over the records
/// that have vectors, so this runs on demand (`larp dedup`), not on
/// every recall. Pairs are returned best-cosine first, then by id.
/// Records with no vectors are skipped, never flagged.
pub fn find_vector_duplicates(sidecar: &Sidecar, threshold: f32) -> Vec<VectorDuplicate> {
    let mut ids: Vec<u64> = sidecar
        .vectors
        .iter()
        .filter(|(_, chunks)| !chunks.is_empty())
        .map(|(id, _)| *id)
        .collect();
    ids.sort_unstable();
    let mut out: Vec<VectorDuplicate> = Vec::new();
    for (i, &a) in ids.iter().enumerate() {
        let va = &sidecar.vectors[&a][0];
        for &b in &ids[i + 1..] {
            let vb = &sidecar.vectors[&b][0];
            let c = cosine(va, vb);
            if c >= threshold {
                out.push(VectorDuplicate { a, b, cosine: c });
            }
        }
    }
    out.sort_by(|x, y| {
        y.cosine
            .total_cmp(&x.cosine)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });
    out
}

/// Write a sidecar atomically (temp file + fsync + rename).
pub fn write_sidecar(path: &Path, sidecar: &Sidecar) -> Result<(), String> {
    crate::write_bytes_atomic(path, &sidecar.encode())
}

/// Result of a (re)build: what was embedded and what the sidecar holds.
pub struct IndexReport {
    /// Records embedded in this run (0 when already fresh).
    pub indexed: usize,
    /// Records whose vectors were reused from the existing sidecar
    /// (#66): `total_records - indexed` on an incremental build,
    /// `total_records` when already fresh, 0 on a full rebuild.
    pub reused: usize,
    /// Chunks written in this run.
    pub chunks: usize,
    /// Records in the `.larp` file.
    pub total_records: usize,
    /// Vectors now in the sidecar (records x chunks).
    pub total_chunks: usize,
    /// Sidecar bytes on disk.
    pub sidecar_bytes: u64,
    /// True when the sidecar was rebuilt from scratch.
    pub rebuilt: bool,
}

/// Build (or incrementally update) the sidecar for a `.larp` file.
///
/// - Fresh sidecar (header matches embedder + file state + quantisation):
///   nothing is embedded, the existing sidecar is returned.
/// - Same model, changed file: vectors for surviving record ids are
///   kept; only missing ids are embedded. A quantisation change alone
///   re-encodes the kept vectors at the new quantisation — no
///   re-embedding, since the in-memory vectors are always f32.
/// - Model change, corrupt sidecar, or `force`: full rebuild.
///
/// The record list is snapshotted under the `.larp` advisory lock, then
/// embedding runs unlocked. Before the atomic sidecar write, the file is
/// re-statted; if it moved, the snapshot is retaken (up to 2 retries),
/// so an append mid-index can never leave a sidecar whose header
/// disagrees with the file it describes.
pub fn build_index(
    larp_path: &Path,
    embedder: &dyn Embedder,
    force: bool,
    quant: Quantisation,
) -> Result<IndexReport, String> {
    // v4 files keep their vectors in-file (#84); the `.vec` path
    // below is for v1–v3 files only.
    if crate::file_is_v4(larp_path) {
        return crate::v4::build_index_v4(larp_path, embedder, force, quant);
    }
    let dim = embedder.dim();
    if dim == 0 || dim > u16::MAX as usize {
        return Err(format!("embedder dim out of range: {dim}"));
    }
    let vec_path = sidecar_path(larp_path);
    for _attempt in 0..3 {
        // Snapshot under the lock: records + file stat, consistent.
        let (records, mtime_ns, len) = {
            let _guard = crate::acquire_lock(larp_path)?;
            let data = read_file(larp_path)?;
            let (mtime_ns, len) = file_stat(larp_path)?;
            (data.records, mtime_ns, len)
        };
        let count = records.len() as u64;
        let header = SidecarHeader {
            dim: dim as u16,
            quant,
            model_id: embedder.model_id().to_string(),
            source_mtime_ns: mtime_ns,
            source_len: len,
            source_count: count,
        };
        if !force {
            // A corrupt sidecar is not an error here: it is a cache, so
            // it is rebuilt from scratch (read_sidecar's Err means
            // "unparseable", and the fresh check below treats None the
            // same way).
            if let Some(existing) = read_sidecar(&vec_path).ok().flatten() {
                if existing.is_fresh(embedder.model_id(), dim, quant, mtime_ns, len, count) {
                    let total_chunks: usize = existing.vectors.values().map(|c| c.len()).sum();
                    return Ok(IndexReport {
                        indexed: 0,
                        reused: records.len(),
                        chunks: 0,
                        total_records: records.len(),
                        total_chunks,
                        sidecar_bytes: std::fs::metadata(&vec_path).map(|m| m.len()).unwrap_or(0),
                        rebuilt: false,
                    });
                }
                if existing.header.model_id == embedder.model_id()
                    && existing.header.dim as usize == dim
                {
                    // Incremental: keep vectors for ids that still exist.
                    let mut sidecar = Sidecar::new(header.clone());
                    let mut indexed = 0usize;
                    let mut chunks = 0usize;
                    for r in &records {
                        if let Some(v) = existing.vectors.get(&r.id) {
                            sidecar.vectors.insert(r.id, v.clone());
                        } else {
                            let cv = embedder.embed_chunks(&r.text)?;
                            chunks += cv.len();
                            if !cv.is_empty() {
                                sidecar.vectors.insert(r.id, cv);
                            }
                            indexed += 1;
                        }
                    }
                    // #66: only the missing ids were embedded; the
                    // rest were reused from the existing sidecar.
                    let reused = records.len() - indexed;
                    return finish_index(
                        &vec_path, sidecar, &records, indexed, reused, chunks, false,
                    );
                }
            }
        }
        // Full rebuild.
        let mut sidecar = Sidecar::new(header);
        let mut chunks = 0usize;
        for r in &records {
            let cv = embedder.embed_chunks(&r.text)?;
            chunks += cv.len();
            if !cv.is_empty() {
                sidecar.vectors.insert(r.id, cv);
            }
        }
        let indexed = records.len();
        // Re-check the file before writing: if it moved, retake the
        // snapshot (the loop's next attempt). Otherwise write.
        let (mtime2, len2) = file_stat(larp_path)?;
        if mtime2 == mtime_ns && len2 == len {
            return finish_index(&vec_path, sidecar, &records, indexed, 0, chunks, true);
        }
    }
    // The file kept moving under us. One last snapshot + write: the
    // header describes exactly this snapshot, so a later use detects
    // any further drift as stale and rebuilds.
    let (records, mtime_ns, len) = {
        let _guard = crate::acquire_lock(larp_path)?;
        let data = read_file(larp_path)?;
        let (mtime_ns, len) = file_stat(larp_path)?;
        (data.records, mtime_ns, len)
    };
    let header = SidecarHeader {
        dim: dim as u16,
        quant,
        model_id: embedder.model_id().to_string(),
        source_mtime_ns: mtime_ns,
        source_len: len,
        source_count: records.len() as u64,
    };
    let mut sidecar = Sidecar::new(header);
    let mut chunks = 0usize;
    for r in &records {
        let cv = embedder.embed_chunks(&r.text)?;
        chunks += cv.len();
        if !cv.is_empty() {
            sidecar.vectors.insert(r.id, cv);
        }
    }
    let indexed = records.len();
    finish_index(&vec_path, sidecar, &records, indexed, 0, chunks, true)
}

fn finish_index(
    vec_path: &Path,
    sidecar: Sidecar,
    records: &[Record],
    indexed: usize,
    reused: usize,
    chunks: usize,
    rebuilt: bool,
) -> Result<IndexReport, String> {
    let total_chunks: usize = sidecar.vectors.values().map(|c| c.len()).sum();
    write_sidecar(vec_path, &sidecar)?;
    let sidecar_bytes = std::fs::metadata(vec_path).map(|m| m.len()).unwrap_or(0);
    Ok(IndexReport {
        indexed,
        reused,
        chunks,
        total_records: records.len(),
        total_chunks,
        sidecar_bytes,
        rebuilt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{append_record, RecordType};
    use std::cell::Cell;

    /// Deterministic stub: splits text into `chunk_chars`-sized chunks,
    /// one fixed vector per chunk (chunk i is all (i+1) as f32). Counts
    /// embed calls so incremental builds can prove they embed less.
    struct StubEmbedder {
        dim: usize,
        chunk_chars: usize,
        calls: Cell<usize>,
    }

    impl StubEmbedder {
        fn new(dim: usize, chunk_chars: usize) -> StubEmbedder {
            StubEmbedder {
                dim,
                chunk_chars,
                calls: Cell::new(0),
            }
        }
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

    fn tmpfile(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("larp-sidecar-{name}-{}.larp", std::process::id()))
    }

    fn rec(text: &str) -> Record {
        Record::new(RecordType::Fact, 0.9, 0, text.to_string())
    }

    #[test]
    fn sidecar_roundtrip_with_multi_chunk_entries() {
        let f = tmpfile("roundtrip");
        append_record(&f, rec("short")).unwrap();
        append_record(&f, rec("this is a much longer record text")).unwrap();
        let embedder = StubEmbedder::new(4, 10);
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(report.total_records, 2);
        assert!(report.rebuilt);
        // v4: the vectors live in the file itself — no `.vec` sidecar.
        assert!(!sidecar_path(&f).exists());
        let sidecar = load_vectors(&f).unwrap().unwrap();
        // "short" -> 1 chunk; the long text (34 chars, 10-char chunks) -> 4.
        assert_eq!(sidecar.vectors_for(1).len(), 1);
        assert_eq!(sidecar.vectors_for(2).len(), 4);
        assert_eq!(sidecar.vectors_for(2)[0], vec![1.0; 4]);
        assert_eq!(sidecar.vectors_for(2)[3], vec![4.0; 4]);
        assert_eq!(sidecar.vectors_for(99).len(), 0);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn staleness_detects_mtime_len_count_and_model_mismatch() {
        let f = tmpfile("stale");
        append_record(&f, rec("one")).unwrap();
        let embedder = StubEmbedder::new(4, 10);
        build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        let sidecar = load_vectors(&f).unwrap().unwrap();
        let h = &sidecar.header;
        assert!(sidecar.is_fresh(
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            h.source_mtime_ns,
            h.source_len,
            h.source_count
        ));
        assert!(!sidecar.is_fresh(
            "other/model",
            4,
            Quantisation::Fp16,
            h.source_mtime_ns,
            h.source_len,
            h.source_count
        ));
        assert!(!sidecar.is_fresh(
            "test/stub-embedder",
            8,
            Quantisation::Fp16,
            h.source_mtime_ns,
            h.source_len,
            h.source_count
        ));
        assert!(!sidecar.is_fresh(
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            h.source_mtime_ns + 1,
            h.source_len,
            h.source_count
        ));
        assert!(!sidecar.is_fresh(
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            h.source_mtime_ns,
            h.source_len + 1,
            h.source_count
        ));
        assert!(!sidecar.is_fresh(
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            h.source_mtime_ns,
            h.source_len,
            h.source_count + 1
        ));
        // v4 freshness (#84) is model/dim/quant + record count —
        // mtime/length do not matter, so a rewrite that changes both
        // (compact) leaves the index fresh, while an append (count
        // change) or a different model makes it stale.
        assert!(index_is_fresh(
            &f,
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            1
        ));
        crate::compact(&f).unwrap();
        assert!(index_is_fresh(
            &f,
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            1
        ));
        assert!(!index_is_fresh(&f, "other/model", 4, Quantisation::Fp16, 1));
        append_record(&f, rec("two")).unwrap();
        // The stored source count (1) no longer matches the record
        // count (2): stale.
        assert!(!index_is_fresh(
            &f,
            "test/stub-embedder",
            4,
            Quantisation::Fp16,
            2
        ));
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn incremental_build_embeds_only_missing_ids() {
        let f = tmpfile("incremental");
        append_record(&f, rec("first")).unwrap();
        append_record(&f, rec("second")).unwrap();
        let embedder = StubEmbedder::new(4, 10);
        build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(embedder.calls.get(), 2);
        // Fresh: second build embeds nothing.
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(report.indexed, 0);
        assert!(!report.rebuilt);
        assert_eq!(embedder.calls.get(), 2);
        // One append: only the new record is embedded.
        append_record(&f, rec("third")).unwrap();
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(report.indexed, 1);
        assert!(!report.rebuilt);
        assert_eq!(embedder.calls.get(), 3);
        let sidecar = load_vectors(&f).unwrap().unwrap();
        assert_eq!(sidecar.vectors.len(), 3);
        // Force: full rebuild embeds everything again.
        let report = build_index(&f, &embedder, true, Quantisation::Fp16).unwrap();
        assert!(report.rebuilt);
        assert_eq!(report.indexed, 3);
        assert_eq!(embedder.calls.get(), 6);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn incremental_build_reports_new_vs_reused() {
        // #66: the report surfaces the saving — new embeds vs vectors
        // reused from the existing sidecar.
        let f = tmpfile("reused-counts");
        append_record(&f, rec("first")).unwrap();
        append_record(&f, rec("second")).unwrap();
        let embedder = StubEmbedder::new(4, 10);
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert!(report.rebuilt);
        assert_eq!(report.indexed, 2);
        assert_eq!(report.reused, 0);
        // Fresh: nothing new, everything reused.
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(report.indexed, 0);
        assert_eq!(report.reused, 2);
        // One append: 1 new, 2 reused, sidecar still whole.
        append_record(&f, rec("third")).unwrap();
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert_eq!(report.indexed, 1);
        assert_eq!(report.reused, 2);
        assert_eq!(report.total_records, 3);
        let sidecar = load_vectors(&f).unwrap().unwrap();
        assert_eq!(sidecar.vectors.len(), 3);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn corrupt_sidecar_is_an_error_not_a_panic() {
        let f = tmpfile("corrupt");
        let vec_path = sidecar_path(&f);
        std::fs::write(&vec_path, b"NOT A SIDECAR").unwrap();
        assert!(read_sidecar(&vec_path).is_err());
        std::fs::write(&vec_path, b"LARV\x01\x00").unwrap();
        assert!(read_sidecar(&vec_path).is_err());
        // Valid header, truncated entry.
        let mut header = SidecarHeader {
            dim: 2,
            quant: Quantisation::Fp16,
            model_id: "m".to_string(),
            source_mtime_ns: 0,
            source_len: 0,
            source_count: 0,
        }
        .encode();
        header.extend_from_slice(&[1u8]); // id, then nothing
        std::fs::write(&vec_path, &header).unwrap();
        assert!(read_sidecar(&vec_path).is_err());
        let _ = std::fs::remove_file(&vec_path);
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn fp16_conversion_round_trips_exact_and_approximate_values() {
        // #33: values exactly representable in fp16 survive bit-exact.
        for v in [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            65504.0,
            2f32.powi(-14), // smallest normal fp16
            2f32.powi(-24), // smallest subnormal fp16
        ] {
            assert_eq!(f16_bits_to_f32(f32_to_f16_bits(v)), v, "exact for {v}");
        }
        // The sign of zero survives.
        assert_ne!(f32_to_f16_bits(-0.0f32) & 0x8000, 0);
        assert_eq!(f32_to_f16_bits(0.0f32) & 0x8000, 0);
        // Round-to-nearest-even on ties: 1 + 2^-11 is exactly halfway
        // between 1.0 (even mantissa 0) and the next fp16 (mantissa 1).
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.0 + 2f32.powi(-11))), 1.0);
        // 1 + 3*2^-11 is halfway between mantissa 1 (odd) and 2 (even).
        assert_eq!(
            f16_bits_to_f32(f32_to_f16_bits(1.0 + 3.0 * 2f32.powi(-11))),
            1.0 + 2f32.powi(-9)
        );
        // Approximate values stay within one fp16 step (2^-11 relative).
        for v in [0.1f32, 1.0 / 3.0, 123.456, -0.333] {
            let back = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!((back - v).abs() <= v.abs() * 0.001, "{v} -> {back}");
        }
        // Inf, NaN, overflow, underflow.
        assert_eq!(
            f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)),
            f32::INFINITY
        );
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e10)), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e-10)), 0.0);
    }

    #[test]
    fn int8_quantisation_round_trips_within_expected_error() {
        // #34: per-vector scale max_abs/127, error at most half a step.
        let v: Vec<f32> = vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.123, -0.987];
        let (scale, codes) = quantise_int8(&v);
        assert!((scale - 1.0 / 127.0).abs() < 1e-9);
        // 0.5 is a rounding tie (63.5 steps); either neighbour is correct.
        assert_eq!(codes[0], 0);
        assert!(codes[1] == 63 || codes[1] == 64);
        assert!(codes[2] == -63 || codes[2] == -64);
        assert_eq!(codes[3], 127);
        assert_eq!(codes[4], -127);
        assert_eq!(codes[5], 16);
        assert_eq!(codes[6], -125);
        let back = dequantise_int8(scale, &codes);
        for (a, b) in v.iter().zip(back.iter()) {
            assert!((a - b).abs() <= scale, "{a} -> {b}");
        }
        // All-zero vector: scale 0, all-zero codes, decodes to zeros.
        let (scale, codes) = quantise_int8(&[0.0; 4]);
        assert_eq!(scale, 0.0);
        assert_eq!(codes, vec![0i8; 4]);
        assert_eq!(dequantise_int8(scale, &codes), vec![0.0; 4]);
    }

    #[test]
    fn quantisation_changes_sidecar_size_fp16_half_int8_quarter() {
        // #33/#34: two 1-chunk vectors of dim 384 — fp32 ~3.1KB,
        // fp16 ~1.6KB, int8 ~0.8KB. The stub vectors are all 1.0, so
        // they also survive both quantisations exactly. The sizes are
        // compared on the uncompressed sidecar encoding: in v4 the
        // in-file embedding segments are zstd-compressed, and constant
        // 1.0 vectors compress to nearly nothing at any quantisation,
        // so the compressed segment sizes (report.sidecar_bytes)
        // cannot show the ratio.
        let f = tmpfile("quant-sizes");
        append_record(
            &f,
            rec("the user prefers rust for backend work and python for data scripts"),
        )
        .unwrap();
        append_record(
            &f,
            rec("meeting notes discussed quarterly planning and the invoice template"),
        )
        .unwrap();
        let embedder = StubEmbedder::new(384, 1000);
        build_index(&f, &embedder, true, Quantisation::Fp32).unwrap();
        let fp32 = load_vectors(&f).unwrap().unwrap().encode().len();
        build_index(&f, &embedder, true, Quantisation::Fp16).unwrap();
        let fp16 = load_vectors(&f).unwrap().unwrap().encode().len();
        build_index(&f, &embedder, true, Quantisation::Int8).unwrap();
        let int8 = load_vectors(&f).unwrap().unwrap().encode().len();
        assert!(fp16 * 5 < fp32 * 3, "fp16 {fp16} vs fp32 {fp32}");
        assert!(int8 * 5 < fp16 * 3, "int8 {int8} vs fp16 {fp16}");
        let sc = load_vectors(&f).unwrap().unwrap();
        assert_eq!(sc.header.quant, Quantisation::Int8);
        assert_eq!(sc.vectors_for(1)[0], vec![1.0; 384]);
        assert_eq!(sc.vectors_for(2)[0], vec![1.0; 384]);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn quantisation_change_reencodes_without_reembedding() {
        // #34: a quantisation change is stale (not fresh), but the
        // kept f32 vectors are re-encoded, not re-embedded.
        let f = tmpfile("quant-change");
        append_record(&f, rec("first")).unwrap();
        let embedder = StubEmbedder::new(4, 10);
        build_index(&f, &embedder, false, Quantisation::Fp32).unwrap();
        assert_eq!(embedder.calls.get(), 1);
        let report = build_index(&f, &embedder, false, Quantisation::Int8).unwrap();
        assert!(!report.rebuilt);
        assert_eq!(report.indexed, 0);
        assert_eq!(embedder.calls.get(), 1);
        let sidecar = load_vectors(&f).unwrap().unwrap();
        assert_eq!(sidecar.header.quant, Quantisation::Int8);
        // And now it IS fresh at int8.
        let report = build_index(&f, &embedder, false, Quantisation::Int8).unwrap();
        assert_eq!(report.indexed, 0);
        assert!(!report.rebuilt);
        assert_eq!(embedder.calls.get(), 1);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn v1_sidecar_is_stale_and_rebuilt() {
        // #33: a v1 sidecar (fp32 only, no quantisation byte) fails the
        // version check and is rebuilt automatically — the existing
        // stale-sidecar path, no migration.
        let f = tmpfile("v1-stale");
        append_record(&f, rec("one")).unwrap();
        append_record(&f, rec("two")).unwrap();
        // Hand-build a v1 sidecar: LARV + version 1 + dim + model +
        // stat + fp32 entries.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"LARV");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        put_uvarint(&mut bytes, 18);
        bytes.extend_from_slice(b"test/stub-embedder");
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for id in [1u64, 2] {
            put_uvarint(&mut bytes, id);
            put_uvarint(&mut bytes, 0);
            for _ in 0..4 {
                bytes.extend_from_slice(&9.0f32.to_le_bytes());
            }
        }
        std::fs::write(sidecar_path(&f), &bytes).unwrap();
        assert!(read_sidecar(&sidecar_path(&f)).is_err());
        let embedder = StubEmbedder::new(4, 10);
        let report = build_index(&f, &embedder, false, Quantisation::Fp16).unwrap();
        assert!(report.rebuilt);
        // The stale `.vec` is ignored (v4 keeps vectors in-file) and
        // left on disk, not deleted.
        assert!(sidecar_path(&f).exists());
        let sidecar = load_vectors(&f).unwrap().unwrap();
        assert_eq!(sidecar.header.quant, Quantisation::Fp16);
        assert_eq!(sidecar.vectors_for(1)[0], vec![1.0; 4]);
        assert_eq!(sidecar.vectors_for(2)[0], vec![1.0; 4]);
        let _ = std::fs::remove_file(&f);
        let _ = std::fs::remove_file(sidecar_path(&f));
    }

    #[test]
    fn missing_sidecar_reads_as_none() {
        let f = tmpfile("missing");
        assert!(read_sidecar(&sidecar_path(&f)).unwrap().is_none());
        let _ = std::fs::remove_file(&f);
    }
}

//! The pre-process cache: its on-disk format, and how it lives in memory.
//!
//! # Why 12 bits
//!
//! A cached value is a level on a fixed 80 dB axis, normalised to `0.0..=1.0`.
//! v2 and v3 stored it as a `u16`, which is 65 536 levels for a plot that is at
//! most a few thousand pixels tall. v4 stores 4 096, so the quantiser step is
//! `80 / 4095 = 0.01954 dB` and the worst rounding error is half of that:
//!
//! ```text
//! 80 / (2 × 4095) = 0.009768 dB
//! ```
//!
//! Measured over 11 tracks at the owner's settings, that costs nothing visible
//! and returns about 29 % of the file. **The 29 % is that corpus at those
//! settings**, not a guarantee, and an existing v2/v3 file does not shrink
//! because a v4 reader exists — only a fresh analysis writes v4.
//!
//! The bound above is the raw per-cell quantisation error and nothing more. It
//! is not a perceptual threshold, and it says nothing about what interpolation,
//! peak-hold decay or any other consumer does with a coarser grid.
//!
//! # Why the values stay quantised in memory
//!
//! `PreFrames` holds the codes, not decoded floats. A 248-second track at
//! 180 fps and 1024 bars is 44 645 rows; as `Vec<Vec<f32>>` that was 174 MiB
//! resident, and it existed so that a display which needs 1024 values per frame
//! could read one row. As `u16` codes it is 87 MiB, one allocation instead of
//! 44 645, and a row is a subslice rather than a decode.
//!
//! `u16` and not a packed 12-bit array on purpose: it holds a v4 code and a
//! legacy 16-bit code equally exactly, so a v2/v3 cache keeps every bit of the
//! precision it was written with rather than being requantised on load to
//! simplify the type.

use std::io::Read;
use std::path::Path;

#[cfg(test)]
static V163R2_PIECE5_LEGACY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn v163r2_piece5_legacy() -> bool {
    V163R2_PIECE5_LEGACY.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn set_v163r2_piece5_legacy(on: bool) {
    V163R2_PIECE5_LEGACY.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Span of the level axis, in dB. A stored 0 means −80 dB.
///
/// Reached only through [`V4_MAX_QUANT_ERROR_DB`] and the tests that hold the
/// quantiser to it. Kept as a named constant because the bound is a claim this
/// module makes, and a claim with no expression of it in the code is one
/// nobody can check.
#[allow(dead_code)]
pub const AXIS_DB: f32 = 80.0;

/// Bit depth v4 writes.
pub const V4_BITS: u32 = 12;

/// Largest code v4 writes: `2^12 − 1`.
pub const V4_MAX_CODE: u16 = (1 << V4_BITS) - 1;

/// Largest code the legacy formats write.
pub const LEGACY_MAX_CODE: u16 = u16::MAX;

/// Worst-case rounding error of the v4 quantiser, in dB.
///
/// Half a step. This is the raw per-cell bound and is deliberately not
/// described as anything else.
#[allow(dead_code)]
pub const V4_MAX_QUANT_ERROR_DB: f32 = AXIS_DB / (2.0 * V4_MAX_CODE as f32);

/// Most frames a cache may declare. Matches the bound v3 enforced.
pub const MAX_FRAMES: usize = 500_000;

/// Preserve the original read allocation ceiling independently of the UI's
/// maximum bar count. Wider analyses may hold fewer rows within this budget.
pub const MAX_DECODED_CELLS: usize = 512_000_000;

/// What one cache read is permitted to consume.
///
/// # Why this exists
///
/// Every dimension in a cache header is file-controlled, and checked
/// multiplication only stops the arithmetic overflowing — it does not stop a
/// 64-byte file declaring six million cells and getting six megabytes allocated
/// on the way to failing. The limits below are checked **before** any of the
/// three large allocations a read performs: the file bytes, the decompressed
/// planes, and the decoded matrix.
///
/// # The numbers, and what they cost
///
/// `max_cells` retains the original 512 M-cell ceiling, roughly a gibibyte of
/// `u16`. It is independent of `MAX_BAR_COUNT`: allowing 2048 bars must not
/// silently double a file-controlled allocation limit. At 2048 bars this
/// permits 250 000 rows, versus 500 000 at 1024 bars. It bounds the damage;
/// it is not a snug fit, and nothing here pretends otherwise.
///
/// `max_expansion` is the ratio a compressed block is trusted to expand by. It
/// is *generous*: a digitally silent track's low plane is all zeros and LZ4
/// takes it to roughly 250:1, so a tight bound would refuse real material. 1024
/// still turns "six million cells from forty bytes" — a 160 000:1 claim — into
/// a refusal before anything is allocated.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Largest file that will be read into memory at all.
    pub max_file_bytes: usize,
    /// Largest decoded matrix, in cells.
    pub max_cells: usize,
    /// Most a compressed block is trusted to expand, as a ratio.
    pub max_expansion: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: 512 << 20,
            max_cells: MAX_DECODED_CELLS,
            max_expansion: 1024,
        }
    }
}

mod v5;

// ---------------------------------------------------------------------------
// The v4 container
// ---------------------------------------------------------------------------

// v2: [magic, frames, bars, lz4(u16 LE interleaved)]
// v3: as v2, but the payload is zigzag-delta across frequency and split into a
//     high-byte plane followed by a low-byte plane.
const MAGIC_V2: u32 = 0x4D53_5032; // "MSP2"
const MAGIC_V3: u32 = 0x4D53_5033; // "MSP3"

/// v4 magic, "MSP4".
///
/// # Layout
///
/// All integers little-endian. Header is 24 bytes:
///
/// ```text
///  0  u32  magic          0x4D535034
///  4  u32  frames         1..=MAX_FRAMES
///  8  u32  bars           1..=MAX_BAR_COUNT
/// 12  u8   bits           12; any other value is unsupported, not an error to
///                         guess at
/// 13  u8   flags          0, or FLAG_RECORD
/// 14  u16  record_len     0 without a record; 1..=65535 with one
/// 16  u32  lo_len         compressed length of the low plane, in bytes
/// 20  u32  hi_len         compressed length of the high plane, in bytes
/// 24  ..   record         `record_len` bytes of ASCII, only with FLAG_RECORD
/// ..  ..   lo block       LZ4 block, no size prefix
/// ..  ..   hi block       LZ4 block, no size prefix
/// ```
///
/// The file must be exactly `24 + record_len + lo_len + hi_len` bytes.
///
/// # The settings record
///
/// A file with `FLAG_RECORD` states the exact settings it was analysed at (see
/// `spectrum::identity`). It sits in the same file as the rows, so it is
/// published by the same atomic rename: a reader can never see rows without
/// their record, or a record without its rows. Bytes 13–15 were reserved and
/// required to be zero, so a build older than the record refuses such a file
/// outright rather than reading rows it cannot vouch for. A file without the
/// flag is exactly the v4 every earlier build wrote. Neither block carries
/// its own uncompressed size: the reader knows both from `frames × bars` and
/// passes them to the decompressor, so a corrupt file cannot ask for an
/// allocation by declaring one.
///
/// # Payload
///
/// Values are quantised to `round(v.clamp(0,1) × 4095)`, then within each row
/// zigzag-delta-coded across frequency:
///
/// * `prev` **resets to 0 at the start of every row**, so a row is decodable
///   without the rows before it and a torn frame cannot poison the rest;
/// * the difference is wrapped into a signed 12-bit value before zigzagging,
///   exactly as v3 wraps into `i16`, which keeps the common small steps small
///   and still reconstructs exactly;
/// * the resulting 12-bit code splits into a low byte and a high nibble.
///
/// The low plane is one byte per cell. The high plane is 4 bits per cell,
/// LSB-first, two cells per byte, packed **continuously across rows** — rows
/// are not padded to a byte boundary. Only the final byte can carry padding,
/// when the cell count is odd; it is written as zero and ignored on read.
const MAGIC_V4: u32 = 0x4D53_5034;

/// v5 magic, "MSP5": the same 12-bit codes as v4, coded by [`v5`] (lossless,
/// about a third smaller).
///
/// The header is v4's, field for field, with two differences: bytes 16–19 are
/// the body's length, and byte 20 is 1 when the plane was coded against a
/// reference plane (bytes 21–23 zero). The record follows as in v4, then the
/// body. A build that does not know v5 refuses the magic and recomputes.
const MAGIC_V5: u32 = 0x4D53_5035;

/// Whether analyses published from now on are written as v5 (the cache
/// settings). On by default since 1.6.4: lossless, about a third smaller,
/// every file verified on write and on read. Reading v5 never depends on it.
static COMPACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_compact(on: bool) {
    COMPACT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn compact() -> bool {
    COMPACT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether these bytes begin a v5 plane.
pub fn is_compact(raw: &[u8]) -> bool {
    raw.len() >= 4 && le_u32(raw, 0) == MAGIC_V5
}

const V4_HEADER: usize = 24;

/// The coarsest step a v5 plane may declare (1 << 8 codes, 5 dB).
const MAX_SHIFT: u8 = 8;

/// Header flag: a settings record follows the header.
const FLAG_RECORD: u8 = 1;

/// Why a cache could not be read. Every variant is a reason to recompute, never
/// a reason to trust part of the file.
#[derive(Debug, PartialEq, Eq)]
pub enum CacheError {
    TooShort,
    BadMagic(u32),
    /// A dimension outside what this build will allocate for.
    BadDimensions { frames: usize, bars: usize },
    /// Bars on disk are not the bars being displayed; the cache is for another
    /// setting.
    BarsMismatch { want: usize, got: usize },
    UnsupportedBits(u8),
    /// A reserved field was not zero — a newer writer, so do not guess.
    Reserved,
    /// The declared block lengths do not add up to the file.
    LengthMismatch { declared: usize, actual: usize },
    Decompress,
    /// A block decompressed to the wrong size.
    PayloadSize { want: usize, got: usize },
    /// A declared size exceeds what one read may consume. Refused **before**
    /// the allocation it would have caused.
    TooLarge { what: &'static str, got: usize, limit: usize },
    /// An allocation this size could not be reserved.
    OutOfMemory { bytes: usize },
    /// A v5 body this build cannot take apart.
    Malformed(&'static str),
    /// A v5 plane decoded to something other than what was encoded.
    Checksum,
    /// A v5 plane coded against a reference, read without (or with another
    /// shape of) one.
    NeedsReference,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CacheError::TooShort => write!(f, "file shorter than a header"),
            CacheError::BadMagic(m) => write!(f, "unrecognised magic {m:#010x}"),
            CacheError::BadDimensions { frames, bars } => {
                write!(f, "implausible dimensions {frames}×{bars}")
            }
            CacheError::BarsMismatch { want, got } => {
                write!(f, "cache holds {got} bars, display wants {want}")
            }
            CacheError::UnsupportedBits(b) => write!(f, "unsupported depth {b}"),
            CacheError::Reserved => write!(f, "reserved field set; written by a newer version"),
            CacheError::LengthMismatch { declared, actual } => {
                write!(f, "declares {declared} bytes, file is {actual}")
            }
            CacheError::Decompress => write!(f, "decompression failed"),
            CacheError::PayloadSize { want, got } => {
                write!(f, "payload is {got} values, expected {want}")
            }
            CacheError::TooLarge { what, got, limit } => {
                write!(f, "{what} is {got}, over the {limit} this read allows")
            }
            CacheError::OutOfMemory { bytes } => {
                write!(f, "could not reserve {bytes} bytes")
            }
            CacheError::Malformed(why) => write!(f, "compact plane: {why}"),
            CacheError::Checksum => write!(f, "compact plane does not decode to what was stored"),
            CacheError::NeedsReference => write!(f, "compact plane needs the plane it was coded against"),
        }
    }
}

// ---------------------------------------------------------------------------
// Compact resident frames
// ---------------------------------------------------------------------------

/// Compact resident code storage shared by [`PreFrames`] and whole-track
/// reduction structures (`Pyramid` / `Level`).
///
/// * `Packed12`: 12-bit codes (`0..=4095`), stored as `lo` (1 B/cell) +
///   nibble-packed `hi` (0.5 B/cell) = **1.5 B/cell** (-25% vs `Vec<u16>`).
/// * `Packed8`: coarse 12-bit codes with `shift >= 4` (e.g. YouTube light
///   format with shift 6 or 7), stored shifted down in `u8` = **1.0 B/cell**
///   (-50% vs `Vec<u16>`). Every code reconstructs bit-identically as
///   `(data[i] as u16) << shift`.
/// * `Full16`: fallback for legacy 16-bit caches (`max_code == 65535`).
#[derive(Clone, PartialEq)]
pub(crate) enum CodeStorage {
    Packed12 { lo: Vec<u8>, hi: Vec<u8> },
    Packed8 { data: Vec<u8>, shift: u8 },
    Full16(Vec<u16>),
}

#[derive(Clone)]
pub(crate) struct CompactCodes {
    storage: CodeStorage,
    len: usize,
}

impl PartialEq for CompactCodes {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        match (&self.storage, &other.storage) {
            (CodeStorage::Packed12 { lo: l1, hi: h1 }, CodeStorage::Packed12 { lo: l2, hi: h2 }) => {
                l1 == l2 && h1 == h2
            }
            (CodeStorage::Packed8 { data: d1, shift: s1 }, CodeStorage::Packed8 { data: d2, shift: s2 })
                if s1 == s2 =>
            {
                d1 == d2
            }
            (CodeStorage::Full16(a), CodeStorage::Full16(b)) => a == b,
            _ => self.to_vec_u16() == other.to_vec_u16(),
        }
    }
}

impl std::fmt::Debug for CompactCodes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompactCodes(len={}, {} B)", self.len, self.payload_bytes())
    }
}

#[cfg(test)]
impl PartialEq<Vec<u16>> for CompactCodes {
    fn eq(&self, other: &Vec<u16>) -> bool {
        if self.len != other.len() {
            return false;
        }
        match &self.storage {
            CodeStorage::Full16(v) => v == other,
            _ => self.to_vec_u16() == *other,
        }
    }
}

impl Default for CompactCodes {
    fn default() -> Self {
        Self::empty()
    }
}

impl CompactCodes {
    pub(crate) fn empty() -> Self {
        Self { storage: CodeStorage::Packed12 { lo: Vec::new(), hi: Vec::new() }, len: 0 }
    }

    pub(crate) fn from_packed12(lo: Vec<u8>, hi: Vec<u8>) -> Self {
        let len = lo.len();
        debug_assert_eq!(hi.len(), len.div_ceil(2));
        Self { storage: CodeStorage::Packed12 { lo, hi }, len }
    }

    pub(crate) fn from_packed8(data: Vec<u8>, shift: u8) -> Self {
        let len = data.len();
        debug_assert!(shift >= 4 && shift <= MAX_SHIFT);
        Self { storage: CodeStorage::Packed8 { data, shift }, len }
    }

    pub(crate) fn from_full16(codes: Vec<u16>) -> Self {
        let len = codes.len();
        Self { storage: CodeStorage::Full16(codes), len }
    }

    pub(crate) fn new_zeroed_like(&self, len: usize) -> Self {
        if len == 0 {
            return Self::empty();
        }
        match &self.storage {
            CodeStorage::Packed8 { shift, .. } => {
                Self { storage: CodeStorage::Packed8 { data: vec![0u8; len], shift: *shift }, len }
            }
            CodeStorage::Packed12 { .. } => Self {
                storage: CodeStorage::Packed12 { lo: vec![0u8; len], hi: vec![0u8; len.div_ceil(2)] },
                len,
            },
            CodeStorage::Full16(_) => {
                Self { storage: CodeStorage::Full16(vec![0u16; len]), len }
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn to_vec_u16(&self) -> Vec<u16> {
        let mut out = vec![0u16; self.len];
        self.read_slice_into(0, &mut out);
        out
    }

    #[allow(dead_code)]
    pub(crate) fn new_zeroed_for(len: usize, max_code: u16, shift: u8) -> Self {
        if len == 0 {
            return Self::empty();
        }
        if max_code == V4_MAX_CODE && shift >= 4 {
            Self { storage: CodeStorage::Packed8 { data: vec![0u8; len], shift }, len }
        } else if max_code == V4_MAX_CODE {
            Self {
                storage: CodeStorage::Packed12 { lo: vec![0u8; len], hi: vec![0u8; len.div_ceil(2)] },
                len,
            }
        } else {
            Self { storage: CodeStorage::Full16(vec![0u16; len]), len }
        }
    }

    pub(crate) fn from_u16_vec(codes: Vec<u16>, max_code: u16, shift: u8) -> Self {
        let len = codes.len();
        if len == 0 {
            return Self::empty();
        }
        if max_code == V4_MAX_CODE {
            if shift >= 4 {
                let mask = (1u16 << shift) - 1;
                if codes.iter().all(|&c| c <= V4_MAX_CODE && (c & mask) == 0) {
                    let data: Vec<u8> = if len >= 65_536 {
                        use rayon::prelude::*;
                        let work = || {
                            let mut out = vec![0u8; len];
                            out.par_chunks_mut(65_536)
                                .zip(codes.par_chunks(65_536))
                                .for_each(|(dst, src)| {
                                    for (d, &c) in dst.iter_mut().zip(src) {
                                        *d = (c >> shift) as u8;
                                    }
                                });
                            out
                        };
                        match crate::spectrum::gpu_calib::pool() {
                            Some(pool) => pool.install(work),
                            None => work(),
                        }
                    } else {
                        codes.iter().map(|&c| (c >> shift) as u8).collect()
                    };
                    return Self::from_packed8(data, shift);
                }
            }
            if codes.iter().all(|&c| c <= V4_MAX_CODE) {
                let hi_len = len.div_ceil(2);
                let mut lo = vec![0u8; len];
                let mut hi = vec![0u8; hi_len];
                if len >= 65_536 {
                    use rayon::prelude::*;
                    let mut work = || {
                        let pairs = len / 2;
                        let even_len = pairs * 2;
                        lo[..even_len]
                            .par_chunks_mut(65_536)
                            .zip(hi[..pairs].par_chunks_mut(32_768))
                            .zip(codes[..even_len].par_chunks(65_536))
                            .for_each(|((lo_blk, hi_blk), src_blk)| {
                                for ((lo2, hb), src2) in lo_blk
                                    .chunks_exact_mut(2)
                                    .zip(hi_blk.iter_mut())
                                    .zip(src_blk.chunks_exact(2))
                                {
                                    lo2[0] = (src2[0] & 0xFF) as u8;
                                    lo2[1] = (src2[1] & 0xFF) as u8;
                                    *hb = (((src2[0] >> 8) as u8) & 0x0F)
                                        | ((((src2[1] >> 8) as u8) & 0x0F) << 4);
                                }
                            });
                        if len % 2 == 1 {
                            let last = codes[len - 1];
                            lo[len - 1] = (last & 0xFF) as u8;
                            hi[hi_len - 1] = ((last >> 8) as u8) & 0x0F;
                        }
                    };
                    match crate::spectrum::gpu_calib::pool() {
                        Some(pool) => pool.install(work),
                        None => work(),
                    }
                } else {
                    let pairs = len / 2;
                    for p in 0..pairs {
                        let c0 = codes[2 * p];
                        let c1 = codes[2 * p + 1];
                        lo[2 * p] = (c0 & 0xFF) as u8;
                        lo[2 * p + 1] = (c1 & 0xFF) as u8;
                        hi[p] = (((c0 >> 8) as u8) & 0x0F) | ((((c1 >> 8) as u8) & 0x0F) << 4);
                    }
                    if len % 2 == 1 {
                        let last = codes[len - 1];
                        lo[len - 1] = (last & 0xFF) as u8;
                        hi[hi_len - 1] = ((last >> 8) as u8) & 0x0F;
                    }
                }
                return Self::from_packed12(lo, hi);
            }
        }
        Self::from_full16(codes)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn payload_bytes(&self) -> usize {
        match &self.storage {
            CodeStorage::Packed12 { lo, hi } => lo.len() + hi.len(),
            CodeStorage::Packed8 { data, .. } => data.len(),
            CodeStorage::Full16(v) => v.len() * std::mem::size_of::<u16>(),
        }
    }

    #[inline]
    pub(crate) fn capacity_bytes(&self) -> usize {
        match &self.storage {
            CodeStorage::Packed12 { lo, hi } => lo.capacity() + hi.capacity(),
            CodeStorage::Packed8 { data, .. } => data.capacity(),
            CodeStorage::Full16(v) => v.capacity() * std::mem::size_of::<u16>(),
        }
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::empty();
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn get(&self, idx: usize) -> Option<u16> {
        if idx >= self.len {
            return None;
        }
        Some(match &self.storage {
            CodeStorage::Packed12 { lo, hi } => {
                let nib = if idx & 1 == 0 { hi[idx >> 1] & 0x0F } else { hi[idx >> 1] >> 4 };
                lo[idx] as u16 | ((nib as u16) << 8)
            }
            CodeStorage::Packed8 { data, shift } => (data[idx] as u16) << *shift,
            CodeStorage::Full16(v) => v[idx],
        })
    }

    #[inline]
    pub(crate) fn read_slice_into(&self, offset: usize, out: &mut [u16]) {
        let count = out.len();
        debug_assert!(offset + count <= self.len);
        match &self.storage {
            CodeStorage::Packed12 { lo, hi } => {
                let lo_s = &lo[offset..offset + count];
                if offset & 1 == 0 {
                    let pairs = count / 2;
                    let hi_s = &hi[offset >> 1..(offset >> 1) + pairs];
                    for ((dst2, lo2), &hb) in out[..pairs * 2]
                        .chunks_exact_mut(2)
                        .zip(lo_s[..pairs * 2].chunks_exact(2))
                        .zip(hi_s.iter())
                    {
                        dst2[0] = lo2[0] as u16 | (((hb & 0x0F) as u16) << 8);
                        dst2[1] = lo2[1] as u16 | (((hb >> 4) as u16) << 8);
                    }
                    if count & 1 == 1 {
                        let i = offset + count - 1;
                        let hb = hi[i >> 1];
                        out[count - 1] = lo_s[count - 1] as u16 | (((hb & 0x0F) as u16) << 8);
                    }
                } else {
                    for (j, d) in out.iter_mut().enumerate() {
                        let i = offset + j;
                        let hb = hi[i >> 1];
                        let nib = if i & 1 == 0 { hb & 0x0F } else { hb >> 4 };
                        *d = lo_s[j] as u16 | ((nib as u16) << 8);
                    }
                }
            }
            CodeStorage::Packed8 { data, shift } => {
                let sh = *shift;
                for (d, &b) in out.iter_mut().zip(&data[offset..offset + count]) {
                    *d = (b as u16) << sh;
                }
            }
            CodeStorage::Full16(v) => {
                out.copy_from_slice(&v[offset..offset + count]);
            }
        }
    }

    #[inline]
    pub(crate) fn max_slice_into(&self, offset: usize, out: &mut [u16]) {
        let count = out.len();
        debug_assert!(offset + count <= self.len);
        match &self.storage {
            CodeStorage::Packed12 { lo, hi } => {
                let lo_s = &lo[offset..offset + count];
                if offset & 1 == 0 {
                    let pairs = count / 2;
                    let hi_s = &hi[offset >> 1..(offset >> 1) + pairs];
                    for ((dst2, lo2), &hb) in out[..pairs * 2]
                        .chunks_exact_mut(2)
                        .zip(lo_s[..pairs * 2].chunks_exact(2))
                        .zip(hi_s.iter())
                    {
                        let c0 = lo2[0] as u16 | (((hb & 0x0F) as u16) << 8);
                        let c1 = lo2[1] as u16 | (((hb >> 4) as u16) << 8);
                        dst2[0] = dst2[0].max(c0);
                        dst2[1] = dst2[1].max(c1);
                    }
                    if count & 1 == 1 {
                        let i = offset + count - 1;
                        let hb = hi[i >> 1];
                        let c = lo_s[count - 1] as u16 | (((hb & 0x0F) as u16) << 8);
                        out[count - 1] = out[count - 1].max(c);
                    }
                } else {
                    for (j, d) in out.iter_mut().enumerate() {
                        let i = offset + j;
                        let hb = hi[i >> 1];
                        let nib = if i & 1 == 0 { hb & 0x0F } else { hb >> 4 };
                        let c = lo_s[j] as u16 | ((nib as u16) << 8);
                        *d = (*d).max(c);
                    }
                }
            }
            CodeStorage::Packed8 { data, shift } => {
                let sh = *shift;
                for (d, &b) in out.iter_mut().zip(&data[offset..offset + count]) {
                    *d = (*d).max((b as u16) << sh);
                }
            }
            CodeStorage::Full16(v) => {
                for (d, &c) in out.iter_mut().zip(&v[offset..offset + count]) {
                    *d = (*d).max(c);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn write_slice(&mut self, offset: usize, src: &[u16]) {
        let count = src.len();
        debug_assert!(offset + count <= self.len);
        match &mut self.storage {
            CodeStorage::Packed12 { lo, hi } => {
                let lo_s = &mut lo[offset..offset + count];
                if offset & 1 == 0 {
                    let pairs = count / 2;
                    let hi_s = &mut hi[offset >> 1..(offset >> 1) + pairs];
                    for ((lo2, hb), src2) in lo_s[..pairs * 2]
                        .chunks_exact_mut(2)
                        .zip(hi_s.iter_mut())
                        .zip(src[..pairs * 2].chunks_exact(2))
                    {
                        lo2[0] = (src2[0] & 0xFF) as u8;
                        lo2[1] = (src2[1] & 0xFF) as u8;
                        *hb = (((src2[0] >> 8) as u8) & 0x0F)
                            | ((((src2[1] >> 8) as u8) & 0x0F) << 4);
                    }
                    if count & 1 == 1 {
                        let i = offset + count - 1;
                        let c = src[count - 1];
                        lo_s[count - 1] = (c & 0xFF) as u8;
                        let hb = &mut hi[i >> 1];
                        *hb = (*hb & 0xF0) | (((c >> 8) as u8) & 0x0F);
                    }
                } else {
                    for (j, &c) in src.iter().enumerate() {
                        let i = offset + j;
                        lo_s[j] = (c & 0xFF) as u8;
                        let nib = ((c >> 8) as u8) & 0x0F;
                        let hb = &mut hi[i >> 1];
                        if i & 1 == 0 {
                            *hb = (*hb & 0xF0) | nib;
                        } else {
                            *hb = (*hb & 0x0F) | (nib << 4);
                        }
                    }
                }
            }
            CodeStorage::Packed8 { data, shift } => {
                let sh = *shift;
                for (d, &c) in data[offset..offset + count].iter_mut().zip(src.iter()) {
                    *d = (c >> sh) as u8;
                }
            }
            CodeStorage::Full16(v) => {
                v[offset..offset + count].copy_from_slice(src);
            }
        }
    }

    #[inline]
    pub(crate) fn slice_cow(&self, offset: usize, count: usize) -> std::borrow::Cow<'_, [u16]> {
        match &self.storage {
            CodeStorage::Full16(v) => std::borrow::Cow::Borrowed(&v[offset..offset + count]),
            _ => {
                let mut out = vec![0u16; count];
                self.read_slice_into(offset, &mut out);
                std::borrow::Cow::Owned(out)
            }
        }
    }

    pub(crate) fn all_divisible_by_pow2(&self, shift: u8) -> bool {
        if shift == 0 {
            return true;
        }
        let mask = (1u16 << shift) - 1;
        match &self.storage {
            CodeStorage::Packed8 { shift: my_sh, data } => {
                if *my_sh >= shift {
                    true
                } else {
                    let rem = shift - *my_sh;
                    let m = (1u8 << rem) - 1;
                    data.iter().all(|&b| (b & m) == 0)
                }
            }
            CodeStorage::Packed12 { lo, hi } => {
                if shift <= 8 {
                    let m = mask as u8;
                    lo.iter().all(|&b| (b & m) == 0)
                } else {
                    let hi_m = (mask >> 8) as u8;
                    lo.iter().all(|&b| b == 0)
                        && (0..self.len).all(|i| {
                            let hb = hi[i >> 1];
                            let nib = if i & 1 == 0 { hb & 0x0F } else { hb >> 4 };
                            (nib & hi_m) == 0
                        })
                }
            }
            CodeStorage::Full16(v) => v.iter().all(|&c| (c & mask) == 0),
        }
    }

    pub(crate) fn down_shifted(&self, shift: u8) -> std::borrow::Cow<'_, [u16]> {
        match &self.storage {
            CodeStorage::Full16(v) if shift == 0 => std::borrow::Cow::Borrowed(v.as_slice()),
            CodeStorage::Full16(v) => {
                if v.len() >= 65_536 {
                    use rayon::prelude::*;
                    let work = || {
                        let mut out = vec![0u16; v.len()];
                        out.par_chunks_mut(65_536)
                            .zip(v.par_chunks(65_536))
                            .for_each(|(dst, src)| {
                                for (d, &s) in dst.iter_mut().zip(src) {
                                    *d = s >> shift;
                                }
                            });
                        out
                    };
                    let out = match crate::spectrum::gpu_calib::pool() {
                        Some(pool) => pool.install(work),
                        None => work(),
                    };
                    std::borrow::Cow::Owned(out)
                } else {
                    std::borrow::Cow::Owned(v.iter().map(|&x| x >> shift).collect())
                }
            }
            CodeStorage::Packed8 { data, shift: my_sh } => {
                let len = self.len;
                let sh_my = *my_sh;
                let conv = |b: u8| -> u16 {
                    if sh_my >= shift {
                        (b as u16) << (sh_my - shift)
                    } else {
                        (b as u16) >> (shift - sh_my)
                    }
                };
                if len >= 65_536 {
                    use rayon::prelude::*;
                    let work = || {
                        let mut out = vec![0u16; len];
                        out.par_chunks_mut(65_536)
                            .zip(data.par_chunks(65_536))
                            .for_each(|(dst, src)| {
                                for (d, &b) in dst.iter_mut().zip(src) {
                                    *d = conv(b);
                                }
                            });
                        out
                    };
                    let out = match crate::spectrum::gpu_calib::pool() {
                        Some(pool) => pool.install(work),
                        None => work(),
                    };
                    std::borrow::Cow::Owned(out)
                } else {
                    std::borrow::Cow::Owned(data.iter().map(|&b| conv(b)).collect())
                }
            }
            CodeStorage::Packed12 { lo, hi } => {
                let len = self.len;
                if len >= 65_536 {
                    use rayon::prelude::*;
                    let work = || {
                        let mut out = vec![0u16; len];
                        let pairs = len / 2;
                        let even_len = pairs * 2;
                        out[..even_len]
                            .par_chunks_mut(65_536)
                            .zip(lo[..even_len].par_chunks(65_536))
                            .zip(hi[..pairs].par_chunks(32_768))
                            .for_each(|((dst_blk, lo_blk), hi_blk)| {
                                for ((dst2, lo2), &hb) in dst_blk
                                    .chunks_exact_mut(2)
                                    .zip(lo_blk.chunks_exact(2))
                                    .zip(hi_blk.iter())
                                {
                                    let c0 = lo2[0] as u16 | (((hb & 0x0F) as u16) << 8);
                                    let c1 = lo2[1] as u16 | (((hb >> 4) as u16) << 8);
                                    dst2[0] = c0 >> shift;
                                    dst2[1] = c1 >> shift;
                                }
                            });
                        if len & 1 == 1 {
                            let c = lo[len - 1] as u16 | (((hi[len >> 1] & 0x0F) as u16) << 8);
                            out[len - 1] = c >> shift;
                        }
                        out
                    };
                    let out = match crate::spectrum::gpu_calib::pool() {
                        Some(pool) => pool.install(work),
                        None => work(),
                    };
                    std::borrow::Cow::Owned(out)
                } else {
                    let mut out = vec![0u16; len];
                    self.read_slice_into(0, &mut out);
                    if shift > 0 {
                        for c in &mut out {
                            *c >>= shift;
                        }
                    }
                    std::borrow::Cow::Owned(out)
                }
            }
        }
    }
}

/// A whole track's analysis, held as compact quantiser codes.
#[derive(Clone, Default, PartialEq)]
pub struct PreFrames {
    storage: CompactCodes,
    bars: usize,
    frames: usize,
    /// Largest code, and therefore what returns the `0.0..=1.0` domain. 4095
    /// for v4, 65535 for a legacy cache kept at its own precision.
    max_code: u16,
    /// Codes are multiples of `1 << shift` (a coarse analysis, see
    /// [`PreFrames::coarsen`]); 0 for exact. v5 stores them divided.
    shift: u8,
    /// `1 / max_code`, stored so every consumer computes a value the same way.
    ///
    /// Not a micro-optimisation. The display multiplies by a reciprocal and a
    /// decoded row used to divide, which differ in the last bit, and two paths
    /// that disagree by one ULP make an exact comparison between "what was
    /// shown" and "what was stored" fail for a reason that has nothing to do
    /// with the cache.
    inv_max: f32,
}

/// Summarised, never dumped. A failing `assert_eq!` on a whole track would
/// otherwise print tens of millions of codes.
/// A v4 code rounded to the nearest multiple of `1 << shift` (see
/// [`PreFrames::coarsen`]), never past the top.
pub fn coarse_code(c: u16, shift: u8) -> u16 {
    let step = 1u32 << shift;
    let top = V4_MAX_CODE as u32 / step;
    (((c as u32 + step / 2) / step).min(top) * step) as u16
}

impl std::fmt::Debug for PreFrames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PreFrames {{ {} frames × {} bars, max_code {}, {} KiB }}",
            self.frames,
            self.bars,
            self.max_code,
            self.capacity_bytes() / 1024
        )
    }
}

impl PreFrames {
    /// Quantise a freshly analysed track to what v4 will store.
    ///
    /// Done here, once, rather than at write time, so the values the display
    /// shows immediately after an analysis are the same values it will show
    /// after a reload. Quantising only on the way to disk would have made a
    /// fresh result and a reloaded one differ by up to half a step.
    pub fn from_analysis(rows: &[Vec<f32>]) -> Self {
        let bars = rows.first().map(Vec::len).unwrap_or(0);
        if bars == 0 {
            return Self::default();
        }
        let frames = rows.iter().filter(|r| r.len() == bars).count();
        let cells = frames * bars;
        let mut lo = Vec::with_capacity(cells);
        let mut hi = vec![0u8; cells.div_ceil(2)];
        let mut idx = 0usize;
        for row in rows.iter().filter(|r| r.len() == bars) {
            for &v in row {
                let c = quantise(v, V4_MAX_CODE);
                lo.push((c & 0xFF) as u8);
                let nib = ((c >> 8) as u8) & 0x0F;
                if idx & 1 == 0 {
                    hi[idx >> 1] = nib;
                } else {
                    hi[idx >> 1] |= nib << 4;
                }
                idx += 1;
            }
        }
        Self {
            storage: CompactCodes::from_packed12(lo, hi),
            bars,
            frames,
            max_code: V4_MAX_CODE,
            shift: 0,
            inv_max: 1.0 / V4_MAX_CODE as f32,
        }
    }

    /// Build from v4 codes already laid out frames × bars.
    pub fn from_v4_codes(codes: Vec<u16>, frames: usize, bars: usize) -> Self {
        Self::from_codes(codes, frames, bars, V4_MAX_CODE)
    }

    /// Build from codes already at a known depth. Used by the readers.
    fn from_codes(codes: Vec<u16>, frames: usize, bars: usize, max_code: u16) -> Self {
        debug_assert_eq!(codes.len(), frames * bars);
        Self::assemble(codes, frames, bars, max_code)
    }

    fn assemble(codes: Vec<u16>, frames: usize, bars: usize, max_code: u16) -> Self {
        let storage = CompactCodes::from_u16_vec(codes, max_code, 0);
        Self { storage, bars, frames, max_code, shift: 0, inv_max: 1.0 / max_code as f32 }
    }

    /// Round every code to a multiple of `1 << shift` (error at most half a
    /// step), never above the top code. For a lossy source (YouTube), whose
    /// analysis then stores in a fraction of the bytes. Done before display, so
    /// what is shown is what is stored.
    ///
    /// When `shift >= 4`, re-packs directly into 1-byte/cell `Packed8` (-50% RAM).
    pub fn coarsen(&mut self, shift: u8) {
        if shift == 0 || self.max_code != V4_MAX_CODE || self.shift != 0 {
            return;
        }
        let cells = self.storage.len();
        if shift >= 4 {
            let mut data = vec![0u8; cells];
            if cells >= 65_536 {
                use rayon::prelude::*;
                let mut work = || {
                    let s = &self.storage;
                    data.par_chunks_mut(65_536).enumerate().for_each(|(bi, dst)| {
                        let base = bi * 65_536;
                        let mut tmp = vec![0u16; dst.len()];
                        s.read_slice_into(base, &mut tmp);
                        for (d, &c) in dst.iter_mut().zip(&tmp) {
                            *d = (coarse_code(c, shift) >> shift) as u8;
                        }
                    });
                };
                match crate::spectrum::gpu_calib::pool() {
                    Some(pool) => pool.install(work),
                    None => work(),
                }
            } else {
                let mut tmp = vec![0u16; cells];
                self.storage.read_slice_into(0, &mut tmp);
                for (d, &c) in data.iter_mut().zip(&tmp) {
                    *d = (coarse_code(c, shift) >> shift) as u8;
                }
            }
            self.storage = CompactCodes::from_packed8(data, shift);
            self.shift = shift;
            return;
        }
        match &mut self.storage.storage {
            CodeStorage::Packed12 { lo, hi } => {
                let len = lo.len();
                let pairs = len / 2;
                let even_len = pairs * 2;
                let mut work = || {
                    if len >= 65_536 {
                        use rayon::prelude::*;
                        lo[..even_len]
                            .par_chunks_mut(65_536)
                            .zip(hi[..pairs].par_chunks_mut(32_768))
                            .for_each(|(lo_blk, hi_blk)| {
                                for (lo2, hb) in lo_blk.chunks_exact_mut(2).zip(hi_blk.iter_mut()) {
                                    let c0 = coarse_code(lo2[0] as u16 | (((*hb & 0x0F) as u16) << 8), shift);
                                    let c1 = coarse_code(lo2[1] as u16 | (((*hb >> 4) as u16) << 8), shift);
                                    lo2[0] = (c0 & 0xFF) as u8;
                                    lo2[1] = (c1 & 0xFF) as u8;
                                    *hb = (((c0 >> 8) as u8) & 0x0F) | ((((c1 >> 8) as u8) & 0x0F) << 4);
                                }
                            });
                    } else {
                        for (lo2, hb) in lo[..even_len].chunks_exact_mut(2).zip(hi[..pairs].iter_mut()) {
                            let c0 = coarse_code(lo2[0] as u16 | (((*hb & 0x0F) as u16) << 8), shift);
                            let c1 = coarse_code(lo2[1] as u16 | (((*hb >> 4) as u16) << 8), shift);
                            lo2[0] = (c0 & 0xFF) as u8;
                            lo2[1] = (c1 & 0xFF) as u8;
                            *hb = (((c0 >> 8) as u8) & 0x0F) | ((((c1 >> 8) as u8) & 0x0F) << 4);
                        }
                    }
                    if len & 1 == 1 {
                        let c = coarse_code(lo[len - 1] as u16 | (((hi[len >> 1] & 0x0F) as u16) << 8), shift);
                        lo[len - 1] = (c & 0xFF) as u8;
                        hi[len >> 1] = ((c >> 8) as u8) & 0x0F;
                    }
                };
                if len >= 65_536 {
                    match crate::spectrum::gpu_calib::pool() {
                        Some(pool) => pool.install(work),
                        None => work(),
                    }
                } else {
                    work();
                }
            }
            CodeStorage::Full16(v) => {
                for c in v {
                    *c = coarse_code(*c, shift);
                }
            }
            CodeStorage::Packed8 { .. } => {}
        }
        self.shift = shift;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn clear(&mut self) {
        self.storage.clear();
        self.frames = 0;
        self.bars = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.frames == 0 || self.bars == 0
    }

    /// Number of frames.
    pub fn len(&self) -> usize {
        self.frames
    }

    pub fn bars(&self) -> usize {
        self.bars
    }

    #[inline]
    pub(crate) fn new_compact_like(&self, len: usize) -> CompactCodes {
        self.storage.new_zeroed_like(len)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn shift(&self) -> u8 {
        self.shift
    }

    /// Largest code in this cache's own depth.
    #[allow(dead_code)]
    pub fn max_code(&self) -> u16 {
        self.max_code
    }

    /// One row of codes. `None` past the end.
    ///
    /// O(1) random access: borrows directly for 16-bit caches or unpacks one
    /// single row on the fly from `Packed12` / `Packed8`. Hot loops should use
    /// [`PreFrames::read_row_into`] or [`PreFrames::max_row_into`] for zero allocation.
    #[inline]
    pub fn row(&self, frame: usize) -> Option<std::borrow::Cow<'_, [u16]>> {
        if frame >= self.frames {
            return None;
        }
        let base = frame * self.bars;
        Some(self.storage.slice_cow(base, self.bars))
    }

    /// Unpack `frame`'s first `out.len().min(self.bars)` codes into `out` with
    /// zero heap allocation. Returns `false` if `frame >= self.frames`.
    #[inline]
    pub fn read_row_into(&self, frame: usize, out: &mut [u16]) -> bool {
        if frame >= self.frames {
            return false;
        }
        let n = out.len().min(self.bars);
        let base = frame * self.bars;
        self.storage.read_slice_into(base, &mut out[..n]);
        true
    }

    /// Fold `frame`'s first `out.len().min(self.bars)` codes into `out` via
    /// element-wise maximum, with zero heap allocation.
    #[inline]
    pub fn max_row_into(&self, frame: usize, out: &mut [u16]) -> bool {
        if frame >= self.frames {
            return false;
        }
        let n = out.len().min(self.bars);
        let base = frame * self.bars;
        self.storage.max_slice_into(base, &mut out[..n]);
        true
    }

    /// Unpack bars `g_lo..g_hi` of `frame` into `out` (zero heap allocation).
    #[inline]
    pub fn read_row_range_into(&self, frame: usize, g_lo: usize, g_hi: usize, out: &mut [u16]) -> bool {
        if frame >= self.frames || g_hi > self.bars || g_lo > g_hi {
            return false;
        }
        let n = g_hi - g_lo;
        debug_assert_eq!(out.len(), n);
        self.storage.read_slice_into(frame * self.bars + g_lo, out);
        true
    }

    /// Fold bars `g_lo..g_hi` of `frame` into `out` via element-wise max (zero allocation).
    #[inline]
    pub fn max_row_range_into(&self, frame: usize, g_lo: usize, g_hi: usize, out: &mut [u16]) -> bool {
        if frame >= self.frames || g_hi > self.bars || g_lo > g_hi {
            return false;
        }
        let n = g_hi - g_lo;
        debug_assert_eq!(out.len(), n);
        self.storage.max_slice_into(frame * self.bars + g_lo, out);
        true
    }

    /// Single cell lookup in O(1) with zero allocation.
    #[inline]
    #[allow(dead_code)]
    pub fn get_cell(&self, frame: usize, bar: usize) -> Option<u16> {
        if frame >= self.frames || bar >= self.bars {
            return None;
        }
        self.storage.get(frame * self.bars + bar)
    }

    /// The `0.0..=1.0` value a code stands for, at this cache's depth.
    #[inline]
    pub fn value(&self, code: u16) -> f32 {
        code as f32 * self.inv_max
    }

    /// The reciprocal the values are built from, for a caller converting a whole
    /// row inline. Using anything else here reintroduces the ULP split.
    #[inline]
    pub fn inv_max(&self) -> f32 {
        self.inv_max
    }

    #[allow(dead_code)]
    pub fn row_vec(&self, frame: usize) -> Vec<f32> {
        self.row(frame)
            .map(|r| r.iter().map(|&c| self.value(c)).collect())
            .unwrap_or_default()
    }

    /// Largest value each bar reaches across the whole track.
    pub fn peak_per_bar(&self) -> Vec<f32> {
        let mut peak = vec![0u16; self.bars];
        for f in 0..self.frames {
            self.max_row_into(f, &mut peak);
        }
        peak.into_iter().map(|c| self.value(c)).collect()
    }

    /// Bytes of payload — what the codes actually occupy in compact storage.
    #[allow(dead_code)]
    pub fn payload_bytes(&self) -> usize {
        self.storage.payload_bytes()
    }

    /// Bytes of backing allocation — what the process is actually holding.
    pub fn capacity_bytes(&self) -> usize {
        self.storage.capacity_bytes()
    }

    // ── encoding ────────────────────────────────────────────────────────────

    /// Serialise as v4. Only meaningful for 12-bit data.
    ///
    /// # What this deliberately does not keep
    ///
    /// The straightforward encoder holds four things at once: a low-byte plane
    /// (1 B/cell), an **unpacked** high-nibble plane (1 B/cell), the packed
    /// nibbles (0.5), and two compressed blocks that are then copied into the
    /// file. Two of those are avoidable and neither costs anything to avoid.
    ///
    /// * Nibbles pair by cell index across the whole plane, so they can be
    ///   packed *during* the scan that produces them. The unpacked plane never
    ///   needs to exist.
    /// * `compress_into` writes into a buffer the caller owns, so each block can
    ///   be compressed straight into the file rather than into a `Vec` that is
    ///   then copied in and dropped.
    ///
    /// `lz4_flex::compress` and `compress_into` both call
    /// `compress_into_sink_with_dict::<false>` with an empty dictionary and
    /// differ only in the sink they write through, so identical bytes are
    /// expected by construction. **Expected is not established**:
    /// `the_v4_encoder_is_byte_identical_to_the_staged_form` holds this to the
    /// previous encoder's exact output, and that test is what decides.
    pub fn to_v4(&self) -> Vec<u8> {
        self.to_v4_with(&[])
    }

    /// v5 with a settings record (empty for none), coded against `reference`
    /// if given: the same rows, in about two thirds of v4's bytes.
    ///
    /// `None` when these rows cannot be written as v5 (not 12-bit codes, no
    /// rows, a reference of another shape) or when the bytes just written do
    /// not decode back to these rows. The caller then writes v4: a compact
    /// file is only ever published after it has been read back whole.
    /// Codes shifted down to their stored step (`codes >> shift`), borrowed
    /// directly when `shift == 0` and computed in parallel on the analysis
    /// pool when large and shifted.
    pub(crate) fn down_shifted(&self) -> std::borrow::Cow<'_, [u16]> {
        self.storage.down_shifted(self.shift)
    }

    pub fn to_v5_with(&self, record: &[u8], reference: Option<&PreFrames>) -> Option<Vec<u8>> {
        let refd = reference.map(|r| r.down_shifted());
        let ref_pair = reference.zip(refd.as_deref());
        self.to_v5_with_ref_down(record, ref_pair)
    }

    pub(crate) fn to_v5_with_ref_down(&self, record: &[u8], reference: Option<(&PreFrames, &[u16])>) -> Option<Vec<u8>> {
        assert!(record.len() <= u16::MAX as usize, "a settings record is at most 64 KiB");
        let same_shape = |(r, _): (&PreFrames, &[u16])| r.frames == self.frames && r.bars == self.bars && r.max_code == V4_MAX_CODE;
        if self.max_code != V4_MAX_CODE || self.frames == 0 || self.bars == 0 || !reference.is_none_or(same_shape) {
            return None;
        }
        let ref_shift = reference.map_or(0, |(r, _)| r.shift);
        let refc = reference.map(|(_, c)| c);
        let mine = self.down_shifted();
        let body = v5::encode(&mine, self.frames, self.bars, refc);
        if body.len() > u32::MAX as usize || !v5::verify(&body, &mine, self.frames, self.bars, refc) {
            crate::mlog!("[cache] a compact plane did not read back; writing the plain form instead");
            return None;
        }
        let mut out = Vec::with_capacity(V4_HEADER + record.len() + body.len());
        out.extend_from_slice(&MAGIC_V5.to_le_bytes());
        out.extend_from_slice(&(self.frames as u32).to_le_bytes());
        out.extend_from_slice(&(self.bars as u32).to_le_bytes());
        out.push(V4_BITS as u8);
        out.push(if record.is_empty() { 0 } else { FLAG_RECORD });
        out.extend_from_slice(&(record.len() as u16).to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&[reference.is_some() as u8, self.shift, if reference.is_some() { ref_shift } else { 0 }, 0]);
        out.extend_from_slice(record);
        out.extend_from_slice(&body);
        Some(out)
    }

    /// The bytes to publish for these rows: v4, or with the compact setting
    /// on, v5 where the rows take it and it is the smaller of the two.
    pub fn to_bytes_with(&self, record: &[u8], reference: Option<&PreFrames>) -> Vec<u8> {
        self.to_bytes_as(record, reference, compact())
    }

    /// [`PreFrames::to_bytes_with`] with the setting stated. A small plane can
    /// be larger compact than plain (the compact form carries its tables), so
    /// the smaller is kept.
    pub fn to_bytes_as(&self, record: &[u8], reference: Option<&PreFrames>, compact: bool) -> Vec<u8> {
        let refd = reference.map(|r| r.down_shifted());
        self.to_bytes_as_with_ref_down(record, reference.zip(refd.as_deref()), compact)
    }

    pub(crate) fn to_bytes_as_with_ref_down(
        &self,
        record: &[u8],
        reference: Option<(&PreFrames, &[u16])>,
        compact: bool,
    ) -> Vec<u8> {
        if (compact || self.shift > 0)
            && let Some(small) = self.to_v5_with_ref_down(record, reference)
        {
            // Coarse planes (`shift > 0`) always take v5. Full-depth planes of
            // real audio are far larger than v5's ~42 KB + 34 B/bar fixed table
            // overhead and ~35% smaller than v4, so skip encoding a throwaway
            // v4 plane unless the plane is small or unusually sparse.
            let cells = self.frames.saturating_mul(self.bars);
            let v5_tables = 8usize.saturating_add(self.bars.saturating_mul(34)).saturating_add(41_600);
            if self.shift > 0 || (cells >= 262_144 && small.len() > v5_tables.saturating_mul(4)) {
                return small;
            }
            let plain = self.to_v4_with(record);
            return if small.len() < plain.len() { small } else { plain };
        }
        self.to_v4_with(record)
    }

    #[cfg(test)]
    pub(crate) fn r2_profile_encode_parts(&self, record: &[u8], reference: Option<&PreFrames>) -> (f64, f64, f64, f64, usize, usize) {
        let t0 = std::time::Instant::now();
        let plain = self.to_v4_with(record);
        let v4_ms = t0.elapsed().as_secs_f64() * 1e3;
        let v4_len = plain.len();
        drop(plain);

        let t1 = std::time::Instant::now();
        let refd = reference.map(|r| r.down_shifted());
        let refc = refd.as_deref();
        let mine = self.down_shifted();
        let down_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = std::time::Instant::now();
        let body = v5::encode(&mine, self.frames, self.bars, refc);
        let v5_enc_ms = t2.elapsed().as_secs_f64() * 1e3;
        let v5_len = body.len();

        let t3 = std::time::Instant::now();
        assert!(v5::verify(&body, &mine, self.frames, self.bars, refc), "v5 verify failed");
        let v5_dec_ms = t3.elapsed().as_secs_f64() * 1e3;
        (v4_ms, down_ms, v5_enc_ms, v5_dec_ms, v4_len, v5_len)
    }

    #[cfg(test)]
    pub(crate) fn r2_codes_sha256_hex(&self) -> String {
        let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
        let mut row = vec![0u16; self.bars];
        let mut buf = vec![0u8; self.bars * 2];
        for f in 0..self.frames {
            self.read_row_into(f, &mut row);
            for (i, &c) in row.iter().enumerate() {
                let le = c.to_le_bytes();
                buf[2 * i] = le[0];
                buf[2 * i + 1] = le[1];
            }
            ctx.update(&buf);
        }
        ctx.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// v4 with a settings record in the header; an empty record writes the
    /// plain v4 `to_v4` does, byte for byte.
    pub fn to_v4_with(&self, record: &[u8]) -> Vec<u8> {
        use rayon::prelude::*;
        assert!(record.len() <= u16::MAX as usize, "a settings record is at most 64 KiB");
        let cells = self.frames * self.bars;
        let packed_len = cells.div_ceil(2);
        #[cfg(test)]
        let legacy = v163r2_piece5_legacy();
        #[cfg(not(test))]
        let legacy = false;
        let use_par = !legacy && cells >= 65_536;

        let mut lo: Vec<u8> = vec![0u8; cells];
        let mut hi: Vec<u8> = vec![0u8; packed_len];
        if self.bars > 0 && self.bars % 2 == 0 {
            let bars = self.bars;
            let encode_row = |row: &[u16], lo_row: &mut [u8], hi_row: &mut [u8]| {
                let mut prev = 0i32;
                for ((c, lo_pair), hi_byte) in row
                    .chunks_exact(2)
                    .zip(lo_row.chunks_exact_mut(2))
                    .zip(hi_row.iter_mut())
                {
                    let q0 = c[0].min(V4_MAX_CODE) as i32;
                    let d0 = wrap_signed(q0 - prev, V4_BITS);
                    let z0 = (((d0 << 1) ^ (d0 >> 31)) as u32) & (V4_MAX_CODE as u32);
                    let q1 = c[1].min(V4_MAX_CODE) as i32;
                    let d1 = wrap_signed(q1 - q0, V4_BITS);
                    prev = q1;
                    let z1 = (((d1 << 1) ^ (d1 >> 31)) as u32) & (V4_MAX_CODE as u32);
                    lo_pair[0] = (z0 & 0xFF) as u8;
                    lo_pair[1] = (z1 & 0xFF) as u8;
                    *hi_byte = (((z0 >> 8) as u8) & 0x0F) | ((((z1 >> 8) as u8) & 0x0F) << 4);
                }
            };
            if use_par {
                let blk_cells = bars * 64;
                let blk_hi = (bars / 2) * 64;
                lo.par_chunks_mut(blk_cells)
                    .zip(hi.par_chunks_mut(blk_hi))
                    .enumerate()
                    .for_each(|(bi, (lo_blk, hi_blk))| {
                        let f0 = bi * 64;
                        let mut scratch = vec![0u16; bars];
                        for (ri, (lo_row, hi_row)) in lo_blk
                            .chunks_exact_mut(bars)
                            .zip(hi_blk.chunks_exact_mut(bars / 2))
                            .enumerate()
                        {
                            self.read_row_into(f0 + ri, &mut scratch);
                            encode_row(&scratch, lo_row, hi_row);
                        }
                    });
            } else {
                let mut scratch = vec![0u16; bars];
                for (f, (lo_row, hi_row)) in lo
                    .chunks_exact_mut(bars)
                    .zip(hi.chunks_exact_mut(bars / 2))
                    .enumerate()
                {
                    self.read_row_into(f, &mut scratch);
                    encode_row(&scratch, lo_row, hi_row);
                }
            }
        } else {
            let mut idx = 0usize;
            let mut pending = 0u8;
            let mut scratch = vec![0u16; self.bars];
            for f in 0..self.frames {
                self.read_row_into(f, &mut scratch);
                let mut prev = 0i32;
                for &q in &scratch {
                    let q = q.min(V4_MAX_CODE) as i32;
                    let d = wrap_signed(q - prev, V4_BITS);
                    prev = q;
                    let z = (((d << 1) ^ (d >> 31)) as u32) & (V4_MAX_CODE as u32);
                    lo[idx] = (z & 0xFF) as u8;
                    let nib = ((z >> 8) as u8) & 0x0F;
                    if idx % 2 == 0 {
                        pending = nib;
                    } else {
                        hi[idx >> 1] = pending | (nib << 4);
                    }
                    idx += 1;
                }
            }
            if cells % 2 == 1 {
                hi[cells >> 1] = pending;
            }
        }
        debug_assert_eq!(hi.len(), packed_len, "the packed nibble plane is the wrong size");

        let start = V4_HEADER + record.len();
        let (mut out, lo_len, hi_len) = if use_par {
            let max_lo = lz4_flex::block::get_maximum_output_size(lo.len());
            let max_hi = lz4_flex::block::get_maximum_output_size(hi.len());
            let mut out: Vec<u8> = vec![0u8; start + max_lo + max_hi];
            out[V4_HEADER..start].copy_from_slice(record);
            let (lo_len, hi_len) = {
                let (lo_dst, hi_dst) = out[start..].split_at_mut(max_lo);
                rayon::join(
                    || lz4_flex::compress_into(&lo, lo_dst).expect("the slice is get_maximum_output_size"),
                    || lz4_flex::compress_into(&hi, hi_dst).expect("the slice is get_maximum_output_size"),
                )
            };
            drop(lo);
            drop(hi);
            if lo_len < max_lo {
                out.copy_within(start + max_lo..start + max_lo + hi_len, start + lo_len);
            }
            out.truncate(start + lo_len + hi_len);
            (out, lo_len, hi_len)
        } else {
            let mut out: Vec<u8> = Vec::with_capacity(
                start + lz4_flex::block::get_maximum_output_size(lo.len()),
            );
            out.resize(V4_HEADER, 0);
            out.extend_from_slice(record);

            let at = out.len();
            out.resize(at + lz4_flex::block::get_maximum_output_size(lo.len()), 0);
            let lo_len = lz4_flex::compress_into(&lo, &mut out[at..])
                .expect("the slice is get_maximum_output_size");
            drop(lo);
            out.truncate(at + lo_len);

            let at = out.len();
            out.resize(at + lz4_flex::block::get_maximum_output_size(hi.len()), 0);
            let hi_len = lz4_flex::compress_into(&hi, &mut out[at..])
                .expect("the slice is get_maximum_output_size");
            drop(hi);
            out.truncate(at + hi_len);
            (out, lo_len, hi_len)
        };

        let h = &mut out[..V4_HEADER];
        h[0..4].copy_from_slice(&MAGIC_V4.to_le_bytes());
        h[4..8].copy_from_slice(&(self.frames as u32).to_le_bytes());
        h[8..12].copy_from_slice(&(self.bars as u32).to_le_bytes());
        h[12] = V4_BITS as u8;
        h[13] = if record.is_empty() { 0 } else { FLAG_RECORD };
        h[14..16].copy_from_slice(&(record.len() as u16).to_le_bytes());
        h[16..20].copy_from_slice(&(lo_len as u32).to_le_bytes());
        h[20..24].copy_from_slice(&(hi_len as u32).to_le_bytes());

        // The buffer was sized for the worst case LZ4 could have produced; the
        // caller keeps this, and the sidecar keeps two of them, so give the
        // slack back. The copy this costs is smaller than the peak above.
        out.shrink_to_fit();
        out
    }
}

// ---------------------------------------------------------------------------
// Quantisation
// ---------------------------------------------------------------------------

/// A level in `0.0..=1.0` as a code.
///
/// Only NaN is special-cased, to zero: it carries no level and `clamp` would
/// propagate it. The infinities clamp like any other out-of-range value, so
/// `+inf` becomes full scale rather than silence — treating "louder than
/// anything" as "nothing at all" is the larger lie of the two, and the dB
/// conversion upstream already clamps, so neither should ever arrive here.
#[inline]
pub fn quantise(v: f32, max_code: u16) -> u16 {
    if v.is_nan() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * max_code as f32).round() as u16
}

/// Wrap a difference into a signed `bits`-wide value.
#[inline]
fn wrap_signed(d: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (d << shift) >> shift
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Decode any supported cache under the default [`Limits`].
///
/// Production reaches the decoder through [`read`], which checks the file's
/// size from its metadata first; this entry point takes bytes that are already
/// in hand and is used by the tests.
#[allow(dead_code)]
pub fn decode(raw: &[u8], want_bars: usize, max_bars: usize) -> Result<PreFrames, CacheError> {
    decode_with(raw, want_bars, max_bars, Limits::default())
}

/// Decode under explicit limits.
///
/// `want_bars` is the display's bar count; a cache for a different one is
/// refused rather than stretched. Every limit is checked before the allocation
/// it governs, which is what lets a test observe a refusal by passing a tiny
/// limit instead of by allocating a gigabyte.
pub fn decode_with(
    raw: &[u8],
    want_bars: usize,
    max_bars: usize,
    limits: Limits,
) -> Result<PreFrames, CacheError> {
    decode_with_reference(raw, want_bars, max_bars, limits, None)
}

/// [`decode_with`], for a plane that may have been coded against `reference`
/// (Left and Right against Mix). A plane coded without one ignores it.
pub fn decode_with_reference(
    raw: &[u8],
    want_bars: usize,
    max_bars: usize,
    limits: Limits,
    reference: Option<&PreFrames>,
) -> Result<PreFrames, CacheError> {
    if raw.len() > limits.max_file_bytes {
        return Err(CacheError::TooLarge {
            what: "file",
            got: raw.len(),
            limit: limits.max_file_bytes,
        });
    }
    if raw.len() < 12 {
        return Err(CacheError::TooShort);
    }
    let magic = le_u32(raw, 0);
    let frames = le_u32(raw, 4) as usize;
    let bars = le_u32(raw, 8) as usize;

    if frames == 0 || frames > MAX_FRAMES || bars == 0 || bars > max_bars {
        return Err(CacheError::BadDimensions { frames, bars });
    }
    if bars != want_bars {
        return Err(CacheError::BarsMismatch { want: want_bars, got: bars });
    }
    // Checked, because `frames × bars` is attacker-influenced and both bounds
    // above can permit more cells than the independent allocation ceiling.
    let cells = frames
        .checked_mul(bars)
        .ok_or(CacheError::BadDimensions { frames, bars })?;
    // Before anything is allocated for it.
    if cells > limits.max_cells {
        return Err(CacheError::TooLarge {
            what: "decoded cells",
            got: cells,
            limit: limits.max_cells,
        });
    }

    match magic {
        MAGIC_V4 => decode_v4(raw, frames, bars, cells, limits),
        MAGIC_V5 => decode_v5(raw, frames, bars, cells, limits, reference),
        MAGIC_V2 | MAGIC_V3 => {
            decode_legacy(raw, frames, bars, cells, magic == MAGIC_V3, limits)
        }
        other => Err(CacheError::BadMagic(other)),
    }
}

/// Refuse a decompression whose claimed output is out of all proportion to the
/// bytes present to produce it.
fn check_expansion(
    what: &'static str,
    compressed: usize,
    want: usize,
    limits: Limits,
) -> Result<(), CacheError> {
    let ceiling = compressed.saturating_mul(limits.max_expansion).max(1024);
    if want > ceiling {
        return Err(CacheError::TooLarge { what, got: want, limit: ceiling });
    }
    Ok(())
}

/// A `Vec<u16>` of exactly `n`, or an error rather than an abort.
fn reserve_codes(n: usize) -> Result<Vec<u16>, CacheError> {
    let mut v: Vec<u16> = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| CacheError::OutOfMemory { bytes: n * 2 })?;
    Ok(v)
}

fn decode_v4(
    raw: &[u8],
    frames: usize,
    bars: usize,
    cells: usize,
    limits: Limits,
) -> Result<PreFrames, CacheError> {
    if raw.len() < V4_HEADER {
        return Err(CacheError::TooShort);
    }
    let bits = raw[12];
    if bits as u32 != V4_BITS {
        return Err(CacheError::UnsupportedBits(bits));
    }
    let rec = record_len(raw)?;
    let start = V4_HEADER + rec;
    let lo_len = le_u32(raw, 16) as usize;
    let hi_len = le_u32(raw, 20) as usize;
    let declared = start
        .checked_add(lo_len)
        .and_then(|n| n.checked_add(hi_len))
        .ok_or(CacheError::LengthMismatch { declared: usize::MAX, actual: raw.len() })?;
    if declared != raw.len() {
        return Err(CacheError::LengthMismatch { declared, actual: raw.len() });
    }

    // Both output sizes come from the dimensions, never from the file, and both
    // are checked against the bytes actually present before the decompressor is
    // asked for the allocation.
    let hi_packed = cells.div_ceil(2);
    check_expansion("low plane", lo_len, cells, limits)?;
    check_expansion("high plane", hi_len, hi_packed, limits)?;
    #[cfg(test)]
    let legacy = v163r2_piece5_legacy();
    #[cfg(not(test))]
    let legacy = false;
    let use_par = !legacy && cells >= 65_536;
    let (mut lo, mut hi_bytes) = if use_par {
        let (lo_r, hi_r) = rayon::join(
            || lz4_flex::decompress(&raw[start..start + lo_len], cells),
            || lz4_flex::decompress(&raw[start + lo_len..], hi_packed),
        );
        (
            lo_r.map_err(|_| CacheError::Decompress)?,
            hi_r.map_err(|_| CacheError::Decompress)?,
        )
    } else {
        let lo = lz4_flex::decompress(&raw[start..start + lo_len], cells)
            .map_err(|_| CacheError::Decompress)?;
        let hi_bytes = lz4_flex::decompress(&raw[start + lo_len..], hi_packed)
            .map_err(|_| CacheError::Decompress)?;
        (lo, hi_bytes)
    };
    if lo.len() != cells {
        return Err(CacheError::PayloadSize { want: cells, got: lo.len() });
    }
    if hi_bytes.len() != hi_packed {
        return Err(CacheError::PayloadSize { want: hi_packed, got: hi_bytes.len() });
    }

    // Decode delta+zigzag IN-PLACE straight into the decompressed `lo` + `hi_bytes`
    // buffers so we never allocate a transient 2 B/cell `Vec<u16>` at load time.
    if bars > 0 && bars % 2 == 0 {
        let decode_row_inplace = |lo_row: &mut [u8], hi_row: &mut [u8]| {
            let mut prev = 0i32;
            for (lo_pair, hi_byte) in lo_row.chunks_exact_mut(2).zip(hi_row.iter_mut()) {
                let packed = *hi_byte;
                let z0 = (lo_pair[0] as u32) | (((packed & 0x0F) as u32) << 8);
                let d0 = ((z0 >> 1) as i32) ^ -((z0 & 1) as i32);
                let p0 = (prev + d0) & V4_MAX_CODE as i32;
                let z1 = (lo_pair[1] as u32) | (((packed >> 4) as u32) << 8);
                let d1 = ((z1 >> 1) as i32) ^ -((z1 & 1) as i32);
                prev = (p0 + d1) & V4_MAX_CODE as i32;
                lo_pair[0] = (p0 & 0xFF) as u8;
                lo_pair[1] = (prev & 0xFF) as u8;
                *hi_byte = (((p0 >> 8) as u8) & 0x0F) | ((((prev >> 8) as u8) & 0x0F) << 4);
            }
        };
        if use_par {
            use rayon::prelude::*;
            let blk_cells = bars * 64;
            let blk_hi = (bars / 2) * 64;
            lo.par_chunks_mut(blk_cells)
                .zip(hi_bytes.par_chunks_mut(blk_hi))
                .for_each(|(lo_blk, hi_blk)| {
                    for (lo_row, hi_row) in lo_blk
                        .chunks_exact_mut(bars)
                        .zip(hi_blk.chunks_exact_mut(bars / 2))
                    {
                        decode_row_inplace(lo_row, hi_row);
                    }
                });
        } else {
            for (lo_row, hi_row) in lo
                .chunks_exact_mut(bars)
                .zip(hi_bytes.chunks_exact_mut(bars / 2))
            {
                decode_row_inplace(lo_row, hi_row);
            }
        }
    } else {
        for r in 0..frames {
            let base = r * bars;
            let mut prev = 0i32;
            for i in base..base + bars {
                let packed = hi_bytes[i >> 1];
                let nib = if i % 2 == 0 { packed & 0x0F } else { packed >> 4 };
                let z = (lo[i] as u32) | ((nib as u32) << 8);
                let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
                prev = (prev + d) & V4_MAX_CODE as i32;
                lo[i] = (prev & 0xFF) as u8;
                let out_nib = ((prev >> 8) as u8) & 0x0F;
                if i % 2 == 0 {
                    hi_bytes[i >> 1] = (packed & 0xF0) | out_nib;
                } else {
                    hi_bytes[i >> 1] = (packed & 0x0F) | (out_nib << 4);
                }
            }
        }
    }
    Ok(PreFrames {
        storage: CompactCodes::from_packed12(lo, hi_bytes),
        bars,
        frames,
        max_code: V4_MAX_CODE,
        shift: 0,
        inv_max: 1.0 / V4_MAX_CODE as f32,
    })
}

fn decode_v5(
    raw: &[u8],
    frames: usize,
    bars: usize,
    cells: usize,
    limits: Limits,
    reference: Option<&PreFrames>,
) -> Result<PreFrames, CacheError> {
    if raw.len() < V4_HEADER {
        return Err(CacheError::TooShort);
    }
    let bits = raw[12];
    if bits as u32 != V4_BITS {
        return Err(CacheError::UnsupportedBits(bits));
    }
    let rec = record_len(raw)?;
    let start = V4_HEADER + rec;
    let body_len = le_u32(raw, 16) as usize;
    let declared = start.checked_add(body_len).ok_or(CacheError::LengthMismatch { declared: usize::MAX, actual: raw.len() })?;
    if declared != raw.len() {
        return Err(CacheError::LengthMismatch { declared, actual: raw.len() });
    }
    // Byte 21: this plane's coarse shift; byte 22: its reference's.
    let (needs_reference, shift, ref_shift) = match raw[20..24] {
        [0, s, 0, 0] if s <= MAX_SHIFT => (false, s, 0),
        [1, s, r, 0] if s <= MAX_SHIFT && r <= MAX_SHIFT => (true, s, r),
        _ => return Err(CacheError::Reserved),
    };
    // The plane's size comes from the dimensions, and is weighed against the
    // bytes present before anything is allocated for it.
    check_expansion("compact plane", body_len, cells, limits)?;
    let ref_cow = match (needs_reference, reference) {
        (false, _) => None,
        (true, Some(r))
            if r.frames == frames
                && r.bars == bars
                && r.max_code == V4_MAX_CODE
                && (r.shift == ref_shift || r.storage.all_divisible_by_pow2(ref_shift)) =>
        {
            Some(r.storage.down_shifted(ref_shift))
        }
        (true, _) => return Err(CacheError::NeedsReference),
    };
    let mut codes = v5::decode(&raw[start..], frames, bars, ref_cow.as_deref()).map_err(|e| match e {
        v5::Refused::Malformed(why) => CacheError::Malformed(why),
        v5::Refused::Checksum => CacheError::Checksum,
    })?;
    drop(ref_cow);
    if shift > 0 {
        if codes.iter().any(|&q| (q as u32) << shift > V4_MAX_CODE as u32) {
            return Err(CacheError::Malformed("a coarse code past the top"));
        }
        if shift >= 4 {
            let data: Vec<u8> = codes.into_iter().map(|q| q as u8).collect();
            return Ok(PreFrames {
                storage: CompactCodes::from_packed8(data, shift),
                bars,
                frames,
                max_code: V4_MAX_CODE,
                shift,
                inv_max: 1.0 / V4_MAX_CODE as f32,
            });
        }
        codes.iter_mut().for_each(|q| *q <<= shift);
    }
    let storage = CompactCodes::from_u16_vec(codes, V4_MAX_CODE, shift);
    Ok(PreFrames {
        storage,
        bars,
        frames,
        max_code: V4_MAX_CODE,
        shift,
        inv_max: 1.0 / V4_MAX_CODE as f32,
    })
}

/// The length of the settings record a v4 header declares; 0 for none.
///
/// Bytes 13–15 were reserved. Anything but "no flag, no length" or "the record
/// flag, a non-zero length" is a writer this build does not know.
fn record_len(raw: &[u8]) -> Result<usize, CacheError> {
    let len = u16::from_le_bytes([raw[14], raw[15]]) as usize;
    match raw[13] {
        0 if len == 0 => Ok(0),
        FLAG_RECORD if len > 0 => Ok(len),
        _ => Err(CacheError::Reserved),
    }
}

/// The settings record of a decoded-or-not v4 file, if it has one.
///
/// `None` for every other case — v2, v3, v4 without a record, a record that is
/// not ASCII, or a file too short to hold what it declares. None of those is an
/// error to the caller: each means "states no exact settings".
pub fn record_of(raw: &[u8]) -> Option<&str> {
    if raw.len() < V4_HEADER || !matches!(le_u32(raw, 0), MAGIC_V4 | MAGIC_V5) {
        return None;
    }
    let len = record_len(raw).ok().filter(|&n| n > 0)?;
    let rec = raw.get(V4_HEADER..V4_HEADER + len)?;
    rec.is_ascii().then(|| std::str::from_utf8(rec).ok()).flatten()
}

/// Read only a cache's header and settings record — at most 64 KiB, never the
/// rows. For telling analyses apart without decoding any of them.
pub fn read_record(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; V4_HEADER];
    f.read_exact(&mut head).ok()?;
    if !matches!(le_u32(&head, 0), MAGIC_V4 | MAGIC_V5) {
        return None;
    }
    let len = record_len(&head).ok().filter(|&n| n > 0)?;
    let mut raw = head.to_vec();
    raw.resize(V4_HEADER + len, 0);
    f.read_exact(&mut raw[V4_HEADER..]).ok()?;
    record_of(&raw).map(str::to_owned)
}

/// Read and decode a cache, and return the settings record it carries.
pub fn read_with_record(
    path: &Path,
    want_bars: usize,
    max_bars: usize,
) -> Result<(PreFrames, Option<String>), CacheError> {
    let limits = Limits::default();
    let raw = read_bounded(path, limits)?;
    let frames = decode_with(&raw, want_bars, max_bars, limits)?;
    Ok((frames, record_of(&raw).map(str::to_owned)))
}

fn decode_legacy(
    raw: &[u8],
    frames: usize,
    bars: usize,
    cells: usize,
    v3: bool,
    limits: Limits,
) -> Result<PreFrames, CacheError> {
    let want = cells.checked_mul(2).ok_or(CacheError::BadDimensions { frames, bars })?;
    // The legacy container prepends the uncompressed size. It is not trusted:
    // the expected size is computed from the dimensions and passed in, and a
    // file that decompresses to anything else is refused.
    if raw.len() < 16 {
        return Err(CacheError::TooShort);
    }
    let body = &raw[12..];
    check_expansion("legacy payload", body.len().saturating_sub(4), want, limits)?;
    let payload =
        lz4_flex::decompress(&body[4..], want).map_err(|_| CacheError::Decompress)?;
    if payload.len() != want {
        return Err(CacheError::PayloadSize { want, got: payload.len() });
    }

    let mut codes = reserve_codes(cells)?;
    if !v3 {
        for i in 0..cells {
            codes.push(u16::from_le_bytes([payload[i * 2], payload[i * 2 + 1]]));
        }
    } else {
        let (hi, lo) = payload.split_at(cells);
        for r in 0..frames {
            let base = r * bars;
            let mut prev = 0i32;
            for i in base..base + bars {
                let z = u16::from_le_bytes([lo[i], hi[i]]) as u32;
                let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
                prev = (prev + d) & 0xFFFF;
                codes.push(prev as u16);
            }
        }
    }
    // Legacy precision is preserved: the codes stay 16-bit and the divisor
    // stays 65535, so opening an old cache does not requantise it.
    Ok(PreFrames::from_codes(codes, frames, bars, LEGACY_MAX_CODE))
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Moments a test may hook (reading, and the analysis worker's encode and
/// commit points; see `Hook`).
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::RefCell;

    /// Moments inside an operation at which a test may change state the
    /// operation then observes for itself. A hook injects nothing — it lets a
    /// test move the world underneath an operation that is genuinely in
    /// flight, so what the operation does next is its own real behaviour.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Hook {
        /// A file's length has been taken, before its contents are read.
        AfterMetadata,
        /// A mono cache has been encoded and nothing has touched the disk.
        ///
        /// Reaching this point *is* the observation: the encode is the one step
        /// the save wrapper's own cancellation check exists to skip, and it
        /// leaves no trace a test could otherwise look for.
        CacheEncoded,
        /// The same moment for a sidecar.
        SidecarEncoded,
        /// The final cancellation check has passed and the rename is next:
        /// the one moment at which a cancelled writer still publishes.
        Committing,
    }

    type Callback = Box<dyn Fn()>;

    thread_local! {
        static HOOKS: RefCell<Vec<(Hook, Callback)>> = const { RefCell::new(Vec::new()) };
    }

    /// Arm `f` to run the next time `at` is reached on this thread, once.
    pub fn on(at: Hook, f: impl Fn() + 'static) {
        HOOKS.with(|h| h.borrow_mut().push((at, Box::new(f))));
    }

    /// Run and remove the callback armed at `at`, if there is one.
    pub fn run(at: Hook) {
        let cb = HOOKS.with(|h| {
            let mut v = h.borrow_mut();
            v.iter().position(|(a, _)| *a == at).map(|i| v.remove(i).1)
        });
        if let Some(cb) = cb {
            cb();
        }
    }
}

#[cfg(not(test))]
pub(crate) mod fault {
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Hook {
        AfterMetadata,
        CacheEncoded,
        SidecarEncoded,
        Committing,
    }
    #[inline(always)]
    pub fn run(_: Hook) {}
}

/// Write a fixture file in one step (tests only). Production never writes a
/// cache file directly: the analysis cache store (`store`) publishes
/// generations with its own atomic write and head commit.
#[cfg(test)]
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("fixture-tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Read and decode a cache file under the default [`Limits`].
#[cfg(test)]
pub fn read(path: &Path, want_bars: usize, max_bars: usize) -> Result<PreFrames, CacheError> {
    read_with(path, want_bars, max_bars, Limits::default())
}

/// Read and decode under explicit limits.
///
/// The length is taken **from the open handle**, not from a separate `stat` of
/// the path, and the read is bounded on top of that. A length checked against
/// one file and then used to size a read of another is not a limit: between the
/// two calls the path can be replaced, or the file can grow, and the check
/// would have been made about something that is no longer there.
///
/// So: open, ask that handle how long it is, refuse it if the metadata already
/// exceeds the budget, and then read through a `Take` capped at one byte past
/// the budget. If that extra byte arrives, the file grew or was swapped after
/// its length was taken, and the read is refused having consumed
/// `max_file_bytes + 1` bytes and no more. **The overflow allowance is exactly
/// one byte** — never a second buffer's worth, and never however much the file
/// happens to have become.
#[cfg(test)]
pub fn read_with(
    path: &Path,
    want_bars: usize,
    max_bars: usize,
    limits: Limits,
) -> Result<PreFrames, CacheError> {
    let raw = read_bounded(path, limits)?;
    decode_with(&raw, want_bars, max_bars, limits)
}

/// Read a whole file into memory under `limits`, and no more than that.
///
/// Split out from [`read_with`] because the stereo sidecar is a different
/// format read from the same cache directory, and a second `read_to_end`
/// written next door is exactly how one of two readers ends up unbounded. The
/// bounding rule described on `read_with` lives here.
pub(crate) fn read_bounded(path: &Path, limits: Limits) -> Result<Vec<u8>, CacheError> {
    let mut f = std::fs::File::open(path).map_err(|_| CacheError::TooShort)?;
    let len = f.metadata().map_err(|_| CacheError::TooShort)?.len();
    if len > limits.max_file_bytes as u64 {
        return Err(CacheError::TooLarge {
            what: "file",
            got: len as usize,
            limit: limits.max_file_bytes,
        });
    }
    // A test may replace the file here, which is the whole reason the read
    // below is bounded rather than trusting the length above.
    fault::run(fault::Hook::AfterMetadata);

    let ceiling = limits.max_file_bytes.saturating_add(1);
    let reserve = (len as usize).saturating_add(1).min(ceiling);
    let mut raw = Vec::new();
    raw.try_reserve_exact(reserve)
        .map_err(|_| CacheError::OutOfMemory { bytes: reserve })?;
    Read::by_ref(&mut f)
        .take(ceiling as u64)
        .read_to_end(&mut raw)
        .map_err(|_| CacheError::TooShort)?;
    if raw.len() > limits.max_file_bytes {
        // `got` is what the read stopped at, which is a lower bound on the
        // file's real size — the point being that nothing larger was read.
        return Err(CacheError::TooLarge {
            what: "file",
            got: raw.len(),
            limit: limits.max_file_bytes,
        });
    }
    Ok(raw)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod codec_screen;
#[cfg(test)]
mod v5_tests;
#[cfg(test)]
mod yt_light_study;
#[cfg(test)]
mod tests {
    use super::*;

    /// A settings record rides in the header of the same file as the rows: an
    /// empty record is the plain v4 every earlier build wrote, byte for byte;
    /// a record is read back exactly, from the header alone; and a file cut
    /// anywhere — record included — is refused whole.
    #[test]
    fn a_settings_record_is_part_of_the_file_it_describes() {
        let rows: Vec<Vec<f32>> = (0..9).map(|i| (0..7).map(|b| ((i * b) % 5) as f32 / 4.0).collect()).collect();
        let f = PreFrames::from_analysis(&rows);
        assert_eq!(f.to_v4_with(&[]), f.to_v4(), "an empty record changed the plain v4");
        let rec = "moosik-analysis/1;src=0;bars=7;sr=44100;hop=245";
        let blob = f.to_v4_with(rec.as_bytes());
        assert_eq!(blob.len(), f.to_v4().len() + rec.len());
        assert_eq!(decode(&blob, 7, 64).unwrap(), f);
        assert_eq!(record_of(&blob), Some(rec));
        assert_eq!(record_of(&f.to_v4()), None, "a plain v4 claimed a record");
        for cut in [V4_HEADER + 3, V4_HEADER + rec.len(), blob.len() - 1] {
            assert!(decode(&blob[..cut], 7, 64).is_err(), "a file cut at {cut} decoded");
        }
        assert_eq!(record_of(&blob[..V4_HEADER + 3]), None, "a cut record was returned");
        // The header read: garbage where the rows would be does not matter.
        let d = TmpDir::new("record");
        let p = d.join("r.spectrumcache");
        let mut head = blob[..V4_HEADER + rec.len()].to_vec();
        head.extend_from_slice(b"not rows");
        std::fs::write(&p, &head).unwrap();
        assert_eq!(read_record(&p).as_deref(), Some(rec));
        std::fs::write(&p, &blob).unwrap();
        let (back, r) = read_with_record(&p, 7, 64).unwrap();
        assert_eq!((back, r.as_deref()), (f, Some(rec)));
    }

    /// A directory of its own, removed on drop. Never the owner's real cache.
    struct TmpDir(std::path::PathBuf);

    impl TmpDir {
        fn new(tag: &str) -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let d = std::env::temp_dir()
                .join(format!("moosik_cache_test_{tag}_{}_{stamp:x}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            Self(d)
        }
        fn join(&self, name: &str) -> std::path::PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const BARS: usize = 1024;

    fn rows(frames: usize, bars: usize) -> Vec<Vec<f32>> {
        (0..frames)
            .map(|f| {
                (0..bars)
                    .map(|b| {
                        let x = (f as f32 * 0.031 + b as f32 * 0.0117).sin() * 0.5 + 0.5;
                        x.clamp(0.0, 1.0)
                    })
                    .collect()
            })
            .collect()
    }

    /// The shapes a delta coder is most likely to get wrong.
    fn awkward(bars: usize) -> Vec<Vec<f32>> {
        vec![
            vec![0.0; bars],
            vec![1.0; bars],
            (0..bars).map(|b| if b % 2 == 0 { 0.0 } else { 1.0 }).collect(),
            (0..bars).map(|b| b as f32 / (bars.max(2) - 1) as f32).collect(),
            (0..bars).map(|b| 1.0 - b as f32 / (bars.max(2) - 1) as f32).collect(),
        ]
    }

    fn roundtrip(rows: &[Vec<f32>], bars: usize) -> PreFrames {
        let pf = PreFrames::from_analysis(rows);
        let bytes = pf.to_v4();
        decode(&bytes, bars, BARS).expect("v4 decode")
    }

    // ── the container ──────────────────────────────────────────────────────

    /// Two 4-bit values per byte, low nibble first — the encoder's former
    /// second pass.
    ///
    /// Test-only now: the encoder packs during its scan and the decoder reads
    /// nibbles in place, so nothing in production builds an unpacked plane. It
    /// survives here because the byte-identity test's reference encoder is the
    /// old encoder, and that one needed it.
    fn pack_nibbles(vals: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len().div_ceil(2));
        let mut it = vals.chunks_exact(2);
        for c in &mut it {
            out.push((c[0] & 0x0F) | ((c[1] & 0x0F) << 4));
        }
        if let [last] = it.remainder() {
            out.push(last & 0x0F); // the spare nibble is written as zero
        }
        out
    }

    /// Codes chosen to exercise the delta-zigzag path rather than a signal.
    ///
    /// Includes both endpoints, both directions of a delta that wraps the 12-bit
    /// range, the largest jumps in each direction, and a run that is constant so
    /// the delta is zero.
    fn adversarial_codes(frames: usize, bars: usize) -> Vec<u16> {
        let mut v = Vec::with_capacity(frames * bars);
        for f in 0..frames {
            for b in 0..bars {
                let i = f * bars + b;
                v.push(match i % 9 {
                    0 => 0,                        // the floor
                    1 => V4_MAX_CODE,              // the ceiling: delta wraps up
                    2 => 0,                        // and straight back down
                    3 => V4_MAX_CODE / 2,
                    4 => V4_MAX_CODE / 2,          // a zero delta
                    5 => V4_MAX_CODE / 2 + 1,      // the smallest positive delta
                    6 => V4_MAX_CODE / 2 - 1,
                    7 => ((i * 2_654_435_761) % (V4_MAX_CODE as usize + 1)) as u16,
                    _ => V4_MAX_CODE,
                });
            }
        }
        v
    }

    /// The v4 encoder writes exactly the bytes the staged encoder wrote.
    ///
    /// The reference below is the shape `to_v4` had before it packed nibbles
    /// during the scan and compressed into the output: a low plane, a separate
    /// **unpacked** high-nibble plane, `pack_nibbles` over that, two
    /// `lz4_flex::compress` calls, and a copy of both blocks into the file.
    ///
    /// `lz4_flex::compress` and `compress_into` share one compression core and
    /// differ only in the sink, so identical output is expected by
    /// construction. **A source argument is not evidence**, so this compares the
    /// bytes over shapes chosen to break the packing: odd and even cell counts,
    /// odd and even bar counts, one frame, one bar, and code sequences that hit
    /// both endpoints and wrap the delta in both directions.
    #[test]
    fn the_v4_encoder_is_byte_identical_to_the_staged_form() {
        fn reference(pf: &PreFrames) -> Vec<u8> {
            let cells = pf.len() * pf.bars();
            let mut lo: Vec<u8> = Vec::with_capacity(cells);
            let mut hi: Vec<u8> = Vec::with_capacity(cells);
            for f in 0..pf.len() {
                let row = pf.row(f).unwrap();
                let mut prev = 0i32;
                for &q in row.iter() {
                    let q = q.min(V4_MAX_CODE) as i32;
                    let d = wrap_signed(q - prev, V4_BITS);
                    prev = q;
                    let z = (((d << 1) ^ (d >> 31)) as u32) & (V4_MAX_CODE as u32);
                    lo.push((z & 0xFF) as u8);
                    hi.push((z >> 8) as u8);
                }
            }
            let lo_block = lz4_flex::compress(&lo);
            let hi_block = lz4_flex::compress(&pack_nibbles(&hi));

            let mut out = Vec::with_capacity(V4_HEADER + lo_block.len() + hi_block.len());
            out.extend_from_slice(&MAGIC_V4.to_le_bytes());
            out.extend_from_slice(&(pf.len() as u32).to_le_bytes());
            out.extend_from_slice(&(pf.bars() as u32).to_le_bytes());
            out.push(V4_BITS as u8);
            out.push(0);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(lo_block.len() as u32).to_le_bytes());
            out.extend_from_slice(&(hi_block.len() as u32).to_le_bytes());
            out.extend_from_slice(&lo_block);
            out.extend_from_slice(&hi_block);
            out
        }

        let mut odd_cells = 0usize;
        let mut even_cells = 0usize;
        for &frames in &[1usize, 2, 3, 5, 8, 17, 33] {
            for &bars in &[1usize, 2, 3, 7, 8, 65, 253] {
                let pf = PreFrames::from_codes(
                    adversarial_codes(frames, bars), frames, bars, V4_MAX_CODE,
                );
                let got = pf.to_v4();
                let want = reference(&pf);
                assert_eq!(got, want, "{frames}x{bars}: v4 bytes changed");

                if (frames * bars) % 2 == 1 { odd_cells += 1 } else { even_cells += 1 }

                // And it is still readable as itself.
                let back = decode(&got, bars, BARS).expect("decode");
                assert_eq!(back, pf, "{frames}x{bars}: round trip");
            }
        }
        assert!(odd_cells > 0 && even_cells > 0,
                "setup: {odd_cells} odd and {even_cells} even cell counts");

        // Real magnitudes as well as adversarial codes.
        for bars in [1usize, 2, 3, 7, 64, 1023, 1024] {
            let pf = PreFrames::from_analysis(&awkward(bars));
            assert_eq!(pf.to_v4(), reference(&pf), "awkward bars={bars}");
        }
        let pf = PreFrames::from_analysis(&rows(97, 253));
        assert_eq!(pf.to_v4(), reference(&pf), "realistic shape");
    }

    #[test]
    fn v4_round_trips_every_awkward_shape() {
        // Bar counts that are and are not even, so the nibble plane's final
        // byte is padded in some cases and not others.
        for bars in [1usize, 2, 3, 7, 64, 1023, 1024] {
            let src = awkward(bars);
            let pf = PreFrames::from_analysis(&src);
            let back = roundtrip(&src, bars);
            assert_eq!(back.len(), src.len(), "bars={bars}");
            assert_eq!(back.bars(), bars);
            for f in 0..src.len() {
                assert_eq!(
                    back.row(f).unwrap(),
                    pf.row(f).unwrap(),
                    "bars={bars} row {f} did not survive"
                );
            }
        }
    }

    #[test]
    fn v4_round_trips_a_realistic_track() {
        let src = rows(97, 253); // neither dimension convenient
        let pf = PreFrames::from_analysis(&src);
        let back = roundtrip(&src, 253);
        assert_eq!(back, pf, "decoded frames differ from what was encoded");
    }

    #[test]
    fn the_quantiser_stays_inside_its_stated_bound() {
        // Across the whole range, not just at the ends.
        let mut worst = 0.0f32;
        for i in 0..=20_000 {
            let v = i as f32 / 20_000.0;
            let back = v_of(quantise(v, V4_MAX_CODE), V4_MAX_CODE);
            worst = worst.max((v - back).abs() * AXIS_DB);
        }
        assert!(
            worst <= V4_MAX_QUANT_ERROR_DB + 1e-4,
            "worst quantisation error {worst} dB exceeds the stated {V4_MAX_QUANT_ERROR_DB} dB"
        );
        // And the bound is the arithmetic one, not a rounded-up claim.
        assert!((V4_MAX_QUANT_ERROR_DB - 80.0 / (2.0 * 4095.0)).abs() < 1e-9);
    }

    fn v_of(code: u16, max: u16) -> f32 {
        code as f32 * (1.0 / max as f32)
    }

    #[test]
    fn the_endpoints_are_exact() {
        let pf = PreFrames::from_analysis(&[vec![0.0, 1.0]]);
        assert_eq!(pf.row_vec(0), vec![0.0, 1.0]);
        let back = roundtrip(&[vec![0.0, 1.0]], 2);
        assert_eq!(back.row_vec(0), vec![0.0, 1.0]);
    }

    #[test]
    fn out_of_range_and_non_finite_input_is_clamped_not_wrapped() {
        let src = vec![vec![-1.0f32, 2.0, f32::NAN, f32::INFINITY, 0.5]];
        let pf = PreFrames::from_analysis(&src);
        let got = pf.row_vec(0);
        assert_eq!(got[0], 0.0, "negative clamped to the floor");
        assert_eq!(got[1], 1.0, "above full scale clamped to the ceiling");
        assert_eq!(got[2], 0.0, "NaN is not a level");
        assert_eq!(got[3], 1.0, "infinity clamps rather than wrapping");
        assert!((got[4] - 0.5).abs() <= 1.0 / V4_MAX_CODE as f32);
    }

    // ── legacy ─────────────────────────────────────────────────────────────

    /// Build a real v2 file the way the shipped writer did.
    fn v2_blob(rows: &[Vec<f32>], bars: usize) -> Vec<u8> {
        let mut payload = Vec::new();
        for row in rows {
            for &v in row {
                payload.extend_from_slice(&((v * 65535.0).round() as u16).to_le_bytes());
            }
        }
        let mut blob = Vec::new();
        blob.extend_from_slice(&MAGIC_V2.to_le_bytes());
        blob.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(bars as u32).to_le_bytes());
        blob.extend_from_slice(&lz4_flex::compress_prepend_size(&payload));
        blob
    }

    /// Build a real v3 file the way the shipped writer did.
    fn v3_blob(rows: &[Vec<f32>], bars: usize) -> Vec<u8> {
        let count = rows.len() * bars;
        let mut hi = Vec::with_capacity(count);
        let mut lo = Vec::with_capacity(count);
        for row in rows {
            let mut prev: i32 = 0;
            for &v in row {
                let q = (v.clamp(0.0, 1.0) * 65535.0).round() as i32;
                let d = (q - prev) as i16 as i32;
                prev = q;
                let z = ((d << 1) ^ (d >> 31)) as u32 as u16;
                let [b0, b1] = z.to_le_bytes();
                lo.push(b0);
                hi.push(b1);
            }
        }
        let mut payload = hi;
        payload.append(&mut lo);
        let mut blob = Vec::new();
        blob.extend_from_slice(&MAGIC_V3.to_le_bytes());
        blob.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(bars as u32).to_le_bytes());
        blob.extend_from_slice(&lz4_flex::compress_prepend_size(&payload));
        blob
    }

    #[test]
    fn legacy_files_load_and_keep_their_own_precision() {
        let bars = 64;
        let src = rows(40, bars);
        for (name, blob) in [("v2", v2_blob(&src, bars)), ("v3", v3_blob(&src, bars))] {
            let pf = decode(&blob, bars, BARS).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(pf.max_code(), LEGACY_MAX_CODE, "{name} was requantised on load");
            let worst = src
                .iter()
                .enumerate()
                .flat_map(|(f, row)| {
                    let got = pf.row_vec(f);
                    row.iter().zip(got).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>()
                })
                .fold(0.0f32, f32::max);
            // Half a 16-bit step, not half a 12-bit one. Opening an old cache
            // must not cost precision it already had.
            assert!(
                worst <= 1.0 / 65535.0 + 1e-7,
                "{name} lost {worst}, more than its own quantiser"
            );
        }
    }

    #[test]
    fn a_cache_for_another_bar_count_is_refused() {
        let blob = PreFrames::from_analysis(&rows(8, 32)).to_v4();
        assert_eq!(
            decode(&blob, 64, BARS),
            Err(CacheError::BarsMismatch { want: 64, got: 32 })
        );
        assert!(decode(&blob, 32, BARS).is_ok());
    }

    // ── malformed input ────────────────────────────────────────────────────

    #[test]
    fn malformed_input_is_refused_rather_than_guessed_at() {
        let good = PreFrames::from_analysis(&rows(8, 32)).to_v4();

        assert_eq!(decode(&[], 32, BARS), Err(CacheError::TooShort));
        assert_eq!(decode(&good[..11], 32, BARS), Err(CacheError::TooShort));

        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            decode(&bad_magic, 32, BARS),
            Err(CacheError::BadMagic(_))
        ));

        // Dimensions beyond what this build will allocate for.
        for (frames, bars) in [(0u32, 32u32), (600_000, 32), (8, 0), (8, 99_999)] {
            let mut b = good.clone();
            b[4..8].copy_from_slice(&frames.to_le_bytes());
            b[8..12].copy_from_slice(&bars.to_le_bytes());
            assert!(
                matches!(decode(&b, bars as usize, BARS), Err(CacheError::BadDimensions { .. }))
                    || matches!(decode(&b, bars as usize, BARS), Err(CacheError::BarsMismatch { .. })),
                "accepted {frames}×{bars}"
            );
        }

        // A depth this build does not write.
        let mut bits = good.clone();
        bits[12] = 16;
        assert_eq!(decode(&bits, 32, BARS), Err(CacheError::UnsupportedBits(16)));

        // Reserved bytes set: a newer writer, so do not guess.
        for i in 13..16 {
            let mut r = good.clone();
            r[i] = 1;
            assert_eq!(decode(&r, 32, BARS), Err(CacheError::Reserved), "byte {i}");
        }
        // A length with no record flag, or a flag this build does not know.
        let mut r = good.clone();
        r[13] = 2;
        r[14] = 1;
        assert_eq!(decode(&r, 32, BARS), Err(CacheError::Reserved));

        // Declared block lengths that do not add up.
        let mut len = good.clone();
        len[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        assert!(matches!(
            decode(&len, 32, BARS),
            Err(CacheError::LengthMismatch { .. })
        ));

        // Truncated body, header intact.
        let cut = &good[..good.len() - 3];
        assert!(matches!(
            decode(cut, 32, BARS),
            Err(CacheError::LengthMismatch { .. })
        ));

        // Corrupt compressed bytes.
        let mut corrupt = good.clone();
        let n = corrupt.len();
        for b in &mut corrupt[V4_HEADER..n.min(V4_HEADER + 40)] {
            *b ^= 0x5A;
        }
        assert!(
            decode(&corrupt, 32, BARS).is_err(),
            "a corrupted payload decoded as if it were fine"
        );
    }

    /// The case Codex demonstrated: a tiny file declaring six million cells.
    ///
    /// The old test asserted only that *some* error came back, and one did —
    /// after `lz4_flex` had been handed a 6.4 MB output buffer to fill. The
    /// point of a limit is that the refusal happens first.
    #[test]
    fn an_oversized_declaration_is_refused_before_the_allocation() {
        let src = rows(4, 16);
        let mut blob = PreFrames::from_analysis(&src).to_v4();
        blob[4..8].copy_from_slice(&400_000u32.to_le_bytes());

        // Under the shipped limits the expansion bound catches it: 6.4 M cells
        // cannot come out of the handful of bytes the file actually contains.
        match decode(&blob, 16, BARS) {
            Err(CacheError::TooLarge { what, got, limit }) => {
                assert_eq!(what, "low plane");
                assert_eq!(got, 400_000 * 16);
                assert!(limit < got, "the bound must be below the claim");
            }
            other => panic!("expected a size refusal, got {other:?}"),
        }

        // And with a cell budget smaller than the claim, it is refused earlier
        // still — before the expansion bound is even reached. A tiny limit is
        // how this is observed without allocating anything large.
        let tiny = Limits { max_cells: 1_000, ..Limits::default() };
        assert_eq!(
            decode_with(&blob, 16, BARS, tiny),
            Err(CacheError::TooLarge {
                what: "decoded cells",
                got: 400_000 * 16,
                limit: 1_000
            })
        );
    }

    /// Each limit refuses, and refuses at its own stage.
    #[test]
    fn every_limit_is_enforced_before_the_allocation_it_governs() {
        let blob = PreFrames::from_analysis(&rows(40, 64)).to_v4();

        // File bytes, before the header is even parsed.
        let by_file = Limits { max_file_bytes: 8, ..Limits::default() };
        assert_eq!(
            decode_with(&blob, 64, BARS, by_file),
            Err(CacheError::TooLarge {
                what: "file",
                got: blob.len(),
                limit: 8
            })
        );

        // Decoded cells, after the header and before any decompression.
        let by_cells = Limits { max_cells: 100, ..Limits::default() };
        assert_eq!(
            decode_with(&blob, 64, BARS, by_cells),
            Err(CacheError::TooLarge {
                what: "decoded cells",
                got: 40 * 64,
                limit: 100
            })
        );

        // Expansion, once the block lengths are known.
        let by_expansion = Limits { max_expansion: 1, ..Limits::default() };
        assert!(
            matches!(
                decode_with(&blob, 64, BARS, by_expansion),
                Err(CacheError::TooLarge { what: "low plane", .. })
            ),
            "an expansion of 1 should refuse any compressed plane"
        );

        // And the same file passes under the shipped limits.
        assert!(decode(&blob, 64, BARS).is_ok());
    }

    /// A real, digitally silent track compresses enormously. The expansion
    /// bound has to be loose enough not to refuse it.
    #[test]
    fn the_expansion_bound_does_not_refuse_real_silence() {
        let silent = vec![vec![0.0f32; 1024]; 4_000];
        let pf = PreFrames::from_analysis(&silent);
        let blob = pf.to_v4();
        let ratio = (4_000 * 1024) as f64 / blob.len() as f64;
        assert!(ratio > 100.0, "setup: silence should compress hard, got {ratio:.0}:1");
        assert_eq!(
            decode(&blob, 1024, BARS).expect("silence was refused"),
            pf,
            "a legitimate silent track must survive the expansion bound"
        );
    }

    /// A file too large to read is refused from its metadata, without being
    /// read into memory.
    #[test]
    fn an_oversized_file_is_refused_without_reading_it() {
        let d = TmpDir::new("big_file");
        let p = d.join("big.spectrumcache");
        write_atomic(&p, &PreFrames::from_analysis(&rows(64, 128)).to_v4()).unwrap();
        let on_disk = std::fs::metadata(&p).unwrap().len() as usize;
        let tiny = Limits { max_file_bytes: on_disk - 1, ..Limits::default() };
        assert_eq!(
            read_with(&p, 128, BARS, tiny),
            Err(CacheError::TooLarge {
                what: "file",
                got: on_disk,
                limit: on_disk - 1
            })
        );
        assert!(read_with(&p, 128, BARS, Limits::default()).is_ok());
    }

    // ── files ──────────────────────────────────────────────────────────────

    #[test]
    fn a_written_cache_reads_back_identically() {
        let d = TmpDir::new("roundtrip");
        let p = d.join("a.spectrumcache");
        let pf = PreFrames::from_analysis(&rows(64, 128));
        write_atomic(&p, &pf.to_v4()).unwrap();
        let back = read(&p, 128, BARS).unwrap();
        assert_eq!(back, pf);
    }

    /// A file replaced with a much larger one *after* its length is taken is
    /// refused, and refused without reading what it became.
    #[test]
    fn a_file_that_grows_after_its_length_is_taken_is_refused() {
        let d = TmpDir::new("grew");
        let p = d.join("g.spectrumcache");
        let small = PreFrames::from_analysis(&rows(4, 16)).to_v4();
        write_atomic(&p, &small).unwrap();

        let budget = small.len() + 8;
        let swap = p.clone();
        fault::on(fault::Hook::AfterMetadata, move || {
            std::fs::write(&swap, vec![0u8; budget * 16]).expect("could not swap the file");
        });

        let limits = Limits { max_file_bytes: budget, ..Limits::default() };
        match read_with(&p, 16, BARS, limits) {
            Err(CacheError::TooLarge { what, got, limit }) => {
                assert_eq!(what, "file");
                assert_eq!(limit, budget);
                assert_eq!(
                    got,
                    budget + 1,
                    "the read should stop one byte past the budget, not consume the file"
                );
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// The success path still replaces, and replaces completely.
    #[test]
    fn a_successful_write_replaces_the_previous_file() {
        let d = TmpDir::new("replace");
        let p = d.join("r.spectrumcache");
        let first = PreFrames::from_analysis(&rows(16, 32));
        write_atomic(&p, &first.to_v4()).unwrap();
        assert_eq!(read(&p, 32, BARS).unwrap(), first);

        let second = PreFrames::from_analysis(&rows(9, 32));
        write_atomic(&p, &second.to_v4()).unwrap();
        let back = read(&p, 32, BARS).unwrap();
        assert_eq!(back, second, "the replacement did not take");
        assert_ne!(back, first);
        assert!(strays(&d).is_empty());
    }

    fn strays(d: &TmpDir) -> Vec<String> {
        strays_in(&d.0)
    }

    fn strays_in(dir: &std::path::Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains("tmp-"))
            .collect()
    }

    #[test]
    fn no_temporary_files_are_left_behind() {
        let d = TmpDir::new("no_temps");
        let p = d.join("t.spectrumcache");
        for _ in 0..3 {
            write_atomic(&p, &PreFrames::from_analysis(&rows(8, 16)).to_v4()).unwrap();
        }
        let strays: Vec<_> = std::fs::read_dir(&d.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains("tmp-"))
            .collect();
        assert!(strays.is_empty(), "left {strays:?} behind");
    }

    // ── access patterns ────────────────────────────────────────────────────

    #[test]
    fn rows_are_addressable_in_any_order() {
        let src = rows(200, 64);
        let pf = PreFrames::from_analysis(&src);
        // First, last, and a deterministic scatter including backward seeks.
        let mut order: Vec<usize> = vec![0, 199, 1, 198, 100, 3, 197, 50, 0, 199];
        order.extend((0..200).rev().step_by(7));
        for f in order {
            let want: Vec<f32> = src[f]
                .iter()
                .map(|&v| v_of(quantise(v, V4_MAX_CODE), V4_MAX_CODE))
                .collect();
            assert_eq!(pf.row_vec(f), want, "row {f} read out of order");
        }
        assert!(pf.row(200).is_none(), "past the end must be None");
    }

    #[test]
    fn the_peak_scan_matches_a_row_by_row_scan() {
        let src = rows(120, 96);
        let pf = PreFrames::from_analysis(&src);
        let mut want = vec![0.0f32; 96];
        for f in 0..pf.len() {
            for (w, v) in want.iter_mut().zip(pf.row_vec(f)) {
                if v > *w {
                    *w = v;
                }
            }
        }
        assert_eq!(pf.peak_per_bar(), want);
    }

    #[test]
    fn a_fresh_result_and_a_reloaded_one_agree_exactly() {
        let d = TmpDir::new("fresh_vs_reload");
        let p = d.join("x.spectrumcache");
        let src = rows(64, 128);
        let fresh = PreFrames::from_analysis(&src);
        write_atomic(&p, &fresh.to_v4()).unwrap();
        let reloaded = read(&p, 128, BARS).unwrap();
        assert_eq!(fresh, reloaded, "a reload differs from what was just computed");
        for f in 0..fresh.len() {
            assert_eq!(fresh.row_vec(f), reloaded.row_vec(f), "row {f}");
        }
    }

    #[test]
    fn payload_size_is_compact_packed12_and_packed8() {
        let mut pf = PreFrames::from_analysis(&rows(1000, 1024));
        // 12-bit packed: 1.5 bytes per cell (-25% vs u16).
        let cells: usize = 1000 * 1024;
        assert_eq!(pf.payload_bytes(), cells + cells.div_ceil(2));
        assert!(
            pf.capacity_bytes() >= pf.payload_bytes(),
            "capacity cannot be below the payload it holds"
        );
        // Coarse YouTube shift >= 4 packs down to 1.0 byte per cell (-50% vs u16).
        pf.coarsen(6);
        assert_eq!(pf.payload_bytes(), cells);
        assert!(pf.capacity_bytes() >= pf.payload_bytes());
    }

    #[test]
    fn clearing_releases_the_backing_allocation() {
        let mut pf = PreFrames::from_analysis(&rows(2_000, 512));
        let cells: usize = 2_000 * 512;
        let expected = cells + cells.div_ceil(2);
        let held = pf.capacity_bytes();
        assert!(held >= expected, "setup: expected a real allocation");
        assert_eq!(pf.payload_bytes(), expected);

        pf.clear();

        assert_eq!(pf.capacity_bytes(), 0, "clearing kept {held} bytes");
        assert_eq!(pf.payload_bytes(), 0);
        assert!(pf.is_empty());
        assert_eq!(pf.len(), 0);
        assert!(pf.row(0).is_none());
        // And it is still usable afterwards.
        pf = PreFrames::from_analysis(&rows(4, 8));
        assert_eq!(pf.len(), 4);
    }

    fn v162_peak_per_bar(pf: &PreFrames) -> Vec<f32> {
        let mut peak = vec![0u16; pf.bars];
        for f in 0..pf.frames {
            let row = pf.row(f).unwrap();
            for (p, &c) in peak.iter_mut().zip(row.iter()) {
                if c > *p {
                    *p = c;
                }
            }
        }
        peak.into_iter().map(|c| pf.value(c)).collect()
    }

    fn v162_to_v4_with(pf: &PreFrames, record: &[u8]) -> Vec<u8> {
        assert!(record.len() <= u16::MAX as usize, "a settings record is at most 64 KiB");
        let cells = pf.frames * pf.bars;
        let packed_len = cells.div_ceil(2);
        let mut lo: Vec<u8> = Vec::with_capacity(cells);
        let mut hi: Vec<u8> = Vec::with_capacity(packed_len);
        let mut pending = 0u8;
        for f in 0..pf.frames {
            let row = pf.row(f).unwrap();
            let mut prev = 0i32;
            for &q in row.iter() {
                let q = q.min(V4_MAX_CODE) as i32;
                let d = wrap_signed(q - prev, V4_BITS);
                prev = q;
                let z = (((d << 1) ^ (d >> 31)) as u32) & (V4_MAX_CODE as u32);
                lo.push((z & 0xFF) as u8);
                let nib = ((z >> 8) as u8) & 0x0F;
                if lo.len() % 2 == 1 {
                    pending = nib;
                } else {
                    hi.push(pending | (nib << 4));
                }
            }
        }
        if cells % 2 == 1 {
            hi.push(pending);
        }
        let start = V4_HEADER + record.len();
        let mut out: Vec<u8> = Vec::with_capacity(
            start + lz4_flex::block::get_maximum_output_size(lo.len()),
        );
        out.resize(V4_HEADER, 0);
        out.extend_from_slice(record);
        let at = out.len();
        out.resize(at + lz4_flex::block::get_maximum_output_size(lo.len()), 0);
        let lo_len = lz4_flex::compress_into(&lo, &mut out[at..]).unwrap();
        drop(lo);
        out.truncate(at + lo_len);
        let at = out.len();
        out.resize(at + lz4_flex::block::get_maximum_output_size(hi.len()), 0);
        let hi_len = lz4_flex::compress_into(&hi, &mut out[at..]).unwrap();
        drop(hi);
        out.truncate(at + hi_len);
        let h = &mut out[..V4_HEADER];
        h[0..4].copy_from_slice(&MAGIC_V4.to_le_bytes());
        h[4..8].copy_from_slice(&(pf.frames as u32).to_le_bytes());
        h[8..12].copy_from_slice(&(pf.bars as u32).to_le_bytes());
        h[12] = V4_BITS as u8;
        h[13] = if record.is_empty() { 0 } else { FLAG_RECORD };
        h[14..16].copy_from_slice(&(record.len() as u16).to_le_bytes());
        h[16..20].copy_from_slice(&(lo_len as u32).to_le_bytes());
        h[20..24].copy_from_slice(&(hi_len as u32).to_le_bytes());
        out.shrink_to_fit();
        out
    }

    fn v162_decode_v4(raw: &[u8], frames: usize, bars: usize, cells: usize, limits: Limits) -> Result<PreFrames, CacheError> {
        let rec = record_len(raw)?;
        let start = V4_HEADER + rec;
        let lo_len = le_u32(raw, 16) as usize;
        let hi_len = le_u32(raw, 20) as usize;
        let hi_packed = cells.div_ceil(2);
        check_expansion("low plane", lo_len, cells, limits)?;
        check_expansion("high plane", hi_len, hi_packed, limits)?;
        let lo = lz4_flex::decompress(&raw[start..start + lo_len], cells).map_err(|_| CacheError::Decompress)?;
        let hi_bytes = lz4_flex::decompress(&raw[start + lo_len..], hi_packed).map_err(|_| CacheError::Decompress)?;
        let mut codes = reserve_codes(cells)?;
        for r in 0..frames {
            let base = r * bars;
            let mut prev = 0i32;
            for i in base..base + bars {
                let packed = hi_bytes[i >> 1];
                let nib = if i % 2 == 0 { packed & 0x0F } else { packed >> 4 };
                let z = (lo[i] as u32) | ((nib as u32) << 8);
                let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
                prev = (prev + d) & V4_MAX_CODE as i32;
                codes.push(prev as u16);
            }
        }
        Ok(PreFrames::from_codes(codes, frames, bars, V4_MAX_CODE))
    }

    #[test]
    #[ignore = "full song1 V4 encode/decode and peak_per_bar A/B benchmark against verbatim v1.6.2"]
    fn v162_v4_and_peak_per_bar_byte_identical_and_ab_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let refs_dir = std::path::Path::new(r"C:\Users\PC\Programming\moosik-v160-home\notes-162-analysis\refs_r8t_N");
        let b = std::fs::read(refs_dir.join("G_mix.u16")).expect("read G_mix.u16");
        let mix: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let bars = 1024usize;
        let frames = mix.len() / bars;
        let cells = frames * bars;
        let pf = PreFrames::from_v4_codes(mix, frames, bars);
        let rec = b"moosik-analysis/1;v4-bench";

        let old_v4 = v162_to_v4_with(&pf, rec);
        let new_v4 = pf.to_v4_with(rec);
        assert_eq!(new_v4, old_v4, "V4 encoded bytes differ");

        let mut old_enc_ms = Vec::new();
        let mut new_enc_ms = Vec::new();
        let mut old_dec_ms = Vec::new();
        let mut new_dec_ms = Vec::new();
        let mut old_pk_ms = Vec::new();
        let mut new_pk_ms = Vec::new();

        for pair in 0..5 {
            let ((eo, ob), (en, nb), order) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let ob = black_box(v162_to_v4_with(black_box(&pf), rec));
                let eo = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let nb = black_box(pf.to_v4_with(rec));
                let en = t1.elapsed().as_secs_f64() * 1e3;
                ((eo, ob), (en, nb), "v162->new")
            } else {
                let t1 = Instant::now();
                let nb = black_box(pf.to_v4_with(rec));
                let en = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let ob = black_box(v162_to_v4_with(black_box(&pf), rec));
                let eo = t0.elapsed().as_secs_f64() * 1e3;
                ((eo, ob), (en, nb), "new->v162")
            };
            assert_eq!(ob, nb);

            let ((do_, od), (dn, nd)) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let od = black_box(v162_decode_v4(black_box(&new_v4), frames, bars, cells, Limits::default()).unwrap());
                let do_ = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let nd = black_box(decode_v4(black_box(&new_v4), frames, bars, cells, Limits::default()).unwrap());
                let dn = t1.elapsed().as_secs_f64() * 1e3;
                ((do_, od), (dn, nd))
            } else {
                let t1 = Instant::now();
                let nd = black_box(decode_v4(black_box(&new_v4), frames, bars, cells, Limits::default()).unwrap());
                let dn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let od = black_box(v162_decode_v4(black_box(&new_v4), frames, bars, cells, Limits::default()).unwrap());
                let do_ = t0.elapsed().as_secs_f64() * 1e3;
                ((do_, od), (dn, nd))
            };
            assert_eq!(od, nd);
            assert_eq!(nd, pf);

            let ((po, op), (pn, np)) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let op = black_box(v162_peak_per_bar(black_box(&pf)));
                let po = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let np = black_box(pf.peak_per_bar());
                let pn = t1.elapsed().as_secs_f64() * 1e3;
                ((po, op), (pn, np))
            } else {
                let t1 = Instant::now();
                let np = black_box(pf.peak_per_bar());
                let pn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let op = black_box(v162_peak_per_bar(black_box(&pf)));
                let po = t0.elapsed().as_secs_f64() * 1e3;
                ((po, op), (pn, np))
            };
            for (a, b) in op.iter().zip(np.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            println!(
                "  V4 pair {} ({order}): enc v162={eo:.2}ms->new={en:.2}ms | dec v162={do_:.2}ms->new={dn:.2}ms | peak v162={po:.2}ms->new={pn:.2}ms | diffs=0",
                pair + 1
            );
            old_enc_ms.push(eo);
            new_enc_ms.push(en);
            old_dec_ms.push(do_);
            new_dec_ms.push(dn);
            old_pk_ms.push(po);
            new_pk_ms.push(pn);
        }
        old_enc_ms.sort_by(f64::total_cmp);
        new_enc_ms.sort_by(f64::total_cmp);
        old_dec_ms.sort_by(f64::total_cmp);
        new_dec_ms.sort_by(f64::total_cmp);
        old_pk_ms.sort_by(f64::total_cmp);
        new_pk_ms.sort_by(f64::total_cmp);
        println!(
            "  V4 MEDIAN ({frames}x{bars}): enc {:.2}ms -> {:.2}ms ({:.2}x) | dec {:.2}ms -> {:.2}ms ({:.2}x) | peak_per_bar {:.2}ms -> {:.2}ms ({:.2}x)",
            old_enc_ms[2], new_enc_ms[2], old_enc_ms[2] / new_enc_ms[2],
            old_dec_ms[2], new_dec_ms[2], old_dec_ms[2] / new_dec_ms[2],
            old_pk_ms[2], new_pk_ms[2], old_pk_ms[2] / new_pk_ms[2],
        );
    }

    #[test]
    fn v163r2_piece5_v4_parallel_byte_identical_to_3a03dc0() {
        // Verbatim 3a03dc0 to_v4_with & decode_v4 (through `set_v163r2_piece5_legacy(true)` and explicit copy):
        fn old_3a03dc0_to_v4_with(pf: &PreFrames, record: &[u8]) -> Vec<u8> {
            let cells = pf.frames * pf.bars;
            let packed_len = cells.div_ceil(2);
            let mut lo: Vec<u8> = vec![0u8; cells];
            let mut hi: Vec<u8> = vec![0u8; packed_len];
            if pf.bars > 0 && pf.bars % 2 == 0 {
                for (f, (lo_row, hi_row)) in lo
                    .chunks_exact_mut(pf.bars)
                    .zip(hi.chunks_exact_mut(pf.bars / 2))
                    .enumerate()
                {
                    let row = pf.row(f).unwrap();
                    let mut prev = 0i32;
                    for ((c, lo_pair), hi_byte) in row
                        .chunks_exact(2)
                        .zip(lo_row.chunks_exact_mut(2))
                        .zip(hi_row.iter_mut())
                    {
                        let q0 = c[0].min(V4_MAX_CODE) as i32;
                        let d0 = wrap_signed(q0 - prev, V4_BITS);
                        let z0 = (((d0 << 1) ^ (d0 >> 31)) as u32) & (V4_MAX_CODE as u32);
                        let q1 = c[1].min(V4_MAX_CODE) as i32;
                        let d1 = wrap_signed(q1 - q0, V4_BITS);
                        prev = q1;
                        let z1 = (((d1 << 1) ^ (d1 >> 31)) as u32) & (V4_MAX_CODE as u32);
                        lo_pair[0] = (z0 & 0xFF) as u8;
                        lo_pair[1] = (z1 & 0xFF) as u8;
                        *hi_byte = (((z0 >> 8) as u8) & 0x0F) | ((((z1 >> 8) as u8) & 0x0F) << 4);
                    }
                }
            } else {
                let mut idx = 0usize;
                let mut pending = 0u8;
                for f in 0..pf.frames {
                    let row = pf.row(f).unwrap();
                    let mut prev = 0i32;
                    for &q in row.iter() {
                        let q = q.min(V4_MAX_CODE) as i32;
                        let d = wrap_signed(q - prev, V4_BITS);
                        prev = q;
                        let z = (((d << 1) ^ (d >> 31)) as u32) & (V4_MAX_CODE as u32);
                        lo[idx] = (z & 0xFF) as u8;
                        let nib = ((z >> 8) as u8) & 0x0F;
                        if idx % 2 == 0 {
                            pending = nib;
                        } else {
                            hi[idx >> 1] = pending | (nib << 4);
                        }
                        idx += 1;
                    }
                }
                if cells % 2 == 1 {
                    hi[cells >> 1] = pending;
                }
            }
            let start = V4_HEADER + record.len();
            let mut out: Vec<u8> = Vec::with_capacity(
                start + lz4_flex::block::get_maximum_output_size(lo.len()),
            );
            out.resize(V4_HEADER, 0);
            out.extend_from_slice(record);
            let at = out.len();
            out.resize(at + lz4_flex::block::get_maximum_output_size(lo.len()), 0);
            let lo_len = lz4_flex::compress_into(&lo, &mut out[at..]).unwrap();
            drop(lo);
            out.truncate(at + lo_len);
            let at = out.len();
            out.resize(at + lz4_flex::block::get_maximum_output_size(hi.len()), 0);
            let hi_len = lz4_flex::compress_into(&hi, &mut out[at..]).unwrap();
            drop(hi);
            out.truncate(at + hi_len);
            let h = &mut out[..V4_HEADER];
            h[0..4].copy_from_slice(&MAGIC_V4.to_le_bytes());
            h[4..8].copy_from_slice(&(pf.frames as u32).to_le_bytes());
            h[8..12].copy_from_slice(&(pf.bars as u32).to_le_bytes());
            h[12] = V4_BITS as u8;
            h[13] = if record.is_empty() { 0 } else { FLAG_RECORD };
            h[14..16].copy_from_slice(&(record.len() as u16).to_le_bytes());
            h[16..20].copy_from_slice(&(lo_len as u32).to_le_bytes());
            h[20..24].copy_from_slice(&(hi_len as u32).to_le_bytes());
            out.shrink_to_fit();
            out
        }

        fn old_3a03dc0_decode_v4(
            raw: &[u8],
            frames: usize,
            bars: usize,
            cells: usize,
            limits: Limits,
        ) -> Result<PreFrames, CacheError> {
            let rec = record_len(raw)?;
            let start = V4_HEADER + rec;
            let lo_len = le_u32(raw, 16) as usize;
            let hi_len = le_u32(raw, 20) as usize;
            let hi_packed = cells.div_ceil(2);
            check_expansion("low plane", lo_len, cells, limits)?;
            check_expansion("high plane", hi_len, hi_packed, limits)?;
            let lo = lz4_flex::decompress(&raw[start..start + lo_len], cells)
                .map_err(|_| CacheError::Decompress)?;
            let hi_bytes = lz4_flex::decompress(&raw[start + lo_len..], hi_packed)
                .map_err(|_| CacheError::Decompress)?;
            let mut codes = reserve_codes(cells)?;
            codes.resize(cells, 0u16);
            if bars % 2 == 0 {
                for ((out_row, lo_row), hi_row) in codes
                    .chunks_exact_mut(bars)
                    .zip(lo.chunks_exact(bars))
                    .zip(hi_bytes.chunks_exact(bars / 2))
                {
                    let mut prev = 0i32;
                    for ((out_pair, lo_pair), &packed) in out_row
                        .chunks_exact_mut(2)
                        .zip(lo_row.chunks_exact(2))
                        .zip(hi_row.iter())
                    {
                        let z0 = (lo_pair[0] as u32) | (((packed & 0x0F) as u32) << 8);
                        let d0 = ((z0 >> 1) as i32) ^ -((z0 & 1) as i32);
                        let p0 = (prev + d0) & V4_MAX_CODE as i32;
                        let z1 = (lo_pair[1] as u32) | (((packed >> 4) as u32) << 8);
                        let d1 = ((z1 >> 1) as i32) ^ -((z1 & 1) as i32);
                        prev = (p0 + d1) & V4_MAX_CODE as i32;
                        out_pair[0] = p0 as u16;
                        out_pair[1] = prev as u16;
                    }
                }
            } else {
                for r in 0..frames {
                    let base = r * bars;
                    let mut prev = 0i32;
                    for i in base..base + bars {
                        let packed = hi_bytes[i >> 1];
                        let nib = if i % 2 == 0 { packed & 0x0F } else { packed >> 4 };
                        let z = (lo[i] as u32) | ((nib as u32) << 8);
                        let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
                        prev = (prev + d) & V4_MAX_CODE as i32;
                        codes[i] = prev as u16;
                    }
                }
            }
            Ok(PreFrames::from_codes(codes, frames, bars, V4_MAX_CODE))
        }

        // Test non-multiple-of-64 frame count above 65,536 cells, odd bar count, and empty/small shapes:
        for &(frames, bars) in &[(205, 1024), (64, 1024), (1037, 255), (12, 64)] {
            let cells = frames * bars;
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (cells as u64);
            let codes: Vec<u16> = (0..cells)
                .map(|_| {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 48) as u16) & V4_MAX_CODE
                })
                .collect();
            let pf = PreFrames::from_v4_codes(codes, frames, bars);
            let rec = b"moosik-analysis/1;piece5-parity";
            let old_bytes = old_3a03dc0_to_v4_with(&pf, rec);
            let new_bytes = pf.to_v4_with(rec);
            assert_eq!(new_bytes, old_bytes, "V4 bytes mismatch for {frames}x{bars}");

            let old_dec = old_3a03dc0_decode_v4(&new_bytes, frames, bars, cells, Limits::default()).unwrap();
            let new_dec = decode_v4(&new_bytes, frames, bars, cells, Limits::default()).unwrap();
            assert_eq!(new_dec, old_dec, "V4 decoded PreFrames mismatch for {frames}x{bars}");
            assert_eq!(new_dec, pf);
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

/// Numbers for the Phase A+B handoff, on a fixture the shape of the longest
/// track in the study corpus: 44 645 frames × 1024 bars, which is 248 seconds
/// at 180 fps.
///
/// Run:
///   cargo test --release --locked --all-features cache::bench -- --ignored --nocapture
#[cfg(test)]
mod bench {
    use super::tests_support::*;
    use super::*;
    use std::time::Instant;

    const FRAMES: usize = 44_645;
    const BARS: usize = 1024;

    fn mib(b: usize) -> f64 {
        b as f64 / (1024.0 * 1024.0)
    }

    #[test]
    #[ignore]
    fn phase_ab_numbers() {
        println!("\nfixture: {FRAMES} frames × {BARS} bars = {} cells\n", FRAMES * BARS);

        // ── the baseline representation ─────────────────────────────────────
        let t = Instant::now();
        let baseline = bench_rows(FRAMES, BARS);
        let build = t.elapsed();
        let baseline_bytes = baseline.len() * std::mem::size_of::<Vec<f32>>()
            + baseline.iter().map(|r| r.capacity() * 4).sum::<usize>();
        println!(
            "  baseline Vec<Vec<f32>>      {:>9.1} MiB resident, {} allocations, built in {:.2}s",
            mib(baseline_bytes),
            baseline.len() + 1,
            build.as_secs_f64()
        );

        // ── convert ─────────────────────────────────────────────────────────
        let t = Instant::now();
        let pf = PreFrames::from_analysis(&baseline);
        let convert = t.elapsed();
        println!(
            "  PreFrames                   {:>9.1} MiB resident, 1 allocation, converted in {:.2}s",
            mib(pf.capacity_bytes()),
            convert.as_secs_f64()
        );
        println!(
            "  sum of the two payloads     {:>9.1} MiB  (arithmetic, not a measured process\n             {:>32}peak: it counts these two allocations only)",
            mib(baseline_bytes + pf.capacity_bytes()),
            ""
        );
        println!(
            "  resident saving             {:>9.1} MiB  ({:+.0}%)",
            mib(baseline_bytes) - mib(pf.capacity_bytes()),
            (pf.capacity_bytes() as f64 / baseline_bytes as f64 - 1.0) * 100.0
        );

        // ── on disk ─────────────────────────────────────────────────────────
        let t = Instant::now();
        let v4 = pf.to_v4();
        let enc = t.elapsed();
        let v3 = v3_blob_bench(&baseline, BARS);
        println!(
            "\n  --- on disk, smooth fixture (flatters v3: nothing in the low bits) ---"
        );
        println!("  v3 (16-bit)                 {:>9.1} MiB", mib(v3.len()));
        println!(
            "  v4 (12-bit)                 {:>9.1} MiB  ({:+.0}%), encoded in {:.2}s",
            mib(v4.len()),
            (v4.len() as f64 / v3.len() as f64 - 1.0) * 100.0,
            enc.as_secs_f64()
        );
        drop(baseline);

        // The same shape with a low-bit noise floor, which is what real
        // analyser output has and what the corpus measurement was made on.
        for amp in [0.0005f32, 0.002] {
            let noisy = bench_rows_with_noise(FRAMES, BARS, amp);
            let n3 = v3_blob_bench(&noisy, BARS).len();
            let n4 = PreFrames::from_analysis(&noisy).to_v4().len();
            drop(noisy);
            println!(
                "\n  --- on disk, noise floor {amp} (about {:.0} 16-bit steps) ---",
                amp * 65535.0
            );
            println!("  v3 (16-bit)                 {:>9.1} MiB", mib(n3));
            println!(
                "  v4 (12-bit)                 {:>9.1} MiB  ({:+.0}%)",
                mib(n4),
                (n4 as f64 / n3 as f64 - 1.0) * 100.0
            );
        }
        println!(
            "\n  The corpus figure -- 608.1 MiB v3 against 429.9 MiB packed 12-bit over\n               11 real tracks, -29% -- remains the one to quote. A synthetic fixture\n               can be made to show anything between these."
        );

        let t = Instant::now();
        let back = decode(&v4, BARS, BARS).expect("decode");
        let dec = t.elapsed();
        println!("  decode whole file           {:>9.2}s", dec.as_secs_f64());
        assert_eq!(back, pf);

        // ── row access ──────────────────────────────────────────────────────
        let mut sink = 0.0f32;
        let t = Instant::now();
        for f in 0..pf.len() {
            let row = pf.row(f).unwrap();
            sink += row[0] as f32 + row[BARS - 1] as f32;
        }
        let seq = t.elapsed();
        println!(
            "\n  --- row lookup only, not what a frame costs ---
  sequential  {:>9.1} ns/row over {} rows",
            seq.as_secs_f64() * 1e9 / pf.len() as f64,
            pf.len()
        );

        // A deterministic scatter, so the figure is a random-access one rather
        // than a prefetched walk.
        let mut idx = 0usize;
        let t = Instant::now();
        for i in 0..pf.len() {
            idx = (idx * 1_103_515_245 + 12_345 + i) % pf.len();
            let row = pf.row(idx).unwrap();
            sink += row[0] as f32;
        }
        let rand = t.elapsed();
        println!(
            "  random      {:>9.1} ns/row over {} rows",
            rand.as_secs_f64() * 1e9 / pf.len() as f64,
            pf.len()
        );

        // The catch-up figure that stood here timed a conversion loop, called
        // it a tick, and drew a percentage of the frame budget from it. Neither
        // the measurement nor the claim survived review. The real consumer --
        // smoothing, peaks and the waterfall -- is benchmarked against the
        // previous storage, on the same data, in
        // `spectrum::preprocess_consumer_bench`.

        println!("\n  (sink {sink:.3}, so nothing above is optimised away)\n");
    }
}

/// Fixture builders the benchmark shares with the tests.
#[cfg(test)]
mod tests_support {
    /// Rows with realistic structure: a slow spectral tilt plus per-frame
    /// motion, so the delta coder sees something like real material rather than
    /// noise or a constant.
    pub fn bench_rows(frames: usize, bars: usize) -> Vec<Vec<f32>> {
        bench_rows_with_noise(frames, bars, 0.0)
    }

    /// `noise` is the amplitude of a deterministic low-bit dither.
    ///
    /// It matters more than it looks. A smooth fixture is already almost free
    /// to delta-code, so dropping four bits from it saves nothing and the
    /// on-disk comparison flatters v3. Real analyser output is not smooth: its
    /// low bits are quantisation and estimator noise, which is exactly what a
    /// 12-bit grid discards and exactly where the measured saving came from.
    /// The benchmark therefore reports both, and neither is a substitute for
    /// the corpus figure.
    pub fn bench_rows_with_noise(frames: usize, bars: usize, noise: f32) -> Vec<Vec<f32>> {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        (0..frames)
            .map(|f| {
                let t = f as f32 * 0.0007;
                (0..bars)
                    .map(|b| {
                        let x = b as f32 / bars as f32;
                        let tilt = 1.0 - x * 0.8;
                        let motion = (t + x * 9.0).sin() * 0.12;
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let n = ((seed >> 40) as f32 / 8_388_608.0) - 1.0;
                        (tilt * 0.7 + motion + n * noise).clamp(0.0, 1.0)
                    })
                    .collect()
            })
            .collect()
    }

    /// The v3 writer, verbatim, so the on-disk comparison is against what the
    /// shipped format actually produced rather than an estimate.
    pub fn v3_blob_bench(rows: &[Vec<f32>], bars: usize) -> Vec<u8> {
        let count = rows.len() * bars;
        let mut hi = Vec::with_capacity(count);
        let mut lo = Vec::with_capacity(count);
        for row in rows {
            let mut prev: i32 = 0;
            for &v in row {
                let q = (v.clamp(0.0, 1.0) * 65535.0).round() as i32;
                let d = (q - prev) as i16 as i32;
                prev = q;
                let z = ((d << 1) ^ (d >> 31)) as u32 as u16;
                let [b0, b1] = z.to_le_bytes();
                lo.push(b0);
                hi.push(b1);
            }
        }
        let mut payload = hi;
        payload.append(&mut lo);
        let mut blob = Vec::new();
        blob.extend_from_slice(&0x4D53_5033u32.to_le_bytes());
        blob.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(bars as u32).to_le_bytes());
        blob.extend_from_slice(&lz4_flex::compress_prepend_size(&payload));
        blob
    }
}

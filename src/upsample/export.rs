//! Export: a file upsampled to WAV, every bound of the SPEC kept.
//!
//! Two passes over the decoded file, never the whole song in memory:
//! the first finds the exact peak of the upsampled signal, the second
//! writes it, scaled down only when that peak is over full scale, by just
//! enough that it no longer is (SPEC §8, T6 rethought). Integer output may
//! carry TPDF dither drawn from the output's own position, so a stream
//! gives the same bits however it is cut (T7, T8).

use super::{Filter, Keep, Stream};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 32-bit float: the filter's output rounded once.
    F32,
    /// 24-bit integer, with or without TPDF dither.
    I24 { dither: bool },
    /// 16-bit integer, TPDF dithered; `shaped` feeds the error back
    /// through a second-order FIR so its noise moves above 20 kHz.
    I16 { shaped: bool },
}

/// The noise shaper for an output rate: NTF(z) = 1 + c₁z⁻¹ + c₂z⁻², zeros
/// on the unit circle at ±θ. For white error the noise power below
/// ωₐ (20 kHz) is ∫₀^ωₐ 4(cos ω − cos θ)² dω, least at cos θ = sin ωₐ/ωₐ,
/// where it is 4·(½ + sin 2ωₐ/(4ωₐ) − (sin ωₐ/ωₐ)²) times the unshaped.
/// Where that is not below 1 (an output under about 60 kHz: the band
/// fills its Nyquist) there is no shaper: [0, 0].
/// An FIR in the error alone, so stable for any input: with every total
/// error |ε| ≤ 1.5 LSB (½ rounding, 1 dither), |q − x| ≤ 1.5·(1 + |c₁| + |c₂|).
pub fn shaper(rate: u32) -> [f64; 2] {
    let wa = 2.0 * std::f64::consts::PI * 20_000f64.min(0.45 * f64::from(rate)) / f64::from(rate);
    let c = wa.sin() / wa;
    let ratio = 4.0 * (0.5 + (2.0 * wa).sin() / (4.0 * wa) - c * c);
    if ratio < 1.0 { [-2.0 * c, 1.0] } else { [0.0, 0.0] }
}

/// A format's full scale in LSBs, and the most its shaper adds (0 unshaped).
fn scale(format: Format, rate: u32) -> (f64, f64) {
    match format {
        Format::F32 => (1.0, 0.0),
        Format::I24 { .. } => (S24, 0.0),
        Format::I16 { shaped: false } => (32_768.0, 0.0),
        Format::I16 { shaped: true } => {
            let c = shaper(rate);
            (32_768.0, (1.5 * (c[0].abs() + c[1].abs())).ceil())
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub frames_in: u64,
    pub frames_out: u64,
    /// The exact peak of the upsampled signal before any scaling.
    pub peak: f64,
    /// 1 unless the peak was over full scale.
    pub gain: f64,
}

/// 2²³: a 24-bit sample's full scale.
const S24: f64 = 8_388_608.0;

/// `x` four ulps down: absorbs the roundings of a gain and its product.
fn below(mut x: f64) -> f64 {
    for _ in 0..4 {
        x = x.next_down();
    }
    x
}

/// The largest value a scaled sample may reach before it is written.
/// f32: 1. Integers, S the full scale in LSBs: S − 2 − H, so the shaper's
/// H, dither of at most 1 LSB and the rounding after them stay within
/// ±(S − 1).
fn limit(format: Format, rate: u32) -> f64 {
    match scale(format, rate) {
        (s, _) if format == Format::F32 => s,
        (s, h) => (s - 2.0 - h) / s,
    }
}

/// The gain for an exact peak: 1 when it fits, else just under limit/peak.
/// With g ≤ (limit/peak)(1 − 3u) and fl(g·y) ≤ g·|y|(1 + u), every
/// fl(g·y) is below the limit. 0 for a peak that is not a finite number
/// (an export refuses those before it asks).
pub fn gain_for(peak: f64, format: Format, rate: u32) -> f64 {
    let lim = limit(format, rate);
    if !peak.is_finite() {
        0.0
    } else if peak <= lim {
        1.0
    } else {
        below(lim / peak).max(0.0)
    }
}

/// TPDF dither for output `m` of channel `c`: two uniforms from SplitMix64
/// of the position, each on the 2²⁴ midpoints of [−½, ½) (so symmetric
/// about 0, mean exactly 0), summed: in (−1, 1) LSB.
pub fn dither(c: usize, m: u64) -> f64 {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let z = mix(m.wrapping_mul(64).wrapping_add(c as u64) ^ 0x6D6F_6F73_696B_3136);
    let a = ((z >> 40) as f64 + 0.5) / (1u64 << 24) as f64 - 0.5;
    let b = ((z & 0xFF_FFFF) as f64 + 0.5) / (1u64 << 24) as f64 - 0.5;
    a + b
}

/// One scaled output as a 24-bit integer. A value already on the 24-bit
/// grid is written as it is (its error is zero; dither only decorrelates
/// a rounding that happens).
pub fn to_i24(v: f64, c: usize, m: u64, dither_on: bool) -> i32 {
    let t = v * S24;
    let d = if dither_on && t.fract() != 0.0 { dither(c, m) } else { 0.0 };
    (t + d).round() as i32
}

/// 16-bit output, dithered, optionally noise shaped; one per channel.
/// Its state is the last two total errors, so it runs from the first
/// sample on (an export always does).
#[derive(Clone, Default)]
pub struct Quant16 {
    c: [f64; 2],
    e: [f64; 2],
}

impl Quant16 {
    pub fn new(rate: u32, shaped: bool) -> Quant16 {
        Quant16 { c: if shaped { shaper(rate) } else { [0.0; 2] }, e: [0.0; 2] }
    }

    /// q = round(u + d) with u = v·2¹⁵ + c₁ε[n−1] + c₂ε[n−2] and the
    /// total error ε = q − u, so q − v·2¹⁵ = ε[n] + c₁ε[n−1] + c₂ε[n−2]:
    /// the error through NTF, never more than 1.5·(1 + |c₁| + |c₂|).
    pub fn quantize(&mut self, v: f64, ch: usize, m: u64) -> i32 {
        let u = v * 32_768.0 + self.c[0] * self.e[0] + self.c[1] * self.e[1];
        let d = if u.fract() != 0.0 { dither(ch, m) } else { 0.0 };
        let q = (u + d).round();
        self.e = [q - u, self.e[0]];
        q as i32
    }
}

/// What a pass read: frames, channels, and a fingerprint of every decoded
/// sample, so a second pass can tell it read the very same audio.
type Pass = (u64, usize, u64);

/// Every output of the file, per channel in order, to `f(channel, index, y)`.
/// Fails on a sample that is not finite, on a change of rate or channels,
/// and, given `expect` (what a pass before read), on a file that no longer
/// decodes to the same audio. A cancel stops it between any two packets.
fn each_output(
    path: &Path,
    filter: &Filter,
    expect: Option<Pass>,
    cancel: &AtomicBool,
    progress: &AtomicU32,
    mut f: impl FnMut(usize, u64, f64) -> bool,
) -> Result<Pass, String> {
    use std::hash::Hasher;
    let mut print = std::hash::DefaultHasher::new();
    let mut streams: Vec<Stream<&Filter>> = Vec::new();
    let mut counts: Vec<u64> = Vec::new();
    let (mut frames, mut err) = (0u64, None::<String>);
    let (mut col, mut out) = (Vec::new(), Vec::new());
    let stop = AtomicBool::new(false);
    let r = crate::measure::each_block_until(path, &[cancel, &stop], progress, |rate, ch, block| {
        if err.is_some() {
            return;
        }
        if cancel.load(Ordering::Relaxed) {
            err = Some("cancelled".into());
        } else if ch == 0 || rate != filter.rates.from || (!streams.is_empty() && ch != streams.len()) || expect.is_some_and(|(_, c, _)| c != ch) {
            err = Some(format!("the file changes to {rate} Hz, {ch} channels part-way"));
        } else if !block.iter().all(|x| x.is_finite()) {
            err = Some("the file holds samples that are not numbers".into());
        } else if expect.is_some_and(|(n, _, _)| frames + (block.len() / ch) as u64 > n) {
            // Stopped here, not at the end: nothing past the first
            // reading's length is filtered or written.
            err = Some("the file changed between the two readings".into());
        }
        if err.is_some() {
            stop.store(true, Ordering::Relaxed);
            return;
        }
        if streams.is_empty() {
            streams = (0..ch).map(|_| Stream::new(filter, 0)).collect();
            counts = vec![0; ch];
        }
        block.iter().for_each(|x| print.write_u32(x.to_bits()));
        'all: for (c, s) in streams.iter_mut().enumerate() {
            col.clear();
            col.extend(block.iter().skip(c).step_by(ch).map(|&x| f64::from(x)));
            out.clear();
            s.push(&col, &mut out);
            for &y in &out {
                if !f(c, counts[c], y) {
                    err = Some(String::new());
                    stop.store(true, Ordering::Relaxed);
                    break 'all;
                }
                counts[c] += 1;
            }
        }
        frames += (block.len() / ch) as u64;
    });
    if let Some(e) = err {
        return Err(e);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    r?;
    if let Some((n, _, _)) = expect
        && n != frames
    {
        return Err(format!("the file gave {frames} frames this time, {n} before"));
    }
    let print = print.finish();
    if expect.is_some_and(|(_, _, p)| p != print) {
        return Err("the file changed between the two readings".into());
    }
    for (c, s) in streams.iter_mut().enumerate() {
        out.clear();
        s.finish(frames, &mut out);
        for &y in &out {
            if !f(c, counts[c], y) {
                return Err(String::new());
            }
            counts[c] += 1;
        }
    }
    Ok((frames, streams.len(), print))
}

/// A WAVE_FORMAT_EXTENSIBLE header for `frames` frames. An odd number of
/// data bytes is followed by one pad byte, which RIFF counts and the data
/// chunk does not.
fn header(rate: u32, ch: usize, format: Format, frames: u64) -> Result<Vec<u8>, String> {
    let (bytes, float) = match format {
        Format::F32 => (4u16, true),
        Format::I24 { .. } => (3u16, false),
        Format::I16 { .. } => (2u16, false),
    };
    let too_long = || "over 4 GB: too long for a WAV file".to_string();
    let block = bytes as u64 * ch as u64;
    let data = u32::try_from(frames.checked_mul(block).ok_or_else(too_long)?).map_err(|_| too_long())?;
    let riff = (data & 1).checked_add(data).and_then(|d| d.checked_add(4 + 8 + 40 + 8 + 4 + 8)).ok_or_else(too_long)?;
    let mut h = Vec::with_capacity(80);
    h.extend(b"RIFF");
    h.extend(riff.to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(40u32.to_le_bytes());
    h.extend(0xFFFEu16.to_le_bytes());
    h.extend((ch as u16).to_le_bytes());
    h.extend(rate.to_le_bytes());
    h.extend(((rate as u64 * block) as u32).to_le_bytes());
    h.extend((block as u16).to_le_bytes());
    h.extend((bytes * 8).to_le_bytes());
    h.extend(22u16.to_le_bytes());
    h.extend((bytes * 8).to_le_bytes());
    let mask: u32 = match ch {
        1 => 0x4,
        2 => 0x3,
        _ => 0,
    };
    h.extend(mask.to_le_bytes());
    h.extend((if float { 3u32 } else { 1u32 }).to_le_bytes());
    h.extend([0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
    h.extend(b"fact");
    h.extend(4u32.to_le_bytes());
    h.extend((frames.min(u32::MAX as u64) as u32).to_le_bytes());
    h.extend(b"data");
    h.extend(data.to_le_bytes());
    Ok(h)
}

/// A file of this export's own beside the output: created new (never an
/// existing file, so never one linked to another), removed on every way
/// out except a completed rename.
struct Partial(Option<std::path::PathBuf>);

impl Partial {
    fn create(output: &Path) -> Result<(Partial, std::fs::File), String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = output.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        for _ in 0..100 {
            // Short, whatever the output's name: a name that fits its folder
            // must not fail for its temporary file's sake.
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
            let p = dir.join(format!(".{}-{}-{nanos}.moosik-partial", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&p) {
                Ok(f) => return Ok((Partial(Some(p)), f)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", p.display())),
            }
        }
        Err("could not make a temporary file beside the output".into())
    }

    fn publish(mut self, output: &Path) -> Result<(), String> {
        let p = self.0.take().expect("made in create");
        std::fs::rename(&p, output).map_err(|e| {
            let _ = std::fs::remove_file(&p);
            format!("{}: {e}", output.display())
        })
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Upsample `input` through `filter` into a WAV at `output`. Written to a
/// temporary file of its own beside it and renamed only when complete, so
/// a cancel or a failure leaves nothing half-written, and nothing else is
/// ever opened for writing.
pub fn export(input: &Path, output: &Path, filter: &Filter, format: Format, cancel: &AtomicBool, progress: &AtomicU32) -> Result<Report, String> {
    if input.canonicalize().ok().is_some_and(|i| output.canonicalize().ok() == Some(i)) {
        return Err("the output would overwrite the input".into());
    }
    if filter.keep == Keep::Originals && format == (Format::I16 { shaped: true }) && shaper(filter.rates.to()) != [0.0, 0.0] {
        return Err("noise shaping feeds every error forward, so it would move the original samples".into());
    }
    let cancelled = |e: String| if cancel.load(Ordering::Relaxed) { "cancelled".to_string() } else { e };
    // Pass 1: the exact peak.
    let mut peak = 0f64;
    let (frames_in, ch, print) = each_output(input, filter, None, cancel, progress, |_, _, y| {
        peak = peak.max(y.abs());
        y.is_finite()
    })
    .map_err(|e| if e.is_empty() { "the upsampled signal is not finite".to_string() } else { cancelled(e) })?;
    if ch == 0 {
        return Err("no audio in the file".into());
    }
    if !peak.is_finite() {
        return Err("the upsampled signal is not finite".into());
    }
    let out_rate = filter.rates.to();
    let g = gain_for(peak, format, out_rate);
    let lim = limit(format, out_rate);
    let full = scale(format, out_rate).0;
    let frames_out = filter.outputs_for(frames_in);

    // Pass 2: per channel in order; buffered by frame and written in order.
    let (partial, file) = Partial::create(output)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    w.write_all(&header(out_rate, ch, format, frames_out)?).map_err(|e| e.to_string())?;
    // Channels arrive block by block, each in order: hold each until
    // every channel has its sample for that frame.
    let mut pending: Vec<std::collections::VecDeque<f64>> = vec![Default::default(); ch];
    let mut written = 0u64;
    let mut fail: Option<String> = None;
    let mut bytes = Vec::with_capacity(1 << 16);
    let mut q16: Vec<Quant16> = match format {
        Format::I16 { shaped } => vec![Quant16::new(out_rate, shaped); ch],
        _ => Vec::new(),
    };
    let mut flush = |pending: &mut Vec<std::collections::VecDeque<f64>>, written: &mut u64| -> Result<(), String> {
        bytes.clear();
        while pending.iter().all(|p| !p.is_empty()) {
            for (c, p) in pending.iter_mut().enumerate() {
                let y = p.pop_front().unwrap_or(0.0);
                let v = if g == 1.0 { y } else { g * y };
                // Proven above; checked anyway, so nothing out of range is
                // ever written (and `!(…)` fails on anything not finite).
                if !(v.abs() <= lim) {
                    return Err(format!("sample {written} channel {c} is {v} over the limit"));
                }
                let int = match format {
                    Format::F32 => {
                        bytes.extend((v as f32).to_le_bytes());
                        None
                    }
                    Format::I24 { dither } => Some(to_i24(v, c, *written, dither)),
                    Format::I16 { .. } => Some(q16[c].quantize(v, c, *written)),
                };
                if let Some(q) = int {
                    if f64::from(q).abs() > full - 1.0 {
                        return Err(format!("sample {written} channel {c} quantized to {q}"));
                    }
                    let b = q.to_le_bytes();
                    bytes.extend(if full == S24 { &b[..3] } else { &b[..2] });
                }
            }
            *written += 1;
        }
        w.write_all(&bytes).map_err(|e| e.to_string())
    };
    let pass2 = each_output(input, filter, Some((frames_in, ch, print)), cancel, progress, |c, _, y| {
        pending[c].push_back(y);
        if c + 1 == ch
            && let Err(e) = flush(&mut pending, &mut written)
        {
            fail = Some(e);
            return false;
        }
        true
    });
    if let Some(e) = fail {
        return Err(e);
    }
    pass2.map_err(cancelled)?;
    flush(&mut pending, &mut written)?;
    drop(flush);
    if written != frames_out || pending.iter().any(|p| !p.is_empty()) {
        return Err(format!("wrote {written} frames, expected {frames_out}"));
    }
    let data = frames_out * ch as u64 * match format {
        Format::F32 => 4,
        Format::I24 { .. } => 3,
        Format::I16 { .. } => 2,
    };
    if data % 2 == 1 {
        w.write_all(&[0]).map_err(|e| e.to_string())?;
    }
    let file = w.into_inner().map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    partial.publish(output)?;
    Ok(Report { frames_in, frames_out, peak, gain: g })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::upsample::{Keep, Rates};

    fn wav16(path: &Path, rate: u32, ch: &[Vec<i16>]) {
        let n = ch[0].len();
        let mut audio = Vec::new();
        for i in 0..n {
            for c in ch {
                audio.extend(c[i].to_le_bytes());
            }
        }
        let k = ch.len() as u32;
        let mut d = Vec::new();
        d.extend(b"RIFF");
        d.extend((36 + audio.len() as u32).to_le_bytes());
        d.extend(b"WAVEfmt ");
        d.extend(16u32.to_le_bytes());
        d.extend(1u16.to_le_bytes());
        d.extend((k as u16).to_le_bytes());
        d.extend(rate.to_le_bytes());
        d.extend((rate * 2 * k).to_le_bytes());
        d.extend(((2 * k) as u16).to_le_bytes());
        d.extend(16u16.to_le_bytes());
        d.extend(b"data");
        d.extend((audio.len() as u32).to_le_bytes());
        d.extend(audio);
        std::fs::write(path, d).unwrap();
    }

    /// The file read back through the app's own decoder, per channel.
    fn read(path: &Path) -> (u32, Vec<Vec<f32>>) {
        let (mut rate, mut chans) = (0, Vec::<Vec<f32>>::new());
        crate::measure::each_block(path, &AtomicBool::new(false), &AtomicU32::new(0), |r, ch, b| {
            rate = r;
            chans.resize(ch, Vec::new());
            for (i, x) in b.iter().enumerate() {
                chans[i % ch].push(*x);
            }
        })
        .unwrap();
        (rate, chans)
    }

    fn dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("moosik-upexport-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Temporary files of an export left in `d`.
    fn leftovers(d: &Path) -> usize {
        std::fs::read_dir(d).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".moosik-partial")).count()
    }

    /// A 32-bit float WAV, mono.
    fn wav_f32(path: &Path, rate: u32, x: &[f32]) {
        let data = (x.len() * 4) as u32;
        let mut w = Vec::new();
        w.extend(b"RIFF");
        w.extend((36 + data).to_le_bytes());
        w.extend(b"WAVEfmt ");
        w.extend(16u32.to_le_bytes());
        w.extend(3u16.to_le_bytes());
        w.extend(1u16.to_le_bytes());
        w.extend(rate.to_le_bytes());
        w.extend((rate * 4).to_le_bytes());
        w.extend(4u16.to_le_bytes());
        w.extend(32u16.to_le_bytes());
        w.extend(b"data");
        w.extend(data.to_le_bytes());
        for v in x {
            w.extend(v.to_le_bytes());
        }
        std::fs::write(path, w).unwrap();
    }

    fn noise(n: usize, seed: u64, amp: f64) -> Vec<i16> {
        (0..n as u64).map(|i| (dither(seed as usize, i) * 0.5 * amp * 32767.0).round() as i16).collect()
    }

    #[test]
    fn a_gain_keeps_every_rounded_product_under_the_limit() {
        for format in [Format::F32, Format::I24 { dither: true }, Format::I16 { shaped: false }, Format::I16 { shaped: true }] {
            let lim = limit(format, 88_200);
            for k in 0..200_000u64 {
                // Peaks just over the limit, and far over it.
                let peak = lim * (1.0 + (k as f64 + 1.0) * if k % 2 == 0 { 1e-15 } else { 1e-5 });
                let g = gain_for(peak, format, 88_200);
                assert!(g < 1.0);
                assert!((g * peak).abs() <= lim, "peak {peak:e}");
                assert!((g * -peak).abs() <= lim);
            }
            assert_eq!(gain_for(lim, format, 88_200), 1.0);
        }
    }

    #[test]
    fn dither_is_triangular_on_minus_one_to_one() {
        let n = 400_000u64;
        let xs: Vec<f64> = (0..n).map(|m| dither(1, m)).collect();
        assert!(xs.iter().all(|x| x.abs() < 1.0));
        // Gemini r1's position, which gave exactly −1 before.
        assert!(dither(0, 26_562_030_595_176_001).abs() < 1.0);
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| x * x).sum::<f64>() / n as f64;
        // TPDF on (−1, 1): mean 0, variance 1/6.
        assert!(mean.abs() < 5e-3, "{mean}");
        assert!((var - 1.0 / 6.0).abs() < 2e-3, "{var}");
        // Same position, same value; channels differ.
        assert_eq!(dither(0, 12345), dither(0, 12345));
        assert_ne!(dither(0, 12345), dither(1, 12345));
    }

    #[test]
    fn an_export_is_the_offline_render_and_keeps_the_originals() {
        let d = dir("f32");
        let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
        let chans = [noise(9001, 3, 0.5), noise(9001, 4, 0.25)];
        wav16(&inp, 44_100, &chans);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Originals).unwrap();
        let r = export(&inp, &out, &f, Format::F32, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        assert_eq!(r.gain, 1.0);
        assert_eq!(r.frames_out, 18_002);
        let (rate, got) = read(&out);
        assert_eq!(rate, 88_200);
        for (c, x) in chans.iter().enumerate() {
            let x: Vec<f64> = x.iter().map(|&s| f64::from(s) / 32768.0).collect();
            let want: Vec<f32> = f.render(&x).iter().map(|&y| y as f32).collect();
            assert_eq!(got[c], want, "channel {c}");
            for (i, s) in x.iter().enumerate() {
                assert_eq!(got[c][2 * i].to_bits(), (*s as f32).to_bits(), "original {i}");
            }
        }
        // Twice, the same bytes.
        let first = std::fs::read(&out).unwrap();
        export(&inp, &out, &f, Format::F32, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), first);
        assert_eq!(leftovers(&d), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_loud_file_is_scaled_to_exactly_full_scale_and_never_clips() {
        let d = dir("loud");
        let inp = d.join("in.wav");
        // Full-scale ±1 every 3 samples: its peaks between samples overshoot.
        let x: Vec<i16> = (0..6000).map(|i| if (i / 3) % 2 == 0 { 32767 } else { -32768 }).collect();
        wav16(&inp, 44_100, &[x.clone()]);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        let xf: Vec<f64> = x.iter().map(|&s| f64::from(s) / 32768.0).collect();
        let y = f.render(&xf);
        let peak = y.iter().fold(0f64, |a, v| a.max(v.abs()));
        assert!(peak > 1.0, "{peak}");
        for format in [Format::F32, Format::I24 { dither: true }, Format::I24 { dither: false }, Format::I16 { shaped: true }] {
            let out = d.join(format!("{format:?}.wav").replace(['{', '}', ' ', ':'], ""));
            let r = export(&inp, &out, &f, format, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
            assert_eq!(r.peak, peak);
            assert!(r.gain < 1.0);
            let (_, got) = read(&out);
            let top = got[0].iter().fold(0f32, |a, v| a.max(v.abs()));
            assert!(top <= 1.0, "{format:?}: {top}");
            if let Format::I24 { dither } = format {
                // Every sample is what the proof says it is, none clamped.
                let bytes = std::fs::read(&out).unwrap();
                let data = &bytes[bytes.len() - y.len() * 3..];
                for (m, v) in y.iter().enumerate() {
                    let b = &data[3 * m..3 * m + 3];
                    let s = i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8;
                    let want = to_i24(r.gain * v, 0, m as u64, dither);
                    assert_eq!(s, want, "sample {m}");
                    assert!(want.abs() < (1 << 23));
                }
                // Scaled just enough: the peak lands within 2 LSB of the top.
                assert!(r.gain * peak * S24 > S24 - 2.0 - 1e-6);
            } else if format == Format::F32 {
                assert!(r.gain * peak > 1.0 - 1e-15);
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Codex and Gemini r1: a sample that is not a number fails the export,
    /// whatever the format, and leaves nothing.
    #[test]
    fn a_nan_in_the_file_fails_the_export() {
        let d = dir("nan");
        let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
        let mut x = vec![0.25f32; 128];
        x[64] = f32::NAN;
        wav_f32(&inp, 44_100, &x);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        for fmt in [Format::F32, Format::I24 { dither: true }, Format::I16 { shaped: true }] {
            let r = export(&inp, &out, &f, fmt, &AtomicBool::new(false), &AtomicU32::new(0));
            assert!(r.is_err(), "{fmt:?}");
            assert!(!out.exists());
        }
        assert_eq!(leftovers(&d), 0);
        assert_eq!(gain_for(f64::INFINITY, Format::F32, 88_200), 0.0);
        assert_eq!(gain_for(f64::NAN, Format::F32, 88_200), 0.0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Codex r2: two readings of the same shape but other audio (the file
    /// swapped between the passes) are told apart.
    #[test]
    fn a_file_that_changes_between_the_readings_fails() {
        let d = dir("swap");
        let (a, b) = (d.join("a.wav"), d.join("b.wav"));
        wav16(&a, 44_100, &[noise(2000, 3, 0.9)]);
        wav16(&b, 44_100, &[noise(2000, 4, 0.1)]);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        let (never, p) = (AtomicBool::new(false), AtomicU32::new(0));
        let first = each_output(&a, &f, None, &never, &p, |_, _, _| true).unwrap();
        assert!(each_output(&a, &f, Some(first), &never, &p, |_, _, _| true).is_ok());
        let e = each_output(&b, &f, Some(first), &never, &p, |_, _, _| true).unwrap_err();
        assert!(e.contains("changed"), "{e}");
        // Codex r3: a longer file the second time stops at the first's
        // length, not at its own end.
        let c = d.join("c.wav");
        wav16(&c, 44_100, &[noise(400_000, 6, 0.1)]);
        let mut made = 0;
        let e = each_output(&c, &f, Some(first), &never, &p, |_, _, _| {
            made += 1;
            true
        })
        .unwrap_err();
        assert!(e.contains("changed") && made < 3 * 2000, "{e}, {made}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Codex r2: an output name that fits its folder exports, however long.
    #[test]
    fn a_long_output_name_exports() {
        let d = dir("long");
        let inp = d.join("in.wav");
        wav16(&inp, 44_100, &[noise(500, 5, 0.5)]);
        let out = d.join(format!("{}.wav", "n".repeat(230)));
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        export(&inp, &out, &f, Format::F32, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        assert!(out.exists());
        assert_eq!(leftovers(&d), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Codex r1: a file beside the output named as the old temporary was
    /// (here, a hard link to the input) is never opened, let alone cut.
    #[test]
    fn nothing_beside_the_output_is_ever_written() {
        let d = dir("beside");
        let (inp, out) = (d.join("take.wav"), d.join("take-up.wav"));
        wav16(&inp, 44_100, &[noise(3000, 2, 0.5)]);
        let before = std::fs::read(&inp).unwrap();
        let _ = std::fs::hard_link(&inp, d.join("take-up.partial"));
        std::fs::write(d.join("sentinel.partial"), b"keep me").unwrap();
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        export(&inp, &out, &f, Format::I24 { dither: true }, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        assert_eq!(std::fs::read(&inp).unwrap(), before);
        assert_eq!(std::fs::read(d.join("sentinel.partial")).unwrap(), b"keep me");
        assert_eq!(leftovers(&d), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Codex r1: 24-bit mono at 44.1 → 48 kHz, 100 frames in, 109 out:
    /// 327 data bytes, then a pad byte that RIFF counts and data does not.
    #[test]
    fn an_odd_data_chunk_is_padded() {
        let d = dir("pad");
        let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
        wav16(&inp, 44_100, &[noise(100, 5, 0.5)]);
        let f = Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap();
        let r = export(&inp, &out, &f, Format::I24 { dither: false }, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        assert_eq!(r.frames_out, 109);
        let b = std::fs::read(&out).unwrap();
        let riff = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let data = u32::from_le_bytes(b[b.len() - 328 - 4..b.len() - 328].try_into().unwrap()) as usize;
        assert_eq!(data, 327);
        assert_eq!(b.len(), riff + 8);
        assert_eq!(*b.last().unwrap(), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Gemini r1: shaping would move originals; with them kept it is refused.
    #[test]
    fn shaping_is_not_offered_with_the_originals_kept() {
        let d = dir("shape-orig");
        let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
        wav16(&inp, 44_100, &[noise(500, 6, 0.5)]);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Originals).unwrap();
        assert!(export(&inp, &out, &f, Format::I16 { shaped: true }, &AtomicBool::new(false), &AtomicU32::new(0)).is_err());
        // Unshaped 16-bit keeps every 16-bit original exactly.
        let x = noise(500, 6, 0.5);
        export(&inp, &out, &f, Format::I16 { shaped: false }, &AtomicBool::new(false), &AtomicU32::new(0)).unwrap();
        let b = std::fs::read(&out).unwrap();
        let data = &b[b.len() - 2 * 1000..];
        for (i, &s) in x.iter().enumerate() {
            assert_eq!(i16::from_le_bytes([data[4 * i], data[4 * i + 1]]), s, "original {i}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_cancelled_export_leaves_nothing() {
        let d = dir("cancel");
        let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
        wav16(&inp, 44_100, &[noise(5000, 1, 0.5)]);
        let f = Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap();
        assert!(export(&inp, &out, &f, Format::F32, &AtomicBool::new(true), &AtomicU32::new(0)).is_err());
        assert!(!out.exists());
        assert_eq!(leftovers(&d), 0);
        assert!(export(&inp, &inp, &f, Format::F32, &AtomicBool::new(false), &AtomicU32::new(0)).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod shaping_tests {
    use super::*;
    use rustfft::{num_complex::Complex, FftPlanner};

    /// Error power below and above 20 kHz of a quantized quiet sine.
    fn bands(rate: u32, shaped: bool) -> (f64, f64, f64) {
        let n = 1 << 16;
        let c = shaper(rate);
        let bound = 1.5 * (1.0 + c[0].abs() + c[1].abs());
        let mut q = Quant16::new(rate, shaped);
        let mut worst = 0f64;
        let mut e: Vec<Complex<f64>> = (0..n)
            .map(|m| {
                let v = 0.001 * (2.0 * std::f64::consts::PI * 1000.0 * m as f64 / f64::from(rate)).sin() + 0.3 * (0.37 * m as f64).sin() * 1e-4;
                let err = f64::from(q.quantize(v, 0, m as u64)) - v * 32_768.0;
                worst = worst.max(err.abs());
                Complex::new(err, 0.0)
            })
            .collect();
        if shaped {
            assert!(worst <= bound, "{worst} > {bound}");
        } else {
            assert!(worst <= 1.5);
        }
        FftPlanner::new().plan_fft_forward(n).process(&mut e);
        let k20 = (20_000.0 * n as f64 / f64::from(rate)) as usize;
        let lo: f64 = e[1..k20].iter().map(|z| z.norm_sqr()).sum();
        let hi: f64 = e[k20..n / 2].iter().map(|z| z.norm_sqr()).sum();
        (lo, hi, worst)
    }

    #[test]
    fn shaping_moves_the_noise_above_20_khz_and_stays_bounded() {
        assert_eq!(shaper(48_000), [0.0, 0.0], "nothing to gain at 48 kHz");
        for rate in [88_200, 96_000, 176_400, 192_000, 352_800] {
            let (lo0, _, _) = bands(rate, false);
            let (lo1, hi1, worst) = bands(rate, true);
            let gain_db = 10.0 * (lo0 / lo1).log10();
            println!("{rate}: audible noise {gain_db:.1} dB lower, worst error {worst:.2} LSB, above 20 kHz {:.1}x", hi1 / lo1);
            assert!(gain_db > 3.0, "{rate}: {gain_db}");
        }
    }
}

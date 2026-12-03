//! Dumps of the outputs the 1.6.3 performance work has to leave unchanged,
//! for comparing two builds of this crate against each other:
//!
//!   MOOSIK_V163_DUMP=<empty folder> cargo test --release v163_dump -- --ignored --test-threads=1
//!
//! once on a v1.6.2 build and once on the candidate, then compare the folders
//! (`diff -r`, leaving out `timing.txt`). Each build writes what it computes
//! through the production entry points: the candidate is never its own oracle.
//!
//! Floats go out through `{:?}`, which round-trips every finite value and the
//! sign of zero exactly. Large planes go out as a length and an FNV-1a hash of
//! their bytes.
//!
//! Inputs, read only: song1 (a 216 s 48 kHz FLAC), the real HP planes the 1.6.2
//! acceptance stored for it, a DSD64 track, and the installed chord model.

use std::fmt::Debug;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::Instant;

use crate::spectrum::cache::{self, PreFrames};
use crate::spectrum::wholetrack::{column_max, rasterize, Pyramid, View};

const SONG1: &str = r"C:\Users\PC\Documents\ASYN\Audio Archive\Vocaloid\01_02_退廃的人生讃歌.flac";
const REFS: &str = r"C:\Users\PC\Programming\moosik-v160-home\notes-162-analysis\refs_r8t_N";
const DSF: &str = r"C:\Users\PC\AppData\Roaming\nicotine\downloads\SACD DSF\01 - Hotel California (2022 SACD).dsf";

fn out() -> PathBuf {
    let d = PathBuf::from(std::env::var("MOOSIK_V163_DUMP").expect("set MOOSIK_V163_DUMP to an output folder"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn put(name: &str, bytes: &[u8]) {
    fs::write(out().join(name), bytes).unwrap();
}

fn put_dbg(name: &str, v: &impl Debug) {
    put(name, format!("{v:#?}\n").as_bytes());
}

fn timing(line: String) {
    use std::io::Write;
    let mut f = fs::OpenOptions::new().create(true).append(true).open(out().join("timing.txt")).unwrap();
    writeln!(f, "{line}").unwrap();
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
    let (mut h, mut n) = (0xcbf2_9ce4_8422_2325u64, 0usize);
    for b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        n += 1;
    }
    format!("{n} bytes fnv1a64 {h:016x}\n")
}

fn codes(p: &PreFrames) -> Vec<u16> {
    (0..p.len()).flat_map(|f| p.row(f).unwrap().to_vec()).collect()
}

fn real_plane(name: &str) -> PreFrames {
    let b = fs::read(Path::new(REFS).join(format!("G_{name}.u16"))).unwrap();
    let c: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let frames = c.len() / 1024;
    PreFrames::from_v4_codes(c, frames, 1024)
}

fn synthetic(frames: usize, bars: usize, seed: u64) -> PreFrames {
    let mut s = seed;
    let c = (0..frames * bars)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            match s >> 61 {
                0 => 0,
                1 => 4095,
                _ => ((s >> 40) & 4095) as u16,
            }
        })
        .collect();
    PreFrames::from_v4_codes(c, frames, bars)
}

fn planes() -> Vec<(String, PreFrames)> {
    let mut v: Vec<(String, PreFrames)> = ["mix", "left", "right"].iter().map(|n| (n.to_string(), real_plane(n))).collect();
    for (i, &(f, b)) in [(1usize, 1usize), (1, 2), (3, 5), (7, 1023), (64, 1024), (5, 2), (2051, 211)].iter().enumerate() {
        v.push((format!("syn{f}x{b}"), synthetic(f, b, 0x5EED + i as u64)));
    }
    v
}

/// V4 through the save and load entries: bytes written, codes read back, the
/// bytes a rewrite of what was read produces, and the per-bar peaks.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and the local song1 references"]
fn v163_dump_cache() {
    let dir = out().join("tmp_cache");
    fs::create_dir_all(&dir).unwrap();
    for (tag, p) in planes() {
        let t = Instant::now();
        let raw = p.to_bytes_as(b"moosik-analysis/1;v163-dump", None, false);
        let enc = t.elapsed();
        put(&format!("v4_{tag}.hash"), fnv(raw.iter().copied()).as_bytes());
        if raw.len() < 4096 {
            put(&format!("v4_{tag}.bin"), &raw);
        }
        let path = dir.join(format!("{tag}.v4"));
        cache::write_atomic(&path, &raw).unwrap();
        let t = Instant::now();
        let (back, record) = cache::read_with_record(&path, p.bars(), p.bars()).unwrap();
        let dec = t.elapsed();
        assert_eq!(codes(&back), codes(&p), "{tag} did not read back");
        put(&format!("v4_{tag}.read"), format!("{:?} {} x {} {}", record, back.len(), back.bars(), fnv(codes(&back).iter().flat_map(|c| c.to_le_bytes()))).as_bytes());
        let again = back.to_bytes_as(b"moosik-analysis/1;v163-dump", None, false);
        assert_eq!(again, raw, "{tag} rewrite differs");
        let t = Instant::now();
        let peak = p.peak_per_bar();
        let pk = t.elapsed();
        put(&format!("peak_{tag}.txt"), fnv(peak.iter().flat_map(|v| v.to_bits().to_le_bytes())).as_bytes());
        timing(format!("cache {tag}: to_bytes_as(v4) {:.2} ms, read_with_record {:.2} ms, peak_per_bar {:.2} ms", enc.as_secs_f64() * 1e3, dec.as_secs_f64() * 1e3, pk.as_secs_f64() * 1e3));
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// V5 as the writer makes it (Mix alone, L and R against Mix, small and odd
/// shapes), and what the reader makes of it and of fixed damaged copies:
/// truncated, and with single bytes flipped in the header, tables and body.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and the local song1 references"]
fn v163_dump_v5() {
    let rec = b"moosik-analysis/1;v163-dump";
    let mut cases: Vec<(String, PreFrames, Option<PreFrames>)> = vec![
        ("mix".into(), real_plane("mix"), None),
        ("left_ref".into(), real_plane("left"), Some(real_plane("mix"))),
        ("right_ref".into(), real_plane("right"), Some(real_plane("mix"))),
    ];
    for (i, &(f, b)) in [(1usize, 1usize), (3, 5), (7, 1023), (64, 1024), (2051, 211), (300, 1023)].iter().enumerate() {
        cases.push((format!("syn{f}x{b}"), synthetic(f, b, 0xF5 + i as u64), None));
        cases.push((format!("syn{f}x{b}_ref"), synthetic(f, b, 0xA5 + i as u64), Some(synthetic(f, b, 0xF5 + i as u64))));
    }
    let read = |raw: &[u8], bars: usize, r: Option<&PreFrames>| match cache::decode_with_reference(raw, bars, bars, cache::Limits::default(), r) {
        Ok(p) => format!("ok {} x {} {}", p.len(), p.bars(), fnv(codes(&p).iter().flat_map(|c| c.to_le_bytes()))),
        Err(e) => format!("err {e:?}\n"),
    };
    for (tag, p, r) in &cases {
        let t = Instant::now();
        let Some(raw) = p.to_v5_with(rec, r.as_ref()) else {
            put(&format!("v5_{tag}.txt"), b"writer declined\n");
            continue;
        };
        let enc = t.elapsed();
        put(&format!("v5_{tag}.hash"), fnv(raw.iter().copied()).as_bytes());
        fs::create_dir_all(out().join("v5_files")).unwrap();
        fs::write(out().join("v5_files").join(format!("{tag}.v5")), &raw).unwrap();
        let t = Instant::now();
        let mut s = read(&raw, p.bars(), r.as_ref());
        let dec = t.elapsed();
        let n = raw.len();
        let mut damaged: Vec<(String, Vec<u8>)> = [n - 1, n / 2, 40, 24].iter().filter(|&&k| k < n).map(|&k| (format!("cut{k}"), raw[..k].to_vec())).collect();
        for at in [12usize, 30, 40, 48, 64, 100, 300, 1000, n / 3, n - 2] {
            if at < n {
                let mut d = raw.clone();
                d[at] ^= 0x5A;
                damaged.push((format!("flip{at}"), d));
            }
        }
        for (what, d) in &damaged {
            s += &format!("{what}: {}", read(d, p.bars(), r.as_ref()));
        }
        put(&format!("v5_{tag}.txt"), s.as_bytes());
        timing(format!("v5 {tag}: to_v5_with {:.1} ms, decode {:.1} ms", enc.as_secs_f64() * 1e3, dec.as_secs_f64() * 1e3));
    }
}

/// The overview's pyramid, columns and raster on the real planes and a
/// synthetic one, with full and partial data bars.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and the local song1 references"]
fn v163_dump_wholetrack() {
    let no = AtomicBool::new(false);
    for (tag, p) in planes().into_iter().filter(|(t, _)| t == "mix" || t == "left" || t.starts_with("syn2051")) {
        let (frames, bars) = (p.len(), p.bars());
        for data_bars in [bars, bars * 7 / 8] {
            let t = Instant::now();
            let py = Pyramid::build(&p, data_bars, &no).unwrap();
            let build = t.elapsed();
            // Every aligned block of every level, through the public reader.
            let mut all = Vec::new();
            let mut o = vec![0u16; data_bars.min(bars)];
            let mut size = 4usize;
            while size < 2 * frames {
                for b in 0..frames.div_ceil(size) {
                    py.column_max(&p, (b * size, ((b + 1) * size).min(frames)), &mut o);
                    all.extend(o.iter().flat_map(|c| c.to_le_bytes()));
                }
                size *= 2;
            }
            put(&format!("pyr_{tag}_{data_bars}.txt"), fnv(all).as_bytes());
            let mut cols = Vec::new();
            let mut s = 0x0C01u64;
            for _ in 0..300 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = (s >> 20) as usize % frames;
                let w = [1usize, 2, 3, 5, 17, 300, 4097, frames][(s >> 50) as usize % 8];
                let sp = (a, (a + w).min(frames));
                let mut o = vec![0u16; data_bars.min(bars)];
                py.column_max(&p, sp, &mut o);
                cols.extend(o.iter().flat_map(|c| c.to_le_bytes()));
                column_max(&p, sp, &mut o);
                cols.extend(o.iter().flat_map(|c| c.to_le_bytes()));
            }
            put(&format!("cols_{tag}_{data_bars}.txt"), fnv(cols).as_bytes());
            let (f, b) = (frames as f64, bars as f64);
            let views = [
                View::full(frames, bars),
                View { t0: f * 0.31, t1: f * 0.37, b0: b * 0.1, b1: b * 0.6 },
                View { t0: 100.5, t1: 140.25, b0: 3.5, b1: 40.0 },
                View { t0: -f * 0.1, t1: f * 1.2, b0: -2.0, b1: b + 9.0 },
            ];
            let mut ras = String::new();
            let t = Instant::now();
            for (i, v) in views.iter().enumerate() {
                for &(w, h) in &[(4096usize, 48usize), (1917, 333), (31, 7)] {
                    let r = rasterize(&p, *v, w, h, data_bars, &no).unwrap();
                    ras += &format!("view{i} {w}x{h} max_block {:?} {}", r.max_block, fnv(r.codes.iter().flat_map(|c| c.to_le_bytes())));
                }
            }
            let raster = t.elapsed();
            put(&format!("raster_{tag}_{data_bars}.txt"), ras.as_bytes());
            timing(format!("wholetrack {tag}/{data_bars}: Pyramid::build {:.2} ms, 12 rasters {:.2} ms", build.as_secs_f64() * 1e3, raster.as_secs_f64() * 1e3));
        }
    }
}

/// Chords and beats/sections through their production entries on song1, each
/// alone and then both at once, as the player starts them.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP, song1 and the installed chord model"]
fn v163_dump_chords_beats() {
    let model_dir = PathBuf::from(std::env::var("USERPROFILE").unwrap()).join(r".moosik\models\chords-lv-chordia-1.1.0");
    let model = crate::chords::Model::load(&model_dir).unwrap();
    let song = Path::new(SONG1);
    let no = AtomicBool::new(false);
    let fresh = |n: &str| {
        let d = out().join(n);
        let _ = fs::remove_dir_all(&d);
        d
    };
    let t = Instant::now();
    let chords = crate::chords::analyze(&model, song, &fresh("tmp_chords"), &no).unwrap();
    let tc = t.elapsed();
    let t = Instant::now();
    let beats = crate::beats::analyze(song, &fresh("tmp_beats"), &no).unwrap();
    let tb = t.elapsed();
    put_dbg("chords_song1.txt", &chords);
    put_dbg("beats_song1.txt", &beats);
    let t = Instant::now();
    let (c2, b2) = std::thread::scope(|s| {
        let c = s.spawn(|| crate::chords::analyze(&model, song, &fresh("tmp_chords2"), &no).unwrap());
        let b = s.spawn(|| crate::beats::analyze(song, &fresh("tmp_beats2"), &no).unwrap());
        (c.join().unwrap(), b.join().unwrap())
    });
    let both = t.elapsed();
    assert_eq!((c2, b2), (chords, beats), "running together changed a result");
    timing(format!("song1: chords::analyze {:.0} ms, beats::analyze {:.0} ms, both at once {:.0} ms", tc.as_secs_f64() * 1e3, tb.as_secs_f64() * 1e3, both.as_secs_f64() * 1e3));
    for d in ["tmp_chords", "tmp_beats", "tmp_chords2", "tmp_beats2"] {
        let _ = fs::remove_dir_all(out().join(d));
    }
}

/// The measurement report and the long-term spectrum of song1.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_dump_measure() {
    let (no, progress) = (AtomicBool::new(false), AtomicU32::new(0));
    let t = Instant::now();
    let report = crate::measure::measure(Path::new(SONG1), &no, &progress).unwrap();
    let tm = t.elapsed();
    put_dbg("measure_song1.txt", &report);
    let t = Instant::now();
    let ltas = crate::measure::ltas(Path::new(SONG1), &no, &progress).unwrap();
    let tl = t.elapsed();
    put_dbg("ltas_song1.txt", &ltas);
    timing(format!("song1: measure {:.0} ms, ltas {:.0} ms", tm.as_secs_f64() * 1e3, tl.as_secs_f64() * 1e3));
}

/// A native DSD64 file decimated to both analysis rates: the first 30 s, and
/// 10 s after a seek back into the middle.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and the local DSF"]
fn v163_dump_dsd() {
    for rate in [88_200u32, 176_400] {
        let t = Instant::now();
        let mut src = crate::dsd::decimate::open_pcm_source(Path::new(DSF), rate).unwrap();
        let n = 30 * src.out_rate() as usize * src.channels();
        let head: Vec<f32> = src.by_ref().take(n).collect();
        let th = t.elapsed();
        src.seek_to_time(std::time::Duration::from_millis(61_234)).unwrap();
        let after: Vec<f32> = src.by_ref().take(n / 3).collect();
        put(
            &format!("dsd_{rate}.txt"),
            format!("out_rate {} channels {}\nhead {}seek {}", src.out_rate(), src.channels(), fnv(head.iter().flat_map(|v| v.to_bits().to_le_bytes())), fnv(after.iter().flat_map(|v| v.to_bits().to_le_bytes()))).as_bytes(),
        );
        timing(format!("dsd -> {rate}: open + first 30 s {:.0} ms", th.as_secs_f64() * 1e3));
    }
}

/// Room correction through the playback path (`EqSource`) on song1's first
/// 20 s: a full-length stereo response, a short mono one recorded at another
/// rate (resampled), the EQ and crossfeed around it, a left-only signal, a
/// mono stream, and responses switched, removed and put back mid-stream.
#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_dump_fir() {
    use crate::spectrum::eq::{BandKind, EqBand, EqSource, EqState};
    use crate::spectrum::fir::{Fir, MAX_TAPS};
    use std::sync::{Arc, Mutex};
    let (no, progress) = (AtomicBool::new(false), AtomicU32::new(0));
    let (mut rate, mut ch, mut pcm) = (0u32, 0usize, Vec::<f32>::new());
    crate::measure::each_block(Path::new(SONG1), &no, &progress, |r, c, s| {
        (rate, ch) = (r, c);
        if pcm.len() < 20 * r as usize * c {
            pcm.extend_from_slice(s);
        }
    })
    .unwrap();
    pcm.truncate(20 * rate as usize * ch);
    assert_eq!((rate, ch), (48_000, 2));
    let ir = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if i == 0 { 0.6 } else { noise * 0.05 * (-(i as f32) / (len as f32 / 6.0)).exp() }
            })
            .collect()
    };
    let long = Arc::new(Fir { name: "long".into(), rate: 48_000, taps: vec![ir(MAX_TAPS, 1), ir(MAX_TAPS, 2)] });
    let short = Arc::new(Fir { name: "short".into(), rate: 44_100, taps: vec![ir(3001, 3)] });
    let bands = vec![
        EqBand { freq: 80.0, gain_db: 4.0, q: 0.7, kind: BandKind::LowShelf, enabled: true },
        EqBand { freq: 3000.0, gain_db: -3.0, q: 2.0, kind: BandKind::Peaking, enabled: true },
    ];
    let left_only: Vec<f32> = pcm.chunks_exact(2).flat_map(|f| [f[0], 0.0]).collect();
    let mono: Vec<f32> = pcm.chunks_exact(2).map(|f| (f[0] + f[1]) * 0.5).collect();
    // (name, channels, input, starting state, switches: (at sample, response))
    type Switch = (usize, Option<Arc<Fir>>);
    let runs: Vec<(&str, u16, &[f32], EqState, Vec<Switch>)> = vec![
        ("long_stereo", 2, &pcm, EqState { fir: Some(long.clone()), enabled: false, ..EqState::new() }, vec![]),
        ("short_resampled_eq", 2, &pcm, EqState { fir: Some(short.clone()), bands: bands.clone(), preamp_db: -4.0, ..EqState::new() }, vec![]),
        ("long_crossfeed", 2, &pcm, EqState { fir: Some(long.clone()), crossfeed: Some((700.0, -6.0)), enabled: false, ..EqState::new() }, vec![]),
        ("long_left_only", 2, &left_only, EqState { fir: Some(long.clone()), enabled: false, ..EqState::new() }, vec![]),
        ("long_mono_stream", 1, &mono, EqState { fir: Some(long.clone()), enabled: false, ..EqState::new() }, vec![]),
        ("switched", 2, &pcm, EqState { fir: Some(long.clone()), enabled: false, ..EqState::new() },
            vec![(5 * 96_000 + 77, Some(short.clone())), (10 * 96_000 + 1, None), (15 * 96_000 + 513, Some(long.clone()))]),
    ];
    for (name, chans, input, state, switches) in runs {
        let handle = Arc::new(Mutex::new(state));
        let src = rodio::buffer::SamplesBuffer::new(chans, rate, input.to_vec());
        let mut eq = EqSource::new(src, handle.clone());
        let t = Instant::now();
        let mut out = Vec::with_capacity(input.len());
        let mut next = switches.iter();
        let mut pending = next.next();
        while let Some(y) = eq.next() {
            if let Some((at, fir)) = pending
                && out.len() == *at
            {
                let mut s = handle.lock().unwrap();
                s.fir = fir.clone();
                s.bump();
                drop(s);
                pending = next.next();
            }
            out.push(y);
        }
        let secs = t.elapsed().as_secs_f64();
        put(&format!("fir_{name}.txt"), fnv(out.iter().flat_map(|v| v.to_bits().to_le_bytes())).as_bytes());
        timing(format!("fir {name}: {} samples through EqSource in {:.0} ms", out.len(), secs * 1e3));
    }
}

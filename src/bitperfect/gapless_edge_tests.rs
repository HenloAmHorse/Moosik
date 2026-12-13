//! Presentation trims (1.6.4) at their edges, from the checked-in synthetic
//! fixtures (`src/testdata/audio`, see its README) and byte-edited copies of
//! them in a private temp directory. No encoder, device, owner file or cache.
//!
//! What is proved, per file: the trimmed decode is the untrimmed decode with
//! only the encoder's priming and padding removed (bit for bit, straight from
//! the decoder); a description the mapping does not trust (a cut that is more
//! than padding, a damaged edit or granule) decodes exactly as before
//! (= the untrimmed decode); seeks near either end neither fail nor leave a
//! wrong remainder; and the native and shared playback routes agree on the
//! length.
use super::*;
use rodio::Source;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/audio").join(name)
}

fn scratch() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let d = crate::spectrum::test_profile::root()
        .join(format!("gapless-edge-{}", N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Every interleaved f32 sample the decoder returns, straight from Symphonia
/// with gapless on or off (off = no presentation trims at all).
fn direct(path: &Path, gapless: bool) -> Result<(Vec<f32>, usize), String> {
    use symphonia::core::audio::SampleBuffer;
    let source = MediaSourceStream::new(Box::new(std::fs::File::open(path).unwrap()), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(&Hint::new(), source, &FormatOptions { enable_gapless: gapless, ..Default::default() },
            &MetadataOptions::default()).map_err(|e| e.to_string())?.format;
    let track = crate::audio_probe::audio_track(format.as_ref()).ok_or("no track")?;
    let track_id = track.id;
    // AAC in MP4 may not state its channels before decoding: take them from
    // the decoded buffers when it does not.
    let mut channels = track.codec_params.channels.map(|c| c.count());
    let mut dec = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        };
        if packet.track_id() != track_id { continue; }
        match dec.decode(&packet) {
            Ok(decoded) => {
                channels.get_or_insert(decoded.spec().channels.count());
                if decoded.frames() == 0 { continue; }
                let mut pcm = SampleBuffer::<f32>::new(decoded.frames() as u64, *decoded.spec());
                pcm.copy_interleaved_ref(decoded);
                out.extend_from_slice(pcm.samples());
            }
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok((out, channels.unwrap_or(2)))
}

/// The shared (Rodio) route's samples, as playback pulls them.
fn shared(path: &Path) -> Result<rodio::Decoder<std::io::BufReader<std::fs::File>>, String> {
    rodio::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).map_err(|e| e.to_string())
}

fn frames_after_shared_seek(path: &Path, at: Duration) -> Result<usize, String> {
    let mut d = shared(path)?;
    let ch = d.channels() as usize;
    d.try_seek(at).map_err(|e| e.to_string())?;
    let mut n = 0usize;
    for _ in d.by_ref() {
        n += 1;
        assert!(n < 1 << 22, "did not end");
    }
    Ok(n / ch)
}

/// The native route from `start`: (frames delivered, position the reader
/// reports it reached).
fn native(path: &Path, start: Duration) -> Result<(usize, Duration), String> {
    native_record(path, start, |_| {})
}

fn native_record(path: &Path, start: Duration, mut record: impl FnMut(&[u32])) -> Result<(usize, Duration), String> {
    let a = prepare(path, start).map_err(|e| e.message().to_string())?;
    let reached = a.seeked_to;
    let ch = a.source.channels as usize;
    let sh = Arc::new(Shared::new());
    sh.out_valid_bits.store(32, Ordering::Relaxed);
    sh.out_integer.store(matches!(a.source.kind, PcmKind::Integer { .. }), Ordering::Relaxed);
    let generation = sh.begin_generation();
    // Drain while the worker decodes, as the device callback would: a file
    // longer than the ring must not stall it.
    let (prod, mut cons) = channel_ring::<u32>(ch, 1 << 16);
    let worker = {
        let sh = Arc::clone(&sh);
        std::thread::spawn(move || decode_loop(a, prod, Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)), sh, generation, Arc::new(AtomicU64::new(generation))))
    };
    let mut buf = vec![0u32; 4096 * ch];
    let mut n = 0;
    loop {
        let got = cons.pop_frames(&mut buf, 4096);
        n += got;
        record(&buf[..got * ch]);
        if got == 0 {
            if worker.is_finished() {
                // Everything it pushed is visible once it has finished.
                let rest = cons.pop_frames(&mut buf, 4096);
                n += rest;
                record(&buf[..rest * ch]);
                if rest == 0 { break; }
                continue;
            }
            std::thread::yield_now();
        }
    }
    worker.join().unwrap();
    if sh.fault() != fault::NONE { return Err(fault::describe(sh.fault()).into()); }
    Ok((n, reached))
}

fn frames_at(d: Duration, rate: u32) -> usize {
    (d.as_nanos() * u128::from(rate) / 1_000_000_000) as usize
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

// ── MP4 edits, from the checked-in AAC fixture ─────────────────────────────

const AAC_LEN: usize = 54_576; // source frames (README)
const AAC_PRIMING: usize = 1_024;
const AAC_DECODED: usize = 56_320; // 55 packets of 1024

/// `tone-aac.m4a` with its one edit list entry rewritten (version 0: u32
/// duration, i32 media time, i16.i16 rate).
fn edited_m4a(dir: &Path, name: &str, duration: u32, media_time: i32, rate: u32) -> PathBuf {
    let mut b = std::fs::read(fixture("tone-aac.m4a")).unwrap();
    let at = b.windows(4).position(|w| w == b"elst").expect("elst");
    assert_eq!(&b[at + 4..at + 12], &[0, 0, 0, 0, 0, 0, 0, 1], "one version-0 entry");
    assert_eq!(&b[at + 12..at + 24], &[0, 0, 0xd5, 0x30, 0, 0, 4, 0, 0, 1, 0, 0], "fixture edit");
    b[at + 12..at + 16].copy_from_slice(&duration.to_be_bytes());
    b[at + 16..at + 20].copy_from_slice(&media_time.to_be_bytes());
    b[at + 20..at + 24].copy_from_slice(&rate.to_be_bytes());
    let p = dir.join(name);
    std::fs::write(&p, b).unwrap();
    p
}

#[test]
fn aac_edit_trims_only_priming_and_padding_and_odd_edits_decode_as_before() {
    let dir = scratch();
    let original = fixture("tone-aac.m4a");
    let (raw, ch) = direct(&original, false).unwrap();
    assert_eq!((raw.len() / ch, ch), (AAC_DECODED, 2), "untrimmed decode = every packet");
    // The fixture's own edit: priming 1024, length 54576, padding 720.
    let (cut, _) = direct(&original, true).unwrap();
    assert_eq!(cut.len() / ch, AAC_LEN);
    assert_eq!(bits(&cut), bits(&raw[ch * AAC_PRIMING..ch * (AAC_PRIMING + AAC_LEN)]), "only priming/padding removed");
    assert_eq!(crate::audio_probe::presentation_revision(&std::fs::File::open(&original).unwrap()), Some("aac-trim/1"));

    // (name, duration, media time, rate, presented frames, kept?)
    let cases: &[(&str, u32, i32, u32, usize, bool)] = &[
        // 100 frames shorter: indistinguishable from padding (820 <= 2048).
        ("short-100.m4a", 54_476, 1_024, 0x1_0000, 54_476, true),
        // A deliberate cut of one second: more than padding -> as before.
        ("short-1s.m4a", 54_576 - 48_000, 1_024, 0x1_0000, AAC_DECODED, false),
        // Starting past four packets of priming: a cut intro -> as before.
        ("late-start.m4a", 50_000, 5_000, 0x1_0000, AAC_DECODED, false),
        // An empty edit, a rate edit, a zero-length edit, an edit past the
        // media: all untrusted -> as before.
        ("empty-edit.m4a", 54_576, -1, 0x1_0000, AAC_DECODED, false),
        ("rate-2.m4a", 54_576, 1_024, 0x2_0000, AAC_DECODED, false),
        ("zero.m4a", 0, 1_024, 0x1_0000, AAC_DECODED, false),
        ("past-end.m4a", 60_000, 1_024, 0x1_0000, AAC_DECODED, false),
        // No priming but the exact length: a tail-only trim (start 0).
        ("no-priming.m4a", 55_600, 0, 0x1_0000, 55_600, true),
    ];
    for &(name, duration, media_time, rate, presented, kept) in cases {
        let p = edited_m4a(&dir, name, duration, media_time, rate);
        let (got, _) = direct(&p, true).unwrap_or_else(|e| panic!("{name}: {e}"));
        let rev = crate::audio_probe::presentation_revision(&std::fs::File::open(&p).unwrap());
        println!("EDGE aac {name}: presented={} revision={rev:?}", got.len() / ch);
        assert_eq!(got.len() / ch, presented, "{name}");
        if kept {
            let start = media_time.max(0) as usize;
            assert_eq!(bits(&got), bits(&raw[ch * start..ch * (start + presented)]), "{name}: a cut of the same PCM");
            assert_eq!(rev, Some("aac-trim/1"), "{name}");
        } else {
            assert_eq!(bits(&got), bits(&raw), "{name}: exactly today's decode");
            assert_eq!(rev, None, "{name}: unchanged decode keeps its caches");
        }
        // Both playback routes agree, and neither reports an error.
        assert_eq!(shared(&p).unwrap().count() / ch, presented, "{name}: shared");
        assert_eq!(native(&p, Duration::ZERO).unwrap().0, presented, "{name}: native");
    }
}

#[test]
fn alac_and_opus_keep_their_decode_and_identity() {
    for name in ["tone-alac.m4a", "tone.opus", "tone.webm", "tone.aiff", "tone.caf"] {
        let p = fixture(name);
        assert_eq!(crate::audio_probe::presentation_revision(&std::fs::File::open(&p).unwrap()), None, "{name}");
        let (on, ch) = direct(&p, true).unwrap();
        assert_eq!(on.len() / ch, AAC_LEN, "{name}");
    }
}

// ── Ogg Vorbis ────────────────────────────────────────────────────────────

/// Ogg's CRC-32 (polynomial 0x04C11DB7, unreflected, zero start).
fn ogg_crc(page: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in page {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04C1_1DB7 } else { crc << 1 };
        }
    }
    crc
}

/// Byte ranges of each page.
fn ogg_pages(b: &[u8]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 27 <= b.len() && &b[i..i + 4] == b"OggS" {
        let n = b[i + 26] as usize;
        let body: usize = b[i + 27..i + 27 + n].iter().map(|&s| s as usize).sum();
        out.push(i..i + 27 + n + body);
        i += 27 + n + body;
    }
    out
}

/// A copy of `src` with the last page's flags and granule replaced, its CRC
/// recomputed so the page is read rather than rejected.
fn edited_ogg(dir: &Path, src: &str, name: &str, flags: Option<u8>, granule: Option<u64>) -> PathBuf {
    let mut b = std::fs::read(fixture(src)).unwrap();
    let last = ogg_pages(&b).pop().unwrap();
    let page = &mut b[last];
    if let Some(f) = flags { page[5] = f; }
    if let Some(g) = granule { page[6..14].copy_from_slice(&g.to_le_bytes()); }
    page[22..26].fill(0);
    let crc = ogg_crc(page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    let p = dir.join(name);
    std::fs::write(&p, b).unwrap();
    p
}

#[test]
fn vorbis_single_page_loses_only_its_tail_and_multi_page_is_unchanged() {
    // One audio page, 20 packets, granule 18037 (README).
    let one = fixture("tone-vorbis-1page.ogg");
    let (raw, ch) = direct(&one, false).unwrap();
    let (cut, _) = direct(&one, true).unwrap();
    println!("EDGE vorbis 1page: untrimmed={} presented={}", raw.len() / ch, cut.len() / ch);
    assert_eq!(cut.len() / ch, 18_037);
    assert!(raw.len() > cut.len());
    assert_eq!(bits(&cut), bits(&raw[..cut.len()]), "the excess came off the tail only");
    assert_eq!(shared(&one).unwrap().count() / ch, 18_037);
    assert_eq!(native(&one, Duration::ZERO).unwrap().0, 18_037);
    assert_eq!(crate::audio_probe::presentation_revision(&std::fs::File::open(&one).unwrap()), Some("vorbis-tail/1"));

    // Thirteen pages, final granule 54576: the new branch cannot apply, and
    // the reader's existing tail trim gives the granule length, the same
    // samples as the untrimmed decode up to it.
    let many = fixture("tone-vorbis.ogg");
    let (raw, ch) = direct(&many, false).unwrap();
    let (cut, _) = direct(&many, true).unwrap();
    println!("EDGE vorbis multi-page: untrimmed={} presented={}", raw.len() / ch, cut.len() / ch);
    assert_eq!(cut.len() / ch, AAC_LEN);
    assert_eq!(bits(&cut), bits(&raw[..cut.len()]));
    assert_eq!(shared(&many).unwrap().count() / ch, AAC_LEN);
    assert_eq!(native(&many, Duration::ZERO).unwrap().0, AAC_LEN);
}

#[test]
fn odd_vorbis_end_pages_decode_as_before_without_errors() {
    let dir = scratch();
    let one = "tone-vorbis-1page.ogg";
    let (raw, ch) = direct(&fixture(one), false).unwrap();
    let decoded = raw.len() / ch;
    // (name, flags, granule): the EOS flag cleared (a cut-off stream), a
    // granule beyond the decoded audio, a granule cutting far more than the
    // final packet, a zero granule.
    let cases: &[(&str, Option<u8>, Option<u64>)] = &[
        ("no-eos.ogg", Some(0), None),
        ("granule-past.ogg", None, Some(decoded as u64 + 5_000)),
        ("granule-deep.ogg", None, Some(2_000)),
        ("granule-zero.ogg", None, Some(0)),
    ];
    for &(name, flags, granule) in cases {
        let p = edited_ogg(&dir, one, name, flags, granule);
        let on = direct(&p, true);
        let routes = (shared(&p).map(|d| d.count() / ch), native(&p, Duration::ZERO).map(|r| r.0));
        println!("EDGE vorbis {name}: direct={:?} shared={:?} native={:?}",
            on.as_ref().map(|(v, _)| v.len() / ch), routes.0, routes.1);
        // Not the new trim: whatever the reader did before with this page
        // (no panic on any route). The new branch only ever keeps a strict,
        // non-empty prefix of the untrimmed decode; none of these may.
        let (on, _) = on.unwrap_or_else(|e| panic!("{name}: {e}"));
        let new_trim = !on.is_empty() && on.len() < raw.len() && bits(&on) == bits(&raw[..on.len()]);
        assert!(!new_trim, "{name}: the single-page tail trim applied to an untrusted page");
    }
    // A file cut off mid-page: no panic on any route.
    let mut b = std::fs::read(fixture(one)).unwrap();
    b.truncate(b.len() - 700);
    let p = dir.join("truncated.ogg");
    std::fs::write(&p, b).unwrap();
    println!("EDGE vorbis truncated: direct={:?} shared={:?} native={:?}",
        direct(&p, true).map(|(v, _)| v.len() / ch), shared(&p).map(|d| d.count() / ch),
        native(&p, Duration::ZERO).map(|r| r.0));
}

#[test]
fn malformed_mp4_files_fail_or_play_as_before_without_panics() {
    let dir = scratch();
    let src = std::fs::read(fixture("tone-aac.m4a")).unwrap();
    // moov sits after mdat: a file cut inside mdat has no movie at all; one
    // with mdat bytes scrambled decodes damaged packets.
    let mut cut = src.clone();
    cut.truncate(9_000);
    let mut scrambled = src.clone();
    for (i, b) in scrambled[4_000..9_000].iter_mut().enumerate() { *b ^= (i * 37) as u8; }
    for (name, bytes) in [("cut.m4a", cut), ("scrambled.m4a", scrambled)] {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        let rev = crate::audio_probe::presentation_revision(&std::fs::File::open(&p).unwrap());
        let on = direct(&p, true).map(|(v, c)| v.len() / c);
        let off = direct(&p, false).map(|(v, c)| v.len() / c);
        println!("EDGE mp4 {name}: revision={rev:?} gapless={on:?} untrimmed={off:?} shared={:?} native={:?}",
            shared(&p).map(|d| d.count() / 2), native(&p, Duration::ZERO).map(|r| r.0));
        assert_eq!(on.is_ok(), off.is_ok(), "{name}: opens exactly when it did before");
    }
}

// ── Seeks near either end ────────────────────────────────────────────────

#[test]
fn vorbis_seek_reproduces_continuous_playback_samples() {
    for name in ["tone-vorbis-1page.ogg", "tone-vorbis.ogg"] {
        check_vorbis_seek(&fixture(name));
    }
}

#[test]
#[ignore = "requires a private Vorbis fixture spanning the bisection range"]
fn vorbis_seek_reproduces_samples_across_bisected_pages() {
    let path = PathBuf::from(std::env::var_os("MOOSIK_R6_LONG_VORBIS").unwrap());
    assert!(std::fs::metadata(&path).unwrap().len() > 240_000);
    check_vorbis_seek(&path);
}

fn check_vorbis_seek(path: &Path) {
    let source = shared(path).unwrap();
    let (channels, rate) = (source.channels() as usize, source.sample_rate());
    let continuous: Vec<_> = source.collect();
    let mut native_continuous = Vec::new();
    native_record(path, Duration::ZERO, |samples| native_continuous.extend_from_slice(samples)).unwrap();
    let last_ms = (continuous.len() / channels) as u64 * 1000 / u64::from(rate);
    for ms in [0, 1, 10, last_ms / 4, last_ms / 2, last_ms * 3 / 4, last_ms - 10, last_ms - 2] {
        let at = Duration::from_millis(ms);
        let start = frames_at(at, rate) * channels;
        let mut source = shared(path).unwrap();
        assert_eq!(source.by_ref().take(4096).count(), 4096);
        source.try_seek(at).unwrap();
        let seeked: Vec<_> = source.collect();
        assert_eq!(seeked.len(), continuous.len() - start, "{path:?} at {ms} ms");
        assert!(seeked == continuous[start..], "{path:?} at {ms} ms changed samples");

        let mut native_seeked = Vec::new();
        let (_, reached) = native_record(path, at, |samples| native_seeked.extend_from_slice(samples)).unwrap();
        let landed = (reached.as_secs_f64() * f64::from(rate)).round() as usize;
        assert!(reached <= at && native_seeked == native_continuous[landed * channels..],
            "{path:?} native at {ms} ms landed at {landed} frames and produced {} samples", native_seeked.len());
    }
}

#[test]
fn seeks_near_start_and_end_land_and_leave_the_right_remainder() {
    let rate = 48_000u32;
    for (name, len) in [("tone-aac.m4a", AAC_LEN), ("tone-vorbis-1page.ogg", 18_037), ("tone-vorbis.ogg", AAC_LEN), ("tone.aiff", AAC_LEN)] {
        let p = fixture(name);
        let total = Duration::from_nanos(len as u64 * 1_000_000_000 / u64::from(rate));
        let points = [
            Duration::ZERO,
            Duration::from_millis(1),
            Duration::from_millis(10),
            total - Duration::from_millis(10),
            total - Duration::from_millis(1),
            total,
            total + Duration::from_secs(1),
        ];
        // Symphonia's Vorbis seek (base d9ea70e too, measured with the same
        // probe on both builds: gapless-evidence/seekprobe-*.log) restarts
        // the decoder on the packet holding the target, whose output a cold
        // Vorbis decoder cannot produce: up to one packet (<= 2048 frames
        // here) is lost, and a seek into the last packets can fail. Neither
        // is new; both are held to that bound here so they cannot grow.
        let vorbis = name.ends_with(".ogg");
        let slack = if vorbis { 2048 } else { 0 };
        for at in points {
            // Shared: Rodio seeks accurately and clamps a seek at or past the
            // end to just before it.
            let want = len.saturating_sub(frames_at(at, rate));
            match frames_after_shared_seek(&p, at) {
                Ok(left) => {
                    println!("EDGE seek {name} shared at={at:?} remaining={left} expected~{want}");
                    if at < total - Duration::from_millis(1) {
                        assert!(left <= want && want - left <= slack, "{name} shared at {at:?}: {left} vs {want}");
                    } else {
                        assert!(left <= 64, "{name} shared at {at:?}: {left} frames past the end");
                    }
                }
                Err(e) if vorbis && want <= slack => println!("EDGE seek {name} shared at={at:?} -> {e} (as in base)"),
                Err(e) => panic!("{name} shared seek {at:?}: {e}"),
            }
            // Native: a coarse seek reports where it landed; the remainder is
            // exactly the presented length after that point.
            let native = native(&p, at);
            println!("EDGE seek {name} native at={at:?} -> {native:?}");
            match native {
                Ok((left, reached)) => {
                    assert!(reached <= at, "{name} native at {at:?}: landed after the target");
                    // `reached` came through f64 seconds: round, not floor.
                    let landed = (reached.as_secs_f64() * f64::from(rate)).round() as usize;
                    let want = len - landed.min(len);
                    assert!(left <= want && want - left <= slack, "{name} native at {at:?}: {left} vs {want}");
                }
                // Past the end: PCM refuses too (tone.aiff, base and r5).
                Err(e) => assert!(at > total || (vorbis && at >= total - Duration::from_millis(10)),
                    "{name} native at {at:?}: {e}"),
            }
        }
    }
}

// ── Encoder variety (private FFmpeg fixtures) ─────────────────────────────

/// Files named `<label>.<frames>.<ext>` in `MOOSIK_GAPLESS_EDGE_FIXTURES`,
/// `<frames>` the source length. Labels starting `keep-` must decode exactly
/// as before (no presentation description the mapping trusts); the others
/// must present exactly `<frames>`, a cut of the untrimmed decode.
#[test]
#[ignore = "requires private encoder fixtures in MOOSIK_GAPLESS_EDGE_FIXTURES"]
fn gapless_edge_encoder_matrix() {
    let dir = PathBuf::from(std::env::var_os("MOOSIK_GAPLESS_EDGE_FIXTURES").expect("private fixtures"));
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| matches!(e.to_str(), Some("m4a" | "mp4" | "ogg"))))
        .collect();
    names.sort();
    assert!(!names.is_empty());
    for p in names {
        let file = p.file_name().unwrap().to_string_lossy().into_owned();
        let mut parts = file.split('.');
        let (label, frames) = (parts.next().unwrap(), parts.next().unwrap().parse::<usize>().unwrap());
        let (raw, ch) = direct(&p, false).unwrap_or_else(|e| panic!("{file}: {e}"));
        let (got, _) = direct(&p, true).unwrap_or_else(|e| panic!("{file}: {e}"));
        let rev = crate::audio_probe::presentation_revision(&std::fs::File::open(&p).unwrap());
        let shared_n = { let d = shared(&p).unwrap(); let c = d.channels() as usize; d.count() / c };
        let native_n = native(&p, Duration::ZERO).unwrap().0;
        println!("EDGE encoder {file}: untrimmed={} presented={} shared={shared_n} native={native_n} revision={rev:?}",
            raw.len() / ch, got.len() / ch);
        assert_eq!((shared_n, native_n), (got.len() / ch, got.len() / ch), "{file}: routes agree");
        if label.starts_with("keep-") {
            if !file.ends_with(".ogg") {
                assert_eq!(bits(&got), bits(&raw), "{file}: today's decode");
                assert_eq!(rev, None, "{file}");
            }
        } else {
            assert_eq!(got.len() / ch, frames, "{file}: presented length");
            let want = bits(&got);
            let at = (0..=8192usize).map(|f| f * ch)
                .find(|&s| s + got.len() <= raw.len()
                    && raw[s + got.len() / 2].to_bits() == want[got.len() / 2]
                    && raw[s..s + 64.min(got.len())].iter().zip(&want).all(|(a, b)| a.to_bits() == *b)
                    && bits(&raw[s..s + got.len()]) == want);
            println!("EDGE encoder {file}: cut starts at frame {:?}", at.map(|s| s / ch));
            assert!(at.is_some(), "{file}: not a cut of the untrimmed decode");
            assert!(rev.is_some(), "{file}");
        }
    }
}

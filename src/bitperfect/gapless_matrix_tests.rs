//! Private-fixture matrix through the real PCM and DoP handoff paths.
use super::*;
use rodio::{Decoder, Source, buffer::SamplesBuffer, source::UniformSourceIterator};
use std::path::PathBuf;

type FloatSource = Box<dyn Source<Item = f32> + Send>;

fn pull(mut cons: FrameConsumer<u32>) -> Vec<u32> {
    let mut buf = [0u32; 4096];
    let mut out = Vec::new();
    loop {
        let n = cons.pop_frames(&mut buf, 2048);
        if n == 0 { return out; }
        out.extend_from_slice(&buf[..2 * n]);
    }
}

fn bitperfect(a: &Path, next: Option<&Path>) -> Result<Vec<u32>, String> {
    let prep = |p: &Path| prepare(p, Duration::ZERO).map_err(|e| e.message().to_string());
    let a = prep(a)?;
    let sh = Arc::new(Shared::new());
    sh.out_valid_bits.store(32, Ordering::Relaxed);
    sh.out_integer.store(matches!(a.source.kind, PcmKind::Integer { .. }), Ordering::Relaxed);
    let generation = sh.begin_generation();
    *sh.next.lock().unwrap() = next.map(prep).transpose()?;
    let (prod, cons) = channel_ring::<u32>(2, 1 << 18);
    decode_loop(a, prod, Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)),
        Arc::clone(&sh), generation, Arc::new(AtomicU64::new(generation)));
    if sh.fault() != fault::NONE { return Err(fault::describe(sh.fault()).into()); }
    Ok(pull(cons))
}

fn shared(path: &Path) -> Result<FloatSource, String> {
    Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()))
        .map(|s| Box::new(s.convert_samples::<f32>()) as FloatSource).map_err(|e| e.to_string())
}

fn collect_pcm(source: impl Iterator<Item = f32>) -> Vec<f32> {
    // Playback pulls one sample at a time. Avoid the advertised size hint
    // of a queue or resampling iterator in this finite-fixture recorder.
    let mut pcm = Vec::new();
    for sample in source {
        assert!(pcm.len() < 1 << 20, "fixture output did not end");
        pcm.push(sample);
    }
    pcm
}

fn mixed(items: impl IntoIterator<Item = FloatSource>, rate: u32) -> Vec<f32> {
    let (send, take) = rodio::queue::queue::<f32>(false);
    for item in items { send.append(item); }
    collect_pcm(UniformSourceIterator::new(take, 2, rate))
}

fn upsample(items: impl IntoIterator<Item = FloatSource>, rate: u32, cache: &Path) -> Vec<f32> {
    use crate::upsample::{Filter, Keep, Phase, Rates, play};
    let rates = Rates::new(rate / 2, rate).unwrap();
    if play::cached_filter(rates, Keep::Stopband, Phase::Linear).is_none() {
        let filter = Filter::build(rates, Keep::Stopband, Phase::Linear, Some(cache),
            &AtomicBool::new(false)).expect("certified 2x playback filter");
        play::remember_filter(Arc::new(filter));
    }
    let (send, take) = rodio::queue::queue::<f32>(false);
    let mut prev = None;
    for item in items {
        prev = crate::upsample::play::wrap(item, Some(rate), crate::upsample::Keep::Stopband,
            crate::upsample::Phase::Linear, cache, prev, |s| { send.append(s); });
        assert!(prev.is_some(), "the certified 2x playback filter must be active");
    }
    collect_pcm(UniformSourceIterator::new(take, 2, rate))
}

fn difference<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

fn record_float(name: &str, a: impl Fn() -> FloatSource, b: impl Fn() -> FloatSource, cache: &Path) {
    let rate = a().sample_rate();
    let left = collect_pcm(a());
    let right = collect_pcm(b());
    if let Some(directory) = std::env::var_os("MOOSIK_GAPLESS_FIXTURES") {
        for (label, pcm) in [("a", &left), ("b", &right)] {
            let raw: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(PathBuf::from(&directory).join(format!("{label}.{name}.shared.f32")), raw).unwrap();
        }
    }
    let joined: Vec<f32> = left.iter().chain(&right).copied().collect();
    let shared = mixed([a(), b()], rate);
    let up = upsample([a(), b()], rate * 2, cache);
    let one: FloatSource = Box::new(SamplesBuffer::new(2, rate, joined.clone()));
    let expected_up = upsample([one], rate * 2, cache);
    let eq_bits = |got: &[f32], want: &[f32]| {
        got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count() + got.len().abs_diff(want.len())
    };
    println!("GAPLESS codec={name} rate={rate} shared_a={} shared_b={} shared_diff={} up_frames={} up_diff={}",
        left.len() / 2, right.len() / 2, eq_bits(&shared, &joined), up.len() / 2, eq_bits(&up, &expected_up));
    assert_eq!(eq_bits(&shared, &joined), 0, "{name}: shared-route join");
    assert_eq!(eq_bits(&up, &expected_up), 0, "{name}: upsampling join");
    if !matches!(name, "dsf" | "dff") {
        assert_eq!((left.len() / 2, right.len() / 2), (18_037, 22_013), "{name}: presented PCM length");
    }
}

fn aac_untrimmed(path: &Path) -> Vec<f32> {
    use symphonia::core::audio::SampleBuffer;
    let source = MediaSourceStream::new(Box::new(std::fs::File::open(path).unwrap()), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(&Hint::new(), source, &FormatOptions { enable_gapless: false, ..Default::default() },
            &MetadataOptions::default()).unwrap().format;
    let track = format.default_track().unwrap();
    let track_id = track.id;
    let mut dec = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).unwrap();
    let mut out = Vec::new();
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() == track_id {
            let decoded = dec.decode(&packet).unwrap();
            let mut pcm = SampleBuffer::<f32>::new(decoded.frames() as u64, *decoded.spec());
            pcm.copy_interleaved_ref(decoded);
            out.extend_from_slice(pcm.samples());
        }
    }
    out
}

#[test]
#[ignore = "requires private encoder fixtures in MOOSIK_GAPLESS_FIXTURES"]
fn gapless_format_matrix() {
    let dir = PathBuf::from(std::env::var_os("MOOSIK_GAPLESS_FIXTURES").expect("private fixtures"));
    let cache = crate::spectrum::test_profile::root().join("r4-gapless-filter");
    std::fs::create_dir_all(&cache).unwrap();
    dsd_matrix(&dir, &cache);
    for suffix in ["wav", "flac", "mp3", "opus", "ogg", "wv", "m4a", "mp4", "mov"] {
        let (a, b) = (dir.join(format!("a.{suffix}")), dir.join(format!("b.{suffix}")));
        assert!(a.is_file() && b.is_file(), "{suffix}: fixture absent");
        if matches!(suffix, "m4a" | "mp4" | "mov") {
            for (path, length, pad) in [(&a, 18_037, 395), (&b, 22_013, 515)] {
                let raw = aac_untrimmed(path);
                let trimmed = collect_pcm(shared(path).unwrap());
                assert_eq!(raw.len() / 2, 1024 + length + pad);
                assert_eq!(trimmed.len(), length * 2);
                // The shared Rodio path quantises to i16. Account for that
                // conversion while still verifying the exact cut coordinates.
                let want = raw[2 * 1024..2 * (1024 + length)].iter()
                    .map(|&v| f32::from((v * 32768.0) as i16) / 32768.0);
                let peak = trimmed.iter().zip(want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(peak <= 2.0 / 32768.0, "{suffix}: wrong trim start or end: {peak}");
                let mut replay = shared(path).unwrap();
                assert_eq!(replay.by_ref().take(4096).count(), 4096);
                replay.try_seek(Duration::ZERO).unwrap();
                assert_eq!(difference(&collect_pcm(replay), &trimmed), 0, "{suffix}: rewind");
                let mut mid = shared(path).unwrap();
                mid.try_seek(Duration::from_millis(125)).unwrap();
                assert_eq!(collect_pcm(mid).len(), 2 * (length - 6000), "{suffix}: seek length");
                println!("AAC range codec={suffix} untrimmed={} priming=1024 padding={pad} presented={length}",
                    raw.len() / 2);
            }
        }
        match (bitperfect(&a, None), bitperfect(&b, None), bitperfect(&a, Some(&b))) {
            (Ok(a_decoded), Ok(b_decoded), Ok(got)) => {
                let (na, nb) = (a_decoded.len() / 2, b_decoded.len() / 2);
                let expected = a_decoded.into_iter().chain(b_decoded).collect::<Vec<_>>();
                println!("GAPLESS codec={suffix} bp_a={na} bp_b={nb} bp_diff={}", difference(&got, &expected));
                if ["wav", "flac"].contains(&suffix) {
                    let exact = bitperfect(&dir.join("a.wav"), Some(&dir.join("b.wav"))).unwrap();
                    assert_eq!(difference(&got, &exact), 0, "{suffix}: source PCM changed");
                }
                assert_eq!((na, nb), (18_037, 22_013), "{suffix}");
                assert_eq!(difference(&got, &expected), 0, "{suffix}: bit-perfect join");
            }
            (a, b, c) => {
                assert_eq!(suffix, "wv", "native decoder error: {:?} {:?} {:?}", a.err(), b.err(), c.err());
                println!("GAPLESS codec={suffix} native decoder unavailable");
            }
        }
        match (shared(&a), shared(&b)) {
            (Ok(_), Ok(_)) => record_float(suffix, || shared(&a).unwrap(), || shared(&b).unwrap(), &cache),
            (a, b) => {
                assert_eq!(suffix, "wv", "shared decoder error: {:?} {:?}", a.err(), b.err());
                println!("GAPLESS codec={suffix} shared decoder unavailable");
            }
        }
    }
}

fn dsd_matrix(dir: &Path, cache: &Path) {
    for ext in ["dsf", "dff"] {
        let (a, b) = (dir.join(format!("a.{ext}")), dir.join(format!("b.{ext}")));
        let make = |fills: &[u8]| {
            let bytes = 4096u32;
            let blocks: Vec<Vec<Vec<u8>>> = fills.iter().map(|&fill| vec![
                (0..bytes).map(|i| fill ^ (i * 31) as u8).collect(),
                (0..bytes).map(|i| !fill ^ (i * 7) as u8).collect(),
            ]).collect();
            if ext == "dsf" {
                let samples = u64::from(8 * bytes) * fills.len() as u64;
                crate::dsd::tests::make_dsf(2, crate::dsd::DSD64_RATE, 1, samples, bytes, &blocks, None)
            } else {
                let audio: Vec<u8> = blocks.iter().flat_map(|b| {
                    b[0].iter().zip(&b[1]).flat_map(|(&l, &r)| [l, r])
                }).collect();
                crate::dsd::tests::make_dff(2, crate::dsd::DSD64_RATE, b"DSD ", &audio, None)
            }
        };
        let joint = dir.join(format!("joint.{ext}"));
        std::fs::write(&a, make(&[0x55])).unwrap();
        std::fs::write(&b, make(&[0x33])).unwrap();
        std::fs::write(&joint, make(&[0x55, 0x33])).unwrap();
        let open = |p: &Path| crate::dsd::dop::open_dop_stream(p).unwrap();
        let sh = Arc::new(Shared::new());
        let generation = sh.begin_generation();
        *sh.next_dop.lock().unwrap() = Some(open(&b));
        let (prod, cons) = channel_ring::<u32>(2, 1 << 18);
        dop_decode_loop(open(&a), prod, Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)),
            Arc::clone(&sh), generation, Arc::new(AtomicU64::new(generation)));
        assert_eq!(sh.fault(), fault::NONE);
        let got = pull(cons);
        let mut expected = Vec::new();
        let mut reader = open(&joint);
        while reader.read_payload(512, &mut expected).unwrap() > 0 {}
        assert_eq!(difference(&got, &expected), 0, "{ext}");
        assert_eq!(got.len() / 2, 4096);
        println!("GAPLESS codec={ext} dop_a=2048 dop_b=2048 dop_diff=0");
        let pcm = |p: &Path| Box::new(crate::DsdRodioSource(crate::dsd::decimate::open_pcm_source(p, 44_100).unwrap())) as FloatSource;
        record_float(ext, || pcm(&a), || pcm(&b), cache);
        let continuous = collect_pcm(pcm(&joint));
        let split = mixed([pcm(&a), pcm(&b)], 44_100);
        let max_delta = continuous.iter().zip(&split).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("GAPLESS codec={ext} continuous_pcm_frames={} split_pcm_frames={} changed_samples={} peak_delta={max_delta:.8}",
            continuous.len() / 2, split.len() / 2, difference(&continuous, &split));
    }
}

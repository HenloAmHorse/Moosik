//! The pre-process through its production entry, for comparing two builds of
//! this crate (see `crate::v163_dump`, whose folder this writes into):
//!
//!   MOOSIK_V163_DUMP=<folder> cargo test --release v163_pre_dump -- --ignored --test-threads=1
//!
//! Each arm writes the Mix plane, Left and Right when asked for, the frame
//! rate, the waveform and the track analysis (loudness, DR, key, BPM and the
//! rest of Phase 1b) of song1. Planes go out as a length and an FNV-1a hash of
//! their codes; floats through `{:?}`. Run one arm per process to read its
//! peak working set from `timing.txt`.

use super::*;
use std::fmt::Write as _;
use std::time::Instant;

const SONG1: &str = r"C:\Users\PC\Documents\ASYN\Audio Archive\Vocaloid\01_02_退廃的人生讃歌.flac";

fn out() -> PathBuf {
    let d = PathBuf::from(std::env::var("MOOSIK_V163_DUMP").expect("set MOOSIK_V163_DUMP to an output folder"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
    let (mut h, mut n) = (0xcbf2_9ce4_8422_2325u64, 0usize);
    for b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        n += 1;
    }
    format!("{n} bytes fnv1a64 {h:016x}")
}

fn plane(p: &cache::PreFrames) -> String {
    let codes = (0..p.len()).flat_map(|f| p.row(f).unwrap().to_vec());
    format!("{} x {}: {}", p.len(), p.bars(), fnv(codes.flat_map(u16::to_le_bytes)))
}

#[cfg(windows)]
fn peak_working_set_mib() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct Pmc {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        rest: [usize; 7],
    }
    // The bench declares the same call with its own struct.
    #[allow(clashing_extern_declarations)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Pmc, cb: u32) -> i32;
    }
    let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    let cb = c.cb;
    // SAFETY: this process's pseudo-handle and a correctly sized output.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, cb) };
    if ok != 0 { c.peak_ws as f64 / 1048576.0 } else { f64::NAN }
}

#[cfg(not(windows))]
fn peak_working_set_mib() -> f64 {
    f64::NAN
}

#[allow(clippy::too_many_arguments)]
fn arm(
    name: &str, bars: usize, pad: usize, window: WindowFn, interp: InterpolationMode,
    mapping: BarMappingMode, scale: freq_scale::FreqScale, stereo: StereoRequest,
) {
    let _calibration = gpu_calib::isolated_test_env("v163_pre_dump");
    gpu_calib::set_mode(gpu_calib::GpuMode::Off);
    let root = out().join(format!("tmp_pre_{name}"));
    let _ = std::fs::remove_dir_all(&root);
    let unit = root.join("cache").join("track.spectrumcache");
    std::fs::create_dir_all(unit.parent().unwrap()).unwrap();
    let store = test_store(&unit).expect("private store");
    let aslt_cfg = aslt::AsltConfig { scale, ..Default::default() };
    let progress = Arc::new(AtomicUsize::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let eta = Arc::new(AtomicUsize::new(usize::MAX));
    let t = Instant::now();
    let msg = preprocess_file(
        Path::new(SONG1), &unit, Some(store), true, 0, bars, &progress, DEFAULT_FFT_SIZE, pad, 0.875,
        &window, 20.0, 24_000.0, &interp, &mapping, 88_200, &aslt_cfg, 180.0, &abort, &eta, stereo,
    );
    let secs = t.elapsed().as_secs_f64();
    let PreMessage::Done { frames, stereo, frame_rate, waveform, analysis, .. } = msg else {
        panic!("{name}: the pre-process did not finish");
    };
    let mut s = String::new();
    writeln!(s, "mix {}", plane(&frames)).unwrap();
    match &stereo {
        Some(st) => {
            writeln!(s, "left {}", plane(st.left())).unwrap();
            writeln!(s, "right {}", plane(st.right())).unwrap();
        }
        None => writeln!(s, "no stereo").unwrap(),
    }
    writeln!(s, "frame_rate {frame_rate:?}").unwrap();
    writeln!(s, "waveform {}", fnv(waveform.iter().flat_map(|v| v.to_bits().to_le_bytes()))).unwrap();
    writeln!(s, "{analysis:#?}").unwrap();
    std::fs::write(out().join(format!("pre_{name}.txt")), s).unwrap();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out().join("timing.txt")).unwrap();
    use std::io::Write as _;
    writeln!(f, "pre {name}: {:.0} ms, peak working set {:.0} MiB", secs * 1e3, peak_working_set_mib()).unwrap();
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_pre_dump_fft_gaussian_log_joint() {
    arm("fft_gaussian_log_joint", 1024, 16, WindowFn::Hann, InterpolationMode::CatmullRom,
        BarMappingMode::Gaussian, freq_scale::FreqScale::Log, StereoRequest::Joint);
}

#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_pre_dump_fft_cqt_erb_mono() {
    arm("fft_cqt_erb_mono", 896, 4, WindowFn::Blackman, InterpolationMode::Pchip,
        BarMappingMode::Cqt, freq_scale::FreqScale::Erb, StereoRequest::MixOnly);
}

#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_pre_dump_fft_flat_lens_joint() {
    arm("fft_flat_lens_joint", 1024, 2, WindowFn::Hamming, InterpolationMode::Linear,
        BarMappingMode::FlatOverlap,
        freq_scale::FreqScale::Lens { tilt: 0.3, hz: 1000.0, oct: 2.0, gain: 2.0 }, StereoRequest::Joint);
}

#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_pre_dump_true_cqt_joint() {
    arm("true_cqt_joint", 1024, 16, WindowFn::Hann, InterpolationMode::None,
        BarMappingMode::TrueCqt(cqt::Config::default()), freq_scale::FreqScale::Log, StereoRequest::Joint);
}

#[test]
#[ignore = "writes v1.6.2-comparable dumps; needs MOOSIK_V163_DUMP and song1"]
fn v163_pre_dump_true_cqt_hann_mono() {
    let cfg = cqt::Config { window: cqt::Window::Hann, ..cqt::Config::default() };
    arm("true_cqt_hann_mono", 1024, 16, WindowFn::Hann, InterpolationMode::None,
        BarMappingMode::TrueCqt(cfg), freq_scale::FreqScale::Log, StereoRequest::MixOnly);
}

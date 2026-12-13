//! Requested versus effective Superlet numerics, and the worker-only HP call.
//! Standard cache bytes and Standard's calibration remain independent of HP.
use super::*;

#[derive(Default)]
pub struct State {
    pub enabled: bool,
    choice: Option<(AnalysisSettings, String)>,
    disabled: Option<String>,
    pub(super) current: Option<PathBuf>,
    #[cfg(test)]
    pub(crate) hook: Option<Hook>,
    #[cfg(test)]
    pub(crate) probe_hook: Option<ProbeHook>,
}

impl State {
    pub(super) fn requested(&self, settings: AnalysisSettings) -> AnalysisSettings {
        settings.with_numerics(if self.enabled { Numerics::HighAccuracyGpu } else { Numerics::Standard })
    }

    pub(super) fn effective(&self, requested: AnalysisSettings) -> AnalysisSettings {
        if requested.numerics() == Numerics::HighAccuracyGpu
            && (self.disabled.is_some() || self.choice.as_ref().is_some_and(|(s, _)| *s == requested))
        {
            requested.with_numerics(Numerics::Standard)
        } else { requested }
    }

    pub(super) fn standard(&mut self, requested: AnalysisSettings, reason: String) {
        self.choice = Some((requested, reason));
    }

    pub(super) fn disable(&mut self, reason: String) { self.disabled = Some(reason); }

    pub(super) fn reason(&self, requested: &AnalysisSettings) -> Option<&str> {
        self.disabled.as_deref().or_else(|| self.choice.as_ref()
            .filter(|(s, _)| s == requested).map(|(_, reason)| reason.as_str()))
    }

    pub(super) fn attempt(&self) -> Attempt {
        Attempt {
            #[cfg(test)]
            hook: self.hook.clone(),
            handoff: None,
            #[cfg(test)]
            probe_hook: self.probe_hook.clone(),
        }
    }
}

/// Per-job injected backend in tests; ordinary builds always call the reviewed
/// engine. No process-global routing switch can alter a concurrent analyser.
#[derive(Default, Clone)]
pub(super) struct Attempt {
    #[cfg(test)]
    hook: Option<Hook>,
    /// A finished YouTube preview of this track, whose planes are this
    /// analysis's (`progressive::Handoff`).
    pub(super) handoff: Option<super::progressive::Handoff>,
    #[cfg(test)]
    probe_hook: Option<ProbeHook>,
}

#[cfg(test)]
pub(crate) type Hook = Arc<dyn Fn(&[f32], &[f32], u32, &AtomicBool,
    &(dyn Fn(usize) + Sync)) -> Result<([Vec<u16>; 3], usize), aslt::hp::HpError> + Send + Sync>;

#[cfg(test)]
pub(crate) type ProbeHook = Arc<dyn Fn() -> Result<(), (String, bool)> + Send + Sync>;

impl Attempt {
    /// Check only the driver here so a refusal does not require opening
    /// audio. Per-analysis device resources are still checked by the pass.
    pub(super) fn driver_admission(&self) -> Result<(), (String, bool)> {
        #[cfg(test)]
        if let Some(probe) = &self.probe_hook { return probe(); }
        #[cfg(test)]
        if self.hook.is_some() { return Ok(()); }
        aslt::hp::driver_admission()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(&self, left: &[f32], right: &[f32], sr: u32, bars: usize,
        min: f32, max: f32, cfg: &aslt::AsltConfig, fps: f32, abort: &AtomicBool,
        progress: &(dyn Fn(usize) + Sync)) -> Result<([Vec<u16>; 3], usize), aslt::hp::HpError>
    {
        aslt::hp::admits(bars, min, max, cfg, fps).map_err(aslt::hp::HpError::Unavailable)?;
        if abort.load(Ordering::Relaxed) { return Err(aslt::hp::HpError::Cancelled); }
        #[cfg(test)]
        if let Some(hook) = &self.hook { return hook(left, right, sr, abort, progress); }
        if let Some(h) = &self.handoff {
            let frames = aslt::frame_count(left.len(), aslt::hop_for_fps(sr, fps));
            if let Some(planes) = h.take(frames, bars, min, max, cfg, fps, abort) {
                progress(bars);
                return Ok((planes, frames));
            }
        }
        let cap = aslt::hp::max_frames(bars);
        if aslt::frame_count(left.len(), aslt::hop_for_fps(sr, fps)) > cap && left.len() == right.len() {
            return windowed(left, right, sr, bars, min, max, cfg, fps, abort, progress, cap);
        }
        aslt::hp::analyze_on_this_thread(left, right, sr, bars, min, max, cfg, fps, abort, progress)
    }
}

/// A track longer than one HP pass takes (`cap` frames, 5:10 at the
/// validated settings), in windows of at most `cap`. Each window is planned
/// for the whole track and carries a halo of real audio either side, so the
/// rows it keeps are the rows the whole track's pass would give (Codex,
/// 78d8b91; the same windows as the YouTube preview).
#[allow(clippy::too_many_arguments)]
pub(super) fn windowed(left: &[f32], right: &[f32], sr: u32, bars: usize, min: f32, max: f32,
    cfg: &aslt::AsltConfig, fps: f32, abort: &AtomicBool, progress: &(dyn Fn(usize) + Sync), cap: usize)
    -> Result<([Vec<u16>; 3], usize), aslt::hp::HpError>
{
    use aslt::hp::HpError::Unavailable;
    let hop = aslt::hop_for_fps(sr, fps);
    let total = aslt::frame_count(left.len(), hop);
    let (halo, _) = aslt::hp::plan_shape(sr, bars, min, max, cfg, fps, total, total).map_err(Unavailable)?;
    let keep = cap.checked_sub(2 * halo + 2).filter(|&k| k > 0).ok_or_else(|| Unavailable("no room for a window".into()))?;
    let n = total.div_ceil(keep);
    let mut planes: [Vec<u16>; 3] = std::array::from_fn(|_| Vec::with_capacity(total * bars));
    for w in 0..n {
        let (start, end) = (w * keep, ((w + 1) * keep).min(total));
        let from = start.saturating_sub(halo);
        let stop = if end == total { left.len() } else { ((end + halo) * hop).min(left.len()) };
        let step = |b: usize| progress((w * bars + b) / n);
        let (got, _) = aslt::hp::analyze_planned_on_this_thread(&left[from * hop..stop], &right[from * hop..stop], sr, bars,
            min, max, cfg, fps, abort, &step, Some(total))?;
        for (p, g) in planes.iter_mut().zip(got) {
            p.extend_from_slice(g.get((start - from) * bars..(end - from) * bars).ok_or_else(|| Unavailable("a short window".into()))?);
        }
    }
    crate::mlog!("[hp] {total} frames in {n} windows of up to {keep} (halo {halo})");
    Ok((planes, total))
}

impl SpectrumAnalyzer {
    pub fn set_hp_enabled(&mut self, enabled: bool) {
        if self.hp.enabled != enabled {
            self.retire_job();
            self.pending_request = None;
            self.hp.choice = None;
            self.hp.enabled = enabled;
        }
    }

    /// Explicitly opt this track back into HP. A quarantined session still
    /// refuses HP: only restarting the player resets a device failure.
    pub fn request_hp_reanalysis(&mut self, path: PathBuf) {
        self.hp.choice = None;
        self.start_fresh_preprocess(path);
    }

    pub fn hp_label(&self) -> Option<String> {
        if !self.hp.enabled || self.bar_mapping != BarMappingMode::Superlet { return None; }
        let path = self.hp.current.as_deref()?;
        let requested = self.requested_settings(path);
        let reason = self.hp.reason(&requested);
        let actual = if self.pre_record.as_deref().is_some_and(|s| s.contains(";num=gpu-hp1")) {
            "High-accuracy GPU numerics"
        } else if self.pre_record.is_some() { "Standard numerics" }
        else if !self.pre_frames.is_empty() { "Legacy analysis (numerics unverified)" }
        else if self.analysis_busy() { "High-accuracy GPU requested" }
        else { "High-accuracy GPU enabled" };
        Some(match reason { Some(r) => format!("{actual} — {r}"), None => actual.to_owned() })
    }
}

#[cfg(test)]
pub(super) fn test_dump_codes(name: &str, planes: [&[u16]; 3]) {
    use std::io::{BufWriter, Write};
    let Some(dir) = std::env::var_os("MOOSIK_HP_CODE_DUMP") else { return; };
    let dir = PathBuf::from(dir);
    let mut file = BufWriter::new(std::fs::File::create(dir.join(format!("{name}.u16"))).unwrap());
    for plane in planes {
        for &code in plane { file.write_all(&code.to_le_bytes()).unwrap(); }
    }
    file.flush().unwrap();
    #[cfg(all(windows, target_arch = "x86_64"))]
    println!("HP evidence {name} codes={} device_peak={}", planes.iter().map(|p| p.len()).sum::<usize>(),
        aslt::hp::TEST_DEVICE_PEAK.load(Ordering::Relaxed));
}

#[cfg(test)]
mod windowed_tests {
    use super::*;

    fn decode(path: &str) -> (u32, Vec<f32>, Vec<f32>) {
        let mut dec = rodio::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap();
        let sr = rodio::Source::sample_rate(&dec);
        assert_eq!(rodio::Source::channels(&dec), 2);
        let (mut l, mut r) = (Vec::new(), Vec::new());
        while let (Some(a), Some(b)) = (dec.next(), dec.next()) {
            l.push(f32::from(a) / 32_768.0);
            r.push(f32::from(b) / 32_768.0);
        }
        (sr, l, r)
    }

    /// MOOSIK_WINDOW_SONG (under 5:10): windows of MOOSIK_WINDOW_CAP frames
    /// (default 20000) give the whole pass's Mix, L and R, every code.
    /// MOOSIK_LONG_SONG (over 5:10): it is analysed, with the time.
    #[test]
    #[ignore]
    fn windows_are_the_whole_pass() {
        super::super::gpu_calib::set_workers(4);
        let cfg = aslt::hp::validated_cfg();
        let none = AtomicBool::new(false);
        if let Ok(song) = std::env::var("MOOSIK_WINDOW_SONG") {
            let (sr, l, r) = decode(&song);
            let cap = std::env::var("MOOSIK_WINDOW_CAP").map_or(20_000, |c| c.parse().unwrap());
            let t = std::time::Instant::now();
            let (whole, n) = aslt::hp::analyze_on_this_thread(&l, &r, sr, 1024, 20.0, 24_000.0, &cfg, 180.0, &none, &|_| {}).unwrap();
            let tw = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let (win, m) = windowed(&l, &r, sr, 1024, 20.0, 24_000.0, &cfg, 180.0, &none, &|_| {}, cap).unwrap();
            println!("{sr} Hz, {n} frames: whole {tw:.1}s, windows of {cap} {:.1}s", t.elapsed().as_secs_f64());
            assert_eq!(n, m);
            for (i, (a, b)) in whole.iter().zip(&win).enumerate() {
                assert_eq!(a.len(), b.len());
                let differ = a.chunks(1024).zip(b.chunks(1024)).filter(|(x, y)| x != y).count();
                assert_eq!(differ, 0, "plane {i}: {differ} rows differ");
            }
        }
        if let Ok(song) = std::env::var("MOOSIK_LONG_SONG") {
            let (sr, l, r) = decode(&song);
            let t = std::time::Instant::now();
            let (p, n) = Attempt::default().run(&l, &r, sr, 1024, 20.0, 24_000.0, &cfg, 180.0, &none, &|_| {}).unwrap();
            println!("HP long {sr} Hz, {n} frames ({:.0} s of audio) in {:.3}s", l.len() as f64 / f64::from(sr), t.elapsed().as_secs_f64());
            assert!(p.iter().all(|x| x.len() == n * 1024));
            test_dump_codes("long", [&p[0], &p[1], &p[2]]);
        }
    }
}

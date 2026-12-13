//! The signal path in the output popup: what happens to the music between
//! the file and the DAC, one stage at a time.
//!
//! `rows` is pure. It reads a snapshot of state the engine has already
//! published and decides nothing about exactness itself: the verdict is
//! `OutputSessionState::headline()`/`badge()`, the same words and the same
//! badge the header shows. Reading the snapshot touches no audio thread: the
//! counters are atomics `bp_describe` already reads, and the one lock is the
//! engine-side upsampler hand-off, taken with `try_lock`.

use super::*;
use crate::bitperfect::format::PcmKind;
use crate::bitperfect::state::{Badge, OutputSessionState, TransformDescription, Transport};

/// The dot in front of a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dot {
    /// Passed through bit for bit.
    Exact,
    /// Changes the signal, on purpose.
    Changes,
    /// Bypassed, or worth a look.
    Warn,
    /// Something went wrong.
    Fault,
    /// Just a fact.
    Idle,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stage {
    Source,
    Decode,
    Processing,
    Output,
    Health,
}

impl Stage {
    fn title(self) -> &'static str {
        match self {
            Stage::Source => "Source",
            Stage::Decode => "Decode",
            Stage::Processing => "Processing",
            Stage::Output => "Output",
            Stage::Health => "Health",
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct PathRow {
    pub stage: Stage,
    pub name: String,
    pub value: String,
    pub dot: Dot,
}

/// Everything the rows are made from, read once per frame while the popup is open.
#[derive(Clone, Debug, Default)]
pub(crate) struct PathSnapshot {
    /// The output session as the engine published it: the one place any
    /// exactness claim comes from.
    pub state: OutputSessionState,
    /// From the file's tags: "FLAC", "MP3", … (empty when unknown).
    pub codec: String,
    pub lossless: Option<bool>,
    pub file_rate: Option<u32>,
    pub file_bits: Option<u8>,
    pub file_channels: Option<u8>,
    /// The EQ switch and the preset in it.
    pub eq_on: bool,
    pub eq_preset: Option<String>,
    /// Crossfeed preset name, when one is set.
    pub crossfeed: Option<String>,
    /// Room correction is set.
    pub room: bool,
    /// ReplayGain mode (when not off) and the linear gain the engine holds.
    pub replay_gain: Option<(String, f32)>,
    /// The upsampling filter Settings asks for, when on.
    pub upsample_filter: Option<String>,
    /// The upsampler is in the path of the track on the shared route.
    pub upsampled: bool,
    /// Moosik's own exclusive upsampled stream, and its rate.
    pub upsampled_rate: Option<u32>,
    /// The rate the shared stream runs at.
    pub shared_rate: Option<u32>,
    pub dsd_mode: bool,
    pub dsd_native: bool,
    pub dsd_fallback: bool,
    /// Device-stream counters this session.
    pub dropouts: u64,
    pub late: u64,
}

fn row(stage: Stage, name: &str, value: impl Into<String>, dot: Dot) -> PathRow {
    PathRow { stage, name: name.into(), value: value.into(), dot }
}

/// The dot for the session's verdict: the badge's own meaning, no stronger.
fn verdict_dot(badge: Badge) -> Dot {
    match badge {
        Badge::PayloadExact => Dot::Exact,
        Badge::ValueExact => Dot::Changes,
        Badge::Off | Badge::Requested | Badge::Pending => Dot::Idle,
        Badge::Processed | Badge::Unverified => Dot::Warn,
        Badge::Faulted | Badge::Failed => Dot::Fault,
    }
}

/// The snapshot as rows, stage by stage.
pub(crate) fn rows(s: &PathSnapshot) -> Vec<PathRow> {
    use Stage::{Decode, Health, Output, Processing, Source};
    let st = &s.state;
    let mut out = Vec::new();
    if matches!(st.transport, Transport::Inactive) && !st.playback.is_active() {
        out.push(row(Output, "Output", "Nothing playing", Dot::Idle));
        return out;
    }
    let badge = st.badge();
    let device = st.transport.is_device_stream();
    let dsd = st.source.as_ref().is_some_and(|m| m.dsd_label.is_some())
        || s.dsd_mode || s.dsd_native || s.dsd_fallback;
    let lossy = !dsd && s.lossless == Some(false);

    // ── Source ──
    let mut parts = Vec::new();
    if !s.codec.is_empty() {
        parts.push(s.codec.clone());
    }
    match &st.source {
        Some(m) => parts.push(m.describe()),
        None => {
            if let Some(r) = s.file_rate {
                parts.push(fmt_rate(r));
            }
            if let Some(b) = s.file_bits {
                parts.push(format!("{b}-bit"));
            }
            if let Some(c) = s.file_channels {
                parts.push(crate::bitperfect::format::describe_channels(c as u16));
            }
        }
    }
    let mut dot = if dsd || s.lossless == Some(true) {
        parts.push("lossless".into());
        Dot::Exact
    } else if lossy {
        parts.push("lossy".into());
        Dot::Warn
    } else {
        Dot::Idle
    };
    if st.source.as_ref().is_some_and(|m| m.truncated) {
        parts.push("shorter than its header says".into());
        dot = Dot::Fault;
    }
    if parts.is_empty() {
        parts.push("not reported".into());
    }
    out.push(row(Source, "File", parts.join(" · "), dot));

    // ── Decode ──
    let decoder = if s.codec.is_empty() { "Decoder".to_string() } else { format!("{} decoder", s.codec) };
    let (value, dot) = if dsd {
        ("DSD bits read from the file as they are".to_string(), Dot::Exact)
    } else if lossy {
        (format!("{decoder} · rebuilds an approximation of the original"), Dot::Idle)
    } else {
        match st.source.as_ref().map(|m| m.format.kind) {
            Some(PcmKind::Integer { valid_bits }) if device || valid_bits <= 24 =>
                (format!("{decoder} · whole-number samples, exact"), Dot::Exact),
            Some(PcmKind::Integer { valid_bits }) =>
                (format!("{decoder} · {valid_bits}-bit samples rounded to float for mixing"), Dot::Warn),
            Some(PcmKind::Float32) => (format!("{decoder} · 32-bit float samples, as stored"), Dot::Exact),
            Some(PcmKind::Float64) => (format!("{decoder} · 64-bit float, narrowed to 32-bit"), Dot::Warn),
            None => (format!("{decoder} · sample format not reported"), Dot::Idle),
        }
    };
    out.push(row(Decode, "Decoder", value, dot));

    // ── Processing ──
    let mut active = Vec::new();
    let mut notes = Vec::new();
    let transform = &st.processing.transform;
    match transform {
        TransformDescription::Identity => {}
        TransformDescription::DsdDecimated { pcm_rate } => {
            let why = if s.dsd_fallback { " · the device can't take DSD" } else { "" };
            active.push(row(Processing, "DSD → PCM", format!("converted to {} PCM{why}", fmt_rate(*pcm_rate)), Dot::Changes));
        }
        TransformDescription::FloatToQ31ValueExact =>
            active.push(row(Processing, "Conversion", "float → 32-bit integer, every value proven exact", Dot::Exact)),
        t => active.push(row(Processing, "Conversion", t.describe(), Dot::Changes)),
    }
    if device {
        if matches!(st.transport, Transport::WasapiExclusiveDop { .. }) {
            active.push(row(Processing, "DoP packing", "DSD bits wrapped in PCM frames, unchanged", Dot::Exact));
        }
        if st.processing.gain_locked {
            notes.push(row(Processing, "Volume", "not applied · set it on your DAC or amp", Dot::Exact));
        }
        // Set, but this route has nowhere to apply them.
        let off = "bypassed · this route sends the file untouched";
        if s.eq_on {
            let v = match &s.eq_preset { Some(n) => format!("{n} · {off}"), None => off.to_string() };
            notes.push(row(Processing, "EQ", v, Dot::Warn));
        }
        if let Some(c) = &s.crossfeed {
            notes.push(row(Processing, "Crossfeed", format!("{c} · {off}"), Dot::Warn));
        }
        if s.room {
            notes.push(row(Processing, "Room correction", off, Dot::Warn));
        }
        if let Some((mode, _)) = &s.replay_gain {
            notes.push(row(Processing, "ReplayGain", format!("{mode} · {off}"), Dot::Warn));
        }
        if let Some(f) = &s.upsample_filter {
            notes.push(row(Processing, "Upsampler", format!("{f} · {off}"), Dot::Warn));
        }
    } else {
        let p = &st.processing;
        if p.replaygain_active {
            let v = match &s.replay_gain {
                Some((mode, g)) if *g > 0.0 => format!("{mode} · {:+.1} dB", 20.0 * g.log10()),
                Some((mode, _)) => mode.clone(),
                None => "on".into(),
            };
            active.push(row(Processing, "ReplayGain", v, Dot::Changes));
        }
        if p.gain.to_bits() != 1.0f32.to_bits() {
            active.push(row(Processing, "Volume", format!("{:.0}%", p.gain * 100.0), Dot::Changes));
        }
        if s.eq_on && p.eq_active {
            active.push(row(Processing, "EQ", s.eq_preset.clone().unwrap_or_else(|| "custom curve".into()), Dot::Changes));
        }
        if let Some(c) = &s.crossfeed {
            active.push(row(Processing, "Crossfeed", c.clone(), Dot::Changes));
        }
        if s.room {
            active.push(row(Processing, "Room correction", "on", Dot::Changes));
        }
        let into = s.upsampled_rate.or(s.shared_rate);
        if s.upsampled {
            let f = s.upsample_filter.clone().unwrap_or_else(|| "on".into());
            let v = match into { Some(r) => format!("{f} filter → {}", fmt_rate(r)), None => format!("{f} filter") };
            active.push(row(Processing, "Upsampler", v, Dot::Changes));
        } else {
            let from = match transform {
                TransformDescription::DsdDecimated { pcm_rate } => Some(*pcm_rate),
                _ if dsd => None,
                _ => st.source.as_ref().map(|m| m.format.sample_rate).or(s.file_rate),
            };
            if let (Some(from), Some(to)) = (from, into)
                && from != to
            {
                active.push(row(Processing, "Rate change", format!("{} → {} by the system", fmt_rate(from), fmt_rate(to)), Dot::Changes));
            }
        }
    }
    if active.is_empty() {
        out.push(row(Processing, "Processing", "none", Dot::Exact));
    }
    out.extend(active);
    out.extend(notes);

    // ── Output ──
    // Green only while the session itself claims exactness.
    let claims = matches!(badge, Badge::PayloadExact | Badge::ValueExact);
    let exact_or_idle = if claims { Dot::Exact } else { Dot::Idle };
    let (route, dot) = match &st.transport {
        Transport::Shared { .. } if s.upsampled_rate.is_some() => ("Exclusive · Moosik's upsampled stream".to_string(), Dot::Changes),
        Transport::Shared { .. } => ("Shared · through the Windows mixer".to_string(), Dot::Changes),
        Transport::WasapiExclusivePcm { .. } => ("Exclusive (WASAPI)".to_string(), exact_or_idle),
        Transport::WasapiExclusiveDop { .. } => ("Exclusive (WASAPI) · DSD over PCM (DoP)".to_string(), exact_or_idle),
        Transport::AsioPcm { .. } => ("ASIO".to_string(), exact_or_idle),
        Transport::AsioNativeDsd { .. } => ("ASIO · native DSD".to_string(), exact_or_idle),
        Transport::CpalDirect { .. } => ("Direct · the system may still change it".to_string(), Dot::Warn),
        Transport::AlsaNativeDsd { .. } => ("ALSA · native DSD, can't be verified".to_string(), Dot::Warn),
        Transport::Opening => ("Opening…".to_string(), Dot::Idle),
        Transport::Inactive => ("Not open".to_string(), Dot::Idle),
        Transport::Dead { reason } => (format!("Unavailable · {}", reason.message()), Dot::Fault),
    };
    out.push(row(Output, "Route", route, dot));
    if let Some(ep) = st.transport.endpoint() {
        out.push(row(Output, "Device", ep.display.clone(), Dot::Idle));
    }
    let receives = st.carrier.as_ref().map(|c| c.describe())
        .or_else(|| st.output.as_ref().map(|o| o.describe()))
        .or_else(|| s.upsampled_rate.map(fmt_rate))
        .or_else(|| s.shared_rate.map(|r| format!("{} · Windows picks the bit depth", fmt_rate(r))));
    if let Some(v) = receives {
        out.push(row(Output, "DAC receives", v, Dot::Idle));
    }
    if let Some(o) = &st.output
        && o.buffer_frames > 0
        && o.sample_rate > 0
    {
        let ms = o.buffer_frames as f64 * 1000.0 / o.sample_rate as f64;
        out.push(row(Output, "Buffer", format!("{} frames · about {ms:.0} ms of delay", o.buffer_frames), Dot::Idle));
    }

    // ── Health ──
    if device {
        let (v, dot) = match (s.dropouts, s.late) {
            (0, 0) => ("none this session".to_string(), Dot::Exact),
            (0, l) => (format!("{l} late callback(s)"), Dot::Warn),
            (d, 0) => (format!("{d} dropout(s)"), Dot::Fault),
            (d, l) => (format!("{d} dropout(s) · {l} late callback(s)"), Dot::Fault),
        };
        out.push(row(Health, "Dropouts", v, dot));
    }
    let headline = st.headline();
    if let Some(r) = st.revoked
        && !headline.contains(r.describe())
    {
        out.push(row(Health, "Integrity", r.describe(), Dot::Fault));
    }
    out.push(row(Health, "Verdict", headline, verdict_dot(badge)));
    out
}

impl MoosikApp {
    /// What `rows` reads, from the app and the engine as they stand.
    pub(super) fn signal_path_snapshot(&self) -> PathSnapshot {
        let mut s = PathSnapshot::default();
        if let Some(t) = self.current_index.and_then(|i| self.playlist.get(i)) {
            s.codec = t.codec.to_string();
            s.lossless = t.lossless;
            s.file_rate = t.sample_rate;
            s.file_bits = t.bit_depth;
            s.file_channels = t.channels;
        }
        let (on, preset) = self.spectrum_window.eq_summary();
        s.eq_on = on;
        s.eq_preset = preset;
        s.crossfeed = self.appearance.crossfeed
            .and_then(|i| crate::spectrum::eq::CROSSFEED.get(i))
            .map(|c| c.0.to_string());
        s.room = self.appearance.room_fir.is_some();
        s.upsample_filter = match self.appearance.upsample_mode {
            1 if self.appearance.upsample_min_phase => Some("Stopband, minimum phase"),
            1 => Some("Stopband"),
            2 => Some("Keep originals"),
            3 => Some("Apodizing"),
            _ => None,
        }.map(String::from);
        if let Some(e) = &self.engine {
            s.state = e.bp_state.clone();
            if self.rg.mode != crate::RgMode::Off {
                s.replay_gain = Some((self.rg.mode.label().to_string(), e.replay_gain));
            }
            s.upsampled_rate = e.upsampled_rate();
            s.shared_rate = e.shared_rate();
            // The engine-side hand-off slot; never held by the audio thread.
            s.upsampled = e.upsample.is_some() && e.up_link.try_lock().is_ok_and(|l| l.is_some());
            s.dsd_mode = e.dsd_mode;
            s.dsd_native = e.dsd_native;
            s.dsd_fallback = e.dsd_fallback;
            if let Some(bp) = &e.bp {
                s.dropouts = bp.underruns();
                s.late = bp.lock_misses();
            }
            #[cfg(all(windows, feature = "asio-dsd"))]
            if e.dsd_native && let Some(a) = &e.asio {
                s.dropouts = a.underruns();
            }
        }
        s
    }

    /// "Signal path", a collapsible section of the output popup: a dot, a
    /// stage and a line per row, stages joined by a thin line.
    pub(super) fn signal_path_ui(&self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        let rows = rows(&self.signal_path_snapshot());
        let dark = ui.visuals().dark_mode;
        egui::CollapsingHeader::new(RichText::new("Signal path").strong().size(12.5))
            .id_salt("shell_signal_path")
            .default_open(true)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                let mut stage = None;
                for r in &rows {
                    if stage != Some(r.stage) {
                        stage = Some(r.stage);
                        ui.add_space(3.0);
                        ui.label(RichText::new(r.stage.title()).size(10.5).color(tok.faint));
                    }
                    let color = match r.dot {
                        Dot::Exact => tok.ok,
                        Dot::Changes => accent,
                        Dot::Warn => crate::pal::amber(dark),
                        Dot::Fault => crate::pal::warn(dark),
                        Dot::Idle => tok.faint,
                    };
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(12.0, 16.0), Sense::hover());
                        ui.painter().line_segment([rect.center_top(), rect.center_bottom()], Stroke::new(1.0, tok.line));
                        ui.painter().circle_filled(rect.center(), 3.5, color);
                        ui.label(RichText::new(&r.name).size(11.5).color(tok.ink));
                        ui.add(egui::Label::new(RichText::new(&r.value).size(11.5).color(tok.dim)).truncate())
                            .on_hover_text(&r.value);
                    });
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitperfect::format::{ChannelLayout, SourceFormat};
    use crate::bitperfect::state::{
        CarrierFormat, CarrierKind, EndpointIdentity, Fidelity, MediaSource, OutputFormat, OutputPolicy,
        ProcessingState,
    };

    fn pcm(rate: u32, kind: PcmKind) -> SourceFormat {
        SourceFormat { kind, sample_rate: rate, channels: 2, layout: ChannelLayout::UNSPECIFIED }
    }

    fn out_format(rate: u32, valid: u16, container: u16) -> OutputFormat {
        OutputFormat {
            endpoint: EndpointIdentity::from_name("DAC"),
            sample_rate: rate,
            channels: 2,
            layout: ChannelLayout::UNSPECIFIED,
            container_bits: container,
            valid_bits: valid,
            integer: true,
            buffer_frames: 4410,
            label: format!("{valid}i/{container} excl"),
        }
    }

    fn session(source: MediaSource, transport: Transport, fidelity: Fidelity,
               output: Option<OutputFormat>, carrier: Option<CarrierFormat>, p: ProcessingState) -> OutputSessionState {
        let mut st = OutputSessionState::new(true, OutputPolicy::PreferExact);
        st.begin_open();
        st.set_source(source);
        st.opened(transport, fidelity, output, carrier, p);
        st
    }

    fn flac() -> PathSnapshot {
        PathSnapshot {
            codec: "FLAC".into(),
            lossless: Some(true),
            ..Default::default()
        }
    }

    fn find<'a>(rows: &'a [PathRow], name: &str) -> &'a PathRow {
        rows.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("no {name} row in {rows:#?}"))
    }

    fn exclusive_flac() -> PathSnapshot {
        PathSnapshot {
            state: session(
                MediaSource::pcm(pcm(44_100, PcmKind::Integer { valid_bits: 16 })),
                Transport::WasapiExclusivePcm { endpoint: EndpointIdentity::from_name("DAC") },
                Fidelity::PayloadExact,
                Some(out_format(44_100, 16, 16)),
                None,
                ProcessingState::transparent_locked(),
            ),
            ..flac()
        }
    }

    #[test]
    fn bit_perfect_flac_is_green_end_to_end() {
        let rows = rows(&exclusive_flac());
        assert!(find(&rows, "File").value.contains("FLAC") && find(&rows, "File").value.contains("lossless"));
        assert_eq!(find(&rows, "Decoder").dot, Dot::Exact);
        assert_eq!(find(&rows, "Processing").value, "none");
        assert_eq!(find(&rows, "Route").dot, Dot::Exact);
        assert!(find(&rows, "Buffer").value.contains("100 ms"));
        assert_eq!(find(&rows, "Dropouts").dot, Dot::Exact);
        assert_eq!(find(&rows, "Verdict").dot, Dot::Exact);
        assert!(rows.iter().all(|r| !matches!(r.dot, Dot::Changes | Dot::Warn | Dot::Fault)), "{rows:#?}");
    }

    #[test]
    fn shared_route_with_eq_shows_the_eq_as_a_change() {
        let s = PathSnapshot {
            state: session(
                MediaSource::pcm(pcm(44_100, PcmKind::Integer { valid_bits: 16 })),
                Transport::Shared { endpoint: EndpointIdentity::new("", "system default") },
                Fidelity::Processed { transform: TransformDescription::Identity, reason: "EQ".into() },
                None,
                None,
                ProcessingState { eq_active: true, ..Default::default() },
            ),
            eq_on: true,
            eq_preset: Some("Harman".into()),
            shared_rate: Some(48_000),
            ..flac()
        };
        let rows = rows(&s);
        let eq = find(&rows, "EQ");
        assert_eq!((eq.dot, eq.value.as_str()), (Dot::Changes, "Harman"));
        assert!(rows.iter().all(|r| r.name != "Processing"), "{rows:#?}");
        assert_eq!(find(&rows, "Rate change").value, "44.1 kHz → 48 kHz by the system");
        assert_eq!(find(&rows, "Route").dot, Dot::Changes);
        assert_eq!(find(&rows, "Verdict").dot, Dot::Warn);
        assert!(rows.iter().all(|r| r.name != "Dropouts"));
    }

    #[test]
    fn bit_perfect_with_the_eq_on_shows_it_bypassed() {
        let s = PathSnapshot {
            eq_on: true,
            eq_preset: Some("Harman".into()),
            crossfeed: Some("Light".into()),
            ..exclusive_flac()
        };
        let rows = rows(&s);
        let eq = find(&rows, "EQ");
        assert_eq!(eq.dot, Dot::Warn);
        assert!(eq.value.starts_with("Harman") && eq.value.contains("bypassed"), "{}", eq.value);
        assert!(find(&rows, "Crossfeed").value.contains("bypassed"));
        assert_eq!(find(&rows, "Processing").value, "none");
        assert_eq!(find(&rows, "Verdict").dot, Dot::Exact);
    }

    #[test]
    fn upsampled_output_names_the_filter_and_rate() {
        let s = PathSnapshot {
            state: session(
                MediaSource::pcm(pcm(44_100, PcmKind::Integer { valid_bits: 16 })),
                Transport::Shared { endpoint: EndpointIdentity::new("", "system default") },
                Fidelity::Processed { transform: TransformDescription::Identity, reason: "upsampled".into() },
                None,
                None,
                ProcessingState::default(),
            ),
            upsample_filter: Some("Stopband".into()),
            upsampled: true,
            upsampled_rate: Some(96_000),
            shared_rate: Some(96_000),
            ..flac()
        };
        let rows = rows(&s);
        let up = find(&rows, "Upsampler");
        assert_eq!((up.dot, up.value.as_str()), (Dot::Changes, "Stopband filter → 96 kHz"));
        assert!(find(&rows, "Route").value.contains("upsampled"));
        assert_eq!(find(&rows, "DAC receives").value, "96 kHz");
        assert!(rows.iter().all(|r| r.name != "Rate change"));
    }

    #[test]
    fn native_dsd_is_read_and_sent_as_is() {
        let s = PathSnapshot {
            state: session(
                MediaSource::dsd(pcm(2_822_400, PcmKind::Integer { valid_bits: 1 }), "DSD64"),
                Transport::AsioNativeDsd { driver: EndpointIdentity::from_name("ASIO DAC") },
                Fidelity::PayloadExact,
                None,
                Some(CarrierFormat { kind: CarrierKind::NativeDsd, rate: 2_822_400, channels: 2, bits: 1 }),
                ProcessingState::transparent_locked(),
            ),
            codec: "DSF".into(),
            dsd_native: true,
            ..Default::default()
        };
        let rows = rows(&s);
        assert!(find(&rows, "File").value.contains("DSD64"));
        assert_eq!(find(&rows, "Decoder").dot, Dot::Exact);
        assert_eq!(find(&rows, "Processing").value, "none");
        assert_eq!(find(&rows, "Route").value, "ASIO · native DSD");
        assert!(find(&rows, "DAC receives").value.contains("Native DSD"));
        assert_eq!(find(&rows, "Verdict").dot, Dot::Exact);
    }

    #[test]
    fn dop_packs_dsd_without_changing_it() {
        let s = PathSnapshot {
            state: session(
                MediaSource::dsd(pcm(2_822_400, PcmKind::Integer { valid_bits: 1 }), "DSD64"),
                Transport::WasapiExclusiveDop { endpoint: EndpointIdentity::from_name("DAC") },
                Fidelity::PayloadExact,
                Some(out_format(176_400, 24, 32)),
                Some(CarrierFormat { kind: CarrierKind::Dop, rate: 176_400, channels: 2, bits: 24 }),
                ProcessingState::transparent_locked(),
            ),
            codec: "DSF".into(),
            dsd_mode: true,
            eq_on: true,
            ..Default::default()
        };
        let rows = rows(&s);
        let dop = find(&rows, "DoP packing");
        assert_eq!(dop.dot, Dot::Exact);
        assert!(find(&rows, "Route").value.contains("DoP"));
        assert!(find(&rows, "DAC receives").value.starts_with("DoP"));
        assert!(find(&rows, "EQ").value.contains("bypassed"));
        assert!(rows.iter().all(|r| r.dot != Dot::Changes), "{rows:#?}");
    }

    #[test]
    fn dropouts_turn_health_red() {
        let s = PathSnapshot { dropouts: 2, ..exclusive_flac() };
        assert_eq!(find(&rows(&s), "Dropouts").dot, Dot::Fault);
    }

    #[test]
    fn nothing_playing_is_one_row() {
        assert_eq!(rows(&PathSnapshot::default()).len(), 1);
    }
}

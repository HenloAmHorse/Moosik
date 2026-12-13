//! "Upsample to a file…": the export window, from a song's menu.

use super::export::{self, Format, Report};
use super::{Filter, Keep, Phase, Rates};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc};

type Done = Result<(Report, String), String>;

pub struct Dialog {
    pub input: PathBuf,
    pub from: Option<u32>,
    to: u32,
    keep: Keep,
    phase: Phase,
    format: Format,
    job: Option<(mpsc::Receiver<Done>, Arc<AtomicBool>, Arc<AtomicU32>)>,
    status: String,
}

/// The rates offered above `from`: every supported one up to ×8.
pub fn targets(from: u32) -> Vec<u32> {
    super::TO_RATES.into_iter().filter(|&r| Rates::new(from, r).is_some()).collect()
}

fn rate_label(r: u32) -> String {
    if r % 1000 == 0 { format!("{} kHz", r / 1000) } else { format!("{:.1} kHz", f64::from(r) / 1000.0) }
}

impl Dialog {
    pub fn new(input: PathBuf) -> Dialog {
        let from = crate::audio_probe::probe(&input).and_then(|i| i.sample_rate);
        let to = from.and_then(|f| targets(f).first().copied()).unwrap_or(0);
        Dialog { input, from, to, keep: Keep::Stopband, phase: Phase::Linear, format: Format::I24 { dither: true }, job: None, status: String::new() }
    }

    /// The window; false once it is closed.
    pub fn show(&mut self, ctx: &egui::Context, cache: &std::path::Path) -> bool {
        let mut open = true;
        egui::Window::new("Upsample to a file").open(&mut open).collapsible(false).resizable([true, false]).min_width(320.0).default_width(420.0).show(ctx, |ui| self.ui(ui, cache));
        if let Some((rx, ..)) = &self.job {
            match rx.try_recv() {
                Ok(Ok((r, how))) => {
                    let peak = if r.peak > 0.0 { format!("peak {:.2} dBFS before scaling", 20.0 * r.peak.log10()) } else { "silent".to_string() };
                    let gain = if r.gain == 1.0 { "no scaling needed".to_string() } else { format!("scaled {:.2} dB so its peak is exactly full scale", 20.0 * r.gain.log10()) };
                    self.status = format!("Done: {} frames, {peak}, {gain}. {how}", r.frames_out);
                    self.job = None;
                }
                Ok(Err(e)) => {
                    self.status = e;
                    self.job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => self.job = None,
            }
        }
        if !open && let Some((_, cancel, _)) = &self.job {
            cancel.store(true, Ordering::Relaxed);
        }
        open
    }

    fn ui(&mut self, ui: &mut egui::Ui, cache: &std::path::Path) {
        let name = self.input.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        ui.add(egui::Label::new(egui::RichText::new(name).strong()).wrap());
        let Some(from) = self.from else {
            ui.label("This file's sample rate could not be read.");
            return;
        };
        let options = targets(from);
        if options.is_empty() {
            ui.label(format!("Moosik does not upsample from {}.", rate_label(from)));
            return;
        }
        let busy = self.job.is_some();
        ui.add_enabled_ui(!busy, |ui| {
            egui::Grid::new("up-grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("To");
                egui::ComboBox::from_id_salt("up-to").width(ui.available_width().max(160.0)).selected_text(format!("{} → {}", rate_label(from), rate_label(self.to))).show_ui(ui, |ui| {
                    for r in options {
                        ui.selectable_value(&mut self.to, r, rate_label(r));
                    }
                });
                ui.end_row();
                ui.label("Filter");
                ui.vertical(|ui| {
                    ui.radio_value(&mut self.keep, Keep::Stopband, "Stopband from Nyquist").on_hover_text("Nothing above the original's Nyquist survives: 150 dB down from there.");
                    ui.radio_value(&mut self.keep, Keep::Originals, "Keep the original samples").on_hover_text("The filter gives every output that falls on an original sample's time as that sample, bit for bit, as decoded: all of them at ×2, ×4, ×8, one in every few otherwise (one in 147 at 44.1 → 48 kHz). The file's gain and format conversion still apply to them. The cut is centred on Nyquist.");
                    let apod_ok = Rates::new(from, self.to).is_some_and(|r| r.fits(Keep::Apodizing));
                    if !apod_ok && self.keep == Keep::Apodizing {
                        self.keep = Keep::Stopband;
                    }
                    ui.add_enabled_ui(apod_ok, |ui| ui.radio_value(&mut self.keep, Keep::Apodizing, "Apodizing"))
                        .inner.on_hover_text("150 dB down from where the original's own filter may start (0.4535 × its rate): whatever that filter left above there, its ringing included, goes. The passband ends a little lower.").on_disabled_hover_text("Not offered at this rate: its filter would be too long. 150 dB down from where the original's own filter may start (0.4535 × its rate): whatever that filter left above there, its ringing included, goes. The passband ends a little lower.");
                });
                ui.end_row();
                ui.label("Phase");
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.phase, Phase::Linear, "Linear").on_hover_text("Every frequency delayed alike; rings before and after a transient.");
                    let min_ok = self.keep == Keep::Stopband && Rates::new(from, self.to).is_some_and(|r| r.min_phase_proven());
                    ui.add_enabled_ui(min_ok, |ui| ui.radio_value(&mut self.phase, Phase::Minimum, "Minimum"))
                        .inner
                        .on_hover_text("Its energy comes after a transient, very little before; every zero proven inside radius 1/(1 − 2⁻¹⁴), about 1 + 2⁻¹⁴. Proven for \"Stopband from Nyquist\" at ×2 and a few other rate pairs only; not 44.1 → 48 or 96 kHz.").on_disabled_hover_text("Needs \"Stopband from Nyquist\" and a rate pair where it is proven. Its energy comes after a transient, very little before; every zero proven inside radius 1/(1 − 2⁻¹⁴), about 1 + 2⁻¹⁴. Proven for \"Stopband from Nyquist\" at ×2 and a few other rate pairs only; not 44.1 → 48 or 96 kHz.");
                    if !min_ok {
                        self.phase = Phase::Linear;
                    }
                });
                ui.end_row();
                ui.label("File");
                ui.vertical(|ui| {
                    ui.radio_value(&mut self.format, Format::I24 { dither: true }, "WAV 24-bit, dithered");
                    ui.radio_value(&mut self.format, Format::I24 { dither: false }, "WAV 24-bit, rounded");
                    ui.radio_value(&mut self.format, Format::F32, "WAV 32-bit float");
                    // Shaping moves every sample by the errors before it, originals too.
                    let shapes = export::shaper(self.to) != [0.0, 0.0] && self.keep != Keep::Originals;
                    ui.radio_value(&mut self.format, Format::I16 { shaped: shapes }, if shapes { "WAV 16-bit, noise shaped" } else { "WAV 16-bit, dithered" })
                        .on_hover_text("Noise shaping moves the 16-bit noise above 20 kHz; below about 60 kHz there is no room for it, and with \"Keep the original samples\" it would move them.");
                    if let Format::I16 { shaped } = &mut self.format {
                        *shaped = shapes;
                    }
                });
                ui.end_row();
            });
        });
        ui.add_space(6.0);
        if let Some((_, cancel, progress)) = &self.job {
            ui.horizontal(|ui| {
                ui.spinner();
                let p = progress.load(Ordering::Relaxed);
                ui.label(format!("Working… {:.0}%", f64::from(p) / 10.0));
                if ui.button("Cancel").clicked() {
                    cancel.store(true, Ordering::Relaxed);
                }
            });
        } else if ui.button("Save as…").clicked() {
            let stem = self.input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "upsampled".into());
            let mut dlg = rfd::FileDialog::new().set_title("Save the upsampled file").add_filter("WAV", &["wav"]).set_file_name(format!("{stem} {}.wav", rate_label(self.to).replace(' ', "")));
            if let Some(music) = std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("Music")) {
                dlg = dlg.set_directory(music);
            }
            if let Some(out) = dlg.save_file() {
                self.start(out, cache.to_path_buf());
            }
        }
        if !self.status.is_empty() {
            ui.add_space(4.0);
            ui.add(egui::Label::new(egui::RichText::new(&self.status).size(11.5)).wrap());
        }
    }

    fn start(&mut self, out: PathBuf, cache: PathBuf) {
        let (Some(from), to) = (self.from, self.to) else { return };
        let Some(rates) = Rates::new(from, to) else { return };
        let (keep, phase, format, input) = (self.keep, self.phase, self.format, self.input.clone());
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(AtomicU32::new(0));
        let (c, p) = (cancel.clone(), progress.clone());
        self.status.clear();
        std::thread::Builder::new()
            .name("upsample-export".into())
            .spawn(move || {
                let r = (|| {
                    if c.load(Ordering::Relaxed) {
                        return Err("cancelled".to_string());
                    }
                    let f = match super::play::cached_filter(rates, keep, phase) {
                        Some(f) => f,
                        None => {
                            let built = Arc::new(
                                Filter::build(rates, keep, phase, Some(&cache), &c).ok_or_else(|| {
                                    if c.load(Ordering::Relaxed) {
                                        "cancelled".to_string()
                                    } else {
                                        "no certified filter for this rate".to_string()
                                    }
                                })?,
                            );
                            super::play::remember_filter(built.clone());
                            built
                        }
                    };
                    let how = format!(
                        "Filter ({:?}, {:?} phase): {} taps, passband within ±{:.1e}, stopband {:.1} dB (proven).",
                        f.keep,
                        f.phase,
                        f.taps.len(),
                        f.cert.pass,
                        f.cert.stop_db()
                    );
                    export::export(&input, &out, &f, format, &c, &p).map(|r| (r, how))
                })();
                let _ = tx.send(r.map_err(|e: String| if e == "cancelled" { "Cancelled; nothing was saved.".into() } else { e }));
            })
            .ok();
        self.job = Some((rx, cancel, progress));
    }
}

/// A window closed or replaced stops its work.
impl Drop for Dialog {
    fn drop(&mut self) {
        if let Some((_, cancel, _)) = &self.job {
            cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_tiny_wav(path: &std::path::Path, sr: u32, frames: usize) {
        let ch = 2u16;
        let bits = 16u16;
        let data_bytes = (frames * ch as usize * 2) as u32;
        let mut b = Vec::with_capacity(44 + data_bytes as usize);
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // PCM
        b.extend_from_slice(&ch.to_le_bytes());
        b.extend_from_slice(&sr.to_le_bytes());
        b.extend_from_slice(&(sr * ch as u32 * 2).to_le_bytes());
        b.extend_from_slice(&(ch * 2).to_le_bytes());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let s = ((i as f64 * 0.1).sin() * 8000.0) as i16;
            b.extend_from_slice(&s.to_le_bytes());
            b.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn r2_6_export_reuses_playback_filter_without_rebuilding() {
        let root = std::env::temp_dir().join(format!("moosik-r2-6-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let play_cache = root.join("play-cache");
        let export_cache = root.join("export-cache");
        std::fs::create_dir_all(&play_cache).unwrap();
        std::fs::create_dir_all(&export_cache).unwrap();
        let in_wav = root.join("in.wav");
        let out_wav = root.join("out.wav");
        write_tiny_wav(&in_wav, 48_000, 256);

        let rates = Rates::new(48_000, 96_000).unwrap();
        // Warm playback's in-memory filter store until ready.
        let t_play = std::time::Instant::now();
        let play_f = loop {
            if let Some(f) = super::super::play::filter_for(rates, Keep::Stopband, Phase::Linear, &play_cache) {
                break f;
            }
            assert!(t_play.elapsed() < std::time::Duration::from_secs(60), "playback filter build timed out");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert!(play_f.cert.ok);

        // Export with a fresh empty cache dir: if export reuses playback's filter,
        // Filter::build is never called and no certificate cache file is written here.
        let mut dlg = Dialog::new(in_wav);
        dlg.to = 96_000;
        dlg.keep = Keep::Stopband;
        dlg.phase = Phase::Linear;
        let t_exp = std::time::Instant::now();
        dlg.start(out_wav.clone(), export_cache.clone());
        let rx = dlg.job.take().expect("export job spawned").0;
        let res = rx.recv().expect("export result").expect("export ok");
        let exp_ms = t_exp.elapsed().as_secs_f64() * 1e3;
        eprintln!("[r2_6] export finished in {exp_ms:.1} ms, frames_out={}", res.0.frames_out);
        assert!(res.0.frames_out > 0 && out_wav.is_file());
        let cert_file = export_cache.join("upsample-certificates.txt");
        let rebuilt = cert_file.exists();
        let _ = std::fs::remove_dir_all(&root);
        assert!(!rebuilt, "export rebuilt the filter (wrote upsample-certificates.txt) even though playback already held it");
    }
}

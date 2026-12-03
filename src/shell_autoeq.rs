//! Headphone EQ (1.6.2): AutoEq's headphones, searched as you type,
//! equalized by autoeq.app, then used in Moosik's EQ or saved for other apps.
//! Settings → Pro tools and → Headphones open it, and so does Analyze's EQ.
//! Every request runs on a thread.

use super::*;
use crate::autoeq::{self, Catalog, Kind, Made, Measurement, Settings};
use crate::spectrum::eq::EqBand;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};

/// What a request's thread brings back.
enum Done {
    List(Result<Catalog, String>),
    /// Into Moosik's EQ: the headphones, preamp, bands, and a note.
    Used(Result<(String, f32, Vec<EqBand>, String), String>),
    /// Files for other apps: the folder, the files written, what failed.
    Saved(Result<(PathBuf, usize, Vec<String>), String>),
}

#[derive(Default)]
pub(crate) struct HeadphoneEq {
    pub(crate) open: bool,
    catalog: Option<Arc<Catalog>>,
    rx: Option<mpsc::Receiver<Done>>,
    query: String,
    hits: Vec<usize>,
    searched: Option<String>,
    pick: Option<usize>,
    meas: usize,
    target: usize,
    settings: Option<Settings>,
    status: String,
    /// Moosik's EQ when "Use in Moosik" was pressed: the answer goes in only
    /// onto that EQ, never over a change made while autoeq.app answered.
    asked: Option<(Vec<EqBand>, f32, bool)>,
}

/// autoeq.app's parametric EQ for Moosik, kept for next time; else the one
/// kept from before.
fn use_in_moosik(dir: PathBuf, name: String, m: Measurement, s: Settings) -> Done {
    let fresh = autoeq::equalize(&name, &m, &s, Kind::Parametric).and_then(|made| {
        let Made::Filters { preamp, filters } = &made else { return Err("autoeq.app answered with another kind of equalizer".into()) };
        // Kept as well: a headphone done once also works offline.
        let _ = autoeq::write(&dir, &name, Kind::Parametric, &made);
        Ok((*preamp as f32, autoeq::bands(filters)))
    });
    Done::Used(match fresh {
        Ok((preamp, bands)) => Ok((name, preamp, bands, String::new())),
        Err(e) => match autoeq::kept(&dir, &name) {
            Some((preamp, bands)) => Ok((name, preamp, bands, format!(" ({e}; the profile made for it before was used.)"))),
            None => Err(e),
        },
    })
}

/// Every kind for other apps, and the read-me.
fn save_for_apps(dir: PathBuf, name: String, m: Measurement, s: Settings) -> Done {
    let mut folder = None;
    let (mut written, mut failed) = (0, Vec::new());
    for kind in [Kind::Parametric, Kind::Graphic, Kind::Fixed10, Kind::Fixed31, Kind::Uapp, Kind::TenPeaks] {
        match autoeq::equalize(&name, &m, &s, kind).and_then(|made| autoeq::write(&dir, &name, kind, &made)) {
            Ok(f) => {
                folder = Some(f);
                written += 1;
            }
            Err(e) => failed.push(format!("{kind:?}: {e}")),
        }
    }
    Done::Saved(match folder {
        Some(f) => autoeq::write_readme(&dir, &name, &m, &s).map(|()| (f, written, failed)),
        None => Err(failed.first().cloned().unwrap_or_else(|| "nothing was made".into())),
    })
}

impl MoosikApp {
    fn heq_start(&mut self, f: impl FnOnce() -> Done + Send + 'static) {
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new().name("autoeq".into()).spawn(move || { let _ = tx.send(f()); }) {
            Ok(_) => self.shell.heq.rx = Some(rx),
            Err(_) => self.shell.heq.status = "Could not start the request.".into(),
        }
    }

    fn heq_poll(&mut self) {
        let Some(rx) = &self.shell.heq.rx else { return };
        let done = match rx.try_recv() {
            Ok(d) => d,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.shell.heq.rx = None;
                return;
            }
        };
        self.shell.heq.rx = None;
        let asked = self.shell.heq.asked.take();
        let status = match done {
            Done::List(Ok(c)) => {
                self.shell.heq.catalog = Some(Arc::new(c));
                self.shell.heq.searched = None;
                String::new()
            }
            Done::List(Err(e)) => format!("AutoEq's headphone list could not be loaded: {e}"),
            Done::Used(Ok((name, _, _, _))) if asked != Some(self.eq_now()) => {
                format!("The EQ was changed while autoeq.app was answering, so {name} was not put in. Use in Moosik puts it in now.")
            }
            Done::Used(Ok((name, preamp, bands, note))) => {
                let preset = format!("{name} · AutoEq");
                self.spectrum_window.apply_correction(preset.clone(), preamp, bands);
                self.cans_on();
                let bp = if self.engine.as_ref().is_some_and(|e| e.on_bp_stream()) {
                    " Bit-perfect output is on, so the EQ is bypassed: turn it off under Output to hear it."
                } else {
                    ""
                };
                format!("In Moosik's EQ as the preset \"{preset}\", switched on.{note}{bp}")
            }
            Done::Saved(Ok((folder, n, failed))) => {
                let more = if failed.is_empty() { String::new() } else { format!(" Not made: {}.", failed.join("; ")) };
                format!("Saved {n} equalizers and a read-me in {}.{more}", folder.display())
            }
            Done::Used(Err(e)) | Done::Saved(Err(e)) => e,
        };
        self.shell.heq.status = status;
    }

    /// Moosik's EQ as "Use in Moosik" sets it: the bands, the preamp, on.
    fn eq_now(&self) -> (Vec<EqBand>, f32, bool) {
        let eq = self.spectrum_window.eq_state.lock().unwrap();
        (eq.bands.clone(), eq.preamp_db, eq.enabled)
    }

    /// The window, when open (both layouts). Analyze's EQ asks for it too.
    /// A request's answer is taken as it arrives, the window open or not.
    pub(crate) fn headphone_eq_window(&mut self, ctx: &egui::Context) {
        if std::mem::take(&mut self.spectrum_window.want_headphone_eq) {
            self.shell.heq.open = true;
        }
        self.heq_poll();
        if self.shell.heq.open {
            let mut open = true;
            egui::Window::new("Headphone EQ (AutoEq)")
                .open(&mut open)
                .default_width(460.0)
                .min_width(320.0)
                .resizable(true)
                .collapsible(false)
                .show(ctx, |ui| self.heq_ui(ui));
            self.shell.heq.open &= open;
        }
        if self.shell.heq.rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn heq_ui(&mut self, ui: &mut egui::Ui) {
        let dim = ui.visuals().weak_text_color();
        let small = |t: String| RichText::new(t).size(11.5).color(dim);
        let busy = self.shell.heq.rx.is_some();
        let Some(cat) = self.shell.heq.catalog.clone() else {
            if busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(small("Loading AutoEq's headphone list…".into()));
                });
            } else if self.shell.heq.status.is_empty() {
                let dir = autoeq::dir();
                self.heq_start(move || {
                    Done::List(autoeq::load(&dir).map(Ok::<Catalog, String>).unwrap_or_else(|| {
                        autoeq::refresh(&dir).and_then(|_| autoeq::load(&dir).ok_or_else(|| "the list did not read".into()))
                    }))
                });
            } else {
                ui.label(small(self.shell.heq.status.clone()));
                if ui.button("Try again").clicked() {
                    self.shell.heq.status.clear();
                }
            }
            return;
        };
        let h = &mut self.shell.heq;
        ui.horizontal(|ui| {
            let label = ui.label("Search AutoEq");
            ui.add(egui::TextEdit::singleline(&mut h.query).hint_text("e.g. hd650 or airpods pro 2").desired_width(f32::INFINITY))
                .labelled_by(label.id);
        });
        if h.searched.as_deref() != Some(h.query.as_str()) {
            h.hits = cat.search(&h.query, 40);
            h.searched = Some(h.query.clone());
        }
        // The hit list takes whatever height the window has left over, measured
        // against how tall everything below it was last frame; 170 at least.
        let below_id = ui.id().with("heq_below");
        let below = ui.data(|d| d.get_temp::<f32>(below_id)).unwrap_or(0.0);
        let list_h = (ui.available_height() - below).max(170.0);
        egui::ScrollArea::vertical().id_salt("heq_hits").max_height(list_h).auto_shrink([false, true]).show(ui, |ui| {
            for &i in &h.hits {
                let ms = &cat.measurements[i];
                let by = if ms.len() > 1 { format!("{} measurements", ms.len()) } else { ms[0].source.clone() };
                let label = format!("{}   ·  {by}", cat.names[i]);
                if ui.selectable_label(h.pick == Some(i), label).clicked() {
                    h.pick = Some(i);
                    h.meas = 0;
                    h.settings = None;
                }
            }
        });
        let below_top = ui.cursor().top();
        if h.query.trim().is_empty() {
            ui.label(small(format!("{} headphones and earphones from AutoEq. Spelling and spaces need not be exact.", cat.names.len())));
        } else if h.hits.is_empty() {
            ui.label(small("Nothing matches. Fewer words, or another spelling?".into()));
        }
        let mut act = None;
        if let Some(i) = h.pick {
            ui.separator();
            ui.label(RichText::new(&cat.names[i]).strong().size(14.0));
            let ms = &cat.measurements[i];
            h.meas = h.meas.min(ms.len() - 1);
            let m = &ms[h.meas];
            let fits = cat.targets_for(m);
            if h.settings.is_none() || !fits.contains(&h.target) {
                h.target = fits[0];
                h.settings = Some(Settings::for_target(&cat.targets[h.target]));
            }
            let mut s = h.settings.clone().expect("set above");
            egui::Grid::new("heq_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Measured by");
                egui::ComboBox::from_id_salt("heq_meas").selected_text(m.label()).width(ui.available_width().max(200.0)).show_ui(ui, |ui| {
                    for (k, mm) in ms.iter().enumerate() {
                        if ui.selectable_label(h.meas == k, mm.label()).clicked() {
                            h.meas = k;
                            h.settings = None;
                        }
                    }
                });
                ui.end_row();
                ui.label("Target");
                egui::ComboBox::from_id_salt("heq_target").selected_text(cat.targets[h.target].label.clone()).width(ui.available_width().max(200.0)).show_ui(ui, |ui| {
                    for (n, &t) in fits.iter().enumerate() {
                        let rec = n == 0 && cat.targets[t].recommended.iter().any(|f| f.fits(m));
                        let label = if rec { format!("{} (recommended)", cat.targets[t].label) } else { cat.targets[t].label.clone() };
                        if ui.selectable_label(h.target == t, label).clicked() {
                            h.target = t;
                            s = Settings::for_target(&cat.targets[t]);
                        }
                    }
                });
                ui.end_row();
                ui.label("Bass boost");
                ui.add(egui::Slider::new(&mut s.bass.gain, -10.0..=20.0).step_by(0.5).suffix(" dB"));
                ui.end_row();
            });
            ui.collapsing("Advanced", |ui| {
                egui::Grid::new("heq_more").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Treble boost");
                    ui.add(egui::Slider::new(&mut s.treble, -10.0..=10.0).step_by(0.5).suffix(" dB"));
                    ui.end_row();
                    ui.label("Tilt");
                    ui.add(egui::Slider::new(&mut s.tilt, -1.0..=1.0).step_by(0.1).suffix(" dB/oct"));
                    ui.end_row();
                    ui.label("Max gain");
                    ui.add(egui::Slider::new(&mut s.max_gain, 0.0..=20.0).step_by(0.5).suffix(" dB"));
                    ui.end_row();
                });
                if ui.small_button("autoeq.app's settings").clicked() {
                    s = Settings::for_target(&cat.targets[h.target]);
                }
            });
            if h.settings.is_some() {
                h.settings = Some(s.clone());
            }
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("Use in Moosik")).on_hover_text("Have autoeq.app make it, then put it in Moosik's EQ as a preset").clicked() {
                    act = Some((true, cat.names[i].clone(), m.clone(), s.clone()));
                }
                if ui.add_enabled(!busy, egui::Button::new("Save for other apps"))
                    .on_hover_text("Equalizer APO, Peace, Wavelet, JamesDSP, USB Audio Player PRO, and equalizers with 10 or 31 sliders")
                    .clicked()
                {
                    act = Some((false, cat.names[i].clone(), m.clone(), s.clone()));
                }
                if busy {
                    ui.spinner();
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("Open folder").on_hover_text("Where the files for other apps are saved").clicked() {
                let dir = autoeq::dir();
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::process::Command::new("explorer").arg(&dir).spawn();
            }
        });
        if !self.shell.heq.status.is_empty() {
            ui.label(small(self.shell.heq.status.clone()));
        }
        ui.add_space(4.0);
        ui.label(RichText::new("Made by autoeq.app (AutoEq). Only the headphones' name, the measurement and these settings are sent; \
            no sample rate to choose, Moosik fits each song's own.").size(11.0).color(dim));
        if ui.checkbox(&mut self.appearance.autoeq_check, "Check AutoEq's headphone list when Moosik starts").changed() {
            save_appearance(&moosik_dir(), &self.appearance);
        }
        let below_h = ui.min_rect().bottom() - below_top;
        ui.data_mut(|d| d.insert_temp(below_id, below_h));
        if let Some((moosik, name, m, s)) = act {
            let dir = autoeq::dir();
            self.shell.heq.status = format!("Asking autoeq.app for {name}…");
            if moosik {
                self.shell.heq.asked = Some(self.eq_now());
                self.heq_start(move || use_in_moosik(dir, name, m, s));
            } else {
                self.heq_start(move || save_for_apps(dir, name, m, s));
            }
        }
    }

    /// Settings → Pro tools: the 1.6.2 tools, from one place.
    pub(super) fn pro_tools_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        ui.horizontal_wrapped(|ui| {
            let song = self.current_index.is_some();
            if ui.add_enabled(song, egui::Button::new("Measure this song"))
                .on_hover_text("Loudness, true peak, dynamic range (DR), clipping, the bits it uses and FLAC's check; \
                    then compare it with another master or take a blind test")
                .on_disabled_hover_text("Play a song first")
                .clicked()
            {
                self.measure_current();
            }
            if ui.button("Headphone EQ (AutoEq)…").clicked() {
                self.shell.heq.open = true;
            }
            if ui.button("BPM, beats and sections").on_hover_text("Analyze, with the Harmony panel open").clicked() {
                self.appearance.visual.harmony_panel = true;
                save_appearance(&moosik_dir(), &self.appearance);
                self.set_mode(UiMode::Analyze);
                self.shell.more_open = false;
            }
        });
        ui.label(RichText::new("Crossfeed and room correction are under Headphones below, tempo and key under Practice. \
            The full EQ is in Analyze → Controls.").size(11.0).color(tok.faint));
        self.test_signals_ui(ui, tok);
        self.library_check_ui(ui, tok);
        self.eq_blind_test_ui(ui, tok);
    }

    /// Settings → Pro tools → EQ blind test (1.6.3): the song playing through
    /// two EQs, levels matched, A, B and an unknown X.
    fn eq_blind_test_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        egui::CollapsingHeader::new("EQ blind test").id_salt("eq_blind_test").show(ui, |ui| {
            ui.label(RichText::new("Can you hear the difference between two EQs? The first minutes of this song through each, \
                loudness matched (a louder EQ would win for being louder), then which one an unknown X is.").size(11.0).color(tok.dim));
            let choices = self.spectrum_window.eq_choices();
            let (mut a, mut b) = self.shell.eq_abx_pick;
            if a == b && choices.len() > 1 {
                b = (a + 1) % choices.len();
            }
            a = a.min(choices.len() - 1);
            b = b.min(choices.len() - 1);
            ui.horizontal(|ui| {
                for (label, pick) in [("A", &mut a), ("B", &mut b)] {
                    egui::ComboBox::from_id_salt(("eq_abx", label)).selected_text(format!("{label}: {}", choices[*pick].0)).show_ui(ui, |ui| {
                        for (i, c) in choices.iter().enumerate() {
                            ui.selectable_value(pick, i, c.0.as_str());
                        }
                    });
                }
            });
            self.shell.eq_abx_pick = (a, b);
            let Some(song) = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone()) else {
                ui.label(RichText::new("Play a song first.").size(11.0).color(tok.dim));
                return;
            };
            // What A and B are, as ids: a different pair ends a test under way.
            let ids = (song.clone(), std::path::PathBuf::from(format!("eq:{a}:{b}")));
            let (ca, cb) = (choices[a].clone(), choices[b].clone());
            let names = [format!("A ({})", ca.0), format!("B ({})", cb.0)];
            let started = crate::abx_run(ui, &mut self.shell.eq_abx, (&ids.0, &ids.1), [names[0].as_str(), names[1].as_str()],
                "Start the blind test", "Load this song through both EQs and start",
                move || crate::measure::Job::eq_abx(song, (ca.1, ca.2), (cb.1, cb.2)));
            if started && self.play_state == PlayState::Playing {
                self.toggle_play_pause();
            }
        });
    }

    /// Settings → Pro tools → Check the whole library (1.6.3).
    fn library_check_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        use std::sync::atomic::Ordering;
        egui::CollapsingHeader::new("Check the whole library").id_salt("library_check").show(ui, |ui| {
            ui.label(RichText::new("Measures every song in Settings → Library in the background and lists what stands out: damaged FLAC, \
                padded bit depth, lossless files cut off like a lossy encoder's, heavy clipping, a squashed DR, an inverted-looking channel, \
                and the same master twice. Each song is read twice, so a big library takes hours; it can be stopped, and carries on \
                where it stopped. Nothing is changed.").size(11.0).color(tok.dim));
            let running = self.shell.audit.as_ref().filter(|j| !j.finished.load(Ordering::Relaxed)).map(|j| (j.done.load(Ordering::Relaxed), j.total));
            match running {
                Some((done, total)) => {
                    ui.horizontal(|ui| {
                        ui.add(egui::ProgressBar::new(done as f32 / total.max(1) as f32).desired_width(200.0).text(format!("{done} of {total}")));
                        if ui.small_button("Stop").clicked()
                            && let Some(j) = &self.shell.audit
                        {
                            j.cancel.store(true, Ordering::Relaxed);
                        }
                    });
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
                }
                None => {
                    if let Some(j) = self.shell.audit.take() {
                        self.shell.audit_rows = None;
                        drop(j);
                    }
                    let any = !self.library_is_empty();
                    if ui.add_enabled(any, egui::Button::new("Check the library"))
                        .on_disabled_hover_text("Add music folders in Settings → Library first")
                        .clicked()
                    {
                        let paths = self.library_paths();
                        self.shell.audit = Some(crate::audit::Job::start(moosik_dir(), paths));
                    }
                }
            }
            // What has been found: the live job's rows, or the last check's.
            let rows: Vec<crate::audit::Row> = match &self.shell.audit {
                Some(j) => j.rows.lock().map(|r| r.clone()).unwrap_or_default(),
                None => self.shell.audit_rows.get_or_insert_with(|| crate::audit::load(&moosik_dir())).clone(),
            };
            if rows.is_empty() {
                return;
            }
            let flagged: Vec<(&crate::audit::Row, Vec<String>)> = rows.iter().map(|r| (r, crate::audit::findings(r))).filter(|(_, f)| !f.is_empty()).collect();
            let dups = crate::audit::duplicates(&rows);
            ui.label(RichText::new(format!("{} songs checked: {} with something to note, {} songs that are the same master twice.",
                rows.len(), flagged.len(), dups.len())).size(12.0));
            egui::ScrollArea::vertical().id_salt("library_check_rows").max_height(220.0).show(ui, |ui| {
                for (r, f) in flagged.iter().take(300) {
                    let name = r.path.file_name().map_or_else(|| r.path.to_string_lossy().into_owned(), |n| n.to_string_lossy().into_owned());
                    ui.label(RichText::new(format!("{name}: {}", f.join("; "))).size(11.0)).on_hover_text(r.path.to_string_lossy());
                }
                for g in dups.iter().take(100) {
                    let names: Vec<String> = g.iter().map(|&i| rows[i].path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())).collect();
                    ui.label(RichText::new(format!("Same master: {}", names.join("  =  "))).size(11.0).color(tok.dim));
                }
            });
            if ui.small_button("Save as CSV…").clicked()
                && let Some(to) = rfd::FileDialog::new().set_title("Save the library check").add_filter("CSV", &["csv"]).set_file_name("library-check.csv").save_file()
            {
                self.shell.audit_msg = Some(match std::fs::write(&to, crate::audit::to_csv(&rows)) {
                    Ok(()) => format!("Saved {}", to.display()),
                    Err(e) => format!("Not saved: {e}"),
                });
            }
            if let Some(m) = &self.shell.audit_msg {
                ui.label(RichText::new(m.as_str()).size(11.0).color(tok.dim));
            }
        });
    }

    /// Settings → Pro tools → Test signals (1.6.3).
    fn test_signals_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        use crate::signals::{hearing_at, Signal, DEFAULT_DBFS, MAX_DBFS};
        egui::CollapsingHeader::new("Test signals").id_salt("test_signals").show(ui, |ui| {
            ui.label(RichText::new("Turn your volume down before the first one. They start quiet and never go above the cap; \
                they play on the normal output, never through bit-perfect, and the song pauses for them.").size(11.0).color(tok.dim));
            let mut db = self.shell.sig_db.unwrap_or(DEFAULT_DBFS);
            if ui.add(egui::Slider::new(&mut db, -40.0..=MAX_DBFS).suffix(" dBFS").text("level")).changed() {
                self.shell.sig_db = Some(db);
            }
            let playing = self.audition.is_some().then_some(self.shell.sig_playing).flatten();
            ui.horizontal_wrapped(|ui| {
                for s in Signal::ALL {
                    if ui.add_enabled(playing.is_none(), egui::Button::new(s.label())).on_hover_text(s.tip()).clicked() {
                        if self.play_state == PlayState::Playing {
                            self.toggle_play_pause();
                        }
                        self.audition = Some(crate::audition::Player::of(s.make(db)));
                        self.shell.sig_playing = Some((s, Instant::now()));
                        if s == Signal::Hearing {
                            self.shell.heard_up_to = None;
                        }
                    }
                }
            });
            if let Some((s, since)) = playing {
                ui.horizontal(|ui| {
                    if s == Signal::Hearing {
                        let f = hearing_at(since.elapsed().as_secs_f32());
                        ui.label(RichText::new(format!("{:.1} kHz", f / 1000.0)).size(13.0).strong());
                        if ui.button("Can't hear it").clicked() {
                            self.shell.heard_up_to = Some(f);
                            self.audition = None;
                        }
                    }
                    if ui.small_button("Stop").clicked() {
                        self.audition = None;
                    }
                });
            }
            if self.toy("graffiti") {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Spectral graffiti:").size(11.5));
                    ui.add(egui::TextEdit::singleline(&mut self.shell.graffiti).desired_width(160.0).char_limit(crate::signals::GRAFFITI_MAX)
                        .hint_text("a word"));
                    let ok = playing.is_none() && !crate::signals::graffiti_columns(&self.shell.graffiti).iter().all(|c| *c == 0);
                    if ui.add_enabled(ok, egui::Button::new("Play it")).on_hover_text("Open Analyze with the Spectrogram or Waterfall style and a log axis up to 10 kHz or more: \
                        the word is written between 2 and 8 kHz").clicked()
                        && let Some(c) = crate::signals::graffiti(&self.shell.graffiti, db)
                    {
                        if self.play_state == PlayState::Playing {
                            self.toggle_play_pause();
                        }
                        self.audition = Some(crate::audition::Player::of(c));
                        self.found("graffiti");
                    }
                });
            }
            if let Some(f) = self.shell.heard_up_to {
                ui.label(RichText::new(format!("You heard up to about {:.1} kHz. Most adults hear to 15–17 kHz, less with the years; \
                    headphones and the level change this too. For fun, not a hearing test.", f / 1000.0)).size(11.5).color(tok.dim));
            }
        });
    }

    /// Open Info and measure the playing song, unless it is measured already.
    fn measure_current(&mut self) {
        let Some(idx) = self.current_index else { return };
        let path = self.playlist[idx].path.clone();
        self.info_open = true;
        let done = self.measure.done.as_ref().is_some_and(|(p, _)| *p == path);
        let running = self.measure.job.as_ref().is_some_and(|j| j.path == path);
        if !done && !running {
            if let Some(j) = self.measure.job.take() {
                j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            self.measure.job = Some(crate::measure::Job::start(path));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;

    /// "Use in Moosik"'s answer goes in as it arrives, with the window closed
    /// too, and not later over the EQ; one that arrives after the EQ was
    /// changed stays out, and the change stays.
    #[test]
    fn an_answer_goes_in_when_it_arrives_unless_the_eq_changed() {
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
        h.step();
        let profile = vec![EqBand { gain_db: 3.0, ..EqBand::default_peak(1_000.0) }];
        let asked = |app: &mut MoosikApp| {
            let (tx, rx) = mpsc::channel();
            app.shell.heq.asked = Some(app.eq_now());
            app.shell.heq.rx = Some(rx);
            app.shell.heq.open = false;
            tx
        };
        let tx = asked(h.state_mut());
        tx.send(Done::Used(Ok(("HD 650".into(), -4.5, profile.clone(), String::new())))).unwrap();
        h.step();
        assert!(h.state().eq_now() == (profile.clone(), -4.5, true), "in, with the window closed");
        assert!(h.state().shell.heq.rx.is_none() && h.state().shell.heq.asked.is_none());

        let tx = asked(h.state_mut());
        {
            let mut eq = h.state().spectrum_window.eq_state.lock().unwrap();
            eq.bands[0].gain_db = 1.0;
            eq.bump();
        }
        let mine = h.state().eq_now();
        tx.send(Done::Used(Ok(("HD 600".into(), -2.0, vec![EqBand::default_peak(200.0)], String::new())))).unwrap();
        h.step();
        assert!(h.state().eq_now() == mine, "the change made meanwhile stays");
        assert!(h.state().shell.heq.status.contains("was not put in"), "{}", h.state().shell.heq.status);
    }
}

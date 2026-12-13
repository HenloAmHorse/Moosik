//! Settings → Storage (1.6.2): what Moosik keeps on this computer, how much
//! each part takes, and the parts that can go. Sizes are measured on a
//! thread. A removal goes through the code that owns those files, with its
//! own checks: the local model packs (only Moosik's own folders and files,
//! nothing while a model runs or downloads) and the YouTube cache (never a
//! playlist's song).

use super::*;
use crate::lyrics::local_ai;
use crate::youtube;
use std::path::Path;
use std::sync::mpsc;

/// What a part's button does.
#[derive(Clone, Copy, Debug)]
enum Act {
    None,
    /// Remove an installed translation model.
    Model(&'static local_ai::Pack),
    /// Discard a model's unfinished, or left-behind, download.
    Staged(&'static local_ai::Pack),
    /// Clear the songs and videos played from YouTube, but the playlist's.
    YouTube,
    /// Clear every analysis (Analyze's Clear All: nothing on screen, no
    /// legacy file, nothing while an analysis can still write).
    Analyses,
    /// Open the downloads folder.
    Open,
}

impl PartialEq for Act {
    fn eq(&self, o: &Self) -> bool {
        match (self, o) {
            (Act::Model(a), Act::Model(b)) | (Act::Staged(a), Act::Staged(b)) => a.id == b.id,
            _ => std::mem::discriminant(self) == std::mem::discriminant(o),
        }
    }
}

#[derive(Debug)]
struct Part {
    label: String,
    bytes: u64,
    act: Act,
}

/// The measured parts and the drive's free bytes.
type Survey = (Vec<Part>, Option<u64>);

#[derive(Default)]
pub(crate) struct Storage {
    survey: Option<Survey>,
    rx: Option<mpsc::Receiver<Survey>>,
    /// True once the survey thread failed to start or died before answering,
    /// so subsequent frames do not respawn it in a tight loop.
    failed: bool,
    /// The part whose removal waits for a second click.
    armed: Option<usize>,
    status: String,
}

/// Bytes under `p` (a file, or a folder and everything in it), not
/// following links or junctions.
fn bytes(p: &Path) -> u64 {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.is_symlink() => 0,
        Ok(m) if m.is_dir() => std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| bytes(&e.path())).sum(),
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

fn size(b: u64) -> String {
    match b {
        b if b >= 1_000_000_000 => format!("{:.1} GB", b as f64 / 1e9),
        b if b >= 1_000_000 => format!("{:.0} MB", b as f64 / 1e6),
        b => format!("{} KB", b.div_ceil(1000)),
    }
}

/// A model's name without its quantisation and runtime, which every pack
/// has one of.
fn short(pack: &local_ai::Pack) -> &str {
    pack.label.split(" (").next().unwrap_or(pack.label)
}

/// Every part of the profile folder `moosik`, the translation models'
/// folder `models` (inside it, but for tests) and the downloads folder.
/// Empty parts are left out.
fn survey(moosik: &Path, models: &Path, downloads: &Path) -> Vec<Part> {
    let chosen = std::fs::read_to_string(models.join("chosen-model.txt")).unwrap_or_default();
    let mut parts = Vec::new();
    let mut packs = 0;
    for &pack in local_ai::PACKS {
        let name = short(pack);
        let n = bytes(&local_ai::pack_dir(models, pack));
        if n > 0 {
            let chosen = if chosen.trim() == pack.id { " · selected" } else { "" };
            parts.push(Part { label: format!("{name}{chosen}"), bytes: n, act: Act::Model(pack) });
        }
        let staged = bytes(&models.join(".staging").join(pack.id));
        if staged > 0 {
            parts.push(Part { label: format!("Unfinished download: {name}"), bytes: staged, act: Act::Staged(pack) });
        }
        packs += n + staged;
    }
    let cache = moosik.join("cache");
    let played = bytes(&youtube::cache_dir(moosik));
    let mut other = 0;
    for e in std::fs::read_dir(moosik).into_iter().flatten().flatten() {
        if !matches!(e.file_name().to_str(), Some("local-ai" | "cache" | "tools" | "models")) {
            other += bytes(&e.path());
        }
    }
    for (label, n, act) in [
        ("Other translation files", bytes(models).saturating_sub(packs), Act::None),
        ("Analyses (spectrum, chords, beats)", bytes(&cache).saturating_sub(played), Act::Analyses),
        ("Played from YouTube", played, Act::YouTube),
        ("YouTube components (yt-dlp, Deno)", bytes(&moosik.join("tools")), Act::None),
        ("Chord model", bytes(&moosik.join("models")), Act::None),
        ("Settings, library and logs", other, Act::None),
        ("Downloaded songs", bytes(downloads), Act::Open),
    ] {
        if n > 0 {
            parts.push(Part { label: label.into(), bytes: n, act });
        }
    }
    parts
}

impl MoosikApp {
    /// Settings → Storage.
    pub(super) fn storage_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        let downloads = self.yt_downloads();
        let fetching = self.youtube_fetching();
        let analyses_free = self.spectrum_window.cache_controls_free();
        let mut act_status: Option<String> = None;
        let st = &mut self.shell.storage;
        if let Some(rx) = &st.rx {
            match rx.try_recv() {
                Ok(s) => {
                    st.survey = Some(s);
                    st.rx = None;
                    st.failed = false;
                }
                Err(mpsc::TryRecvError::Empty) => ui.ctx().request_repaint_after(std::time::Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    st.rx = None;
                    st.failed = true;
                    st.status = "Could not finish measuring.".into();
                }
            }
        } else if st.survey.is_none() && !st.failed {
            let (tx, rx) = mpsc::channel();
            let (moosik, models, folder) = (moosik_dir(), local_ai::default_root(), downloads.clone());
            let spawned = std::thread::Builder::new().name("storage-survey".into())
                .spawn(move || { let _ = tx.send((survey(&moosik, &models, &folder), local_ai::free_space(&moosik))); });
            if spawned.is_ok() {
                st.rx = Some(rx);
            } else {
                st.failed = true;
                st.status = "Could not start measuring.".into();
            }
        }
        let small = |t: String| RichText::new(t).size(11.5).color(tok.dim);
        let Some((parts, free)) = &st.survey else {
            if st.failed {
                ui.horizontal(|ui| {
                    let msg = if st.status.is_empty() { "Could not measure storage." } else { &st.status };
                    ui.label(small(msg.into()));
                    if ui.add(egui::Button::new("Try again").small()).clicked() {
                        st.failed = false;
                        st.status.clear();
                    }
                });
            } else {
                ui.label(small("Measuring…".into()));
            }
            return;
        };
        let (mut act, mut refresh) = (None, false);
        let total: u64 = parts.iter().map(|p| p.bytes).sum();
        let free = free.map_or(String::new(), |f| format!(" · {} free", size(f)));
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Moosik uses {}", size(total))).size(15.0).strong().color(tok.ink));
            ui.label(small(free.trim_start_matches(" · ").to_string()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                refresh = ui.add(egui::Button::new("Refresh").small()).clicked();
            });
        });
        // One bar, a segment per part, the same colours as the dots below.
        // Distinct hues that read on both grounds; the theme's accent leads.
        let accent = ui.visuals().selection.stroke.color;
        let colour = |i: usize| [accent, Color32::from_rgb(64, 178, 172), Color32::from_rgb(228, 160, 64),
            Color32::from_rgb(214, 96, 128), Color32::from_rgb(112, 176, 92), Color32::from_rgb(150, 140, 200),
            Color32::from_rgb(140, 140, 140)][i % 7];
        let (bar, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 8.0), egui::Sense::hover());
        ui.painter().rect_filled(bar, 4, tok.chip);
        if total > 0 {
            let mut x = bar.left();
            for (i, p) in parts.iter().enumerate() {
                let w = bar.width() * (p.bytes as f64 / total as f64) as f32;
                let seg = egui::Rect::from_min_max(egui::pos2(x, bar.top()), egui::pos2((x + w).min(bar.right()), bar.bottom()));
                ui.painter().with_clip_rect(bar).rect_filled(seg, 0, colour(i));
                x += w;
            }
        }
        ui.add_space(6.0);
        for (i, p) in parts.iter().enumerate() {
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, colour(i));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let name = match p.act {
                        Act::Model(_) => "Remove",
                        Act::Staged(_) => "Discard",
                        Act::YouTube | Act::Analyses => "Clear",
                        Act::Open => "Open",
                        Act::None => "",
                    };
                    if !name.is_empty() {
                        let armed = st.armed == Some(i);
                        let text = if armed { RichText::new(format!("{name} {}?", size(p.bytes))).color(ui.visuals().warn_fg_color) } else { RichText::new(name) };
                        let busy = (p.act == Act::YouTube && fetching) || (p.act == Act::Analyses && !analyses_free);
                        let b = ui.add_enabled(!busy, egui::Button::new(text).small())
                            .on_disabled_hover_text(if p.act == Act::Analyses {
                                "Waiting for the analysis in progress to finish."
                            } else {
                                "Waiting for a YouTube song to finish arriving."
                            });
                        if b.clicked() {
                            if armed || p.act == Act::Open {
                                act = Some(p.act);
                            } else {
                                st.armed = Some(i);
                            }
                        }
                    }
                    ui.label(RichText::new(size(p.bytes)).color(tok.ink));
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(&p.label).color(tok.ink)).truncate());
                    });
                });
            });
        }
        if !st.status.is_empty() {
            ui.label(small(st.status.clone()));
        }
        ui.add_space(8.0);
        ui.label(RichText::new("Analyses").strong().color(tok.ink));
        let sw = &mut self.spectrum_window;
        let mut compact = crate::spectrum::cache::compact();
        if crate::panels::toggle(ui, &mut compact, "Smaller analysis files")
            .on_hover_text("New analyses are stored losslessly in about two thirds of the space: the same picture, \
                bit for bit. Each file is checked when it is written and when it is opened. Files already saved \
                keep their size until analysed again.")
            .changed()
        {
            crate::spectrum::cache::set_compact(compact);
        }
        let mut limit = sw.analyzer.cache_budget_gb > 0.0;
        if crate::panels::toggle(ui, &mut limit, "Limit the space analyses take")
            .on_hover_text("Past the limit, the analyses opened longest ago are removed after each new one. \
                A removed analysis is made again the next time its song is opened.")
            .changed()
        {
            sw.analyzer.cache_budget_gb = if limit { crate::spectrum::DEFAULT_CACHE_BUDGET_GB } else { 0.0 };
        }
        if limit {
            ui.horizontal(|ui| {
                let mut gb = sw.analyzer.cache_budget_gb;
                if ui.add(egui::Slider::new(&mut gb, 0.5..=200.0).logarithmic(true).text("Limit")
                    .custom_formatter(|v, _| format!("{v:.1} GB")))
                    .on_hover_text("Double-click to reset")
                    .double_clicked()
                {
                    gb = crate::spectrum::DEFAULT_CACHE_BUDGET_GB;
                }
                sw.analyzer.cache_budget_gb = gb.max(0.05);
                if ui.add_enabled(analyses_free, egui::Button::new("Trim now").small())
                    .on_hover_text("Remove the analyses opened longest ago until the rest fit the limit")
                    .clicked()
                {
                    act_status = Some(sw.trim_now());
                }
            });
        }
        sw.persist_settings_if_changed();
        ui.add_space(4.0);
        ui.label(RichText::new("Remove, Discard and Clear ask for a second click. \
            Downloaded songs are yours: Moosik never deletes them.")
            .size(11.0).color(tok.faint));
        if let Some(s) = act_status {
            let st = &mut self.shell.storage;
            st.status = s;
            st.survey = None;
            st.failed = false;
            return;
        }
        if refresh {
            st.survey = None;
            st.failed = false;
            st.armed = None;
        }
        let Some(act) = act else { return };
        let done = match act {
            Act::Model(pack) => local_ai::remove(&local_ai::default_root(), pack)
                .map(|()| format!("{} removed.", short(pack))),
            Act::Staged(pack) => local_ai::discard_staged(&local_ai::default_root(), pack).map(|()| "Download discarded.".to_string()),
            Act::YouTube => {
                let keep = self.youtube_keep();
                let gone = youtube::prune(&youtube::cache_dir(&moosik_dir()), &keep, 0);
                self.youtube_forget_analyses(&gone);
                Ok("Cleared; the playlist's songs and videos were kept.".into())
            }
            Act::Analyses => if self.spectrum_window.clear_all_caches() {
                Ok("Analyses cleared; each is made again when its song is opened.".into())
            } else {
                Err("Some analyses were kept (one in use, or the folder is unavailable).".into())
            },
            Act::Open => std::process::Command::new("explorer").arg(&downloads).spawn().map(|_| String::new())
                .map_err(|e| format!("Could not open {}: {e}", downloads.display())),
            Act::None => Ok(String::new()),
        };
        if matches!(act, Act::Model(_) | Act::Staged(_)) {
            self.lyrics_window.local_files_changed();
        }
        let st = &mut self.shell.storage;
        st.armed = None;
        if act != Act::Open {
            st.survey = None;
            st.failed = false;
        }
        st.status = done.unwrap_or_else(|e| e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_survey_names_each_part_and_skips_links() {
        let root = std::env::temp_dir().join(format!("moosik-storage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (moosik, downloads) = (root.join(".moosik"), root.join("Moosik"));
        let put = |p: &Path, n: usize| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, vec![0u8; n]).unwrap();
        };
        let models = moosik.join("local-ai");
        let pack = local_ai::PACKS[0];
        put(&local_ai::pack_dir(&models, pack).join("m.gguf"), 4000);
        put(&models.join(".staging").join(pack.id).join("m.gguf.part"), 1000);
        std::fs::write(models.join("chosen-model.txt"), pack.id).unwrap();
        put(&models.join(".trash/old/x"), 300);
        put(&moosik.join("cache/v2/a.mix"), 2000);
        put(&youtube::cache_dir(&moosik).join("id.video.webm"), 700);
        put(&moosik.join("tools/youtube/yt-dlp.exe"), 500);
        put(&moosik.join("settings.json"), 10);
        put(&downloads.join("a.opus"), 90);
        let parts = survey(&moosik, &models, &downloads);
        let got: Vec<(String, u64, Act)> = parts.into_iter().map(|p| (p.label, p.bytes, p.act)).collect();
        let name = short(pack);
        let other = pack.id.len() as u64 + 300;
        assert_eq!(got, vec![
            (format!("{name} · selected"), 4000, Act::Model(pack)),
            (format!("Unfinished download: {name}"), 1000, Act::Staged(pack)),
            ("Other translation files".into(), other, Act::None),
            ("Analyses (spectrum, chords, beats)".into(), 2000, Act::Analyses),
            ("Played from YouTube".into(), 700, Act::YouTube),
            ("YouTube components (yt-dlp, Deno)".into(), 500, Act::None),
            ("Settings, library and logs".into(), 10, Act::None),
            ("Downloaded songs".into(), 90, Act::Open),
        ]);
        // A link inside is not followed (a link needs rights a test may lack).
        #[cfg(windows)]
        if std::os::windows::fs::symlink_dir(&root, moosik.join("loop")).is_ok() {
            assert_eq!(bytes(&moosik.join("loop")), 0);
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn r2_14_dead_survey_thread_is_not_respawned_every_frame() {
        let mut h = egui_kittest::Harness::builder()
            .with_size(egui::vec2(900.0, 600.0))
            .build_eframe(|cc| crate::MoosikApp::new(cc));
        let tok = Tokens::new(false);
        let ctx = egui::Context::default();
        let draw = |app: &mut MoosikApp| {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    app.storage_ui(ui, &tok);
                });
            });
        };
        let app = h.state_mut();
        // Simulate a storage-survey thread that panicked / died without sending.
        let (tx, rx) = mpsc::channel::<Survey>();
        drop(tx);
        app.shell.storage.survey = None;
        app.shell.storage.rx = Some(rx);

        // Frame 1 observes Disconnected.
        draw(app);
        assert!(app.shell.storage.rx.is_none(), "frame 1 should clear dead rx");
        // Frame 2 with Settings still open must NOT immediately respawn a new survey thread.
        draw(app);
        assert!(
            app.shell.storage.rx.is_none(),
            "dead storage-survey thread was respawned on the next frame"
        );
    }

    /// Settings → Storage drawn with made-up sizes, saved as a picture
    /// (`MOOSIK_STORAGE_SHOT` names the folder).
    #[test]
    #[ignore = "headless wgpu screenshot of Settings → Storage"]
    fn storage_panel_shot() {
        let out = std::path::PathBuf::from(std::env::var("MOOSIK_STORAGE_SHOT").expect("MOOSIK_STORAGE_SHOT"));
        std::fs::create_dir_all(&out).unwrap();
        for dark in [true, false] {
            let mut h = egui_kittest::Harness::builder()
                .with_size(egui::vec2(1300.0, 2400.0))
                .wgpu()
                .build_eframe(|cc| crate::MoosikApp::new(cc));
            let ctx = h.ctx.clone();
            {
                let st = h.state_mut();
                st.appearance.theme = if dark { crate::ThemeMode::Dark } else { crate::ThemeMode::Light };
                crate::apply_theme(&ctx, dark);
                st.appearance.visual.modern = true;
                st.appearance.visual.animations = false;
                st.appearance.visual.settings_tab = 2;
                st.appearance.visual.settings_w = 0.0;
                st.shell.more_open = true;
                st.root_ever_visible = true;
                st.occluded_override = Some(false);
                let pack = local_ai::PACKS[0];
                let part = |l: &str, b: u64, act| Part { label: l.into(), bytes: b, act };
                st.shell.storage.survey = Some((vec![
                    part(&format!("{} · selected", short(pack)), 18_240_000_000, Act::Model(pack)),
                    part("Analyses (spectrum, chords, beats)", 1_940_000_000, Act::Analyses),
                    part("Played from YouTube", 296_000_000, Act::YouTube),
                    part("YouTube components (yt-dlp, Deno)", 176_000_000, Act::None),
                    part("Chord model", 28_000_000, Act::None),
                    part("Settings, library and logs", 1_100_000, Act::None),
                ], Some(312_000_000_000)));
            }
            for _ in 0..10 { h.step(); }
            let img = h.render().expect("render");
            img.save(out.join(format!("storage_{}.png", if dark { "dark" } else { "light" }))).unwrap();
        }
    }
}

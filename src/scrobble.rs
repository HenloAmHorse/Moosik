//! ListenBrainz scrobbling: opt-in, with what is sent shown first.
//!
//! A song counts once half of it (or four minutes) has actually played;
//! pauses and seeks do not add to that. Songs under 30 s and untagged songs
//! are not sent.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Settings {
    pub enabled: bool,
    /// The user's token from listenbrainz.org/settings.
    pub token: String,
}

fn file(moosik: &Path) -> std::path::PathBuf { moosik.join("listenbrainz.json") }

pub fn load(moosik: &Path) -> Settings {
    std::fs::read_to_string(file(moosik)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

pub fn save(moosik: &Path, s: &Settings) {
    let _ = std::fs::create_dir_all(moosik);
    if let Ok(t) = serde_json::to_string_pretty(s) {
        let _ = std::fs::write(file(moosik), t);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Song {
    pub artist: String,
    pub title: String,
    pub album: String,
    pub seconds: Option<f32>,
}

impl Song {
    fn sendable(&self) -> bool {
        !self.artist.trim().is_empty() && self.artist != "Unknown Artist" && !self.title.trim().is_empty()
            && self.seconds.is_none_or(|s| s >= 30.0)
    }

    /// How long it must play to count.
    fn needed(&self) -> Duration {
        Duration::from_secs_f32(self.seconds.map_or(240.0, |s| (s / 2.0).min(240.0)))
    }
}

/// The JSON ListenBrainz takes; `listened_at` only for a finished listen.
pub fn payload(song: &Song, listened_at: Option<u64>) -> serde_json::Value {
    let mut meta = serde_json::json!({
        "artist_name": song.artist,
        "track_name": song.title,
        "additional_info": { "media_player": "Moosik", "submission_client": "Moosik",
            "submission_client_version": env!("MOOSIK_VERSION") },
    });
    if !song.album.trim().is_empty() && song.album != "Unknown Album" {
        meta["release_name"] = song.album.clone().into();
    }
    if let Some(s) = song.seconds {
        meta["additional_info"]["duration_ms"] = ((s * 1000.0) as u64).into();
    }
    let mut listen = serde_json::json!({ "track_metadata": meta });
    if let Some(t) = listened_at {
        listen["listened_at"] = t.into();
    }
    serde_json::json!({
        "listen_type": if listened_at.is_some() { "single" } else { "playing_now" },
        "payload": [listen],
    })
}

#[derive(Default)]
pub struct Scrobbler {
    pub settings: Settings,
    current: Option<(Song, u64, Duration, bool)>,
    last_tick: Option<Instant>,
    /// The send in flight, and whether it is a listen (not "playing now").
    sending: Option<(mpsc::Receiver<Result<(), String>>, bool)>,
    /// What the last send said, for the settings.
    pub status: String,
    /// Listens ListenBrainz accepted this session.
    pub sent: u32,
}

impl Scrobbler {
    pub fn new(moosik: &Path) -> Self { Self { settings: load(moosik), ..Default::default() } }

    fn on(&self) -> bool { self.settings.enabled && !self.settings.token.trim().is_empty() }

    pub fn current(&self) -> Option<&Song> { self.current.as_ref().map(|c| &c.0) }

    /// A song began; tells ListenBrainz what is playing now.
    pub fn start(&mut self, song: Song) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        if self.on() && song.sendable() {
            self.send(payload(&song, None));
        }
        self.current = Some((song, now, Duration::ZERO, false));
        self.last_tick = None;
    }

    /// Every frame: add the time played and send the listen once it counts.
    /// Returns the song and its start (Unix seconds) the frame it counts,
    /// sent or not, for the listen log.
    pub fn tick(&mut self, playing: bool) -> Option<(Song, u64)> {
        let now = Instant::now();
        let dt = self.last_tick.map_or(Duration::ZERO, |t| now - t);
        self.last_tick = playing.then_some(now);
        if let Some((rx, listen)) = &self.sending
            && let Ok(r) = rx.try_recv()
        {
            if r.is_ok() && *listen {
                self.sent += 1;
            }
            self.status = match r { Ok(()) => "Sent.".into(), Err(e) => e };
            self.sending = None;
        }
        let ready = match &mut self.current {
            Some((song, at, played, done)) if !*done => {
                *played += dt;
                (*played >= song.needed()).then(|| { *done = true; (song.clone(), *at) })
            }
            _ => None,
        };
        let (song, at) = ready?;
        if self.on() && song.sendable() {
            self.send(payload(&song, Some(at)));
        }
        song.seconds.is_none_or(|s| s >= 30.0).then_some((song, at))
    }

    // ponytail: a failed listen is reported, not queued for later; keep an
    // offline queue file if listens go missing on flaky connections.
    fn send(&mut self, body: serde_json::Value) {
        let listen = body["listen_type"] == "single";
        let token = self.settings.token.trim().to_string();
        let (tx, rx) = mpsc::channel();
        let _ = std::thread::Builder::new().name("listenbrainz".into()).spawn(move || {
            let _ = tx.send(post(&body.to_string(), &token));
        });
        self.sending = Some((rx, listen));
    }
}

#[cfg(not(test))]
fn post(body: &str, token: &str) -> Result<(), String> {
    const ENDPOINT: &str = "https://api.listenbrainz.org/1/submit-listens";
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .https_only(true)
        .http_status_as_error(false)
        .user_agent(concat!("moosik/", env!("MOOSIK_VERSION")))
        .build()
        .into();
    let mut r = agent.post(ENDPOINT)
        .header("Authorization", &format!("Token {token}"))
        .header("Content-Type", "application/json")
        .send(body)
        .map_err(|e| format!("ListenBrainz unreachable: {e}"))?;
    match r.status().as_u16() {
        200 => Ok(()),
        401 => Err("ListenBrainz refused the token; copy it again from listenbrainz.org/settings.".into()),
        s => Err(format!("ListenBrainz answered {s}: {}", r.body_mut().read_to_string().unwrap_or_default().chars().take(200).collect::<String>())),
    }
}

/// Tests never reach the network.
#[cfg(test)]
fn post(_body: &str, _token: &str) -> Result<(), String> { Err("test".into()) }

#[cfg(test)]
mod tests {
    use super::*;

    fn song(secs: Option<f32>) -> Song {
        Song { artist: "Aimer".into(), title: "残響散歌".into(), album: "Unknown Album".into(), seconds: secs }
    }

    #[test]
    fn a_listen_counts_at_half_or_four_minutes_and_only_tagged_songs_go() {
        assert_eq!(song(Some(200.0)).needed(), Duration::from_secs(100));
        assert_eq!(song(Some(1200.0)).needed(), Duration::from_secs(240));
        assert!(!song(Some(20.0)).sendable());
        assert!(!Song { artist: "Unknown Artist".into(), ..song(None) }.sendable());

        let p = payload(&song(Some(200.0)), Some(1_700_000_000));
        assert_eq!(p["listen_type"], "single");
        assert_eq!(p["payload"][0]["listened_at"], 1_700_000_000);
        assert_eq!(p["payload"][0]["track_metadata"]["track_name"], "残響散歌");
        assert_eq!(p["payload"][0]["track_metadata"]["additional_info"]["duration_ms"], 200_000);
        assert!(p["payload"][0]["track_metadata"].get("release_name").is_none(), "no placeholder album");
        assert_eq!(payload(&song(None), None)["listen_type"], "playing_now");
    }

    #[test]
    fn played_time_counts_and_paused_time_does_not() {
        let mut s = Scrobbler::default();
        s.start(song(Some(0.2 * 2.0))); // counts after 0.2 s
        s.tick(true);
        std::thread::sleep(Duration::from_millis(120));
        s.tick(false); // 0.12 s played, then paused
        std::thread::sleep(Duration::from_millis(200));
        s.tick(true); // the pause is not counted
        assert!(!s.current.as_ref().unwrap().3);
        std::thread::sleep(Duration::from_millis(120));
        s.tick(true);
        assert!(s.current.as_ref().unwrap().3, "0.24 s played");
        assert_eq!(s.sent, 0, "off without a token: nothing sent");
    }
}

impl Scrobbler {
    /// The settings: the switch, the token, and the exact JSON that goes.
    pub fn ui(&mut self, ui: &mut egui::Ui, moosik: &Path) {
        let mut changed = ui.checkbox(&mut self.settings.enabled, "Send what I listen to to ListenBrainz").changed();
        ui.horizontal(|ui| {
            ui.label("Token");
            changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.token).password(true).desired_width(220.0)).changed();
            ui.hyperlink_to("get yours", "https://listenbrainz.org/settings/");
        });
        if changed {
            save(moosik, &self.settings);
        }
        ui.label(egui::RichText::new("A song is sent once half of it (or four minutes) has played.             Untagged songs and songs under 30 s are never sent. The token is kept in listenbrainz.json in Moosik's folder.").size(11.0).weak());
        if self.sent > 0 || !self.status.is_empty() {
            ui.label(egui::RichText::new(format!("{} sent this session. {}", self.sent, self.status)).size(11.0));
        }
        if let Some(song) = self.current() {
            egui::CollapsingHeader::new("What is sent for this song").id_salt("lb_preview").show(ui, |ui| {
                let text = if song.sendable() {
                    serde_json::to_string_pretty(&payload(song, Some(0))).unwrap_or_default()
                } else {
                    "Nothing: this song is untagged or under 30 s.".into()
                };
                ui.label(egui::RichText::new(text).monospace().size(11.0));
            });
        }
    }
}

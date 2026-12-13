//! Fetching a result the way YouTube's own player does (1.6.4): yt-dlp only
//! works out where the audio and the picture are, and Moosik fetches both
//! itself, side by side, in ranges. The audio is playable about half a second
//! after the look; the picture arrives beside it instead of after it.
//!
//! The look itself (3–6 s, nearly all of it yt-dlp solving YouTube's
//! challenge) is the slow part, so a look can be taken ahead of time
//! (`prefetch`: a result under the pointer, the next song) and is kept until
//! its links expire.

use super::{Arrival, Fetched, Info, Progress, stream};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// One file to fetch: where, what it will be called, how big.
#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    pub url: String,
    pub ext: String,
    pub size: Option<u64>,
    pub headers: Vec<(String, String)>,
    /// The picture's height (None for the audio).
    pub height: Option<u32>,
}

/// What one look at a video found.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub info: Info,
    pub audio: Option<Media>,
    pub video: Option<Media>,
    /// When the links stop working (a little early, to be safe).
    pub until: SystemTime,
}

/// What a look is for: the same video, source, audio and picture size.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub id: String,
    pub music: bool,
    pub audio: bool,
    pub video: Option<u32>,
}

/// The format to ask for: the audio and the picture as one request, so one
/// look gives both links.
fn format(audio: bool, video: Option<u32>) -> String {
    match (audio, video) {
        (true, Some(h)) => format!("bestaudio+({})", super::video_format(h)),
        (false, Some(h)) => super::video_format(h),
        _ => "bestaudio".into(),
    }
}

/// Parse yt-dlp's `-J` answer: the requested formats (or the one at the top
/// level), each a plain HTTPS file. Anything else (a fragmented stream) is
/// not for this route.
pub fn parse(json: &str, music: bool) -> Result<Look, String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| format!("yt-dlp's answer: {e}"))?;
    let info = super::parse_info(json, music).ok_or("yt-dlp's answer has no title")?;
    let one = |f: &serde_json::Value| -> Option<Media> {
        if f["protocol"].as_str() != Some("https") {
            return None;
        }
        let ext = f["ext"].as_str().filter(|e| !e.is_empty() && e.bytes().all(|b| b.is_ascii_alphanumeric()))?;
        let headers = f["http_headers"].as_object().map(|h| {
            h.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()
        });
        Some(Media {
            url: f["url"].as_str().filter(|u| u.starts_with("https://"))?.to_string(),
            ext: ext.to_string(),
            size: f["filesize"].as_u64(),
            headers: headers.unwrap_or_default(),
            height: (f["vcodec"].as_str().is_some_and(|c| c != "none")).then(|| f["height"].as_u64().unwrap_or(0) as u32),
        })
    };
    let formats: Vec<&serde_json::Value> = match v["requested_formats"].as_array() {
        Some(a) => a.iter().collect(),
        None => vec![&v],
    };
    let mut look = Look { info, audio: None, video: None, until: expiry(&v) };
    for f in formats {
        let m = one(f).ok_or("not a plain file")?;
        if m.height.is_some() { look.video = Some(m) } else { look.audio = Some(m) }
    }
    Ok(look)
}

/// When the links expire: YouTube writes it into them (`expire=`); five
/// minutes are kept in hand. Without one, an hour from now.
fn expiry(v: &serde_json::Value) -> SystemTime {
    let now = SystemTime::now();
    let url = v["requested_formats"][0]["url"].as_str().or(v["url"].as_str()).unwrap_or("");
    let at = url.split(['?', '&']).find_map(|p| p.strip_prefix("expire=")).and_then(|s| s.parse::<u64>().ok());
    match at {
        Some(s) => (UNIX_EPOCH + Duration::from_secs(s)).checked_sub(Duration::from_secs(300)).unwrap_or(now),
        None => now + Duration::from_secs(3600),
    }
}

/// Take a look with yt-dlp.
pub fn look(tools: &Path, key: &Key) -> Result<Look, String> {
    let mut c = super::ytdlp(tools);
    c.args(["--extractor-args", "youtube:skip=hls", "-J", "--skip-download", "--no-playlist"])
        .args(["-f", &format(key.audio, key.video)])
        .arg(super::watch_url(&key.id, key.music))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let child = c.spawn().map_err(|e| format!("could not run yt-dlp: {e}"))?;
    super::bind_to_moosik(&child);
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    // Its warnings are kept for this: a look that "works" with the links'
    // challenge unsolved gives links YouTube will not serve.
    if super::outdated(&String::from_utf8_lossy(&out.stderr)) {
        return Err(super::NEEDS_UPDATE.into());
    }
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(if err.contains("Requested format is not available") { "Requested format is not available".into() } else { super::reason(&err) });
    }
    parse(&String::from_utf8_lossy(&out.stdout), key.music)
}

/// Looks taken, and the ones being taken.
static LOOKS: Mutex<Vec<(Key, Look)>> = Mutex::new(Vec::new());
static TAKING: Mutex<Vec<Key>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// A look still good for `key`, if one was taken.
pub fn kept(key: &Key) -> Option<Look> {
    let mut l = lock(&LOOKS);
    let now = SystemTime::now();
    l.retain(|(_, look)| look.until > now);
    l.iter().find(|(k, _)| k == key).map(|(_, look)| look.clone())
}

fn keep(key: Key, look: Look) {
    let mut l = lock(&LOOKS);
    l.retain(|(k, _)| *k != key);
    l.push((key, look));
    // ponytail: a few dozen at most; oldest out.
    if l.len() > 32 {
        l.remove(0);
    }
}

/// Drop a kept look (e.g. after YouTube refuses its URL with HTTP 403) so it
/// cannot stay poisoned until its nominal `expire=` timestamp.
pub fn forget(key: &Key) {
    lock(&LOOKS).retain(|(k, _)| k != key);
}

/// A look for `key`: the kept one, or one taken now (waiting for one being
/// taken ahead rather than taking a second).
#[allow(dead_code)]
pub fn get(tools: &Path, key: &Key, cancel: &AtomicBool) -> Result<Look, String> {
    get_with_origin(tools, key, cancel).map(|(l, _)| l)
}

/// Like [`get`], also returning `true` when the look came from `LOOKS` cache
/// (so callers can take one fresh look if a cached URL fails).
pub fn get_with_origin(tools: &Path, key: &Key, cancel: &AtomicBool) -> Result<(Look, bool), String> {
    loop {
        if let Some(l) = kept(key) {
            return Ok((l, true));
        }
        if !lock(&TAKING).contains(key) {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let l = look(tools, key)?;
    keep(key.clone(), l.clone());
    Ok((l, false))
}

/// Force a fresh `look` (ignoring `LOOKS`) and store it on success.
pub fn get_fresh(tools: &Path, key: &Key) -> Result<Look, String> {
    let l = look(tools, key)?;
    keep(key.clone(), l.clone());
    Ok(l)
}

/// Take a look for `key` in the background, so playing it later starts at
/// once. One at a time; one already kept or being taken is left alone.
pub fn prefetch(tools: &Path, key: Key) {
    if !super::is_id(&key.id) || kept(&key).is_some() {
        return;
    }
    {
        let mut t = lock(&TAKING);
        if !t.is_empty() {
            return;
        }
        t.push(key.clone());
    }
    let tools = tools.to_path_buf();
    let spawned = std::thread::Builder::new().name("yt-look".into()).spawn(move || {
        if let Ok(l) = look(&tools, &key) {
            keep(key.clone(), l);
        }
        lock(&TAKING).retain(|k| *k != key);
    });
    if spawned.is_err() {
        lock(&TAKING).clear();
    }
}

/// The ranges asked for: small first (the start plays sooner), then larger
/// (fewer requests), never more than YouTube serves at full speed in one.
fn chunk(at: u64) -> u64 {
    match at {
        0 => 256 << 10,
        a if a < 4 << 20 => 1 << 20,
        _ => 8 << 20,
    }
}

/// The agent for the ranges. `recv_body` is a limit on silence, not on the
/// whole body: ureq 3.4 measures it from each wait for more (a slow line is
/// not cut off, `a_slow_range_is_read_whole_and_a_silent_server_is_left`).
/// No `recv_response`: ureq would hold the body to it too. The wait for the
/// answer is bounded by `call` instead.
fn agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_body(Some(Duration::from_secs(30)))
            .http_status_as_error(true)
            .build()
            .into()
    })
}

/// How long an answer (its headers) may take before the range is asked again.
const ANSWER_WAIT: Duration = Duration::from_secs(20);

/// Send a range request on its own thread and wait for the answer while
/// watching `stopped`: ureq waits for the headers without a limit, and a
/// request never answered held the fetch (and Cancel) for good (audit r7 #5).
/// None: stopped. A request left waiting ends with its thread whenever ureq
/// gives up on it.
fn call(req: ureq::RequestBuilder<ureq::typestate::WithoutBody>, stopped: &dyn Fn() -> bool)
    -> Option<Result<ureq::http::Response<ureq::Body>, ureq::Error>>
{
    let (tx, rx) = std::sync::mpsc::channel();
    if let Err(e) = std::thread::Builder::new().name("yt-range".into()).spawn(move || {
        let _ = tx.send(req.call());
    }) {
        return Some(Err(ureq::Error::Io(e)));
    }
    let t = Instant::now();
    loop {
        if stopped() {
            return None;
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(r) => return Some(r),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) if t.elapsed() < ANSWER_WAIT => {}
            Err(_) => return Some(Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse))),
        }
    }
}

/// A reader waiting this far past where the fetch is writing (or behind
/// where it began) sends it there instead of waiting for it to arrive.
const JUMP: u64 = 1 << 20;

/// Audio bytes fetched before starting the concurrent video download when both
/// are requested together. Matches `shell_youtube::START_BYTES` (128 KiB, ~8 s
/// of Opus) so video never contends with audio's first playable buffer.
const AUDIO_FIRST_BYTES: u64 = 128 << 10;

fn is_permanent_http_status(err: &ureq::Error) -> bool {
    matches!(err, ureq::Error::StatusCode(401 | 403 | 404 | 410))
}

fn signal_gate(gate: &(Mutex<bool>, Condvar)) {
    let mut ready = lock(&gate.0);
    if !*ready {
        *ready = true;
        gate.1.notify_all();
    }
}

/// Fetch `m` into `file` (through `<file>.part`, readable while it arrives),
/// a range at a time: first where a reader waits (a seek ahead), else on
/// from where it was, then whatever is still missing. A range that fails is
/// asked for again, twice (except permanent HTTP 4xx such as 403). `started`
/// is called once the part can be read (the size known).
#[cfg(test)]
fn download(m: &Media, file: &Path, progress: &Progress, cancel: &AtomicBool, started: &dyn Fn()) -> Result<(), String> {
    download_with_gate(m, file, progress, cancel, started, None, None)
}

fn download_with_gate(
    m: &Media,
    file: &Path,
    progress: &Progress,
    cancel: &AtomicBool,
    started: &dyn Fn(),
    // The audio's: the gate the picture waits at, the bytes that open it, and
    // a flag set (before the gate opens) if the audio fails.
    release_gate: Option<(&Arc<(Mutex<bool>, Condvar)>, u64, &AtomicBool)>,
    // The picture's: that flag. A picture without its song is not wanted.
    stop: Option<&AtomicBool>,
) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    struct ReleaseOnDrop<'a>(Option<&'a Arc<(Mutex<bool>, Condvar)>>);
    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            if let Some(g) = self.0 {
                signal_gate(g);
            }
        }
    }
    let _gate_guard = ReleaseOnDrop(release_gate.map(|(g, _, _)| g));
    let stopped = || cancel.load(Ordering::Relaxed) || stop.is_some_and(|s| s.load(Ordering::Relaxed));
    let mut gate_released = false;

    let part = super::part_of(file);
    let mut out = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let mut growing: Option<Arc<stream::Growing>> = None;
    // Where the next range begins, and how much has come since the last jump.
    let (mut at, mut run) = (0u64, 0u64);
    let mut tries = 0;
    let mut buf = vec![0u8; 64 << 10];
    let result = (|| loop {
        let (from, until) = match &growing {
            None => (0, m.size.unwrap_or(u64::MAX)),
            Some(g) => match g.gap_from(g.wanted().unwrap_or(at)) {
                None => return Ok(()),
                Some(gap) => gap,
            },
        };
        if from != at {
            run = 0;
        }
        at = from;
        let end = (at + chunk(run)).min(until) - 1;
        let mut req = agent().get(&m.url);
        for (k, v) in &m.headers {
            req = req.header(k, v);
        }
        let resp = match call(req.header("Range", &format!("bytes={at}-{end}")), &stopped) {
            None => return Err("cancelled".into()),
            Some(Ok(r)) => r,
            Some(Err(e)) if !is_permanent_http_status(&e) && tries < 2 => {
                tries += 1;
                crate::mlog!("yt      range {at}-{end} failed ({e}), again");
                continue;
            }
            Some(Err(e)) => return Err(e.to_string()),
        };
        if growing.is_none() {
            // The whole size, from the first answer, where YouTube did not say.
            let total = m.size.or_else(|| {
                resp.headers().get("content-range").and_then(|v| v.to_str().ok()).and_then(|v| v.rsplit('/').next()?.parse().ok())
            }).ok_or("YouTube did not say how big the file is")?;
            out.set_len(total).map_err(|e| e.to_string())?;
            progress.total.store(total, Ordering::Relaxed);
            growing = Some(stream::begin_exact(file, part.clone(), total));
            started();
        }
        let g = growing.as_ref().expect("set above");
        out.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        let mut body = resp.into_body().into_reader();
        let begun = at;
        loop {
            if stopped() {
                return Err("cancelled".into());
            }
            // A reader waiting well away from here: go there.
            if g.wanted().is_some_and(|w| w < begun || w > at + JUMP) {
                break;
            }
            let n = match body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if tries < 2 => {
                    tries += 1;
                    crate::mlog!("yt      read at {at} failed ({e}), again");
                    break;
                }
                Err(e) => return Err(e.to_string()),
            };
            out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            g.wrote(at, at + n as u64);
            at += n as u64;
            run += n as u64;
            let got = g.got();
            progress.done.store(got, Ordering::Relaxed);
            if !gate_released
                && let Some((gate, thresh, _)) = release_gate
                && got >= thresh
            {
                gate_released = true;
                signal_gate(gate);
            }
        }
        if at > begun {
            tries = 0;
        }
    })();
    drop(out);
    match result {
        Ok(()) => {
            std::fs::rename(&part, file).map_err(|e| format!("{}: {e}", file.display()))?;
            stream::end(file, true);
            Ok(())
        }
        Err(e) => {
            if let Some((_, _, failed)) = release_gate {
                failed.store(true, Ordering::Relaxed);
            }
            stream::end(file, false);
            let _ = std::fs::remove_file(&part);
            Err(e)
        }
    }
}

/// Fetch a looked-at result into `dir`, giving audio priority for its first
/// `AUDIO_FIRST_BYTES` (128 KiB) before starting the video stream alongside it
/// (same names, same news: each file's Started once it can be read, before its
/// Finished).
pub fn fetch(look: &Look, dir: &Path, cancel: &AtomicBool, progress: [&Progress; 2],
             arrived: &mut dyn FnMut(Arrival)) -> Result<Fetched, String> {
    let id = &look.info.id;
    let name = |m: &Media| dir.join(format!("{id}{}.{}", if m.height.is_some() { ".video" } else { "" }, m.ext));
    let jobs: Vec<(Media, PathBuf, bool)> = [&look.audio, &look.video].into_iter().flatten()
        .map(|m| (m.clone(), name(m), m.height.is_some())).collect();
    let gate_video = look.audio.is_some() && look.video.is_some();
    let audio_ready = Arc::new((Mutex::new(!gate_video), Condvar::new()));
    // Audit r7 #4: a failed audio stops the picture, which used to download
    // whole (minutes on a slow line) before the error and the fallback.
    let audio_failed = AtomicBool::new(false);
    let mut got: [Option<PathBuf>; 2] = [None, None];
    let mut err = None;
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        for (m, file, video) in &jobs {
            let (p, tx) = (progress[*video as usize], tx.clone());
            let gate = Arc::clone(&audio_ready);
            let audio_failed = &audio_failed;
            s.spawn(move || {
                if *video && gate_video {
                    let mut ready = lock(&gate.0);
                    while !*ready {
                        if cancel.load(Ordering::Relaxed) {
                            let _ = tx.send((file.clone(), true, Some(Err("cancelled".into()))));
                            return;
                        }
                        let (g, _) = gate
                            .1
                            .wait_timeout(ready, Duration::from_millis(50))
                            .unwrap_or_else(|e| e.into_inner());
                        ready = g;
                    }
                }
                let begun = tx.clone();
                let release = (!*video && gate_video).then_some((&gate, AUDIO_FIRST_BYTES, audio_failed));
                let r = download_with_gate(
                    m,
                    file,
                    p,
                    cancel,
                    &|| {
                        let _ = begun.send((file.clone(), *video, None));
                    },
                    release,
                    (*video && gate_video).then_some(audio_failed),
                );
                let _ = tx.send((file.clone(), *video, Some(r)));
            });
        }
        drop(tx);
        // Each is told as it comes: begun once it can be read, and the
        // audio's end (what plays) does not wait for the picture's.
        for (file, video, r) in rx {
            match r {
                None => arrived(Arrival::Started { file, video, info: look.info.clone() }),
                Some(Ok(())) => {
                    arrived(Arrival::Finished { file: file.clone(), video });
                    got[video as usize] = Some(file);
                }
                // The audio's error, not the picture's "cancelled" it caused.
                Some(Err(e)) if !video || err.is_none() => err = Some(e),
                Some(Err(_)) => {}
            }
        }
    });
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let [audio, video] = got;
    match err {
        // The audio without its picture still plays.
        Some(e) if audio.is_none() || look.audio.is_none() => Err(e),
        _ => Ok(Fetched { audio, video, info: look.info.clone() }),
    }
}

/// Throughput: bytes per second over the last few seconds, from `Progress`
/// samples taken by the caller.
#[derive(Default)]
pub struct Rate {
    seen: Vec<(Instant, u64)>,
}

impl Rate {
    /// Note `bytes` (a running total) now; the rate over the last 3 s.
    pub fn note(&mut self, bytes: u64) -> Option<f64> {
        let now = Instant::now();
        self.seen.retain(|(t, b)| now.duration_since(*t) < Duration::from_secs(3) && *b <= bytes);
        self.seen.push((now, bytes));
        let (t0, b0) = self.seen[0];
        let dt = now.duration_since(t0).as_secs_f64();
        (dt > 0.5).then(|| (bytes - b0) as f64 / dt)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use super::*;

    const ANSWER: &str = r#"{"id":"dQw4w9WgXcQ","title":"Rick Astley - Never Gonna Give You Up (Official Video)","channel":"Rick Astley","duration":213,
      "requested_formats":[
        {"format_id":"251","ext":"webm","vcodec":"none","protocol":"https","filesize":3437753,"url":"https://rr1.googlevideo.com/videoplayback?expire=4102444800&x=1","http_headers":{"User-Agent":"UA","Accept":"*/*"}},
        {"format_id":"248","ext":"webm","vcodec":"vp9","height":1080,"protocol":"https","filesize":null,"url":"https://rr1.googlevideo.com/videoplayback?expire=4102444800&y=2","http_headers":{}}]}"#;

    #[test]
    fn a_look_gives_the_audio_and_the_picture_and_when_they_expire() {
        let l = parse(ANSWER, false).unwrap();
        let a = l.audio.unwrap();
        assert_eq!((a.ext.as_str(), a.size, a.height), ("webm", Some(3437753), None));
        assert!(a.headers.contains(&("User-Agent".into(), "UA".into())));
        let v = l.video.unwrap();
        assert_eq!((v.size, v.height), (None, Some(1080)));
        assert_eq!(l.until, UNIX_EPOCH + Duration::from_secs(4102444800 - 300));
        assert_eq!(l.info.artist, "Rick Astley");
    }

    #[test]
    fn a_fragmented_or_odd_format_is_not_for_this_route() {
        let frag = ANSWER.replacen(r#""protocol":"https""#, r#""protocol":"http_dash_segments""#, 1);
        assert!(parse(&frag, false).is_err());
        let bad_ext = ANSWER.replacen(r#""ext":"webm""#, r#""ext":"../x""#, 1);
        assert!(parse(&bad_ext, false).is_err());
        let one = r#"{"id":"dQw4w9WgXcQ","title":"T","vcodec":"none","protocol":"https","ext":"m4a","url":"https://x/y","http_headers":{}}"#;
        let l = parse(one, true).unwrap();
        assert!(l.video.is_none() && l.audio.is_some());
    }

    #[test]
    fn kept_looks_expire() {
        let mut l = parse(ANSWER, false).unwrap();
        let key = Key { id: "dQw4w9WgXcQ".into(), music: false, audio: true, video: Some(1080) };
        keep(key.clone(), l.clone());
        assert!(kept(&key).is_some());
        assert!(kept(&Key { video: Some(720), ..key.clone() }).is_none());
        l.until = SystemTime::now() - Duration::from_secs(1);
        keep(key.clone(), l);
        assert!(kept(&key).is_none());
    }

    #[test]
    fn ranges_start_small_then_grow() {
        assert_eq!(chunk(0), 256 << 10);
        assert_eq!(chunk(256 << 10), 1 << 20);
        assert_eq!(chunk(16 << 20), 8 << 20);
    }

    /// A local server answering byte ranges, as YouTube's file servers do
    /// (plain HTTP: the client side is the same). The first `fail` requests
    /// are cut off mid-answer.
    fn server(data: Vec<u8>, fail: usize) -> String {
        use std::io::{BufRead, BufReader};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            let mut n = 0;
            for s in l.incoming().flatten() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let (mut a, mut b) = (0usize, data.len() - 1);
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (x, y) = v.trim().split_once('-').unwrap();
                        a = x.parse().unwrap();
                        b = y.parse::<usize>().unwrap().min(data.len() - 1);
                    }
                    line.clear();
                }
                let body = &data[a..=b];
                let mut s = s;
                let head = format!("HTTP/1.1 206 Partial Content
Content-Length: {}
Content-Range: bytes {a}-{b}/{}
Connection: close

", body.len(), data.len());
                let _ = s.write_all(head.as_bytes());
                n += 1;
                let cut = if n <= fail { body.len() / 2 } else { body.len() };
                let _ = s.write_all(&body[..cut]);
            }
        });
        format!("http://{addr}/f")
    }

    #[test]
    fn both_files_arrive_whole_side_by_side_and_are_told_in_order() {
        let audio: Vec<u8> = (0..1_500_000u32).map(|i| (i % 253) as u8).collect();
        let video: Vec<u8> = (0..3_000_000u32).map(|i| (i % 241) as u8).collect();
        let m = |url: String, h: Option<u32>, size: Option<u64>| Media { url, ext: "webm".into(), size, headers: vec![("X-A".into(), "b".into())], height: h };
        let mut look = parse(ANSWER, false).unwrap();
        look.audio = Some(m(server(audio.clone(), 1), None, Some(audio.len() as u64)));
        // The picture's size unknown: from the first answer.
        look.video = Some(m(server(video.clone(), 0), Some(1080), None));
        let dir = std::env::temp_dir().join(format!("moosik-direct-local-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (pa, pv) = (Progress::default(), Progress::default());
        let mut news = Vec::new();
        let got = fetch(&look, &dir, &AtomicBool::new(false), [&pa, &pv], &mut |a| {
            news.push(match a {
                Arrival::Started { file, video, .. } => {
                    assert!(stream::downloading(&file), "readable when told");
                    (true, video)
                }
                Arrival::Finished { video, .. } => (false, video),
            })
        }).unwrap();
        assert_eq!(std::fs::read(got.audio.unwrap()).unwrap(), audio, "a range cut off was asked for again");
        assert_eq!(std::fs::read(got.video.unwrap()).unwrap(), video);
        for v in [false, true] {
            let s = news.iter().position(|n| *n == (true, v)).unwrap();
            let f = news.iter().position(|n| *n == (false, v)).unwrap();
            assert!(s < f);
        }
        assert_eq!(news.len(), 4);
        assert_eq!(pv.total.load(Ordering::Relaxed), video.len() as u64);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_reader_seeking_ahead_is_served_before_the_rest() {
        let data: Vec<u8> = (0..20_000_000u32).map(|i| (i % 239) as u8).collect();
        let m = Media { url: server(data.clone(), 0), ext: "webm".into(), size: Some(data.len() as u64), headers: vec![], height: Some(1080) };
        let dir = std::env::temp_dir().join(format!("moosik-direct-seek-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("x.video.webm");
        let p = Progress::default();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| download(&m, &file, &p, &AtomicBool::new(false), &|| { let _ = tx.send(()); }).unwrap());
            rx.recv().unwrap();
            let mut r = stream::open(&file).unwrap();
            use std::io::Seek;
            r.seek(std::io::SeekFrom::Start(18_000_000)).unwrap();
            let mut buf = vec![0u8; 100_000];
            r.read_exact(&mut buf).unwrap();
            assert_eq!(buf, &data[18_000_000..18_100_000]);
            // Served long before the start's run could have got there.
            assert!(p.done.load(Ordering::Relaxed) < 15_000_000, "{} in", p.done.load(Ordering::Relaxed));
        });
        assert_eq!(std::fs::read(&file).unwrap(), data, "and then the rest, whole");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn video_waits_for_first_128k_of_audio_before_starting() {
        use std::sync::atomic::AtomicU64;

        let audio: Vec<u8> = (0..512_000u32).map(|i| (i % 251) as u8).collect();
        let video: Vec<u8> = (0..300_000u32).map(|i| (i % 239) as u8).collect();
        let audio_sent = Arc::new(AtomicU64::new(0));
        let audio_at_video_first_req = Arc::new(AtomicU64::new(u64::MAX));

        // Slow-drip audio server (32 KiB chunks with 5 ms sleep) so an ungated
        // video thread would reliably beat 128 KiB.
        let al = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a_addr = al.local_addr().unwrap();
        let a_data = audio.clone();
        let a_sent = Arc::clone(&audio_sent);
        std::thread::spawn(move || {
            for mut s in al.incoming().flatten() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let (mut a, mut b) = (0usize, a_data.len() - 1);
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (x, y) = v.trim().split_once('-').unwrap();
                        a = x.parse().unwrap();
                        b = y.parse::<usize>().unwrap().min(a_data.len() - 1);
                    }
                    line.clear();
                }
                let body = &a_data[a..=b];
                let head = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nConnection: close\r\n\r\n",
                    body.len(),
                    a_data.len()
                );
                let _ = s.write_all(head.as_bytes());
                for chunk in body.chunks(32 << 10) {
                    std::thread::sleep(Duration::from_millis(5));
                    let _ = s.write_all(chunk);
                    let _ = s.flush();
                    a_sent.fetch_add(chunk.len() as u64, Ordering::SeqCst);
                }
            }
        });

        let vl = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let v_addr = vl.local_addr().unwrap();
        let v_data = video.clone();
        let a_sent_obs = Arc::clone(&audio_sent);
        let obs = Arc::clone(&audio_at_video_first_req);
        std::thread::spawn(move || {
            for mut s in vl.incoming().flatten() {
                let _ = obs.compare_exchange(
                    u64::MAX,
                    a_sent_obs.load(Ordering::SeqCst),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
                let mut r = BufReader::new(s.try_clone().unwrap());
                let (mut a, mut b) = (0usize, v_data.len() - 1);
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (x, y) = v.trim().split_once('-').unwrap();
                        a = x.parse().unwrap();
                        b = y.parse::<usize>().unwrap().min(v_data.len() - 1);
                    }
                    line.clear();
                }
                let body = &v_data[a..=b];
                let head = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nConnection: close\r\n\r\n",
                    body.len(),
                    v_data.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(body);
            }
        });

        let mut look = parse(ANSWER, false).unwrap();
        look.audio = Some(Media { url: format!("http://{a_addr}/a"), ext: "webm".into(), size: Some(audio.len() as u64), headers: vec![], height: None });
        look.video = Some(Media { url: format!("http://{v_addr}/v"), ext: "webm".into(), size: Some(video.len() as u64), headers: vec![], height: Some(720) });

        let dir = std::env::temp_dir().join(format!("moosik-direct-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (pa, pv) = (Progress::default(), Progress::default());
        let got = fetch(&look, &dir, &AtomicBool::new(false), [&pa, &pv], &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(got.audio.unwrap()).unwrap(), audio);
        assert_eq!(std::fs::read(got.video.unwrap()).unwrap(), video);
        let at_start = audio_at_video_first_req.load(Ordering::SeqCst);
        assert!(
            at_start >= AUDIO_FIRST_BYTES,
            "video started when audio only had {at_start} B (< {AUDIO_FIRST_BYTES} B)"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Audit r7 #4: the audio failing stops the picture at once, and the
    /// fetch fails with the audio's error (not "cancelled", which would skip
    /// the fallback).
    #[test]
    fn a_failed_audio_stops_the_picture() {
        use std::sync::atomic::AtomicUsize;
        // The audio: 128 KiB, then the line dies (every request after cut off).
        let audio: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
        let al = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a_addr = al.local_addr().unwrap();
        std::thread::spawn(move || {
            for (n, mut s) in al.incoming().flatten().enumerate() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    line.clear();
                }
                if n == 0 {
                    let body = &audio[..256 << 10];
                    let head = format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 0-{}/{}\r\nConnection: close\r\n\r\n", body.len(), body.len() - 1, audio.len());
                    let _ = s.write_all(head.as_bytes());
                    let _ = s.write_all(body);
                } else {
                    let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });
        // The picture: a slow drip, 20 s if read whole.
        let served = Arc::new(AtomicUsize::new(0));
        let vl = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let v_addr = vl.local_addr().unwrap();
        let v_served = Arc::clone(&served);
        std::thread::spawn(move || {
            for mut s in vl.incoming().flatten() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    line.clear();
                }
                let len = 256 << 10;
                let head = format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {len}\r\nContent-Range: bytes 0-{}/{len}\r\nConnection: close\r\n\r\n", len - 1);
                let _ = s.write_all(head.as_bytes());
                for _ in 0..200 {
                    std::thread::sleep(Duration::from_millis(100));
                    if s.write_all(&[7u8; 1311]).is_err() {
                        break;
                    }
                    v_served.fetch_add(1311, Ordering::SeqCst);
                }
            }
        });
        let mut look = parse(ANSWER, false).unwrap();
        look.audio = Some(Media { url: format!("http://{a_addr}/a"), ext: "webm".into(), size: Some(1_000_000), headers: vec![], height: None });
        look.video = Some(Media { url: format!("http://{v_addr}/v"), ext: "webm".into(), size: Some(256 << 10), headers: vec![], height: Some(720) });
        let dir = std::env::temp_dir().join(format!("moosik-direct-afail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (pa, pv) = (Progress::default(), Progress::default());
        let t = Instant::now();
        let r = fetch(&look, &dir, &AtomicBool::new(false), [&pa, &pv], &mut |_| {});
        let took = t.elapsed();
        let e = r.unwrap_err();
        assert!(e != "cancelled" && e.contains("404"), "the audio's error: {e}");
        assert!(took < Duration::from_secs(5), "the picture stopped with the audio, not after {took:?}");
        assert!(!dir.join("dQw4w9WgXcQ.video.webm.part").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Audit r7 #5: a range trickling in slower than `recv_body` in all is
    /// read whole (the limit is on silence), and Cancel ends a request whose
    /// answer never comes.
    #[test]
    fn a_slow_range_is_read_whole_and_a_silent_server_is_left() {
        let slow = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/s", slow.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut s in slow.incoming().flatten() {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    line.clear();
                }
                let _ = s.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Length: 12\r\nContent-Range: bytes 0-11/12\r\nConnection: close\r\n\r\n");
                for b in 0..12u8 {
                    std::thread::sleep(Duration::from_millis(150));
                    let _ = s.write_all(&[b]);
                }
            }
        });
        // 1.8 s in all against a 1 s limit: read whole if it is on silence.
        let tight: ureq::Agent = ureq::Agent::config_builder().timeout_recv_body(Some(Duration::from_secs(1))).build().into();
        let body = tight.get(&url).call().unwrap().into_body().read_to_vec().unwrap();
        assert_eq!(body, (0..12).collect::<Vec<u8>>());
        let t = agent().config().timeouts();
        assert!(t.recv_response.is_none() && t.recv_body.is_some());

        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/q", silent.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for s in silent.incoming().flatten() {
                held.push(s);
            }
        });
        let m = Media { url, ext: "webm".into(), size: Some(1000), headers: vec![], height: None };
        let dir = std::env::temp_dir().join(format!("moosik-direct-silent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cancel = AtomicBool::new(false);
        let t = Instant::now();
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(500));
                cancel.store(true, Ordering::Relaxed);
            });
            download(&m, &dir.join("q.webm"), &Progress::default(), &cancel, &|| {})
        });
        assert_eq!(r, Err("cancelled".to_string()));
        assert!(t.elapsed() < Duration::from_secs(3), "Cancel heard while waiting: {:?}", t.elapsed());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn permanent_403_does_not_retry_and_forget_evicts_poisoned_look() {
        use std::sync::atomic::AtomicUsize;

        let hits = Arc::new(AtomicUsize::new(0));
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let hits_srv = Arc::clone(&hits);
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                while r.read_line(&mut line).is_ok_and(|k| k > 2) {
                    line.clear();
                }
                let _ = s.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });

        let key = Key { id: "403testId01".into(), music: false, audio: true, video: None };
        let mut look = parse(ANSWER, false).unwrap();
        look.audio = Some(Media { url: format!("http://{addr}/403"), ext: "webm".into(), size: Some(1024), headers: vec![], height: None });
        look.video = None;
        keep(key.clone(), look.clone());
        assert!(kept(&key).is_some());

        let dir = std::env::temp_dir().join(format!("moosik-direct-403-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (pa, pv) = (Progress::default(), Progress::default());
        let res = fetch(&look, &dir, &AtomicBool::new(false), [&pa, &pv], &mut |_| {});
        assert!(res.is_err(), "403 must fail");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "permanent HTTP 403 must not retry 3 times on dead URL");

        forget(&key);
        assert!(kept(&key).is_none(), "forget must evict poisoned look");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Fetches a real song both ways, on this computer's line.
    /// MOOSIK_TEST_YT_TOOLS = a folder with yt-dlp and Deno (as Moosik keeps them).
    #[test]
    #[ignore]
    fn direct_fetch_for_real() {
        let Ok(tools) = std::env::var("MOOSIK_TEST_YT_TOOLS") else { return };
        let tools = PathBuf::from(tools);
        let dir = std::env::temp_dir().join(format!("moosik-direct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let key = Key { id: "dQw4w9WgXcQ".into(), music: false, audio: true, video: Some(1080) };
        let t = Instant::now();
        let look = get(&tools, &key, &AtomicBool::new(false)).unwrap();
        let looked = t.elapsed();
        let (pa, pv) = (Progress::default(), Progress::default());
        let first = Mutex::new(None::<Duration>);
        let t = Instant::now();
        std::fs::create_dir_all(&dir).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                while first.lock().unwrap().is_none() && t.elapsed() < Duration::from_secs(30) {
                    if pa.done.load(Ordering::Relaxed) >= 128 << 10 {
                        *first.lock().unwrap() = Some(t.elapsed());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            let got = fetch(&look, &dir, &AtomicBool::new(false), [&pa, &pv], &mut |_| {}).unwrap();
            eprintln!("look {looked:?}; 128 KB of audio after {:?}; all after {:?}; audio {} B, video {} B",
                      first.lock().unwrap(), t.elapsed(), pa.done.load(Ordering::Relaxed), pv.done.load(Ordering::Relaxed));
            assert!(got.audio.unwrap().is_file() && got.video.unwrap().is_file());
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

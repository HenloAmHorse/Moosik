//! Chords for a whole track, from a trained model (lv-chordia: Jiang et al.,
//! "Large-Vocabulary Chord Transcription via Chord Structure Decomposition",
//! ISMIR 2019; MIT): CQT after a tuning estimate, five ChordNets averaged,
//! then a Viterbi path over 301 chords.
//!
//! The weights are the five `.sdict` files of the lv-chordia 1.1.0 wheel,
//! read with a pickle reader that runs nothing.
//!
//! The network, the CQT front end and the chord vocabulary here are a Rust
//! port of lv-chordia 1.1.0, Copyright (c) 2023 Music X Lab, MIT License
//! (text in `third_party/lv-chordia-1.1.0-LICENSE`). The weights are not
//! distributed with Moosik; the user downloads them on request.

mod audio;
mod cqt;
mod hmm;
pub mod install;
mod net;
mod pickle;

use crate::spectrum::store::SourceSnapshot;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub use audio::{load as load_mono, resample};
pub(crate) use audio::load_shared as load_mono_shared;
pub use cqt::SR;

/// The weight files, in ensemble order.
pub const WEIGHT_FILES: [&str; 5] = [
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s0.best.sdict",
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s1.best.sdict",
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s2.best.sdict",
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s3.best.sdict",
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s4.best.sdict",
];

/// One chord and when it holds, in seconds. `name` is in Harte notation
/// ("C:maj", "A:min7", "G:maj/3", "N" for no chord).
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub name: &'static str,
    /// How sure the model was, 0..1 (see `hmm::decode`).
    pub conf: f32,
}

#[cfg(test)]
impl Segment {
    fn with_conf(self, conf: f32) -> Segment {
        Segment { conf, ..self }
    }
}

pub struct Model {
    nets: Vec<net::Net>,
}

impl Model {
    /// The five networks from the folder holding `WEIGHT_FILES`.
    pub fn load(dir: &Path) -> Result<Model, String> {
        let nets = WEIGHT_FILES
            .iter()
            .map(|f| {
                let bytes = std::fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
                net::Net::from_state(pickle::read_state_dict(&bytes, "net")?).map_err(|e| format!("{f}: {e}"))
            })
            .collect::<Result<_, String>>()?;
        Ok(Model { nets })
    }

    /// None: `stop` was set (looked at before each network and each LSTM
    /// direction); otherwise the same numbers whatever `stop` is.
    fn probs_from_cqt(&self, c: &[[f32; cqt::BINS]], stop: &AtomicBool) -> Option<Vec<[f32; 100]>> {
        use rayon::prelude::*;
        let stopped = || stop.load(Ordering::Relaxed);
        let t = c.len();
        if t == 0 || self.nets.is_empty() {
            return Some(vec![[0f32; 100]; t]);
        }
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        let mut feats: Vec<Vec<f32>> = Vec::with_capacity(self.nets.len());
        for n in &self.nets {
            if stopped() {
                return None;
            }
            feats.push(n.forward_cnn(c, &mut buf_a, &mut buf_b));
        }
        drop(buf_a);
        drop(buf_b);
        let n_nets = self.nets.len();
        let lstm_outs: Vec<Vec<f32>> = (0..n_nets * 2)
            .into_par_iter()
            .map(|idx| {
                if stopped() {
                    return Vec::new();
                }
                let net_i = idx / 2;
                let rev = idx % 2 == 1;
                self.nets[net_i].forward_lstm_dir_seq(&feats[net_i], t, rev)
            })
            .collect();
        drop(feats);
        if stopped() {
            return None;
        }
        let k = 1.0 / n_nets as f32;
        let mut sum = vec![[0f32; 100]; t];
        sum.par_chunks_mut(32).enumerate().for_each(|(blk_i, chunk)| {
            let base_t = blk_i * 32;
            for (off, s) in chunk.iter_mut().enumerate() {
                let ti = base_t + off;
                let mut acc = [0f32; 100];
                for net_i in 0..n_nets {
                    let mut h = [0f32; 2 * net::HIDDEN];
                    h[..net::HIDDEN].copy_from_slice(&lstm_outs[net_i * 2][ti * net::HIDDEN..(ti + 1) * net::HIDDEN]);
                    h[net::HIDDEN..].copy_from_slice(&lstm_outs[net_i * 2 + 1][ti * net::HIDDEN..(ti + 1) * net::HIDDEN]);
                    let p = self.nets[net_i].apply_fc_softmax(&h);
                    for (a, b) in acc.iter_mut().zip(p) {
                        *a += b;
                    }
                }
                for v in acc.iter_mut() {
                    *v *= k;
                }
                *s = acc;
            }
        });
        Some(sum)
    }

    /// Per frame (hop 512 at 22050 Hz), the heads averaged over the five networks.
    fn probs(&self, mono: &[f32]) -> Vec<[f32; 100]> {
        let c = cqt::cqt(mono, cqt::tuning(mono));
        self.probs_from_cqt(&c, &AtomicBool::new(false)).unwrap_or_default()
    }

    /// None: `stop` was set part way.
    fn chords_from_cqt(&self, c: &[[f32; cqt::BINS]], stop: &AtomicBool) -> Option<Vec<Segment>> {
        let dt = cqt::HOP as f32 / SR as f32;
        let probs = self.probs_from_cqt(c, stop)?;
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        Some(hmm::decode(&probs)
            .into_iter()
            .map(|(a, b, name, conf)| Segment { start: a as f32 * dt, end: b as f32 * dt, name, conf })
            .collect())
    }

    /// The chords of `mono`: 22050 Hz, one channel, the whole track.
    pub fn chords(&self, mono: &[f32]) -> Vec<Segment> {
        let c = cqt::cqt(mono, cqt::tuning(mono));
        self.chords_from_cqt(&c, &AtomicBool::new(false)).unwrap_or_default()
    }
}

/// A track's chords: from the cache when this exact file was done before,
/// otherwise decoded and recognised (then cached). `cancel` stops it. The
/// user's corrections (see `correct`) are laid over the model's chords.
pub fn analyze(model: &Model, path: &Path, cache: &Path, cancel: &AtomicBool) -> Result<Vec<Segment>, String> {
    let before = SourceSnapshot::of_path_bytes(path).ok();
    let key = before.as_ref().map(file_key);
    let file = key.map(|h| cache.join(format!("{h:016x}.v2.json")));
    let mut segs = match file.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| from_json(&t)) {
        Some(segs) => segs,
        None => {
            let mono = audio::load_shared(path, cancel)?;
            // The parallel work on the analysis pool, its budget. Only the
            // pure compute goes in: the decode above may wait for another
            // job's, and a pool worker must never block on that.
            // A job stopped (another song) runs none of the five networks.
            let segs = crate::on_analysis_pool(|| {
                let c = cqt::cqt(&mono, cqt::tuning(&mono));
                model.chords_from_cqt(&c, cancel)
            });
            drop(mono);
            let segs = segs.ok_or("cancelled")?;
            // Kept only if the file is still what was read, as the analysis
            // cache does (docs/CACHE.md, D2).
            if let Some(f) = &file
                && SourceSnapshot::of_path_bytes(path).ok() == before
            {
                save(cache, f, &to_json(&segs));
            }
            segs
        }
    };
    if let Some(h) = key {
        overlay(&mut segs, cache, h);
    }
    Ok(segs)
}

fn overlay(segs: &mut [Segment], cache: &Path, h: u64) {
    for f in std::fs::read_to_string(fix_file(cache, h)).ok().and_then(|t| from_json(&t)).unwrap_or_default() {
        if let Some(s) = segs.iter_mut().find(|s| (s.start - f.start).abs() < 0.01) {
            s.name = f.name;
            s.conf = 1.0;
        }
    }
}

/// The user says segment `i` of this track is really `name`: it changes in
/// `segs` and is kept beside the cache, apart from the model's chords so a
/// newer model doesn't lose it. Corrections are matched by start time.
pub fn correct(path: &Path, cache: &Path, segs: &mut [Segment], i: usize, name: &str) -> Result<(), String> {
    let name = hmm::CHORDS.iter().find(|c| c.0 == name).ok_or_else(|| format!("unknown chord {name}"))?.0;
    let seg = segs.get_mut(i).ok_or("no such chord")?;
    seg.name = name;
    seg.conf = 1.0;
    let seg = seg.clone();
    let snap = SourceSnapshot::of_path_bytes(path).map_err(|e| format!("can't read the file: {e}"))?;
    let f = fix_file(cache, file_key(&snap));
    let mut fixes = std::fs::read_to_string(&f).ok().and_then(|t| from_json(&t)).unwrap_or_default();
    fixes.retain(|x| (x.start - seg.start).abs() >= 0.01);
    fixes.push(seg);
    if save(cache, &f, &to_json(&fixes)) { Ok(()) } else { Err("can't save the correction".into()) }
}

/// Whole-file save: written aside, then moved over the old one.
fn save(dir: &Path, f: &Path, text: &str) -> bool {
    let _ = std::fs::create_dir_all(dir);
    let tmp = f.with_extension("part");
    std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, f).is_ok()
}

/// A track as the analysis cache knows it (docs/CACHE.md, D3): path, size,
/// modified time and a sample of its contents.
pub(crate) fn file_key(s: &SourceSnapshot) -> u64 {
    let mut b = s.path.to_string_lossy().into_owned().into_bytes();
    b.extend(s.size.to_le_bytes());
    b.extend(s.mtime_ns.to_le_bytes());
    b.extend(s.sample);
    crate::spectrum::identity::fnv64(&b)
}

/// A track's key (from its chords) and tempo, from the caches alone: what
/// the Harmony panel worked out before; nothing is analysed here (1.6.3,
/// for the library's key and BPM).
pub fn key_and_bpm(path: &Path, cache: &Path) -> (Option<(usize, bool)>, Option<f32>) {
    let Ok(snap) = SourceSnapshot::of_path_bytes(path) else { return (None, None) };
    let h = file_key(&snap);
    let key = std::fs::read_to_string(cache.join(format!("{h:016x}.v2.json"))).ok().and_then(|t| from_json(&t)).and_then(|mut segs| {
        overlay(&mut segs, cache, h);
        song_key(&segs)
    });
    let bpm = std::fs::read_to_string(cache.join(format!("{h:016x}.beats2.json"))).ok()
        .and_then(|t| serde_json::from_str::<(f32, serde::de::IgnoredAny, serde::de::IgnoredAny)>(&t).ok())
        .map(|x| x.0).filter(|b| *b > 0.0);
    (key, bpm)
}

/// The Camelot wheel's name for a key: 1–12, A for minor, B for major
/// (C major is 8B, A minor 8A).
pub fn camelot(root: usize, minor: bool) -> (u8, char) {
    let major = if minor { (root + 3) % 12 } else { root % 12 };
    (((major * 7 % 12 + 7) % 12 + 1) as u8, if minor { 'A' } else { 'B' })
}

/// Keys a DJ mixes between: the same key, its relative (same number), or a
/// step round the wheel with the same letter.
pub fn mixes(a: (u8, char), b: (u8, char)) -> bool {
    let next = |n: u8| n % 12 + 1;
    a.0 == b.0 || (a.1 == b.1 && (next(a.0) == b.0 || next(b.0) == a.0))
}

/// Tempos within 6 %, a half or double tempo counting as the same.
pub fn tempo_near(a: f32, b: f32) -> bool {
    [1.0f32, 2.0, 0.5].iter().any(|k| (a * k / b - 1.0).abs() <= 0.06)
}

/// Where a track's beats are kept beside its chords.
pub fn beats_file(path: &Path, cache: &Path) -> Option<PathBuf> {
    SourceSnapshot::of_path_bytes(path).ok().map(|s| cache.join(format!("{:016x}.beats2.json", file_key(&s))))
}

fn fix_file(cache: &Path, h: u64) -> PathBuf {
    cache.join(format!("{h:016x}.fix.json"))
}

fn to_json(segs: &[Segment]) -> String {
    serde_json::to_string(&segs.iter().map(|s| (s.start, s.end, s.name, s.conf)).collect::<Vec<_>>()).unwrap_or_default()
}

fn from_json(t: &str) -> Option<Vec<Segment>> {
    let rows: Vec<(f32, f32, String, f32)> = serde_json::from_str(t).ok()?;
    rows.into_iter()
        .map(|(start, end, n, conf)| hmm::CHORDS.iter().find(|c| c.0 == n).map(|c| Segment { start, end, name: c.0, conf }))
        .collect()
}

/// The chord sounding at `t` seconds, and the one after it.
pub fn at(segs: &[Segment], t: f32) -> (Option<&Segment>, Option<&Segment>) {
    let i = segs.partition_point(|s| s.end <= t);
    (segs.get(i).filter(|s| s.start <= t), segs[i.min(segs.len())..].iter().find(|s| s.start > t))
}

/// Harte notation to the way a chord chart writes it: "C:maj" to "C",
/// "A:min7" to "Am7", "G:maj/3" to "G/B", "N" to "N.C.".
pub fn display(name: &str) -> String {
    const NOTES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
    if name == "N" || name == "X" {
        return "N.C.".into();
    }
    let (root, rest) = name.split_once(':').unwrap_or((name, "maj"));
    let (qual, bass) = rest.split_once('/').map_or((rest, None), |(q, b)| (q, Some(b)));
    let q = match qual {
        "maj" => "",
        "min" => "m",
        "7" => "7",
        "maj7" => "maj7",
        "min7" => "m7",
        "dim" => "dim",
        "aug" => "aug",
        "sus2" => "sus2",
        "sus4" => "sus4",
        "hdim7" => "m7b5",
        "dim7" => "dim7",
        "maj6" => "6",
        "min6" => "m6",
        "9" => "9",
        "maj9" => "maj9",
        "min9" => "m9",
        "11" => "11",
        "13" => "13",
        "minmaj7" => "m(maj7)",
        other => other,
    };
    let bass = bass.and_then(|b| {
        let semis = match b {
            "2" => 2, "b3" => 3, "3" => 4, "4" => 5, "b5" => 6, "5" => 7, "#5" => 8, "6" => 9, "b7" => 10, "7" => 11, "b2" => 1, "b6" => 8,
            _ => return None,
        };
        let r = NOTES.iter().position(|n| *n == root).or_else(|| ["C", "Db", "D", "D#", "E", "F", "Gb", "G", "G#", "A", "A#", "B"].iter().position(|n| *n == root))?;
        Some(NOTES[(r + semis) % 12])
    });
    match bass {
        Some(b) => format!("{root}{q}/{b}"),
        None => format!("{root}{q}"),
    }
}

/// The song's key from its chords, as (pitch class, minor): the key whose
/// notes the chords spend longest in, its own tonic chord breaking a tie
/// between a major key and its relative minor (1.6.3, for the whole-track
/// view's key lines).
pub fn song_key(segs: &[Segment]) -> Option<(usize, bool)> {
    let mut best: Option<((usize, bool), f32)> = None;
    for root in 0..12 {
        for minor in [false, true] {
            let steps: [usize; 7] = if minor { [0, 2, 3, 5, 7, 8, 10] } else { [0, 2, 4, 5, 7, 9, 11] };
            let scale: Vec<usize> = steps.iter().map(|s| (root + s) % 12).collect();
            let tonic = format!("{}:{}", ROOTS[root], if minor { "min" } else { "maj" });
            let mut score = 0.0;
            for s in segs {
                let t = tones(s.name);
                if t.is_empty() {
                    continue;
                }
                let d = (s.end - s.start).max(0.0);
                let inside = t.iter().filter(|p| scale.contains(p)).count() as f32 / t.len() as f32;
                score += d * inside;
                if s.name == tonic || s.name.starts_with(&format!("{tonic}7")) || s.name.starts_with(&format!("{tonic}/")) {
                    score += d * 0.5;
                }
            }
            if best.is_none_or(|(_, b)| score > b) {
                best = Some(((root, minor), score));
            }
        }
    }
    best.filter(|(_, s)| *s > 0.0).map(|(k, _)| k)
}

/// The roots as the model's chord names spell them, from C.
pub const ROOTS: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

/// The pitch classes (0 = C) a Harte chord name sounds, bass included.
pub fn tones(name: &str) -> Vec<usize> {
    let Some((root, rest)) = name.split_once(':') else { return Vec::new() };
    let Some(r) = ROOTS.iter().position(|n| *n == root) else { return Vec::new() };
    let (qual, bass) = rest.split_once('/').map_or((rest, None), |(q, b)| (q, Some(b)));
    let iv: &[usize] = match qual {
        "min" => &[0, 3, 7],
        "7" => &[0, 4, 7, 10],
        "maj7" => &[0, 4, 7, 11],
        "min7" => &[0, 3, 7, 10],
        "dim" => &[0, 3, 6],
        "aug" => &[0, 4, 8],
        "sus2" => &[0, 2, 7],
        "sus4" => &[0, 5, 7],
        "hdim7" => &[0, 3, 6, 10],
        "dim7" => &[0, 3, 6, 9],
        "maj6" => &[0, 4, 7, 9],
        "min6" => &[0, 3, 7, 9],
        "minmaj7" => &[0, 3, 7, 11],
        "9" => &[0, 4, 7, 10, 2],
        "maj9" => &[0, 4, 7, 11, 2],
        "min9" => &[0, 3, 7, 10, 2],
        "11" => &[0, 4, 7, 10, 2, 5],
        "13" => &[0, 4, 7, 10, 2, 9],
        _ => &[0, 4, 7],
    };
    let mut out: Vec<usize> = iv.iter().map(|i| (r + i) % 12).collect();
    let b = bass.and_then(|b| match b {
        "b2" => Some(1), "2" => Some(2), "b3" => Some(3), "3" => Some(4), "4" => Some(5), "b5" => Some(6),
        "5" => Some(7), "#5" | "b6" => Some(8), "6" => Some(9), "b7" => Some(10), "7" => Some(11), _ => None,
    });
    if let Some(b) = b
        && !out.contains(&((r + b) % 12))
    {
        out.push((r + b) % 12);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_sit_on_the_camelot_wheel_and_mix_with_their_neighbours() {
        assert_eq!(camelot(0, false), (8, 'B'));
        assert_eq!(camelot(9, true), (8, 'A'));
        assert_eq!(camelot(7, false), (9, 'B'));
        assert_eq!(camelot(4, true), (9, 'A'));
        assert_eq!(camelot(5, false), (7, 'B'));
        assert_eq!(camelot(11, false), (1, 'B'));
        assert_eq!(camelot(8, true), (1, 'A'));
        assert!(mixes((8, 'B'), (8, 'A')), "relative");
        assert!(mixes((12, 'B'), (1, 'B')), "round the wheel");
        assert!(!mixes((8, 'B'), (9, 'A')));
        assert!(!mixes((8, 'B'), (10, 'B')));
        assert!(tempo_near(120.0, 124.0) && tempo_near(60.0, 121.0) && !tempo_near(120.0, 130.0));
    }

    #[test]
    fn a_songs_key_comes_from_where_its_chords_spend_their_time() {
        let segs = |names: &[&'static str]| names.iter().enumerate()
            .map(|(i, n)| Segment { start: i as f32 * 2.0, end: i as f32 * 2.0 + 2.0, name: n, conf: 1.0 }).collect::<Vec<_>>();
        assert_eq!(song_key(&segs(&["C:maj", "F:maj", "G:maj", "C:maj"])), Some((0, false)));
        assert_eq!(song_key(&segs(&["A:min", "D:min", "E:maj", "A:min"])), Some((9, true)), "its own tonic beats the relative major");
        assert_eq!(song_key(&segs(&["G:maj", "D:maj", "E:min", "C:maj", "G:maj"])), Some((7, false)));
        assert_eq!(song_key(&segs(&["N", "N"])), None);
    }

    /// The signal `lv_refvec.py` made the reference from: C, Am, F, G, two
    /// seconds each, three harmonics a note.
    fn signal() -> Vec<f32> {
        let sr = SR as f64;
        let mut y = Vec::new();
        for notes in [[60, 64, 67, 48], [57, 60, 64, 45], [53, 57, 60, 41], [55, 59, 62, 43]] {
            for i in 0..2 * SR as usize {
                let t = i as f64 / sr;
                let mut v = 0.0;
                for m in notes {
                    let f = 440.0 * 2f64.powf((m as f64 - 69.0) / 12.0);
                    for h in 1..=3 {
                        v += (std::f64::consts::TAU * f * h as f64 * t).sin() / h as f64;
                    }
                }
                y.push((v * (t / 0.01).min(1.0) * 0.05) as f32);
            }
        }
        y
    }

    fn reference() -> serde_json::Value {
        serde_json::from_str(include_str!("refvec.json")).unwrap()
    }

    #[test]
    fn chord_names_read_like_a_chart() {
        assert_eq!(display("C:maj"), "C");
        assert_eq!(display("A:min7"), "Am7");
        assert_eq!(display("G:maj/3"), "G/B");
        assert_eq!(display("C:min/b7"), "Cm/Bb");
        assert_eq!(display("N"), "N.C.");
        // every name in the vocabulary reads as something
        for (n, _) in hmm::CHORDS {
            assert!(!display(n).is_empty());
        }
    }

    #[test]
    fn a_chord_names_its_notes() {
        assert_eq!(tones("C:maj"), [0, 4, 7]);
        assert_eq!(tones("A:min7"), [9, 0, 4, 7]);
        assert_eq!(tones("D:maj/b7"), [2, 6, 9, 0]);
        assert!(tones("N").is_empty());
    }

    #[test]
    fn the_chord_at_a_time_and_the_next_one() {
        let s = |a, b, n| Segment { start: a, end: b, name: n, conf: 0.5 };
        let segs = [s(0.0, 1.0, "N"), s(1.0, 3.0, "C:maj"), s(3.0, 5.0, "G:maj")];
        let (now, next) = at(&segs, 2.0);
        assert_eq!((now.unwrap().name, next.unwrap().name), ("C:maj", "G:maj"));
        let (now, next) = at(&segs, 4.5);
        assert_eq!((now.unwrap().name, next.map(|n| n.name)), ("G:maj", None));
        assert_eq!(at(&segs, 9.0).0, None);
    }

    #[test]
    fn cached_chords_come_back_the_same() {
        let s = |a, b, n| Segment { start: a, end: b, name: n, conf: 0.5 };
        let segs = vec![s(0.0, 1.5, "N"), s(1.5, 3.25, "A:min7")];
        assert_eq!(from_json(&to_json(&segs)), Some(segs));
        assert_eq!(from_json("[[0,1,\"Q:weird\"]]"), None);
    }

    #[test]
    fn new_audio_under_the_same_name_size_and_time_is_a_new_track() {
        let dir = std::env::temp_dir().join(format!("moosik-chordkey-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let track = dir.join("t.flac");
        std::fs::write(&track, b"first take!").unwrap();
        let when = std::fs::metadata(&track).unwrap().modified().unwrap();
        let a = file_key(&SourceSnapshot::of_path_bytes(&track).unwrap());
        std::fs::write(&track, b"second take").unwrap();
        std::fs::File::options().write(true).open(&track).unwrap().set_modified(when).unwrap();
        let b = file_key(&SourceSnapshot::of_path_bytes(&track).unwrap());
        assert_ne!(a, b);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_correction_outlives_the_model_cache() {
        let dir = std::env::temp_dir().join(format!("moosik-chordfix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let track = dir.join("t.flac");
        std::fs::write(&track, b"not really audio").unwrap();
        let s = |a, b, n| Segment { start: a, end: b, name: n, conf: 0.4 };
        let model = vec![s(0.0, 2.0, "C:maj"), s(2.0, 4.0, "G:maj"), s(4.0, 6.0, "A:min")];
        let mut segs = model.clone();
        correct(&track, &dir, &mut segs, 1, "G:sus4").unwrap();
        correct(&track, &dir, &mut segs, 2, "A:min7").unwrap();
        correct(&track, &dir, &mut segs, 1, "B:dim").unwrap(); // a second thought replaces the first
        assert!(correct(&track, &dir, &mut segs, 0, "Q:weird").is_err());
        assert_eq!(segs[1], s(2.0, 4.0, "B:dim").with_conf(1.0));
        // Fresh from the model (e.g. a new model, a new cache): the user's word still holds.
        let mut again = model.clone();
        overlay(&mut again, &dir, file_key(&SourceSnapshot::of_path_bytes(&track).unwrap()));
        assert_eq!(again, segs);
        assert_eq!(again[0], model[0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_signal_is_the_reference_one() {
        let s: f64 = signal().iter().map(|v| v.abs() as f64).sum();
        let want = reference()["signal_sum"].as_f64().unwrap();
        assert!((s - want).abs() / want < 1e-5, "{s} vs {want}");
    }

    #[test]
    fn tuning_and_cqt_match_librosa() {
        let y = signal();
        let r = reference();
        let tun = cqt::tuning(&y);
        assert_eq!(tun.to_bits(), cqt::v162_ref::tuning(&y).to_bits(), "tuning bit mismatch vs v1.6.2");
        assert!((tun - r["tuning"].as_f64().unwrap()).abs() < 1e-9, "tuning {tun}");
        let c = cqt::cqt(&y, tun);
        let c_old = cqt::v162_ref::cqt(&y, tun);
        assert_eq!(c.len(), c_old.len());
        for (fi, (ra, rb)) in c.iter().zip(c_old.iter()).enumerate() {
            for b in 0..cqt::BINS {
                assert_eq!(ra[b].to_bits(), rb[b].to_bits(), "cqt bit diff at frame {fi} bin {b}");
            }
        }
        let rs_new = audio::resample(&y, 48_000, SR);
        let rs_old = audio::v162_resample(&y, 48_000, SR);
        assert_eq!(rs_new.len(), rs_old.len());
        for (i, (a, b)) in rs_new.iter().zip(rs_old.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "resample bit diff at {i}");
        }
        assert_eq!(c.len(), r["n_frames"].as_u64().unwrap() as usize);
        for (fi, want) in r["cqt_frames"].as_array().unwrap().iter().zip(r["cqt"].as_array().unwrap()) {
            let row = &c[fi.as_u64().unwrap() as usize];
            let want: Vec<f64> = want.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let top = want.iter().cloned().fold(0.0, f64::max);
            for (b, (g, w)) in row.iter().zip(&want).enumerate() {
                assert!((*g as f64 - w).abs() <= 1e-4 * top + 1e-6, "frame {fi} bin {b}: {g} vs {w}");
            }
        }
    }

    #[test]
    #[ignore = "same-binary alternating A/B benchmark of chords pipeline (resample, tuning, cqt, hmm::decode) vs verbatim v1.6.2 on song1"]
    fn v162_chords_pipeline_bit_identical_and_ab_bench_song1() {
        use rodio::Source;
        use std::hint::black_box;
        use std::time::Instant;

        let path = Path::new(r"C:\Users\PC\Documents\ASYN\Audio Archive\Vocaloid\01_02_退廃的人生讃歌.flac");
        let file = std::fs::File::open(path).expect("open song1");
        let dec = rodio::Decoder::new(std::io::BufReader::new(file)).expect("decode song1");
        let rate = dec.sample_rate();
        let ch = (dec.channels() as usize).max(1);
        let mut raw_mono = Vec::new();
        let (mut sum, mut got) = (0.0f32, 0usize);
        for s in dec {
            sum += s as f32 / 32_768.0;
            got += 1;
            if got == ch {
                raw_mono.push(sum / ch as f32);
                (sum, got) = (0.0, 0);
            }
        }

        // Also generate a deterministic 9318-frame probability sequence for hmm::decode A/B
        let n_frames = 1 + (raw_mono.len() as f64 * (SR as f64 / rate as f64)).floor() as usize / cqt::HOP;
        let synth_probs: Vec<[f32; 100]> = (0..n_frames)
            .map(|t| {
                std::array::from_fn(|k| {
                    let v = 0.5 + 0.49 * ((t as f32 * 0.017 + k as f32 * 0.31).sin());
                    v.clamp(1e-4, 0.9999)
                })
            })
            .collect();

        let mut old_rs_ms = Vec::new();
        let mut new_rs_ms = Vec::new();
        let mut old_tun_ms = Vec::new();
        let mut new_tun_ms = Vec::new();
        let mut old_cqt_ms = Vec::new();
        let mut new_cqt_ms = Vec::new();
        let mut old_hmm_ms = Vec::new();
        let mut new_hmm_ms = Vec::new();

        for pair in 0..5 {
            let ((ro, y_old), (rn, y_new), order) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let yo = black_box(audio::v162_resample(black_box(&raw_mono), rate, SR));
                let ro = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let yn = black_box(audio::resample(black_box(&raw_mono), rate, SR));
                let rn = t1.elapsed().as_secs_f64() * 1e3;
                ((ro, yo), (rn, yn), "v162->new")
            } else {
                let t1 = Instant::now();
                let yn = black_box(audio::resample(black_box(&raw_mono), rate, SR));
                let rn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let yo = black_box(audio::v162_resample(black_box(&raw_mono), rate, SR));
                let ro = t0.elapsed().as_secs_f64() * 1e3;
                ((ro, yo), (rn, yn), "new->v162")
            };
            assert_eq!(y_old.len(), y_new.len());
            for (i, (a, b)) in y_old.iter().zip(y_new.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "pair {}: resample bit diff at {i}", pair + 1);
            }

            let ((to, tun_o), (tn, tun_n)) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let to_v = black_box(cqt::v162_ref::tuning(black_box(&y_new)));
                let to = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let tn_v = black_box(cqt::tuning(black_box(&y_new)));
                let tn = t1.elapsed().as_secs_f64() * 1e3;
                ((to, to_v), (tn, tn_v))
            } else {
                let t1 = Instant::now();
                let tn_v = black_box(cqt::tuning(black_box(&y_new)));
                let tn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let to_v = black_box(cqt::v162_ref::tuning(black_box(&y_new)));
                let to = t0.elapsed().as_secs_f64() * 1e3;
                ((to, to_v), (tn, tn_v))
            };
            assert_eq!(tun_o.to_bits(), tun_n.to_bits(), "pair {}: tuning bit diff", pair + 1);

            let ((co, cqt_o), (cn, cqt_n)) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let co_v = black_box(cqt::v162_ref::cqt(black_box(&y_new), tun_n));
                let co = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let cn_v = black_box(cqt::cqt(black_box(&y_new), tun_n));
                let cn = t1.elapsed().as_secs_f64() * 1e3;
                ((co, co_v), (cn, cn_v))
            } else {
                let t1 = Instant::now();
                let cn_v = black_box(cqt::cqt(black_box(&y_new), tun_n));
                let cn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let co_v = black_box(cqt::v162_ref::cqt(black_box(&y_new), tun_n));
                let co = t0.elapsed().as_secs_f64() * 1e3;
                ((co, co_v), (cn, cn_v))
            };
            assert_eq!(cqt_o.len(), cqt_n.len());
            for (fi, (ra, rb)) in cqt_o.iter().zip(cqt_n.iter()).enumerate() {
                for b in 0..cqt::BINS {
                    assert_eq!(ra[b].to_bits(), rb[b].to_bits(), "pair {}: cqt bit diff at frame {fi} bin {b}", pair + 1);
                }
            }

            let ((ho, hmm_o), (hn, hmm_n)) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let ho_v = black_box(hmm::v162_decode(black_box(&synth_probs)));
                let ho = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let hn_v = black_box(hmm::decode(black_box(&synth_probs)));
                let hn = t1.elapsed().as_secs_f64() * 1e3;
                ((ho, ho_v), (hn, hn_v))
            } else {
                let t1 = Instant::now();
                let hn_v = black_box(hmm::decode(black_box(&synth_probs)));
                let hn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let ho_v = black_box(hmm::v162_decode(black_box(&synth_probs)));
                let ho = t0.elapsed().as_secs_f64() * 1e3;
                ((ho, ho_v), (hn, hn_v))
            };
            assert_eq!(hmm_o.len(), hmm_n.len());
            for ((a0, b0, n0, c0), (a1, b1, n1, c1)) in hmm_o.iter().zip(hmm_n.iter()) {
                assert_eq!((a0, b0, n0, c0.to_bits()), (a1, b1, n1, c1.to_bits()));
            }

            println!(
                "  chords pair {} ({order}): resample {:.2}->{:.2}ms | tuning {:.2}->{:.2}ms | cqt {:.2}->{:.2}ms | hmm {:.2}->{:.2}ms | bit_diffs=0",
                pair + 1, ro, rn, to, tn, co, cn, ho, hn
            );
            old_rs_ms.push(ro);
            new_rs_ms.push(rn);
            old_tun_ms.push(to);
            new_tun_ms.push(tn);
            old_cqt_ms.push(co);
            new_cqt_ms.push(cn);
            old_hmm_ms.push(ho);
            new_hmm_ms.push(hn);
        }
        old_rs_ms.sort_by(f64::total_cmp);
        new_rs_ms.sort_by(f64::total_cmp);
        old_tun_ms.sort_by(f64::total_cmp);
        new_tun_ms.sort_by(f64::total_cmp);
        old_cqt_ms.sort_by(f64::total_cmp);
        new_cqt_ms.sort_by(f64::total_cmp);
        old_hmm_ms.sort_by(f64::total_cmp);
        new_hmm_ms.sort_by(f64::total_cmp);
        println!(
            "  CHORDS MEDIAN (song1, workers=6): resample {:.2}ms -> {:.2}ms ({:.2}x) | tuning {:.2}ms -> {:.2}ms ({:.2}x) | cqt {:.2}ms -> {:.2}ms ({:.2}x) | hmm::decode {:.2}ms -> {:.2}ms ({:.2}x)",
            old_rs_ms[2], new_rs_ms[2], old_rs_ms[2] / new_rs_ms[2],
            old_tun_ms[2], new_tun_ms[2], old_tun_ms[2] / new_tun_ms[2],
            old_cqt_ms[2], new_cqt_ms[2], old_cqt_ms[2] / new_cqt_ms[2],
            old_hmm_ms[2], new_hmm_ms[2], old_hmm_ms[2] / new_hmm_ms[2],
        );
    }

    #[test]
    fn the_chord_vocabulary_is_well_formed() {
        assert_eq!(hmm::CHORDS.len(), 301);
        assert_eq!(hmm::CHORDS[0].0, "N");
        for (name, a) in hmm::CHORDS {
            for (i, &v) in a.iter().enumerate() {
                assert!((v as i32) < net::HEADS[i] as i32 && (i >= 2 || v >= 0), "{name}");
            }
        }
    }

    #[test]
    fn decoding_holds_a_chord_until_it_clearly_changes() {
        // Two chords, each clearly most likely for 50 frames, with a blip.
        let c = hmm::CHORDS.iter().position(|c| c.0 == "C:maj").unwrap();
        let g = hmm::CHORDS.iter().position(|c| c.0 == "G:maj").unwrap();
        let frame = |want: usize| {
            let mut p = [1e-3f32; 100];
            let a = hmm::CHORDS[want].1;
            let starts = [0usize, 73, 86, 90, 94, 97];
            for i in 0..6 {
                if a[i] >= 0 {
                    p[starts[i] + a[i] as usize] = 0.9;
                }
            }
            p
        };
        let mut probs: Vec<[f32; 100]> = (0..50).map(|_| frame(c)).chain((0..50).map(|_| frame(g))).collect();
        probs[20] = frame(g); // one stray frame doesn't pay the change penalty
        let segs = hmm::decode(&probs);
        let names: Vec<&str> = segs.iter().map(|s| s.2).collect();
        // The path always starts on "no chord" (as the original's does).
        assert_eq!(names, ["N", "C:maj", "G:maj"], "{segs:?}");
        assert_eq!((segs[1].0, segs[1].1), (1, 50));
    }

    /// The whole path against the Python original. Needs the weights:
    /// MOOSIK_LV_WEIGHTS = the folder with the five `.sdict` files.
    #[test]
    #[ignore]
    fn the_model_matches_the_python_original() {
        let dir = std::env::var("MOOSIK_LV_WEIGHTS").expect("set MOOSIK_LV_WEIGHTS to the weights folder");
        let m = Model::load(Path::new(&dir)).unwrap();
        let y = signal();
        let p = m.probs(&y);
        let r = reference();
        let mut worst = 0f32;
        for (fi, heads) in r["cqt_frames"].as_array().unwrap().iter().zip(r["probs"].as_array().unwrap()) {
            let row = &p[fi.as_u64().unwrap() as usize];
            let want: Vec<f32> = heads.as_array().unwrap().iter().flat_map(|h| h.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
            for (g, w) in row.iter().zip(&want) {
                worst = worst.max((g - w).abs());
            }
        }
        assert!(worst < 1e-3, "largest probability difference {worst}");
        let got: Vec<(f32, f32, &str)> = m.chords(&y).iter().map(|s| (s.start, s.end, s.name)).collect();
        let want: Vec<(f32, f32, String)> = r["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| (l[0].as_f64().unwrap() as f32, l[1].as_f64().unwrap() as f32, l[2].as_str().unwrap().to_string()))
            .collect();
        assert_eq!(got.len(), want.len(), "{got:?}");
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.2, w.2);
            assert!((g.0 - w.0).abs() < 1e-3 && (g.1 - w.1).abs() < 1e-3, "{g:?} vs {w:?}");
        }
        eprintln!("worst probability difference {worst}");
    }

    /// How long three minutes take (prints; needs the weights like the test above).
    #[test]
    #[ignore]
    fn three_minutes_take_seconds() {
        let dir = std::env::var("MOOSIK_LV_WEIGHTS").expect("set MOOSIK_LV_WEIGHTS to the weights folder");
        let t0 = std::time::Instant::now();
        let m = Model::load(Path::new(&dir)).unwrap();
        let load = t0.elapsed();
        let y: Vec<f32> = signal().iter().cycle().take(180 * SR as usize).copied().collect();
        for from in [44_100, 48_000] {
            let x: Vec<f32> = y.iter().cycle().take(180 * from as usize).copied().collect();
            let t = std::time::Instant::now();
            let _ = audio::resample(&x, from, SR);
            eprintln!("resampling 3 min from {from} Hz: {:?}", t.elapsed());
        }
        let t1 = std::time::Instant::now();
        let c = cqt::cqt(&y, cqt::tuning(&y));
        let front = t1.elapsed();
        let t2 = std::time::Instant::now();
        let _ = m.nets[0].forward(&c);
        let one = t2.elapsed();
        eprintln!("load {load:?}, tuning + CQT {front:?}, one network {one:?} (five: about {:?})", one * 5);
    }

    /// Chords for every `Track*/mix.flac` under MOOSIK_CHORD_EVAL, written to
    /// `<track>/chords_rust.json` for the Python scorer.
    #[test]
    #[ignore]
    fn dump_for_scoring() {
        let dir = std::env::var("MOOSIK_LV_WEIGHTS").expect("MOOSIK_LV_WEIGHTS");
        let set = std::env::var("MOOSIK_CHORD_EVAL").expect("MOOSIK_CHORD_EVAL");
        let m = Model::load(Path::new(&dir)).unwrap();
        let mut tracks: Vec<_> = std::fs::read_dir(&set).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("mix.flac").exists()).collect();
        tracks.sort();
        for t in tracks.iter().take(20) {
            let t0 = std::time::Instant::now();
            let mono = audio::load(&t.join("mix.flac"), &AtomicBool::new(false)).unwrap();
            let segs = m.chords(&mono);
            std::fs::write(t.join("chords_rust.json"), to_json(&segs)).unwrap();
            eprintln!("{} {:.1}s for {:.0}s", t.display(), t0.elapsed().as_secs_f32(), mono.len() as f32 / SR as f32);
        }
    }

    struct Model3a03 {
        nets: Vec<net::old_3a03dc0::Net3a03>,
    }

    impl Model3a03 {
        fn load(dir: &Path) -> Result<Model3a03, String> {
            let nets = WEIGHT_FILES
                .iter()
                .map(|f| {
                    let bytes = std::fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
                    net::old_3a03dc0::Net3a03::from_state(pickle::read_state_dict(&bytes, "net")?).map_err(|e| format!("{f}: {e}"))
                })
                .collect::<Result<_, String>>()?;
            Ok(Model3a03 { nets })
        }

        /// Verbatim `3a03dc0` `Model::probs`.
        fn probs(&self, mono: &[f32]) -> Vec<[f32; 100]> {
            let c = cqt::cqt(mono, cqt::tuning(mono));
            let mut sum = vec![[0f32; 100]; c.len()];
            for n in &self.nets {
                for (s, p) in sum.iter_mut().zip(n.forward(&c)) {
                    s.iter_mut().zip(p).for_each(|(a, b)| *a += b);
                }
            }
            let k = 1.0 / self.nets.len() as f32;
            sum.iter_mut().for_each(|s| s.iter_mut().for_each(|v| *v *= k));
            sum
        }

        /// Verbatim `3a03dc0` `Model::chords`.
        fn chords(&self, mono: &[f32]) -> Vec<Segment> {
            let dt = cqt::HOP as f32 / SR as f32;
            hmm::decode(&self.probs(mono))
                .into_iter()
                .map(|(a, b, name, conf)| Segment { start: a as f32 * dt, end: b as f32 * dt, name, conf })
                .collect()
        }
    }

    /// Verbatim `3a03dc0` `chords::analyze`.
    fn analyze_3a03dc0(model: &Model3a03, path: &Path, cache: &Path, cancel: &AtomicBool) -> Result<Vec<Segment>, String> {
        let before = SourceSnapshot::of_path_bytes(path).ok();
        let key = before.as_ref().map(file_key);
        let file = key.map(|h| cache.join(format!("{h:016x}.v2.json")));
        let mut segs = match file.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| from_json(&t)) {
            Some(segs) => segs,
            None => {
                let mono = audio::old_3a03dc0_load(path, cancel)?;
                let segs = model.chords(&mono);
                if let Some(f) = &file
                    && SourceSnapshot::of_path_bytes(path).ok() == before
                {
                    save(cache, f, &to_json(&segs));
                }
                segs
            }
        };
        if let Some(h) = key {
            overlay(&mut segs, cache, h);
        }
        Ok(segs)
    }

    /// Verbatim `3a03dc0` `beats::analyze`.
    fn beats_analyze_3a03dc0(path: &Path, cache: &Path, cancel: &AtomicBool) -> Result<Option<crate::beats::Beats>, String> {
        let file = beats_file(path, cache);
        if let Some(f) = &file
            && let Ok(t) = std::fs::read_to_string(f)
            && let Ok((bpm, at, parts)) = serde_json::from_str::<(f32, Vec<f32>, Vec<(f32, f32, char)>)>(&t)
        {
            let sections = parts.into_iter().map(|(start, end, label)| crate::sections::Section { start, end, label }).collect();
            return Ok((bpm > 0.0).then_some(crate::beats::Beats { bpm, at, sections }));
        }
        let mono = audio::old_3a03dc0_load(path, cancel)?;
        let mut beats = crate::beats::track(&mono, SR);
        if let Some(b) = beats.as_mut() {
            b.sections = crate::sections::find(&mono, SR, &b.at);
        }
        if let Some(f) = file {
            let _ = std::fs::create_dir_all(cache);
            let json = beats.as_ref().map_or_else(|| "[0,[],[]]".to_string(), |b| {
                let parts: Vec<(f32, f32, char)> = b.sections.iter().map(|s| (s.start, s.end, s.label)).collect();
                serde_json::to_string(&(b.bpm, &b.at, parts)).unwrap_or_default()
            });
            let tmp = f.with_extension("part");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &f);
            }
        }
        Ok(beats)
    }

    fn synth_state_dict(seed0: u64) -> std::collections::HashMap<String, pickle::Tensor> {
        let mut seed = seed0;
        let mut mk = |shape: &[usize], scale: f32| -> pickle::Tensor {
            let n: usize = shape.iter().product();
            let mut data = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                data.push(u * scale);
            }
            pickle::Tensor { shape: shape.to_vec(), data }
        };
        let mut map = std::collections::HashMap::new();
        let spec = [
            ("1a", 1, 16),
            ("1b", 16, 16),
            ("1c", 16, 16),
            ("2a", 16, 32),
            ("2b", 32, 32),
            ("2c", 32, 32),
            ("3a", 32, 64),
            ("3b", 64, 64),
            ("4a", 64, 80),
            ("4b", 80, 80),
        ];
        for (n, cin, cout) in spec {
            map.insert(format!("audio_feature_block.conv{n}.weight"), mk(&[cout, cin, 3, 3], 0.08));
            map.insert(format!("audio_feature_block.conv{n}.bias"), mk(&[cout], 0.02));
        }
        for suffix in ["", "_reverse"] {
            map.insert(format!("lstm1.weight_ih_l0{suffix}"), mk(&[4 * net::HIDDEN, 240], 0.05));
            map.insert(format!("lstm1.weight_hh_l0{suffix}"), mk(&[4 * net::HIDDEN, net::HIDDEN], 0.05));
            map.insert(format!("lstm1.bias_ih_l0{suffix}"), mk(&[4 * net::HIDDEN], 0.02));
            map.insert(format!("lstm1.bias_hh_l0{suffix}"), mk(&[4 * net::HIDDEN], 0.02));
        }
        map.insert("final_fc1.weight".into(), mk(&[100, 2 * net::HIDDEN], 0.05));
        map.insert("final_fc1.bias".into(), mk(&[100], 0.02));
        map
    }

    fn write_test_wav(path: &Path, rate: u32, secs: usize) {
        let frames = rate as usize * secs;
        let channels = 2u16;
        let data_bytes = (frames * channels as usize * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let t = i as f32 / rate as f32;
            let l = ((t * 440.0 * std::f32::consts::TAU).sin() * 8000.0) as i16;
            let r = ((t * 659.25 * std::f32::consts::TAU).sin() * 6000.0) as i16;
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        std::fs::write(path, wav).unwrap();
    }

    #[test]
    fn a_stopped_chord_job_runs_no_networks_and_a_running_one_is_unchanged() {
        let model = Model { nets: vec![net::Net::from_state(synth_state_dict(0x0BAD_5EED)).unwrap()] };
        let y = signal();
        let c = cqt::cqt(&y, cqt::tuning(&y));
        assert!(model.chords_from_cqt(&c, &AtomicBool::new(true)).is_none());
        let run = model.chords_from_cqt(&c, &AtomicBool::new(false)).expect("not stopped");
        assert_eq!(run, model.chords(&y));
    }

    #[test]
    fn v163r2_piece2_net_probs_and_shared_load_bit_identical_to_3a03dc0() {
        let sd0 = synth_state_dict(0x1234_5678_9ABC_DEF0);
        let sd1 = synth_state_dict(0xFEDC_BA98_7654_3211);
        let new_model = Model {
            nets: vec![
                net::Net::from_state(sd0.clone()).unwrap(),
                net::Net::from_state(sd1.clone()).unwrap(),
            ],
        };
        let old_model = Model3a03 {
            nets: vec![
                net::old_3a03dc0::Net3a03::from_state(sd0).unwrap(),
                net::old_3a03dc0::Net3a03::from_state(sd1).unwrap(),
            ],
        };

        let y = signal();
        let full_cqt = cqt::cqt(&y, cqt::tuning(&y));
        // Boundary frame counts (0, 1, 2, 3, 4, 5, 6, 7, 17) covering 1-row and 4-row tiles:
        for len in [0usize, 1, 2, 3, 4, 5, 6, 7, 17] {
            let sub = &full_cqt[..len];
            let p_new = new_model.nets[0].forward(sub);
            let p_old = old_model.nets[0].forward(sub);
            assert_eq!(p_new.len(), p_old.len(), "len={len}");
            for (ti, (rn, ro)) in p_new.iter().zip(p_old.iter()).enumerate() {
                for o in 0..100 {
                    assert_eq!(rn[o].to_bits(), ro[o].to_bits(), "len={len} frame={ti} head_out={o}");
                }
            }
        }

        // Full ensemble Model::probs & Model::chords exact bit parity:
        let probs_new = new_model.probs(&y);
        let probs_old = old_model.probs(&y);
        assert_eq!(probs_new.len(), probs_old.len());
        for (ti, (rn, ro)) in probs_new.iter().zip(probs_old.iter()).enumerate() {
            for o in 0..100 {
                assert_eq!(rn[o].to_bits(), ro[o].to_bits(), "ensemble probs diff at frame={ti} out={o}");
            }
        }
        let segs_new = new_model.chords(&y);
        let segs_old = old_model.chords(&y);
        assert_eq!(segs_new.len(), segs_old.len());
        for (i, (sn, so)) in segs_new.iter().zip(segs_old.iter()).enumerate() {
            assert_eq!(
                (sn.start.to_bits(), sn.end.to_bits(), sn.name, sn.conf.to_bits()),
                (so.start.to_bits(), so.end.to_bits(), so.name, so.conf.to_bits()),
                "segment diff at {i}"
            );
        }

        // Verify audio::load, concurrent audio::load_shared coalescing, cancel isolation, and zero retained entries:
        let dir = std::env::temp_dir().join(format!("moosik_piece2_shared_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("test12s.wav");
        write_test_wav(&wav, 48_000, 12);

        let no_cancel = AtomicBool::new(false);
        let m_old = audio::old_3a03dc0_load(&wav, &no_cancel).unwrap();
        let m_new = audio::load(&wav, &no_cancel).unwrap();
        assert_eq!(m_old.len(), m_new.len());
        for (i, (a, b)) in m_old.iter().zip(m_new.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "audio::load bit diff at {i}");
        }

        let barrier = std::sync::Barrier::new(4);
        let shared_arcs: Vec<std::sync::Arc<Vec<f32>>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        audio::load_shared(&wav, &no_cancel).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(audio::in_flight_count(), 0, "in-flight map must retain 0 entries after completion");
        for arc in &shared_arcs {
            assert_eq!(arc.len(), m_old.len());
            for (i, (a, b)) in arc.iter().zip(m_old.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "load_shared bit diff at {i}");
            }
        }
        // At least two concurrent barrier-synchronized callers should share the exact same allocation:
        let shared_same = (1..shared_arcs.len()).any(|i| std::sync::Arc::ptr_eq(&shared_arcs[0], &shared_arcs[i]));
        assert!(shared_same, "expected concurrent load_shared callers to coalesce onto one Arc");
        drop(shared_arcs);

        // Pre-cancelled caller must fail immediately without affecting an uncancelled caller:
        let yes_cancel = AtomicBool::new(true);
        assert_eq!(audio::load_shared(&wav, &yes_cancel).unwrap_err(), "cancelled");
        let ok_after = audio::load_shared(&wav, &no_cancel).unwrap();
        assert_eq!(ok_after.len(), m_old.len());
        assert_eq!(audio::in_flight_count(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Piece 2 F7 real-song bit-identity check + same-binary alternating Old/New benchmark on song1"]
    fn v163r2_piece2_f7_real_song_ab_bench_and_parity() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        let model_dir = PathBuf::from(std::env::var("USERPROFILE").unwrap()).join(r".moosik\models\chords-lv-chordia-1.1.0");
        let song = Path::new(r"C:\Users\PC\Documents\ASYN\Audio Archive\Vocaloid\01_02_退廃的人生讃歌.flac");
        let cancel = AtomicBool::new(false);
        let tmp = std::env::temp_dir().join(format!("moosik_v163r2_p2_f7_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let new_model = Model::load(&model_dir).expect("load new Model");
        let old_model = Model3a03::load(&model_dir).expect("load verbatim 3a03dc0 Model");

        // 1. Full-song exact `to_bits()` parity on `Model::probs`, `chords::analyze`, and `beats::analyze`
        {
            let mono_old = audio::old_3a03dc0_load(song, &cancel).unwrap();
            let mono_new = audio::load(song, &cancel).unwrap();
            assert_eq!(mono_old.len(), mono_new.len());
            for (i, (a, b)) in mono_old.iter().zip(mono_new.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "song1 load_mono bit diff at {i}");
            }
            let probs_old = old_model.probs(&mono_old);
            let probs_new = new_model.probs(&mono_new);
            assert_eq!(probs_old.len(), probs_new.len());
            for (ti, (ro, rn)) in probs_old.iter().zip(probs_new.iter()).enumerate() {
                for o in 0..100 {
                    assert_eq!(ro[o].to_bits(), rn[o].to_bits(), "song1 probs bit diff at frame={ti} out={o}");
                }
            }
            drop(mono_old);
            drop(mono_new);
            drop(probs_old);
            drop(probs_new);
            println!("PIECE2_PARITY: song1 full 9318x100 probabilities & load_mono bit_diffs = 0");
        }

        // 2. Same-executable alternating Old vs New (5 pairs) for solo `chords::analyze` and concurrent `chords + beats`
        let mut solo_old_ms = Vec::new();
        let mut solo_new_ms = Vec::new();
        let mut both_old_ms = Vec::new();
        let mut both_new_ms = Vec::new();

        for pair in 0..5 {
            let co = tmp.join(format!("solo_o_{pair}"));
            let cn = tmp.join(format!("solo_n_{pair}"));
            let ((to_ms, seg_o), (tn_ms, seg_n), order) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let so = black_box(analyze_3a03dc0(&old_model, song, &co, &cancel).unwrap());
                let to_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let sn = black_box(analyze(&new_model, song, &cn, &cancel).unwrap());
                let tn_ms = t1.elapsed().as_secs_f64() * 1e3;
                ((to_ms, so), (tn_ms, sn), "old->new")
            } else {
                let t1 = Instant::now();
                let sn = black_box(analyze(&new_model, song, &cn, &cancel).unwrap());
                let tn_ms = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let so = black_box(analyze_3a03dc0(&old_model, song, &co, &cancel).unwrap());
                let to_ms = t0.elapsed().as_secs_f64() * 1e3;
                ((to_ms, so), (tn_ms, sn), "new->old")
            };
            assert_eq!(seg_o.len(), seg_n.len());
            for (i, (a, b)) in seg_o.iter().zip(seg_n.iter()).enumerate() {
                assert_eq!(
                    (a.start.to_bits(), a.end.to_bits(), a.name, a.conf.to_bits()),
                    (b.start.to_bits(), b.end.to_bits(), b.name, b.conf.to_bits()),
                    "solo segment diff at pair={pair} idx={i}"
                );
            }
            solo_old_ms.push(to_ms);
            solo_new_ms.push(tn_ms);

            let b_co = tmp.join(format!("both_co_{pair}"));
            let b_bo = tmp.join(format!("both_bo_{pair}"));
            let b_cn = tmp.join(format!("both_cn_{pair}"));
            let b_bn = tmp.join(format!("both_bn_{pair}"));
            let run_old_both = || {
                let t = Instant::now();
                let (so, bo) = std::thread::scope(|s| {
                    let h1 = s.spawn(|| analyze_3a03dc0(&old_model, song, &b_co, &cancel).unwrap());
                    let h2 = s.spawn(|| beats_analyze_3a03dc0(song, &b_bo, &cancel).unwrap());
                    (h1.join().unwrap(), h2.join().unwrap())
                });
                (t.elapsed().as_secs_f64() * 1e3, so, bo)
            };
            let run_new_both = || {
                let t = Instant::now();
                let (sn, bn) = std::thread::scope(|s| {
                    let h1 = s.spawn(|| analyze(&new_model, song, &b_cn, &cancel).unwrap());
                    let h2 = s.spawn(|| crate::beats::analyze(song, &b_bn, &cancel).unwrap());
                    (h1.join().unwrap(), h2.join().unwrap())
                });
                (t.elapsed().as_secs_f64() * 1e3, sn, bn)
            };
            let ((bo_ms, so2, bto), (bn_ms, sn2, btn)) = if pair % 2 == 0 {
                let r0 = run_old_both();
                let r1 = run_new_both();
                (r0, r1)
            } else {
                let r1 = run_new_both();
                let r0 = run_old_both();
                (r0, r1)
            };
            assert_eq!(audio::in_flight_count(), 0);
            assert_eq!(so2.len(), sn2.len());
            for (a, b) in so2.iter().zip(sn2.iter()) {
                assert_eq!(
                    (a.start.to_bits(), a.end.to_bits(), a.name, a.conf.to_bits()),
                    (b.start.to_bits(), b.end.to_bits(), b.name, b.conf.to_bits()),
                );
            }
            let (bto, btn) = (bto.unwrap(), btn.unwrap());
            assert_eq!(bto.bpm.to_bits(), btn.bpm.to_bits());
            assert_eq!(bto.at.len(), btn.at.len());
            for (a, b) in bto.at.iter().zip(btn.at.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(bto.sections.len(), btn.sections.len());
            for (a, b) in bto.sections.iter().zip(btn.sections.iter()) {
                assert_eq!((a.start.to_bits(), a.end.to_bits(), a.label), (b.start.to_bits(), b.end.to_bits(), b.label));
            }
            both_old_ms.push(bo_ms);
            both_new_ms.push(bn_ms);
            println!(
                "PIECE2_PAIR {} ({order}): solo_chords {:.1} -> {:.1} ms ({:.2}x) | chords+beats {:.1} -> {:.1} ms ({:.2}x)",
                pair + 1,
                to_ms,
                tn_ms,
                to_ms / tn_ms,
                bo_ms,
                bn_ms,
                bo_ms / bn_ms
            );
        }

        // 3. Same-executable alternating Old vs New (3 pairs) for Simultaneous F1 (Superlet CPU) + Chords + Beats
        crate::spectrum::gpu_calib::set_workers(6);
        crate::spectrum::gpu_calib::set_mode(crate::spectrum::gpu_calib::GpuMode::Off);
        let mut sim_wall_old = Vec::new();
        let mut sim_wall_new = Vec::new();
        let mut sim_f1_old = Vec::new();
        let mut sim_f1_new = Vec::new();
        let mut sim_ch_old = Vec::new();
        let mut sim_ch_new = Vec::new();
        let mut sim_bt_old = Vec::new();
        let mut sim_bt_new = Vec::new();

        for pair in 0..3 {
            let run_sim = |is_new: bool, tag: &str| -> (f64, f64, f64, f64) {
                let sc = tmp.join(format!("sim_spec_{tag}_{pair}"));
                let cc = tmp.join(format!("sim_ch_{tag}_{pair}"));
                let bc = tmp.join(format!("sim_bt_{tag}_{pair}"));
                std::fs::create_dir_all(&sc).unwrap();
                let aslt_cfg = crate::spectrum::aslt::AsltPreset::Standard.config();
                let t_wall = Instant::now();
                let (tf1, tch, tbt) = std::thread::scope(|s| {
                    let hf = s.spawn(|| {
                        let mut win = crate::spectrum::SpectrumWindow::new_fresh_profile();
                        win.analyzer.cache_dir_override = Some(sc);
                        win.bar_mapping = crate::spectrum::BarMappingMode::Superlet;
                        win.analyzer.bar_mapping = crate::spectrum::BarMappingMode::Superlet;
                        win.analyzer.aslt_preset = Some(crate::spectrum::aslt::AsltPreset::Standard);
                        win.analyzer.aslt_cfg = aslt_cfg;
                        let t = Instant::now();
                        win.analyzer.start_preprocess(song.to_path_buf());
                        while win.analyzer.analysis_busy() {
                            win.tick(0.0, false);
                            std::thread::sleep(Duration::from_millis(4));
                        }
                        win.tick(0.0, false);
                        assert!(!win.analyzer.pre_frames.is_empty());
                        t.elapsed().as_secs_f64() * 1e3
                    });
                    let hc = s.spawn(|| {
                        let t = Instant::now();
                        if is_new {
                            let _ = analyze(&new_model, song, &cc, &cancel).unwrap();
                        } else {
                            let _ = analyze_3a03dc0(&old_model, song, &cc, &cancel).unwrap();
                        }
                        t.elapsed().as_secs_f64() * 1e3
                    });
                    let hb = s.spawn(|| {
                        let t = Instant::now();
                        if is_new {
                            let _ = crate::beats::analyze(song, &bc, &cancel).unwrap();
                        } else {
                            let _ = beats_analyze_3a03dc0(song, &bc, &cancel).unwrap();
                        }
                        t.elapsed().as_secs_f64() * 1e3
                    });
                    (hf.join().unwrap(), hc.join().unwrap(), hb.join().unwrap())
                });
                (t_wall.elapsed().as_secs_f64() * 1e3, tf1, tch, tbt)
            };

            let (ro, rn, order) = if pair % 2 == 0 {
                let ro = run_sim(false, "o");
                let rn = run_sim(true, "n");
                (ro, rn, "old->new")
            } else {
                let rn = run_sim(true, "n");
                let ro = run_sim(false, "o");
                (ro, rn, "new->old")
            };
            sim_wall_old.push(ro.0);
            sim_wall_new.push(rn.0);
            sim_f1_old.push(ro.1);
            sim_f1_new.push(rn.1);
            sim_ch_old.push(ro.2);
            sim_ch_new.push(rn.2);
            sim_bt_old.push(ro.3);
            sim_bt_new.push(rn.3);
            println!(
                "PIECE2_SIM_PAIR {} ({order}): wall {:.1}->{:.1}ms | F1 {:.1}->{:.1}ms | chords {:.1}->{:.1}ms | beats {:.1}->{:.1}ms",
                pair + 1, ro.0, rn.0, ro.1, rn.1, ro.2, rn.2, ro.3, rn.3
            );
        }

        let med_worst = |v: &mut [f64]| -> (f64, f64) {
            v.sort_by(f64::total_cmp);
            (v[v.len() / 2], *v.last().unwrap())
        };
        let (so_m, so_w) = med_worst(&mut solo_old_ms);
        let (sn_m, sn_w) = med_worst(&mut solo_new_ms);
        let (bo_m, bo_w) = med_worst(&mut both_old_ms);
        let (bn_m, bn_w) = med_worst(&mut both_new_ms);
        let (wo_m, wo_w) = med_worst(&mut sim_wall_old);
        let (wn_m, wn_w) = med_worst(&mut sim_wall_new);
        let (fo_m, fo_w) = med_worst(&mut sim_f1_old);
        let (fn_m, fn_w) = med_worst(&mut sim_f1_new);
        let (co_m, co_w) = med_worst(&mut sim_ch_old);
        let (cn_m, cn_w) = med_worst(&mut sim_ch_new);
        let (bto_m, bto_w) = med_worst(&mut sim_bt_old);
        let (btn_m, btn_w) = med_worst(&mut sim_bt_new);

        println!(
            "PIECE2_SUMMARY [song1 216.4s, workers=6]:\n\
             - solo chords::analyze       : old med={so_m:.1} worst={so_w:.1} ms -> new med={sn_m:.1} worst={sn_w:.1} ms ({:.2}x, -{:.2}s)\n\
             - chords + beats concurrent  : old med={bo_m:.1} worst={bo_w:.1} ms -> new med={bn_m:.1} worst={bn_w:.1} ms ({:.2}x, -{:.2}s)\n\
             - F1 + chords + beats wall   : old med={wo_m:.1} worst={wo_w:.1} ms -> new med={wn_m:.1} worst={wn_w:.1} ms ({:.2}x, -{:.2}s)\n\
             - F1 Superlet in simultaneous: old med={fo_m:.1} worst={fo_w:.1} ms -> new med={fn_m:.1} worst={fn_w:.1} ms\n\
             - chords in simultaneous     : old med={co_m:.1} worst={co_w:.1} ms -> new med={cn_m:.1} worst={cn_w:.1} ms ({:.2}x)\n\
             - beats in simultaneous      : old med={bto_m:.1} worst={bto_w:.1} ms -> new med={btn_m:.1} worst={btn_w:.1} ms ({:.2}x)",
            so_m / sn_m, (so_m - sn_m) / 1e3,
            bo_m / bn_m, (bo_m - bn_m) / 1e3,
            wo_m / wn_m, (wo_m - wn_m) / 1e3,
            co_m / cn_m,
            bto_m / btn_m,
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// r7 threads (2): the chord and beat compute now runs on the analysis
    /// pool, not the global one. Its result must not depend on which pool or
    /// how many threads: the same bits on 1 thread, 3, the global pool and
    /// the analysis pool, for the resampler, tuning, CQT and the beat tracker
    /// (and the sections found from those beats).
    #[test]
    fn r7_chords_and_beats_are_bit_identical_on_any_pool() {
        // Chords: C, Am, F, G at 22050 Hz, plus a click every half second.
        let mut y = signal();
        for (i, v) in y.iter_mut().enumerate() {
            let k = i % (SR as usize / 2);
            if k < 300 {
                *v += 0.5 * (-(k as f32) / 60.0).exp() * if k % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        let at44: Vec<f32> = (0..44_100 * 3).map(|i| (i as f32 * 0.031).sin() * 0.3).collect();
        let run = || {
            let r = audio::resample(&at44, 44_100, SR);
            let tun = cqt::tuning(&y);
            let c = cqt::cqt(&y, tun);
            let b = crate::beats::track(&y, SR);
            let secs = b.as_ref().map(|b| crate::sections::find(&y, SR, &b.at));
            let bits: Vec<u32> = r.iter().map(|v| v.to_bits())
                .chain(c.iter().flat_map(|row| row.iter().map(|v| v.to_bits())))
                .chain(b.iter().flat_map(|b| std::iter::once(b.bpm.to_bits()).chain(b.at.iter().map(|v| v.to_bits()))))
                .collect();
            (tun.to_bits(), bits, secs.map(|s| s.iter().map(|s| (s.start.to_bits(), s.end.to_bits(), s.label)).collect::<Vec<_>>()))
        };
        let global = run();
        assert!(!global.1.is_empty());
        let on_pool = crate::on_analysis_pool(run);
        assert!(global == on_pool, "the analysis pool changed the result");
        for n in [1, 3] {
            let p = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            assert!(global == p.install(run), "{n} threads changed the result");
        }
    }
}

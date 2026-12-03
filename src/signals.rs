//! 1.6.3: test signals for headphones and speakers — which side is which,
//! whether the two are in phase, a sweep, pink noise — and a little
//! hearing-range sweep. They start quiet (`DEFAULT_DBFS`) and are never
//! louder than `MAX_DBFS`; they play like the whole-track box, never
//! through the bit-perfect path.
use crate::audition::Clip;

pub const RATE: u32 = 48_000;
pub const DEFAULT_DBFS: f32 = -30.0;
pub const MAX_DBFS: f32 = -12.0;
/// The hearing sweep: from, to (Hz) and how long it takes (s).
pub const HEARING: (f32, f32, f32) = (8_000.0, 20_000.0, 40.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    LeftRight,
    Polarity,
    Sweep,
    Pink,
    Hearing,
}

impl Signal {
    pub const ALL: [Signal; 5] = [Signal::LeftRight, Signal::Polarity, Signal::Sweep, Signal::Pink, Signal::Hearing];
    pub fn label(self) -> &'static str {
        match self {
            Signal::LeftRight => "Left, then right",
            Signal::Polarity => "In phase, then not",
            Signal::Sweep => "Sweep 20 Hz–20 kHz",
            Signal::Pink => "Pink noise",
            Signal::Hearing => "How high can you hear?",
        }
    }
    pub fn tip(self) -> &'static str {
        match self {
            Signal::LeftRight => "A tone in the left ear for two seconds, then in the right: if it starts on the right, the sides are swapped",
            Signal::Polarity => "Noise in both ears, in phase (centred, solid) for three seconds, then with one side inverted (diffuse, hollow, no centre): \
                if the first sounds hollow, one side is wired backwards",
            Signal::Sweep => "A tone gliding from 20 Hz to 20 kHz over 20 seconds: listen for rattles, dips and peaks",
            Signal::Pink => "Ten seconds of pink noise, equal energy per octave, for level matching and a quick tonal check",
            Signal::Hearing => "A tone gliding from 8 kHz up to 20 kHz; press \"Can't hear it\" when it fades for you. For fun, not a hearing test",
        }
    }

    /// The signal, its peak (sines) or RMS (noise) at `dbfs`, held to `MAX_DBFS`.
    pub fn make(self, dbfs: f32) -> Clip {
        let a = 10f32.powf(dbfs.min(MAX_DBFS) / 20.0);
        let sr = RATE as f32;
        let tau = std::f32::consts::TAU;
        let stereo = |l: Vec<f32>, r: Vec<f32>| Clip { rate: RATE, channels: 2, samples: l.into_iter().zip(r).flat_map(|(a, b)| [a, b]).collect() };
        let tone = |secs: f32, f: f32| -> Vec<f32> { (0..(sr * secs) as usize).map(|i| a * (tau * f * i as f32 / sr).sin()).collect() };
        let mut c = match self {
            Signal::LeftRight => {
                let t = tone(2.0, 440.0);
                let gap = vec![0.0; (sr * 0.5) as usize];
                let z = vec![0.0; t.len()];
                let l = [t.clone(), gap.clone(), z.clone()].concat();
                let r = [z, gap, t].concat();
                stereo(l, r)
            }
            Signal::Polarity => {
                let n = pink((sr * 3.0) as usize, a, 1);
                let gap = vec![0.0; (sr * 0.5) as usize];
                let l = [n.clone(), gap.clone(), n.clone()].concat();
                let r = [n.clone(), gap, n.iter().map(|x| -x).collect()].concat();
                stereo(l, r)
            }
            Signal::Sweep => {
                let s = sweep(20.0, 20_000.0, 20.0, a);
                stereo(s.clone(), s)
            }
            Signal::Pink => {
                let n = pink((sr * 10.0) as usize, a, 7);
                stereo(n.clone(), n)
            }
            Signal::Hearing => {
                let (f0, f1, secs) = HEARING;
                let s = sweep(f0, f1, secs, a);
                stereo(s.clone(), s)
            }
        };
        fade(&mut c);
        c
    }
}

/// The hearing sweep's frequency `t` seconds in.
pub fn hearing_at(t: f32) -> f32 {
    let (f0, f1, secs) = HEARING;
    f0 * (f1 / f0).powf((t / secs).clamp(0.0, 1.0))
}

/// An exponential sweep from `f0` to `f1` over `secs`, peak `a`.
fn sweep(f0: f32, f1: f32, secs: f32, a: f32) -> Vec<f32> {
    let sr = RATE as f64;
    let n = (sr * f64::from(secs)) as usize;
    let k = f64::from(f1 / f0).ln();
    let t_total = f64::from(secs);
    (0..n).map(|i| {
        let t = i as f64 / sr;
        // The phase of a frequency rising as f0·(f1/f0)^(t/T).
        let ph = std::f64::consts::TAU * f64::from(f0) * t_total / k * ((t / t_total * k).exp() - 1.0);
        a * ph.sin() as f32
    }).collect()
}

/// Pink noise (Paul Kellet's filter on white noise from a fixed seed), RMS `a`.
fn pink(n: usize, a: f32, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut white = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut b = [0f32; 7];
    let mut out: Vec<f32> = (0..n).map(|_| {
        let w = white();
        b[0] = 0.99886 * b[0] + w * 0.0555179;
        b[1] = 0.99332 * b[1] + w * 0.0750759;
        b[2] = 0.96900 * b[2] + w * 0.1538520;
        b[3] = 0.86650 * b[3] + w * 0.3104856;
        b[4] = 0.55000 * b[4] + w * 0.5329522;
        b[5] = -0.7616 * b[5] - w * 0.0168980;
        let y = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
        b[6] = w * 0.115926;
        y
    }).collect();
    let rms = (out.iter().map(|x| x * x).sum::<f32>() / n.max(1) as f32).sqrt();
    if rms > 0.0 {
        out.iter_mut().for_each(|x| *x *= a / rms);
    }
    out
}

/// 20 ms fades at both ends: no click.
fn fade(c: &mut Clip) {
    let frames = c.samples.len() / c.channels;
    let k = ((RATE as f32 * 0.02) as usize).min(frames / 2);
    for i in 0..k {
        let g = i as f32 / k as f32;
        for ch in 0..c.channels {
            c.samples[i * c.channels + ch] *= g;
            c.samples[(frames - 1 - i) * c.channels + ch] *= g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(c: &Clip) -> f32 {
        c.samples.iter().fold(0.0f32, |m, x| m.max(x.abs()))
    }

    #[test]
    fn no_signal_is_louder_than_the_cap_whatever_is_asked() {
        for s in Signal::ALL {
            let c = s.make(0.0);
            let cap = 10f32.powf(MAX_DBFS / 20.0);
            // Noise is set by its RMS: its peaks may stand a few times higher.
            let limit = if matches!(s, Signal::Pink | Signal::Polarity) { cap * 5.0 } else { cap * 1.001 };
            assert!(peak(&c) <= limit, "{s:?}: {}", peak(&c));
        }
    }

    #[test]
    fn left_comes_before_right_and_polarity_flips_only_the_second_half() {
        let c = Signal::LeftRight.make(DEFAULT_DBFS);
        let frames = c.samples.len() / 2;
        let half = |ch: usize, first: bool| {
            let r = if first { 0..frames / 2 } else { frames / 2..frames };
            r.map(|i| c.samples[i * 2 + ch].abs()).fold(0.0f32, f32::max)
        };
        assert!(half(0, true) > 0.01 && half(1, true) == 0.0);
        assert!(half(1, false) > 0.01 && half(0, false) == 0.0);
        let p = Signal::Polarity.make(DEFAULT_DBFS);
        let n = p.samples.len() / 2;
        let corr = |r: std::ops::Range<usize>| r.map(|i| p.samples[i * 2] * p.samples[i * 2 + 1]).sum::<f32>();
        assert!(corr(1000..n / 3) > 0.0, "in phase first");
        assert!(corr(2 * n / 3..n - 1000) < 0.0, "then inverted");
    }

    #[test]
    fn the_hearing_sweep_rises_from_8k_to_20k() {
        assert_eq!(hearing_at(0.0), 8_000.0);
        assert!((hearing_at(HEARING.2) - 20_000.0).abs() < 1.0);
        assert!(hearing_at(HEARING.2 / 2.0) > 12_000.0 && hearing_at(HEARING.2 / 2.0) < 13_000.0);
        assert!(hearing_at(1e9) <= 20_000.5, "held at the top");
    }

    #[test]
    fn pink_noise_holds_its_level_and_is_the_same_every_time() {
        let a = Signal::Pink.make(-30.0);
        let b = Signal::Pink.make(-30.0);
        assert_eq!(a.samples, b.samples, "a fixed seed");
        let mid = &a.samples[48_000..96_000 * 2];
        let rms = (mid.iter().map(|x| x * x).sum::<f32>() / mid.len() as f32).sqrt();
        assert!((20.0 * rms.log10() + 30.0).abs() < 1.0, "{}", 20.0 * rms.log10());
    }
}

/// 5×7 letters for spectral graffiti: each row is five bits, top row first,
/// the high bit the left column.
const FONT: &[(char, [u8; 7])] = &[
    ('A', [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]), ('B', [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]),
    ('C', [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]), ('D', [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E]),
    ('E', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]), ('F', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]),
    ('G', [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F]), ('H', [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('I', [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]), ('J', [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C]),
    ('K', [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]), ('L', [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]),
    ('M', [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]), ('N', [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11]),
    ('O', [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), ('P', [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]),
    ('Q', [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]), ('R', [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]),
    ('S', [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E]), ('T', [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('U', [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), ('V', [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('W', [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A]), ('X', [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]),
    ('Y', [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]), ('Z', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]),
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E]), ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('2', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]), ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]), ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]), ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]), ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    ('!', [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04]), ('?', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C]), ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('<', [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02]),
    (' ', [0x00; 7]),
];
/// Seconds per column, and the band the letters stand in (bottom, top Hz).
pub const GRAFFITI_COL: f32 = 0.1;
pub const GRAFFITI_BAND: (f32, f32) = (2_000.0, 8_000.0);
/// The most letters one message has.
pub const GRAFFITI_MAX: usize = 24;

/// The columns of `text` (uppercased; unknown letters left out), each a
/// 7-bit mask, bit 0 the top row.
pub fn graffiti_columns(text: &str) -> Vec<u8> {
    let mut cols = Vec::new();
    for ch in text.to_uppercase().chars().take(GRAFFITI_MAX) {
        let Some((_, rows)) = FONT.iter().find(|(c, _)| *c == ch) else { continue };
        for x in 0..5 {
            cols.push((0..7).fold(0u8, |m, y| m | (((rows[y] >> (4 - x)) & 1) << y)));
        }
        cols.push(0);
    }
    cols
}

/// The row's tone: seven rows spread evenly (on a log axis) from the top of
/// the band down.
pub fn graffiti_freq(row: usize) -> f32 {
    let (lo, hi) = GRAFFITI_BAND;
    hi * (lo / hi).powf(row as f32 / 6.0)
}

/// A sound whose spectrogram writes `text`: in each tenth of a second, a
/// tone for every lit pixel of that column, faded in and out.
pub fn graffiti(text: &str, dbfs: f32) -> Option<Clip> {
    let cols = graffiti_columns(text);
    if cols.iter().all(|c| *c == 0) {
        return None;
    }
    let sr = RATE as f32;
    let len = (sr * GRAFFITI_COL) as usize;
    let a = 10f32.powf(dbfs.min(MAX_DBFS) / 20.0);
    let tau = std::f32::consts::TAU;
    let mut mono = vec![0f32; len * (cols.len() + 2)];
    for (x, m) in cols.iter().enumerate() {
        let lit: Vec<usize> = (0..7).filter(|y| m & (1 << y) != 0).collect();
        if lit.is_empty() {
            continue;
        }
        let each = a / lit.len() as f32;
        for &y in &lit {
            let f = graffiti_freq(y);
            for i in 0..len {
                let n = (x + 1) * len + i;
                let env = (std::f32::consts::PI * i as f32 / len as f32).sin();
                mono[n] += each * env * (tau * f * n as f32 / sr).sin();
            }
        }
    }
    Some(Clip { rate: RATE, channels: 2, samples: mono.iter().flat_map(|&v| [v, v]).collect() })
}

#[cfg(test)]
mod graffiti_tests {
    use super::*;

    #[test]
    fn letters_become_columns_of_pixels() {
        let c = graffiti_columns("hi");
        assert_eq!(c.len(), 12, "five columns and a gap per letter");
        assert_eq!(c[0], 0x7F, "H's left side: every row");
        assert_eq!(c[2], 0b000_1000, "H's bar in the middle row");
        assert_eq!(c[5], 0, "the gap");
        assert!(graffiti_columns("§§").is_empty());
        assert!(graffiti(" ", -30.0).is_none());
    }

    #[test]
    fn a_lit_pixel_sounds_its_row_and_a_dark_one_does_not() {
        let c = graffiti("I", -30.0).unwrap();
        let len = (RATE as f32 * GRAFFITI_COL) as usize;
        // Column 2 of I is lit top to bottom; column 0 not at all.
        let at = |col: usize, f: f32| {
            let (mut s, mut k) = (0f32, 0f32);
            for i in 0..len {
                let n = (col + 1) * len + i;
                let p = std::f32::consts::TAU * f * n as f32 / RATE as f32;
                s += c.samples[n * 2] * p.sin();
                k += c.samples[n * 2] * p.cos();
            }
            (s * s + k * k).sqrt()
        };
        let mid = graffiti_freq(3);
        assert!(at(2, mid) > 10.0 * at(0, mid).max(1e-6), "{} vs {}", at(2, mid), at(0, mid));
    }
}

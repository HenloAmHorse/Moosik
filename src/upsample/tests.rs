use super::certify::{fft, twiddles, MU};
use super::*;

// ── double-double: the certificate's own type; the reference below is
// summed differently (all terms to 60, no early stop), up to π.
use super::certify::Dd;
impl Dd {
    fn f(x: f64) -> Dd {
        Dd(x, 0.0)
    }
}

/// A tiny xorshift, so the tests are the same every run.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }).collect()
}

fn f32ish(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v as f32)).collect()
}

#[test]
fn twiddles_are_within_mu_of_the_truth() {
    // 2π in double-double, and sin/cos by Taylor series in double-double.
    let two_pi = Dd(6.283185307179586, 2.4492935982947064e-16);
    for m in [1usize << 10, 1 << 16, 1 << 20] {
        let w = twiddles(m);
        for (k, &(c, s)) in w.iter().enumerate() {
            let th = two_pi.mul(Dd::f(k as f64 / m as f64));
            // Reduce: θ ∈ [0, π): Taylor converges fine up to π with enough terms.
            let (mut sn, mut cs) = (Dd::f(0.0), Dd::f(0.0));
            let mut term = Dd::f(1.0);
            for i in 0..60 {
                if i % 2 == 0 {
                    let sign = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    cs = cs.add(term.mul(Dd::f(sign)));
                } else {
                    let sign = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    sn = sn.add(term.mul(Dd::f(sign)));
                }
                term = term.mul(th).mul(Dd::f(1.0 / (i + 1) as f64));
            }
            let dc = (c - cs.0) - cs.1;
            let ds = (s + sn.0) + sn.1; // twiddle is (cos, −sin)
            assert!((dc * dc + ds * ds).sqrt() <= MU, "m={m} k={k}: {dc:e} {ds:e}");
        }
    }
}

#[test]
fn the_fft_is_the_dft() {
    let m = 64;
    let x = noise(m, 7);
    let (mut re, mut im) = (x.clone(), vec![0.0; m]);
    fft(&mut re, &mut im, &twiddles(m));
    for j in 0..m {
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for (k, &v) in x.iter().enumerate() {
            let th = -2.0 * std::f64::consts::PI * (j * k % m) as f64 / m as f64;
            a += v * th.cos();
            b += v * th.sin();
        }
        assert!((re[j] - a).abs() < 1e-12 && (im[j] - b).abs() < 1e-12, "bin {j}");
    }
}

fn filter(from: u32, to: u32, keep: Keep) -> Filter {
    let f = Filter::new(Rates::new(from, to).unwrap(), keep).expect("certified");
    println!("{from}→{to} {keep:?}: {} taps, FFT 2^{}, passband ±{:.2e}, stopband {:.1} dB, D3 {:.2e}, E {:?}",
        f.taps.len(), f.cert.fft.trailing_zeros(), f.cert.pass, f.cert.stop_db(), f.cert.d3, f.cert.e);
    f
}

#[test]
fn doubling_is_certified_in_both_modes() {
    for keep in [Keep::Stopband, Keep::Originals] {
        let f = filter(44_100, 88_200, keep);
        assert!(f.cert.ok && f.cert.pass <= PASS_DEV && f.cert.stop <= stop_gain());
        // T3a: the same bits mirrored.
        let n = f.taps.len();
        assert!((0..n).all(|k| f.taps[k].to_bits() == f.taps[n - 1 - k].to_bits()), "{keep:?} not symmetric");
    }
}

#[test]
fn a_filter_that_misses_is_not_certified() {
    // Too short for 150 dB: the certificate must say so.
    let r = Rates::new(44_100, 88_200).unwrap();
    let (wp, ws) = r.band_edges(Keep::Stopband);
    let h = design::kaiser_sinc(&r, Keep::Stopband, 201, design::kaiser_beta(156.0));
    let c = certify::certify(&h, r.l, wp, ws, PASS_DEV, stop_gain());
    assert!(!c.ok, "{c:?}");
}

#[test]
fn the_originals_come_out_bit_for_bit() {
    let f = filter(44_100, 88_200, Keep::Originals);
    let mut x = f32ish(&noise(4000, 3));
    x[10] = -0.0;
    x[11] = f64::from(f32::MIN_POSITIVE) / 8.0;
    x[12] = 1.0;
    x[13] = -1.0;
    let y = f.render(&x);
    for (n, &v) in x.iter().enumerate() {
        assert_eq!(y[2 * n].to_bits(), v.to_bits(), "input {n}");
    }
}

#[test]
fn every_output_is_within_the_rounding_bound() {
    // T5: |ŷ − y| ≤ γ_n Σ|h||x| against a double-double reference.
    let f = filter(44_100, 88_200, Keep::Stopband);
    let x = f32ish(&noise(3000, 11));
    let y = f.render(&x);
    let u = f64::EPSILON / 2.0;
    let get = |i: i64| if i >= 0 && (i as usize) < x.len() { x[i as usize] } else { 0.0 };
    let mut worst = 0.0f64;
    for (m, &v) in y.iter().enumerate() {
        let (q, p) = f.locate(m as u64);
        let taps = &f.phases[p];
        let (mut exact, mut mass) = (Dd::f(0.0), 0.0f64);
        for &(j, h) in taps {
            let xv = get(q - i64::from(j));
            let a = h * xv;
            let b = h.mul_add(xv, -a);
            exact = exact.add(Dd(a, b));
            mass += (h * xv).abs();
        }
        let n = taps.len() as f64;
        let bound = n * u / (1.0 - n * u) * mass * (1.0 + 1e-9);
        let err = ((v - exact.0) - exact.1).abs();
        assert!(err <= bound, "output {m}: {err:e} > {bound:e}");
        worst = worst.max(if bound > 0.0 { err / bound } else { 0.0 });
    }
    println!("worst error / bound = {worst:.3}");
}

#[test]
fn a_stream_cut_anywhere_or_started_after_a_seek_is_the_whole_file() {
    for keep in [Keep::Stopband, Keep::Originals] {
        let f = filter(48_000, 96_000, keep);
        let x = f32ish(&noise(20_000, 5));
        let whole = f.render(&x);
        // Blocks of awkward sizes.
        let mut s = Stream::new(&f, 0);
        let mut out = Vec::new();
        let mut i = 0;
        for (k, b) in [1usize, 7, 333, 4096, 2, 999, 5000].iter().cycle().enumerate() {
            if i >= x.len() || k > 1000 {
                break;
            }
            let e = (i + b).min(x.len());
            s.push(&x[i..e], &mut out);
            i = e;
        }
        s.finish(x.len() as u64, &mut out);
        assert_eq!(out.len(), whole.len());
        assert!(out.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()), "{keep:?} stream differs");
        // A seek: start at output 12345, fed from the input it needs.
        let first = 12_345u64;
        let from = Stream::<&Filter>::first_input(&f, first) as usize;
        let mut s = Stream::new(&f, first);
        let mut out = Vec::new();
        for c in x[from..].chunks(777) {
            s.push(c, &mut out);
        }
        s.finish(x.len() as u64, &mut out);
        assert!(out.iter().zip(&whole[first as usize..]).all(|(a, b)| a.to_bits() == b.to_bits()), "{keep:?} seek differs");
        assert_eq!(out.len(), whole.len() - first as usize);
    }
}

#[test]
fn a_sine_comes_out_a_sine() {
    let f = filter(44_100, 88_200, Keep::Stopband);
    let hz = 1000.0;
    let x: Vec<f64> = (0..44_100).map(|n| (2.0 * std::f64::consts::PI * hz * n as f64 / 44_100.0).sin() * 0.5).collect();
    let y = f.render(&x);
    let worst = (5000..y.len() - 5000).map(|m| (y[m] - (2.0 * std::f64::consts::PI * hz * m as f64 / 88_200.0).sin() * 0.5).abs()).fold(0.0, f64::max);
    assert!(worst < 0.5 * 2.0 * PASS_DEV, "{worst:e}");
}

/// For the independent oracle (scratchpad up_oracle.py, mpmath): each
/// filter's taps, certificate, an input and its outputs, as raw f64 LE.
#[test]
#[ignore = "writes files; set MOOSIK_UP_DUMP"]
fn dump_for_the_oracle() {
    let Ok(dir) = std::env::var("MOOSIK_UP_DUMP") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let raw = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for (from, to, keep) in [(44_100, 88_200, Keep::Stopband), (44_100, 88_200, Keep::Originals), (48_000, 192_000, Keep::Stopband), (44_100, 48_000, Keep::Stopband)] {
        let f = filter(from, to, keep);
        let name = format!("{from}_{to}_{keep:?}");
        let x = f32ish(&noise(2000, 17));
        let y = f.render(&x);
        let (wp, ws) = f.rates.band_edges(keep);
        std::fs::write(dir.join(format!("{name}.taps")), raw(&f.taps)).unwrap();
        std::fs::write(dir.join(format!("{name}.x")), raw(&x)).unwrap();
        std::fs::write(dir.join(format!("{name}.y")), raw(&y)).unwrap();
        std::fs::write(dir.join(format!("{name}.json")), format!(
            "{{\"from\":{from},\"to\":{to},\"l\":{},\"m\":{},\"keep\":\"{keep:?}\",\"wp\":{wp:e},\"ws\":{ws:e},\"pass\":{:e},\"stop\":{:e},\"fft\":{}}}",
            f.rates.l, f.rates.m, f.cert.pass, f.cert.stop, f.cert.fft)).unwrap();
    }
}

#[test]
#[ignore = "large filters; run by name in release"]
fn every_supported_rate_is_certified() {
    for (from, to) in [(44_100, 176_400), (48_000, 192_000), (44_100, 352_800), (44_100, 48_000), (44_100, 96_000), (48_000, 88_200)] {
        for keep in [Keep::Stopband, Keep::Originals] {
            let t = std::time::Instant::now();
            let f = filter(from, to, keep);
            println!("  in {:?}", t.elapsed());
            assert!(f.cert.ok);
        }
    }
}


#[test]
fn the_winding_counts_zeros_outside() {
    use super::certify::winding;
    // 1 − 0.5/z: its zero at 0.5, inside: minimum phase.
    assert_eq!(winding(&[1.0, -0.5], MIN_PHASE_S), Some(0));
    // 1 − 2/z: its zero at 2, outside.
    assert_eq!(winding(&[1.0, -2.0], MIN_PHASE_S), Some(-1));
    // (1 − 0.5/z)(1 − 3/z)(1 + 4/z): two outside.
    let h = [1.0, -0.5 - 3.0 + 4.0, 1.5 - 2.0 - 12.0, 6.0];
    assert_eq!(winding(&h, MIN_PHASE_S), Some(-2));
}

#[test]
fn a_linear_phase_filter_is_not_minimum_phase() {
    let f = filter(44_100, 88_200, Keep::Stopband);
    let w = super::certify::winding(&f.taps, MIN_PHASE_S);
    assert!(w != Some(0), "{w:?}");
}

#[test]
fn minimum_phase_is_certified_and_rings_only_after() {
    for (from, to) in [(44_100, 88_200), (48_000, 192_000)] {
        let f = Filter::minimum_phase(Rates::new(from, to).unwrap(), Keep::Stopband).expect("certified");
        println!("{from}→{to} minimum phase: {} taps, delay {}, FFT 2^{}, passband ±{:.2e}, stopband {:.1} dB",
            f.taps.len(), f.centre, f.cert.fft.trailing_zeros(), f.cert.pass, f.cert.stop_db());
        assert!(f.cert.ok && f.phase == Phase::Minimum);
        assert_eq!(super::certify::winding(&f.taps, MIN_PHASE_S), Some(0));
        // Its energy comes at the start: before the peak, almost none.
        let peak = f.taps.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap().0;
        let e: f64 = f.taps.iter().map(|x| x * x).sum();
        let before: f64 = f.taps[..peak].iter().map(|x| x * x).sum();
        println!("  peak at tap {peak}, energy before it {:.2e}", before / e);
        assert!(peak < f.taps.len() / 8);
        // And it runs like any other: a stream is the whole file.
        let x = f32ish(&noise(5000, 9));
        let whole = f.render(&x);
        let mut s = Stream::new(&f, 0);
        let mut out = Vec::new();
        for c in x.chunks(313) {
            s.push(c, &mut out);
        }
        s.finish(x.len() as u64, &mut out);
        assert!(out.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
#[test]
fn apodizing_is_certified_from_where_the_source_filter_may_start() {
    for (from, to) in [(44_100, 88_200), (48_000, 96_000)] {
        let r = Rates::new(from, to).unwrap();
        let (wp, ws) = r.band_edges(Keep::Apodizing);
        let hz = |w: f64| w * f64::from(from) * f64::from(r.l) / (2.0 * std::f64::consts::PI);
        assert!((hz(ws) - 0.4535 * f64::from(from)).abs() < 1e-6);
        assert!(hz(wp) <= 20_000.0 + 1e-6);
        let f = Filter::build(r, Keep::Apodizing, Phase::Linear, None, &NEVER).expect("certified");
        assert!(f.cert.ok && f.cert.pass <= PASS_DEV && f.cert.stop <= stop_gain());
        println!("{from}→{to} apodizing: {} taps, stopband {:.1} dB from {:.0} Hz", f.taps.len(), f.cert.stop_db(), hz(ws));
        assert!(Filter::build(r, Keep::Apodizing, Phase::Minimum, None, &NEVER).is_none(), "not offered: not proven");
    }
    assert!(Filter::build(Rates::new(44_100, 88_200).unwrap(), Keep::Originals, Phase::Minimum, None, &NEVER).is_none());
}

/// Minimum phase where its certificate never passes (44.1 → 48 kHz: the
/// proven passband bound stays at ±6.9·10⁻⁴ at every length) is refused at once,
/// without spending a build on it; playback takes the linear phase there.
#[test]
fn minimum_phase_is_refused_at_once_where_it_is_not_proven() {
    let r = Rates::new(44_100, 48_000).unwrap();
    assert!(!r.min_phase_proven() && Rates::new(44_100, 88_200).unwrap().min_phase_proven());
    let t = std::time::Instant::now();
    assert!(Filter::build(r, Keep::Stopband, Phase::Minimum, None, &NEVER).is_none());
    assert!(t.elapsed() < std::time::Duration::from_millis(100), "no build was tried");
}

#[test]
fn a_cache_line_is_only_a_hint_and_never_vouches() {
    let dir = std::env::temp_dir().join(format!("moosik-upcache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let r = Rates::new(48_000, 96_000).unwrap();
    let fresh = Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &NEVER).unwrap();
    let file = dir.join("upsample-certificates.txt");
    let line = std::fs::read_to_string(&file).unwrap();
    assert_eq!(line.lines().count(), 1);
    let same = |f: &Filter| f.taps.iter().map(|t| t.to_bits()).eq(fresh.taps.iter().map(|t| t.to_bits())) && f.cert == fresh.cert && f.centre == fresh.centre;
    assert!(same(&Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &NEVER).unwrap()));
    // Forged lengths (the reviews' 1 and 3 taps, an even one, a huge one,
    // garbage): none is taken on trust; each gives the certified filter.
    let key = line.rsplit_once(' ').unwrap().0;
    for bad in ["1", "3", "250", "18446744073709551615", "-1", "x", "1e3"] {
        std::fs::write(&file, format!("{key} {bad}\n")).unwrap();
        let f = Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &NEVER).unwrap();
        assert!(same(&f), "hint {bad}");
        assert!(f.cert.ok && f.cert.pass <= PASS_DEV && f.cert.stop <= stop_gain());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), line, "rewritten after {bad}");
    }
    // A longer length that also certifies is a certified filter too.
    std::fs::write(&file, format!("{key} {}\n", fresh.taps.len() + 40)).unwrap();
    let longer = Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &NEVER).unwrap();
    assert!(longer.cert.ok && longer.taps.len() == fresh.taps.len() + 40);
    // Lines for combinations not offered change nothing: still not offered.
    std::fs::write(&file, "uplen2 48000 2 1 Apodizing Minimum 51\nuplen2 48000 2 1 Originals Minimum 0\n").unwrap();
    assert!(Filter::build(r, Keep::Apodizing, Phase::Minimum, Some(&dir), &NEVER).is_none());
    assert!(Filter::build(r, Keep::Originals, Phase::Minimum, Some(&dir), &NEVER).is_none());
    // Another filter's line is kept beside it.
    std::fs::write(&file, &line).unwrap();
    Filter::build(r, Keep::Originals, Phase::Linear, Some(&dir), &NEVER).unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap().lines().count(), 2);
    // No temporary file is left behind.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_cancelled_build_stops() {
    let cancel = std::sync::atomic::AtomicBool::new(true);
    assert!(Filter::build(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband, Phase::Linear, None, &cancel).is_none());
}

/// Codex, Gemini r2: a cancel set before is answered even when the cache
/// holds a length to try, and inside the certificate too.
#[test]
fn a_cancelled_build_stops_even_with_a_cache_hint() {
    let dir = std::env::temp_dir().join(format!("moosik-upcache-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let r = Rates::new(48_000, 96_000).unwrap();
    assert!(Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &NEVER).is_some());
    let cancel = std::sync::atomic::AtomicBool::new(true);
    assert!(Filter::build(r, Keep::Stopband, Phase::Linear, Some(&dir), &cancel).is_none());
    let f = Filter::new(r, Keep::Stopband).unwrap();
    let (wp, ws) = r.band_edges(Keep::Stopband);
    assert!(!certify::certify_until(&f.taps, r.l, wp, ws, PASS_DEV, stop_gain(), &cancel).ok);
    assert_eq!(certify::winding_until(&[1.0, 0.5], 0.99, &cancel), None);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemini, Codex r2: values whose products fall below the normal range,
/// where rounding is no longer relative, are never proven: weights that
/// underflow, a modulus from squares that vanish, roots on the circle.
#[test]
fn underflow_never_proves_anything() {
    // Gemini r3: |G| overflowing to ∞ proves nothing either.
    assert_eq!(super::certify::winding(&[0.94e154, 0.93e154], 1.0), None);
    // P(z) = 1e-20·z¹⁰⁷⁵ − 1e308: every root outside radius 2.
    let mut h = vec![0.0f64; 1076];
    h[0] = 1e-20;
    h[1075] = -1e308;
    assert_eq!(certify::winding(&h, 0.5), None);
    // |H|/L = 1e-165 everywhere: not under 1e-170.
    let c = certify::certify(&[1e-165], 1, 1.0, 1.5, 2.0, 1e-170);
    assert!(!c.ok && c.stop >= 1e-165, "{c:?}");
    // Both roots exactly on |z| = 1/s (Codex): no proof either way.
    let s = MIN_PHASE_S;
    let h2 = f64::from_bits((1023 - 528) << 52);
    assert_eq!(certify::winding(&[h2 * s * s, -6.590_073_951_022_47e-160, h2], s), None);
    // The bounds of real filters are untouched by it.
    assert!(certify::TINY < 1e-150);
}

#[test]
fn only_supported_rates_are_taken() {
    assert_eq!(Rates::new(0, 0), None);
    assert_eq!(Rates::new(44_099, 48_000), None);
    assert_eq!(Rates::new(44_101, 352_800), None);
    assert_eq!(Rates::new(48_000, 44_100), None);
    assert_eq!(Rates::new(44_100, 768_000), None);
    assert_eq!(Rates::new(u32::MAX, 48_000), None);
    // Every supported pair's filter length is bounded, so is its memory.
    let mut supported = Vec::new();
    for from in FROM_RATES {
        for to in TO_RATES {
            if let Some(r) = Rates::new(from, to) {
                supported.push((from, to));
                for keep in [Keep::Stopband, Keep::Originals, Keep::Apodizing].into_iter().filter(|&k| r.fits(k)) {
                    let (start, most) = Filter::linear_lengths(r, keep);
                    assert!(start <= most && most <= certify::MAX_TAPS, "{from}->{to} {keep:?}: {start}..{most}");
                }
            }
        }
    }
    println!("supported: {supported:?}");
    // The everyday ones are all there.
    for p in [(44_100, 88_200), (44_100, 48_000), (44_100, 96_000), (48_000, 96_000), (48_000, 192_000), (96_000, 192_000)] {
        assert!(supported.contains(&p), "{p:?}");
    }
}

/// Gemini r1 §3.1 and Codex r1: anything not finite fails, never passes.
#[test]
fn nan_or_infinite_taps_are_never_certified_or_proven() {
    let r = Rates::new(44_100, 88_200).unwrap();
    let (wp, ws) = r.band_edges(Keep::Stopband);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let c = certify::certify(&[1.0, bad, 1.0], r.l, wp, ws, PASS_DEV, stop_gain());
        assert!(!c.ok, "{c:?}");
        assert_eq!(certify::winding(&[1.0, bad], MIN_PHASE_S), None);
        let c = certify::certify_at(&[0.5, 0.5, 0.5], bad, r.l, wp, ws, PASS_DEV, stop_gain(), &super::NEVER);
        assert!(!c.ok);
    }
    assert!(!certify::certify(&[], r.l, wp, ws, PASS_DEV, stop_gain()).ok);
    assert!(!certify::certify(&[1.0], r.l, ws, wp, PASS_DEV, stop_gain()).ok, "bands out of order");
    assert!(!certify::certify(&[1.0], r.l, wp, 4.0, PASS_DEV, stop_gain()).ok, "past π");
}

/// Codex r1: a single tap of 1 passes nothing like 150 dB, and says so.
#[test]
fn a_one_tap_filter_is_not_certified() {
    let r = Rates::new(44_100, 88_200).unwrap();
    let (wp, ws) = r.band_edges(Keep::Originals);
    let c = certify::certify(&[1.0], r.l, wp, ws, PASS_DEV, stop_gain());
    assert!(!c.ok && c.stop >= 0.49, "{c:?}");
}

/// The winding counts exactly with no arctangent; a hand-made case per
/// quadrant pair.
#[test]
fn the_winding_of_a_circle_is_one_turn_per_zero() {
    use super::certify::winding;
    // z^k shapes: 1 − c z^{−k} with |c| > 1 has k zeros outside.
    for k in 1..6 {
        let mut h = vec![0.0; k + 1];
        h[0] = 1.0;
        h[k] = -3.0;
        assert_eq!(winding(&h, MIN_PHASE_S), Some(-(k as i64)), "k={k}");
        h[k] = 0.3;
        assert_eq!(winding(&h, MIN_PHASE_S), Some(0), "k={k} inside");
    }
}


/// The slice-reading stream gives the very bits of the one it replaced
/// (`reference::Stream`, a VecDeque read through `get`), whatever the
/// signal, rates, phase, block sizes or seek.
#[test]
fn the_slice_stream_is_bit_identical_to_the_old_one() {
    let cases: Vec<(&str, Filter)> = vec![
        ("44.1→88.2 stopband", Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap()),
        ("44.1→88.2 originals", Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Originals).unwrap()),
        ("44.1→48 stopband", Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap()),
        ("44.1→88.2 minimum phase", Filter::minimum_phase(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap()),
    ];
    let mut signals: Vec<Vec<f64>> = (0..3u64).map(|k| f32ish(&noise(1500 + 317 * k as usize, 0x9e37_79b9_7f4a_7c15 ^ (k + 1)))).collect();
    // Raw f64 noise too, and the awkward values: signed zeros, a
    // subnormal, ±1, a run of silence.
    signals.push(noise(1700, 77));
    let mut odd = f32ish(&noise(1600, 31));
    odd[0] = -0.0;
    odd[5] = f64::from(f32::MIN_POSITIVE) / 8.0;
    odd[6] = 1.0;
    odd[7] = -1.0;
    odd[100..400].iter_mut().for_each(|v| *v = 0.0);
    odd[400..450].iter_mut().for_each(|v| *v = -0.0);
    signals.push(odd);
    let same = |what: &str, a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        for (m, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}: output {m}");
        }
    };
    for (name, f) in &cases {
        for (k, x) in signals.iter().enumerate() {
            // One sample at a time (as playback feeds it), awkward blocks,
            // and the whole signal in one push.
            let plans: [&[usize]; 3] = [&[1], &[1, 7, 333, 2, 999, 64], &[x.len()]];
            for (pi, plan) in plans.iter().enumerate() {
                for first in [0u64, 777] {
                    let from = Stream::<&Filter>::first_input(f, first) as usize;
                    assert_eq!(from as i64, reference::Stream::<&Filter>::first_input(f, first));
                    let (mut new, mut old) = (Stream::new(f, first), reference::Stream::new(f, first));
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    let mut i = from;
                    for &n in plan.iter().cycle() {
                        if i >= x.len() {
                            break;
                        }
                        let e = (i + n).min(x.len());
                        new.push(&x[i..e], &mut a);
                        old.push(&x[i..e], &mut b);
                        i = e;
                    }
                    new.finish(x.len() as u64, &mut a);
                    old.finish(x.len() as u64, &mut b);
                    same(&format!("{name}, signal {k}, plan {pi}, first {first}"), &a, &b);
                    assert!(!a.is_empty());
                }
            }
        }
    }
}

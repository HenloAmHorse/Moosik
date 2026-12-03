//! Room correction (1.6.2): an impulse response from REW or any other tool,
//! convolved with what plays. Uniformly partitioned overlap-save, blocks of
//! `BLOCK` samples, so it adds `BLOCK` samples of latency; the response may be
//! up to `MAX_TAPS` long and is resampled to the stream's rate when they differ.

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::path::Path;
use std::sync::Arc;

pub const BLOCK: usize = 1024;
pub const MAX_TAPS: usize = 1 << 17;

/// A loaded impulse response: one per channel (one for both), at its own rate.
#[derive(Debug, PartialEq)]
pub struct Fir {
    pub name: String,
    pub rate: u32,
    pub taps: Vec<Vec<f32>>,
}

/// Read an impulse response from a WAV (or any file Moosik decodes).
pub fn load(path: &Path) -> Result<Fir, String> {
    let (cancel, progress) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicU32::new(0));
    let (mut rate, mut ch, mut data) = (0u32, 0usize, Vec::<f32>::new());
    crate::measure::each_block(path, &cancel, &progress, |r, c, s| {
        rate = r;
        ch = c;
        if data.len() < MAX_TAPS * c + c {
            data.extend_from_slice(s);
        }
    })?;
    if ch == 0 || data.is_empty() {
        return Err("no audio in it".into());
    }
    if ch > 2 {
        return Err(format!("{ch} channels; a room correction has one or two"));
    }
    let frames = data.len() / ch;
    if frames > MAX_TAPS {
        return Err(format!("{:.1} s long; at most {:.1} s", frames as f32 / rate as f32, MAX_TAPS as f32 / rate as f32));
    }
    let taps = (0..ch).map(|c| data.iter().skip(c).step_by(ch).copied().collect()).collect();
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Room correction").to_string();
    Ok(Fir { name, rate, taps })
}

/// One channel's convolution state.
struct Lane {
    /// The response's partitions, in the frequency domain.
    parts: Vec<Vec<Complex<f32>>>,
    /// The spectra of the last inputs, newest first (a ring).
    history: Vec<Vec<Complex<f32>>>,
    head: usize,
    /// The last two input blocks (the overlap-save window).
    window: Vec<f32>,
    input: Vec<f32>,
    output: Vec<f32>,
}

/// The convolver for one stream: per channel, input gathered a block at a
/// time and output a block behind.
pub struct Convolver {
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    lanes: Vec<Lane>,
    pos: usize,
    scratch: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "avx2")]
unsafe fn accumulate_partitions_avx2(
    acc: &mut [Complex<f32>],
    parts: &[Vec<Complex<f32>>],
    history: &[Vec<Complex<f32>>],
    head: usize,
) {
    use std::arch::x86_64::*;
    let len = acc.len();
    let n = history.len();
    if parts.is_empty() {
        acc.fill(Complex::new(0.0, 0.0));
        return;
    }
    let acc_ptr = acc.as_mut_ptr() as *mut f32;
    let zero = _mm256_setzero_ps();
    unsafe {
        for (k, part) in parts.iter().enumerate() {
            let h_idx = if head + k >= n { (head + k) % n } else { head + k };
            let h = &history[h_idx];
            let h_ptr = h.as_ptr() as *const f32;
            let p_ptr = part.as_ptr() as *const f32;
            let mut i = 0usize;
            if k == 0 {
                while i + 8 <= len {
                    let off0 = i * 2;
                    let off1 = off0 + 8;

                    let x0 = _mm256_loadu_ps(h_ptr.add(off0));
                    let p0 = _mm256_loadu_ps(p_ptr.add(off0));
                    let prod0 = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x0), p0),
                        _mm256_mul_ps(_mm256_movehdup_ps(x0), _mm256_permute_ps::<0xB1>(p0)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off0), _mm256_add_ps(zero, prod0));

                    let x1 = _mm256_loadu_ps(h_ptr.add(off1));
                    let p1 = _mm256_loadu_ps(p_ptr.add(off1));
                    let prod1 = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x1), p1),
                        _mm256_mul_ps(_mm256_movehdup_ps(x1), _mm256_permute_ps::<0xB1>(p1)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off1), _mm256_add_ps(zero, prod1));

                    i += 8;
                }
                while i + 4 <= len {
                    let off = i * 2;
                    let x = _mm256_loadu_ps(h_ptr.add(off));
                    let p = _mm256_loadu_ps(p_ptr.add(off));
                    let prod = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x), p),
                        _mm256_mul_ps(_mm256_movehdup_ps(x), _mm256_permute_ps::<0xB1>(p)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off), _mm256_add_ps(zero, prod));
                    i += 4;
                }
                for ((a, x), p) in acc[i..].iter_mut().zip(&h[i..]).zip(&part[i..]) {
                    *a = Complex::new(0.0, 0.0) + x * p;
                }
            } else {
                while i + 8 <= len {
                    let off0 = i * 2;
                    let off1 = off0 + 8;

                    let a0 = _mm256_loadu_ps(acc_ptr.add(off0));
                    let x0 = _mm256_loadu_ps(h_ptr.add(off0));
                    let p0 = _mm256_loadu_ps(p_ptr.add(off0));
                    let prod0 = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x0), p0),
                        _mm256_mul_ps(_mm256_movehdup_ps(x0), _mm256_permute_ps::<0xB1>(p0)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off0), _mm256_add_ps(a0, prod0));

                    let a1 = _mm256_loadu_ps(acc_ptr.add(off1));
                    let x1 = _mm256_loadu_ps(h_ptr.add(off1));
                    let p1 = _mm256_loadu_ps(p_ptr.add(off1));
                    let prod1 = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x1), p1),
                        _mm256_mul_ps(_mm256_movehdup_ps(x1), _mm256_permute_ps::<0xB1>(p1)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off1), _mm256_add_ps(a1, prod1));

                    i += 8;
                }
                while i + 4 <= len {
                    let off = i * 2;
                    let a = _mm256_loadu_ps(acc_ptr.add(off));
                    let x = _mm256_loadu_ps(h_ptr.add(off));
                    let p = _mm256_loadu_ps(p_ptr.add(off));
                    let prod = _mm256_addsub_ps(
                        _mm256_mul_ps(_mm256_moveldup_ps(x), p),
                        _mm256_mul_ps(_mm256_movehdup_ps(x), _mm256_permute_ps::<0xB1>(p)),
                    );
                    _mm256_storeu_ps(acc_ptr.add(off), _mm256_add_ps(a, prod));
                    i += 4;
                }
                for ((a, x), p) in acc[i..].iter_mut().zip(&h[i..]).zip(&part[i..]) {
                    *a += x * p;
                }
            }
        }
    }
}

// Tests run the scalar accumulation on an AVX2 machine with this.
#[cfg(test)]
thread_local! {
    static SCALAR_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn scalar_only() -> bool {
    SCALAR_ONLY.with(|s| s.get())
}

#[cfg(not(test))]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn scalar_only() -> bool {
    false
}

impl Convolver {
    /// For `channels` channels at `rate` Hz. A one-channel response serves
    /// every channel; a two-channel one serves left and right.
    pub fn new(fir: &Fir, rate: u32, channels: usize) -> Convolver {
        let mut planner = FftPlanner::<f32>::new();
        let (fft, ifft) = (planner.plan_fft_forward(2 * BLOCK), planner.plan_fft_inverse(2 * BLOCK));
        let scratch_len = fft.get_inplace_scratch_len().max(ifft.get_inplace_scratch_len());
        let mut fft_scratch = vec![Complex::new(0.0, 0.0); scratch_len];
        let lanes = (0..channels)
            .map(|c| {
                let taps = &fir.taps[c.min(fir.taps.len() - 1)];
                let taps = if fir.rate == rate { taps.clone() } else { crate::chords::resample(taps, fir.rate, rate) };
                let parts = taps
                    .chunks(BLOCK)
                    .map(|chunk| {
                        let mut buf: Vec<Complex<f32>> = chunk.iter().map(|&t| Complex::new(t, 0.0)).collect();
                        buf.resize(2 * BLOCK, Complex::new(0.0, 0.0));
                        fft.process_with_scratch(&mut buf, &mut fft_scratch);
                        buf
                    })
                    .collect::<Vec<_>>();
                let n = parts.len().max(1);
                Lane {
                    parts,
                    history: vec![vec![Complex::new(0.0, 0.0); 2 * BLOCK]; n],
                    head: 0,
                    window: vec![0.0; 2 * BLOCK],
                    input: vec![0.0; BLOCK],
                    output: vec![0.0; BLOCK],
                }
            })
            .collect();
        Convolver {
            fft,
            ifft,
            lanes,
            pos: 0,
            scratch: vec![Complex::new(0.0, 0.0); 2 * BLOCK],
            fft_scratch,
        }
    }

    /// One sample of channel `c`; the frame's last channel moves time on.
    /// What comes out is `BLOCK` samples behind what went in.
    pub fn process(&mut self, c: usize, x: f32) -> f32 {
        let lane = &mut self.lanes[c];
        lane.input[self.pos] = x;
        let y = lane.output[self.pos];
        if c + 1 == self.lanes.len() {
            self.pos += 1;
            if self.pos == BLOCK {
                self.pos = 0;
                for lane in &mut self.lanes {
                    Self::block(&*self.fft, &*self.ifft, lane, &mut self.scratch, &mut self.fft_scratch);
                }
            }
        }
        y
    }

    fn block(
        fft: &dyn Fft<f32>,
        ifft: &dyn Fft<f32>,
        lane: &mut Lane,
        acc: &mut [Complex<f32>],
        fft_scratch: &mut [Complex<f32>],
    ) {
        lane.window.copy_within(BLOCK.., 0);
        lane.window[BLOCK..].copy_from_slice(&lane.input);
        let n = lane.history.len();
        lane.head = (lane.head + n - 1) % n;
        let spec = &mut lane.history[lane.head];
        for (s, &w) in spec.iter_mut().zip(&lane.window) {
            *s = Complex::new(w, 0.0);
        }
        fft.process_with_scratch(spec, fft_scratch);
        #[cfg(target_arch = "x86_64")]
        let used_avx2 = if std::is_x86_feature_detected!("avx2") && !scalar_only() {
            // SAFETY: AVX2 verified above; `acc`, `part`, and `history` rows all have length `2 * BLOCK`.
            unsafe { accumulate_partitions_avx2(acc, &lane.parts, &lane.history, lane.head) };
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_avx2 = false;
        if !used_avx2 {
            acc.iter_mut().for_each(|a| *a = Complex::new(0.0, 0.0));
            for (k, part) in lane.parts.iter().enumerate() {
                let h = &lane.history[(lane.head + k) % n];
                for ((a, x), p) in acc.iter_mut().zip(h).zip(part) {
                    *a += x * p;
                }
            }
        }
        ifft.process_with_scratch(acc, fft_scratch);
        let scale = 1.0 / (2 * BLOCK) as f32;
        for (o, a) in lane.output.iter_mut().zip(&acc[BLOCK..]) {
            *o = a.re * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(fir: &Fir, input: &[f32]) -> Vec<f32> {
        let mut cv = Convolver::new(fir, 48_000, 1);
        input.iter().map(|&x| cv.process(0, x)).collect()
    }

    #[test]
    fn a_unit_impulse_passes_audio_through_a_block_late() {
        let fir = Fir { name: "id".into(), rate: 48_000, taps: vec![vec![1.0]] };
        let x: Vec<f32> = (0..5000).map(|i| ((i * 7919) % 101) as f32 / 100.0 - 0.5).collect();
        let y = run(&fir, &x);
        for i in BLOCK..5000 {
            assert!((y[i] - x[i - BLOCK]).abs() < 1e-5, "{i}: {} vs {}", y[i], x[i - BLOCK]);
        }
    }

    #[test]
    fn a_long_response_convolves_exactly() {
        // Three partitions' worth of taps against direct convolution.
        let taps: Vec<f32> = (0..2500).map(|i| ((i * 31) % 17) as f32 / 17.0 - 0.5).map(|v| v * 0.01).collect();
        let fir = Fir { name: "room".into(), rate: 48_000, taps: vec![taps.clone()] };
        let x: Vec<f32> = (0..6000).map(|i| ((i * 13) % 29) as f32 / 29.0 - 0.5).collect();
        let y = run(&fir, &x);
        for n in (BLOCK..6000).step_by(97) {
            let m = n - BLOCK;
            let want: f32 = (0..taps.len()).filter(|&k| k <= m).map(|k| taps[k] * x[m - k]).sum();
            assert!((y[n] - want).abs() < 1e-4, "{n}: {} vs {want}", y[n]);
        }
    }

    #[test]
    fn a_stereo_response_keeps_its_channels_apart() {
        let fir = Fir { name: "lr".into(), rate: 48_000, taps: vec![vec![1.0], vec![0.5]] };
        let mut cv = Convolver::new(&fir, 48_000, 2);
        let mut last = (0.0, 0.0);
        for _ in 0..3 * BLOCK {
            last = (cv.process(0, 0.8), cv.process(1, 0.8));
        }
        assert!((last.0 - 0.8).abs() < 1e-5 && (last.1 - 0.4).abs() < 1e-5, "{last:?}");
    }

    #[test]
    fn a_wav_response_loads_and_runs_in_the_eq_path() {
        // A 16-bit stereo WAV: left a unit impulse, right half of one.
        let path = std::env::temp_dir().join(format!("moosik-ir-{}.wav", std::process::id()));
        let frames: Vec<[i16; 2]> = (0..64).map(|i| if i == 0 { [32767, 16384] } else { [0, 0] }).collect();
        let data: Vec<u8> = frames.iter().flat_map(|f| f.iter().flat_map(|v| v.to_le_bytes())).collect();
        let mut b = Vec::new();
        b.extend(b"RIFF");
        b.extend((36 + data.len() as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(2u16.to_le_bytes());
        b.extend(48_000u32.to_le_bytes());
        b.extend((48_000u32 * 4).to_le_bytes());
        b.extend(4u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        std::fs::write(&path, b).unwrap();
        let fir = load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((fir.rate, fir.taps.len(), fir.taps[0].len()), (48_000, 2, 64));
        let mut st = super::super::eq::EqState::new();
        st.sample_rate = 48_000;
        st.fir = Some(Arc::new(fir));
        let eq = Arc::new(std::sync::Mutex::new(st));
        let src = rodio::buffer::SamplesBuffer::new(2, 48_000, vec![0.5f32; 2 * 4 * BLOCK]);
        let out: Vec<f32> = super::super::eq::EqSource::new(src, eq).collect();
        let (l, r) = (out[2 * 3 * BLOCK], out[2 * 3 * BLOCK + 1]);
        assert!((l - 0.5).abs() < 1e-3 && (r - 0.25).abs() < 1e-3, "{l} {r}");
        assert_eq!(out[0], 0.0, "a block late");
    }

    struct V162Convolver {
        fft: Arc<dyn Fft<f32>>,
        ifft: Arc<dyn Fft<f32>>,
        lanes: Vec<Lane>,
        pos: usize,
        scratch: Vec<Complex<f32>>,
    }

    impl V162Convolver {
        fn new(fir: &Fir, rate: u32, channels: usize) -> Self {
            let mut planner = FftPlanner::<f32>::new();
            let (fft, ifft) = (planner.plan_fft_forward(2 * BLOCK), planner.plan_fft_inverse(2 * BLOCK));
            let lanes = (0..channels)
                .map(|c| {
                    let taps = &fir.taps[c.min(fir.taps.len() - 1)];
                    let taps = if fir.rate == rate { taps.clone() } else { crate::chords::resample(taps, fir.rate, rate) };
                    let parts = taps
                        .chunks(BLOCK)
                        .map(|chunk| {
                            let mut buf: Vec<Complex<f32>> = chunk.iter().map(|&t| Complex::new(t, 0.0)).collect();
                            buf.resize(2 * BLOCK, Complex::new(0.0, 0.0));
                            fft.process(&mut buf);
                            buf
                        })
                        .collect::<Vec<_>>();
                    let n = parts.len().max(1);
                    Lane {
                        parts,
                        history: vec![vec![Complex::new(0.0, 0.0); 2 * BLOCK]; n],
                        head: 0,
                        window: vec![0.0; 2 * BLOCK],
                        input: vec![0.0; BLOCK],
                        output: vec![0.0; BLOCK],
                    }
                })
                .collect();
            Self { fft, ifft, lanes, pos: 0, scratch: vec![Complex::new(0.0, 0.0); 2 * BLOCK] }
        }

        fn process(&mut self, c: usize, x: f32) -> f32 {
            let lane = &mut self.lanes[c];
            lane.input[self.pos] = x;
            let y = lane.output[self.pos];
            if c + 1 == self.lanes.len() {
                self.pos += 1;
                if self.pos == BLOCK {
                    self.pos = 0;
                    for lane in &mut self.lanes {
                        Self::block(&*self.fft, &*self.ifft, lane, &mut self.scratch);
                    }
                }
            }
            y
        }

        fn block(fft: &dyn Fft<f32>, ifft: &dyn Fft<f32>, lane: &mut Lane, acc: &mut [Complex<f32>]) {
            lane.window.copy_within(BLOCK.., 0);
            lane.window[BLOCK..].copy_from_slice(&lane.input);
            let n = lane.history.len();
            lane.head = (lane.head + n - 1) % n;
            let spec = &mut lane.history[lane.head];
            for (s, &w) in spec.iter_mut().zip(&lane.window) {
                *s = Complex::new(w, 0.0);
            }
            fft.process(spec);
            acc.iter_mut().for_each(|a| *a = Complex::new(0.0, 0.0));
            for (k, part) in lane.parts.iter().enumerate() {
                let h = &lane.history[(lane.head + k) % n];
                for ((a, x), p) in acc.iter_mut().zip(h).zip(part) {
                    *a += x * p;
                }
            }
            ifft.process(acc);
            let scale = 1.0 / (2 * BLOCK) as f32;
            for (o, a) in lane.output.iter_mut().zip(&acc[BLOCK..]) {
                *o = a.re * scale;
            }
        }
    }

    #[test]
    fn convolver_matches_v162_bit_for_bit_with_zero_crosstalk() {
        let taps_l: Vec<f32> = (0..4096).map(|i| ((i * 31) % 97) as f32 / 97.0 - 0.5).map(|v| v * 0.01).collect();
        let taps_r: Vec<f32> = (0..4096).map(|i| ((i * 53 + 7) % 89) as f32 / 89.0 - 0.5).map(|v| v * 0.01).collect();
        let fir = Fir { name: "stereo_room".into(), rate: 48_000, taps: vec![taps_l, taps_r] };
        let mut cv_new = Convolver::new(&fir, 48_000, 2);
        let mut cv_old = V162Convolver::new(&fir, 48_000, 2);
        for i in 0..(8 * BLOCK) {
            let xl = (i as f32 * 0.013).sin();
            let xr = (i as f32 * 0.029).cos() * 0.7;
            let yl_n = cv_new.process(0, xl);
            let yr_n = cv_new.process(1, xr);
            let yl_o = cv_old.process(0, xl);
            let yr_o = cv_old.process(1, xr);
            assert_eq!(yl_n.to_bits(), yl_o.to_bits(), "Left bit diff at sample {i}");
            assert_eq!(yr_n.to_bits(), yr_o.to_bits(), "Right bit diff at sample {i}");
        }
    }

    #[test]
    #[ignore = "same-binary alternating A/B benchmark of Fir::Convolver vs verbatim v1.6.2 (MAX_TAPS=131072 stereo)"]
    fn v162_fir_convolver_bit_identical_and_ab_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let taps_l: Vec<f32> = (0..MAX_TAPS).map(|i| ((i * 31) % 97) as f32 / 97.0 - 0.5).map(|v| v * 0.002).collect();
        let taps_r: Vec<f32> = (0..MAX_TAPS).map(|i| ((i * 53 + 7) % 89) as f32 / 89.0 - 0.5).map(|v| v * 0.002).collect();
        let fir = Fir { name: "max_room".into(), rate: 48_000, taps: vec![taps_l, taps_r] };
        let n_frames = 256 * BLOCK; // 262,144 stereo frames (~5.46s at 48 kHz, 128 partitions)
        let in_l: Vec<f32> = (0..n_frames).map(|i| (i as f32 * 0.013).sin()).collect();
        let in_r: Vec<f32> = (0..n_frames).map(|i| (i as f32 * 0.029).cos() * 0.7).collect();

        let run_old = || -> (f64, Vec<f32>, Vec<f32>) {
            let mut cv = V162Convolver::new(&fir, 48_000, 2);
            let mut out_l = Vec::with_capacity(n_frames);
            let mut out_r = Vec::with_capacity(n_frames);
            let t0 = Instant::now();
            for i in 0..n_frames {
                out_l.push(cv.process(0, black_box(in_l[i])));
                out_r.push(cv.process(1, black_box(in_r[i])));
            }
            (t0.elapsed().as_secs_f64() * 1e3, out_l, out_r)
        };

        let run_new = || -> (f64, Vec<f32>, Vec<f32>) {
            let mut cv = Convolver::new(&fir, 48_000, 2);
            let mut out_l = Vec::with_capacity(n_frames);
            let mut out_r = Vec::with_capacity(n_frames);
            let t0 = Instant::now();
            for i in 0..n_frames {
                out_l.push(cv.process(0, black_box(in_l[i])));
                out_r.push(cv.process(1, black_box(in_r[i])));
            }
            (t0.elapsed().as_secs_f64() * 1e3, out_l, out_r)
        };

        let mut old_ms = Vec::new();
        let mut new_ms = Vec::new();
        for pair in 0..5 {
            let ((mo, ol, or_), (mn, nl, nr), order) = if pair % 2 == 0 {
                (run_old(), run_new(), "v162->new")
            } else {
                let n = run_new();
                let o = run_old();
                (o, n, "new->v162")
            };
            for i in 0..n_frames {
                assert_eq!(ol[i].to_bits(), nl[i].to_bits(), "pair {} L diff at {i}", pair + 1);
                assert_eq!(or_[i].to_bits(), nr[i].to_bits(), "pair {} R diff at {i}", pair + 1);
            }
            println!("  FIR pair {} ({order}): v162={mo:.2}ms -> new={mn:.2}ms | bit_diffs=0", pair + 1);
            old_ms.push(mo);
            new_ms.push(mn);
        }
        old_ms.sort_by(f64::total_cmp);
        new_ms.sort_by(f64::total_cmp);
        println!(
            "  FIR MEDIAN (MAX_TAPS=131072 stereo, 256 blocks): v162={:.2}ms -> new={:.2}ms ({:.2}x, saves {:.2}ms / -{:.1}%)",
            old_ms[2], new_ms[2], old_ms[2] / new_ms[2], old_ms[2] - new_ms[2], (1.0 - new_ms[2] / old_ms[2]) * 100.0
        );
    }

    /// Both accumulations (AVX2 and the scalar fallback) against 1.6.2's,
    /// through `process`: responses of one partition, a ragged last one and
    /// the longest, one and two channels, a response at another rate, a
    /// signal on one side only, silence, and finite extremes and subnormals.
    #[test]
    fn both_accumulations_match_v162_across_shapes() {
        let ir = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.02
                })
                .collect()
        };
        let firs = [
            Fir { name: "one".into(), rate: 48_000, taps: vec![ir(BLOCK, 1)] },
            Fir { name: "ragged".into(), rate: 48_000, taps: vec![ir(5 * BLOCK + 17, 2), ir(3 * BLOCK + 1, 3)] },
            Fir { name: "longest".into(), rate: 48_000, taps: vec![ir(MAX_TAPS, 4), ir(MAX_TAPS, 5)] },
            Fir { name: "resampled".into(), rate: 44_100, taps: vec![ir(7 * BLOCK + 300, 6)] },
        ];
        let frames = 40 * BLOCK + 333;
        let signal = |kind: usize, i: usize, c: usize| -> f32 {
            match kind {
                0 => ((i as f32 * 0.013).sin() + (i as f32 * 0.29).cos() * 0.3) * if c == 0 { 1.0 } else { 0.7 },
                1 => if c == 0 { (i as f32 * 0.021).sin() } else { 0.0 },
                2 => 0.0,
                _ => [f32::MAX, -f32::MAX, f32::MIN_POSITIVE, 1e-40, -1e-45, -0.0, 1.0][(i + c) % 7],
            }
        };
        for fir in &firs {
            for channels in [1usize, 2] {
                for kind in 0..4 {
                    let mut old = V162Convolver::new(fir, 48_000, channels);
                    let mut avx = Convolver::new(fir, 48_000, channels);
                    let mut scalar = Convolver::new(fir, 48_000, channels);
                    for i in 0..frames {
                        for c in 0..channels {
                            let x = signal(kind, i, c);
                            let o = old.process(c, x);
                            let a = avx.process(c, x);
                            SCALAR_ONLY.with(|s| s.set(true));
                            let b = scalar.process(c, x);
                            SCALAR_ONLY.with(|s| s.set(false));
                            assert!(
                                o.to_bits() == a.to_bits() && o.to_bits() == b.to_bits() || o.is_nan() && a.is_nan() && b.is_nan(),
                                "{} ch {channels} signal {kind} frame {i} c {c}: {o} {a} {b}", fir.name
                            );
                        }
                    }
                }
            }
        }
    }
}

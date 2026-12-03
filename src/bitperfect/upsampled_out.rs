// 1.6.3 "Upsampled output": the shared route (decoder → certified upsampler →
// EQ → practice → volume, gapless queue and all) rendered by Moosik itself to
// a WASAPI exclusive stream at a rate the listener picks, instead of handed to
// the Windows mixer at whatever rate the control panel says.
//
// Nothing here claims exactness: the samples are float from the mixer, scaled
// to the device's integer format with TPDF dither at its last bit (none at 32
// bits, where it would sit below any DAC's noise). The device negotiation, the
// period alignment and the error mapping are the ones the bit-perfect backend
// (`wasapi_out`) already uses, so a device behaves the same in both.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use rodio::dynamic_mixer::DynamicMixer;
use wasapi::{calculate_period_100ns, initialize_mta, DeviceEnumerator, Direction, StreamMode, WasapiError};

use super::format::{ChannelLayout, DevFmt, CANDIDATES};
use super::wasapi_out::{
    validate_negotiated, wave_format, E_BUFFER_SIZE_NOT_ALIGNED, E_DEVICE_IN_USE, E_EXCLUSIVE_MODE_NOT_ALLOWED,
};
use super::AudioPriority;

/// Integer formats first, deepest first; float only for a device that takes
/// nothing else, 16-bit last.
const ORDER: [usize; 5] = [3, 2, 1, 4, 0];

/// A running exclusive stream; dropping it stops the stream and frees the device.
pub(crate) struct UpsampledOut {
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
    pub rate: u32,
    /// e.g. "24i/32 excl", for the status line.
    pub format: &'static str,
    pub device: String,
}

impl UpsampledOut {
    /// False once the device went away or a write failed.
    pub fn alive(&self) -> bool {
        !self.dead.load(Ordering::Relaxed)
    }
}

impl Drop for UpsampledOut {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Opens `device` (None = default) exclusively at `rate` and plays `mixer` on it.
pub(crate) fn open(device: Option<&str>, rate: u32, mixer: DynamicMixer<f32>) -> Result<UpsampledOut, String> {
    use rodio::Source;
    // Tests never take the owner's device.
    if cfg!(test) {
        let _ = (device, mixer);
        return Err(format!("tests do not open devices ({rate} Hz)"));
    }
    let channels = mixer.channels();
    let stop = Arc::new(AtomicBool::new(false));
    let dead = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let (stop_t, dead_t) = (stop.clone(), dead.clone());
    let dev = device.map(str::to_owned);
    let join = std::thread::Builder::new()
        .name("upsampled-out".into())
        .spawn(move || render(dev, rate, channels, mixer, stop_t, dead_t, tx))
        .map_err(|e| format!("render thread: {e}"))?;
    match rx.recv() {
        Ok(Ok((format, device))) => Ok(UpsampledOut { stop, dead, join: Some(join), rate, format, device }),
        Ok(Err(e)) => {
            let _ = join.join();
            Err(e)
        }
        Err(_) => {
            let _ = join.join();
            Err("render thread ended before it opened the device".into())
        }
    }
}

type Opened = Result<(&'static str, String), String>;

#[allow(clippy::too_many_arguments)]
fn render(
    dev: Option<String>,
    rate: u32,
    channels: u16,
    mut mixer: DynamicMixer<f32>,
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    tx: mpsc::Sender<Opened>,
) {
    let _ = initialize_mta();
    let setup = (|| -> Result<_, String> {
        let en = DeviceEnumerator::new().map_err(|e| format!("device enumeration failed: {e}"))?;
        let device = match dev.as_deref() {
            None => en.get_default_device(&Direction::Render).map_err(|e| format!("no default output device: {e}"))?,
            Some(n) => {
                let all = en.get_device_collection(&Direction::Render).map_err(|e| format!("device enumeration failed: {e}"))?;
                (0..all.get_nbr_devices().unwrap_or(0))
                    .filter_map(|i| all.get_device_at_index(i).ok())
                    .find(|d| d.get_friendlyname().is_ok_and(|f| f == n))
                    .ok_or_else(|| format!("device \"{n}\" not found (unplugged?)"))?
            }
        };
        let name = device.get_friendlyname().unwrap_or_else(|_| "?".into());
        let mut client = device.get_iaudioclient().map_err(|e| format!("audio client failed: {e}"))?;
        let layout = ChannelLayout::UNSPECIFIED;
        let (fmt, c) = ORDER
            .iter()
            .map(|&i| &CANDIDATES[i])
            .find_map(|c| {
                let a = client.is_supported_exclusive_with_quirks(&wave_format(c, rate, channels, layout)).ok()?;
                validate_negotiated(&a, c, rate, channels, layout).ok()?;
                Some((a, c))
            })
            .ok_or_else(|| format!("\"{name}\" does not take {} Hz in exclusive mode", rate))?;
        let (def_period, _) = client.get_device_period().map_err(|e| format!("period query failed: {e}"))?;
        let period = client.calculate_aligned_period_near(def_period, Some(128), &fmt).unwrap_or(def_period);
        let mode = StreamMode::PollingExclusive { period_hns: period, buffer_duration_hns: 8 * period };
        if let Err(e) = client.initialize_client(&fmt, &Direction::Render, &mode) {
            match &e {
                WasapiError::Windows(w) if w.code().0 == E_BUFFER_SIZE_NOT_ALIGNED => {
                    let frames = client.get_buffer_size().map_err(|e| format!("alignment recovery failed: {e}"))?;
                    let aligned = calculate_period_100ns(frames as i64, fmt.get_samplespersec() as i64);
                    client = device.get_iaudioclient().map_err(|e| format!("audio client failed: {e}"))?;
                    let mode = StreamMode::PollingExclusive { period_hns: aligned, buffer_duration_hns: 8 * aligned };
                    client.initialize_client(&fmt, &Direction::Render, &mode).map_err(|e| format!("exclusive init failed: {e}"))?;
                }
                WasapiError::Windows(w) if w.code().0 == E_DEVICE_IN_USE => {
                    return Err(format!("\"{name}\" is in exclusive use by another application"));
                }
                WasapiError::Windows(w) if w.code().0 == E_EXCLUSIVE_MODE_NOT_ALLOWED => {
                    return Err(format!(
                        "exclusive mode is off for \"{name}\": allow it in the device's Properties → Advanced"
                    ));
                }
                _ => return Err(format!("exclusive init failed: {e}")),
            }
        }
        let render = client.get_audiorenderclient().map_err(|e| format!("render client failed: {e}"))?;
        Ok((client, render, c, name))
    })();
    let (client, render, c, name) = match setup {
        Ok(s) => s,
        Err(e) => {
            dead.store(true, Ordering::Relaxed);
            let _ = tx.send(Err(e));
            return;
        }
    };

    let ch = channels.max(1) as usize;
    let bps = c.dev.bytes_per_sample();
    let period_hns = client.get_device_period().map(|(d, _)| d).unwrap_or(100_000);
    let nap = Duration::from_millis(((period_hns / 10_000) / 2).max(1) as u64);
    let cap = match client.get_buffer_size() {
        Ok(n) if n > 0 => n as usize,
        _ => {
            dead.store(true, Ordering::Relaxed);
            let _ = tx.send(Err("the device did not say its buffer size".into()));
            return;
        }
    };
    let mut buf = vec![0f32; cap * ch];
    let mut bytes = vec![0u8; cap * ch * bps];
    let mut dither = Dither::new();
    // Silence first, so the device starts on a full buffer of our own.
    let pre = client.get_available_space_in_frames().map(|a| (a as usize).min(cap)).unwrap_or(0);
    if pre == 0 || render.write_to_device(pre, &bytes[..pre * ch * bps], None).is_err() || client.start_stream().is_err() {
        dead.store(true, Ordering::Relaxed);
        let _ = tx.send(Err(format!("\"{name}\" would not start at {rate} Hz")));
        return;
    }
    crate::mlog!("upout   streaming \"{name}\" at {rate} Hz, {ch}ch, {}", c.label);
    let _ = tx.send(Ok((c.label, name.clone())));
    let prio = AudioPriority::claim();
    // No logging or allocation in this loop (see `wasapi_out::render_thread`).
    let mut failed = false;
    while !stop.load(Ordering::Relaxed) {
        let Ok(avail) = client.get_available_space_in_frames() else {
            failed = true;
            break;
        };
        let frames = (avail as usize).min(cap);
        if frames > 0 {
            let n = frames * ch;
            for x in &mut buf[..n] {
                *x = mixer.next().unwrap_or(0.0);
            }
            write_samples(&buf[..n], c.dev, &mut bytes[..n * bps], &mut dither);
            if render.write_to_device(frames, &bytes[..n * bps], None).is_err() {
                failed = true;
                break;
            }
        }
        std::thread::sleep(nap);
    }
    drop(prio);
    let _ = client.stop_stream();
    drop(render);
    drop(client);
    dead.store(true, Ordering::Relaxed);
    if failed {
        crate::mlog!("upout   \"{name}\" stopped: the device went away or refused a write");
    }
}

/// Triangular (TPDF) dither, one LSB peak to peak each side, from a xorshift.
struct Dither(u32);

impl Dither {
    fn new() -> Self {
        Self(0x9E37_79B9)
    }
    fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x as f64 / 4_294_967_296.0
    }
    /// In LSBs: −1..1, triangular.
    fn tpdf(&mut self) -> f64 {
        self.uniform() - self.uniform()
    }
}

/// `bits`-bit signed integer of `x` (full scale ±1), dithered when `dither`.
fn quantise(x: f32, bits: u32, d: Option<&mut Dither>) -> i32 {
    let full = (1u64 << (bits - 1)) as f64;
    let mut v = x as f64 * full;
    if let Some(d) = d {
        v += d.tpdf();
    }
    v.round().clamp(-full, full - 1.0) as i32
}

fn write_samples(x: &[f32], dev: DevFmt, out: &mut [u8], d: &mut Dither) {
    match dev {
        DevFmt::F32 => {
            for (s, o) in x.iter().zip(out.chunks_exact_mut(4)) {
                o.copy_from_slice(&s.clamp(-1.0, 1.0).to_le_bytes());
            }
        }
        DevFmt::I32 => {
            for (s, o) in x.iter().zip(out.chunks_exact_mut(4)) {
                o.copy_from_slice(&quantise(*s, 32, None).to_le_bytes());
            }
        }
        DevFmt::I24In32 => {
            for (s, o) in x.iter().zip(out.chunks_exact_mut(4)) {
                o.copy_from_slice(&(quantise(*s, 24, Some(d)) << 8).to_le_bytes());
            }
        }
        DevFmt::I24 => {
            for (s, o) in x.iter().zip(out.chunks_exact_mut(3)) {
                o.copy_from_slice(&quantise(*s, 24, Some(d)).to_le_bytes()[..3]);
            }
        }
        DevFmt::I16 => {
            for (s, o) in x.iter().zip(out.chunks_exact_mut(2)) {
                o.copy_from_slice(&(quantise(*s, 16, Some(d)) as i16).to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantise_hits_full_scale_and_dither_averages_out() {
        assert_eq!(quantise(1.0, 24, None), (1 << 23) - 1);
        assert_eq!(quantise(-1.0, 24, None), -(1 << 23));
        assert_eq!(quantise(2.0, 16, None), i16::MAX as i32);
        assert_eq!(quantise(1.0, 32, None), i32::MAX);
        // A level a quarter LSB above zero: dithered, its mean comes back.
        let mut d = Dither::new();
        let x = 0.25 / (1u32 << 23) as f32;
        let n = 200_000;
        let mean = (0..n).map(|_| quantise(x, 24, Some(&mut d)) as f64).sum::<f64>() / n as f64;
        assert!((mean - 0.25).abs() < 0.01, "{mean}");
    }

    #[test]
    fn writes_each_format_little_endian() {
        let mut d = Dither::new();
        let mut o = [0u8; 4];
        // Dithered: within one LSB of full scale, in the top 24 bits.
        write_samples(&[-1.0], DevFmt::I24In32, &mut o, &mut d);
        let v = i32::from_le_bytes(o);
        assert!(v & 0xFF == 0 && ((v >> 8) + (1 << 23)).abs() <= 1, "{v:#x}");
        let mut o = [0u8; 3];
        write_samples(&[0.5], DevFmt::I24, &mut o, &mut d);
        let v = i32::from_le_bytes([0, o[0], o[1], o[2]]) >> 8;
        assert!((v - (1 << 22)).abs() <= 1, "{v}");
        let mut o = [0u8; 4];
        write_samples(&[0.5], DevFmt::F32, &mut o, &mut d);
        assert_eq!(f32::from_le_bytes(o), 0.5);
    }
}

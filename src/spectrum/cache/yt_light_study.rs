//! Research only (ignored): how small can a YouTube song's analysis get?
//! Reads copies of real store generations from `MOOSIK_YT_STUDY` (pairs
//! `<id>.mix`, `<id>.lr`), quantises the codes coarser, codes them with v5
//! and reports bytes, error and decode time. Writes comparison pictures.

use super::{decode_with_reference, v5, Limits, PreFrames};
use std::time::Instant;

const SIDECAR_HEADER: usize = 64;

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

fn planes(dir: &std::path::Path, id: &str) -> (PreFrames, PreFrames, PreFrames) {
    let raw = std::fs::read(dir.join(format!("{id}.mix"))).unwrap();
    let (_, _, mix) = crate::spectrum::store::decode_envelope(&raw).unwrap();
    let bars = u32_at(mix, 8);
    let lim = Limits::default();
    let m = decode_with_reference(mix, bars, 4096, lim, None).unwrap();
    let raw = std::fs::read(dir.join(format!("{id}.lr"))).unwrap();
    let (_, _, lr) = crate::spectrum::store::decode_envelope(&raw).unwrap();
    let (ll, rl) = (u32_at(lr, 56), u32_at(lr, 60));
    let l = decode_with_reference(&lr[SIDECAR_HEADER..SIDECAR_HEADER + ll], bars, 4096, lim, Some(&m)).unwrap();
    let r = decode_with_reference(&lr[SIDECAR_HEADER + ll..SIDECAR_HEADER + ll + rl], bars, 4096, lim, Some(&m)).unwrap();
    (m, l, r)
}

fn quant(c: &[u16], step: u16, floor: u16) -> Vec<u16> {
    c.iter().map(|&x| (x.max(floor) + step / 2) / step).collect()
}

fn back(q: &[u16], step: u16) -> Vec<u16> {
    q.iter().map(|&x| (x * step).min(4095)).collect()
}

fn picture(path: &std::path::Path, codes: &[u16], bars: usize, from: usize, frames: usize, scale: usize) {
    let mut img = image::GrayImage::new((frames * scale) as u32, (bars * scale / 2) as u32);
    for x in 0..frames * scale {
        let row = &codes[(from + x / scale) * bars..][..bars];
        for y in 0..bars * scale / 2 {
            let b = bars - 1 - (y * 2 / scale);
            img.put_pixel(x as u32, y as u32, image::Luma([(row[b] >> 4) as u8]));
        }
    }
    img.save(path).unwrap();
}

#[test]
#[ignore = "research: needs MOOSIK_YT_STUDY with copies of real analyses"]
fn yt_light_study() {
    let dir = std::path::PathBuf::from(std::env::var("MOOSIK_YT_STUDY").unwrap());
    let mut ids: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".mix").map(str::to_string)).collect();
    ids.sort();
    let tiers: [(u16, u16); 6] = [(64, 64), (128, 128), (256, 256), (64, 128), (64, 256), (128, 256)];
    let mut total = vec![0usize; tiers.len()];
    for id in &ids {
        let (m, l, r) = planes(&dir, id);
        let (frames, bars) = (m.frames, m.bars);
        let (mc, lc, rc) = (m.storage.to_vec_u16(), l.storage.to_vec_u16(), r.storage.to_vec_u16());
        let below = |t: u16| mc.iter().filter(|&&c| c < t).count() as f64 / mc.len() as f64;
        println!("{id}: {frames} frames x {bars} bars; below 20 dB up {:.0}%, 30 dB {:.0}%, 40 dB {:.0}%",
            below(1024) * 100.0, below(1536) * 100.0, below(2048) * 100.0);
        for (k, &(s, f)) in tiers.iter().enumerate() {
            let (mq, lq, rq) = (quant(&mc, s, 0), quant(&lc, f, 0), quant(&rc, f, 0));
            let me = v5::encode(&mq, frames, bars, None);
            let le = v5::encode(&lq, frames, bars, Some(&mq));
            let re = v5::encode(&rq, frames, bars, Some(&mq));
            let t = Instant::now();
            let md = v5::decode(&me, frames, bars, None).unwrap();
            let _ = v5::decode(&le, frames, bars, Some(&md)).unwrap();
            let _ = v5::decode(&re, frames, bars, Some(&md)).unwrap();
            let dt = t.elapsed().as_secs_f64();
            assert_eq!(md, mq);
            let rec = back(&mq, s);
            let err = mc.iter().zip(&rec).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap();
            let n = me.len() + le.len() + re.len();
            total[k] += n;
            println!("  step {s:3} floor {f:4}: mix {:5.1} + L {:5.1} + R {:5.1} = {:5.1} MB; max err {err} codes ({:.2} dB); decode {dt:.2} s",
                me.len() as f64 / 1e6, le.len() as f64 / 1e6, re.len() as f64 / 1e6, n as f64 / 1e6, err as f64 * 80.0 / 4096.0);
            if id == &ids[0] && s == f && s > 64 {
                let from = frames / 2;
                picture(&dir.join(format!("pic_{id}_s{s}_f{f}.png")), &rec, bars, from, 1600, 1);
                picture(&dir.join(format!("zoom_{id}_s{s}_f{f}.png")), &rec[..], bars, from + 400, 300, 4);
            }
        }
    }
    for (k, &(s, f)) in tiers.iter().enumerate() {
        println!("TOTAL mix step {s:3} L/R step {f:4}: {:.1} MB over {} songs ({:.1} MB each)", total[k] as f64 / 1e6, ids.len(), total[k] as f64 / 1e6 / ids.len() as f64);
    }
}

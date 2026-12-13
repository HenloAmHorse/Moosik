//! Round 5 (`videomem`): what a music video leaves behind once it closes.
//! A headless probe around `video::Video` alone (no UI), with the same
//! process counters as r4 (working set, private bytes, handles, threads),
//! plus a working-set breakdown by module / mapping / private memory, the
//! modules that came and went, and the time to a video's first picture.
//!
//! Run: MOOSIK_TEST_VIDEO=<file.video.webm> cargo test --release
//!      r5_videomem_tests::r5_videomem_probe -- --exact --ignored --nocapture

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const R4_VIDEO: &str = r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r4_fixtures\songs\RkcI7ase0H0.video.webm";

#[cfg(windows)]
mod probe {
    use std::collections::BTreeMap;

    #[repr(C)]
    #[derive(Default)]
    #[allow(non_snake_case)]
    struct ModuleInfo {
        lpBaseOfDll: usize,
        SizeOfImage: u32,
        EntryPoint: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    #[allow(non_snake_case)]
    struct MemoryBasicInformation {
        BaseAddress: usize,
        AllocationBase: usize,
        AllocationProtect: u32,
        PartitionId: u16,
        RegionSize: usize,
        State: u32,
        Protect: u32,
        Type: u32,
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn EnumProcessModules(p: isize, mods: *mut isize, cb: u32, needed: *mut u32) -> i32;
        fn GetModuleBaseNameW(p: isize, m: isize, name: *mut u16, size: u32) -> u32;
        fn GetModuleInformation(p: isize, m: isize, info: *mut ModuleInfo, cb: u32) -> i32;
        fn QueryWorkingSet(p: isize, buf: *mut usize, cb: u32) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn VirtualQuery(addr: usize, info: *mut MemoryBasicInformation, len: usize) -> usize;
    }

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_IMAGE: u32 = 0x100_0000;
    const MEM_MAPPED: u32 = 0x4_0000;

    pub struct Module {
        pub name: String,
        pub base: usize,
        pub size: usize,
    }

    pub fn modules() -> Vec<Module> {
        // SAFETY: psapi queries on this process with buffers sized here.
        unsafe {
            let p = GetCurrentProcess();
            let mut h = vec![0isize; 2048];
            let mut need = 0u32;
            EnumProcessModules(p, h.as_mut_ptr(), (h.len() * 8) as u32, &mut need);
            h.truncate(need as usize / 8);
            h.iter()
                .map(|&m| {
                    let mut n = [0u16; 260];
                    let l = GetModuleBaseNameW(p, m, n.as_mut_ptr(), 260) as usize;
                    let mut mi = ModuleInfo::default();
                    GetModuleInformation(p, m, &mut mi, std::mem::size_of::<ModuleInfo>() as u32);
                    Module { name: String::from_utf16_lossy(&n[..l]).to_ascii_lowercase(), base: mi.lpBaseOfDll, size: mi.SizeOfImage as usize }
                })
                .collect()
        }
    }

    /// Committed bytes by region type: (image, mapped, private).
    pub fn commit() -> (usize, usize, usize) {
        let (mut img, mut map, mut prv) = (0, 0, 0);
        let mut a = 0usize;
        // SAFETY: VirtualQuery over this process's own address space.
        unsafe {
            let mut mbi = MemoryBasicInformation::default();
            while VirtualQuery(a, &mut mbi, std::mem::size_of::<MemoryBasicInformation>()) != 0 {
                if mbi.State == MEM_COMMIT {
                    match mbi.Type {
                        MEM_IMAGE => img += mbi.RegionSize,
                        MEM_MAPPED => map += mbi.RegionSize,
                        _ => prv += mbi.RegionSize,
                    }
                }
                let next = mbi.BaseAddress.wrapping_add(mbi.RegionSize);
                if next <= a {
                    break;
                }
                a = next;
            }
        }
        (img, map, prv)
    }

    /// Working-set pages, each as (page address, shared).
    pub struct WsBuf(Vec<usize>);

    impl WsBuf {
        pub fn new() -> WsBuf {
            // 2M entries (16 MB), touched now so it is the same before and after.
            let mut v = vec![1usize; 2 << 20];
            v[0] = 0;
            WsBuf(v)
        }

        /// Working-set bytes by owner: a module's name, "<mapped>" or "<private>";
        /// each as (total, private-to-this-process).
        pub fn by_owner(&mut self, mods: &[Module]) -> BTreeMap<String, (usize, usize)> {
            let mut out: BTreeMap<String, (usize, usize)> = BTreeMap::new();
            // SAFETY: a buffer of `len` usizes, the first being the count.
            let ok = unsafe { QueryWorkingSet(GetCurrentProcess(), self.0.as_mut_ptr(), (self.0.len() * 8) as u32) };
            if ok == 0 {
                return out;
            }
            let n = self.0[0].min(self.0.len() - 1);
            let mut sorted: Vec<&Module> = mods.iter().collect();
            sorted.sort_by_key(|m| m.base);
            for &e in &self.0[1..=n] {
                let page = e & !0xFFF;
                let shared = e & 0x100 != 0;
                let i = sorted.partition_point(|m| m.base <= page);
                let owner = if i > 0 && page < sorted[i - 1].base + sorted[i - 1].size {
                    sorted[i - 1].name.clone()
                } else {
                    let mut mbi = MemoryBasicInformation::default();
                    // SAFETY: one query of this process's own page.
                    unsafe { VirtualQuery(page, &mut mbi, std::mem::size_of::<MemoryBasicInformation>()) };
                    if mbi.Type == MEM_MAPPED { "<mapped>".into() } else if mbi.Type == MEM_IMAGE { "<image?>".into() } else { "<private>".into() }
                };
                let s = out.entry(owner).or_default();
                s.0 += 4096;
                if !shared {
                    s.1 += 4096;
                }
            }
            out
        }
    }
}

struct Snap {
    stage: String,
    ws: f64,
    prv: f64,
    hnd: u32,
    thr: usize,
    commit: (usize, usize, usize),
    mods: Vec<String>,
    ws_by: BTreeMap<String, (usize, usize)>,
}

fn mbf(b: usize) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

#[cfg(windows)]
fn snap(stage: &str, wsb: &mut probe::WsBuf) -> Snap {
    let (ws, prv, _peak, hnd, thr) = crate::r4_bench_tests::mem_probe::snapshot();
    let mods = probe::modules();
    let ws_by = wsb.by_owner(&mods);
    let commit = probe::commit();
    let s = Snap { stage: stage.into(), ws, prv, hnd, thr, commit, mods: mods.into_iter().map(|m| m.name).collect(), ws_by };
    println!(
        "R5_MEM [{:<24}] WS={:6.1}MB Priv={:6.1}MB Hnd={:4} Thr={:3} | commit img={:6.1} map={:6.1} prv={:6.1} | mods={}",
        s.stage, s.ws, s.prv, s.hnd, s.thr, mbf(s.commit.0), mbf(s.commit.1), mbf(s.commit.2), s.mods.len()
    );
    s
}

/// What changed between two snapshots: modules loaded / unloaded and the
/// working-set owners that moved by more than 0.25 MB.
fn diff(a: &Snap, b: &Snap) {
    println!("R5_DIFF {} -> {}: WS {:+.1} MB, Priv {:+.1} MB, Hnd {:+}, Thr {:+}, commit img {:+.1} map {:+.1} prv {:+.1}",
        a.stage, b.stage, b.ws - a.ws, b.prv - a.prv, b.hnd as i64 - a.hnd as i64, b.thr as i64 - a.thr as i64,
        mbf(b.commit.0) - mbf(a.commit.0), mbf(b.commit.1) - mbf(a.commit.1), mbf(b.commit.2) - mbf(a.commit.2));
    let added: Vec<&String> = b.mods.iter().filter(|m| !a.mods.contains(m)).collect();
    let gone: Vec<&String> = a.mods.iter().filter(|m| !b.mods.contains(m)).collect();
    println!("R5_DIFF   +{} modules: {:?}", added.len(), added);
    println!("R5_DIFF   -{} modules: {:?}", gone.len(), gone);
    let mut keys: Vec<&String> = a.ws_by.keys().chain(b.ws_by.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut rows: Vec<(f64, f64, &String)> = keys
        .into_iter()
        .map(|k| {
            let (x, y) = (a.ws_by.get(k).copied().unwrap_or_default(), b.ws_by.get(k).copied().unwrap_or_default());
            (mbf(y.0) - mbf(x.0), mbf(y.1) - mbf(x.1), k)
        })
        .filter(|(d, p, _)| d.abs() > 0.25 || p.abs() > 0.25)
        .collect();
    rows.sort_by(|x, y| y.0.abs().partial_cmp(&x.0.abs()).unwrap());
    for (d, p, k) in rows.iter().take(25) {
        println!("R5_DIFF   ws {:+7.2} MB (private {:+7.2}) {}", d, p, k);
    }
}

/// Open the video at 10 s, as the UI does (follow every few ms), and return
/// it with the time to its first picture.
#[cfg(windows)]
fn open_first_frame(path: &PathBuf) -> (crate::video::Video, f64) {
    let t = Instant::now();
    let v = crate::video::Video::open_with(path.clone(), false, [u32::MAX; 2]);
    loop {
        v.follow(Duration::from_secs(10));
        if v.take().is_some() {
            break;
        }
        assert!(v.failed().is_none(), "{:?}", v.failed());
        assert!(t.elapsed() < Duration::from_secs(10), "no first picture");
        std::thread::sleep(Duration::from_millis(2));
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    (v, ms)
}

#[cfg(windows)]
fn play_for(v: &mut crate::video::Video, secs: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < secs {
        v.follow(Duration::from_secs(10) + t.elapsed());
        if let Some(f) = v.take() {
            let _ = v.hand_over(f.image);
        }
        std::thread::sleep(Duration::from_millis(16));
    }
}

#[test]
#[ignore = "r5 videomem: memory a music video leaves behind (needs a VP9 webm)"]
#[cfg(windows)]
fn r5_videomem_probe() {
    let path = PathBuf::from(std::env::var("MOOSIK_TEST_VIDEO").unwrap_or_else(|_| R4_VIDEO.into()));
    assert!(path.is_file(), "{path:?}");
    let cycles: usize = std::env::var("MOOSIK_R5_CYCLES").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut wsb = probe::WsBuf::new();
    // Some egui / std warm-up so the baseline is not the bare test process.
    let _ = egui::ColorImage::new([4, 4], egui::Color32::BLACK);
    std::thread::sleep(Duration::from_millis(300));
    let s0 = snap("V0_before_any_video", &mut wsb);
    let mut prev_closed: Option<Snap> = None;
    let mut first_ms = Vec::new();
    for c in 1..=cycles {
        let (mut v, ms) = open_first_frame(&path);
        first_ms.push(ms);
        println!("R5_FIRST cycle {c}: first picture {ms:.1} ms (gpu={})", v.on_gpu());
        play_for(&mut v, 3.0);
        let sp = snap(&format!("V{c}_playing"), &mut wsb);
        drop(v);
        let t = Instant::now();
        // Until the decode thread has gone (or 5 s), then settle 2 s.
        let gone = crate::video::wait_idle_for_test(Duration::from_secs(5));
        println!("R5_CLOSE cycle {c}: decode thread gone={gone} after {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        std::thread::sleep(Duration::from_secs(2));
        let sc = snap(&format!("V{c}_closed_2s"), &mut wsb);
        if c == 1 {
            diff(&s0, &sp);
        }
        diff(&sp, &sc);
        diff(&s0, &sc);
        if let Some(p) = &prev_closed {
            diff(p, &sc);
        }
        prev_closed = Some(sc);
    }
    // Longer idle: anything let go on a timer (COM's unused libraries, MF work queues).
    std::thread::sleep(Duration::from_secs(12));
    let sl = snap("V_closed_14s", &mut wsb);
    diff(&s0, &sl);
    println!("R5_FIRST all: {:?}", first_ms.iter().map(|m| format!("{m:.1}")).collect::<Vec<_>>());
}

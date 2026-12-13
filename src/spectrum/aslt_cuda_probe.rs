//! Process-scoped discovery for the two native CUDA analysis routes.
//! Contexts, streams and memory still belong to the individual analysis.
//! Installing a driver or changing the device set requires restarting Moosik.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;
pub(super) type FarProc = unsafe extern "system" fn() -> isize;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
    fn GetProcAddress(module: Handle, name: *const c_char) -> Option<FarProc>;
    fn FreeLibrary(module: Handle) -> c_int;
    fn GetLastError() -> u32;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    Session(String),
    Retry(String),
}

impl Refusal {
    pub(super) fn description(self) -> (String, bool) {
        match self {
            Self::Session(reason) => (reason, true),
            Self::Retry(reason) => (reason, false),
        }
    }
}

pub(super) struct Probe<T> {
    result: OnceLock<Result<T, Refusal>>,
    preparing: Mutex<()>,
}

impl<T> Probe<T> {
    pub(super) const fn new() -> Self {
        Self {
            result: OnceLock::new(),
            preparing: Mutex::new(()),
        }
    }

    pub(super) fn get(&self, prepare: impl FnOnce() -> Result<T, Refusal>) -> Result<&T, Refusal> {
        if let Some(result) = self.result.get() {
            return result.as_ref().map_err(Clone::clone);
        }
        let _preparing = self.preparing.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(result) = self.result.get() {
            return result.as_ref().map_err(Clone::clone);
        }
        let result = match prepare() {
            Err(refusal @ Refusal::Retry(_)) => return Err(refusal),
            result => result,
        };
        self.result
            .get_or_init(|| result)
            .as_ref()
            .map_err(Clone::clone)
    }
}

struct Library(Handle);

// SAFETY: a Windows module reference, not a CUDA context. Loader references
// and exported entry points can be held and used across threads.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    fn open(name: &str) -> Result<Self, Refusal> {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated wide name, looked up in System32 only.
        let handle = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x800) };
        if !handle.is_null() {
            return Ok(Self(handle));
        }
        // SAFETY: called immediately after LoadLibraryExW returned null.
        let code = unsafe { GetLastError() };
        let reason = format!("no NVIDIA driver ({name}, loader error {code})");
        Err(match code {
            126 | 193 => Refusal::Session(reason), // module not found / wrong executable format
            _ => Refusal::Retry(reason),
        })
    }

    fn symbol(&self, name: &str) -> Result<FarProc, Refusal> {
        let c = CString::new(name).expect("CUDA export name has no NUL");
        // SAFETY: a loaded module reference and a terminated export name.
        unsafe { GetProcAddress(self.0, c.as_ptr()) }
            .ok_or_else(|| Refusal::Session(format!("the driver lacks {name}")))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the reference returned by LoadLibraryExW, released once.
        unsafe {
            FreeLibrary(self.0);
        }
    }
}

pub(super) struct Driver {
    library: Library,
    pub(super) device: i32,
    pub(super) capability: (i32, i32),
}

impl Driver {
    fn discover(library: Library) -> Result<Self, Refusal> {
        macro_rules! symbol {
            ($name:literal) => { std::mem::transmute::<FarProc, _>(library.symbol($name)?) };
        }
        fn check(name: &str, code: c_int) -> Result<(), Refusal> {
            match code {
                0 => Ok(()),
                100 => Err(Refusal::Session("no CUDA device".into())),
                _ => Err(Refusal::Retry(format!("{name} failed with {code}"))),
            }
        }

        // SAFETY: these are the documented CUDA exports and valid out-pointers.
        let (device, capability) = unsafe {
            let init: unsafe extern "system" fn(u32) -> c_int = symbol!("cuInit");
            check("cuInit", init(0))?;
            let count: unsafe extern "system" fn(*mut c_int) -> c_int = symbol!("cuDeviceGetCount");
            let mut devices = 0;
            check("cuDeviceGetCount", count(&mut devices))?;
            if devices < 1 {
                return Err(Refusal::Session("no CUDA device".into()));
            }
            let get: unsafe extern "system" fn(*mut c_int, c_int) -> c_int = symbol!("cuDeviceGet");
            let mut device = -1;
            check("cuDeviceGet", get(&mut device, 0))?;
            let probe: unsafe extern "system" fn(*mut c_int, *mut c_int, c_int) -> c_int =
                symbol!("cuDeviceComputeCapability");
            let (mut major, mut minor) = (0, 0);
            check("cuDeviceComputeCapability", probe(&mut major, &mut minor, device))?;
            (device, (major, minor))
        };
        Ok(Self {
            library,
            device,
            capability,
        })
    }

    pub(super) fn symbol(&self, name: &str) -> Result<FarProc, Refusal> {
        self.library.symbol(name)
    }

    pub(super) fn name(&self) -> Result<String, Refusal> {
        // SAFETY: the documented export, a valid CUDA device, and 256 writable bytes.
        unsafe {
            let name_fn: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int =
                std::mem::transmute(self.symbol("cuDeviceGetName")?);
            let mut name = [0u8; 256];
            let rc = name_fn(name.as_mut_ptr().cast(), name.len() as c_int, self.device);
            if rc != 0 {
                return Err(Refusal::Retry(format!("cuDeviceGetName failed with {rc}")));
            }
            let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
            Ok(String::from_utf8_lossy(&name[..end]).into_owned())
        }
    }
}

pub(super) fn driver() -> Result<&'static Driver, Refusal> {
    static DRIVER: Probe<Driver> = Probe::new();
    DRIVER.get(|| Driver::discover(Library::open("nvcuda.dll")?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn missing_driver_probe_is_memoized_across_jobs() {
        let probe = Probe::new();
        let calls = Cell::new(0);
        let query = || {
            calls.set(calls.get() + 1);
            Driver::discover(Library::open("moosik-december-test-absent-cuda-driver.dll")?)
        };
        for _ in 0..3 {
            assert!(matches!(probe.get(query), Err(Refusal::Session(_))));
        }
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn transient_probe_failure_is_retryable_but_success_is_memoized() {
        let probe = Probe::new();
        let retry = Refusal::Retry("injected driver initialization error".into());
        assert_eq!(probe.get(|| Err(retry.clone())), Err(retry));
        assert_eq!(probe.get(|| Ok(75)), Ok(&75));
        assert_eq!(probe.get(|| panic!("already initialized")), Ok(&75));
    }
}

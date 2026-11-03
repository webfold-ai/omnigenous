//! AMD GPUs through AMD SMI, loaded with dlopen, ABI 24 / 25 / 26.
//!
//! Rust port, modified, of zeusd `devices/gpu/amdsmi/{ffi.rs,mod.rs}` (Apache-2.0, ml-energy/zeus). Kept: the three
//! supported SONAMEs and struct layouts (the layout tests carry zeusd's expected sizes and offsets, which zeusd takes
//! from AMD's `amdsmi_wrapper.py`), the library search order (`AMDSMI_LIB_DIR` / `ROCM_PATH` are authoritative when set,
//! else `/opt/rocm/lib`, the newest `/opt/rocm-X.Y.Z/lib`, then the loader path), the version floors (ROCm 6.3+), the
//! call-serialisation rule (ABI 24 and 25 always, ABI 26 before 26.2), the `0xFFFF`/`u32::MAX` "power not available"
//! sentinels, and the startup self-test that trusts the energy counter only if `0.1 < measured/expected < 10`
//! (ROCm/amdsmi issue 38). Changed: no `libloading`/`once_cell`; the logic sits behind [`AmdSmiApi`] so it is tested
//! with a fake; clock control (set power cap, locked clocks) is not ported.
//!
//! UNVERIFIED on hardware: no AMD GPU or libamd_smi was available. The struct layouts and the version rules are
//! covered by tests that restate zeusd's expectations, not by a run against the library.

use super::dl::Library;
use crate::device::{CounterSpec, DeviceInfo, DeviceKind, Method, PowerDevice, Scope, Sharing};
use crate::error::{MResult, MeterError};
use std::ffi::{c_char, c_void, OsStr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const AMDSMI_STATUS_SUCCESS: u32 = 0;
pub const AMDSMI_STATUS_NOT_SUPPORTED: u32 = 2;
pub const AMDSMI_STATUS_NO_PERM: u32 = 10;
pub const AMDSMI_INIT_AMD_GPUS: u64 = 2;
/// Unavailable power from u16 GPU-metrics fields, pre-filled by the library.
pub const AMDSMI_POWER_NA: u32 = 0xFFFF;

/// ABI 24 power info (W, mV).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PowerInfo24 {
    pub current_socket_power: u32,
    pub average_socket_power: u32,
    pub gfx_voltage: u32,
    pub soc_voltage: u32,
    pub mem_voltage: u32,
    pub power_limit: u32,
    pub reserved: [u32; 11],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PowerInfo25 {
    pub socket_power: u64,
    pub current_socket_power: u32,
    pub average_socket_power: u32,
    pub gfx_voltage: u32,
    pub soc_voltage: u32,
    pub mem_voltage: u32,
    pub power_limit: u32,
    pub reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PowerInfo26 {
    pub socket_power: u64,
    pub current_socket_power: u32,
    pub average_socket_power: u32,
    pub gfx_voltage: u64,
    pub soc_voltage: u64,
    pub mem_voltage: u64,
    pub power_limit: u32,
    pub reserved: [u64; 18],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Version24And25 {
    pub year: u32,
    pub major: u32,
    pub minor: u32,
    pub release: u32,
    pub build: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Version26 {
    pub major: u32,
    pub minor: u32,
    pub release: u32,
    pub build: *const c_char,
}

/// ASIC info out-buffer. Only `market_name` at offset 0 is read; 1024 bytes over-allocates safely for every ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AsicInfo {
    pub market_name: [c_char; 256],
    pub rest: [u8; 768],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Abi {
    V24,
    V25,
    V26,
}

impl Abi {
    pub const SUPPORTED: [(Abi, &'static str); 3] =
        [(Abi::V26, "libamd_smi.so.26"), (Abi::V25, "libamd_smi.so.25"), (Abi::V24, "libamd_smi.so.24")];

    pub fn number(self) -> u32 {
        match self {
            Abi::V24 => 24,
            Abi::V25 => 25,
            Abi::V26 => 26,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LibVersion {
    pub year: Option<u32>,
    pub major: u32,
    pub minor: u32,
    pub release: u32,
}

/// Version floor per ABI; ROCm 6.2 ships a `.so.24` that is refused.
pub fn validate_library_version(abi: Abi, v: &LibVersion) -> Result<(), String> {
    let ok = match abi {
        Abi::V24 => v.year == Some(24) && v.major >= 7,
        Abi::V25 => v.year == Some(25) && v.major == 25,
        Abi::V26 => v.year.is_none() && v.major == 26,
    };
    if ok {
        return Ok(());
    }
    if abi == Abi::V24 && v.year == Some(24) && v.major < 7 {
        return Err(format!("found AMD SMI {}.{}.{} from ROCm 6.2; the oldest supported ROCm is 6.3", v.major, v.minor, v.release));
    }
    Err(format!("libamd_smi.so.{} reported incompatible library version {}.{}.{}", abi.number(), v.major, v.minor, v.release))
}

/// Before AMD SMI 26.2 the library can segfault (ABI 24) or scramble values across GPUs (ABI 25, 26.1) when called
/// concurrently, so every call is serialised behind a lock. Upstream fixes: zeusd cites 03a23686, d25c01e8, a64e9b4a.
pub fn needs_call_serialization(abi: Abi, v: &LibVersion) -> bool {
    match abi {
        Abi::V24 | Abi::V25 => true,
        Abi::V26 => (v.major, v.minor) < (26, 2),
    }
}

fn rocm_dir_version(name: &str) -> Option<Vec<u32>> {
    name.strip_prefix("rocm-")?.split('.').map(|p| p.parse().ok()).collect()
}

fn newest_opt_rocm_lib(entries: &[String]) -> Option<PathBuf> {
    entries
        .iter()
        .filter_map(|n| rocm_dir_version(n).map(|v| (v, n)))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, n)| PathBuf::from("/opt").join(n).join("lib"))
}

/// Ordered library paths to try. The overrides are authoritative: a misconfigured override fails loudly instead of
/// silently loading another library. `opt_entries` is the listing of `/opt` (injected for tests).
pub fn library_candidates(lib_dir: Option<&OsStr>, rocm_path: Option<&OsStr>, opt_entries: &[String]) -> Vec<(Abi, PathBuf)> {
    let mut roots = Vec::new();
    let mut loader = false;
    if let Some(d) = lib_dir {
        roots.push(PathBuf::from(d));
    } else if let Some(r) = rocm_path {
        roots.push(PathBuf::from(r).join("lib"));
    } else {
        roots.push(PathBuf::from("/opt/rocm/lib"));
        if let Some(n) = newest_opt_rocm_lib(opt_entries) {
            if !roots.contains(&n) {
                roots.push(n);
            }
        }
        loader = true;
    }
    let mut out = Vec::new();
    for r in roots {
        out.extend(Abi::SUPPORTED.iter().map(|(a, n)| (*a, r.join(n))));
    }
    if loader {
        out.extend(Abi::SUPPORTED.iter().map(|(a, n)| (*a, PathBuf::from(n))));
    }
    out
}

pub fn power_value_is_na(w: u32) -> bool {
    w == AMDSMI_POWER_NA || w == u32::MAX
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CounterVerdict {
    CannotValidate,
    Reliable,
    Unreliable,
}

/// zeusd `energy_counter_verdict`: expected below 0.001 mJ cannot be validated; ratio strictly inside (0.1, 10) is reliable.
pub fn counter_verdict(expected_mj: f64, measured_mj: f64) -> CounterVerdict {
    if expected_mj < 0.001 {
        CounterVerdict::CannotValidate
    } else if 0.1 < measured_mj / expected_mj && measured_mj / expected_mj < 10.0 {
        CounterVerdict::Reliable
    } else {
        CounterVerdict::Unreliable
    }
}

/// The AMD SMI calls this crate needs, per GPU index.
pub trait AmdSmiApi: Send {
    fn gpu_count(&mut self) -> MResult<u32>;
    fn name(&mut self, idx: u32) -> MResult<String>;
    fn bdf(&mut self, idx: u32) -> MResult<String>;
    /// (current, average) socket power in whole watts as the library reports them; may be the NA sentinels.
    fn power_w(&mut self, idx: u32) -> MResult<(u32, u32)>;
    /// Energy counter normalised to millijoules (`accumulator * resolution_uJ / 1000`, truncated, as zeusd does).
    fn energy_mj(&mut self, idx: u32) -> MResult<u64>;
}

pub type SharedAmd = Arc<Mutex<dyn AmdSmiApi>>;

fn lock(a: &SharedAmd) -> std::sync::MutexGuard<'_, dyn AmdSmiApi + 'static> {
    a.lock().unwrap_or_else(|p| p.into_inner())
}

#[derive(Clone, Copy, Debug)]
enum PowerField {
    Current,
    Average,
    Unsupported,
}

pub struct AmdGpu {
    api: SharedAmd,
    idx: u32,
    info: DeviceInfo,
    field: PowerField,
}

impl AmdGpu {
    /// Open GPU `idx`. The energy counter starts untrusted: call [`validate_energy_counters`] to enable it. MI250/MI250X
    /// note (zeus `AMDGPUs`): the odd-indexed die reports no power and the even one reports both; this port does not
    /// special-case it, so a device whose power is NA has no integration fallback and its counter must pass validation.
    pub fn open(api: SharedAmd, idx: u32) -> MResult<AmdGpu> {
        let mut g = lock(&api);
        let name = g.name(idx)?;
        let id = g.bdf(idx).unwrap_or_else(|_| format!("amdsmi:{idx}"));
        let (cur, avg) = g.power_w(idx)?;
        drop(g);
        let field = if !power_value_is_na(cur) {
            PowerField::Current
        } else if !power_value_is_na(avg) {
            PowerField::Average
        } else {
            PowerField::Unsupported
        };
        let info = DeviceInfo {
            id,
            name,
            kind: DeviceKind::Gpu,
            scope: Scope::Gpu,
            sharing: Sharing::Exclusive,
            counter: None,
            counter_method: Method::AmdsmiEnergy,
            power_method: if matches!(field, PowerField::Unsupported) { None } else { Some(Method::AmdsmiPowerIntegral) },
            counter_trusted: false,
            update_period_ms: None,
            max_power_w: None,
        };
        Ok(AmdGpu { api, idx, info, field })
    }

    fn enable_counter(&mut self) {
        self.info.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        self.info.counter_trusted = true;
    }
}

impl PowerDevice for AmdGpu {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn read_energy_raw(&mut self) -> MResult<u64> {
        if !self.info.counter_trusted {
            return Err(MeterError::Unsupported(format!(
                "{}: cumulative energy counter unsupported or failed validation (ROCm/amdsmi#38); poll power and integrate instead",
                self.info.id
            )));
        }
        lock(&self.api).energy_mj(self.idx)
    }

    fn read_power_mw(&mut self) -> MResult<u32> {
        let (cur, avg) = lock(&self.api).power_w(self.idx)?;
        let w = match self.field {
            PowerField::Current => cur,
            PowerField::Average => avg,
            PowerField::Unsupported => return Err(MeterError::Unsupported("power not available".into())),
        };
        if power_value_is_na(w) {
            return Err(MeterError::Unsupported("power not available".into()));
        }
        Ok(w * 1000)
    }
}

/// Startup self-test (zeusd `validate_energy_counters`): read power and energy, wait `wait`, read energy again, compare
/// the counter delta with `power x time`. `sleep` is injected so tests do not wait. Returns one flag per GPU and
/// enables the counter on those that pass.
pub fn validate_energy_counters(gpus: &mut [AmdGpu], wait_s: f64, sleep: &dyn Fn(f64)) -> MResult<Vec<bool>> {
    let power_mw: Vec<f64> = gpus
        .iter_mut()
        .map(|g| g.read_power_mw().map(|p| p as f64).or_else(|e| if matches!(e, MeterError::Unsupported(_)) { Ok(0.0) } else { Err(e) }))
        .collect::<MResult<_>>()?;
    let first: Vec<Option<u64>> = gpus.iter().map(|g| unsupported_to_none(lock(&g.api).energy_mj(g.idx))).collect::<MResult<_>>()?;
    sleep(wait_s);
    let mut flags = Vec::new();
    for (i, g) in gpus.iter_mut().enumerate() {
        let second = if first[i].is_some() { unsupported_to_none(lock(&g.api).energy_mj(g.idx))? } else { None };
        let ok = match first[i].zip(second) {
            Some((a, b)) => counter_verdict(power_mw[i] * wait_s, b as f64 - a as f64) == CounterVerdict::Reliable,
            None => false,
        };
        if ok {
            g.enable_counter();
        }
        flags.push(ok);
    }
    Ok(flags)
}

fn unsupported_to_none<T>(r: MResult<T>) -> MResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(MeterError::Unsupported(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Open every GPU the library reports. Run [`validate_energy_counters`] on the result before measuring.
pub fn discover(api: SharedAmd) -> MResult<(Vec<AmdGpu>, Vec<String>)> {
    let n = lock(&api).gpu_count()?;
    let (mut ok, mut skipped) = (Vec::new(), Vec::new());
    for i in 0..n {
        match AmdGpu::open(api.clone(), i) {
            Ok(g) => ok.push(g),
            Err(e) => skipped.push(format!("amdsmi gpu {i}: {e}")),
        }
    }
    Ok((ok, skipped))
}

/// Real self-test with the real clock: waits 0.5 s like zeusd.
pub fn validate_energy_counters_realtime(gpus: &mut [AmdGpu]) -> MResult<Vec<bool>> {
    validate_energy_counters(gpus, 0.5, &|s| std::thread::sleep(std::time::Duration::from_secs_f64(s)))
}

// ---- the real library (UNVERIFIED on hardware) -----------------------------------------------------------------

type H = *mut c_void;
type FnInit = unsafe extern "C" fn(u64) -> u32;
type FnSockets = unsafe extern "C" fn(*mut u32, *mut H) -> u32;
type FnProcs = unsafe extern "C" fn(H, *mut u32, *mut H) -> u32;
type FnAsic = unsafe extern "C" fn(H, *mut AsicInfo) -> u32;
type FnBdf = unsafe extern "C" fn(H, *mut u64) -> u32;
type FnPower = unsafe extern "C" fn(H, *mut c_void) -> u32;
type FnEnergy = unsafe extern "C" fn(H, *mut u64, *mut f32, *mut u64) -> u32;
type FnVersion = unsafe extern "C" fn(*mut c_void) -> u32;
type FnStatusStr = unsafe extern "C" fn(u32, *mut *const c_char) -> u32;

static CALL_LOCK: Mutex<()> = Mutex::new(());

pub struct DlAmdSmi {
    _lib: Library,
    abi: Abi,
    serialize: bool,
    sockets: FnSockets,
    procs: FnProcs,
    asic: FnAsic,
    bdf: FnBdf,
    power: FnPower,
    energy: FnEnergy,
    status_str: FnStatusStr,
    gpus: Vec<H>,
}

// SAFETY: processor handles are opaque tokens; calls are serialised by CALL_LOCK where the library needs it and by the
// `Mutex` in `SharedAmd` otherwise.
unsafe impl Send for DlAmdSmi {}

impl DlAmdSmi {
    pub fn load() -> MResult<DlAmdSmi> {
        let opt: Vec<String> =
            std::fs::read_dir("/opt").map(|d| d.flatten().filter_map(|e| e.file_name().into_string().ok()).collect()).unwrap_or_default();
        let cands = library_candidates(std::env::var_os("AMDSMI_LIB_DIR").as_deref(), std::env::var_os("ROCM_PATH").as_deref(), &opt);
        let mut errs = Vec::new();
        for (abi, path) in cands {
            let p = path.to_string_lossy().into_owned();
            let lib = match Library::open_any(&[&p]) {
                Ok(l) => l,
                Err(e) => {
                    errs.push(e.to_string());
                    continue;
                }
            };
            match Self::from_library(lib, abi) {
                Ok(api) => return Ok(api),
                Err(e) => errs.push(e.to_string()),
            }
        }
        Err(MeterError::LibraryNotFound(format!("no supported AMD SMI library found: {}", errs.join("; "))))
    }

    fn from_library(lib: Library, abi: Abi) -> MResult<DlAmdSmi> {
        // SAFETY: the type aliases are the C signatures of the named amdsmi functions for all supported ABIs.
        unsafe {
            let init: FnInit = lib.sym("amdsmi_init")?;
            let version: FnVersion = lib.sym("amdsmi_get_lib_version")?;
            let v = match abi {
                Abi::V24 | Abi::V25 => {
                    let mut raw = std::mem::MaybeUninit::<Version24And25>::zeroed();
                    check(version(raw.as_mut_ptr().cast()))?;
                    let r = raw.assume_init();
                    LibVersion { year: Some(r.year), major: r.major, minor: r.minor, release: r.release }
                }
                Abi::V26 => {
                    let mut raw = std::mem::MaybeUninit::<Version26>::zeroed();
                    check(version(raw.as_mut_ptr().cast()))?;
                    let r = raw.assume_init();
                    LibVersion { year: None, major: r.major, minor: r.minor, release: r.release }
                }
            };
            validate_library_version(abi, &v).map_err(MeterError::LibraryNotFound)?;
            check(init(AMDSMI_INIT_AMD_GPUS))?;
            let mut api = DlAmdSmi {
                serialize: needs_call_serialization(abi, &v),
                abi,
                sockets: lib.sym("amdsmi_get_socket_handles")?,
                procs: lib.sym("amdsmi_get_processor_handles")?,
                asic: lib.sym("amdsmi_get_gpu_asic_info")?,
                bdf: lib.sym("amdsmi_get_gpu_device_bdf")?,
                power: lib.sym("amdsmi_get_power_info")?,
                energy: lib.sym("amdsmi_get_energy_count")?,
                status_str: lib.sym("amdsmi_status_code_to_string")?,
                _lib: lib,
                gpus: vec![],
            };
            api.gpus = api.enumerate()?;
            Ok(api)
        }
    }

    pub fn into_shared(self) -> SharedAmd {
        Arc::new(Mutex::new(self))
    }

    fn guard(&self) -> Option<std::sync::MutexGuard<'static, ()>> {
        self.serialize.then(|| CALL_LOCK.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn st(&self, s: u32) -> MResult<()> {
        if s == AMDSMI_STATUS_SUCCESS {
            return Ok(());
        }
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: AMD SMI writes a borrowed pointer to a static string.
        let msg = unsafe {
            (self.status_str)(s, &mut p);
            if p.is_null() {
                format!("status {s}")
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(match s {
            AMDSMI_STATUS_NOT_SUPPORTED => MeterError::Unsupported(msg),
            AMDSMI_STATUS_NO_PERM => MeterError::Permission(msg),
            _ => MeterError::Backend { code: s as i64, message: msg },
        })
    }

    fn enumerate(&self) -> MResult<Vec<H>> {
        let _g = self.guard();
        let mut n = 0u32;
        // SAFETY: first call with a null array asks for the count (AMD SMI convention).
        self.st(unsafe { (self.sockets)(&mut n, std::ptr::null_mut()) })?;
        let mut socks = vec![std::ptr::null_mut(); n as usize];
        self.st(unsafe { (self.sockets)(&mut n, socks.as_mut_ptr()) })?;
        let mut out = Vec::new();
        for s in socks {
            let mut m = 0u32;
            self.st(unsafe { (self.procs)(s, &mut m, std::ptr::null_mut()) })?;
            let mut hs = vec![std::ptr::null_mut(); m as usize];
            self.st(unsafe { (self.procs)(s, &mut m, hs.as_mut_ptr()) })?;
            out.extend(hs);
        }
        Ok(out)
    }

    fn handle(&self, idx: u32) -> MResult<H> {
        self.gpus.get(idx as usize).copied().ok_or_else(|| MeterError::Unsupported(format!("no AMD GPU at index {idx}")))
    }
}

fn check(s: u32) -> MResult<()> {
    if s == AMDSMI_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(MeterError::Backend { code: s as i64, message: "amdsmi call failed".into() })
    }
}

impl AmdSmiApi for DlAmdSmi {
    fn gpu_count(&mut self) -> MResult<u32> {
        Ok(self.gpus.len() as u32)
    }

    fn name(&mut self, idx: u32) -> MResult<String> {
        let h = self.handle(idx)?;
        let _g = self.guard();
        let mut info = std::mem::MaybeUninit::<AsicInfo>::zeroed();
        // SAFETY: the out buffer over-allocates for every ABI.
        self.st(unsafe { (self.asic)(h, info.as_mut_ptr()) })?;
        let info = unsafe { info.assume_init() };
        let bytes: Vec<u8> = info.market_name.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn bdf(&mut self, idx: u32) -> MResult<String> {
        let h = self.handle(idx)?;
        let _g = self.guard();
        let mut raw = 0u64;
        // SAFETY: valid out-pointer for the 64-bit BDF union.
        self.st(unsafe { (self.bdf)(h, &mut raw) })?;
        Ok(format!("{:04x}:{:02x}:{:02x}.{:x}", raw >> 16, (raw >> 8) & 0xff, (raw >> 3) & 0x1f, raw & 0x7))
    }

    fn power_w(&mut self, idx: u32) -> MResult<(u32, u32)> {
        let h = self.handle(idx)?;
        let _g = self.guard();
        // SAFETY: the buffer type matches the loaded library's SONAME.
        unsafe {
            match self.abi {
                Abi::V24 => {
                    let mut i = std::mem::MaybeUninit::<PowerInfo24>::zeroed();
                    self.st((self.power)(h, i.as_mut_ptr().cast()))?;
                    let i = i.assume_init();
                    Ok((i.current_socket_power, i.average_socket_power))
                }
                Abi::V25 => {
                    let mut i = std::mem::MaybeUninit::<PowerInfo25>::zeroed();
                    self.st((self.power)(h, i.as_mut_ptr().cast()))?;
                    let i = i.assume_init();
                    Ok((i.current_socket_power, i.average_socket_power))
                }
                Abi::V26 => {
                    let mut i = std::mem::MaybeUninit::<PowerInfo26>::zeroed();
                    self.st((self.power)(h, i.as_mut_ptr().cast()))?;
                    let i = i.assume_init();
                    Ok((i.current_socket_power, i.average_socket_power))
                }
            }
        }
    }

    fn energy_mj(&mut self, idx: u32) -> MResult<u64> {
        let h = self.handle(idx)?;
        let _g = self.guard();
        let (mut acc, mut res, mut ts) = (0u64, 0f32, 0u64);
        // SAFETY: valid out-pointers.
        self.st(unsafe { (self.energy)(h, &mut acc, &mut res, &mut ts) })?;
        Ok((acc as f64 * res as f64 / 1000.0) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    // Sizes and offsets restate zeusd ffi.rs tests, which take them from amdsmi-abi/<version>/amdsmi_wrapper.py.
    #[test]
    fn struct_layouts() {
        assert_eq!(size_of::<AsicInfo>(), 1024);
        assert_eq!(size_of::<PowerInfo24>(), 68);
        assert_eq!(offset_of!(PowerInfo24, average_socket_power), 4);
        assert_eq!(size_of::<Version24And25>(), 24);
        assert_eq!(offset_of!(Version24And25, major), 4);
        assert_eq!(size_of::<PowerInfo25>(), 40);
        assert_eq!(offset_of!(PowerInfo25, current_socket_power), 8);
        assert_eq!(offset_of!(PowerInfo25, average_socket_power), 12);
        assert_eq!(size_of::<PowerInfo26>(), 192);
        assert_eq!(offset_of!(PowerInfo26, current_socket_power), 8);
        assert_eq!(size_of::<Version26>(), 24);
        assert_eq!(offset_of!(Version26, major), 0);
    }

    fn v(year: Option<u32>, major: u32, minor: u32, release: u32) -> LibVersion {
        LibVersion { year, major, minor, release }
    }

    #[test]
    fn supported_versions_match_their_abis() {
        assert!(validate_library_version(Abi::V24, &v(Some(24), 7, 1, 0)).is_ok());
        assert!(validate_library_version(Abi::V25, &v(Some(25), 25, 4, 0)).is_ok());
        assert!(validate_library_version(Abi::V26, &v(None, 26, 2, 1)).is_ok());
        assert!(validate_library_version(Abi::V25, &v(None, 26, 0, 0)).is_err());
        assert!(validate_library_version(Abi::V24, &v(Some(24), 6, 0, 0)).unwrap_err().contains("oldest supported ROCm is 6.3"));
    }

    #[test]
    fn serialization_follows_library_thread_safety() {
        assert!(needs_call_serialization(Abi::V24, &v(Some(24), 7, 0, 0)));
        assert!(needs_call_serialization(Abi::V25, &v(Some(25), 25, 4, 0)));
        for (maj, min, rel, want) in [(26, 1, 2, true), (26, 2, 0, false), (26, 2, 1, false), (27, 0, 0, false)] {
            assert_eq!(needs_call_serialization(Abi::V26, &v(None, maj, min, rel)), want);
        }
    }

    #[test]
    fn override_restricts_the_search_and_default_orders_abis_newest_first() {
        let c = library_candidates(Some(OsStr::new("/custom")), Some(OsStr::new("/rocm")), &[]);
        assert_eq!(c.len(), 3);
        assert!(c.iter().all(|(_, p)| p.starts_with("/custom")));
        let c = library_candidates(None, Some(OsStr::new("/rocm-x")), &[]);
        assert!(c.iter().all(|(_, p)| p.starts_with("/rocm-x/lib")));
        let c = library_candidates(None, None, &["rocm-6.9.0".into(), "rocm-6.10.0".into(), "other".into()]);
        assert_eq!(c[0], (Abi::V26, PathBuf::from("/opt/rocm/lib/libamd_smi.so.26")));
        assert!(c.iter().any(|(_, p)| p.starts_with("/opt/rocm-6.10.0/lib")));
        assert!(!c.iter().any(|(_, p)| p.starts_with("/opt/rocm-6.9.0/lib")));
        assert_eq!(c.last().unwrap().1, PathBuf::from("libamd_smi.so.24"));
    }

    #[test]
    fn sentinels_and_verdict_bounds() {
        assert!(power_value_is_na(0xFFFF) && power_value_is_na(u32::MAX) && !power_value_is_na(0) && !power_value_is_na(41));
        assert_eq!(counter_verdict(0.0009, 0.0009), CounterVerdict::CannotValidate);
        assert_eq!(counter_verdict(100.0, 100.0), CounterVerdict::Reliable);
        for m in [9.0, 10.0, 1_000.0, 1_001.0] {
            assert_eq!(counter_verdict(100.0, m), CounterVerdict::Unreliable);
        }
    }

    struct FakeAmd {
        power: Vec<(u32, u32)>,
        /// energy mJ gained per `sleep`, per GPU; None = unsupported
        rate_mj: Vec<Option<u64>>,
        energy: std::sync::Arc<Mutex<Vec<u64>>>,
    }

    impl AmdSmiApi for FakeAmd {
        fn gpu_count(&mut self) -> MResult<u32> {
            Ok(self.power.len() as u32)
        }
        fn name(&mut self, i: u32) -> MResult<String> {
            Ok(format!("MI-fake-{i}"))
        }
        fn bdf(&mut self, i: u32) -> MResult<String> {
            Ok(format!("0000:0{i}:00.0"))
        }
        fn power_w(&mut self, i: u32) -> MResult<(u32, u32)> {
            Ok(self.power[i as usize])
        }
        fn energy_mj(&mut self, i: u32) -> MResult<u64> {
            match self.rate_mj[i as usize] {
                Some(_) => Ok(self.energy.lock().unwrap()[i as usize]),
                None => Err(MeterError::Unsupported("no counter".into())),
            }
        }
    }

    #[test]
    fn self_test_trusts_a_counter_that_matches_power_times_time() {
        let energy = Arc::new(Mutex::new(vec![0u64, 0, 0, 0]));
        // 100 W, 100 W, 100 W, power NA. Rates per 0.5 s: 50 000 mJ (correct), 5 000 (10x low), none, 7 000.
        let api = FakeAmd {
            power: vec![(100, 100), (100, 100), (100, 100), (0xFFFF, 0xFFFF)],
            rate_mj: vec![Some(50_000), Some(5_000), None, Some(7_000)],
            energy: energy.clone(),
        };
        let shared: SharedAmd = Arc::new(Mutex::new(api));
        let (mut gpus, skipped) = discover(shared).unwrap();
        assert!(skipped.is_empty() && gpus.len() == 4);
        assert_eq!(gpus[3].info().power_method, None);
        let rates = [Some(50_000u64), Some(5_000), None, Some(7_000)];
        let flags = validate_energy_counters(&mut gpus, 0.5, &|_| {
            let mut e = energy.lock().unwrap();
            for (i, r) in rates.iter().enumerate() {
                e[i] += r.unwrap_or(0);
            }
        })
        .unwrap();
        // GPU1: 5000/50000 = 0.1 is not strictly inside (0.1, 10). GPU3: power NA, cannot validate.
        assert_eq!(flags, vec![true, false, false, false]);
        assert!(gpus[0].info().counter_trusted && gpus[0].info().counter.is_some());
        assert!(gpus[0].read_energy_raw().is_ok());
        assert!(matches!(gpus[1].read_energy_raw(), Err(MeterError::Unsupported(m)) if m.contains("amdsmi#38")));
        assert_eq!(gpus[0].read_power_mw().unwrap(), 100_000);
        assert!(gpus[3].read_power_mw().is_err());
    }

    #[test]
    fn average_power_is_used_when_current_is_na() {
        let api = FakeAmd { power: vec![(0xFFFF, 90)], rate_mj: vec![None], energy: Default::default() };
        let mut g = AmdGpu::open(Arc::new(Mutex::new(api)), 0).unwrap();
        assert_eq!(g.read_power_mw().unwrap(), 90_000);
    }

    #[test]
    fn real_library_is_absent_here_or_loads() {
        match DlAmdSmi::load() {
            Ok(_) => {}
            Err(e) => assert!(matches!(e, MeterError::LibraryNotFound(_) | MeterError::Backend { .. }), "{e}"),
        }
    }
}

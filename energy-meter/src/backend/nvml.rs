//! NVIDIA GPUs through NVML, loaded with dlopen.
//!
//! Rust port, modified, of zeusd `devices/gpu/nvml.rs` and the behaviour of `zeus/device/gpu/nvidia.py`
//! (Apache-2.0, ml-energy/zeus). Changes: no `nvml-wrapper` crate; the handful of NVML entry points are resolved
//! directly (names, constants and the `nvmlFieldValue_t` layout checked against NVIDIA's `nvml.h`); the library is
//! looked up as `libnvidia-ml.so` then `libnvidia-ml.so.1` (zeusd falls back to `.so.1` when the unversioned symlink is
//! missing); the logic sits behind [`NvmlApi`] so it is tested with a fake.
//!
//! Behaviour kept from zeus:
//! - total energy is `nvmlDeviceGetTotalEnergyConsumption` in mJ since driver load; `NOT_SUPPORTED` means pre-Volta,
//!   so the device has no counter and power integration is the fallback;
//! - instantaneous power comes from `nvmlDeviceGetFieldValues(NVML_FI_DEV_POWER_INSTANT)`, scope GPU first, then
//!   MODULE (Grace-Hopper style superchips, where the number includes the CPU: the device is labelled `Scope::Module`);
//! - MIG-enabled GPUs are refused: NVML cannot measure MIG slices.

use super::dl::Library;
use crate::device::{CounterSpec, DeviceInfo, DeviceKind, Method, PowerDevice, Scope, Sharing};
use crate::error::{MResult, MeterError};
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::{Arc, Mutex};

pub const NVML_SUCCESS: i32 = 0;
pub const NVML_ERROR_NOT_SUPPORTED: i32 = 3;
pub const NVML_ERROR_NO_PERMISSION: i32 = 4;
pub const NVML_FI_DEV_POWER_AVERAGE: u32 = 185;
pub const NVML_FI_DEV_POWER_INSTANT: u32 = 186;
pub const NVML_POWER_SCOPE_GPU: u32 = 0;
pub const NVML_POWER_SCOPE_MODULE: u32 = 1;
const NVML_VALUE_TYPE_UNSIGNED_INT: u32 = 1;
const NVML_VALUE_TYPE_UNSIGNED_LONG: u32 = 2;
const NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: u32 = 3;
/// NVIDIA's power-field refresh is at most about 10 Hz (zeusd `main.rs` warning).
pub const NVML_POWER_UPDATE_PERIOD_MS: u32 = 100;

/// `nvmlFieldValue_t` (nvml.h): 40 bytes on LP64.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FieldValue {
    pub field_id: c_uint,
    pub scope_id: c_uint,
    pub timestamp: i64,
    pub latency_usec: i64,
    pub value_type: c_uint,
    pub nvml_return: c_int,
    /// The `nvmlValue_t` union; 8 bytes, read according to `value_type`.
    pub value: u64,
}

impl FieldValue {
    pub fn request(field: u32, scope: u32) -> FieldValue {
        FieldValue { field_id: field, scope_id: scope, timestamp: 0, latency_usec: 0, value_type: 0, nvml_return: 0, value: 0 }
    }

    /// The value as milliwatts, for the unsigned integer value types NVML uses for power fields.
    pub fn as_u32(&self) -> Option<u32> {
        match self.value_type {
            NVML_VALUE_TYPE_UNSIGNED_INT => Some(self.value as u32),
            NVML_VALUE_TYPE_UNSIGNED_LONG | NVML_VALUE_TYPE_UNSIGNED_LONG_LONG => Some(self.value as u32),
            _ => None,
        }
    }
}

/// The NVML calls this crate needs, per device index. Implemented by [`DlNvml`] and by test fakes.
pub trait NvmlApi: Send {
    fn device_count(&mut self) -> MResult<u32>;
    fn name(&mut self, idx: u32) -> MResult<String>;
    fn uuid(&mut self, idx: u32) -> MResult<String>;
    /// `Err(Unsupported)` on pre-Volta GPUs.
    fn total_energy_mj(&mut self, idx: u32) -> MResult<u64>;
    /// `nvmlDeviceGetPowerUsage`, mW.
    fn power_usage_mw(&mut self, idx: u32) -> MResult<u32>;
    /// `nvmlDeviceGetFieldValues` for one field and scope; `Err(Unsupported)` when that scope is not available.
    fn field_power_mw(&mut self, idx: u32, field: u32, scope: u32) -> MResult<u32>;
    fn power_limit_constraints_mw(&mut self, idx: u32) -> MResult<(u32, u32)>;
    fn set_power_limit_mw(&mut self, idx: u32, mw: u32) -> MResult<()>;
    fn mig_enabled(&mut self, idx: u32) -> MResult<bool>;
}

pub type SharedNvml = Arc<Mutex<dyn NvmlApi>>;

/// One NVIDIA GPU as a [`PowerDevice`].
pub struct NvmlGpu {
    api: SharedNvml,
    idx: u32,
    info: DeviceInfo,
    power_scope: Option<(u32, u32)>,
}

fn lock(api: &SharedNvml) -> std::sync::MutexGuard<'_, dyn NvmlApi + 'static> {
    api.lock().unwrap_or_else(|p| p.into_inner())
}

impl NvmlGpu {
    /// Probe device `idx`: refuse MIG, detect the energy counter (Volta+), name and UUID.
    pub fn open(api: SharedNvml, idx: u32) -> MResult<NvmlGpu> {
        let mut g = lock(&api);
        if g.mig_enabled(idx).unwrap_or(false) {
            return Err(MeterError::Unsupported(format!(
                "GPU {idx} has MIG enabled: NVML does not support measuring the power or energy of MIG slices"
            )));
        }
        let name = g.name(idx)?;
        let id = g.uuid(idx).unwrap_or_else(|_| format!("nvml:{idx}"));
        let counter = match g.total_energy_mj(idx) {
            Ok(_) => Some(CounterSpec { unit_uj: 1000, max_raw: None }),
            Err(MeterError::Unsupported(_)) => None,
            Err(e) => return Err(e),
        };
        let max_power_w = g.power_limit_constraints_mw(idx).ok().map(|(_, max)| max as f64 / 1000.0);
        drop(g);
        let info = DeviceInfo {
            id,
            name,
            kind: DeviceKind::Gpu,
            scope: Scope::Gpu,
            sharing: Sharing::Exclusive,
            counter,
            counter_method: Method::NvmlTotalEnergy,
            power_method: Some(Method::NvmlPowerIntegral),
            counter_trusted: true,
            update_period_ms: Some(NVML_POWER_UPDATE_PERIOD_MS),
            max_power_w,
        };
        let mut gpu = NvmlGpu { api, idx, info, power_scope: None };
        // Resolve the power scope now so `info.scope` is honest before any window starts.
        let _ = gpu.read_power_mw();
        Ok(gpu)
    }

    pub fn index(&self) -> u32 {
        self.idx
    }

    /// Probe GPU scope first, then module scope (zeus `_resolve_power_field_scope`).
    fn resolve_scope(&mut self) -> MResult<u32> {
        if let Some((_, s)) = self.power_scope {
            return Ok(s);
        }
        let mut g = lock(&self.api);
        let mut last = None;
        for scope in [NVML_POWER_SCOPE_GPU, NVML_POWER_SCOPE_MODULE] {
            match g.field_power_mw(self.idx, NVML_FI_DEV_POWER_INSTANT, scope) {
                Ok(_) => {
                    self.power_scope = Some((NVML_FI_DEV_POWER_INSTANT, scope));
                    if scope == NVML_POWER_SCOPE_MODULE {
                        self.info.scope = Scope::Module;
                    }
                    return Ok(scope);
                }
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap_or(MeterError::Unsupported("no power scope".into())))
    }
}

impl PowerDevice for NvmlGpu {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn read_energy_raw(&mut self) -> MResult<u64> {
        if self.info.counter.is_none() {
            return Err(MeterError::Unsupported(format!("{}: no total-energy counter (pre-Volta)", self.info.id)));
        }
        lock(&self.api).total_energy_mj(self.idx)
    }

    fn read_power_mw(&mut self) -> MResult<u32> {
        match self.resolve_scope() {
            Ok(scope) => lock(&self.api).field_power_mw(self.idx, NVML_FI_DEV_POWER_INSTANT, scope),
            // Drivers without the field: the older whole-board reading is still a power signal.
            Err(_) => lock(&self.api).power_usage_mw(self.idx),
        }
    }
}

/// Every NVML GPU that can be measured; the second list says why each other index was skipped.
pub fn discover(api: SharedNvml) -> MResult<(Vec<NvmlGpu>, Vec<String>)> {
    let n = lock(&api).device_count()?;
    let (mut ok, mut skipped) = (Vec::new(), Vec::new());
    for i in 0..n {
        match NvmlGpu::open(api.clone(), i) {
            Ok(g) => ok.push(g),
            Err(e) => skipped.push(format!("nvml gpu {i}: {e}")),
        }
    }
    Ok((ok, skipped))
}

// ---- the real library ------------------------------------------------------------------------------------------

type Handle = *mut c_void;
type FnInit = unsafe extern "C" fn() -> c_int;
type FnCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnByIndex = unsafe extern "C" fn(c_uint, *mut Handle) -> c_int;
type FnStr = unsafe extern "C" fn(Handle, *mut c_char, c_uint) -> c_int;
type FnU64 = unsafe extern "C" fn(Handle, *mut c_ulonglong) -> c_int;
type FnU32 = unsafe extern "C" fn(Handle, *mut c_uint) -> c_int;
type FnFields = unsafe extern "C" fn(Handle, c_int, *mut FieldValue) -> c_int;
type FnConstraints = unsafe extern "C" fn(Handle, *mut c_uint, *mut c_uint) -> c_int;
type FnSetLimit = unsafe extern "C" fn(Handle, c_uint) -> c_int;
type FnMig = unsafe extern "C" fn(Handle, *mut c_uint, *mut c_uint) -> c_int;
type FnErr = unsafe extern "C" fn(c_int) -> *const c_char;

/// NVML through dlopen. Required symbols are resolved at load; optional ones (energy, fields, control) become
/// `Unsupported` on drivers that lack them.
pub struct DlNvml {
    _lib: Library,
    count: FnCount,
    by_index: FnByIndex,
    name: FnStr,
    uuid: FnStr,
    power_usage: FnU32,
    energy: Option<FnU64>,
    fields: Option<FnFields>,
    constraints: Option<FnConstraints>,
    set_limit: Option<FnSetLimit>,
    mig: Option<FnMig>,
    err_str: Option<FnErr>,
    handles: Vec<Option<Handle>>,
}

// SAFETY: NVML handles are opaque tokens and NVML is thread-safe; access is serialised by the `Mutex` in `SharedNvml`.
unsafe impl Send for DlNvml {}

impl DlNvml {
    /// Load libnvidia-ml and call `nvmlInit_v2`. `LibraryNotFound` is the normal answer on a machine without NVIDIA.
    pub fn load() -> MResult<DlNvml> {
        let lib = Library::open_any(&["libnvidia-ml.so", "libnvidia-ml.so.1"])?;
        // SAFETY: each type alias above is the C signature of the named symbol in nvml.h.
        unsafe {
            let init: FnInit = lib.sym("nvmlInit_v2")?;
            let st = init();
            if st != NVML_SUCCESS {
                return Err(MeterError::Backend { code: st as i64, message: "nvmlInit_v2 failed".into() });
            }
            Ok(DlNvml {
                count: lib.sym("nvmlDeviceGetCount_v2")?,
                by_index: lib.sym("nvmlDeviceGetHandleByIndex_v2")?,
                name: lib.sym("nvmlDeviceGetName")?,
                uuid: lib.sym("nvmlDeviceGetUUID")?,
                power_usage: lib.sym("nvmlDeviceGetPowerUsage")?,
                energy: lib.sym("nvmlDeviceGetTotalEnergyConsumption").ok(),
                fields: lib.sym("nvmlDeviceGetFieldValues").ok(),
                constraints: lib.sym("nvmlDeviceGetPowerManagementLimitConstraints").ok(),
                set_limit: lib.sym("nvmlDeviceSetPowerManagementLimit").ok(),
                mig: lib.sym("nvmlDeviceGetMigMode").ok(),
                err_str: lib.sym("nvmlErrorString").ok(),
                _lib: lib,
                handles: vec![],
            })
        }
    }

    pub fn into_shared(self) -> SharedNvml {
        Arc::new(Mutex::new(self))
    }

    fn status(&self, st: c_int) -> MResult<()> {
        if st == NVML_SUCCESS {
            return Ok(());
        }
        let message = self
            .err_str
            // SAFETY: nvmlErrorString returns a static NUL-terminated string.
            .map(|f| unsafe { std::ffi::CStr::from_ptr(f(st)).to_string_lossy().into_owned() })
            .unwrap_or_else(|| "nvml error".into());
        Err(match st {
            NVML_ERROR_NOT_SUPPORTED => MeterError::Unsupported(message),
            NVML_ERROR_NO_PERMISSION => MeterError::Permission(message),
            _ => MeterError::Backend { code: st as i64, message },
        })
    }

    fn handle(&mut self, idx: u32) -> MResult<Handle> {
        if self.handles.len() <= idx as usize {
            self.handles.resize(idx as usize + 1, None);
        }
        if let Some(h) = self.handles[idx as usize] {
            return Ok(h);
        }
        let mut h: Handle = std::ptr::null_mut();
        // SAFETY: out-pointer is a valid local.
        let st = unsafe { (self.by_index)(idx, &mut h) };
        self.status(st)?;
        self.handles[idx as usize] = Some(h);
        Ok(h)
    }

    fn string(&mut self, idx: u32, f: FnStr) -> MResult<String> {
        let h = self.handle(idx)?;
        let mut buf = [0 as c_char; 96];
        // SAFETY: buffer length is passed alongside the pointer.
        let st = unsafe { f(h, buf.as_mut_ptr(), buf.len() as c_uint) };
        self.status(st)?;
        let bytes: Vec<u8> = buf.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn missing(what: &str) -> MeterError {
    MeterError::Unsupported(format!("{what}: this libnvidia-ml does not export the function"))
}

impl NvmlApi for DlNvml {
    fn device_count(&mut self) -> MResult<u32> {
        let mut n = 0;
        // SAFETY: valid out-pointer.
        self.status(unsafe { (self.count)(&mut n) })?;
        Ok(n)
    }

    fn name(&mut self, idx: u32) -> MResult<String> {
        let f = self.name;
        self.string(idx, f)
    }

    fn uuid(&mut self, idx: u32) -> MResult<String> {
        let f = self.uuid;
        self.string(idx, f)
    }

    fn total_energy_mj(&mut self, idx: u32) -> MResult<u64> {
        let f = self.energy.ok_or_else(|| missing("nvmlDeviceGetTotalEnergyConsumption"))?;
        let h = self.handle(idx)?;
        let mut v: c_ulonglong = 0;
        // SAFETY: valid handle and out-pointer.
        self.status(unsafe { f(h, &mut v) })?;
        Ok(v)
    }

    fn power_usage_mw(&mut self, idx: u32) -> MResult<u32> {
        let h = self.handle(idx)?;
        let mut v: c_uint = 0;
        // SAFETY: valid handle and out-pointer.
        self.status(unsafe { (self.power_usage)(h, &mut v) })?;
        Ok(v)
    }

    fn field_power_mw(&mut self, idx: u32, field: u32, scope: u32) -> MResult<u32> {
        let f = self.fields.ok_or_else(|| missing("nvmlDeviceGetFieldValues"))?;
        let h = self.handle(idx)?;
        let mut fv = FieldValue::request(field, scope);
        // SAFETY: one element, matching the count passed.
        self.status(unsafe { f(h, 1, &mut fv) })?;
        self.status(fv.nvml_return)?;
        fv.as_u32().ok_or_else(|| MeterError::Backend { code: fv.value_type as i64, message: "unexpected power value type".into() })
    }

    fn power_limit_constraints_mw(&mut self, idx: u32) -> MResult<(u32, u32)> {
        let f = self.constraints.ok_or_else(|| missing("nvmlDeviceGetPowerManagementLimitConstraints"))?;
        let h = self.handle(idx)?;
        let (mut lo, mut hi) = (0, 0);
        // SAFETY: valid handle and out-pointers.
        self.status(unsafe { f(h, &mut lo, &mut hi) })?;
        Ok((lo, hi))
    }

    fn set_power_limit_mw(&mut self, idx: u32, mw: u32) -> MResult<()> {
        let f = self.set_limit.ok_or_else(|| missing("nvmlDeviceSetPowerManagementLimit"))?;
        let h = self.handle(idx)?;
        // SAFETY: valid handle. Needs root / SYS_ADMIN; the status carries the permission error.
        self.status(unsafe { f(h, mw) })
    }

    fn mig_enabled(&mut self, idx: u32) -> MResult<bool> {
        let Some(f) = self.mig else { return Ok(false) };
        let h = self.handle(idx)?;
        let (mut cur, mut pend) = (0, 0);
        // SAFETY: valid handle and out-pointers.
        match self.status(unsafe { f(h, &mut cur, &mut pend) }) {
            Ok(()) => Ok(cur == 1),
            Err(MeterError::Unsupported(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::collections::HashMap;

    /// Scriptable NVML: per-index energy script, supported scopes, MIG flag.
    #[derive(Default)]
    pub struct FakeNvml {
        pub gpus: Vec<FakeGpu>,
    }

    #[derive(Default, Clone)]
    pub struct FakeGpu {
        pub name: String,
        pub energy_mj: Vec<u64>,
        pub energy_supported: bool,
        pub gpu_scope: bool,
        pub module_scope: bool,
        pub power_mw: u32,
        pub mig: bool,
        pub limits_mw: (u32, u32),
        pub set_calls: Vec<u32>,
        pub reads: HashMap<&'static str, usize>,
    }

    impl FakeGpu {
        pub fn volta(name: &str, energy: &[u64]) -> FakeGpu {
            FakeGpu {
                name: name.into(),
                energy_mj: energy.to_vec(),
                energy_supported: true,
                gpu_scope: true,
                power_mw: 200_000,
                limits_mw: (100_000, 250_000),
                ..Default::default()
            }
        }
    }

    impl NvmlApi for FakeNvml {
        fn device_count(&mut self) -> MResult<u32> {
            Ok(self.gpus.len() as u32)
        }
        fn name(&mut self, i: u32) -> MResult<String> {
            Ok(self.gpus[i as usize].name.clone())
        }
        fn uuid(&mut self, i: u32) -> MResult<String> {
            Ok(format!("GPU-fake-{i}"))
        }
        fn total_energy_mj(&mut self, i: u32) -> MResult<u64> {
            let g = &mut self.gpus[i as usize];
            if !g.energy_supported {
                return Err(MeterError::Unsupported("pre-Volta".into()));
            }
            let n = g.reads.entry("e").or_insert(0);
            let v = *g.energy_mj.get(*n).or(g.energy_mj.last()).unwrap();
            *n += 1;
            Ok(v)
        }
        fn power_usage_mw(&mut self, i: u32) -> MResult<u32> {
            Ok(self.gpus[i as usize].power_mw)
        }
        fn field_power_mw(&mut self, i: u32, _f: u32, scope: u32) -> MResult<u32> {
            let g = &self.gpus[i as usize];
            let ok = (scope == NVML_POWER_SCOPE_GPU && g.gpu_scope) || (scope == NVML_POWER_SCOPE_MODULE && g.module_scope);
            if ok {
                Ok(g.power_mw)
            } else {
                Err(MeterError::Unsupported("scope".into()))
            }
        }
        fn power_limit_constraints_mw(&mut self, i: u32) -> MResult<(u32, u32)> {
            Ok(self.gpus[i as usize].limits_mw)
        }
        fn set_power_limit_mw(&mut self, i: u32, mw: u32) -> MResult<()> {
            self.gpus[i as usize].set_calls.push(mw);
            Ok(())
        }
        fn mig_enabled(&mut self, i: u32) -> MResult<bool> {
            Ok(self.gpus[i as usize].mig)
        }
    }

    pub fn shared(gpus: Vec<FakeGpu>) -> SharedNvml {
        Arc::new(Mutex::new(FakeNvml { gpus }))
    }
}

#[cfg(test)]
mod tests {
    use super::fake::*;
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn field_value_layout_matches_nvml_h() {
        // nvml.h: uint,uint,long long,long long,enum,enum,union(8) = 4+4+8+8+4+4+8.
        assert_eq!(size_of::<FieldValue>(), 40);
        assert_eq!(offset_of!(FieldValue, value_type), 24);
        assert_eq!(offset_of!(FieldValue, nvml_return), 28);
        assert_eq!(offset_of!(FieldValue, value), 32);
    }

    #[test]
    fn constants_match_nvml_h() {
        assert_eq!((NVML_FI_DEV_POWER_AVERAGE, NVML_FI_DEV_POWER_INSTANT), (185, 186));
        assert_eq!((NVML_POWER_SCOPE_GPU, NVML_POWER_SCOPE_MODULE), (0, 1));
    }

    #[test]
    fn volta_gpu_has_a_millijoule_counter_and_gpu_scope() {
        let api = shared(vec![FakeGpu::volta("A40", &[0, 1000, 2500])]); // first read is the open-time probe
        let mut g = NvmlGpu::open(api, 0).unwrap();
        assert_eq!(g.info().counter, Some(CounterSpec { unit_uj: 1000, max_raw: None }));
        assert_eq!(g.info().scope, Scope::Gpu);
        assert_eq!(g.info().max_power_w, Some(250.0));
        assert_eq!(g.read_energy_raw().unwrap(), 1000);
        assert_eq!(g.read_energy_raw().unwrap(), 2500);
        assert_eq!(g.read_power_mw().unwrap(), 200_000);
    }

    #[test]
    fn pre_volta_has_no_counter_so_power_integration_is_the_fallback() {
        let mut p = FakeGpu::volta("P100", &[]);
        p.energy_supported = false;
        let mut g = NvmlGpu::open(shared(vec![p]), 0).unwrap();
        assert_eq!(g.info().counter, None);
        assert!(matches!(g.read_energy_raw(), Err(MeterError::Unsupported(_))));
        assert!(g.read_power_mw().is_ok());
    }

    #[test]
    fn grace_hopper_falls_back_to_module_scope_and_says_so() {
        let mut gh = FakeGpu::volta("GH200", &[10]);
        gh.gpu_scope = false;
        gh.module_scope = true;
        let g = NvmlGpu::open(shared(vec![gh]), 0).unwrap();
        assert_eq!(g.info().scope, Scope::Module);
    }

    #[test]
    fn no_field_support_falls_back_to_power_usage() {
        let mut old = FakeGpu::volta("V100", &[10]);
        old.gpu_scope = false;
        old.power_mw = 123_000;
        let mut g = NvmlGpu::open(shared(vec![old]), 0).unwrap();
        assert_eq!(g.read_power_mw().unwrap(), 123_000);
        assert_eq!(g.info().scope, Scope::Gpu);
    }

    #[test]
    fn mig_gpus_are_refused_and_reported_by_discover() {
        let mut mig = FakeGpu::volta("A100", &[1]);
        mig.mig = true;
        let (ok, skipped) = discover(shared(vec![FakeGpu::volta("A40", &[1]), mig])).unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(skipped.len(), 1);
        assert!(skipped[0].contains("MIG"), "{skipped:?}");
    }

    #[test]
    fn real_library_is_absent_here_or_loads() {
        // Hardware-optional: either NVML is genuinely present, or the answer is the honest LibraryNotFound.
        match DlNvml::load() {
            Ok(_) => {}
            Err(e) => assert!(matches!(e, MeterError::LibraryNotFound(_) | MeterError::Backend { .. }), "{e}"),
        }
    }
}

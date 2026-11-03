//! Minimal dlopen wrapper (std only; the symbols come from libc, which std already links).
//!
//! This replaces `libloading` (used by zeusd for AMD SMI) and the loader inside `nvml-wrapper` (used by zeusd for
//! NVML). Same observable behaviour: "None = not present (honest skip)" when the library is missing.

use crate::error::{MResult, MeterError};
use std::ffi::{c_char, c_int, c_void, CStr, CString};

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;

pub struct Library {
    handle: *mut c_void,
    name: String,
}

// SAFETY: a dlopen handle is a process-global token; dlsym/dlclose are thread-safe in glibc and musl.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

#[cfg(unix)]
fn last_error() -> String {
    // SAFETY: dlerror returns null or a NUL-terminated string owned by libc, valid until the next dl* call.
    unsafe {
        let p = dlerror();
        if p.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

impl Library {
    /// Open the first of `names` that loads. The error lists every attempt.
    #[cfg(unix)]
    pub fn open_any(names: &[&str]) -> MResult<Library> {
        let mut errs = Vec::new();
        for n in names {
            let c = CString::new(*n).map_err(|_| MeterError::LibraryNotFound(format!("bad library name {n:?}")))?;
            // SAFETY: c is a valid NUL-terminated string; RTLD_NOW resolves eagerly so failures surface here.
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if h.is_null() {
                errs.push(format!("{n}: {}", last_error()));
            } else {
                return Ok(Library { handle: h, name: n.to_string() });
            }
        }
        Err(MeterError::LibraryNotFound(errs.join("; ")))
    }

    #[cfg(not(unix))]
    pub fn open_any(names: &[&str]) -> MResult<Library> {
        Err(MeterError::LibraryNotFound(format!("dynamic loading is only implemented on unix ({names:?})")))
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Resolve a symbol as a function pointer type `T`.
    ///
    /// # Safety
    /// `T` must be an `unsafe extern "C" fn` type with exactly the C signature of `symbol`, and the library must
    /// outlive every call through the returned pointer.
    #[cfg(unix)]
    pub unsafe fn sym<T: Copy>(&self, symbol: &str) -> MResult<T> {
        assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>(), "sym::<T> needs a function pointer type");
        let c = CString::new(symbol).map_err(|_| MeterError::SymbolNotFound(symbol.to_string()))?;
        let p = dlsym(self.handle, c.as_ptr());
        if p.is_null() {
            return Err(MeterError::SymbolNotFound(format!("{symbol} in {}", self.name)));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }

    #[cfg(not(unix))]
    pub unsafe fn sym<T: Copy>(&self, symbol: &str) -> MResult<T> {
        Err(MeterError::SymbolNotFound(symbol.to_string()))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: handle came from a successful dlopen and is closed once.
        unsafe {
            dlclose(self.handle);
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn missing_library_is_an_honest_error_listing_attempts() {
        match Library::open_any(&["libdefinitely-not-here-1.so", "libdefinitely-not-here-2.so"]) {
            Err(MeterError::LibraryNotFound(m)) => assert!(m.contains("here-1") && m.contains("here-2"), "{m}"),
            _ => panic!("expected LibraryNotFound"),
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn loads_libm_and_calls_a_symbol_proving_the_mechanism() {
        let lib = Library::open_any(&["libnope.so", "libm.so.6"]).expect("libm should exist on linux");
        assert_eq!(lib.name(), "libm.so.6");
        // SAFETY: `fabs` is `double fabs(double)`.
        let f: unsafe extern "C" fn(f64) -> f64 = unsafe { lib.sym("fabs") }.unwrap();
        assert_eq!(unsafe { f(-3.5) }, 3.5);
        let missing: MResult<unsafe extern "C" fn()> = unsafe { lib.sym("no_such_symbol_xyz") };
        assert!(matches!(missing, Err(MeterError::SymbolNotFound(_))));
    }
}

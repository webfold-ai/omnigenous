//! One error type for the crate. Messages name what failed and what to do about it.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeterError {
    /// The vendor library (libnvidia-ml, libamd_smi) is not installed or not loadable. An honest "not present".
    LibraryNotFound(String),
    /// The library loaded but lacks a symbol this crate needs.
    SymbolNotFound(String),
    /// The device or driver does not support the operation (pre-Volta energy counter, MIG, no RAPL).
    Unsupported(String),
    /// The OS refused the read or write (RAPL energy files are root-only since CVE-2020-8694).
    Permission(String),
    /// Filesystem or other I/O failure.
    Io(String),
    /// A vendor library returned a non-success status.
    Backend { code: i64, message: String },
    /// The caller used the API in the wrong order (duplicate window key, unknown window).
    InvalidState(String),
    /// Too few samples or a bad time range for an integral.
    Insufficient(String),
    /// A lease-scoped request was refused. The text says which rule, never anything about other tenants.
    Denied(String),
}

pub type MResult<T> = Result<T, MeterError>;

impl fmt::Display for MeterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeterError::LibraryNotFound(m) => write!(f, "library not found: {m}"),
            MeterError::SymbolNotFound(m) => write!(f, "symbol not found: {m}"),
            MeterError::Unsupported(m) => write!(f, "not supported: {m}"),
            MeterError::Permission(m) => write!(f, "permission denied: {m}"),
            MeterError::Io(m) => write!(f, "i/o error: {m}"),
            MeterError::Backend { code, message } => write!(f, "backend status {code}: {message}"),
            MeterError::InvalidState(m) => write!(f, "invalid state: {m}"),
            MeterError::Insufficient(m) => write!(f, "insufficient data: {m}"),
            MeterError::Denied(m) => write!(f, "denied: {m}"),
        }
    }
}

impl std::error::Error for MeterError {}

impl From<MeterError> for String {
    fn from(e: MeterError) -> String {
        e.to_string()
    }
}

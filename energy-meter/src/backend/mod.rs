//! Hardware backends. Each is a [`crate::PowerDevice`] implementation over a small API trait, so the logic is tested
//! against fakes and the dlopen/sysfs layer is the only part that needs hardware.

pub mod amdsmi;
pub mod dl;
pub mod nvml;
pub mod rapl;

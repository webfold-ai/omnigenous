//! The as-stored Bonsai 2.5-27B DEVICE path (Orca item 523): [`chart`] lays a PrismML PQ2_0
//! tensor out for apeiron's DP4A chart gemv straight off the file's bytes, [`stored`] reads
//! everything else, [`gpu`] (feature `gpu`) is the chain. The CPU as-stored path is the qwen35
//! forward itself (`Proj::pq2`, `ternary_gemv`, `hadamard`).

#[cfg(feature = "gpu")]
pub mod chart;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod stored;

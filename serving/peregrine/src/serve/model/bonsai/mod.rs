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

/// The chunk width on the Bonsai path: the shared `SERVEFOLD_CHUNKED_PREFILL` dial, EXCEPT
/// `auto`. The shared auto rule is sized for a `Model` and, with none in hand, answers `1` -
/// which on this path would turn the chunk ON at the worst width. The measured rows lose at
/// 256 tokens and win at 2K (the fixed `DM32` build is the break-even's cause), so there is no
/// Bonsai auto rule yet: `auto` is ZERO, the sequential path, until one is measured.
#[cfg(feature = "gpu")]
pub(crate) fn chunk() -> usize {
    let auto = std::env::var("SERVEFOLD_CHUNKED_PREFILL")
        .is_ok_and(|s| s.trim() == crate::serve::model::chunk_auto::CHUNK_AUTO);
    if auto {
        0
    } else {
        crate::serve::model::chunked_prefill_chunk()
    }
}

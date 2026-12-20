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
    let dial = std::env::var("SERVEFOLD_CHUNKED_PREFILL").ok();
    chunk_of(
        dial.as_deref(),
        crate::serve::model::chunked_prefill_chunk(),
    )
}

/// The rule itself, pure: `auto` (and an unset dial) is ZERO on this path; a number is that
/// width, as the shared dial already parsed and range-checked it.
#[cfg(feature = "gpu")]
fn chunk_of(dial: Option<&str>, shared: usize) -> usize {
    match dial.map(str::trim) {
        Some(crate::serve::model::chunk_auto::CHUNK_AUTO) | None => 0,
        Some(_) => shared,
    }
}

#[cfg(all(test, feature = "gpu"))]
mod chunk_rule_tests {
    use super::*;

    /// Dial zero is the sequential path, `auto` is zero for this chain, a width is the width.
    #[test]
    fn zero_and_auto_are_the_sequential_path_and_a_width_is_the_width() {
        assert_eq!(chunk_of(Some("0"), 0), 0);
        assert_eq!(chunk_of(None, 0), 0);
        assert_eq!(chunk_of(Some("auto"), 1), 0);
        assert_eq!(chunk_of(Some(" 32 "), 32), 32);
    }
}

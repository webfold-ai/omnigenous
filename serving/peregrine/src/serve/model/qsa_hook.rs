//! The QSA capture hook: the real instrument under the `bench` feature, no-ops otherwise.
//! The serving build calls nothing that allocates or records.

#[cfg(not(feature = "bench"))]
use super::*;

#[cfg(feature = "bench")]
pub(crate) use super::qsa_field::{capture_on, observe_attn, observe_idx};

#[cfg(not(feature = "bench"))]
#[inline(always)]
pub(crate) fn capture_on() -> bool {
    false
}

#[cfg(not(feature = "bench"))]
#[allow(unused_variables)]
pub(crate) fn observe_attn(
    layer: usize, pos: usize, q_pre: &[f64], q: &[f64], k_pre: &[f64], k: &[f64],
    v: &[f64], gate: &[f64], out: &[f64], sel: Option<&[usize]>,
) {
}

#[cfg(not(feature = "bench"))]
#[allow(unused_variables)]
pub(crate) fn observe_idx(
    layer: usize, pos: usize, mixed: &[f64], idx_k: &[f64], ix: &IdxW, c: &Config,
    kept_pools: &[usize], sel: &[usize],
) {
}

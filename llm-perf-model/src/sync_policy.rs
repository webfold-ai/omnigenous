// SPDX-License-Identifier: Apache-2.0
//
// NEW WORK, not from Calculon (report row 7b). Calculon's data-parallel term is a datacentre collective every step; Peregrine,
// DisTrO and DiLoCo-style training synchronise over a wide-area link, either every `h` steps (local SGD) or with a small
// compressed payload every step. This module prices that exchange on a `NetTier` flagged `wan`.
//
//! `SyncPolicy::{Sync, LocalSgd, Distro}` cost.
//!
//! Every formula here is a MODEL, not a measurement (UNVERIFIED against a real Peregrine run):
//! - Local SGD / DiLoCo (Douillard et al. 2023, arXiv 2311.08105): `h` inner steps, then one ring all-reduce of the
//!   parameters (or pseudo-gradient) over the WAN tier. Amortised over `h` steps. With `overlap` the exchange hides behind
//!   the next round's compute (streaming DiLoCo) and only the excess is exposed. The outer optimiser (Nesterov momentum on
//!   the pseudo-gradient) touches the parameters four times in fp32 per round and keeps a global copy and a momentum buffer.
//! - Distro (the repository's `OptimizerDefinition::Distro { compression_topk, compression_chunk, quantize_1bit }`):
//!   per chunk of `chunk` values keep `topk` (index, value) pairs, so the payload is
//!   `ceil(params / chunk) * topk * (idx_bytes + val_bytes)` with `idx_bytes = 2` and `val_bytes = 1/8` when
//!   `quantize_1bit`, else the working dtype. Derived from `CompressDCT::compress` returning `(idx, val)` (distro.rs:345);
//!   the 2-byte index is an ASSUMPTION. Workers all-gather the payloads each step and apply them one step late, so the
//!   exchange overlaps the next step's compute; compress/decompress is three fp32 passes over the local parameters.

use crate::json::Res;
use crate::strategy::{PerfError, SyncPolicy};
use crate::system::{NetOp, SystemSpec};

pub const IDX_BYTES: f64 = 2.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SyncCost {
    /// Seconds added to every step (amortised), after overlap.
    pub exposed_s: f64,
    /// Seconds the WAN link is busy per step (amortised), regardless of overlap.
    pub link_s: f64,
    /// Bytes each rank puts on the wire per step (amortised); Distro counts its own payload once.
    pub payload_bytes: f64,
    /// Extra HBM held by the policy (outer-optimiser state, residual buffers).
    pub extra_mem: f64,
}

/// Wire size of one Distro exchange for `params` local parameters.
pub fn distro_payload_bytes(params: f64, topk: u32, chunk: u32, quantize_1bit: bool, dtype_bytes: f64) -> f64 {
    let val = if quantize_1bit { 1.0 / 8.0 } else { dtype_bytes };
    (params / chunk as f64).ceil() * topk as f64 * (IDX_BYTES + val)
}

/// Cost per step of the policy for `params` parameters on this rank, `dp` replicas, and a local step that takes
/// `step_compute_s` without any synchronisation. `Sync` costs nothing here: its collective is Calculon's DP term.
pub fn sync_cost(
    policy: &SyncPolicy,
    sys: &SystemSpec,
    params: f64,
    dp: u64,
    dtype_bytes: f64,
    step_compute_s: f64,
) -> Result<SyncCost, PerfError> {
    if dp < 2 {
        return Ok(SyncCost::default());
    }
    let mem_pass = |bytes: f64| -> Res<f64> { Ok(bytes / sys.mem1.throughput(bytes)?) };
    let wan = |id: usize| -> Result<&crate::system::NetTier, PerfError> {
        let t = sys.network(id)?;
        if !t.wan {
            return Err(PerfError::Invalid(format!("network tier {id} is not flagged wan; sync policies exchange over a WAN tier")));
        }
        Ok(t)
    };
    match policy {
        SyncPolicy::Sync => Ok(SyncCost::default()),
        SyncPolicy::LocalSgd { h, wan_net, overlap, sync_bytes } => {
            let tier = wan(*wan_net)?;
            let t = tier.time(NetOp::AllReduce, params * sync_bytes, dp);
            let outer = 4.0 * mem_pass(params * 4.0)?;
            let hf = f64::from(*h);
            let exposed_round = if *overlap { (t - hf * step_compute_s).max(0.0) } else { t } + outer;
            Ok(SyncCost { exposed_s: exposed_round / hf, link_s: t / hf, payload_bytes: params * sync_bytes / hf, extra_mem: 8.0 * params })
        }
        SyncPolicy::Distro { topk, chunk, quantize_1bit, wan_net } => {
            let tier = wan(*wan_net)?;
            let payload = distro_payload_bytes(params, *topk, *chunk, *quantize_1bit, dtype_bytes);
            let t = tier.time(NetOp::AllGather, payload * dp as f64, dp);
            let compress = 3.0 * mem_pass(params * 4.0)?;
            Ok(SyncCost { exposed_s: (t - step_compute_s).max(0.0) + compress, link_s: t, payload_bytes: payload, extra_mem: 4.0 * params })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::NetTier;

    fn sys_with_wan(gbps: f64) -> (SystemSpec, usize) {
        let mut s = SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap();
        let id = s.push_tier(NetTier::wan(gbps, 0.05, 1.0, 0.0).unwrap());
        (s, id)
    }

    #[test]
    fn distro_payload_is_the_closed_form() {
        // 1,000,000 params, chunk 64, topk 8: ceil(15625) chunks * 8 * (2 + 2) bytes.
        assert_eq!(distro_payload_bytes(1e6, 8, 64, false, 2.0), 15625.0 * 8.0 * 4.0);
        // 1-bit values: (2 + 1/8) bytes per kept entry.
        assert_eq!(distro_payload_bytes(1e6, 8, 64, true, 2.0), 15625.0 * 8.0 * 2.125);
        assert_eq!(distro_payload_bytes(65.0, 1, 64, false, 2.0), 2.0 * 1.0 * 4.0, "partial chunk rounds up");
    }

    #[test]
    fn local_sgd_amortises_over_h_and_overlap_hides_it() {
        let (s, w) = sys_with_wan(1.0);
        let p = 1e9;
        let mk = |h, overlap| SyncPolicy::LocalSgd { h, wan_net: w, overlap, sync_bytes: 2.0 };
        let c1 = sync_cost(&mk(1, false), &s, p, 4, 2.0, 1.0).unwrap();
        let c100 = sync_cost(&mk(100, false), &s, p, 4, 2.0, 1.0).unwrap();
        // The collective itself divides by h; the outer step is amortised the same way, so the whole thing is ~1/h.
        assert!((c100.exposed_s * 100.0 - c1.exposed_s).abs() < 1e-9);
        assert!(c1.link_s > 2.0 * p * 2.0 * 0.75 / 1e9 - 1e-6, "ring all-reduce of 2 GB at 1 GB/s on 4 ranks");
        let ov = sync_cost(&mk(100, true), &s, p, 4, 2.0, 1.0).unwrap();
        assert!(ov.exposed_s < c100.exposed_s, "100 s of local compute hides a ~3 s exchange");
        assert_eq!(ov.link_s, c100.link_s, "the link is busy the same either way");
        assert_eq!(c1.extra_mem, 8.0 * p);
    }

    #[test]
    fn distro_beats_sync_on_a_slow_link_and_needs_a_wan_tier() {
        let (s, w) = sys_with_wan(0.1);
        let d = SyncPolicy::Distro { topk: 8, chunk: 64, quantize_1bit: true, wan_net: w };
        let c = sync_cost(&d, &s, 1e9, 8, 2.0, 5.0).unwrap();
        let dense = SyncPolicy::LocalSgd { h: 1, wan_net: w, overlap: false, sync_bytes: 2.0 };
        let cd = sync_cost(&dense, &s, 1e9, 8, 2.0, 5.0).unwrap();
        assert!(c.payload_bytes < cd.payload_bytes / 5.0 && c.exposed_s < cd.exposed_s);
        let bad = SyncPolicy::Distro { topk: 8, chunk: 64, quantize_1bit: false, wan_net: 0 };
        assert!(sync_cost(&bad, &s, 1e9, 8, 2.0, 5.0).is_err(), "tier 0 is NVLink, not WAN");
        assert_eq!(sync_cost(&d, &s, 1e9, 1, 2.0, 5.0).unwrap(), SyncCost::default(), "one replica has nothing to exchange");
    }
}

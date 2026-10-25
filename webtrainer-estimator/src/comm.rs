//! Collective-communication model: group placement, an analytic alpha-beta prior, and the bucketed ZeRO-1 costs.
//!
//! Method: Zhang et al., arXiv:2509.22832, Section III-C and Eq. 7 (DP all-reduce / all-gather terms).
//! Logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT): `Estimator/predictor.py`
//! (`mp_allreduce`, `dp_allreduce`, `dp_allgather`, `pp_p2p` group placement) and `mml_3d_prediction.py`
//! (`dp_allreduce_cost`, `dp_allgather_cost` bucket loops). Rust port, modified.
//!
//! Finding from reading upstream: `layer_input_to_predictor_input.allreduce_*` (ring-step features) is NOT used by the
//! predictor path; `rebuild_nccl_model` trains on the raw `shape` (and nodes, GPUs-per-node for pooled models). The ring
//! structure here lives in the analytic prior instead.
//!
//! The alpha-beta prior is not upstream. `Fabric` presets are UNVERIFIED (see each).

use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coll {
    /// Tensor-parallel all-reduce of `b*l*dim` fp16 elements (upstream `allreduce_fp16`).
    MpAllReduce,
    /// Data-parallel gradient all-reduce (`allreduce_large_fp16`).
    DpAllReduce,
    /// ZeRO-1 parameter all-gather; the element count is the per-rank shard (`allgather_large_fp16`).
    DpAllGather,
    /// Pipeline point-to-point send (`p2p_fp16`).
    P2p,
}

impl Coll {
    /// Upstream sample-file function name.
    pub fn function(self) -> &'static str {
        match self {
            Coll::MpAllReduce => "allreduce",
            Coll::DpAllReduce => "allreduce_large",
            Coll::DpAllGather => "allgather_large",
            Coll::P2p => "p2p",
        }
    }
}

/// `(nodes, gpus_per_node)` of the process group a collective runs over.
pub type Group = (u64, u64);

/// Upstream `Predictor.mp_allreduce` placement.
pub fn mp_group(mp: u64, gpn: u64) -> Group {
    let g = if mp / gpn == 0 { mp } else { gpn };
    let nodes = if mp / g == 0 { 1 } else { mp / g };
    (nodes, g)
}

/// Upstream `Predictor.dp_allreduce` / `dp_allgather` placement: tensor-parallel ranks fill a node first, data-parallel
/// ranks take what is left.
pub fn dp_group(mp: u64, dp: u64, gpn: u64) -> Group {
    let g = if gpn / mp == 0 { 1 } else { gpn / mp };
    let nodes = if dp / g == 0 { 1 } else { dp / g };
    (nodes, g)
}

/// Upstream `Predictor.pp_p2p` placement: two nodes x one GPU when the job spans nodes, else one node x two GPUs.
pub fn p2p_group(mp: u64, dp: u64, pp: u64, gpn: u64) -> Group {
    if mp * dp * pp >= gpn {
        (2, 1)
    } else {
        (1, 2)
    }
}

/// One link tier: latency per step and per-GPU one-direction bandwidth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier {
    pub alpha_us: f64,
    pub gbps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fabric {
    pub name: String,
    pub gpus_per_node: u64,
    pub intra: Tier,
    pub inter: Tier,
    /// Relative run-to-run spread of the average over the minimum, from paper Table VIII (Perlmutter 0.16-0.8%,
    /// Vista 5.2-108%): the share added to the upper band for "what a bill sees" rather than "the best batch".
    pub jitter: f64,
}

impl Fabric {
    /// A 4xA100 node with NVLink and a slow inter-node link, with bandwidths DERIVED from single upstream rows
    /// (results CSV: dp_allreduce 908,869,632 fp16 elements over 2 GPUs in 24,404.5 us -> 74.5 GB/s bus bandwidth;
    /// pp_p2p 33,554,432 elements in 23,223.4 us -> 2.89 GB/s). Alphas are guesses. UNVERIFIED as hardware facts.
    pub fn perlmutter_like() -> Fabric {
        Fabric {
            name: "perlmutter-like".into(),
            gpus_per_node: 4,
            intra: Tier { alpha_us: 15.0, gbps: 74.5 },
            inter: Tier { alpha_us: 40.0, gbps: 2.89 },
            jitter: 0.01,
        }
    }

    /// 8 GPUs per node, NVLink-class intra, 400 Gb/s class inter. Vendor-class round numbers, UNVERIFIED.
    pub fn nvlink_ib() -> Fabric {
        Fabric {
            name: "nvlink-ib".into(),
            gpus_per_node: 8,
            intra: Tier { alpha_us: 10.0, gbps: 300.0 },
            inter: Tier { alpha_us: 25.0, gbps: 40.0 },
            jitter: 0.05,
        }
    }

    /// One GPU per node over a 25 GbE class link. Round numbers, UNVERIFIED. Jitter 0.21 = median of paper Table VIII Vista column.
    pub fn ethernet_25g() -> Fabric {
        Fabric {
            name: "ethernet-25g".into(),
            gpus_per_node: 1,
            intra: Tier { alpha_us: 10.0, gbps: 300.0 },
            inter: Tier { alpha_us: 80.0, gbps: 2.5 },
            jitter: 0.21,
        }
    }

    pub fn preset(name: &str) -> Res<Fabric> {
        match name {
            "perlmutter-like" => Ok(Fabric::perlmutter_like()),
            "nvlink-ib" => Ok(Fabric::nvlink_ib()),
            "ethernet-25g" => Ok(Fabric::ethernet_25g()),
            other => Err(format!("fabric preset '{other}' is not known (perlmutter-like, nvlink-ib, ethernet-25g)")),
        }
    }

    pub fn preset_names() -> [&'static str; 3] {
        ["perlmutter-like", "nvlink-ib", "ethernet-25g"]
    }

    pub fn validate(&self) -> Res<()> {
        for (n, v) in [("intra.gbps", self.intra.gbps), ("inter.gbps", self.inter.gbps)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("fabric {}: {n} must be finite and > 0", self.name));
            }
        }
        if self.gpus_per_node == 0
            || !(self.jitter.is_finite() && self.jitter >= 0.0)
            || self.intra.alpha_us < 0.0
            || self.inter.alpha_us < 0.0
        {
            return Err(format!("fabric {}: gpus_per_node > 0, jitter >= 0, alphas >= 0 required", self.name));
        }
        Ok(())
    }
}

/// Alpha-beta time in microseconds for `elems` fp16 elements (ring algorithms; `elems` is per-rank for all-gather).
/// A group of one rank costs nothing. Ring all-reduce: `2(n-1)/n * B / bw + 2(n-1) alpha`; ring all-gather:
/// `(n-1) B / bw + (n-1) alpha`; p2p: `B / bw + alpha`. The slowest tier the group crosses sets the bandwidth.
pub fn analytic_us(f: &Fabric, c: Coll, elems: u64, g: Group) -> f64 {
    let n = (g.0 * g.1) as f64;
    let bytes = 2.0 * elems as f64;
    let tier = if g.0 > 1 { f.inter } else { f.intra };
    let bw = tier.gbps * 1e9;
    let t = match c {
        Coll::MpAllReduce | Coll::DpAllReduce => {
            if n <= 1.0 {
                return 0.0;
            }
            2.0 * (n - 1.0) / n * bytes / bw + 2.0 * (n - 1.0) * tier.alpha_us * 1e-6
        }
        Coll::DpAllGather => {
            if n <= 1.0 {
                return 0.0;
            }
            (n - 1.0) * bytes / bw + (n - 1.0) * tier.alpha_us * 1e-6
        }
        Coll::P2p => bytes / bw + tier.alpha_us * 1e-6,
    };
    t * 1e6
}

/// Upstream `dp_allreduce_cost`: the gradient all-reduce in chunks of `bucket` elements (`comm_bucket`), summed.
/// `cost(elems)` prices one chunk. Zero parameters cost nothing (upstream loops `while remaining > 0`).
pub fn bucketed_allreduce(params: u64, bucket: u64, mut cost: impl FnMut(u64) -> Res<f64>) -> Res<f64> {
    bucketed(params, bucket, &mut cost)
}

/// Upstream `dp_allgather_cost`: all-gather of the `params // dp` shard, bucketed the same way.
pub fn bucketed_allgather(params: u64, dp: u64, bucket: u64, mut cost: impl FnMut(u64) -> Res<f64>) -> Res<f64> {
    if dp == 0 {
        return Err("bucketed_allgather: dp must be > 0".into());
    }
    bucketed(params / dp, bucket, &mut cost)
}

fn bucketed(total: u64, bucket: u64, cost: &mut dyn FnMut(u64) -> Res<f64>) -> Res<f64> {
    if bucket == 0 {
        return Err("comm bucket must be > 0".into());
    }
    let mut left = total;
    let mut sum = 0.0;
    while left > 0 {
        let chunk = left.min(bucket);
        sum += cost(chunk)?;
        left -= chunk;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_placement_matches_the_shipped_example() {
        // Upstream llemma_7b_4_2_2_P config: pp=4 mp=2 dp=2, 4 GPUs/node. The shipped nccl data it used:
        // allreduce_fp16_1_2 (mp), allreduce_large_fp16_1_2 / allgather_large_fp16_1_2 (dp), p2p_fp16_2_1 (pp).
        assert_eq!(mp_group(2, 4), (1, 2));
        assert_eq!(dp_group(2, 2, 4), (1, 2));
        assert_eq!(p2p_group(2, 2, 4, 4), (2, 1));
        // Vista (1 GPU per node), same job: every group is across nodes.
        assert_eq!(mp_group(2, 1), (2, 1));
        assert_eq!(dp_group(2, 2, 1), (2, 1));
        assert_eq!(mp_group(8, 4), (2, 4));
        assert_eq!(p2p_group(1, 1, 2, 8), (1, 2));
    }

    #[test]
    fn bucket_loop_sums_chunks_exactly() {
        let mut chunks = vec![];
        let t = bucketed_allreduce(2_500, 1_000, |e| {
            chunks.push(e);
            Ok(e as f64)
        })
        .unwrap();
        assert_eq!(chunks, vec![1000, 1000, 500]);
        assert_eq!(t, 2500.0);
        assert_eq!(bucketed_allreduce(0, 1000, |_| Ok(1.0)).unwrap(), 0.0);
        assert_eq!(bucketed_allgather(1_000, 4, 100, |e| Ok(e as f64)).unwrap(), 250.0);
        assert!(bucketed_allreduce(5, 0, |_| Ok(1.0)).is_err());
        assert!(bucketed_allgather(5, 0, 10, |_| Ok(1.0)).is_err());
        assert!(bucketed_allreduce(5, 2, |_| Err("boom".into())).is_err());
    }

    #[test]
    fn alpha_beta_is_monotone_and_zero_for_one_rank() {
        let f = Fabric::nvlink_ib();
        assert_eq!(analytic_us(&f, Coll::DpAllReduce, 1 << 20, (1, 1)), 0.0);
        let small = analytic_us(&f, Coll::DpAllReduce, 1 << 20, (1, 8));
        let big = analytic_us(&f, Coll::DpAllReduce, 1 << 24, (1, 8));
        assert!(small < big);
        // more bandwidth never slows a collective
        let mut fast = f.clone();
        fast.intra.gbps *= 2.0;
        assert!(analytic_us(&fast, Coll::DpAllReduce, 1 << 24, (1, 8)) < big);
        // crossing nodes is slower than staying inside one
        assert!(analytic_us(&f, Coll::DpAllReduce, 1 << 24, (2, 4)) > analytic_us(&f, Coll::DpAllReduce, 1 << 24, (1, 8)));
    }

    #[test]
    fn perlmutter_like_reproduces_the_rows_it_was_derived_from() {
        // Provenance: the two upstream rows named in `perlmutter_like` (results CSV). Reproducing them checks the algebra only.
        let f = Fabric::perlmutter_like();
        let ar = analytic_us(&f, Coll::DpAllReduce, 908_869_632, (1, 2));
        assert!((ar / 24_404.5 - 1.0).abs() < 0.02, "{ar}");
        let p2p = analytic_us(&f, Coll::P2p, 33_554_432, (2, 1));
        assert!((p2p / 23_223.4 - 1.0).abs() < 0.02, "{p2p}");
    }

    #[test]
    fn presets_validate() {
        for n in Fabric::preset_names() {
            Fabric::preset(n).unwrap().validate().unwrap();
        }
        assert!(Fabric::preset("x").is_err());
        let mut b = Fabric::nvlink_ib();
        b.inter.gbps = 0.0;
        assert!(b.validate().is_err());
    }
}

//! Analytic compute-time prior: a roofline per operator, used when no sampled regressors exist for a GPU.
//!
//! This is NOT in upstream (upstream has only regressors, so it cannot say anything about a GPU it has not sampled).
//! Method: `time = max(flops / (peak * eta_cmp), bytes / (hbm * eta_mem)) + launch`, the same shape as
//! `webtrainer-harness/src/costmodel.rs::roofline_ceiling_seconds`, with per-class efficiencies.
//!
//! UNVERIFIED inputs, all of them: (1) GPU datasheet numbers below are from memory of vendor figures and must be
//! re-checked before anyone is billed on them; (2) the efficiency and "extra memory pass" factors are fitted by eye to the
//! single A100 rows in upstream's shipped `results/llemma_7b_4_2_2_P.csv` (see the sanity test), so they describe
//! PyTorch eager-mode kernels on one A100 and nothing else. Every estimate that uses this module says so in its
//! assumptions and carries a wide band.

use crate::Res;

#[derive(Clone, Debug, PartialEq)]
pub struct Gpu {
    pub name: String,
    /// Dense fp16/bf16 tensor-core peak, TFLOP/s. UNVERIFIED datasheet value.
    pub tflops_fp16: f64,
    /// HBM bandwidth, GB/s. UNVERIFIED datasheet value.
    pub hbm_gbps: f64,
    /// HBM capacity, GiB-as-GB (decimal GB x 1e9 bytes). UNVERIFIED datasheet value.
    pub hbm_gb: f64,
    /// Per-kernel launch overhead, microseconds. A guess.
    pub launch_us: f64,
}

impl Gpu {
    pub fn preset(name: &str) -> Res<Gpu> {
        let (n, t, b, c) = match name {
            // The 80 GB SXM A100 that upstream's Perlmutter data was sampled on (NVIDIAA100-SXM4-80GB).
            "a100-80gb" => ("a100-80gb", 312.0, 2039.0, 80.0),
            "h100-sxm" => ("h100-sxm", 989.0, 3350.0, 80.0),
            // The GH200 node upstream's Vista data came from; the report notes 96/120 GB ambiguity (UNVERIFIED).
            "gh200" => ("gh200", 989.0, 4000.0, 96.0),
            other => return Err(format!("gpu preset '{other}' is not known (a100-80gb, h100-sxm, gh200)")),
        };
        Ok(Gpu { name: n.into(), tflops_fp16: t, hbm_gbps: b, hbm_gb: c, launch_us: 5.0 })
    }

    pub fn preset_names() -> [&'static str; 3] {
        ["a100-80gb", "h100-sxm", "gh200"]
    }

    pub fn validate(&self) -> Res<()> {
        for (n, v) in [("tflops_fp16", self.tflops_fp16), ("hbm_gbps", self.hbm_gbps), ("hbm_gb", self.hbm_gb)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("gpu {}: {n} must be finite and > 0", self.name));
            }
        }
        if !(self.launch_us.is_finite() && self.launch_us >= 0.0) {
            return Err(format!("gpu {}: launch_us must be finite and >= 0", self.name));
        }
        Ok(())
    }

    pub fn hbm_bytes(&self) -> u64 {
        (self.hbm_gb * 1e9) as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prop {
    Fwd,
    Bwd,
}

impl Prop {
    pub fn label(self) -> &'static str {
        match self {
            Prop::Fwd => "fwd",
            Prop::Bwd => "bwd",
        }
    }
}

const ETA_GEMM: f64 = 0.75;
const ETA_ATTN: f64 = 0.30;
const ETA_MEM: f64 = 0.70;
const BYTES: f64 = 2.0; // fp16

/// Memory passes of an elementwise-class operator relative to one read + one write of its tensor, fwd and bwd.
/// Derived from single upstream rows (A100, mp=2 b=4 l=4096 dim=4096): UNVERIFIED beyond that point.
fn passes(op: &str) -> (f64, f64) {
    match op {
        "RMSlayernorm" | "layernorm" => (6.0, 28.0),
        "RoPE" => (11.0, 28.0),
        "gelu" => (1.0, 1.35),
        "res_add" => (1.0, 1.0),
        "parallel_cross_entropy_128" => (8.7, 2.8),
        "embedding" => (1.0, 2.2),
        _ => (2.0, 3.0),
    }
}

fn prod(f: &[f64]) -> f64 {
    f.iter().product()
}

/// Operator time in microseconds from its regressor features (see `ops::features`).
pub fn analytic_op_us(gpu: &Gpu, op: &str, prop: Prop, f: &[f64]) -> Res<f64> {
    let peak = gpu.tflops_fp16 * 1e12;
    let bw = gpu.hbm_gbps * 1e9;
    let (flops, gemm_eta, bytes) = match op {
        "linear1" | "linear2" | "linear3" | "linear4" | "linear_final" => {
            let (m, k, n) = (f[0], f[1], f[2]);
            let fl = 2.0 * m * k * n;
            let by = BYTES * (m * k + k * n + m * n);
            match prop {
                Prop::Fwd => (fl, ETA_GEMM, by),
                Prop::Bwd => (2.0 * fl, ETA_GEMM, 2.0 * by),
            }
        }
        "baddbmm" | "bmm" => {
            let (h, m, k, n) = (f[0], f[1], f[2], f[3]);
            let fl = 2.0 * h * m * k * n;
            let by = BYTES * h * (m * k + k * n + m * n);
            match prop {
                Prop::Fwd => (fl, ETA_GEMM, by),
                Prop::Bwd => (2.0 * fl, ETA_GEMM, 2.0 * by),
            }
        }
        "flash_atten" => {
            // [b, l, heads/mp, head_dim]; causal: half of 4 b l^2 h d.
            let (b, l, h, d) = (f[0], f[1], f[2], f[3]);
            let fl = 2.0 * b * l * l * h * d;
            let by = BYTES * 4.0 * b * l * h * d;
            match prop {
                Prop::Fwd => (fl, ETA_ATTN, by),
                Prop::Bwd => (3.0 * fl, ETA_ATTN, 2.5 * by),
            }
        }
        _ => {
            let elems = match op {
                "embedding" => f[0] * f[2],
                "optimizer" | "firstStage_optimizer" | "middleStage_optimizer" | "lastStage_optimizer" => {
                    return Err(format!("analytic_op_us: '{op}' is priced by analytic_optimizer_us"))
                }
                "RMSlayernorm"
                | "layernorm"
                | "res_add"
                | "gelu"
                | "RoPE"
                | "parallel_cross_entropy_128"
                | "softmax"
                | "ScaledUpperTriangMaskedSoftmax"
                | "fillmask" => prod(f),
                other => return Err(format!("analytic_op_us: operator '{other}' is not known")),
            };
            let (pf, pb) = passes(op);
            let p = if prop == Prop::Fwd { pf } else { pb };
            (0.0, 1.0, 2.0 * BYTES * elems * p)
        }
    };
    let t = (flops / (peak * gemm_eta)).max(bytes / (bw * ETA_MEM));
    Ok(t * 1e6 + gpu.launch_us)
}

/// Mixed-precision FusedAdam step over `params` parameters: reads grad(2) + master(4) + m(4) + v(4), writes
/// master(4) + m(4) + v(4) + weight(2) = 28 B per parameter at 55% of HBM bandwidth. UNVERIFIED; fitted to one upstream
/// row (`firstStage_optimizer`, 908,869,632 params, 23,469 us on A100). Microseconds.
pub fn analytic_optimizer_us(gpu: &Gpu, params: u64) -> f64 {
    28.0 * params as f64 / (gpu.hbm_gbps * 1e9 * 0.55) * 1e6 + gpu.launch_us
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{features, layer_input, EncCfg};

    fn us(op: &str, p: Prop) -> f64 {
        let c = EncCfg { mp: 2.0, b: 4.0, h: 32.0, l: 4096.0, dim: 4096.0 };
        analytic_op_us(&Gpu::preset("a100-80gb").unwrap(), op, p, &features(op, &layer_input(op, &c).unwrap(), 50257.0).unwrap()).unwrap()
    }

    #[test]
    fn prior_lands_within_a_factor_of_the_shipped_a100_rows() {
        // Provenance: upstream tests/fixtures/dte/results/llemma_7b_4_2_2_P.csv (A100 regressor outputs, microseconds).
        // The prior was fitted to these same rows, so this checks the code, not the model (UNVERIFIED as a predictor).
        for (op, p, upstream) in [
            ("linear1", Prop::Fwd, 3275.2),
            ("linear1", Prop::Bwd, 5941.0),
            ("linear3", Prop::Fwd, 4279.1),
            ("linear4", Prop::Bwd, 7531.6),
            ("linear_final", Prop::Fwd, 13239.9),
            ("flash_atten", Prop::Fwd, 2751.9),
            ("flash_atten", Prop::Bwd, 8597.8),
            ("gelu", Prop::Fwd, 366.3),
            ("res_add", Prop::Fwd, 231.9),
            ("RMSlayernorm", Prop::Bwd, 3904.7),
        ] {
            let r = us(op, p) / upstream;
            assert!((0.7..1.4).contains(&r), "{op} {}: analytic/upstream = {r}", p.label());
        }
        let g = Gpu::preset("a100-80gb").unwrap();
        let r = analytic_optimizer_us(&g, 908_869_632) / 23_469.25;
        assert!((0.9..1.1).contains(&r), "optimizer ratio {r}");
    }

    #[test]
    fn faster_gpu_is_never_slower_and_bad_inputs_are_errors() {
        let c = EncCfg { mp: 2.0, b: 4.0, h: 32.0, l: 4096.0, dim: 4096.0 };
        let f = features("linear1", &layer_input("linear1", &c).unwrap(), 50257.0).unwrap();
        let a = analytic_op_us(&Gpu::preset("a100-80gb").unwrap(), "linear1", Prop::Fwd, &f).unwrap();
        let h = analytic_op_us(&Gpu::preset("h100-sxm").unwrap(), "linear1", Prop::Fwd, &f).unwrap();
        assert!(h < a);
        assert!(analytic_op_us(&Gpu::preset("a100-80gb").unwrap(), "nope", Prop::Fwd, &f).is_err());
        assert!(analytic_op_us(&Gpu::preset("a100-80gb").unwrap(), "firstStage_optimizer", Prop::Fwd, &f).is_err());
        assert!(Gpu::preset("nope").is_err());
        let mut bad = Gpu::preset("gh200").unwrap();
        bad.hbm_gbps = 0.0;
        assert!(bad.validate().is_err());
    }
}

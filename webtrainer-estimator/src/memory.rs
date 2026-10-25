//! Per-GPU memory model. NOT in upstream (the report: upstream "models time only"); the paper cites memory estimation
//! as prior work it does not attempt. Everything here is recreated from two primary sources read for this crate:
//!
//! * Rajbhandari et al., ZeRO, arXiv:1910.02054, Section 3.1 / Table 1 (read from the arXiv PDF text): with
//!   `Psi` parameters, `K = 12` optimizer bytes per parameter (mixed-precision Adam) and `Nd` data-parallel ranks, model
//!   states take `(2 + 2 + K) Psi` (baseline), `2Psi + 2Psi + K Psi/Nd` (stage 1), `2Psi + (2 + K) Psi/Nd` (stage 2),
//!   `(2 + 2 + K) Psi / Nd` (stage 3).
//! * Korthikanti et al., arXiv:2205.05198, Section 4 (read from the arXiv PDF text): activation bytes per layer
//!   `s b h (34 + 5 a s / h)` (Eq. 1), `s b h (10 + 24/t + 5 a s/(h t))` with t-way tensor parallelism (Eq. 2),
//!   `s b h / t * (34 + 5 a s / h)` with sequence parallelism (Eq. 4), `s b h (34 + 5 a s/h)` ... `/t` per layer in
//!   Eq. 5 for the first pipeline stage; full recompute keeps `2 s b h` per layer; logits in fp32 `4 s b v / t`.
//!
//! UNVERIFIED: the in-flight micro-batch counts (1F1B: `p - stage`), the fixed context/NCCL allowance, and the
//! fragmentation band are my assumptions, not sourced numbers. The estimate's assumptions say so.

use crate::model::{stage_layout, stage_params, Arch};
use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharding {
    /// Replicated states.
    Ddp,
    /// ZeRO stage 1: optimizer states sharded (what upstream's data was taken with: DeeperSpeed ZeRO-1).
    Zero1,
    Zero2,
    Zero3,
}

impl Sharding {
    pub fn parse(s: &str) -> Res<Sharding> {
        match s {
            "ddp" => Ok(Sharding::Ddp),
            "zero1" => Ok(Sharding::Zero1),
            "zero2" => Ok(Sharding::Zero2),
            "zero3" | "fsdp" => Ok(Sharding::Zero3),
            other => Err(format!("sharding '{other}' is not known (ddp, zero1, zero2, zero3)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recompute {
    None,
    /// Korthikanti selective: drop the attention score tensors only.
    Selective,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InFlight {
    /// 1F1B: stage `i` of `p` holds `min(m, p - i)` micro-batches.
    OneF1B,
    /// All forwards first: every stage holds `m`.
    GPipe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemJob {
    pub arch: Arch,
    pub pp: u64,
    pub mp: u64,
    pub dp: u64,
    pub micro_batch: u64,
    pub micro_batches: u64,
    pub sequence_parallel: bool,
    pub recompute: Recompute,
    pub sharding: Sharding,
    pub in_flight: InFlight,
    /// Optimizer bytes per parameter (`K`; 12 for fp32 master + two Adam moments).
    pub optimizer_bytes: u64,
}

/// Bytes on one GPU of one pipeline stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageMem {
    pub weights: u64,
    pub grads: u64,
    pub optimizer: u64,
    pub activations: u64,
    pub logits: u64,
    /// CUDA context + NCCL buffers allowance.
    pub fixed: u64,
}

pub const FIXED_BYTES: u64 = 1_500_000_000;
const FRAG_P50: f64 = 1.10;
const FRAG_HI: f64 = 1.25;

impl StageMem {
    /// Sum without any fragmentation allowance (a floor).
    pub fn floor(&self) -> u64 {
        self.weights + self.grads + self.optimizer + self.activations + self.logits + self.fixed
    }

    /// (lo, p50, hi): floor, floor with 10% allocator slack on the dynamic parts, 25% slack.
    pub fn band(&self) -> (u64, u64, u64) {
        let dynamic = (self.floor() - self.fixed) as f64;
        (self.floor(), self.fixed + (dynamic * FRAG_P50) as u64, self.fixed + (dynamic * FRAG_HI) as u64)
    }
}

/// ZeRO model-state bytes for `psi` parameters (Table 1 formulas), no activations.
pub fn model_states(psi: u64, dp: u64, sharding: Sharding, k: u64) -> (u64, u64, u64) {
    let (w, g, o) = (2 * psi, 2 * psi, k * psi);
    let d = dp.max(1);
    match sharding {
        Sharding::Ddp => (w, g, o),
        Sharding::Zero1 => (w, g, o / d),
        Sharding::Zero2 => (w, g / d, o / d),
        Sharding::Zero3 => (w / d, g / d, o / d),
    }
}

/// Activation bytes of one layer for one micro-batch (Korthikanti Eq. 1, 2, 4). Flash attention removes the `5as/h`
/// score-tensor term (they are never materialised), which equals selective recompute of attention.
pub fn layer_activation_bytes(a: &Arch, b: u64, mp: u64, sp: bool, rc: Recompute) -> f64 {
    let (s, h, heads, t) = (a.seq as f64, a.hidden as f64, a.heads as f64, mp as f64);
    let sbh = s * b as f64 * h;
    let attn = if a.flash_attention || rc == Recompute::Selective { 0.0 } else { 5.0 * heads * s / h };
    match rc {
        Recompute::Full => {
            // Only the layer input is kept; with sequence parallelism it is split over t.
            2.0 * sbh / if sp { t } else { 1.0 }
        }
        _ => {
            if sp {
                sbh / t * (34.0 + attn)
            } else {
                sbh * (10.0 + 24.0 / t + attn / t)
            }
        }
    }
}

/// Per-stage memory.
pub fn per_stage(j: &MemJob) -> Res<Vec<StageMem>> {
    j.arch.validate()?;
    if j.pp == 0 || j.mp == 0 || j.dp == 0 || j.micro_batch == 0 || j.micro_batches == 0 {
        return Err("memory: pp, mp, dp, micro_batch and micro_batches must be > 0".into());
    }
    if j.sequence_parallel && j.mp == 1 {
        return Err("memory: sequence parallelism needs mp > 1".into());
    }
    let layout = stage_layout(j.arch.layers, j.pp)?;
    let params = stage_params(&j.arch, &layout, j.mp);
    let n = layout.layers.len() as u64;
    let a = &j.arch;
    let per_layer = layer_activation_bytes(a, j.micro_batch, j.mp, j.sequence_parallel, j.recompute);
    // Full recompute also needs one layer's complete activations while that layer is being recomputed.
    let transient = if j.recompute == Recompute::Full {
        layer_activation_bytes(a, j.micro_batch, j.mp, j.sequence_parallel, Recompute::None)
    } else {
        0.0
    };
    let mut out = vec![];
    for (i, (&psi, &l)) in params.iter().zip(&layout.layers).enumerate() {
        let (w, g, o) = model_states(psi, j.dp, j.sharding, j.optimizer_bytes);
        let in_flight = match j.in_flight {
            InFlight::GPipe => j.micro_batches,
            InFlight::OneF1B => j.micro_batches.min(j.pp - i as u64),
        };
        let act = per_layer * l as f64 * in_flight as f64 + transient;
        // Last stage (or the only stage): fp32 logits 4 s b v / t (Korthikanti Section 4.3).
        let logits = if i as u64 == n - 1 { 4.0 * a.seq as f64 * j.micro_batch as f64 * a.vocab_shard(j.mp) as f64 } else { 0.0 };
        out.push(StageMem { weights: w, grads: g, optimizer: o, activations: act as u64, logits: logits as u64, fixed: FIXED_BYTES });
    }
    Ok(out)
}

/// The stage with the largest floor and its index.
pub fn worst(stages: &[StageMem]) -> Res<(usize, &StageMem)> {
    stages.iter().enumerate().max_by_key(|(_, s)| s.floor()).ok_or_else(|| "memory: no stages".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: f64 = 1e9;

    #[test]
    fn zero_table_1_rows_are_reproduced() {
        // Provenance: ZeRO paper (arXiv:1910.02054) Table 1 (decimal GB, K = 12), read from the arXiv PDF text.
        // (Psi, Nd, [Pos, Pos+g, Pos+g+p]) rows; the table prints 3 significant figures.
        let rows: [(u64, u64, [f64; 3]); 6] = [
            (7_500_000_000, 64, [31.4, 16.6, 1.88]),
            (7_500_000_000, 4, [52.5, 41.3, 30.0]),
            (7_500_000_000, 1024, [30.1, 15.1, 0.12]),
            (128_000_000_000, 64, [536.0, 284.0, 32.0]),
            (1_000_000_000_000, 64, [4187.0, 2218.0, 250.0]),
            (1_000_000_000_000, 1024, [4011.0, 2013.0, 15.6]),
        ];
        for (psi, nd, want) in rows {
            for (s, w) in [Sharding::Zero1, Sharding::Zero2, Sharding::Zero3].into_iter().zip(want) {
                let (a, b, c) = model_states(psi, nd, s, 12);
                let got = (a + b + c) as f64 / GB;
                assert!((got - w).abs() <= (0.01 * w).max(0.005), "Psi={psi} Nd={nd} {s:?}: {got} vs {w}");
            }
        }
        let (a, b, c) = model_states(7_500_000_000, 64, Sharding::Ddp, 12);
        assert_eq!((a + b + c) as f64 / GB, 120.0, "baseline 16 bytes per parameter");
    }

    fn job() -> MemJob {
        MemJob {
            arch: Arch::gpt_20b(),
            pp: 4,
            mp: 4,
            dp: 8,
            micro_batch: 4,
            micro_batches: 16,
            sequence_parallel: false,
            recompute: Recompute::None,
            sharding: Sharding::Zero1,
            in_flight: InFlight::OneF1B,
            optimizer_bytes: 12,
        }
    }

    #[test]
    fn korthikanti_equations_hold_numerically() {
        // Eq. 1 at t = 1 equals Eq. 2 at t = 1; Eq. 4 is Eq. 1 / t. Paper's 22B config: h=6144, a=64, s=2048.
        let a = Arch {
            name: "22b".into(),
            layers: 48,
            hidden: 6144,
            heads: 64,
            seq: 2048,
            vocab: 51200,
            fwd_syncs: 1,
            bwd_syncs: 2,
            flash_attention: false,
            fused_softmax: true,
            rms_norm: false,
        };
        let sbh = 2048.0 * 4.0 * 6144.0;
        let eq1 = sbh * (34.0 + 5.0 * 64.0 * 2048.0 / 6144.0);
        assert!((layer_activation_bytes(&a, 4, 1, false, Recompute::None) / eq1 - 1.0).abs() < 1e-12);
        assert!((layer_activation_bytes(&a, 4, 8, true, Recompute::None) / (eq1 / 8.0) - 1.0).abs() < 1e-12);
        let eq2 = sbh * (10.0 + 24.0 / 8.0 + 5.0 * 64.0 * 2048.0 / (6144.0 * 8.0));
        assert!((layer_activation_bytes(&a, 4, 8, false, Recompute::None) / eq2 - 1.0).abs() < 1e-12);
        // ordering: full < selective < none; SP < TP only; flash == selective
        let f = layer_activation_bytes(&a, 4, 8, false, Recompute::Full);
        let s = layer_activation_bytes(&a, 4, 8, false, Recompute::Selective);
        let n = layer_activation_bytes(&a, 4, 8, false, Recompute::None);
        assert!(f < s && s < n);
        assert!(layer_activation_bytes(&a, 4, 8, true, Recompute::None) < n);
        let flash = Arch { flash_attention: true, ..a.clone() };
        assert_eq!(layer_activation_bytes(&flash, 4, 8, false, Recompute::None), s);
    }

    #[test]
    fn sharding_recompute_and_schedule_move_memory_the_right_way() {
        let base = per_stage(&job()).unwrap();
        let zero3 = per_stage(&MemJob { sharding: Sharding::Zero3, ..job() }).unwrap();
        let ddp = per_stage(&MemJob { sharding: Sharding::Ddp, ..job() }).unwrap();
        assert!(zero3[0].floor() < base[0].floor() && base[0].floor() < ddp[0].floor());
        let full = per_stage(&MemJob { recompute: Recompute::Full, ..job() }).unwrap();
        assert!(full[0].activations < base[0].activations);
        let gpipe = per_stage(&MemJob { in_flight: InFlight::GPipe, ..job() }).unwrap();
        assert!(gpipe[3].activations > base[3].activations, "GPipe holds m micro-batches on the last stage, 1F1B holds one");
        // 1F1B: the first stage holds the most micro-batches, so its per-layer activation share is the largest
        let b0 = base[0].activations as f64 / 11.0;
        let b3 = base[3].activations as f64 / 9.0;
        assert!(b0 > b3);
        // logits only on the last stage
        assert!(base[3].logits > 0 && base[0].logits == 0);
        // more data parallelism never raises ZeRO-1 memory
        let dp16 = per_stage(&MemJob { dp: 16, ..job() }).unwrap();
        assert!(dp16[0].floor() <= base[0].floor());
        let (i, w) = worst(&base).unwrap();
        assert!(base.iter().all(|s| s.floor() <= w.floor()) && i < 4);
    }

    #[test]
    fn band_is_ordered_and_bad_inputs_are_errors() {
        let (lo, p50, hi) = per_stage(&job()).unwrap()[0].band();
        assert!(lo < p50 && p50 < hi);
        assert!(per_stage(&MemJob { sequence_parallel: true, mp: 1, ..job() }).is_err());
        assert!(per_stage(&MemJob { dp: 0, ..job() }).is_err());
        assert!(Sharding::parse("fsdp").is_ok() && Sharding::parse("x").is_err());
        assert!(worst(&[]).is_err());
    }
}

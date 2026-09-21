//! **The FFN, dense or mixture-of-experts, in one place — and MoE as a DIALECT, not an arch.**
//!
//! The SwiGLU block — `gateup` → `silu(g)*u` → `down` — was written out six times across
//! `forward.rs`, `attn.rs`, `glm.rs`, `cold.rs` and `calib.rs`. Per the repo's own rule that
//! duplication is a framework signal, the copies are replaced by [`cpu_ffn`], and the MoE case
//! enters as a branch inside it rather than a seventh copy.
//!
//! **Nothing here is per-architecture.** Every published MoE FFN this decade is the same object —
//! a router, `n_experts` weight pairs, top-k of them per token — differing only in four axes, and
//! each axis is *detected* rather than switched on a model name:
//!
//! | axis | who differs | how it is read |
//! |---|---|---|
//! | tensor naming | Mixtral `w1/w3/w2` vs everyone's `gate/up/down_proj`; `block_sparse_moe.` vs `mlp.` | [`MoeNames::detect`] probes the checkpoint |
//! | which layers are MoE | DeepSeek `first_k_dense_replace`, Qwen2 `decoder_sparse_step`, `mlp_only_layers` | per-layer tensor PRESENCE, so no config key is guessed |
//! | scoring | softmax (Mixtral, Qwen) vs sigmoid + additive bias (DeepSeek-V3, GLM-4.5) | [`MoeScoring`], from `scoring_func` / a bias tensor |
//! | shared expert | Qwen2/3-MoE, DeepSeek, GLM run one always-on expert, sometimes behind its own sigmoid gate | presence of the shared tensors |
//!
//! Detecting by tensor presence rather than by `architectures[0]` is the load-bearing choice: a
//! per-layer dense/MoE mix is then free, and a checkpoint whose config lies about its own layout
//! still loads correctly.

use super::*;

/// How the router turns logits into weights. Softmax normalises across ALL experts before the
/// top-k; sigmoid scores each expert independently, which is why the sigmoid family always
/// renormalises the selected k afterwards.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoeScoring {
    /// Mixtral, Qwen2/3-MoE, Qwen3.5/3.6: `softmax(logits)`, top-k, optional renormalise.
    Softmax,
    /// DeepSeek-V3, GLM-4.5: `sigmoid(logits)`, selection on score + `e_score_correction_bias`,
    /// but the WEIGHT is the unbiased score. The bias steers load balancing without distorting
    /// the mixture, so adding it to the weight as well is a real and silent correctness bug.
    Sigmoid,
}

/// Where a checkpoint keeps its MoE tensors. Built once per model by [`MoeNames::detect`].
#[derive(Clone, Debug)]
pub struct MoeNames {
    /// e.g. `mlp.` or `block_sparse_moe.`
    pub block: String,
    /// e.g. `gate.weight` (router logits), relative to `block`
    pub router: String,
    /// e.g. `experts.{e}.`, relative to `block`, with `{e}` the expert index
    pub expert: String,
    /// the three per-expert matrices, relative to `block` + `expert`
    pub gate: String,
    pub up: String,
    pub down: String,
    /// shared/always-on expert prefix relative to `block`, if the model has one
    pub shared: Option<String>,
    /// the shared expert's own sigmoid gate (Qwen2-MoE `shared_expert_gate.weight`), if present
    pub shared_gate: Option<String>,
    /// DeepSeek-V3 / GLM-4.5 router bias, relative to `block`, if present
    pub router_bias: Option<String>,
}

/// One naming dialect to try. Kept as data so adding a new one is a row, not a branch.
const DIALECTS: &[(&str, &str, &str, &str, &str, &str)] = &[
    // block,               router,        expert prefix,  gate,             up,             down
    (
        "mlp.",
        "gate.weight",
        "experts.{e}.",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    ),
    (
        "block_sparse_moe.",
        "gate.weight",
        "experts.{e}.",
        "w1.weight",
        "w3.weight",
        "w2.weight",
    ),
    (
        "feed_forward.",
        "router.weight",
        "experts.{e}.",
        "w1.weight",
        "w3.weight",
        "w2.weight",
    ),
];

impl MoeNames {
    /// Probe the checkpoint for a known dialect at `layer`. `None` = this layer is dense, which is
    /// a legitimate answer (DeepSeek's leading layers, Qwen2's `decoder_sparse_step` gaps).
    pub fn detect(sh: &mut Shards, layer: usize) -> Option<MoeNames> {
        let p = format!("model.layers.{layer}.");
        for (block, router, expert, gate, up, down) in DIALECTS {
            let e0 = expert.replace("{e}", "0");
            if sh.has(&format!("{p}{block}{router}")) && sh.has(&format!("{p}{block}{e0}{gate}")) {
                let shared = ["shared_expert.", "shared_experts."].iter().find_map(|s| {
                    sh.has(&format!("{p}{block}{s}{gate}"))
                        .then(|| s.to_string())
                });
                let shared_gate = sh
                    .has(&format!("{p}{block}shared_expert_gate.weight"))
                    .then(|| "shared_expert_gate.weight".to_string());
                let router_bias = ["gate.e_score_correction_bias", "gate.bias"]
                    .iter()
                    .find(|b| sh.has(&format!("{p}{block}{b}")))
                    .map(|b| b.to_string());
                return Some(MoeNames {
                    block: block.to_string(),
                    router: router.to_string(),
                    expert: expert.to_string(),
                    gate: gate.to_string(),
                    up: up.to_string(),
                    down: down.to_string(),
                    shared,
                    shared_gate,
                    router_bias,
                });
            }
        }
        None
    }

    /// Full tensor name of expert `e`'s `suffix` at `layer`.
    pub fn expert_of(&self, layer: usize, e: usize, suffix: &str) -> String {
        format!(
            "model.layers.{layer}.{}{}{suffix}",
            self.block,
            self.expert.replace("{e}", &e.to_string())
        )
    }
    /// Full tensor name of something hanging directly off the MoE block.
    pub fn block_of(&self, layer: usize, suffix: &str) -> String {
        format!("model.layers.{layer}.{}{suffix}", self.block)
    }
}

/// The expert ids this token routes to at this layer, with their mixture weights.
///
/// Split out from [`cpu_ffn`] because it is also exactly what an expert cache needs to know before
/// the FFN runs, and what `scripts/moe-route-trace.cpp` reads out of llama.cpp to measure
/// locality: the shortlist is decided by the router alone, ahead of any expert weight being
/// touched. `ColdTierDecode.victims_suffice_iff_pool_covers_shortlist` sizes a pool against
/// exactly this list, and its IFF says `P >= k` is both necessary and enough.
pub fn route_topk(cfg: &Config, logits: &[f64], bias: Option<&[f32]>) -> Vec<(usize, f64)> {
    let n = cfg.n_experts.min(logits.len());
    let k = cfg.n_experts_used.min(n);

    // score per expert, before any selection
    let score: Vec<f64> = match cfg.scoring {
        MoeScoring::Softmax => {
            let mx = logits[..n]
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = logits[..n].iter().map(|&v| (v - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            ex.into_iter().map(|v| v / z).collect()
        }
        MoeScoring::Sigmoid => logits[..n]
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect(),
    };

    // SELECT on score + bias, WEIGHT on score alone. The bias is a load-balancing nudge to the
    // choice; folding it into the weight would change the mixture the model was trained to emit.
    let mut idx: Vec<usize> = (0..n).collect();
    let keyed = |e: usize| score[e] + bias.map_or(0.0, |b| b[e] as f64);
    idx.sort_unstable_by(|&a, &b| {
        keyed(b)
            .partial_cmp(&keyed(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);

    let mut sel: Vec<(usize, f64)> = idx.into_iter().map(|e| (e, score[e])).collect();

    // sigmoid scores do not sum to anything in particular, so that family always renormalises
    if cfg.norm_topk_prob || cfg.scoring == MoeScoring::Sigmoid {
        let s: f64 = sel.iter().map(|&(_, w)| w).sum();
        if s > 0.0 {
            for (_, w) in &mut sel {
                *w /= s;
            }
        }
    }
    for (_, w) in &mut sel {
        *w *= cfg.routed_scale as f64;
    }
    sel
}

/// **`SERVEFOLD_MOE_ROUTE_DBG=1` — is the top-k SELECTION stable under the GPU's activations?**
///
/// The reference routes on `h2` in float64; the device routes on the same chart but with the
/// activation quantised to int8 per 32-block (`emit_quantize_from_shared`: `scale = absmax/127`).
/// A near-tie between the k-th and (k+1)-th expert therefore resolves differently on the two paths
/// — a REAL divergence in what the model computed, not a kernel bug, and the first thing to rule in
/// or out when `gpugate` shows a deviation on a MoE checkpoint. This replays the router with that
/// one difference and reports the set overlap; the arithmetic above is untouched, and with the flag
/// unset nothing here runs.
fn route_stability(cfg: &Config, lw: &LayerW, h2: &[f64], sel: &[(usize, f64)]) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static FLIPS: AtomicUsize = AtomicUsize::new(0);
    static SLOTS: AtomicUsize = AtomicUsize::new(0);
    // read ONCE: this sits in the reference forward's per-layer path, and an env lookup per layer
    // per token is a cost the reference must not pay for a diagnostic that is off.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SERVEFOLD_MOE_ROUTE_DBG").is_some()) {
        return;
    }
    let mut hq = h2.to_vec();
    for b in hq.chunks_mut(32) {
        let mx = b.iter().fold(0f64, |a, &v| a.max(v.abs())).max(1e-12);
        let s = mx / 127.0;
        for v in b.iter_mut() {
            *v = (*v / s).round().clamp(-127.0, 127.0) * s;
        }
    }
    let lq = cpu_matvec(&lw.router, &hq);
    let sq = route_topk(cfg, &lq, lw.router_bias.as_deref());
    let (a, b): (Vec<usize>, Vec<usize>) = (
        sel.iter().map(|s| s.0).collect(),
        sq.iter().map(|s| s.0).collect(),
    );
    let flip = a.iter().filter(|e| !b.contains(e)).count();
    let n = CALLS.fetch_add(1, Relaxed);
    FLIPS.fetch_add(flip, Relaxed);
    SLOTS.fetch_add(a.len(), Relaxed);
    // the WEIGHT the flipped slots carried: a swap at the tail of the top-k moves little mass, a
    // swap at the head moves the layer's output
    let lost: f64 = sel
        .iter()
        .filter(|(e, _)| !b.contains(e))
        .map(|(_, w)| w)
        .sum();
    let tot: f64 = sel.iter().map(|(_, w)| w).sum();
    eprintln!(
        "[moe-route] call {n}: f64 {a:?} | int8-act {b:?} | flipped {flip}/{} | mass moved {:.4} of {:.4} | running {}/{}",
        a.len(),
        lost,
        tot,
        FLIPS.load(Relaxed),
        SLOTS.load(Relaxed)
    );
}

/// SwiGLU through one weight pair. The dense body, shared by every branch.
fn swiglu(gateup: &Proj, down: &Proj, h2: &[f64], dff: usize) -> Vec<f64> {
    let gu = cpu_matvec(gateup, h2);
    let a: Vec<f64> = (0..dff)
        .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[dff + i])
        .collect();
    cpu_matvec(down, &a)
}

/// **The FFN block: normed hidden in, residual delta out.**
///
/// Dense when this LAYER has no experts — byte-identical arithmetic to the call sites this
/// replaced. The branch is on the layer, not the model, because a per-layer dense/MoE mix is
/// normal (DeepSeek's leading dense layers, Qwen2-MoE's `decoder_sparse_step`).
pub fn cpu_ffn(cfg: &Config, lw: &LayerW, h2: &[f64]) -> Vec<f64> {
    if lw.experts.is_empty() {
        return swiglu(&lw.gateup, &lw.down, h2, lw.dff);
    }

    let logits = cpu_matvec(&lw.router, h2);
    let sel = route_topk(cfg, &logits, lw.router_bias.as_deref());
    route_stability(cfg, lw, h2, &sel);

    let mut out = vec![0f64; cfg.hidden];
    for &(e, w) in &sel {
        let ex = &lw.experts[e];
        let d = swiglu(&ex.gateup, &ex.down, h2, cfg.moe_dff);
        for i in 0..cfg.hidden {
            out[i] += w * d[i];
        }
    }

    // The shared expert runs for EVERY token — it is not part of the top-k and is not weighted by
    // the router. Qwen2-MoE puts it behind its own sigmoid gate; DeepSeek/GLM add it unscaled.
    if let Some(sh) = &lw.shared {
        let d = swiglu(&sh.gateup, &sh.down, h2, cfg.shared_dff);
        let g = if lw.shared_gate.words.is_empty() && lw.shared_gate.cpu.is_empty() {
            1.0
        } else {
            let s = cpu_matvec(&lw.shared_gate, h2);
            1.0 / (1.0 + (-s[0]).exp())
        };
        for i in 0..cfg.hidden {
            out[i] += g * d[i];
        }
    }
    out
}

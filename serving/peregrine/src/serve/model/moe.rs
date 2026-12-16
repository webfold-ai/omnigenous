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
//!
//! **The route trace** (`SERVEFOLD_ROUTE_TRACE_FILE=<path>`): every routed use — decode and
//! prefill alike, resident hit or disk miss — appends one fixed-width binary record, in token
//! order and layer order, to the named file. This is the predictor's input and the locality
//! simulator's (`tools/route-sim/sim.py`). Record layout, little-endian, 1086 bytes:
//!
//! | offset | bytes | field |
//! |---|---|---|
//! | 0  | 4    | `u32` token_index — the token's ordinal in the run's token order. A routing site sees no token identity, so the logger derives the ordinal itself: a run is one sequence routed layer by layer, so a record whose layer index does not strictly ascend past the previous record's begins a new token (the super-chunk's same-layer row repeats and the 39→0 wrap are both new tokens). |
//! | 4  | 4    | `u32` position — equals token_index in the single-sequence runs the trace serves; a rope position is not visible at a routing site, and the field is the seam where a caller that knows it can thread it. |
//! | 8  | 4    | `u32` token_id — 0: the vocabulary id is not observable behind the normed hidden state a routing site receives. |
//! | 12 | 2    | `u16` layer |
//! | 14 | 48   | the top-k as 8 × (`u16` expert id, `f32` router weight) in router-score order, zero-padded past k |
//! | 62 | 1024 | the layer's 256 router logits for the token, `f32`, before the top-k |
//!
//! 1086 bytes a record; this model routes every token through 40 MoE layers, so one token is
//! 43,440 bytes and a few thousand tokens of trace is 130–260 MB. Off — the variable unset or
//! empty — nothing is written and nothing is timed: one lazy-static read per routed call, no
//! buffer, no clock; the file is created only when the first armed record is due, and each
//! record is one unbuffered `write_all`, so the server's `_exit` shutdown cannot lose a tail.
//! With `SERVEFOLD_ROUTE_TRACE_X=1` a second file, `<trace>.x`, takes the mixed hidden the
//! router read for the same record: one block of `f32` (the model's hidden width, 2048 here) in
//! the trace's order, 8 KB a record beside the 1,086.

use super::*;
use apeiron::engine::{choose_format, tally_routes, PlannerError};
use apeiron::gpu::simt::Carrier;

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

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE APEIRON MoE PLANNER, steps 1 and 2 of the integration map (`SERVEFOLD_MOE_PLANNER=1`).
//
// The planner primitives live in the pinned apeiron: `tally_routes` counts a window of routed
// selections into per-expert traffic (law T), `choose_format` names the carrier of least chart
// bytes whose reconstruction error is within a bound (law C). Both read exactly what the serving
// path already computes — `route_topk`'s selections and a projection's `m×k` — so the integration
// is instrumentation on this file, not a second engine: per layer, `cpu_ffn` feeds the tally; per
// expert, the load loop prices the format. One flag arms both; with the variable unset the only
// cost is the flag read, exactly as for `route_stability` above. Neither instrument changes a
// packing or placement decision yet — the traffic vector is what `apeiron::engine::plan_tiers`
// will price tiers with, and the format print is the readout the calibration lane replaces.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// **`SERVEFOLD_MOE_PLANNER=1` — feed the apeiron MoE planner from the serving path.** With the
/// variable unset nothing below runs.
static PLANNER_ON: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("SERVEFOLD_MOE_PLANNER").is_some());

fn planner_on() -> bool {
    *PLANNER_ON
}

/// Selections one layer accumulates before its window is folded through
/// `apeiron::engine::tally_routes`: 4096 selections = 2048 tokens at the usual top-2.
const ROUTE_WINDOW: usize = 4096;

/// **The route tally: per-(layer, expert) hit counts, folded through `apeiron::engine::tally_routes`.**
///
/// [`cpu_ffn`] feeds every `route_topk` selection into one shared tally behind
/// `SERVEFOLD_MOE_PLANNER`. A layer's selections buffer up to [`ROUTE_WINDOW`]; when the buffer
/// fills, the window is folded through `tally_routes` (law T) and its counts are added into the
/// per-expert traffic. That traffic vector is exactly the `traffic` argument
/// `apeiron::engine::plan_tiers` prices storage tiers with, which is why a selection outside
/// `0..n_experts` surfaces the planner's own refusal instead of being dropped or clamped: the
/// count a tier plan would be computed from must not silently diverge from what was routed.
pub struct RouteTally {
    /// the expert count every selection is checked against
    n_experts: usize,
    /// the window a layer buffers before its counts are folded in
    window: usize,
    /// per layer: the selections not yet folded
    sel: Vec<Vec<u32>>,
    /// per layer: per-expert hit counts over every completed window
    traffic: Vec<Vec<u64>>,
    /// per layer: completed windows
    windows: Vec<usize>,
}

impl RouteTally {
    /// A tally for `n_layers` MoE layers over `n_experts` experts, folding every `window`
    /// selections.
    pub fn new(n_layers: usize, n_experts: usize, window: usize) -> RouteTally {
        RouteTally {
            n_experts,
            window,
            sel: vec![Vec::new(); n_layers],
            traffic: vec![vec![0u64; n_experts]; n_layers],
            windows: vec![0; n_layers],
        }
    }

    /// Feeds one token's [`route_topk`] selection at `layer` — the `(expert, weight)` pairs as the
    /// router emitted them; the mixture weight is not traffic and is dropped. When the layer's
    /// buffer reaches `window` selections it is folded through `tally_routes`, the counts are
    /// added into [`RouteTally::traffic_of`], and the buffer clears for the next window.
    ///
    /// # Errors
    ///
    /// The planner's refusals pass through unchanged: [`PlannerError::IndexOutOfRange`] for a
    /// selected index at or past the expert count (checked by `tally_routes` itself, so the tally
    /// never decides what counts as an expert), and [`PlannerError::Overflow`] when a selection
    /// leaves `u32` or a count leaves `u64`.
    pub fn feed(&mut self, layer: usize, sel: &[(usize, f64)]) -> Result<(), PlannerError> {
        let buf = &mut self.sel[layer];
        for &(e, _) in sel {
            buf.push(u32::try_from(e).map_err(|_| PlannerError::Overflow)?);
        }
        if buf.len() >= self.window {
            self.fold_window(layer)?;
        }
        Ok(())
    }

    /// Folds the layer's buffered window through `apeiron::engine::tally_routes` and adds the
    /// counts into the traffic.
    ///
    /// # Errors
    ///
    /// [`PlannerError::IndexOutOfRange`]/[`PlannerError::Overflow`] from `tally_routes`, and
    /// [`PlannerError::Overflow`] when an accumulated count would leave `u64` (law T3's checked
    /// addition, on the accumulator too).
    fn fold_window(&mut self, layer: usize) -> Result<(), PlannerError> {
        let counts = tally_routes(&self.sel[layer], self.n_experts)?;
        for (t, c) in self.traffic[layer].iter_mut().zip(counts) {
            *t = t.checked_add(c).ok_or(PlannerError::Overflow)?;
        }
        self.sel[layer].clear();
        self.windows[layer] += 1;
        eprintln!(
            "[moe-plan] layer {layer} window {} traffic {:?}",
            self.windows[layer], self.traffic[layer]
        );
        Ok(())
    }

    /// The per-expert hit counts counted so far at `layer` — the `traffic` argument
    /// `apeiron::engine::plan_tiers` places tiers by. Counts accumulate across completed windows;
    /// a layer's trailing partial window is not in here yet.
    pub fn traffic_of(&self, layer: usize) -> &[u64] {
        &self.traffic[layer]
    }
}

/// One tally per process, like `route_stability`'s counters: the decode loop and the batched
/// prefill both reach [`cpu_ffn`], and a tally that split by caller would split the traffic. A
/// `OnceLock` and not a `LazyLock` because the shape arrives with the first feed — `cfg` is the
/// runtime input the initializer needs.
static ROUTE_TALLY: std::sync::OnceLock<std::sync::Mutex<RouteTally>> = std::sync::OnceLock::new();

/// Feeds the process tally, creating it against this model's shape on first use. A refusal is
/// printed and dropped HERE — it already passed through [`RouteTally::feed`] verbatim, and a
/// diagnostic must not take the token down with it. `pub(crate)` so the tier tests can complete
/// a window in the process tally and read it back through [`stored_traffic`].
pub(crate) fn moe_tally_feed(cfg: &Config, layer: usize, sel: &[(usize, f64)]) {
    let tally = ROUTE_TALLY.get_or_init(|| {
        std::sync::Mutex::new(RouteTally::new(cfg.layers, cfg.n_experts, ROUTE_WINDOW))
    });
    let mut tally = tally
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Err(err) = tally.feed(layer, sel) {
        eprintln!("[moe-plan] layer {layer}: route tally refused: {err:?}");
    }
}

/// The traffic the process tally holds — per layer, per expert — when at least one layer has
/// completed a window; `None` before any data exists, which is the seam the tier loader plans
/// uniform traffic at. This is the `traffic` input [`crate::serve::model::tiers::plan_expert_tiers`]
/// prices tiers with on a RE-load: a first serving pass accumulates the tally, a gated reload
/// turns it into the plan.
pub(crate) fn stored_traffic() -> Option<Vec<Vec<u64>>> {
    let held = ROUTE_TALLY.get()?;
    let tally = held
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (tally.windows.iter().any(|&w| w > 0)).then(|| tally.traffic.clone())
}

/// Clears the process tally ([`ROUTE_TALLY`]) so the next ask sees no data and the loader
/// plans uniform traffic — the clean-process precondition. Test-only: a serving process
/// keeps one tally for its life. The OnceLock's shape cannot be replaced (statics are
/// immutable), so the reset zeroes the completed windows and the counts; a later feed of a
/// different-shaped model is refused and dropped exactly as the doc above says, and the
/// tally stays at the no-data shape `stored_traffic` answers `None` to.
#[cfg(test)]
pub(crate) fn route_tally_reset() {
    if let Some(t) = ROUTE_TALLY.get() {
        let mut tally = t.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for w in tally.windows.iter_mut() {
            *w = 0;
        }
        for row in tally.traffic.iter_mut() {
            row.iter_mut().for_each(|c| *c = 0);
        }
        for buf in tally.sel.iter_mut() {
            buf.clear();
        }
    }
}

/// **THE ROUTE-TALLY DUMP** (`SERVEFOLD_ROUTE_TALLY_FILE=<path>`) — one opt-in file of the
/// per-layer, per-expert selection counts of a run: `<layer> <expert> <count>` lines under a
/// `<layers> <experts>` header, written by [`route_tally_dump_if_armed`] at the run's end
/// hook. NOTHING is written without the variable. The file is the oracle's input: the share
/// of expert uses the best N experts of each layer would have hit, counted with hindsight.
/// Feeding is armed by the variable alone (`planner_on()` OR this) so a dump run needs no
/// planner; the counts combine the folded windows and the in-flight buffers, so a run
/// shorter than a window still dumps complete counts.
static ROUTE_TALLY_FILE: std::sync::LazyLock<Option<String>> =
    std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_ROUTE_TALLY_FILE") {
        Err(_) => None,
        Ok(v) if v.trim().is_empty() => None,
        Ok(v) => Some(v),
    });

/// Whether the route tally is being kept for a dump ([`ROUTE_TALLY_FILE`]).
pub(crate) fn route_tally_armed() -> bool {
    ROUTE_TALLY_FILE.is_some()
}

/// The end-of-run hook: write the tally file when (and only when)
/// `SERVEFOLD_ROUTE_TALLY_FILE` names one. Idempotent, cheap when unarmed.
pub fn route_tally_dump_if_armed() {
    let Some(path) = ROUTE_TALLY_FILE.as_ref() else {
        return;
    };
    let Some(held) = ROUTE_TALLY.get() else {
        eprintln!("[moe-tally] {path}: no routed call ever ran — nothing to dump");
        return;
    };
    let counts = {
        let tally = held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut counts = tally.traffic.clone();
        // the in-flight selections count like the folded ones: one use per id in the buffer
        for (l, buf) in tally.sel.iter().enumerate() {
            for &e in buf {
                counts[l][e as usize] += 1;
            }
        }
        counts
    };
    let n_layers = counts.len();
    let n_experts = counts.first().map(|c| c.len()).unwrap_or(0);
    let mut text = format!("{n_layers} {n_experts}\n");
    for (l, row) in counts.iter().enumerate() {
        for (e, &c) in row.iter().enumerate() {
            if c > 0 {
                text.push_str(&format!("{l} {e} {c}\n"));
            }
        }
    }
    let total: u64 = counts.iter().map(|r| r.iter().sum::<u64>()).sum();
    match std::fs::write(path, &text) {
        Ok(()) => {
            eprintln!("[moe-tally] dumped {total} uses of {n_layers}x{n_experts} experts to {path}")
        }
        Err(e) => eprintln!("[moe-tally] dump to {path} failed: {e}"),
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE ROUTE TRACE (`SERVEFOLD_ROUTE_TRACE_FILE=<path>`) — the predictor's input. The record
// layout is the module doc's table; the two routing sites call [`route_trace_record`] exactly
// where `route_topk` returned, prefill and decode alike. Off, nothing below runs.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The record's fixed width: a 14-byte header, 8 selected (id, weight) pairs, 256 logits.
const ROUTE_TRACE_RECORD_BYTES: usize = 4 + 4 + 4 + 2 + 8 * (2 + 4) + 256 * 4;
/// Selection slots a record carries; every supported checkpoint routes k ≤ 8 experts.
const ROUTE_TRACE_K: usize = 8;
/// Logits a record carries — the predictor's fixed input width.
const ROUTE_TRACE_EXPERTS: usize = 256;

/// Whether the trace is armed. One lazy read per routed call is the whole off-path cost.
static ROUTE_TRACE_FILE: std::sync::LazyLock<Option<String>> =
    std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_ROUTE_TRACE_FILE") {
        Err(_) => None,
        Ok(v) if v.trim().is_empty() => None,
        Ok(v) => Some(v),
    });

/// The record sink, created on the first armed record — the LazyLock only initializes when the
/// first record dereferences it, so an armed run that never routes creates no file, and an
/// unopenable path disables the trace with one stderr line (a diagnostic must not take the
/// token down with it).
static ROUTE_TRACE_SINK: std::sync::LazyLock<Option<std::sync::Mutex<std::fs::File>>> =
    std::sync::LazyLock::new(|| match ROUTE_TRACE_FILE.as_ref() {
        None => None,
        Some(path) => match std::fs::File::create(path) {
            Ok(file) => Some(std::sync::Mutex::new(file)),
            Err(err) => {
                eprintln!("[moe-trace] {path}: open refused, tracing off: {err}");
                None
            }
        },
    });

/// The second sink (`SERVEFOLD_ROUTE_TRACE_X=1`): the mixed hidden the router read, one block
/// of `f32` a record in the trace's order, in the file `<trace>.x` beside the trace. A predictor
/// that takes the activation and the logits trains from the two files together.
static ROUTE_TRACE_X: std::sync::LazyLock<Option<std::sync::Mutex<std::fs::File>>> =
    std::sync::LazyLock::new(|| {
        match (
            ROUTE_TRACE_FILE.as_ref(),
            std::env::var("SERVEFOLD_ROUTE_TRACE_X"),
        ) {
            (Some(path), Ok(v)) if v.trim() == "1" => {
                let xpath = format!("{path}.x");
                match std::fs::File::create(&xpath) {
                    Ok(file) => Some(std::sync::Mutex::new(file)),
                    Err(err) => {
                        eprintln!("[moe-trace] {xpath}: open refused, no hidden logged: {err}");
                        None
                    }
                }
            }
            _ => None,
        }
    });

/// The ordinal state: the previous record's layer index, the token count so far, and whether a
/// write error was already reported (one line, not one per record).
static ROUTE_TRACE_LAST_LAYER: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);
static ROUTE_TRACE_TOKEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static ROUTE_TRACE_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Appends one record for a routed use: `layer`'s top-k `sel` of `logits`, called from
/// [`cpu_ffn`] and [`cpu_ffn_rows`] exactly where `sel` is known. Unbuffered on purpose —
/// one `write_all` per record, so the server's `_exit` shutdown cannot lose a tail.
fn route_trace_record(layer: usize, sel: &[(usize, f64)], logits: &[f64], x: &[f64]) {
    if ROUTE_TRACE_FILE.is_none() {
        return;
    }
    let Some(sink) = ROUTE_TRACE_SINK.as_ref() else {
        return;
    };
    use std::io::Write as _;
    use std::sync::atomic::Ordering::Relaxed;
    // THE TOKEN ORDINAL, derived (the module doc's table): a layer index that does not strictly
    // ascend past the previous record's begins a new token.
    let layer = layer as u32;
    let token_index = if ROUTE_TRACE_LAST_LAYER.swap(layer, Relaxed) >= layer {
        ROUTE_TRACE_TOKEN.fetch_add(1, Relaxed)
    } else {
        ROUTE_TRACE_TOKEN.load(Relaxed)
    };
    let mut rec = [0u8; ROUTE_TRACE_RECORD_BYTES];
    rec[0..4].copy_from_slice(&token_index.to_le_bytes());
    rec[4..8].copy_from_slice(&token_index.to_le_bytes()); // position: the module doc's table
    rec[12..14].copy_from_slice(&(layer as u16).to_le_bytes());
    for (slot, &(e, w)) in sel.iter().take(ROUTE_TRACE_K).enumerate() {
        let at = 14 + slot * 6;
        rec[at..at + 2].copy_from_slice(&(e as u16).to_le_bytes());
        rec[at + 2..at + 6].copy_from_slice(&(w as f32).to_le_bytes());
    }
    let base = 14 + ROUTE_TRACE_K * 6;
    for (i, &v) in logits.iter().take(ROUTE_TRACE_EXPERTS).enumerate() {
        let at = base + i * 4;
        rec[at..at + 4].copy_from_slice(&(v as f32).to_le_bytes());
    }
    let mut file = sink
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Err(err) = file.write_all(&rec) {
        if !ROUTE_TRACE_WARNED.swap(true, Relaxed) {
            eprintln!("[moe-trace] record write refused, tracing off: {err}");
        }
    }
    if let Some(xs) = ROUTE_TRACE_X.as_ref() {
        let mut buf = Vec::with_capacity(x.len() * 4);
        for v in x {
            buf.extend_from_slice(&(*v as f32).to_le_bytes());
        }
        let mut xfile = xs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(err) = xfile.write_all(&buf) {
            if !ROUTE_TRACE_WARNED.swap(true, Relaxed) {
                eprintln!("[moe-trace] hidden write refused, tracing off: {err}");
            }
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE LAYER-AHEAD HEADS (`SERVEFOLD_ROUTE_HEADS=<file>`) — one ridge head per layer pair over
// the router logits: layer L scores layer L+1's experts from L's own router logits and issues
// the reads of the top-k candidates that are not cached, through the tier's own fetch path,
// while L computes. The heads are exported by `tools/route-sim/predict.py --export-heads`;
// [`RouteHeads::parse`] is that layout's checked reader. Off — the variable unset or empty —
// nothing is read, nothing is allocated, nothing runs: the file is parsed once per model load
// ([`route_heads_for_model`], where the tier tables are built) and the decode path's only cost
// is one `Option` check.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The heads file's magic: `SFHEAD01`.
const ROUTE_HEADS_MAGIC: &[u8; 8] = b"SFHEAD01";

/// One layer pair's ridge head, as `predict.py`'s `ridge_apply` applies it: the standardised
/// input `(logits − mean) / scale` through `w` (row-major, `w[o·n + i]` weights input i to
/// output o) plus the fit's target mean `bias` — per-expert, so dropping it would reorder the
/// top-k, which is why the layout carries it.
#[derive(Clone, Debug)]
pub struct RouteHeadsPair {
    /// the head for the pair (layer, layer + 1), named by the file's pair record
    pub layer: usize,
    /// the input standardisation mean, one per router logit
    pub mean: Vec<f32>,
    /// the input standardisation sd (floored at 1e-8 by the fit)
    pub scale: Vec<f32>,
    /// the fit's target mean, one per predicted logit
    pub bias: Vec<f32>,
    /// row-major `n × n`: `w[o * n + i]` weights input i to output o
    pub w: Vec<f32>,
}

/// The heads of one model: one [`RouteHeadsPair`] per layer pair — `pairs[i]` scores layer
/// `i + 1` from layer `i`'s logits over `n` experts; the last layer predicts nothing.
#[derive(Clone, Debug)]
pub struct RouteHeads {
    /// logits in and out per head — the model's expert count
    pub n: usize,
    /// one head per layer pair, in layer order
    pub pairs: Vec<RouteHeadsPair>,
}

impl RouteHeads {
    /// **The heads file's checked reader.** Little-endian: the 8-byte magic `SFHEAD01`, then
    /// `u32` pair count, `u32` n, then per pair one `u32` layer (== the record's index) and
    /// the f32 arrays `mean[n]`, `scale[n]`, `bias[n]`, `w[n·n]`. A wrong magic, a zero count,
    /// a layer index out of place, or a byte over or short of the layout is refused with the
    /// fault named — the caller prints one stderr line and the prefetch stays off.
    pub fn parse(bytes: &[u8]) -> Result<RouteHeads, String> {
        if bytes.len() < 16 {
            return Err(format!(
                "short file: the magic and header counts want 16 bytes, the file holds {}",
                bytes.len()
            ));
        }
        if &bytes[0..8] != ROUTE_HEADS_MAGIC {
            return Err(format!(
                "wrong magic {:?} — this is not a route-heads file",
                String::from_utf8_lossy(&bytes[0..8])
            ));
        }
        let n_heads = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if n_heads == 0 || n == 0 {
            return Err(format!(
                "the header names {n_heads} pairs of {n} experts — nothing to predict with"
            ));
        }
        let pair_bytes = 4 + 3 * n * 4 + n * n * 4;
        let want = 16 + n_heads * pair_bytes;
        if bytes.len() != want {
            return Err(format!(
                "short file: {n_heads} pairs of {n} experts want {want} bytes, the file holds {}",
                bytes.len()
            ));
        }
        let f32s = |at: usize, count: usize| -> Vec<f32> {
            bytes[at..at + count * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let mut pairs = Vec::with_capacity(n_heads);
        for i in 0..n_heads {
            let at = 16 + i * pair_bytes;
            let layer = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            if layer != i {
                return Err(format!(
                    "pair {i} names layer {layer} — heads must be in layer order"
                ));
            }
            let mean = f32s(at + 4, n);
            let scale = f32s(at + 4 + n * 4, n);
            let bias = f32s(at + 4 + 2 * n * 4, n);
            let w = f32s(at + 4 + 3 * n * 4, n * n);
            pairs.push(RouteHeadsPair {
                layer,
                mean,
                scale,
                bias,
                w,
            });
        }
        Ok(RouteHeads { n, pairs })
    }
}

/// Reads `SERVEFOLD_ROUTE_HEADS` (unset or empty → `None`) and parses the named file. A
/// missing, unreadable, or malformed file is ONE stderr line and the prefetch stays off — a
/// diagnostic must not take the model load down with it.
pub(crate) fn route_heads_from_env() -> Option<std::sync::Arc<RouteHeads>> {
    let v = std::env::var("SERVEFOLD_ROUTE_HEADS").ok()?;
    if v.trim().is_empty() {
        return None;
    }
    let parsed = std::fs::read(&v)
        .map_err(|e| format!("read refused: {e}"))
        .and_then(|b| RouteHeads::parse(&b));
    match parsed {
        Ok(heads) => Some(std::sync::Arc::new(heads)),
        Err(e) => {
            eprintln!("[moe-prefetch] SERVEFOLD_ROUTE_HEADS={v}: {e} — prefetch off");
            None
        }
    }
}

/// [`route_heads_from_env`] against this model's shape: the file must carry one head per layer
/// pair (layers − 1) over the model's expert count. A disagreeing file is one stderr line and
/// the prefetch stays off. Called where the tier tables are built — once per model load.
pub(crate) fn route_heads_for_model(
    n_layers: usize,
    n_experts: usize,
) -> Option<std::sync::Arc<RouteHeads>> {
    let heads = route_heads_from_env()?;
    if heads.pairs.len() + 1 != n_layers || heads.n != n_experts {
        eprintln!(
            "[moe-prefetch] SERVEFOLD_ROUTE_HEADS: {} pair heads of {} experts do not match \
             this model ({} layers of {n_experts} experts) — prefetch off",
            heads.pairs.len(),
            heads.n,
            n_layers
        );
        return None;
    }
    Some(heads)
}

/// `SERVEFOLD_ROUTE_PREFILL_K` — how many candidates the head shortlists for the next layer
/// (default 8, clamped into 1..=32). Parsed once per process; junk warns once and takes the
/// default.
static ROUTE_PREFETCH_K: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_ROUTE_PREFILL_K") {
        Err(_) => 8,
        Ok(v) if v.trim().is_empty() => 8,
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(k) => k.clamp(1, 32),
            Err(_) => {
                eprintln!("[moe-prefetch] SERVEFOLD_ROUTE_PREFILL_K={v}: not a count — 8");
                8
            }
        },
    });

/// **THE LAYER-AHEAD ISSUE** — at layer `layer`, with this layer's `logits` known, score the
/// next layer's experts with the pair head ([`RouteHeadsPair`]: the same standardisation and
/// target mean `predict.py` applies; f32, `n²` — about 65k multiplies at 256 — one thread),
/// take the top [`ROUTE_PREFETCH_K`], and hand the candidates that are not cached to the next
/// layer's tier fetch path ([`crate::serve::model::tiers::prefetch_issue`]): the reads run on
/// background threads and nothing here waits for them. A resident next-layer slot needs no
/// prefetch; the last layer has no pair head and predicts nothing.
pub(crate) fn route_prefetch_issue(
    heads: &RouteHeads,
    layer: usize,
    logits: &[f64],
    next: &LayerW,
) {
    let Some(head) = heads.pairs.get(layer) else {
        return;
    };
    let Some(table) = next.tiers.as_ref() else {
        return;
    };
    let n = heads.n;
    debug_assert_eq!(head.mean.len(), n);
    debug_assert_eq!(logits.len(), n);
    // the standardised input, f32: (logits − mean) / scale
    let x: Vec<f32> = logits[..n]
        .iter()
        .zip(&head.mean)
        .zip(&head.scale)
        .map(|((&lg, &m), &s)| (lg as f32 - m) / s)
        .collect();
    // the scores: bias + w @ x, one output row at a time
    let mut scores: Vec<f32> = Vec::with_capacity(n);
    for o in 0..n {
        let row = &head.w[o * n..(o + 1) * n];
        let mut acc = 0f32;
        for i in 0..n {
            acc += row[i] * x[i];
        }
        scores.push(head.bias[o] + acc);
    }
    if let Some(prio) = table
        .decode_priority
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
    {
        if prio.len() >= n {
            let max_p = prio[..n].iter().copied().max().unwrap_or(1).max(1) as f32;
            for o in 0..n {
                scores[o] += 0.25 * (prio[o] as f32 / max_p);
            }
        }
    }
    // the shortlist, highest score first
    let k = (*ROUTE_PREFETCH_K).min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_unstable_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);
    // residency and the pending records live behind the next layer's cache lock
    let missing = table.prefetch_candidates(&idx);
    if missing.is_empty() {
        return;
    }
    let picks: Vec<(usize, ExpertLoc)> = missing
        .into_iter()
        .filter_map(|e| match &next.experts[e] {
            ExpertSlot::Resident(_) => None,
            ExpertSlot::OnDisk(loc) => Some((e, (**loc).clone())),
        })
        .collect();
    if picks.is_empty() {
        return;
    }
    crate::serve::model::tiers::prefetch_issue(std::sync::Arc::clone(table), layer + 1, picks);
}

/// The candidate carriers the format choice prices, widest first — the order is the caller's to
/// name, and `choose_format` returns an index into it, with law C2's tie rule going to the lower
/// index. The four faces the `Precision` dial serves.
const FORMAT_CARRIERS: &[Carrier] = &[Carrier::F16, Carrier::Q8, Carrier::Q4, Carrier::Q2];

/// Stand-in per-candidate reconstruction errors for the diagnostic call site, until the
/// calibration lane lands a measured table: wider carriers are assumed finer. `choose_format`'s
/// `err` argument is a parameter of [`choose_expert_format`] — nothing in a decision path reads
/// this constant, and no packing decision changes until a measured table replaces it.
const FORMAT_NOMINAL_ERR: &[i64] = &[0, 1, 2, 3];

/// The bound the diagnostic call site prices against: everything nominal is admissible, so the
/// print shows law C's least-bytes end.
const FORMAT_BOUND: i64 = 15;

/// The carrier of least chart bytes whose reconstruction error is at most `bound`, over
/// [`FORMAT_CARRIERS`] priced with [`chart_bytes`] — `apeiron::engine::choose_format` (law C)
/// applied to one expert's `m×k` chart. Returns the chosen index into the candidate order and its
/// byte size.
///
/// # Errors
///
/// [`PlannerError::Overflow`] when `m` or `k` leaves `u32` — the planner's own narrowing error —
/// and otherwise `choose_format`'s refusals verbatim: [`PlannerError::EmptyTable`] is unreachable
/// (the candidate table is a non-empty constant), [`PlannerError::LengthMismatch`] when `err` does
/// not have one entry per candidate, and [`PlannerError::NoAdmissibleFormat`] when every
/// candidate's error is above the bound.
pub fn choose_expert_format(
    err: &[i64],
    m: usize,
    k: usize,
    bound: i64,
) -> Result<(usize, u64), PlannerError> {
    let m = u32::try_from(m).map_err(|_| PlannerError::Overflow)?;
    let k = u32::try_from(k).map_err(|_| PlannerError::Overflow)?;
    let bytes: Vec<u64> = FORMAT_CARRIERS
        .iter()
        .map(|&c| chart_bytes(m, k, c))
        .collect();
    let at = choose_format(err, &bytes, bound)?;
    Ok((at, bytes[at]))
}

/// Prints the format [`choose_expert_format`] picks for one expert's gateup chart, ONCE per
/// (layer, expert): the choice reads only `m`, `k` and the error table, all fixed per expert, so
/// repeating it per token would print the same line. A refusal is printed the way the planner
/// named it, not swallowed.
fn price_expert_format(layer: usize, e: usize, p: &Proj) {
    static PRICED: std::sync::LazyLock<
        std::sync::Mutex<std::collections::HashSet<(usize, usize)>>,
    > = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let mut seen = PRICED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !seen.insert((layer, e)) {
        return;
    }
    match choose_expert_format(FORMAT_NOMINAL_ERR, p.m, p.k, FORMAT_BOUND) {
        Ok((at, bytes)) => eprintln!(
            "[moe-plan] layer {layer} expert {e}: {:?} at {bytes} B ({}×{}, {} candidates)",
            FORMAT_CARRIERS[at],
            p.m,
            p.k,
            FORMAT_CARRIERS.len(),
        ),
        Err(err) => {
            eprintln!("[moe-plan] layer {layer} expert {e}: format choice refused: {err:?}")
        }
    }
}

/// SwiGLU through one weight pair. The dense body, shared by every branch.
fn swiglu(gateup: &Proj, down: &Proj, h2: &[f64], dff: usize) -> Vec<f64> {
    let gu = cpu_matvec(gateup, h2);
    let a: Vec<f64> = (0..dff)
        .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[dff + i])
        .collect();
    cpu_matvec(down, &a)
}

/// **THE CPU EXPERT STEP, SHARED** — the swiglu both [`cpu_ffn`]'s reference loop and the VRAM
/// pool's misses run, so the pool calls the same body instead of growing a second copy.
pub(crate) fn cpu_expert_swiglu(gateup: &Proj, down: &Proj, h2: &[f64], dff: usize) -> Vec<f64> {
    swiglu(gateup, down, h2, dff)
}

/// **THE ROUTED EXPERTS OF ONE LAYER, FETCHED TOGETHER** — residents borrow their slot;
/// OnDisk experts go through the tier table's PARALLEL fetch ([`fetch_experts_parallel`]:
/// the layer's misses pread together through their own file handles, then pack and commit
/// in this routed order — the faces, the summed output and the cache's eviction state are
/// the serial path's, token for token, pinned by the fixture test
/// `parallel_fetch_matches_the_serial_fetch`). The per-expert panic on a refused fetch is
/// this path's, unchanged from [`routed_expert_weights`].
pub(crate) fn routed_experts_weights_parallel<'a>(
    lw: &'a LayerW,
    layer: usize,
    sel: &[usize],
) -> Vec<CpuWeights<'a>> {
    let mut kinds: Vec<Option<usize>> = Vec::with_capacity(sel.len());
    let mut on_disk: Vec<(usize, &ExpertLoc)> = Vec::new();
    for &e in sel {
        match &lw.experts[e] {
            ExpertSlot::Resident(_) => kinds.push(None),
            ExpertSlot::OnDisk(loc) => {
                if lw.tiers.is_none() {
                    panic!(
                        "layer {layer} expert {e} is a file location with no tier table — \
                         OnDisk slots are only built behind SERVEFOLD_MOE_TIERS"
                    )
                }
                on_disk.push((e, loc));
                kinds.push(Some(on_disk.len() - 1));
            }
        }
    }
    let fetched = if on_disk.is_empty() {
        Vec::new()
    } else {
        let table = lw.tiers.as_ref().expect("tier table above");
        let t0 = std::time::Instant::now();
        let mut fetched = fetch_experts_parallel(table, layer, &on_disk);
        for f in fetched.iter_mut().flatten() {
            f.t0 = t0;
        }
        fetched
    };
    sel.iter()
        .enumerate()
        .map(|(k, &e)| match kinds[k] {
            None => CpuWeights::Resident(lw.experts[e].resident().expect("resident above")),
            Some(ix) => match &fetched[ix] {
                Ok(f) => {
                    // THE USE-TIME COMMIT, in the routed order: the LRU touch (hit) or
                    // insert (miss, possibly evicting) + the counters — the cache ops sit
                    // exactly where the serial path's per-use fetch sat
                    let table = lw.tiers.as_ref().expect("tier table above");
                    if !f.hit {
                        fetch_expert_refuse(table, layer, e, &f.weights)
                            .unwrap_or_else(|err| panic!("{err}"));
                    }
                    let w = fetch_expert_use(
                        table,
                        layer,
                        e,
                        f.weights.clone(),
                        f.hit,
                        table.bytes[e],
                        f.t0,
                    );
                    CpuWeights::Fetched(w)
                }
                Err(err) => panic!("{err}"),
            },
        })
        .collect()
}

/// The planner's per-expert format print, for the pool path: a pooled miss prices what the
/// reference loop prices — resident OR fetched (a superset; the priced set dedupes anyway).
pub(crate) fn price_expert_for_pool(layer: usize, e: usize, ex: &ExpertW) {
    if planner_on() {
        price_expert_format(layer, e, &ex.gateup);
    }
}

/// An expert's weights through the CPU path: resident slots borrow their slot, on-disk slots
/// fetch through the layer's tier table — the same read [`cpu_ffn`]'s loop does, with the same
/// panic when an OnDisk slot has no table (only the gated loader builds them). The fetched
/// half owns its `Arc` (the tier cache hands one out), so the caller can still read the
/// weights while holding the pool's lock or after admitting.
pub(crate) enum CpuWeights<'a> {
    Resident(&'a ExpertW),
    Fetched(std::sync::Arc<ExpertW>),
}

impl std::ops::Deref for CpuWeights<'_> {
    type Target = ExpertW;
    fn deref(&self) -> &ExpertW {
        match self {
            CpuWeights::Resident(x) => x,
            CpuWeights::Fetched(a) => a,
        }
    }
}

pub(crate) fn routed_expert_weights(lw: &LayerW, layer: usize, e: usize) -> CpuWeights<'_> {
    match &lw.experts[e] {
        ExpertSlot::Resident(x) => CpuWeights::Resident(x),
        ExpertSlot::OnDisk(loc) => {
            let table = lw.tiers.as_ref().unwrap_or_else(|| {
                panic!(
                    "layer {layer} expert {e} is a file location with no tier table — OnDisk slots are only built behind SERVEFOLD_MOE_TIERS"
                )
            });
            // A REFUSED fetch (a face the dispatcher cannot serve, named in the TierError)
            // stops here, loudly: the forward is not Result-threaded (every CPU path returns
            // bare `Vec<f64>`), and the two things this path must never do — skip the expert
            // and serve wrong weights, or hand the matvec an unservable face — both end at
            // that refusal. The fetch is where the error lives; this is its one consumer.
            CpuWeights::Fetched(
                fetch_expert(table, layer, e, loc).unwrap_or_else(|err| panic!("{err}")),
            )
        }
    }
}

/// **The FFN block: normed hidden in, residual delta out.**
///
/// `layer` is the layer's index in the stack, read only by the `SERVEFOLD_MOE_PLANNER`
/// instrumentation above.
///
/// Dense when this LAYER has no experts — byte-identical arithmetic to the call sites this
/// replaced. The branch is on the layer, not the model, because a per-layer dense/MoE mix is
/// normal (DeepSeek's leading dense layers, Qwen2-MoE's `decoder_sparse_step`).
pub fn cpu_ffn(cfg: &Config, lw: &LayerW, layer: usize, h2: &[f64]) -> Vec<f64> {
    cpu_ffn_next(cfg, lw, None, layer, h2)
}

/// [`cpu_ffn`] with the layer-ahead seam: `next` is layer `layer + 1`'s weights, as the decode
/// loop holds them (`m.layers.get(layer + 1)`). The Qwen4 decode path passes it and — when
/// `SERVEFOLD_ROUTE_HEADS` armed the heads at load — this layer's router logits issue the next
/// layer's disk reads while this layer's experts are fetched and applied. Every other caller
/// (the batched prefill rows, the other forwards, the tests) passes `None`: no prefetch is
/// issued, and the prefetch settle at the end is a no-op for a cache nothing was issued into.
pub fn cpu_ffn_next(
    cfg: &Config,
    lw: &LayerW,
    next: Option<&LayerW>,
    layer: usize,
    h2: &[f64],
) -> Vec<f64> {
    if lw.experts.is_empty() {
        return swiglu(&lw.gateup, &lw.down, h2, lw.dff);
    }

    let logits = cpu_matvec(&lw.router, h2);
    let sel = route_topk(cfg, &logits, lw.router_bias.as_deref());
    route_stability(cfg, lw, h2, &sel);
    route_trace_record(layer, &sel, &logits, h2);
    if planner_on() || route_tally_armed() {
        moe_tally_feed(cfg, layer, &sel);
    }
    // THE TIER CLOCK (`SERVEFOLD_MOE_TIERS`): one step per routed token per layer, so the fetch
    // cache's frequency half-life is denominated in tokens. Absent with the gate off — a dense
    // layer returns above and a gated-off model has no tier table.
    if let Some(table) = &lw.tiers {
        table.advance_token();
    }
    // THE LAYER-AHEAD ISSUE: this layer's logits are known and this layer's experts are about
    // to be fetched and applied — exactly the window the next layer's disk reads hide in. The
    // heads live on this layer's tier table (`SERVEFOLD_ROUTE_HEADS`, read at load); the
    // candidate reads run on background threads and nothing here waits for them.
    if let (Some(nw), Some(table)) = (next, &lw.tiers) {
        if let Some(heads) = &table.heads {
            route_prefetch_issue(heads, layer, &logits, nw);
        }
    }

    let hook_armed = super::fold_profile::any_fold_hook_armed();
    let mut sel_obs: Vec<super::fold_profile::ReapObservation> = if hook_armed {
        Vec::with_capacity(sel.len())
    } else {
        Vec::new()
    };

    let mut out = vec![0f64; cfg.hidden];
    // THE VRAM HOT-EXPERT POOL (`SERVEFOLD_VRAM_POOL=1`, feature `gpu`): the pool's hits run a
    // per-layer device chain, its misses run the reference loop below verbatim and a sampled
    // share of them admit. With the feature or the flag off this answers false and the loop
    // below is today's path, unchanged.
    #[cfg(feature = "gpu")]
    let routed = crate::serve::gpu_pool::vram_routed(cfg, lw, layer, &sel, h2, &mut out, None);
    #[cfg(not(feature = "gpu"))]
    let routed = false;
    if !routed {
        // THE PARALLEL FETCH: all of this layer's non-resident routed experts pread
        // together ([`routed_experts_weights_parallel`] — the misses through
        // [`fetch_experts_parallel`], the pack and the cache commit in the routed order),
        // then serve in that same order: the summed output is the serial path's, token for
        // token (pinned by `parallel_fetch_matches_the_serial_fetch` on the fixture).
        let ids: Vec<usize> = sel.iter().map(|&(e, _)| e).collect();
        let weights = routed_experts_weights_parallel(lw, layer, &ids);
        for (k, &(e, w)) in sel.iter().enumerate() {
            if planner_on() {
                if let Some(ex) = lw.experts[e].resident() {
                    price_expert_format(layer, e, &ex.gateup);
                }
            }
            let ex = &weights[k];
            let d = swiglu(&ex.gateup, &ex.down, h2, cfg.moe_dff);
            if hook_armed {
                // the exact REAP observation: ŵ, each ŷ_i, Σ ŷ_i², isqrt — on the Q32.32 grid
                sel_obs.push(super::fold_profile::ReapObservation::new(e, w, &d));
            }
            for i in 0..cfg.hidden {
                out[i] += w * d[i];
            }
        }
    } else if hook_armed {
        // the device pool produced the outputs on the device: the gate and the count fold, the
        // output norm does not (empty `y`); `fold-profile capture` refuses the pool, so this
        // row only ever exists for the trace/re-plan sinks.
        for &(e, w) in &sel {
            sel_obs.push(super::fold_profile::ReapObservation::new(e, w, &[]));
        }
    }
    if hook_armed {
        super::fold_profile::record_moe_step(layer, &[h2], &[&logits], &[&sel_obs]);
    }

    // The shared expert runs for EVERY token — it is not part of the top-k and is not weighted by
    // the router. Qwen2-MoE puts it behind its own sigmoid gate; DeepSeek/GLM add it unscaled.
    if let Some(sh) = &lw.shared {
        let d = swiglu(&sh.gateup, &sh.down, h2, cfg.shared_dff);
        // FACE-AGNOSTIC emptiness: the gate is "absent" only when NO serving face carries it.
        // `words.is_empty() && cpu.is_empty()` misread the row-chart faces (rowq, rowh) as
        // absent, and every CPU-only Q4/Q5/ternary serve then ran the shared expert UNSCALED
        // (gate 1.0 instead of the file's sigmoid — measured 0.433 on Qwen4-35B layer 0,
        // 2026-12-08 taps), which alone flipped the decode to whitespace.
        let g = if lw.shared_gate.served_bytes() == 0 {
            1.0
        } else {
            let s = cpu_matvec(&lw.shared_gate, h2);
            1.0 / (1.0 + (-s[0]).exp())
        };
        for i in 0..cfg.hidden {
            out[i] += g * d[i];
        }
    }
    // THE PREFETCH SETTLE: whatever this layer's cache still holds pending was issued while
    // the PREVIOUS layer computed, for THIS token's demand pass — which ran above — and went
    // unused: one wasted prefetch each. Evictions settle their own victims earlier, so at the
    // run's report nothing outstanding remains.
    if let Some(table) = &lw.tiers {
        table.settle_prefetch_wasted();
    }
    out
}

/// **THE MoE FFN OF SEVERAL ROWS OF ONE LAYER, EACH EXPERT OBTAINED ONCE** — the chunked Qwen4
/// prefill's MoE quarter. Per row the same arithmetic as [`cpu_ffn`] in the same order: the
/// router, the top-k choice, the stability step, the tally feed and the tier clock run per row;
/// then every distinct expert the rows of this layer route to is obtained in one call
/// ([`routed_experts_weights_parallel`]: residents borrow their slot, the disk-tier experts
/// pread together), and each row sums its own experts in its routed order. A row's summed
/// output is [`cpu_ffn`]'s for that row, bit for bit; what changes is how often the drive is
/// read: once per expert per batch of rows instead of once per expert per row. With the VRAM
/// pool on (`SERVEFOLD_VRAM_POOL=1`, feature `gpu`) every row keeps [`cpu_ffn`], because the
/// pool's device chain is per row. A dense layer, or one row, is [`cpu_ffn`].
pub(crate) fn cpu_ffn_rows(
    cfg: &Config,
    lw: &LayerW,
    layer: usize,
    rows: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let pool_on =
        cfg!(feature = "gpu") && std::env::var("SERVEFOLD_VRAM_POOL").as_deref() == Ok("1");
    if rows.len() == 1 || lw.experts.is_empty() || pool_on {
        return rows.iter().map(|h2| cpu_ffn(cfg, lw, layer, h2)).collect();
    }
    let hook_armed = super::fold_profile::any_fold_hook_armed();
    let mut sels: Vec<Vec<(usize, f64)>> = Vec::with_capacity(rows.len());
    let mut row_logits: Vec<Vec<f64>> = if hook_armed {
        Vec::with_capacity(rows.len())
    } else {
        Vec::new()
    };
    for h2 in rows {
        let logits = cpu_matvec(&lw.router, h2);
        let sel = route_topk(cfg, &logits, lw.router_bias.as_deref());
        route_stability(cfg, lw, h2, &sel);
        route_trace_record(layer, &sel, &logits, h2);
        if planner_on() || route_tally_armed() {
            moe_tally_feed(cfg, layer, &sel);
        }
        if let Some(table) = &lw.tiers {
            table.advance_token();
        }
        if hook_armed {
            row_logits.push(logits);
        }
        sels.push(sel);
    }
    let mut ids: Vec<usize> = Vec::new();
    for sel in &sels {
        for &(e, _) in sel {
            if !ids.contains(&e) {
                ids.push(e);
            }
        }
    }
    let weights = routed_experts_weights_parallel(lw, layer, &ids);
    let mut outs = Vec::with_capacity(rows.len());
    let mut batch_sel_obs: Vec<Vec<super::fold_profile::ReapObservation>> = if hook_armed {
        Vec::with_capacity(rows.len())
    } else {
        Vec::new()
    };
    for (h2, sel) in rows.iter().zip(&sels) {
        let mut out = vec![0f64; cfg.hidden];
        let mut row_obs = if hook_armed {
            Vec::with_capacity(sel.len())
        } else {
            Vec::new()
        };
        for &(e, w) in sel.iter() {
            let k = ids
                .iter()
                .position(|&i| i == e)
                .expect("a routed expert is in the batch");
            if planner_on() {
                if let Some(ex) = lw.experts[e].resident() {
                    price_expert_format(layer, e, &ex.gateup);
                }
            }
            let ex = &weights[k];
            let d = swiglu(&ex.gateup, &ex.down, h2, cfg.moe_dff);
            if hook_armed {
                // the exact REAP observation: ŵ, each ŷ_i, Σ ŷ_i², isqrt — on the Q32.32 grid
                row_obs.push(super::fold_profile::ReapObservation::new(e, w, &d));
            }
            for i in 0..cfg.hidden {
                out[i] += w * d[i];
            }
        }
        if hook_armed {
            batch_sel_obs.push(row_obs);
        }
        if let Some(sh) = &lw.shared {
            let d = swiglu(&sh.gateup, &sh.down, h2, cfg.shared_dff);
            let g = if lw.shared_gate.served_bytes() == 0 {
                1.0
            } else {
                let s = cpu_matvec(&lw.shared_gate, h2);
                1.0 / (1.0 + (-s[0]).exp())
            };
            for i in 0..cfg.hidden {
                out[i] += g * d[i];
            }
        }
        outs.push(out);
    }
    if hook_armed {
        let row_refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let lgt_refs: Vec<&[f64]> = row_logits.iter().map(Vec::as_slice).collect();
        let sn_refs: Vec<&[super::fold_profile::ReapObservation]> =
            batch_sel_obs.iter().map(Vec::as_slice).collect();
        super::fold_profile::record_moe_step(layer, &row_refs, &lgt_refs, &sn_refs);
    }
    outs
}

//! **The Qwen4 (`qwen4exp`) decode forward** — the Qwen3.5 hybrid stack carried on `hc` parallel
//! residual streams instead of one vector, with every per-layer RMS norm replaced by a
//! hyper-connection mix.
//!
//! Like [`super::cpu_step_qwen35`], this is the f64 REFERENCE: it exists to be right and to be
//! graded against llama.cpp; the served path will not run through it. The mixers and the MoE FFN
//! are the qwen35 pieces REUSED UNCHANGED — [`deltanet_step`] (the loader sets
//! `DeltaNetCfg::gate_sigmoid`, the qwen4exp fork), [`attn_step`], [`cpu_ffn`] — so this module
//! only adds what the architecture actually changes:
//!
//! * **hyper-connections** — `hc` residual streams (`hyper_connection.count`, Qwen4: 4); two
//!   hc modules per block (attn, ffn) and one at the head replace `ln1`/`ln2`/`final_norm`,
//!   which the qwen4exp loader leaves empty. [`hc_mix`] / [`hc_combine`] below.
//! * **the embedding is `hc` identical streams** — one [`RawRows`] row gather, repeated.
//! * **the head has NO final norm** — the head hc mixer IS it ([`Model::head_hc`]).
//!
//! **NOT IMPLEMENTED in this slice** (each stated where it would sit):
//! * **the sparse indexer / QSA** (`LayerW::idx`, `Config::idx_*`, `Config::compress`): attention
//!   layers select keys through an indexer with pooled keys. Here every attention layer runs
//!   DENSE over all cached keys — [`attn_step`]'s qwen3.5 walk, which the loaded weights fully
//!   serve (the indexer projections are extra, not replacements). The loaded `idx` weights and
//!   the per-layer compress ratios are simply not read.
//! * **the per-layer n-gram embeddings (PLE)** (`LayerW::ple`, `Model::ple_table`): its one block
//!   would hash the preceding tokens' n-grams through [`PleTable`] and add the gathered rows into
//!   the streams before that block's token mixer. Here the block runs WITHOUT its PLE addition —
//!   the state's conv history (`HybridState::ple_hist`) and hash window (`ple_toks`) are carried
//!   but never updated.
//! * **batched prefill**: [`DecodeState::batches`] returns false for the qwen4exp state, so
//!   prefill folds one token at a time, exactly like the undialed hybrid path.
//!
//! Reference for every step: llama.cpp `src/models/qwen4exp.cpp` — `build_layer_hyper` (the hc
//! mix, lines 361-428), `build_layer_hyper_out` (the combine, lines 430-455), the block graph
//! (lines 489-549: mix → token mixer → combine → mix → MoE FFN → combine) and the head
//! (lines 575-583: the head mix with NO inject, then `output`).

use super::*;

/// **One hyper-connection mix module (hc-mix).** Follows llama.cpp qwen4exp.cpp
/// `build_layer_hyper` (lines 361-428). Takes the `hc` residual streams flattened stream-major
/// (`res[s * hidden + i]`, the layout of every `[n_embd, hc, T]` ggml tensor here), returns the
/// mixed `[hidden]` vector that feeds the block's mixer and the `[hc]` inject rows that
/// [`hc_combine`] scatters the block output back with.
///
/// The weights ([`HcMod`], as the qwen4exp loader packs them; `up`/`down_inject` through
/// [`cpu_matvec`] on the packed faces):
///
/// * `norm` — the grouped-norm gain, the GGUF `[n_embd, hc]` tensor flattened ROW-major
///   (`ne[0] = n_embd` fastest): `norm[s * hidden + i]` scales stream `s`'s dim `i`. The
///   converter folded `1 + w`, so it multiplies as stored. Reference line 370: the grouped RMS
///   norm reduces over ONE stream (ggml `rms_norm` on `[n_embd, hc, T]` normalizes per
///   `(s, t)` row over `n_embd`), then the gamma scales all streams. Same
///   `sqrt(Σx²/n + eps)` form as [`cpu_rms`], eps = `attention.layer_norm_rms_epsilon`.
/// * `down_inject` — the MERGED `[hc_dim, hc_lr + hc]` projection (reference lines 372-388):
///   ONE matvec over the normed streams; rows `[..hc_lr]` feed the silu bottleneck, rows
///   `[hc_lr..]` are the inject rows. BOTH halves are scaled `1/hc` before the split
///   (line 385). The HEAD module carries separate `output_hc_down` rows with no inject
///   (reference lines 190-192: `{hc_dim, hc_lr}`), packed into the same field with
///   `m == hc_lr` — detected here, inject returned empty.
/// * `up` — `[hc_dim, hc_lr]`, the gate's up projection off the silu'd bottleneck
///   (reference lines 391-392).
/// * the gate is elementwise `sigmoid` per stream: each stream contributes
///   `xn * sigmoid(gate)` (line 400), and the MEAN over streams is the mixed vector
///   (lines 411-417, the unfused arm of `build_hc_mix`).
pub(crate) fn hc_mix(c: &Config, hcm: &HcMod, res: &[f64], eps: f32) -> (Vec<f64>, Vec<f64>) {
    let (hidden, hc, hc_lr) = (c.hidden, c.hc, c.hc_low_rank);
    let hc_dim = hidden * hc;
    debug_assert_eq!(
        res.len(),
        hc_dim,
        "hc_mix: streams must be flattened hc-major"
    );
    debug_assert_eq!(hcm.norm.len(), hc_dim, "hc_mix: gamma is [n_embd · hc]");
    debug_assert_eq!(
        (hcm.up.m, hcm.up.k),
        (hc_dim, hc_lr),
        "hc_mix: up is [hc_dim, hc_lr]"
    );
    debug_assert_eq!(
        hcm.down_inject.k, hc_dim,
        "hc_mix: down_inject reads the hc-wide norm"
    );
    debug_assert!(
        hcm.down_inject.m == hc_lr || hcm.down_inject.m == hc_lr + hc,
        "hc_mix: down_inject packs {} rows — neither down-only ({hc_lr}) nor down|inject ({})",
        hcm.down_inject.m,
        hc_lr + hc
    );

    // grouped RMSNorm per stream, then the folded gamma (reference line 370)
    let mut xn = vec![0f64; hc_dim];
    for s in 0..hc {
        let src = &res[s * hidden..(s + 1) * hidden];
        let ss: f64 = src.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / hidden as f64 + eps as f64).sqrt();
        for (i, v) in src.iter().enumerate() {
            xn[s * hidden + i] = v * inv * hcm.norm[s * hidden + i] as f64;
        }
    }

    // ONE matvec over the merged down|inject rows (reference lines 378-388)
    let lo_inj = cpu_matvec(&hcm.down_inject, &xn);
    let has_inject = hcm.down_inject.m == hc_lr + hc;
    let n_lo = lo_inj.len() - if has_inject { hc } else { 0 };
    let inv_hc = 1.0 / hc as f64;
    // both halves scale by 1/hc BEFORE the split (reference line 385)
    let lo: Vec<f64> = lo_inj[..n_lo].iter().map(|v| v * inv_hc).collect();
    let inject: Vec<f64> = if has_inject {
        lo_inj[n_lo..].iter().map(|v| v * inv_hc).collect()
    } else {
        Vec::new()
    };

    // silu on the bottleneck, then the gate (reference lines 391-392)
    let lo: Vec<f64> = lo.iter().map(|v| v * sigmoid(*v)).collect();
    let gate = cpu_matvec(&hcm.up, &lo);

    // each stream gated by sigmoid, then the mean over streams is the mix (reference lines 400-417)
    let mut mixed = vec![0f64; hidden];
    for s in 0..hc {
        let xs = &xn[s * hidden..(s + 1) * hidden];
        let gs = &gate[s * hidden..(s + 1) * hidden];
        for i in 0..hidden {
            mixed[i] += xs[i] * sigmoid(gs[i]);
        }
    }
    for v in mixed.iter_mut() {
        *v *= inv_hc;
    }
    (mixed, inject)
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// **One hyper-connection combine (hc-combine).** Follows llama.cpp qwen4exp.cpp
/// `build_layer_hyper_out` (lines 430-455): the block output is scattered onto every stream,
/// each with its own scalar `2·sigmoid(inject[s])` — `2·sigmoid` CENTRES the weight on 1, so a
/// zero injection is a plain residual add. `res` is the incoming `[hidden · hc]` streams,
/// `block_out` the mixer's/FFN's `[hidden]` delta, `inject` the `[hc]` rows [`hc_mix`] made.
pub(crate) fn hc_combine(res: &[f64], block_out: &[f64], inject: &[f64]) -> Vec<f64> {
    let hc = inject.len();
    assert!(hc > 0, "hc_combine with no streams");
    debug_assert_eq!(
        res.len() % hc,
        0,
        "hc_combine: streams must be flattened hc-major"
    );
    let hidden = res.len() / hc;
    let mut out = vec![0f64; res.len()];
    for s in 0..hc {
        let w = 2.0 * sigmoid(inject[s]);
        let (o, r) = (
            &mut out[s * hidden..(s + 1) * hidden],
            &res[s * hidden..(s + 1) * hidden],
        );
        for ((ov, rv), bv) in o.iter_mut().zip(r).zip(block_out) {
            *ov = *rv + *bv * w;
        }
    }
    out
}

/// **Per-sequence state of a qwen4exp decode.** The qwen3.5 hybrid carry (the fixed-size
/// delta-net states, the attention KV, the position) plus the `hc` residual streams of the
/// CURRENT token — the residual exactly as the last completed block (or, after the step, the
/// head) left it, flattened stream-major. Decode is one column; a batched prefill would carry
/// one per position (not this slice).
pub struct Qwen4State {
    /// the qwen3.5 carry: [`HybridState::dn`] per layer, the attention KV, `pos`. The PLE conv
    /// history and hash window are sized but never advanced while PLE is not implemented.
    pub base: HybridState,
    /// `[hidden · hc]` — the current token's residual streams, set at the end of every step.
    pub hc: Vec<f64>,
}

impl Qwen4State {
    pub fn new(c: &Config) -> Qwen4State {
        assert!(
            c.hc > 1,
            "qwen4exp state on a config with hyper_connection.count {}",
            c.hc
        );
        Qwen4State {
            base: HybridState::new(c),
            hc: vec![0.0; c.hidden * c.hc],
        }
    }
}

/// **One decode step of a Qwen4 (`qwen4exp`) model.** Token in, f64 logits out, state advanced.
///
/// Block graph per llama.cpp qwen4exp.cpp lines 489-549: hc-mix → token mixer (delta-net, or
/// dense attention on the attention quarter) → hc-combine → hc-mix → MoE FFN → hc-combine. The
/// head (lines 575-583) is a final hc-mix with NO inject — the mixer IS the final norm — then
/// the lm head.
pub fn cpu_step_qwen4exp(m: &Model, st: &mut Qwen4State, tok: usize) -> Vec<f64> {
    cpu_step_qwen4exp_layers(m, st, tok, m.layers.len())
}

/// [`cpu_step_qwen4exp`] over only the FIRST `nl` blocks, the head still applied — the same
/// probe `HYBRID_LAYERS` gives the qwen35 step, used to pin "the logits first disagree at block
/// n" against an independent computation.
pub(crate) fn cpu_step_qwen4exp_layers(
    m: &Model,
    st: &mut Qwen4State,
    tok: usize,
    nl: usize,
) -> Vec<f64> {
    let c = &m.cfg;
    let dnc =
        c.dn.as_ref()
            .expect("qwen4exp forward on a config without the delta-net shapes");
    let (hidden, hc) = (c.hidden, c.hc);

    // the embedding: hc IDENTICAL streams of the raw row (reference lines 497-502,
    // ggml_repeat_4d of the [n_embd, 1, T] gather to [n_embd, hc, T])
    let er = m
        .embed_raw
        .as_ref()
        .expect("qwen4exp forward needs the raw embedding rows");
    let mut row = vec![0f32; hidden];
    er.row_into(tok, &mut row);
    let mut res = vec![0f64; hidden * hc];
    for s in 0..hc {
        let dst = &mut res[s * hidden..(s + 1) * hidden];
        for (d, v) in dst.iter_mut().zip(&row) {
            *d = *v as f64;
        }
    }

    for (l, lw) in m.layers.iter().enumerate().take(nl.min(m.layers.len())) {
        let hcw = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("qwen4exp block {l}: no hc modules"));

        // ── token mixer ── PLE would add its per-layer n-gram rows to `res` on its one block
        // BEFORE this mix (reference lines 504-508, build_ple) — not implemented; the block
        // runs without it.
        let (mixed, inject) = hc_mix(c, &hcw.attn, &res, c.eps);
        let base = &mut st.base;
        let d = match &lw.dn {
            Some(w) => deltanet_step(dnc, w, &mixed, &mut base.dn[l]),
            // the indexer (QSA pooled key selection) is NOT implemented: dense attention over
            // every cached key, exactly the qwen35 walk (reference lines 512-517 would select).
            None => attn_step(c, lw, &mixed, base, l),
        };
        res = hc_combine(&res, &d, &inject);

        // ── the MoE FFN ──
        let (mixed, inject) = hc_mix(c, &hcw.ffn, &res, c.eps);
        let f = cpu_ffn(c, lw, l, &mixed);
        res = hc_combine(&res, &f, &inject);
    }
    st.base.pos += 1;
    st.hc = res;

    // ── the head: the hc mixer IS the final norm, and it has NO inject ──
    let head = m
        .head_hc
        .as_ref()
        .expect("qwen4exp forward without the head hc mixer");
    let (hn, inject) = hc_mix(c, head, &st.hc, c.eps);
    debug_assert!(inject.is_empty(), "the head hc mixer has no inject rows");
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
}

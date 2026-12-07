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
//! * **the sparse indexer / QSA** (`LayerW::idx`, `Config::idx_*`, `Config::compress`) —
//!   IMPLEMENTED below ([`qsa_select`], [`qsa_pooled_key`]): every attention layer scores POOLED
//!   indexer keys, keeps the top `idx_top_k / compress` pools plus the incomplete tail, and
//!   attends over exactly those positions — [`attn_step`] with the selection REPLACING the
//!   causal mask. [`Qwen4State::dense_attn`] forces the dense walk (the indexer state still
//!   advancing) so the tests can bit-compare the two on one state. One departure from
//!   llama.cpp's STATE, not its math: the reference persists one pooled key per completed pool
//!   in the indexer cache; here pooled keys are recomputed from the raw keys at score time —
//!   the same values, since a pool's members never change once it completes.
//!
//! **STILL NOT IMPLEMENTED in this slice** (each stated where it would sit):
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

// ── THE SPARSE INDEXER (QSA) ────────────────────────────────────────────────────────────────────

/// One pool's pooled key: the mean of the RAW indexer keys over the pool's members (`raw` is
/// `[kpool · idx_dim]`), RMS with `index_k_norm`, then rope at `first_pos`, the pool's FIRST
/// member's cache position. See [`qsa_select`] for the rules and the reference lines.
pub(crate) fn qsa_pooled_key(raw: &[f64], ix: &IdxW, c: &Config, first_pos: usize) -> Vec<f64> {
    let d = ix.k_norm.len();
    let n = raw.len() / d;
    debug_assert!(
        n > 0 && raw.len().is_multiple_of(d),
        "whole members of one pool"
    );
    let mut p = vec![0f64; d];
    for w in raw.chunks_exact(d) {
        for (i, v) in w.iter().enumerate() {
            p[i] += v;
        }
    }
    for v in p.iter_mut() {
        *v /= n as f64;
    }
    let ss: f64 = p.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / d as f64 + c.eps as f64).sqrt();
    for (v, g) in p.iter_mut().zip(&ix.k_norm) {
        *v *= inv * *g as f64;
    }
    rope_partial(&mut p, c.rope_dims, c.theta, first_pos);
    p
}

/// **The QSA indexer selection** — the cache positions one attention layer of a Qwen4
/// (`qwen4exp`) attends this token, returned ASCENDING. Every rule below is llama.cpp
/// qwen4exp.cpp's, stated as the reference states it:
///
/// * **pooling** — the visible cells are grouped in CACHE ORDER into pools of `kpool =
///   compress[l]` consecutive positions; every QSA layer shares ONE ratio above 1 and
///   `indexer_top_k` is a multiple of it (the hparams checks, qwen4exp.cpp lines 64-83). The
///   incomplete TAIL — the `n mod kpool` positions after the last complete pool — is never
///   pooled and is ALWAYS kept (`indexer_kpool_by_order` / `indexer_kpool_select_tail`, lines
///   82-83; the tail cells built in `set_input_kpool`, llama-memory-hybrid-idx.cpp lines
///   971-1000). A pool is visible to a token when it ends at or before it, so the pools scored
///   here are exactly the `n / kpool` complete ones.
/// * **the pooled key** — the mean of the RAW indexer keys over the pool's members, then RMS
///   with `index_k_norm`, then rope AT THE POOL'S FIRST MEMBER POSITION ("pooling precedes norm
///   and rotation, so the raw key gets neither", build_qsa_sel comment lines 829-830; the mean
///   lines 861-868, the norm and rope lines 869-873; `new_pool_pos` is the first member's
///   position, llama-memory-hybrid-idx.cpp line 903). One pooled key per pool, HEAD-SHARED:
///   `index_k_proj` emits ONE `idx_dim` key per token no matter how many indexer heads score it.
///   Both indexer norms use the model's rms eps (`hparams.f_norm_rms_eps`, llama-graph.cpp
///   `build_norm`).
/// * **the indexer query** — `index_q_proj`, ONE `idx_dim` row per indexer head, RMS with
///   `index_q_norm` per head, then rope at the CURRENT token's position (build_qsa_sel lines
///   906-911). The rope is the layer's ordinary `build_rope` — `n_rot = hparams.n_rot(il)`,
///   the same partial width the attention q/k use (llama-model.cpp line 2971) — NOT the special
///   `build_rope_indexer`, which qwen4exp does not call.
/// * **the pool score** — `Σ_h relu(q_h · k_pool) / sqrt(idx_dim)`: the lightning indexer with
///   every head weight set to `1/sqrt(idx_dim)` (build_qsa_sel lines 913-921; the kernel
///   `ggml_compute_forward_lightning_indexer` in ggml-cpu/ops.cpp: `score += max(qk, 0) ·
///   w_row[h]`). An invisible pool scores −inf through `pool_mask` and can never be picked —
///   only complete pools score here at all.
/// * **the selection** — the top `indexer_top_k / kpool` POOLS by score, `n_top_pool =
///   min(n_pool, top_k / kpool)` (build_qsa_sel line 923-924), PLUS the tail, unconditionally.
///   `ggml_top_k` leaves the picked order unspecified; ties here break toward the lower pool
///   index (stable sort), which only matters when scores are exactly equal.
/// * **the attention** — ordinary GQA attention over exactly the selected positions, the
///   selection REPLACING the causal mask ("all retained cells are in the token's sequence, so
///   the kq_mask is not needed", lines 938-940; [`attn_step`] walks `sel` where the dense walk
///   would walk `0..n`). Everything else — the q/k/v projections, the per-head q/k norm, the
///   partial rope, the sigmoid output gate — is the dense walk unchanged.
///
/// `mixed` is the block input the attention q/k/v also read (the indexer "reads the same block
/// input as q/k/v", build_layer_attn line 1033); `idx_k` the layer's raw indexer keys
/// `[pos · idx_dim]` INCLUDING this token's — the caller appends it first, because the reference
/// writes the ubatch's keys into the indexer cache before pooling (the pool-cache lifecycle,
/// llama-memory-hybrid-idx.cpp step 1-3); `pos` the current position.
pub(crate) fn qsa_select(
    c: &Config,
    ix: &IdxW,
    mixed: &[f64],
    idx_k: &[f64],
    kpool: usize,
    pos: usize,
) -> Vec<usize> {
    let d = ix.k_norm.len();
    let n = pos + 1; // positions cached, this token included
    debug_assert_eq!(
        idx_k.len(),
        n * d,
        "one raw indexer key per cached position"
    );
    debug_assert!(c.rope_dims <= d, "indexer rope rotates past the key width");
    // the reference rejects a QSA layer whose ratio is 1 or does not divide the budget, at load
    // (qwen4exp.cpp lines 74-79); mirrored where the ratio is read
    assert!(
        kpool > 1 && c.idx_top_k > 0 && c.idx_top_k.is_multiple_of(kpool),
        "QSA needs a compress ratio above 1 that divides the indexer budget, got {kpool} and {}",
        c.idx_top_k
    );

    // the indexer query: index_q_proj, per-head RMS with index_q_norm, rope at this position
    let mut q = cpu_matvec(&ix.q, mixed);
    for qh in q.chunks_mut(d) {
        let ss: f64 = qh.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / d as f64 + c.eps as f64).sqrt();
        for (v, g) in qh.iter_mut().zip(&ix.q_norm) {
            *v *= inv * *g as f64;
        }
        rope_partial(qh, c.rope_dims, c.theta, pos);
    }

    // one score per complete pool: Σ_h relu(q_h · pooled_k) / sqrt(idx_dim)
    let n_pool = n / kpool;
    let inv_scale = 1.0 / (d as f64).sqrt();
    let score: Vec<f64> = (0..n_pool)
        .map(|p| {
            let kp = qsa_pooled_key(&idx_k[p * kpool * d..(p + 1) * kpool * d], ix, c, p * kpool);
            q.chunks_exact(d)
                .map(|qh| qh.iter().zip(&kp).map(|(a, b)| a * b).sum::<f64>().max(0.0))
                .sum::<f64>()
                * inv_scale
        })
        .collect();

    // the top pools, then the tail — the selection replaces the causal mask
    let n_top = n_pool.min(c.idx_top_k / kpool);
    let mut order: Vec<usize> = (0..n_pool).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a])); // descending, ties → lower index
    let mut sel: Vec<usize> = order[..n_top]
        .iter()
        .flat_map(|&p| p * kpool..(p + 1) * kpool)
        .collect();
    sel.extend(n_pool * kpool..n); // the incomplete tail, ALWAYS kept
    sel.sort_unstable();
    sel
}

/// **Per-sequence state of a qwen4exp decode.** The qwen3.5 hybrid carry (the fixed-size
/// delta-net states, the attention KV, the position) plus the `hc` residual streams of the
/// CURRENT token — the residual exactly as the last completed block (or, after the step, the
/// head) left it, flattened stream-major. Decode is one column; a batched prefill would carry
/// one per position (not this slice).
pub struct Qwen4State {
    /// the qwen3.5 carry: [`HybridState::dn`] per layer, the attention KV, `pos`. The PLE conv
    /// history and hash window are sized but never advanced while PLE is not implemented. The
    /// RAW indexer keys (`HybridState::idx_k`) advance per attention layer WITH the KV — the
    /// pooled keys the QSA selection scores are derived from them at score time.
    pub base: HybridState,
    /// `[hidden · hc]` — the current token's residual streams, set at the end of every step.
    pub hc: Vec<f64>,
    /// **Dense-compare mode:** attention layers skip the QSA selection and run the dense causal
    /// walk ([`attn_step`] with `None`) while the indexer state still advances — the tests
    /// bit-compare this mode against the selection on the SAME state. `false`, the model's own
    /// behavior.
    pub dense_attn: bool,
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
            dense_attn: false,
        }
    }
}

/// **One decode step of a Qwen4 (`qwen4exp`) model.** Token in, f64 logits out, state advanced.
///
/// Block graph per llama.cpp qwen4exp.cpp lines 489-549: hc-mix → token mixer (delta-net, or
/// QSA-selected attention on the attention quarter) → hc-combine → hc-mix → MoE FFN →
/// hc-combine. The head (lines 575-583) is a final hc-mix with NO inject — the mixer IS the
/// final norm — then the lm head.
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
            None => {
                // the QSA layer's RAW indexer key joins the state exactly where the KV joins it
                // (the reference writes the ubatch's keys into the indexer cache before
                // pooling, so the pool that completes on this token pools them together); the
                // dense-compare mode skips the SELECTION, never the state advance. No cache or
                // no ratio means dense (build_layer_attn's `qsa` condition, line 1034).
                let mut sel = None;
                if let Some(ix) = &lw.idx {
                    let kraw = cpu_matvec(&ix.k, &mixed);
                    base.idx_k[l].extend_from_slice(&kraw);
                    if !st.dense_attn && c.compress[l] > 0 {
                        sel = Some(qsa_select(
                            c,
                            ix,
                            &mixed,
                            &base.idx_k[l],
                            c.compress[l],
                            base.pos,
                        ));
                    }
                }
                // the selection REPLACES the causal mask (reference lines 512-517 select, then
                // build_attn_qsa attends over the kept cells)
                attn_step(c, lw, &mixed, base, l, sel.as_deref())
            }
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

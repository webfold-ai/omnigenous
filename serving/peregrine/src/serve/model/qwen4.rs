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
//! * **the per-layer n-gram embeddings (PLE)** (`LayerW::ple`, `Model::ple_table`) — IMPLEMENTED
//!   below ([`ple_row_ids`], [`ple_gate`], [`ple_conv`], [`ple_step`]): on its one block the
//!   step hashes the last tokens' n-grams per head, gathers those rows from the on-disk table,
//!   and adds the gated value and its dilated-convolved mix into the streams BEFORE that block's
//!   token mixer, exactly where llama.cpp calls `build_ple` (line 515). The hash window
//!   (`HybridState::ple_toks`) and the conv history (`HybridState::ple_hist`) advance once per
//!   token with `pos`.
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
//! **CHUNKED PREFILL — IMPLEMENTED in this slice** ([`cpu_prefill_qwen4exp_chunked_with`], the
//! `SERVEFOLD_CHUNKED_PREFILL` dial, mirroring the qwen3.5 read in [`super::hybrid`]): a prompt
//! folds in chunks of at most [`CHUNK_MAX`] — the hyper-connection mixes, the PLE module, the MoE
//! FFN and the head-side norms stay PER ROW (they are single-vector walks over the packed faces;
//! the decode-shaped `ple_step` hashes one token per call), the delta-net layers compose the
//! whole chunk per head through apeiron's `delta_head_chunk`, and the attention layers walk the
//! chunk row by row at their own positions with the QSA selection live, causal inside the chunk
//! and over the earlier cells. The head runs for the LAST row only — prefill needs the boundary
//! read, not a vocab-wide matvec per prompt token. The state after the prompt equals the
//! sequential single-token path's within the composed kernel's bound — pinned piece by piece in
//! `qwen4_prefill_tests`. **Still not here:** a fully BATCHED prefill (one call carrying all
//! rows) and the SESSION loop's admission — [`DecodeState::batches`] stays false because the
//! session's per-position adapter bookkeeping needs per-position logits the last-row head does
//! not make — both stated at [`DecodeState::batches`], not silently narrowed.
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

#[inline]
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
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

// ── THE PER-LAYER EMBEDDING (PLE) ────────────────────────────────────────────────────────────────

/// **The PLE n-gram row ids** — the table row each hash head reads for the token being decoded,
/// in head order. Everything here is llama.cpp qwen4exp.cpp `set_input` (lines 1315-1377):
///
/// * **the window** — `tok` is `ctx[0]` (line 1353). `prev` is the `ngram − 1` predecessors,
///   OLDEST first (`prev[s − 1]` is the token `s` positions back, the `prev[i·n_prev +
///   (n_prev − s)]` of line 1357; here they come from the hash-window ring where the reference
///   reads the KV cells — the same tokens, and a position before the sequence start has no
///   cell, which is `None` here and `LLAMA_TOKEN_NULL` there). **An EOS among the predecessors
///   resets the window at and OLDER than itself**, and so does a missing predecessor (lines
///   1356-1359): walking `s = 1..` youngest-first, `cut` rises at the first eos/missing slot
///   and every older `ctx[s]` reads the eos token. **The token's OWN eos does not cut its own
///   context** (line 1352's comment): `ctx[0] = tok` even when `tok == eos`; only `s ≥ 1`
///   slots cut.
/// * **the hash** — for each n-gram width `n = 2..=ngram` (line 1362):
///   `mixed = ctx[0]·mult[0]`, XORed with `ctx[j]·mult[j]` for `j < n` (lines 1363-1365, u64
///   arithmetic; multiplier slots past the file's array read zero, as the reference's
///   zero-filled `ple_layer_multipliers` does). Width `n` owns heads
///   `(n − 2)·heads_per_ngram ..` (line 1367) — `heads_per_ngram` tables per width, all hashing
///   the SAME `mixed` — and each head `h` reads row `mixed % head_vocab_sizes[h] +
///   head_offsets[h]` (lines 1370-1371): per-head vocab and offset in the one shared table.
///   The reference narrows the row to int32; this keeps u64/usize — the real head ranges
///   (offsets ~10⁷ apart, sizes ~10⁷) never leave i32 range, and the table row count bounds
///   `offset + vocab` either way.
///
/// The image-token stand-in (lines 1318-1327, an embd batch hashes as `ple.image_token_id`)
/// is not reachable here: decode steps always carry a text token.
pub(crate) fn ple_row_ids(p: &PleCfg, tok: usize, prev: &[Option<usize>]) -> Vec<usize> {
    let ngram = p.ngram_size;
    let per_gram = p.heads_per_ngram;
    let eos = p.eos_token;
    assert!(
        ngram >= 2,
        "PLE n-gram size {ngram} is out of range (the reference throws below 2, qwen4exp.cpp \
         line 119)"
    );
    assert_eq!(
        prev.len(),
        ngram - 1,
        "the hash window must carry ngram − 1 predecessors, oldest first"
    );
    // multiplier slots past the file's entries contribute nothing — the reference reads the
    // array into a zero-filled fixed buffer (the loader keeps exactly the file's entries)
    let mult = |j: usize| p.multipliers.get(j).copied().unwrap_or(0);

    // the window: eos/missing among the predecessors cuts everything at and older than it;
    // the token's own eos never cuts its own context (lines 1352-1359)
    let mut ctx = vec![0u64; ngram];
    ctx[0] = tok as u64;
    let mut cut = false;
    for s in 1..ngram {
        let t = if cut { None } else { prev[s - 1] };
        cut = cut || t.is_none() || t == Some(eos);
        ctx[s] = if cut { eos as u64 } else { t.unwrap() as u64 };
    }

    // per n-gram width: mix, then the width's heads all read the same mix through their own
    // vocab/offset window (lines 1362-1372)
    let mut ids = vec![0usize; p.n_heads()];
    for n in 2..=ngram {
        let mut mixed = ctx[0].wrapping_mul(mult(0));
        for (j, &cj) in ctx.iter().enumerate().take(n).skip(1) {
            mixed ^= cj.wrapping_mul(mult(j));
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            ids[h] = (mixed % p.head_vocab_sizes[h] + p.head_offsets[h]) as usize;
        }
    }
    ids
}

/// **The PLE gate** — one stream's `s` through the signed square root and the sigmoid
/// (qwen4exp.cpp lines 1467-1471): `s` is scaled by `1/sqrt(n_embd)` by the caller, then
/// `gate = sigmoid(sgn(s) · sqrt(max(|s|, 1e-6)))`. The clamp floor (`ggml_clamp` line 1470)
/// keeps `sqrt` off a denormal; `ggml_sgn(0) = 0`, so `s = 0` gates at exactly `sigmoid(0) =
/// ½` — which is why the folded `1 + w` norm gains are tuned around a ½ gate elsewhere. The
/// gate is always positive: the sign of `s` moves it across ½, it never flips the value's sign.
#[inline]
pub(crate) fn ple_gate(s: f64) -> f64 {
    let sgn = if s > 0.0 {
        1.0
    } else if s < 0.0 {
        -1.0
    } else {
        0.0
    };
    sigmoid(sgn * s.abs().max(1.0e-6).sqrt())
}

/// **The PLE depthwise dilated causal convolution**, one decode token: `out[c] = Σ_k
/// w[c·K + k] · x[c, t − (K−1−k)·dil]` over the `[state | current]` window — the ggml
/// `im2col` walk of qwen4exp.cpp lines 1503-1512 with dilation `dil` (the comment at lines
/// 1486-1489 spells the tap order; tap `K−1` is offset 0, the current token, tap 0 is offset
/// `(K−1)·dil`, the oldest history slot). `hist` is `hist_len` taps per channel OLDEST first
/// (the `[hist, channels]` state row layout, ne[0] fastest), `taps` the `channels × K`
/// channel-major weights (`ple_conv1d`, ne = {K, 1, channels}: tap fastest). Raw — the
/// caller applies the silu of line 1513.
pub(crate) fn ple_conv(
    hist: &[f32],
    cur: &[f64],
    taps: &[f32],
    hist_len: usize,
    kernel: usize,
    dil: usize,
) -> Vec<f64> {
    let channels = cur.len();
    debug_assert_eq!(hist.len(), hist_len * channels, "hist is [taps × channels]");
    debug_assert_eq!(taps.len(), channels * kernel, "taps are channel-major");
    let mut out = vec![0f64; channels];
    for c in 0..channels {
        let mut acc = 0f64;
        for k in 0..kernel {
            let back = (kernel - 1 - k) * dil;
            let v = if back == 0 {
                cur[c]
            } else {
                debug_assert!(back <= hist_len, "dilation reaches past the history");
                hist[c * hist_len + (hist_len - back)] as f64
            };
            acc += taps[c * kernel + k] as f64 * v;
        }
        out[c] = acc;
    }
    out
}

/// **One per-layer embedding module step** (qwen4exp.cpp `build_ple`, lines 1446-1518, on its
/// one block at the call site line 515 — BEFORE the block's attention hc-mix). `res` is the
/// incoming `[hidden · hc]` residual streams; `hist` the layer's conv state, `hist_len ·
/// hc_dim` f32 taps oldest first, updated IN PLACE here (the state row the reference stores
/// through `build_conv_state_at`, lines 1388-1421 — the new tail is this token's post-mix
/// vector). `ids` is [`ple_row_ids`]' output.
///
/// The walk, in the reference's order and shape:
///
/// * **lookup** — gather the `n_heads` rows of `head_dim` from the on-disk table and flatten
///   head-major into one `head_dim · n_heads` vector, the `ggml_get_rows` +
///   `reshape_2d(head_dim · n_heads, T)` of `build_inp_ple` lines 1432-1438. (The optional
///   `per_layer_tok_embd_scale` of lines 1433-1435 is not carried by the loader; the real
///   Qwen4 file has no such tensor.)
/// * **key / value** — `ple_key` `[hc_dim, embd]` and `ple_value` `[hidden, embd]` matvecs
///   (lines 1454-1455). The graph requires `head_dim · n_heads == hidden` — asserted here,
///   which a faithful file satisfies (real: 128 · 16 = 2048).
/// * **grouped norms** — every norm here groups over ONE hc stream: reshape to
///   `[hidden, hc]`, RMS per `(stream, token)` row over `hidden` at `f_norm_rms_eps`, scale by
///   the `[hidden, hc]` gain (the `grouped_norm` closure, lines 1458-1462). `key` norms with
///   `ple_norm_key` (line 1463); the RESIDUAL streams norm with `ple_norm_query` — the query
///   is the block input, not anything derived from the hash (line 1464); the gated mix norms
///   with `ple_norm_conv` before the conv (lines 1481-1484).
/// * **the gate, PER STREAM** — `s_s = Σ_i key[s,i] · query[s,i] / sqrt(hidden)`
///   (`ggml_sum_rows` reduces ne[0] = hidden only, so each stream keeps its own scalar, lines
///   1467-1468), `gate_s = sigmoid(sgn(s_s) · sqrt(max(|s_s|, 1e-6)))` (lines 1470-1471,
///   [`ple_gate`]). `value` — a `[hidden]` vector — is REPEATED across the hc streams
///   (`ggml_repeat_4d`, lines 1475-1476) and each stream's copy is scaled by its own gate
///   (line 1478): `gated[s,i] = value[i] · gate_s`.
/// * **the convolution** — the gated mix goes through the grouped norm with `ple_norm_conv`,
///   then a depthwise causal conv, kernel `ple.conv_kernel`, dilated by `ple.ngram_size`,
///   over the per-layer history ([`ple_conv`]; lines 1481-1512). The silu of line 1513 ends
///   it.
/// * **the add** — `res += gated + silu(conv)` on every stream element: the gated PRE-conv mix
///   AND its post-conv mix both land on the residual (line 1517: `hidden + gated + conv_out`),
///   and the result is what the block's attention hc-mix then reads.
///
/// **State cost.** `hist` is `(K−1) · ngram · hc_dim` f32 — history length × head dim per
/// layer that has the module. Real shape (K 4, ngram 3, hc 4, hidden 2048): 9 · 8192 = 73 728
/// values = 288 KiB per token per PLE layer, rewritten tail-shift every token and re-read by
/// the conv (twice that traffic), plus `K · hc_dim = 32 768` MACs, the `ple_key`/`ple_value`
/// matvecs (~21 M MACs), and 16 table rows streamed from disk (16 · 128 · ½ B = 1 KiB — the
/// table never goes resident). The toy fixture: 9 · 2048 f32 = 72 KiB.
pub(crate) fn ple_step(
    m: &Model,
    ple: &PleW,
    pc: &PleCfg,
    res: &mut [f64],
    hist: &mut [f32],
    ids: &[usize],
) {
    let (hidden, hc, eps) = (m.cfg.hidden, m.cfg.hc, m.cfg.eps);
    let hc_dim = hidden * hc;
    let table = m
        .ple_table
        .as_ref()
        .expect("a PLE block without the per-layer table");
    debug_assert_eq!(res.len(), hc_dim, "PLE reads the hc streams");
    debug_assert_eq!(
        hist.len(),
        (pc.conv_kernel - 1) * pc.ngram_size * hc_dim,
        "the conv state is (K−1)·ngram taps per channel"
    );

    // the lookup: n_heads rows of head_dim, flattened head-major (build_inp_ple 1432-1438)
    let mut rows = vec![0f32; pc.n_heads() * pc.head_dim];
    table.gather(ids, &mut rows).expect("ple gather");
    let emb: Vec<f64> = rows.iter().map(|&v| v as f64).collect();
    assert_eq!(
        ple.key.k,
        emb.len(),
        "ple_key reads the gathered rows: head_dim · n_heads must equal the projection's input \
         width (hidden in a faithful file)"
    );
    let key = cpu_matvec(&ple.key, &emb);
    let value = cpu_matvec(&ple.value, &emb);
    debug_assert_eq!(key.len(), hc_dim, "ple_key emits hc_dim rows");
    debug_assert_eq!(value.len(), hidden, "ple_value emits hidden rows");

    // grouped norm over one hc stream at the model's rms eps (lines 1458-1462)
    let grouped_norm = |x: &[f64], gain: &[f32]| -> Vec<f64> {
        debug_assert_eq!(gain.len(), hc_dim, "the gain is [hidden · hc]");
        let mut out = vec![0f64; hc_dim];
        for s in 0..hc {
            let src = &x[s * hidden..(s + 1) * hidden];
            let ss: f64 = src.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / hidden as f64 + eps as f64).sqrt();
            for (i, v) in src.iter().enumerate() {
                out[s * hidden + i] = v * inv * gain[s * hidden + i] as f64;
            }
        }
        out
    };
    let key_n = grouped_norm(&key, &ple.norm_key);
    let query_n = grouped_norm(res, &ple.norm_query);

    // per-stream dot, signed square root, sigmoid — the gate scales value per stream
    // (lines 1467-1478)
    let inv_scale = (hidden as f64).sqrt().recip();
    let mut gated = vec![0f64; hc_dim];
    for s in 0..hc {
        let dot: f64 = (0..hidden)
            .map(|i| key_n[s * hidden + i] * query_n[s * hidden + i])
            .sum::<f64>()
            * inv_scale;
        let g = ple_gate(dot);
        for i in 0..hidden {
            gated[s * hidden + i] = value[i] * g;
        }
    }

    // the gated mix through the third grouped norm, then the dilated depthwise conv over the
    // history, silu'd (lines 1481-1513)
    let hist_len = (pc.conv_kernel - 1) * pc.ngram_size;
    let normalized = grouped_norm(&gated, &ple.norm_conv);
    let conv = ple_conv(
        hist,
        &normalized,
        &ple.conv1d,
        hist_len,
        pc.conv_kernel,
        pc.ngram_size,
    );

    // res += gated + silu(conv) on every stream element (line 1517)
    for i in 0..hc_dim {
        res[i] += gated[i] + silu(conv[i]);
    }

    // the conv state advances: drop the oldest tap, append this token's post-mix vector —
    // the new tail `build_conv_state_at` stores (lines 1388-1421)
    for c in 0..hc_dim {
        hist[c * hist_len..(c + 1) * hist_len].copy_within(1.., 0);
        hist[(c + 1) * hist_len - 1] = normalized[c] as f32;
    }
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
    /// history (`ple_hist`) and hash window (`ple_toks`) advance once per token with `pos` —
    /// the history inside the PLE block ([`ple_step`]), the window at the end of the step,
    /// where `pos` itself moves. The RAW indexer keys (`HybridState::idx_k`) advance per
    /// attention layer WITH the KV — the pooled keys the QSA selection scores are derived from
    /// them at score time.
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
    let tappos = st.base.pos;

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
    tap::f32(&format!("t{tappos}_embd"), &row);

    for (l, lw) in m.layers.iter().enumerate().take(nl.min(m.layers.len())) {
        let hcw = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("qwen4exp block {l}: no hc modules"));

        // ── the per-layer embedding (PLE) ── on its one block, BEFORE the attn hc-mix, exactly
        // where the reference calls build_ple (line 515: is_ple(il) → build_ple, then the attn
        // mix). The hash window is the ring of tokens before this position; the conv history
        // advances inside ple_step.
        if let Some(ple) = &lw.ple {
            let pc = c
                .ple
                .as_ref()
                .expect("a PLE block on a config without the ple.* metadata");
            let n_prev = pc.ngram_size - 1;
            let ring = &st.base.ple_toks;
            // predecessor s back exists iff at least s tokens have been decoded; anything
            // before the sequence start is None, which hashes as the eos token (line 1357's
            // LLAMA_TOKEN_NULL rule)
            let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
            for s in 1..=n_prev {
                prev.push(if s <= ring.len() {
                    Some(ring[ring.len() - s])
                } else {
                    None
                });
            }
            let ids = ple_row_ids(pc, tok, &prev);
            let hist = &mut st.base.ple_hist;
            ple_step(m, ple, pc, &mut res, hist, &ids);
            tap::f64(&format!("t{tappos}_l{l}_res_ple"), &res);
        }

        // ── token mixer ──
        let (mixed, inject) = hc_mix(c, &hcw.attn, &res, c.eps);
        tap::f64(&format!("t{tappos}_l{l}_mixed"), &mixed);
        tap::f64(&format!("t{tappos}_l{l}_inj"), &inject);
        let base = &mut st.base;
        let d = match &lw.dn {
            Some(w) => {
                // TAP expansion of `deltanet_step` — the same four matvecs, core and output
                // projection in the same order — only so the taps can expose the projections.
                let qkv = cpu_matvec(&w.qkv, &mixed);
                let z = cpu_matvec(&w.z, &mixed);
                let beta_raw = cpu_matvec(&w.beta, &mixed);
                let alpha = cpu_matvec(&w.alpha, &mixed);
                let oo = deltanet_core(dnc, w, &qkv, &z, &beta_raw, &alpha, &mut base.dn[l]);
                tap::f64(&format!("t{tappos}_l{l}_dn_qkv"), &qkv);
                tap::f64(&format!("t{tappos}_l{l}_dn_z"), &z);
                tap::f64(&format!("t{tappos}_l{l}_dn_beta"), &beta_raw);
                tap::f64(&format!("t{tappos}_l{l}_dn_alpha"), &alpha);
                tap::f64(&format!("t{tappos}_l{l}_dn_oo"), &oo);
                cpu_matvec(&w.out, &oo)
            }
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
        tap::f64(&format!("t{tappos}_l{l}_d"), &d);
        tap::f64(&format!("t{tappos}_l{l}_res_attn"), &res);

        // ── the MoE FFN ──
        let (mixed, inject) = hc_mix(c, &hcw.ffn, &res, c.eps);
        tap::f64(&format!("t{tappos}_l{l}_fmixed"), &mixed);
        tap::f64(&format!("t{tappos}_l{l}_finj"), &inject);
        let f = cpu_ffn(c, lw, l, &mixed);
        tap::f64(&format!("t{tappos}_l{l}_f"), &f);
        res = hc_combine(&res, &f, &inject);
        tap::f64(&format!("t{tappos}_l{l}_res_ffn"), &res);
    }
    st.base.pos += 1;
    // the PLE hash window advances once per token, where `pos` moves: the ring always holds
    // the `ngram − 1` tokens before the NEXT position, oldest first (the conv history advanced
    // inside the PLE block; the window is per-token, not per-block, so it moves even when a
    // probe ran fewer layers — `pos` moved too, and a predecessor the ring never saw hashes as
    // eos, which is what the reference's missing-KV-cell rule gives)
    if let Some(pc) = &c.ple {
        let n_prev = pc.ngram_size - 1;
        if n_prev > 0 {
            let w = &mut st.base.ple_toks;
            if w.len() < n_prev {
                w.push(tok);
            } else {
                w.rotate_left(1);
                w[n_prev - 1] = tok;
            }
        }
    }
    st.hc = res;
    tap::f64(&format!("t{tappos}_res_final"), &st.hc);

    // ── the head: the hc mixer IS the final norm, and it has NO inject ──
    let head = m
        .head_hc
        .as_ref()
        .expect("qwen4exp forward without the head hc mixer");
    let (hn, inject) = hc_mix(c, head, &st.hc, c.eps);
    debug_assert!(inject.is_empty(), "the head hc mixer has no inject rows");
    tap::f64(&format!("t{tappos}_head"), &hn);
    let logits = cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn);
    tap::f64(&format!("t{tappos}_logits"), &logits);
    logits
}

// ── THE CHUNKED PREFILL (`SERVEFOLD_CHUNKED_PREFILL`) ────────────────────────────────────────────

/// **The chunked qwen4exp prefill** — [`cpu_prefill_qwen4exp_chunked_with`] at the dial's width.
/// Unset dial (`0`) returns the empty schedule; callers must fall back to the sequential loop.
/// ONE row: the head runs for the prompt's LAST token only (prefill needs the boundary read; a
/// per-row head would add a vocab-wide matvec per prompt token). The consumer is
/// `Engine::prefill`'s chunked block; the SESSION loop keeps its per-token loop, because its
/// per-position bookkeeping (the beta fold reads per-position logits, `sess.toks` grows per
/// position) has nothing to read between rows — stated at [`DecodeState::batches`], not silently
/// narrowed.
pub(crate) fn cpu_prefill_qwen4exp_chunked(
    m: &Model,
    st: &mut Qwen4State,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let chunk = chunked_prefill_chunk();
    if chunk == 0 {
        return Vec::new();
    }
    vec![cpu_prefill_qwen4exp_chunked_with(m, st, toks, chunk)]
}

/// **A prompt of tokens through the qwen4exp stack in chunks of at most `chunk`** — the f64
/// LOGITS of the prompt's LAST token (the head ran inside the forward, for that row only).
///
/// Per chunk of at most `chunk` tokens, the SAME arithmetic as [`cpu_step_qwen4exp_layers`] with
/// the chunk's rows in place of the one decode row:
///
/// * the embedding is hc identical streams PER ROW, and the hyper-connections run PER ROW —
///   [`hc_mix`] / [`hc_combine`] are single-vector matvecs over the packed faces, so a chunk is
///   `n` of them per module, exactly the sequential order (NOT batched);
/// * the DELTA-NET layers run the hc-mix and their four projections per row, then ONE
///   [`deltanet_chunk`] call per layer — apeiron's composed kernel carrying the whole chunk per
///   head, the recurrent state in, the state after the chunk out. `st.base.pos` and every conv
///   history are left exactly as the same tokens through `cpu_step_qwen4exp` would leave them;
///   the recurrent carry is the composed exit state on the f32 grid;
/// * the ATTENTION layers run PER ROW: `attn_step` reads `st.base.pos` for rope and extends the
///   KV at that position, so the chunk walks positions base..base+n in order — causal inside the
///   chunk and over the earlier cells, exactly what the sequential loop does. The QSA layer's raw
///   indexer key joins `idx_k` first and the selection runs at the row's position, so the pool
///   that completes on this row pools it, as in the sequential step;
/// * the PLE module runs PER ROW — `ple_step` is DECODE-shaped (one token's hash window in, one
///   token's conv-history advance out), so a chunk is `n` calls in row order, which leaves the
///   layer's conv history exactly as `n` sequential steps would. NOT batched: the dilated conv
///   could carry the chunk in one pass, but the decode shape is kept so the sequential oracle
///   stays the same code — this slice's equivalence argument;
/// * the MoE FFN goes through the existing [`cpu_ffn`] per row;
/// * the head (the hc mix with NO inject, then the lm matvec) runs for the LAST row only —
///   [`Qwen4State::hc`] holds that row's streams afterwards, what the sequential path would hold
///   after the chunk's last token.
pub(crate) fn cpu_prefill_qwen4exp_chunked_with(
    m: &Model,
    st: &mut Qwen4State,
    toks: &[usize],
    chunk: usize,
) -> Vec<f64> {
    assert!(
        (1..=CHUNK_MAX).contains(&chunk),
        "chunk {chunk} outside 1..=CHUNK_MAX ({})",
        CHUNK_MAX
    );
    let mut out = Vec::new();
    for sub in toks.chunks(chunk) {
        out = qwen4_chunk_forward(m, st, sub);
    }
    out
}

/// One chunk of at most [`CHUNK_MAX`] tokens through the qwen4exp stack. `st.base.pos` on entry
/// is the first position of the chunk; on exit it is advanced by the chunk length. Returns the
/// LAST row's logits.
fn qwen4_chunk_forward(m: &Model, st: &mut Qwen4State, toks: &[usize]) -> Vec<f64> {
    let c = &m.cfg;
    let dnc =
        c.dn.as_ref()
            .expect("qwen4exp forward on a config without the delta-net shapes");
    let (hidden, hc) = (c.hidden, c.hc);
    let n = toks.len();
    let base_pos = st.base.pos;

    // ── the embedding: hc IDENTICAL streams PER ROW (reference lines 497-502, ggml_repeat_4d of
    // the [n_embd, 1, T] gather to [n_embd, hc, T]) ──
    let er = m
        .embed_raw
        .as_ref()
        .expect("qwen4exp forward needs the raw embedding rows");
    let mut x: Vec<Vec<f64>> = Vec::with_capacity(n);
    for &t in toks {
        let mut row = vec![0f32; hidden];
        er.row_into(t, &mut row);
        let mut res = vec![0f64; hidden * hc];
        for s in 0..hc {
            let dst = &mut res[s * hidden..(s + 1) * hidden];
            for (d, v) in dst.iter_mut().zip(&row) {
                *d = *v as f64;
            }
        }
        x.push(res);
    }

    for (l, lw) in m.layers.iter().enumerate() {
        let hcw = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("qwen4exp block {l}: no hc modules"));

        // ── the per-layer embedding (PLE), PER ROW ── on its one block, BEFORE the attn hc-mix,
        // exactly where the reference calls build_ple (line 515). One call per row in row order,
        // so the layer's conv history is exactly what n sequential steps leave.
        if let Some(ple) = &lw.ple {
            let pc = c
                .ple
                .as_ref()
                .expect("a PLE block on a config without the ple.* metadata");
            let n_prev = pc.ngram_size - 1;
            let cached = st.base.ple_toks.len();
            for (t, xt) in x.iter_mut().enumerate() {
                // predecessor s back exists iff at least s tokens have been folded; anything
                // before the sequence start is None, which hashes as the eos token (line 1357's
                // LLAMA_TOKEN_NULL rule). The window is the cached ring PLUS the chunk's tokens
                // before this row — the sequential path reads the same tokens out of the ring it
                // advances once per token where `pos` moves.
                let hist_len = cached + t;
                let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
                for s in 1..=n_prev {
                    prev.push(if s <= hist_len {
                        let idx = hist_len - s;
                        Some(if idx < cached {
                            st.base.ple_toks[idx]
                        } else {
                            toks[idx - cached]
                        })
                    } else {
                        None
                    });
                }
                let ids = ple_row_ids(pc, toks[t], &prev);
                ple_step(m, ple, pc, xt, &mut st.base.ple_hist, &ids);
            }
        }

        // ── token mixer ──
        match &lw.dn {
            Some(w) => {
                // the hc-mix and the FOUR projections per row, then ONE composed kernel call per
                // layer — the recurrent state in, the state after the chunk out
                let mut mixes = Vec::with_capacity(n);
                let mut injects = Vec::with_capacity(n);
                for xt in &x {
                    let (mx, inj) = hc_mix(c, &hcw.attn, xt, c.eps);
                    mixes.push(mx);
                    injects.push(inj);
                }
                let qkv: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.qkv, h)).collect();
                let z: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.z, h)).collect();
                let beta_raw: Vec<Vec<f64>> =
                    mixes.iter().map(|h| cpu_matvec(&w.beta, h)).collect();
                let alpha: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.alpha, h)).collect();
                let oo = deltanet_chunk(dnc, w, &qkv, &z, &beta_raw, &alpha, &mut st.base.dn[l]);
                for t in 0..n {
                    let d = cpu_matvec(&w.out, &oo[t]);
                    x[t] = hc_combine(&x[t], &d, &injects[t]);
                }
            }
            None => {
                // attention, PER ROW: `attn_step` reads `st.base.pos` for rope and extends the KV
                // at that position, so the chunk walks positions base..base+n in order — causal
                // inside the chunk and over the earlier cells, exactly what the sequential loop
                // does. The QSA layer's RAW indexer key joins the state exactly where the KV
                // joins it (the reference writes the ubatch's keys into the indexer cache before
                // pooling, so the pool that completes on this row pools them together); the
                // dense-compare mode skips the SELECTION, never the state advance.
                for (t, xt) in x.iter_mut().enumerate() {
                    st.base.pos = base_pos + t;
                    let (mixed, inject) = hc_mix(c, &hcw.attn, xt, c.eps);
                    let mut sel = None;
                    if let Some(ix) = &lw.idx {
                        let kraw = cpu_matvec(&ix.k, &mixed);
                        st.base.idx_k[l].extend_from_slice(&kraw);
                        if !st.dense_attn && c.compress[l] > 0 {
                            sel = Some(qsa_select(
                                c,
                                ix,
                                &mixed,
                                &st.base.idx_k[l],
                                c.compress[l],
                                st.base.pos,
                            ));
                        }
                    }
                    let d = attn_step(c, lw, &mixed, &mut st.base, l, sel.as_deref());
                    *xt = hc_combine(xt, &d, &inject);
                }
            }
        }

        // ── the MoE FFN, PER ROW through the existing call ──
        for xt in x.iter_mut() {
            let (mixed, inject) = hc_mix(c, &hcw.ffn, xt, c.eps);
            let f = cpu_ffn(c, lw, l, &mixed);
            *xt = hc_combine(xt, &f, &inject);
        }
    }
    st.base.pos = base_pos + n;
    // the PLE hash window advances once per ROW, where `pos` moves — the same walk the sequential
    // step runs at its `pos += 1`, applied to the chunk's tokens in order. Kept OUT of the PLE
    // block above so the window moves even when no block carries the module, like the sequential
    // step's unconditional advance; the ring's only READER is the PLE block, which derived its
    // per-row windows from the cached ring plus the chunk prefix.
    if let Some(pc) = &c.ple {
        let n_prev = pc.ngram_size - 1;
        if n_prev > 0 {
            for &t in toks {
                let w = &mut st.base.ple_toks;
                if w.len() < n_prev {
                    w.push(t);
                } else {
                    w.rotate_left(1);
                    w[n_prev - 1] = t;
                }
            }
        }
    }
    // the hc streams of the chunk's LAST row — what the sequential path holds after its last
    // token (the per-row streams are transient within the chunk)
    st.hc = x.pop().expect("a chunk has at least one row");

    // ── the head, for the LAST ROW only: the hc mixer IS the final norm, and it has NO inject ──
    let head = m
        .head_hc
        .as_ref()
        .expect("qwen4exp forward without the head hc mixer");
    let (hn, inject) = hc_mix(c, head, &st.hc, c.eps);
    debug_assert!(inject.is_empty(), "the head hc mixer has no inject rows");
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
}

// ── THE COLD TIER ON THE ATTENTION QUARTER ──────────────────────────────────────────────────────

/// **The qwen4exp state with its attention KV in a cold tier** — the 1M-context form of
/// [`Qwen4State`], the qwen4 answer to [`HybridCold`]. The int8 KV of Qwen4-35B-A3B is 41,600
/// bytes a token over its ten attention layers, so a million tokens is 41.6 GB — disk, not RAM.
/// Everything else on this stack is already flat: the `hc` residual streams are the CURRENT
/// token's residual (`[hidden · hc]`, constant), the delta-net recurrent carries are the same
/// fixed-size object `HybridState` holds, and the QSA indexer's raw keys ride beside them — so
/// exactly one quarter of the state needs the tier, and it is exactly the quarter the cold
/// machinery already serves for the qwen3.5 hybrid.
///
/// The `ColdDecode` is sized for the ATTENTION layers alone (`cfg_attn`, `attn_ix` —
/// `HybridCold`'s layer map, for the same reason: the ball index is
/// `[(l·nkv + kvh)·maxblk + b]`-shaped, and indexing it by the MODEL's layer number would
/// allocate and leave unread the delta-net layers' worth of index). The seal, the spill and the
/// release are [`cold_seal_range`]'s, byte for byte — the tier exists in one place, not two.
///
/// **What the read does instead of the ball gather.** `HybridCold` ranks blocks by their ball
/// bound because nothing else says which positions matter. Qwen4's attention layers carry their
/// own selection: the QSA indexer picks the positions (`qsa_select`) from the RAW indexer keys,
/// which stay resident — the same selection, position for position, the plain state walks. So
/// the cold read scores exactly the selected positions and never consults the ball index (the
/// seal still builds it, the same one call the dense and hybrid cold paths use; `keep_blocks`
/// is plumbed for the form and inert until a gather arm lands here). The tier then changes
/// where the selected positions' bytes are read from — RAM while resident, one contiguous
/// position-major `pread` per gathered `(layer, kv-head, block)` record once spilled — and
/// never which positions are scored: tier ON is bit-identical to tier OFF
/// (`SERVEFOLD_COLD_DISK_VERIFY=1` checks the spilled bytes per gathered record instead of
/// assuming it; `tests/qwen4_cold_tier.rs` pins the logits across a seal boundary).
pub struct Qwen4Cold {
    /// the plain qwen4exp carry — the delta-net recurrent states, the RAW indexer keys, the
    /// PLE conv history and hash window, the `hc` residual streams of the current token, the
    /// position, the dense-compare flag. Its growing attention KV (`st.base.k`/`st.base.v`)
    /// stays EMPTY for the state's life: the KV lives in [`Qwen4Cold::cold`], and every read
    /// that would have touched those vectors goes through the cold store instead.
    pub st: Qwen4State,
    /// the int8 KV + ball index of the ATTENTION layers alone, with the file tier
    /// (`SERVEFOLD_COLD_DISK`), exactly as `HybridCold` runs on the qwen3.5 stack.
    pub cold: ColdDecode,
    /// model layer → cold layer, `usize::MAX` for a delta-net layer (`HybridCold`'s map).
    attn_ix: Vec<usize>,
    /// the config the cold structures were SIZED with (`layers` = attention layers)
    cfg_attn: Config,
}

impl Qwen4Cold {
    pub fn new(m: &Model, block: usize, keep_blocks: usize) -> Qwen4Cold {
        let c = &m.cfg;
        assert!(
            c.hc > 1,
            "qwen4exp cold state on a config with hyper_connection.count {}",
            c.hc
        );
        // Which layers attend is read off the LOADED WEIGHTS (`lw.dn.is_none()`), not recomputed
        // from `full_attn_interval` — the loader already decided it per layer, and a second
        // opinion on that is a second thing to keep in sync (the same rule `HybridCold` states).
        let mut attn_ix = vec![usize::MAX; c.layers];
        let mut n = 0usize;
        for (l, lw) in m.layers.iter().enumerate() {
            if lw.dn.is_none() {
                attn_ix[l] = n;
                n += 1;
            }
        }
        assert!(n > 0, "qwen4exp model with no full-attention layer");
        let cfg_attn = Config {
            layers: n,
            dn: None,
            ..c.clone()
        };
        Qwen4Cold {
            st: Qwen4State::new(c),
            cold: ColdDecode::new(&cfg_attn, block, keep_blocks),
            attn_ix,
            cfg_attn,
        }
    }

    /// How many of the model's layers hold a KV at all (`HybridCold::attn_layers`).
    pub fn attn_layers(&self) -> usize {
        self.cfg_attn.layers
    }
}

/// The cold gather for ONE (position, head) of a QSA-selected read — the read side of
/// [`attn_step_qwen4_cold`], shaped like [`cold_attn_head_into`] minus the ball ranking: the
/// walk is GIVEN (`sel`, ascending, a subset of `0..=pos`), not derived. Per full sealed block
/// the walk touches, one contiguous tier `pread` supplies the record when the tier is armed
/// (`cold_attn_head_into`'s rule: a sealed block is always FULL and block-aligned, so the
/// in-record row is `s % block`); the partial block — and this whole path with the tier off —
/// reads RAM exactly as before. The record holds the same int8 codes and the same f32 scales
/// the RAM store holds, and the loops below add the same values into the same accumulators in
/// the same order whichever source served them, so tier ON is bit-identical to tier OFF.
#[allow(clippy::too_many_arguments)]
fn qwen4_cold_head_into(
    c: &Config,
    st: &CpuState,
    ix: &ColdIx<'_>,
    l: usize,
    hh: usize,
    pos: usize,
    q: &[f64],
    walk: &[usize],
    att_h: &mut [f64],
) {
    use std::sync::atomic::Ordering::Relaxed;
    let (hd, nkv, block) = (c.hd, c.nkv, ix.block);
    let group = c.nh / nkv;
    let kvh = hh / group;
    let scale = 1.0 / (hd as f64).sqrt();
    let n = pos + 1;
    let tier = ix.tier;

    // the tier records of the full sealed blocks this walk touches, one pread each, gathered
    // once per head before the scoring walk (`tat` maps block → record offset, `usize::MAX`
    // never appears here: only full blocks are gathered)
    let mut blocks: Vec<usize> = walk.iter().map(|&s| s / block).collect();
    blocks.sort_unstable();
    blocks.dedup();
    blocks.retain(|&b| (b + 1) * block <= n);
    let (mut trec, mut tat): (Vec<u8>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
    if let Some(t) = tier {
        let rb = t.rec_bytes();
        for b in &blocks {
            let at = trec.len();
            trec.resize(at + rb, 0);
            t.read_block(st, l, kvh, *b, &mut trec[at..at + rb]);
            tat.push((*b, at));
        }
    }

    // EXACT softmax over exactly the walked positions, scored the reference cold family's way
    // ([`cpu_hidden_cold`]: per position, the f64 dot of q with the int8 codes ascending in dim,
    // then ·scale — the fixture's synthetic q_norm gains push q past f32's range, and the served
    // f32 accumulation is an optimization this read does not need; whichever source served the
    // codes, the adds land in the same accumulator in the same order)
    let mut mx = f64::NEG_INFINITY;
    let mut sc = vec![(0usize, 0f64, usize::MAX); 0]; // (position, score, tier record offset)
    for &s in walk {
        let b = s / block;
        let file_at = tat.iter().find(|&&(bb, _)| bb == b).map(|&(_, at)| at);
        let z = if let (Some(t), Some(at)) = (tier, file_at) {
            let j = s % block;
            let kr = &trec[at + t.k_at(j)..at + t.k_at(j) + hd];
            let mut dot = 0f64;
            for (&qv, &kb) in q.iter().zip(kr) {
                dot += qv * (kb as i8) as f64;
            }
            dot * t.ks_at(&trec[at..], j) as f64 * scale
        } else {
            let mut dot = 0f64;
            for (i, &qv) in q.iter().enumerate() {
                dot += qv * st.kc[l][(kvh * hd + i) * kv_cap() + s] as f64;
            }
            dot * st.ks[l][s * nkv + kvh] as f64 * scale
        };
        mx = mx.max(z);
        sc.push((s, z, file_at.unwrap_or(usize::MAX)));
    }
    ix.stats.gathered.fetch_add(sc.len() as u64, Relaxed);
    ix.stats.total.fetch_add(n as u64, Relaxed);
    ix.stats.headsteps.fetch_add(1, Relaxed);
    let mut tot = 0f64;
    for (_, z, _) in &sc {
        tot += fast_exp((*z - mx) as f32) as f64;
    }
    let mut ah32 = vec![0f32; hd];
    for (s, z, at) in &sc {
        let p = (fast_exp((*z - mx) as f32) as f64 / tot) as f32;
        if *at != usize::MAX {
            let t = tier.expect("a tier record offset without the tier");
            let j = s % block;
            let vsc = t.vs_at(&trec[*at..], j);
            let vrow = &trec[*at + t.v_at(j)..*at + t.v_at(j) + hd];
            for (a, &vb) in ah32.iter_mut().zip(vrow) {
                *a += p * vsc * (vb as i8) as f32;
            }
        } else {
            let vsc = st.vs[l][s * nkv + kvh];
            let vrow = &st.vc[l][(kvh * kv_cap() + s) * hd..(kvh * kv_cap() + s) * hd + hd];
            for (a, &vb) in ah32.iter_mut().zip(vrow) {
                *a += p * vsc * vb as f32;
            }
        }
    }
    for (a, &v) in att_h.iter_mut().zip(&ah32) {
        *a = v as f64;
    }
}

/// One gated full-attention layer of a Qwen4 through the cold store. The residual delta, as
/// [`attn_step`] returns it — the projection half (the interleaved output gate, the per-head
/// QK-norms, the partial rope) is [`attn_step`]'s verbatim, because those are properties of the
/// PROJECTION, not of how the keys are stored. The KV lands in the cold store at the cold
/// layer slot `li`, the block seals exactly as the dense and hybrid cold paths seal
/// ([`cold_seal_range`] — amortized index write, tier spill, chunked release), and the read
/// walks EXACTLY the positions `sel` lists (the QSA selection the caller made from the resident
/// indexer keys; `None` is the dense causal walk). The plain state's growing KV vectors are
/// never touched — `st.base.k`/`st.base.v` stay empty by construction.
#[allow(clippy::too_many_arguments)]
fn attn_step_qwen4_cold(
    c: &Config,
    lw: &LayerW,
    mixed: &[f64],
    cd: &mut ColdDecode,
    cfg_attn: &Config,
    li: usize,
    pos: usize,
    sel: Option<&[usize]>,
) -> Vec<f64> {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let qkv = cpu_matvec(&lw.qkv, mixed);

    // q_proj emits [q(hd), gate(hd)] per head when attn_gate is set — attn_step's walk, verbatim
    let qw = if c.attn_gate { 2 * hd } else { hd };
    let qspan = nh * qw;

    let mut q = vec![0f64; nh * hd];
    let mut gate = vec![0f64; nh * hd];
    for hh in 0..nh {
        let base = hh * qw;
        q[hh * hd..(hh + 1) * hd].copy_from_slice(&qkv[base..base + hd]);
        if c.attn_gate {
            gate[hh * hd..(hh + 1) * hd].copy_from_slice(&qkv[base + hd..base + 2 * hd]);
        }
        if let Some(g) = lw.q_norm.as_ref().filter(|_| !probe_off("HYBRID_NOQKNORM")) {
            rms_head(&mut q[hh * hd..(hh + 1) * hd], g, c.eps);
        }
        rope_partial(
            &mut q[hh * hd..(hh + 1) * hd],
            probe_rope_dims(c),
            c.theta,
            pos,
        );
    }

    let mut kk = qkv[qspan..qspan + nkv * hd].to_vec();
    let vv = qkv[qspan + nkv * hd..qspan + 2 * nkv * hd].to_vec();
    for kh in 0..nkv {
        if let Some(g) = lw.k_norm.as_ref().filter(|_| !probe_off("HYBRID_NOQKNORM")) {
            rms_head(&mut kk[kh * hd..(kh + 1) * hd], g, c.eps);
        }
        rope_partial(&mut kk[kh * hd..(kh + 1) * hd], c.rope_dims, c.theta, pos);
        cd.cpu.kv_write(
            li,
            pos,
            kh,
            hd,
            nkv,
            &kk[kh * hd..(kh + 1) * hd],
            &vv[kh * hd..(kh + 1) * hd],
        );
    }

    // the walk: the selection REPLACES the causal mask, exactly as `attn_step` walks it
    let n = pos + 1;
    let walk: Vec<usize> = match sel {
        Some(s) => {
            debug_assert!(
                s.windows(2).all(|w| w[0] < w[1]),
                "selection must be ascending"
            );
            debug_assert!(
                s.last().is_none_or(|&t| t < n),
                "selection reaches past the cache"
            );
            s.to_vec()
        }
        None => (0..n).collect(),
    };

    // AMORTIZED SEAL then the shared head grid — the same two-phase borrow `attn_step_cold`
    // runs: the seal is the only writer of the ball index, so past it `cd` is read-only and
    // every head gathers at once (the seal also spills and releases for the tier, in the ONE
    // place the dense and hybrid cold paths spill from).
    let mut att = vec![0f64; nh * hd];
    let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
    let (stx, mut ixr) = cd.split();
    cold_seal_range(cfg_attn, stx, &mut ixr, li, pos, 1);
    let (stx, ixr) = (&*stx, &ixr);
    let qr = &q;
    let wr = &walk;
    apeiron::map::hashtrinity::par::Pool::global().dispatch(nh, |hh| {
        // SAFETY: head hh owns att[hh*hd..(hh+1)*hd] — disjoint across tasks.
        let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * hd), hd) };
        qwen4_cold_head_into(
            c,
            stx,
            ixr,
            li,
            hh,
            pos,
            &qr[hh * hd..hh * hd + hd],
            wr,
            att_h,
        );
    });

    // the gate multiplies the attention output BEFORE o_proj — attn_step's arm, verbatim
    if c.attn_gate && !probe_off("HYBRID_NOATTNGATE") {
        for i in 0..nh * hd {
            att[i] *= 1.0 / (1.0 + (-gate[i]).exp());
        }
    }
    cpu_matvec(&lw.o, &att)
}

/// **One decode step of a Qwen4 model with its attention KV in the cold tier.** Token in, f64
/// logits out, state advanced — [`cpu_step_qwen4exp_layers`] with the attention quarter reading
/// through the cold store. The delta-net layers, the PLE module, the hyper-connection mixes and
/// the head are the SAME calls the plain step runs, in the same order, so the carries they own
/// are left exactly as the plain step would leave them; the position (`st.st.base.pos`) moves
/// the same way. The attention quarter writes its KV into the cold store at the same positions
/// the plain state extends its vectors, and reads the QSA selection through it.
pub fn cpu_step_qwen4exp_cold(m: &Model, st: &mut Qwen4Cold, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let dnc =
        c.dn.as_ref()
            .expect("qwen4exp forward on a config without the delta-net shapes");
    let (hidden, hc) = (c.hidden, c.hc);
    let tappos = st.st.base.pos;

    // the embedding: hc IDENTICAL streams of the raw row (the plain step's walk, verbatim)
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
    tap::f32(&format!("t{tappos}_embd"), &row);

    for (l, lw) in m.layers.iter().enumerate() {
        let hcw = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("qwen4exp block {l}: no hc modules"));

        // ── the per-layer embedding (PLE) ── on its one block, BEFORE the attn hc-mix, exactly
        // where the reference calls build_ple (line 515) — the plain step's walk, verbatim.
        if let Some(ple) = &lw.ple {
            let pc = c
                .ple
                .as_ref()
                .expect("a PLE block on a config without the ple.* metadata");
            let n_prev = pc.ngram_size - 1;
            let ring = &st.st.base.ple_toks;
            let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
            for s in 1..=n_prev {
                prev.push(if s <= ring.len() {
                    Some(ring[ring.len() - s])
                } else {
                    None
                });
            }
            let ids = ple_row_ids(pc, tok, &prev);
            let hist = &mut st.st.base.ple_hist;
            ple_step(m, ple, pc, &mut res, hist, &ids);
            tap::f64(&format!("t{tappos}_l{l}_res_ple"), &res);
        }

        // ── token mixer ──
        let (mixed, inject) = hc_mix(c, &hcw.attn, &res, c.eps);
        tap::f64(&format!("t{tappos}_l{l}_mixed"), &mixed);
        tap::f64(&format!("t{tappos}_l{l}_inj"), &inject);
        // three disjoint borrows of `st` — the plain carry, the cold store, the sizing config
        let (base, cd, cfg_attn) = (&mut st.st.base, &mut st.cold, &st.cfg_attn);
        let d = match &lw.dn {
            Some(w) => {
                // TAP expansion of `deltanet_step` — the plain step's arm, verbatim.
                let qkv = cpu_matvec(&w.qkv, &mixed);
                let z = cpu_matvec(&w.z, &mixed);
                let beta_raw = cpu_matvec(&w.beta, &mixed);
                let alpha = cpu_matvec(&w.alpha, &mixed);
                let oo = deltanet_core(dnc, w, &qkv, &z, &beta_raw, &alpha, &mut base.dn[l]);
                tap::f64(&format!("t{tappos}_l{l}_dn_qkv"), &qkv);
                tap::f64(&format!("t{tappos}_l{l}_dn_z"), &z);
                tap::f64(&format!("t{tappos}_l{l}_dn_beta"), &beta_raw);
                tap::f64(&format!("t{tappos}_l{l}_dn_alpha"), &alpha);
                tap::f64(&format!("t{tappos}_l{l}_dn_oo"), &oo);
                cpu_matvec(&w.out, &oo)
            }
            None => {
                // the QSA layer's RAW indexer key joins the resident state exactly where the KV
                // joins it, and the selection is computed from those keys — the plain step's
                // walk, verbatim (the dense-compare mode skips the SELECTION, never the state
                // advance). The cold store then serves the attention quarter.
                let mut sel = None;
                if let Some(ix) = &lw.idx {
                    let kraw = cpu_matvec(&ix.k, &mixed);
                    base.idx_k[l].extend_from_slice(&kraw);
                    if !st.st.dense_attn && c.compress[l] > 0 {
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
                let li = st.attn_ix[l];
                debug_assert_ne!(li, usize::MAX, "layer {l} attends but has no cold slot");
                let pos = base.pos;
                attn_step_qwen4_cold(c, lw, &mixed, cd, cfg_attn, li, pos, sel.as_deref())
            }
        };
        res = hc_combine(&res, &d, &inject);
        tap::f64(&format!("t{tappos}_l{l}_d"), &d);
        tap::f64(&format!("t{tappos}_l{l}_res_attn"), &res);

        // ── the MoE FFN ── (the plain step's walk, verbatim)
        let (mixed, inject) = hc_mix(c, &hcw.ffn, &res, c.eps);
        tap::f64(&format!("t{tappos}_l{l}_fmixed"), &mixed);
        tap::f64(&format!("t{tappos}_l{l}_finj"), &inject);
        let f = cpu_ffn(c, lw, l, &mixed);
        tap::f64(&format!("t{tappos}_l{l}_f"), &f);
        res = hc_combine(&res, &f, &inject);
        tap::f64(&format!("t{tappos}_l{l}_res_ffn"), &res);
    }
    st.st.base.pos += 1;
    // the PLE hash window advances once per token, where `pos` moves — the plain step's arm,
    // verbatim (the ring's only READER is the PLE block, which derives its windows from it).
    if let Some(pc) = &c.ple {
        let n_prev = pc.ngram_size - 1;
        if n_prev > 0 {
            let w = &mut st.st.base.ple_toks;
            if w.len() < n_prev {
                w.push(tok);
            } else {
                w.rotate_left(1);
                w[n_prev - 1] = tok;
            }
        }
    }
    st.st.hc = res;
    tap::f64(&format!("t{tappos}_res_final"), &st.st.hc);

    // ── the head: the hc mixer IS the final norm, and it has NO inject ── (plain step, verbatim)
    let head = m
        .head_hc
        .as_ref()
        .expect("qwen4exp forward without the head hc mixer");
    let (hn, inject) = hc_mix(c, head, &st.st.hc, c.eps);
    debug_assert!(inject.is_empty(), "the head hc mixer has no inject rows");
    tap::f64(&format!("t{tappos}_head"), &hn);
    let logits = cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn);
    tap::f64(&format!("t{tappos}_logits"), &logits);
    logits
}

// ── THE CHUNKED PREFILL OVER THE COLD TIER (`SERVEFOLD_CHUNKED_PREFILL`) ────────────────────────

/// **The chunked qwen4exp prefill over the cold tier** — [`cpu_prefill_qwen4_cold_chunked_with`]
/// at the dial's width. Unset dial (`0`) returns the empty schedule; callers fall back to the
/// sequential loop. ONE row, the head for the prompt's LAST token only — the same contract as
/// the plain [`cpu_prefill_qwen4exp_chunked`].
pub(crate) fn cpu_prefill_qwen4_cold_chunked(
    m: &Model,
    st: &mut Qwen4Cold,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let chunk = chunked_prefill_chunk();
    if chunk == 0 {
        return Vec::new();
    }
    vec![cpu_prefill_qwen4_cold_chunked_with(m, st, toks, chunk)]
}

/// [`cpu_prefill_qwen4exp_chunked_with`] over the cold tier: identical per-row schedule (the hc
/// mixes, the PLE module and the MoE FFN per row, the delta-net quarter composed per chunk),
/// with the attention layers walking their rows through [`attn_step_qwen4_cold`] at the same
/// positions the sequential cold step would write — so the tier sees exactly the KV N
/// sequential cold steps would have left, and the seal/spill/release run in the one place.
pub(crate) fn cpu_prefill_qwen4_cold_chunked_with(
    m: &Model,
    st: &mut Qwen4Cold,
    toks: &[usize],
    chunk: usize,
) -> Vec<f64> {
    assert!(
        (1..=CHUNK_MAX).contains(&chunk),
        "chunk {chunk} outside 1..=CHUNK_MAX ({})",
        CHUNK_MAX
    );
    let mut out = Vec::new();
    for sub in toks.chunks(chunk) {
        out = qwen4_cold_chunk_forward(m, st, sub);
    }
    out
}

/// One chunk of at most [`CHUNK_MAX`] tokens through the qwen4exp stack over the cold tier —
/// [`qwen4_chunk_forward`] with the attention arm reading through [`attn_step_qwen4_cold`].
/// `st.st.base.pos` on entry is the first position of the chunk; on exit it is advanced by the
/// chunk length. Returns the LAST row's logits.
fn qwen4_cold_chunk_forward(m: &Model, st: &mut Qwen4Cold, toks: &[usize]) -> Vec<f64> {
    let c = &m.cfg;
    let dnc =
        c.dn.as_ref()
            .expect("qwen4exp forward on a config without the delta-net shapes");
    let (hidden, hc) = (c.hidden, c.hc);
    let n = toks.len();
    let base_pos = st.st.base.pos;

    // ── the embedding: hc IDENTICAL streams PER ROW (the plain chunk walk, verbatim) ──
    let er = m
        .embed_raw
        .as_ref()
        .expect("qwen4exp forward needs the raw embedding rows");
    let mut x: Vec<Vec<f64>> = Vec::with_capacity(n);
    for &t in toks {
        let mut row = vec![0f32; hidden];
        er.row_into(t, &mut row);
        let mut res = vec![0f64; hidden * hc];
        for s in 0..hc {
            let dst = &mut res[s * hidden..(s + 1) * hidden];
            for (d, v) in dst.iter_mut().zip(&row) {
                *d = *v as f64;
            }
        }
        x.push(res);
    }

    for (l, lw) in m.layers.iter().enumerate() {
        let hcw = lw
            .hc
            .as_ref()
            .unwrap_or_else(|| panic!("qwen4exp block {l}: no hc modules"));

        // ── the per-layer embedding (PLE), PER ROW ── (the plain chunk walk, verbatim)
        if let Some(ple) = &lw.ple {
            let pc = c
                .ple
                .as_ref()
                .expect("a PLE block on a config without the ple.* metadata");
            let n_prev = pc.ngram_size - 1;
            let cached = st.st.base.ple_toks.len();
            for (t, xt) in x.iter_mut().enumerate() {
                let hist_len = cached + t;
                let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
                for s in 1..=n_prev {
                    prev.push(if s <= hist_len {
                        let idx = hist_len - s;
                        Some(if idx < cached {
                            st.st.base.ple_toks[idx]
                        } else {
                            toks[idx - cached]
                        })
                    } else {
                        None
                    });
                }
                let ids = ple_row_ids(pc, toks[t], &prev);
                ple_step(m, ple, pc, xt, &mut st.st.base.ple_hist, &ids);
            }
        }

        // ── token mixer ──
        match &lw.dn {
            Some(w) => {
                // the hc-mix and the FOUR projections per row, then ONE composed kernel call per
                // layer — the plain chunk walk's delta-net arm, verbatim
                let mut mixes = Vec::with_capacity(n);
                let mut injects = Vec::with_capacity(n);
                for xt in &x {
                    let (mx, inj) = hc_mix(c, &hcw.attn, xt, c.eps);
                    mixes.push(mx);
                    injects.push(inj);
                }
                let qkv: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.qkv, h)).collect();
                let z: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.z, h)).collect();
                let beta_raw: Vec<Vec<f64>> =
                    mixes.iter().map(|h| cpu_matvec(&w.beta, h)).collect();
                let alpha: Vec<Vec<f64>> = mixes.iter().map(|h| cpu_matvec(&w.alpha, h)).collect();
                let oo = deltanet_chunk(dnc, w, &qkv, &z, &beta_raw, &alpha, &mut st.st.base.dn[l]);
                for t in 0..n {
                    let d = cpu_matvec(&w.out, &oo[t]);
                    x[t] = hc_combine(&x[t], &d, &injects[t]);
                }
            }
            None => {
                // attention, PER ROW, through the cold store: the row walks positions
                // base..base+n in order (the plain chunk walk's attention arm), the raw indexer
                // key joins the resident state first, the selection runs at the row's position,
                // and the KV lands in — and the read comes out of — the cold store at the cold
                // layer slot. The tier sees exactly the KV N sequential cold steps would leave.
                for (t, xt) in x.iter_mut().enumerate() {
                    st.st.base.pos = base_pos + t;
                    let (mixed, inject) = hc_mix(c, &hcw.attn, xt, c.eps);
                    let mut sel = None;
                    if let Some(ix) = &lw.idx {
                        let kraw = cpu_matvec(&ix.k, &mixed);
                        st.st.base.idx_k[l].extend_from_slice(&kraw);
                        if !st.st.dense_attn && c.compress[l] > 0 {
                            sel = Some(qsa_select(
                                c,
                                ix,
                                &mixed,
                                &st.st.base.idx_k[l],
                                c.compress[l],
                                st.st.base.pos,
                            ));
                        }
                    }
                    let li = st.attn_ix[l];
                    debug_assert_ne!(li, usize::MAX, "layer {l} attends but has no cold slot");
                    let d = attn_step_qwen4_cold(
                        c,
                        lw,
                        &mixed,
                        &mut st.cold,
                        &st.cfg_attn,
                        li,
                        st.st.base.pos,
                        sel.as_deref(),
                    );
                    *xt = hc_combine(xt, &d, &inject);
                }
            }
        }

        // ── the MoE FFN, PER ROW through the existing call ── (the plain chunk walk, verbatim)
        for xt in x.iter_mut() {
            let (mixed, inject) = hc_mix(c, &hcw.ffn, xt, c.eps);
            let f = cpu_ffn(c, lw, l, &mixed);
            *xt = hc_combine(xt, &f, &inject);
        }
    }
    st.st.base.pos = base_pos + n;
    // the PLE hash window advances once per ROW, where `pos` moves — the plain chunk walk's
    // arm, verbatim.
    if let Some(pc) = &c.ple {
        let n_prev = pc.ngram_size - 1;
        if n_prev > 0 {
            for &t in toks {
                let w = &mut st.st.base.ple_toks;
                if w.len() < n_prev {
                    w.push(t);
                } else {
                    w.rotate_left(1);
                    w[n_prev - 1] = t;
                }
            }
        }
    }
    // the hc streams of the chunk's LAST row — what the sequential path holds after its last
    // token (the plain chunk walk's arm, verbatim)
    st.st.hc = x.pop().expect("a chunk has at least one row");

    // ── the head, for the LAST ROW only: the hc mixer IS the final norm, and it has NO inject ──
    let head = m
        .head_hc
        .as_ref()
        .expect("qwen4exp forward without the head hc mixer");
    let (hn, inject) = hc_mix(c, head, &st.st.hc, c.eps);
    debug_assert!(inject.is_empty(), "the head hc mixer has no inject rows");
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
}

// ── THE TAP (debug) ─────────────────────────────────────────────────────────────────────────────
/// `PEWEE_TAP_DIR=<dir>`: the sequential decode forward writes each stage of every layer of every
/// token as raw little-endian f32 plus a one-line `.shape` file carrying the element count. Inert
/// unless the variable is set; the cost when unset is one `LazyLock` read per call site.
mod tap {
    use std::path::PathBuf;
    use std::sync::LazyLock;

    static DIR: LazyLock<Option<PathBuf>> =
        LazyLock::new(|| std::env::var_os("PEWEE_TAP_DIR").map(PathBuf::from));

    fn dir() -> Option<&'static PathBuf> {
        DIR.as_ref()
    }

    fn write(name: &str, bytes: &[u8], n: usize) {
        if let Some(d) = dir() {
            let _ = std::fs::write(d.join(format!("{name}.f32")), bytes);
            let _ = std::fs::write(d.join(format!("{name}.shape")), format!("{n}\n"));
        }
    }

    pub fn f32(name: &str, v: &[f32]) {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        write(name, &b, v.len());
    }

    pub fn f64(name: &str, v: &[f64]) {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&(*x as f32).to_le_bytes());
        }
        write(name, &b, v.len());
    }
}

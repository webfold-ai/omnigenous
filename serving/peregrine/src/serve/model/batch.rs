//! **THE BATCHED PREFILL** — the whole layer stack over `b` positions at once, bit-identical to
//! `b` sequential `cpu_hidden` calls, plus the batched lm head and the device-offload seam.

use super::*;

/// The lm head over a BATCH of hidden states — `out` is batch-major `[b · vocab]`.
pub fn apply_lm_batch_f32(m: &Model, hs: &[&[f64]], out: &mut [f32]) {
    cpu_matmat_f32_into(m.lm.as_ref().unwrap_or(&m.embed), hs, out);
}

/// **The projection seam a device offload plugs into.** `cpu_prefill_batched` funnels every
/// projection (QKV, o, gateup, down) through one call site; an implementor that returns `true` has
/// filled `out` and the CPU kernel is skipped, `false` falls back with `out` untouched. The trait
/// exists so `model.rs` needs no `#[cfg(feature = "gpu")]` and no Vulkan types — `bedrock::serve::gpu::
/// GpuPrefill` is the only implementor today.
pub trait ProjOffload {
    /// `out[i·w.m + r] = Σ_k W[r,k]·xs[i][k]`, `out.len() == xs.len()·w.m`.
    fn matmat(&mut self, w: &Proj, xs: &[&[f64]], out: &mut [f32]) -> bool;
}

/// One projection, through the offload when it takes it and the CPU kernel otherwise.
fn proj_into(off: &mut Option<&mut dyn ProjOffload>, w: &Proj, xs: &[&[f64]], out: &mut [f32]) {
    if let Some(g) = off.as_deref_mut() {
        if g.matmat(w, xs, out) {
            return;
        }
    }
    cpu_matmat_f32_into(w, xs, out);
}

/// [`apply_lm_batch_f32`] through an optional offload.
pub fn apply_lm_batch_f32_with(
    m: &Model,
    hs: &[&[f64]],
    out: &mut [f32],
    off: Option<&mut dyn ProjOffload>,
) {
    let head = m.lm.as_ref().unwrap_or(&m.embed);
    if let Some(g) = off {
        if g.matmat(head, hs, out) {
            return;
        }
    }
    cpu_matmat_f32_into(head, hs, out);
}

/// **BATCHED PREFILL — the whole layer stack over `b` positions at once, bit-identical to `b`
/// sequential [`cpu_hidden`] calls.**
///
/// `[PREFILL-1]` measured the tax this pays off: the walker reassembles its active window every turn
/// (retrieved spans change), so the prompt is never a prefix of the last one, `is_prefix_of` fails,
/// and ~400–640 tokens refold — at DECODE speed, one token at a time through `advance_h`, ~90 tok/s.
/// Decode is bandwidth-bound (one token streams all ~290 MB of chart to do one dot per row); prefill
/// need not be, because `b` positions can share every row load. Batching is the only place that
/// surplus is collectable, and every stage has to be batched or the layer serializes on the ones that
/// are not — hence rmsnorm, QKV, attention, o, MLP and the lm head all move together.
///
/// **Why this is bit-exact and not merely close.** Each stage is the SAME reduction as the sequential
/// path, not a re-derivation of it: the projections call the same per-row kernels through
/// [`cpu_matmat_f32_into`] (a loop reorder — the dot for position `i` sees the identical row bytes and
/// the identical int8 activation quantization); attention calls the very function `cpu_hidden` calls
/// ([`attn_head_into`]); norms/RoPE/SwiGLU are per-position and elementwise. f32 addition is not
/// associative, so a "cleaner" batched reduction (accumulating over the batch, blocking `k`) would
/// differ in the last ULP and the exactness gate would be measuring a different model.
///
/// **Causality survives batching** because the KV for the whole batch is written BEFORE any position
/// attends: position `i` reads `0..=i` and never looks at a later slot, so writing `i+1`'s key early
/// is invisible to it. Cross-batch is trivially ordered — chunk `c+1` runs after chunk `c` has been
/// through every layer.
///
/// `pos0` is the absolute position of `toks[0]`. Returns the post-final-norm hidden per position (the
/// lm head is separate so a caller that only needs the boundary logits can skip 639 of 640 head
/// applications). ⚠ **The other axis of that skip is [`apply_lm_rows`]**: skipping positions still
/// leaves each surviving head application projecting all 151 936 ROWS, and a caller that wants the
/// logit of specific tokens — a cross-entropy probe, a cloze grade — should restrict the rows rather
/// than batch its way around the full head. Falls back to the sequential path while the layer trace is armed — the trace is a
/// per-position stream and a batch has no single one to append.
pub fn cpu_prefill_batched(
    m: &Model,
    st: &mut CpuState,
    pos0: usize,
    toks: &[usize],
    topk_arg: usize,
) -> Vec<Vec<f64>> {
    cpu_prefill_batched_with(m, st, pos0, toks, topk_arg, None)
}

/// [`cpu_prefill_batched`] with an optional device offload for the four projections. `off = None` is
/// the CPU path verbatim (still bit-exact against the sequential loop); `Some(..)` routes QKV / o /
/// gateup / down through [`ProjOffload::matmat`] and leaves norms, RoPE, attention and SwiGLU on the
/// CPU. The offload is NOT bit-identical (different f32 association inside the block fold) — the
/// gate for it is `servefold prefill --gpu`, which reports max |Δ|, max ULP and argmax agreement.
pub fn cpu_prefill_batched_with(
    m: &Model,
    st: &mut CpuState,
    pos0: usize,
    toks: &[usize],
    topk_arg: usize,
    off: Option<&mut dyn ProjOffload>,
) -> Vec<Vec<f64>> {
    cpu_prefill_batched_core(m, st, pos0, toks, topk_arg, off, None)
}

/// **The batched prefill for the COLD decode.** Same kernel, same chunking, same arithmetic — the
/// only difference is that the per-(position, head) attention is `cold_attn_head_into` instead of
/// the dense `attn_head_into`, and each layer seals the blocks its batch completed
/// (`cold_seal_range`) before anyone attends.
///
/// Legal for the same reason the dense batch is: the KV for the whole chunk is written BEFORE any
/// position attends, position `i` reads `0..=i` and never a later slot, and the seal only touches
/// blocks whose codes are already frozen. So `hidden`/`logits` are bit-identical to walking the
/// cold path one token at a time — which `servefold prefill --cold` checks rather than assumes.
pub fn cpu_prefill_batched_cold(
    m: &Model,
    cd: &mut ColdDecode,
    pos0: usize,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let (st, ix) = cd.split();
    cpu_prefill_batched_core(m, st, pos0, toks, 0, None, Some(ix))
}

#[allow(clippy::too_many_arguments)]
fn cpu_prefill_batched_core(
    m: &Model,
    st: &mut CpuState,
    pos0: usize,
    toks: &[usize],
    topk_arg: usize,
    mut off: Option<&mut dyn ProjOffload>,
    mut cold: Option<ColdIx<'_>>,
) -> Vec<Vec<f64>> {
    let c = &m.cfg;
    let n = toks.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || LAYER_TRACE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        // ⚠ The cold path does NOT take this fallback. `cpu_hidden` is the DENSE step and would
        // silently substitute full attention for the gather — the exact class of defect this repo
        // calls a silent no-op that reports a number. A batch of one is a legal batch, so cold
        // falls through to the loop below. Consequence, stated rather than hidden: the layer trace
        // is unavailable on the batched cold path (it is a per-position stream and a batch has no
        // single one), so arm the trace against the sequential cold decode.
        if cold.is_none() {
            return toks
                .iter()
                .enumerate()
                .map(|(i, &t)| cpu_hidden(m, st, pos0 + i, t, topk_arg))
                .collect();
        }
    }
    let topk = if topk_arg > 0 { topk_arg } else { env_topk() };
    let (hid, dff, hd) = (c.hidden, c.dff, c.hd);
    let (qn, kn) = (c.nh * hd, c.nkv * hd);
    let qkvm = m.layers[0].qkv.m;
    // flat position-major buffers, allocated once for the whole stack (the per-layer Vec-of-Vec form
    // cost ~6 allocations per position per layer).
    let mut x = vec![0f64; n * hid];
    for (i, &t) in toks.iter().enumerate() {
        for k in 0..hid {
            x[i * hid + k] = m.embed.cpu[t * hid + k] as f64;
        }
    }
    let mut h = vec![0f64; n * hid];
    let mut qkvs = vec![0f64; n * qkvm];
    let mut att = vec![0f64; n * qn];
    let mut acts = vec![0f64; n * dff];
    let mut proj32 = vec![0f32; n * qkvm.max(2 * dff)];
    // The re-anchor tables (`COLD_ANCHOR=on`, cold path only) — `(hd, theta, shift)`-dependent and so
    // shared by every layer AND every position in the batch; `None` on the dense path and by default.
    let anch = cold
        .as_ref()
        .and_then(|ix| ColdAnchor::for_span(c, ix.block, pos0 + n - 1));
    let pool = apeiron::map::hashtrinity::par::Pool::global();
    for (l, lw) in m.layers.iter().enumerate() {
        assert_eq!(lw.qkv.m, qkvm, "ragged qkv width across layers");
        // ── pre-norm (per position, independent) ──
        let (hp, xr) = (apeiron::map::hashtrinity::par::SendPtr(h.as_mut_ptr()), &x);
        pool.dispatch(n, |i| {
            // SAFETY: task i writes only h[i*hid..(i+1)*hid]; the barrier orders it before the read.
            let o = unsafe { std::slice::from_raw_parts_mut(hp.add(i * hid), hid) };
            cpu_rms_into(&xr[i * hid..(i + 1) * hid], &lw.ln1, c.eps, o);
        });
        // ── QKV over the batch ──
        let hrefs: Vec<&[f64]> = (0..n).map(|i| &h[i * hid..(i + 1) * hid]).collect();
        proj_into(&mut off, &lw.qkv, &hrefs, &mut proj32[..n * qkvm]);
        let qp = apeiron::map::hashtrinity::par::SendPtr(qkvs.as_mut_ptr());
        let p32 = &proj32;
        pool.dispatch(n, |i| {
            // SAFETY: task i owns qkvs[i*qkvm..(i+1)*qkvm].
            let qkv = unsafe { std::slice::from_raw_parts_mut(qp.add(i * qkvm), qkvm) };
            for (v, &s) in qkv.iter_mut().zip(&p32[i * qkvm..(i + 1) * qkvm]) {
                *v = s as f64;
            }
            if let Some(b) = &lw.qkv_bias {
                for (v, &bb) in qkv.iter_mut().zip(b) {
                    *v += bb as f64;
                }
            }
            if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
                cpu_qk_norm(qkv, qg, kg, c.nh, c.nkv, hd, c.eps);
            }
            let rope = rope_table(hd, c.theta, pos0 + i);
            cpu_rope_cached(&mut qkv[0..qn], c.nh, hd, &rope);
            cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, hd, &rope);
        });
        // ── KV for the WHOLE batch, before anyone attends (see the causality note above) ──
        for i in 0..n {
            let qkv = &qkvs[i * qkvm..(i + 1) * qkvm];
            for hh in 0..c.nkv {
                let kh: Vec<f64> = (0..hd).map(|j| qkv[qn + hh * hd + j]).collect();
                let vh: Vec<f64> = (0..hd).map(|j| qkv[qn + kn + hh * hd + j]).collect();
                st.kv_write(l, pos0 + i, hh, hd, c.nkv, &kh, &vh);
            }
        }
        // ── the cold SEAL for every block this batch completed, before anyone attends. Amortized
        // once per `block` over frozen codes, so it is O(blocks), not O(positions) ──
        if let Some(ix) = cold.as_mut() {
            cold_seal_range(c, st, ix, l, pos0, n);
        }
        // ── attention: (position, head) is the task grid, so the long tail of the causal triangle
        // spreads over the pool instead of one position's heads at a time ──
        let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
        let stx: &CpuState = st;
        let qr = &qkvs;
        let coldr = cold.as_ref();
        pool.dispatch(n * c.nh, |t| {
            let (i, hh) = (t / c.nh, t % c.nh);
            // SAFETY: (i, hh) owns att[i*qn + hh*hd .. +hd] — disjoint across tasks.
            let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(i * qn + hh * hd), hd) };
            let qh = &qr[i * qkvm + hh * hd..i * qkvm + (hh + 1) * hd];
            match coldr {
                Some(ix) => {
                    cold_attn_head_into(c, stx, ix, l, hh, pos0 + i, qh, anch.as_ref(), att_h)
                }
                None => attn_head_into(c, stx, l, hh, pos0 + i, qh, topk, att_h),
            }
        });
        // ── o-projection + residual ──
        let arefs: Vec<&[f64]> = (0..n).map(|i| &att[i * qn..(i + 1) * qn]).collect();
        proj_into(&mut off, &lw.o, &arefs, &mut proj32[..n * hid]);
        let xp = apeiron::map::hashtrinity::par::SendPtr(x.as_mut_ptr());
        let (p32, hp2) = (
            &proj32,
            apeiron::map::hashtrinity::par::SendPtr(h.as_mut_ptr()),
        );
        pool.dispatch(n, |i| {
            // SAFETY: task i owns x[i*hid..] and h[i*hid..].
            let xi = unsafe { std::slice::from_raw_parts_mut(xp.add(i * hid), hid) };
            for (v, &o) in xi.iter_mut().zip(&p32[i * hid..(i + 1) * hid]) {
                *v += o as f64;
            }
            let hi = unsafe { std::slice::from_raw_parts_mut(hp2.add(i * hid), hid) };
            cpu_rms_into(xi, &lw.ln2, c.eps, hi);
        });
        // ── A MoE LAYER HAS NO `gateup`/`down`, AND BATCHING IT DENSELY PANICS ──────────────────
        // On a mixture-of-experts checkpoint the FFN lives in `lw.experts`; `lw.gateup` is
        // `Proj::empty()`, so its `m` is 0 while the slice below is sized from `dff`.
        // `cpu_matmat_f32_into`'s `out.len() == b·m` gate then fires with `right: 0` — measured on
        // OLMoE through `Engine::generate` as `left: 59392, right: 0`, i.e. every MoE checkpoint
        // panicked the moment a prompt was long enough to take the BATCHED prefill. The decode step
        // was already routed (`attn.rs`); this is the prefill half of the same omission.
        //
        // The routed FFN is per-token by construction — each position picks its own experts, so
        // there is no shared row stream for a batched kernel to reuse, which is the whole reason
        // batching pays here. So MoE positions take `cpu_ffn`, the same routed path decode uses,
        // and the four ATTENTION projections above stay batched. This is not a stopgap awaiting a
        // kernel: a grouped GEMM needs the token→expert permutation (`unsloth-topology.md` §3),
        // which is a different kernel rather than this one widened.
        // SEQUENTIAL over positions, and that is a correctness constraint rather than a shortcut:
        // `cpu_ffn` reaches `cpu_matvec`, which dispatches on the same global pool this loop would
        // be dispatching from, and nesting a dispatch inside the single-batch dispatcher DEADLOCKS
        // (the trap `loaders.rs` names where it removed a `rayon::join` for the same reason — and
        // this comment exists because the first version of this branch hung on OLMoE for ten
        // minutes). The parallelism is inside the expert matvecs, where the rows are.
        if !lw.experts.is_empty() {
            for i in 0..n {
                let d = cpu_ffn(c, lw, l, &h[i * hid..(i + 1) * hid]);
                for (v, &o) in x[i * hid..(i + 1) * hid].iter_mut().zip(&d) {
                    *v += o;
                }
            }
            continue;
        }
        // ── SwiGLU MLP ──
        let h2refs: Vec<&[f64]> = (0..n).map(|i| &h[i * hid..(i + 1) * hid]).collect();
        proj_into(&mut off, &lw.gateup, &h2refs, &mut proj32[..n * 2 * dff]);
        let (ap, p32b) = (
            apeiron::map::hashtrinity::par::SendPtr(acts.as_mut_ptr()),
            &proj32,
        );
        pool.dispatch(n, |i| {
            // SAFETY: task i owns acts[i*dff..(i+1)*dff].
            let a = unsafe { std::slice::from_raw_parts_mut(ap.add(i * dff), dff) };
            let gu = &p32b[i * 2 * dff..(i + 1) * 2 * dff];
            for (j, v) in a.iter_mut().enumerate() {
                let g = gu[j] as f64;
                *v = g / (1.0 + (-g).exp()) * gu[dff + j] as f64;
            }
        });
        let drefs: Vec<&[f64]> = (0..n).map(|i| &acts[i * dff..(i + 1) * dff]).collect();
        proj_into(&mut off, &lw.down, &drefs, &mut proj32[..n * hid]);
        let (xp2, p32c) = (
            apeiron::map::hashtrinity::par::SendPtr(x.as_mut_ptr()),
            &proj32,
        );
        pool.dispatch(n, |i| {
            // SAFETY: task i owns x[i*hid..(i+1)*hid].
            let xi = unsafe { std::slice::from_raw_parts_mut(xp2.add(i * hid), hid) };
            for (v, &d) in xi.iter_mut().zip(&p32c[i * hid..(i + 1) * hid]) {
                *v += d as f64;
            }
        });
    }
    (0..n)
        .map(|i| cpu_rms(&x[i * hid..(i + 1) * hid], &m.final_norm, c.eps))
        .collect()
}

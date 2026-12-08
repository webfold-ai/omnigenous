//! **The gated delta rule on the device** — the recurrence that is 48 of Qwen3.8-27B's 64 blocks
//! and the one mechanism in that model with no GPU kernel at all.
//!
//! It is not attention: there is no KV cache and no softmax. Each v-head carries a FIXED `[hd, hd]`
//! state that every token decays, corrects by a rank-1 update, and reads. The state does not grow
//! with context, which is why only the 16 full-attention layers need a KV tier.
//!
//! The reference is `bedrock::serve::model::deltanet_step`, itself transcribed from llama.cpp's
//! `ggml_compute_forward_gated_delta_net`. Per v-head, exactly:
//!
//! ```text
//!   M[j][i] *= exp(g)                        decay, one scalar per head
//!   d[j]     = (v[j] − dot(M[j], k)) · beta  the delta rule's correction
//!   M[j]    += d[j] · k                      rank-1 update
//!   o[j]     = dot(M[j], q) / sqrt(hd)       readout
//! ```
//!
//! **The mapping is `lpr(hd)` lanes per row, `256/lpr(hd)` rows per workgroup, row-block
//! workgroups per head** ([`deltanet_rule_row_blocks`], [`deltanet_rule_lpr`]): within a token,
//! row `j` is touched only by its OWN lanes — decay, the `k` dot, the rank-1 update and the `q`
//! dot all read and write `M[j]` alone, and both dots reduce INSIDE the workgroup (a per-row tree
//! over the lane partials), so a row never crosses a workgroup boundary and no second-stage
//! reduction kernel is needed. The only cross-lane data is `k` and `q`, staged once per head. The
//! sequentiality of the delta rule is ACROSS tokens, not within one, and decode feeds tokens one
//! at a time regardless.
//!
//! Two passes over the row, not one, and the reason is the data dependence: `d[j]` needs the whole
//! `dot(M[j], k)` before the update can start, and the readout needs the UPDATED row. Fusing them
//! would compute the `q` dot against a half-updated state. The two passes are barrier PHASES of
//! one kernel (partials → tree → delta → update+dot → tree → readout); the decayed intermediate
//! `m0·decay` round-trips SHARED memory, not global — the state's global traffic stays one read
//! plus one write per token.
//!
//! **The state is stored TRANSPOSED** (`M[j][i] = S[i][j]`), as the reference stores it, so a row of
//! `M` is a column of `S` and every inner loop is a contiguous walk. Getting that backwards is
//! silent: the arithmetic still runs and the model still emits tokens.
//!
//! q/k heads are FEWER than v heads and the map is **modulo** (`kh = h % n_k_heads`), not divide —
//! head 17 reads q/k head 1, not head 5.

use super::*;

/// Lanes per row: the largest power of two ≤ 16 that divides `hd` — 16 on the real shape (hd 128,
/// 8-element slices), 8 on the pool's tiny fixture (hd 8, 1-element slices). A power of two so
/// the stride-halving reduction pairs lanes exactly.
#[must_use]
pub fn deltanet_rule_lpr(hd: u32) -> u32 {
    let mut lpr = RULE_LPR.max(1);
    while lpr > 1 && hd % lpr != 0 {
        lpr /= 2;
    }
    lpr
}

/// Lanes cooperating on one state row cap, and the workgroup's 256 lanes = `rows × lpr`.
pub const RULE_LPR: u32 = 16;

/// Bindings: 0 = `M` (f32, `n_v_heads·hd·hd`, read-write), 1 = `k`, 2 = `q` (f32, `n_k_heads·hd`,
/// already L2-normed), 3 = `v` (f32, `n_v_heads·hd`), 4 = `g` (f32, `n_v_heads`, the LOG decay),
/// 5 = `beta` (f32, `n_v_heads`, already sigmoid'd), 6 = `o` (f32, `n_v_heads·hd`, written).
/// Dispatch `(hd/16, n_v_heads, 1)` — see [`deltanet_rule_row_blocks`].
///
/// The isolation bench's fault, spread over lanes: the old form ran one workgroup per HEAD with
/// one lane per row — 128 of 256 lanes active on the real shape, each walking all `hd` elements
/// in program order, every element's load pinned under the store it may alias (~700 cycles per
/// element; 151 µs isolated against 13 µs of state traffic on the box's 3060). Now lane `l ∈
/// 0..lpr(hd)` of row `r` owns the contiguous `hd/lpr(hd)`-element slice `r·hd + l·(hd/lpr) ..`,
/// all 256 lanes are active, and the row blocks put `8·16 = 128` workgroups of 256 in flight on
/// the real shape (hd 128, lpr 16, 16 rows per workgroup).
///
/// The load/store structure is the point: the slice's `m0` values load STRAIGHT-LINE (no store
/// between them — nothing can alias, so the loads pipeline), the decayed intermediate
/// `m1 = m0·decay` lands in SHARED memory (not global), and pass 2 reads it back from shared and
/// stores only the final `m2`. One read + one write of the state in GLOBAL memory where the old
/// form read, wrote, re-read and re-wrote (2 MB against 4 MB on the real shape). Elementwise the
/// arithmetic is IDENTICAL to the two-pass form.
///
/// **The summation order is fixed by construction, and it changed.** Each dot is the row's
/// `lpr(hd)` lane partials (each a left-to-right sum of `hd/lpr` contiguous elements) combined by
/// a stride-halving pairing over the shared array — stride `lpr/2` down to 1; lane `l` adds slot
/// `l+stride` iff `l < stride`; one `wg_barrier` per stride. No atomics on floats and no
/// scheduling-dependent order: the pairing is a function of the lane id, so a run reproduces bit
/// for bit on the same card. The grouping differs from the old strict `i = 0..hd` walk, so the
/// last bits of `dot_k` — hence of `delta`, the stored state and `dot_q`, hence `o` — differ from
/// the one-lane form; `qwen4_device_tests` grade the chain against the CPU reference at worst
/// |dev| ≤ 5% of the row scale (their hardware-calibrated floor is ≈1.7% on this card), and the
/// `[gpuprof-acc]` walk prints the measured distance over the profile run.
///
/// **`off` = `(q, k, v)` element offsets into their bindings**, which is what lets a chain bind ONE
/// buffer three times instead of copying. The conv emits q, k and v fused in a single `[conv_dim]`
/// vector (q at 0, k at `key_dim`, v at `2·key_dim`) and Vulkan has no sub-buffer view here, so the
/// alternative is a copy stage — three transfers of the layer's whole activation, 48 times a token,
/// to move data that never left the device. Pass `(0, 0, 0)` with three distinct buffers for the
/// standalone form.
pub fn deltanet_rule_module(
    hd: u32,
    _n_v_heads: u32,
    n_k_heads: u32,
    off: (u32, u32, u32),
) -> Vec<u32> {
    const WG: u32 = 256;
    let lpr = deltanet_rule_lpr(hd);
    let rows = WG / lpr;
    debug_assert!(hd % lpr == 0, "lpr {lpr} must divide hd {hd}");
    let slice = (hd / lpr) as usize;
    debug_assert!(slice >= 1, "empty slice: hd {hd} lpr {lpr}");
    let mut k = Kb::new();
    let mm = k.ssbo_f(0);
    let kk = k.ssbo_f(1);
    let qq = k.ssbo_f(2);
    let vv = k.ssbo_f(3);
    let gg = k.ssbo_f(4);
    let bb = k.ssbo_f(5);
    let oo = k.ssbo_f(6);
    let (shk, shkp) = k.shared_f32(hd);
    let (shq, shqp) = k.shared_f32(hd);
    // one partial slot per lane: `row_in_wg·lpr + lane_in_row`. Both dots use it; each row's
    // slot 0 also carries dot_k → delta between the phases. And the decayed row m1, staged per
    // lane (`tid·slice + i`) so pass 2 never re-reads the state's global buffer.
    let (shp, shpp) = k.shared_f32(WG);
    let (shm, shmp) = k.shared_f32(WG * slice as u32);

    let tid = k.local_index();
    let h = k.gid_comp(1);

    let c0 = k.cu(0);
    let chd = k.cu(hd);
    let cwg = k.cu(WG);
    let clpr = k.cu(lpr);
    let crows = k.cu(rows);
    let cslice = k.cu(slice as u32);
    let cnk = k.cu(n_k_heads);
    // dispatch x is row blocks of 256-lane workgroups: workgroup id = global x / 256
    let gx = k.gid_comp(0);
    let blk = k.udiv(gx, cwg);

    // q/k heads are fewer than v heads and the map is MODULO, not divide.
    let kh = k.umod(h, cnk);
    let hbase = k.imul(kh, chd);
    let vhead = k.imul(h, chd);
    let (cqo, cko, cvo) = (k.cu(off.0), k.cu(off.1), k.cu(off.2));
    let qbase = k.iadd(hbase, cqo);
    let kbase = k.iadd(hbase, cko);
    let vbase = k.iadd(vhead, cvo);
    // `o` is its own buffer and is NOT offset — the readout is the layer's product, not a window
    // into the fused activation.
    let obase = vhead;
    let chdhd = k.cu(hd * hd);
    let mbase = k.imul(h, chdhd);

    // one scalar per head: the decay is exp(g), the correction step is beta
    let gv = k.load_f(gg, h);
    let decay = k.ext1(GLSL_EXP, gv);
    let beta = k.load_f(bb, h);
    // `1/sqrt(hd)` is a compile-time constant — no reason to compute it per invocation
    let scale = k.cf(1.0f32 / (hd as f32).sqrt());

    // this lane's row (wholly inside this workgroup) and the lane's contiguous slice of it
    let row_wg = k.udiv(tid, clpr);
    let l = k.umod(tid, clpr);
    let brow = k.imul(blk, crows);
    let row = k.iadd(brow, row_wg);
    let rrow = k.imul(row, chd);
    let rowbase = k.iadd(mbase, rrow);
    let lslice = k.imul(l, cslice);
    let sbase = k.iadd(rowbase, lslice);
    let wbase = k.imul(row_wg, clpr);
    let pbase = k.iadd(wbase, l);
    let pbase0 = wbase;
    // rows past `hd` (the overhang when rows does not divide hd) do nothing; their barriers stay
    // uniform at top level and their shared slots only ever hold garbage nothing reads.
    let row_ok = k.ult(row, chd);

    // stage this head's k and q once; every row below reads all of both
    k.loop_step(tid, chd, cwg, |k, i| {
        let ki = k.iadd(kbase, i);
        let kvv = k.load_f(kk, ki);
        k.shared_store(shk, shkp, i, kvv);
        let qi = k.iadd(qbase, i);
        let qvv = k.load_f(qq, qi);
        k.shared_store(shq, shqp, i, qvv);
    });
    k.wg_barrier();

    // ── pass 1: the slice loads straight-line, then the decay·k dot into the lane's partial,
    // with the decayed m1 staged to SHARED for pass 2. One guard block per phase: an SSA value
    // defined in one selection's true-block does not dominate a later block's use, so NOTHING
    // crosses blocks — each phase loads what it needs inside its own block.
    k.iff(row_ok, |k| {
        let mut m0 = Vec::with_capacity(slice);
        let mut kvv = Vec::with_capacity(slice);
        for i in 0..slice {
            let si = k.cu(i as u32);
            let aidx = k.iadd(sbase, si);
            m0.push(k.load_f(mm, aidx));
            let sidx = k.iadd(lslice, si);
            kvv.push(k.shared_load(shk, shkp, sidx));
        }
        let mslot = k.imul(tid, cslice);
        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        for i in 0..slice {
            let m1 = k.fmul(m0[i], decay);
            let si2 = k.cu(i as u32);
            let midx = k.iadd(mslot, si2);
            k.shared_store(shm, shmp, midx, m1);
            let p = k.fmul(m1, kvv[i]);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, p);
            k.store_var(acc, a1);
        }
        let av = k.load_var_f(acc);
        k.shared_store(shp, shpp, pbase, av);
    });
    k.wg_barrier();
    // per-row tree over the lpr lane partials: stride lpr/2 down to 1, lane l adds slot
    // l+stride iff l < stride, one barrier per stride — the pairing is fixed by the lane id.
    let mut st = lpr / 2;
    while st >= 1 {
        let cs = k.cu(st);
        let act = k.ult(l, cs);
        k.iff(act, |k| {
            let a = k.shared_load(shp, shpp, pbase);
            let bidx = k.iadd(pbase, cs);
            let b = k.shared_load(shp, shpp, bidx);
            let r = k.fadd(a, b);
            k.shared_store(shp, shpp, pbase, r);
        });
        k.wg_barrier();
        st /= 2;
    }
    // dot_k sits in the row's slot 0; the row's lane 0 folds it into delta = (v − dot_k)·beta
    // and OVERWRITES the slot — one barrier later every lane of the row reads the same delta.
    let lead = k.e(OP_IEQ, k.bool_t, &[l, c0]);
    k.iff(row_ok, |k| {
        k.iff(lead, |k| {
            let dot_k = k.shared_load(shp, shpp, pbase0);
            let vidx = k.iadd(vbase, row);
            let vj = k.load_f(vv, vidx);
            let diff = k.fsub(vj, dot_k);
            let delta = k.fmul(diff, beta);
            k.shared_store(shp, shpp, pbase0, delta);
        });
    });
    k.wg_barrier();
    let delta = k.shared_load(shp, shpp, pbase0);

    // ── pass 2: m2 = m1 + delta·k (m1 re-read from shared), the ONLY global state write, and
    // the updated row dotted with q. Elementwise identical to the old two-pass form — only the
    // dot groupings changed (the doc above states the consequence).
    k.iff(row_ok, |k| {
        let mut m1v = Vec::with_capacity(slice);
        let mut kvv2 = Vec::with_capacity(slice);
        let mut qvv = Vec::with_capacity(slice);
        let mslot = k.imul(tid, cslice);
        for i in 0..slice {
            let si = k.cu(i as u32);
            let midx = k.iadd(mslot, si);
            m1v.push(k.shared_load(shm, shmp, midx));
            let sidx = k.iadd(lslice, si);
            kvv2.push(k.shared_load(shk, shkp, sidx));
            qvv.push(k.shared_load(shq, shqp, sidx));
        }
        let acc2 = k.fvar_f();
        let z2 = k.cf(0.0);
        k.store_var(acc2, z2);
        for i in 0..slice {
            let dk = k.fmul(delta, kvv2[i]);
            let m2 = k.fadd(m1v[i], dk);
            let si2 = k.cu(i as u32);
            let gidx = k.iadd(sbase, si2);
            k.store_f(mm, gidx, m2);
            let p = k.fmul(m2, qvv[i]);
            let a0 = k.load_var_f(acc2);
            let a1 = k.fadd(a0, p);
            k.store_var(acc2, a1);
        }
        let av2 = k.load_var_f(acc2);
        k.shared_store(shp, shpp, pbase, av2);
    });
    k.wg_barrier();
    st = lpr / 2;
    while st >= 1 {
        let cs = k.cu(st);
        let act = k.ult(l, cs);
        k.iff(act, |k| {
            let a = k.shared_load(shp, shpp, pbase);
            let bidx = k.iadd(pbase, cs);
            let b = k.shared_load(shp, shpp, bidx);
            let r = k.fadd(a, b);
            k.shared_store(shp, shpp, pbase, r);
        });
        k.wg_barrier();
        st /= 2;
    }
    // the readout: one store per row, the row's lane 0
    k.iff(row_ok, |k| {
        k.iff(lead, |k| {
            let dot_q = k.shared_load(shp, shpp, pbase0);
            let oidx = k.iadd(obase, row);
            let ov = k.fmul(dot_q, scale);
            k.store_f(oo, oidx, ov);
        });
    });

    k.finish(WG)
}

/// The dispatch-x row-block count for [`deltanet_rule_module`]: the head's `hd` rows split into
/// blocks of `256/lpr(hd)` rows — 8 blocks × 16 v-heads = 128 workgroups of 256 lanes on the real
/// shape (hd 128), against the old one-workgroup-per-head's 16. A row is [`deltanet_rule_lpr`]
/// lanes of `hd/lpr` elements, so a row never crosses a workgroup boundary and both dots reduce
/// inside their workgroup.
#[must_use]
pub fn deltanet_rule_row_blocks(hd: u32) -> u32 {
    let rows = 256 / deltanet_rule_lpr(hd);
    hd.div_ceil(rows)
}

/// [`deltanet_rule_module`] as bytes.
pub fn deltanet_rule_bytes(
    hd: u32,
    n_v_heads: u32,
    n_k_heads: u32,
    off: (u32, u32, u32),
) -> Vec<u8> {
    words_to_bytes(&deltanet_rule_module(hd, n_v_heads, n_k_heads, off))
}

/// **The causal depthwise conv + SiLU, and the conv history's shift, in one kernel.**
///
/// One thread per CHANNEL, and that is what makes the state shift safe to do here rather than in a
/// second pass: channel `ch` owns `state[ch·taps .. (ch+1)·taps]` outright, so the read-then-write
/// walk races nothing. Doing it as a separate dispatch would cost a second barrier per layer across
/// 48 layers for no correctness gain.
///
/// The conv weights are **channel-major** — `w[ch·d_conv + r]` — which is what BOTH the HF
/// `[conv_dim, 1, d_conv]` and the GGUF `[4, 6144]` layouts already are (ggml's `ne[0]` is the
/// fastest-varying dimension, so `[4, 6144]` is 6144 groups of 4, not 4 rows of 6144). A transposed
/// read is still a well-formed convolution over the wrong weights, and silent.
///
/// The tap window is `[state ... , this token]`: the newest sample is the LAST tap, and the history
/// then drops its oldest and appends this token's PRE-conv value.
///
/// Bindings: 0 = `qkv` (f32, `conv_dim`, the projection's output), 1 = `w` (f32,
/// `conv_dim·d_conv`), 2 = `state` (f32, `conv_dim·(d_conv−1)`, read-write), 3 = `y` (f32,
/// `conv_dim`, written). Dispatch ≥ `conv_dim`.
///
/// **`segs` — the projection's split-K fold.** When the fused qkv gemv ran `fold=true` (its
/// stage-1 partials land in the buffer, no F32 stage-2 reduce), `qkv` holds `segs` partial
/// rows of `conv_dim` and this kernel finalises row 0 in place: the token value is
/// `Σ_j qkv[j·conv_dim + ch]`, summed ascending — the SAME order `gemv_bytes(m, s)`'s F32
/// reduce used, so the fold is that second launch's exact replacement, not an approximation.
/// `segs = 1` reads row 0 only, byte-identical to the pre-fold module.
pub fn deltanet_conv_silu_module(conv_dim: u32, d_conv: u32, segs: u32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    let taps = d_conv - 1;
    let mut k = Kb::new();
    let qkv = k.ssbo_f(0);
    let ww = k.ssbo_f(1);
    let st = k.ssbo_f(2);
    let yy = k.ssbo_f(3);

    let ch = k.gid_comp(0);
    let ccd = k.cu(conv_dim);
    let guard = k.ult(ch, ccd);
    k.iff(guard, |k| {
        let cdc = k.cu(d_conv);
        let ctaps = k.cu(taps);
        let kb = k.imul(ch, cdc);
        let sb = k.imul(ch, ctaps);
        let c0 = k.cu(0);

        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        // the history taps, oldest first
        k.loop_u(c0, ctaps, |k, r| {
            let wi = k.iadd(kb, r);
            let si = k.iadd(sb, r);
            let p = {
                let a = k.load_f(ww, wi);
                let b = k.load_f(st, si);
                k.fmul(a, b)
            };
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, p);
            k.store_var(acc, a1);
        });
        // and this token, which is the LAST tap — itself the FOLD of the projection's
        // split-K partial rows when the gemv ran fold=true: `segs` rows, ascending, the F32
        // reduce's own order (`segs = 1` is the pre-fold single-row read)
        let xv = if segs == 1 {
            k.load_f(qkv, ch)
        } else {
            let crow = k.cu(conv_dim);
            let csegs = k.cu(segs);
            let xacc = k.fvar_f();
            k.store_var(xacc, z);
            k.loop_u(c0, csegs, |k, r| {
                let ro = k.imul(r, crow);
                let xi = k.iadd(ro, ch);
                let v = k.load_f(qkv, xi);
                let a0 = k.load_var_f(xacc);
                let a1 = k.fadd(a0, v);
                k.store_var(xacc, a1);
            });
            k.load_var_f(xacc)
        };
        let wl = {
            let i = k.iadd(kb, ctaps);
            k.load_f(ww, i)
        };
        let p = k.fmul(wl, xv);
        let a0 = k.load_var_f(acc);
        let a = k.fadd(a0, p);

        // SiLU: a / (1 + exp(−a))
        let f = k.float;
        let na = k.e(OP_FNEG, f, &[a]);
        let ea = k.ext1(GLSL_EXP, na);
        let one = k.cf(1.0);
        let den = k.fadd(one, ea);
        let sil = k.fdiv(a, den);
        k.store_f(yy, ch, sil);

        // advance the history: drop the oldest, append this token's PRE-conv value. Emitted only
        // when there is a history to shift — `d_conv = 1` is a pointwise conv and has none, and a
        // `taps − 1` computed on `u32` would wrap to 4 294 967 295.
        if taps >= 1 {
            if taps >= 2 {
                let cshift = k.cu(taps - 1);
                k.loop_u(c0, cshift, |k, r| {
                    let d = k.iadd(sb, r);
                    let s = {
                        let one_ = k.cu(1);
                        let rp = k.iadd(r, one_);
                        k.iadd(sb, rp)
                    };
                    let v = k.load_f(st, s);
                    k.store_f(st, d, v);
                });
            }
            let last = {
                let t = k.cu(taps - 1);
                k.iadd(sb, t)
            };
            k.store_f(st, last, xv);
        }
    });
    k.finish(LOCAL)
}

/// **Per-head L2 normalise, in place** — `x / sqrt(Σx² + eps)`.
///
/// NOT an RMS norm, and the difference is not cosmetic: the reference calls `ggml_l2_norm`, which
/// has **no `1/n`** and **no learned gain**. Reusing [`qk_norm_module`](super::qk_norm_module) here
/// would scale every key by `sqrt(hd)` = 11.3 — finite, plausible, and wrong in a way the delta
/// rule absorbs into `beta` rather than blowing up.
///
/// `off` lets q and k be normalised inside the SAME fused `y` buffer (q at 0, k at `key_dim`); it is
/// baked per module, so a layer builds two pipelines off one kernel.
///
/// Bindings: 0 = `x` (f32, read-write). Dispatch ≥ `heads`.
pub fn deltanet_l2_heads_module(heads: u32, hd: u32, eps: f32, off: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let h = k.gid_comp(0);
    let ch = k.cu(heads);
    let guard = k.ult(h, ch);
    k.iff(guard, |k| {
        let chd = k.cu(hd);
        let coff = k.cu(off);
        let base = {
            let b0 = k.imul(h, chd);
            k.iadd(b0, coff)
        };
        let c0 = k.cu(0);
        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        k.loop_u(c0, chd, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
        });
        let ss = k.load_var_f(acc);
        let ce = k.cf(eps);
        let se = k.fadd(ss, ce);
        let inv = k.ext1(GLSL_INVERSE_SQRT, se);
        k.loop_u(c0, chd, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let o = k.fmul(v, inv);
            k.store_f(x, idx, o);
        });
    });
    k.finish(1)
}

/// **The two per-head scalars the delta rule consumes** — `beta` and the LOG decay `g`.
///
/// `beta ← sigmoid(beta_raw)` and `g ← softplus(alpha + dt_bias) · a`, where `a` already carries
/// `−exp(A_log)` so the forward only multiplies. Both are computed in place, which is what lets the
/// rule kernel read bindings 4 and 5 with no copy between them.
///
/// **Softplus is emitted as `max(t, 0) + log(1 + exp(−|t|))`, not as `log(1 + exp(t))`.** The naive
/// form overflows f32 at `t > 88`, and the reference guards it with a `t > 20` branch. The form
/// here needs no branch and no threshold: `exp(−|t|)` stays inside `(0, 1]` whatever the input, so
/// the `log` never sees a large argument.
///
/// That the two forms agree is not asserted here, it is MEASURED: `deltanet_gpu_layer`'s CPU arm
/// runs the reference's branch form and this kernel runs the reformulation, on the same `alpha` and
/// `dt_bias`, and `g` feeds `exp(g)` — a decay, so any disagreement compounds through the sequence
/// rather than cancelling. 64 carried tokens at 48 heads agree to 8.44e−6 on the recurrent state.
///
/// Bindings: 0 = `beta` (f32, `n_v_heads`, read-write: raw in, sigmoid out), 1 = `g` (f32,
/// `n_v_heads`, read-write: `alpha` in, log-decay out), 2 = `dt_bias`, 3 = `a`. Dispatch ≥
/// `n_v_heads`.
///
/// **`segs` — the projections' split-K fold**, the same contract as
/// [`deltanet_conv_silu_module`]'s: when the `b` and `a` gemvs ran `fold=true`, `beta` and
/// `g` hold `segs` partial rows of `n_v_heads` and this kernel finalises row 0 in place,
/// ascending `j` — the F32 reduce's own order, its exact replacement. `segs = 1` reads row 0
/// only, byte-identical to the pre-fold module.
pub fn deltanet_gk_module(n_v_heads: u32, segs: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let bb = k.ssbo_f(0);
    let gg = k.ssbo_f(1);
    let dt = k.ssbo_f(2);
    let aa = k.ssbo_f(3);
    let h = k.gid_comp(0);
    let cnv = k.cu(n_v_heads);
    let c0 = k.cu(0);
    let csegs = k.cu(segs);
    let guard = k.ult(h, cnv);
    k.iff(guard, |k| {
        let f = k.float;
        let one = k.cf(1.0);
        let zero = k.cf(0.0);

        // beta = sigmoid(beta_raw), the fold of the b projection's partial rows (segs > 1)
        let braw = if segs == 1 {
            k.load_f(bb, h)
        } else {
            let bacc = k.fvar_f();
            k.store_var(bacc, zero);
            k.loop_u(c0, csegs, |k, r| {
                let ro = k.imul(r, cnv);
                let bi = k.iadd(ro, h);
                let v = k.load_f(bb, bi);
                let a0 = k.load_var_f(bacc);
                let a1 = k.fadd(a0, v);
                k.store_var(bacc, a1);
            });
            k.load_var_f(bacc)
        };
        let nb = k.e(OP_FNEG, f, &[braw]);
        let eb = k.ext1(GLSL_EXP, nb);
        let db = k.fadd(one, eb);
        let beta = k.fdiv(one, db);
        k.store_f(bb, h, beta);

        // g = softplus(alpha + dt_bias) · a, alpha the fold of the a projection's partials
        let al = if segs == 1 {
            k.load_f(gg, h)
        } else {
            let aacc = k.fvar_f();
            k.store_var(aacc, zero);
            k.loop_u(c0, csegs, |k, r| {
                let ro = k.imul(r, cnv);
                let gi = k.iadd(ro, h);
                let v = k.load_f(gg, gi);
                let a0 = k.load_var_f(aacc);
                let a1 = k.fadd(a0, v);
                k.store_var(aacc, a1);
            });
            k.load_var_f(aacc)
        };
        let bias = k.load_f(dt, h);
        let t = k.fadd(al, bias);
        let at = k.ext1(GLSL_FABS, t);
        let nat = k.e(OP_FNEG, f, &[at]);
        let ent = k.ext1(GLSL_EXP, nat);
        let l1 = k.fadd(one, ent);
        let lg = k.ext1(GLSL_LOG, l1);
        let pos = k.ext2(GLSL_FMAX, t, zero);
        let sp = k.fadd(pos, lg);
        let av = k.load_f(aa, h);
        let g = k.fmul(sp, av);
        k.store_f(gg, h, g);
    });
    k.finish(1)
}

/// **The gated output norm** — `o ← RMSNorm(o) · norm · gate(z)`, per v-head, in place.
///
/// This is an RMS norm (it HAS the `1/n` and it HAS a learned gain), unlike the L2 above, and the
/// two sit four lines apart in the reference. The gain is indexed by `j` WITHIN the head — one
/// `[head_v_dim]` vector shared by all 48 heads, not a `[value_dim]` vector.
///
/// **`gate_sigmoid` is the qwen4exp fork** (bedrock `DeltaNetCfg::gate_sigmoid`, loaders.rs: "THE
/// qwen4exp difference from qwen35's GDN"): qwen35's gated delta-net gates with **silu(z)**, the
/// qwen4exp stacks gate with **sigmoid(z)** at the same z — `deltanet_gated_norm`'s own fork, which
/// the qwen4 load tests pin against hand values. The module bakes the fork at build (a module
/// constant, not a shader branch), so a chain passes ITS config's flag: qwen35 keeps `false`
/// (byte-identical to the pre-fork module), qwen4exp passes `true`. A wrong flag is not a
/// degradation — silu(z) = z·sigmoid(z) differs by a factor of z, which the delta rule absorbs
/// into the state and the logits show as a divergence — so the fixture gate grades it.
///
/// Bindings: 0 = `o` (f32, `n_v_heads·hd`, read-write), 1 = `z` (f32, `n_v_heads·hd`, the gate
/// projection, un-activated), 2 = `norm` (f32, `hd`). Dispatch ≥ `n_v_heads`.
///
/// **`segs` — the z projection's split-K fold** (`deltanet_conv_silu_module`'s contract): when
/// the z gemv ran `fold=true`, `z` holds `segs` partial rows of `n_v_heads·hd` and the gate
/// value finalises row 0 in place, ascending `j` — the F32 reduce's own order. `o` is the
/// delta rule's own output, never split, and reads row 0 only whatever `segs` is. `segs = 1`
/// reads row 0 only, byte-identical to the pre-fold module.
pub fn deltanet_gate_norm_module(
    hd: u32,
    n_v_heads: u32,
    eps: f32,
    gate_sigmoid: bool,
    segs: u32,
) -> Vec<u32> {
    let mut k = Kb::new();
    let oo = k.ssbo_f(0);
    let zz = k.ssbo_f(1);
    let nn = k.ssbo_f(2);
    let h = k.gid_comp(0);
    let cnv = k.cu(n_v_heads);
    let guard = k.ult(h, cnv);
    k.iff(guard, |k| {
        let f = k.float;
        let chd = k.cu(hd);
        let base = k.imul(h, chd);
        let c0 = k.cu(0);
        let acc = k.fvar_f();
        let z0 = k.cf(0.0);
        // the z fold's scratch: declared here (not in the hd loop below — this builder's
        // variables live where they are declared, and the loop body runs many times), and
        // rewritten by the fold before it is ever read
        let crow = k.cu(n_v_heads * hd);
        let csegs = k.cu(segs);
        let vacc = k.fvar_f();
        k.store_var(acc, z0);
        k.loop_u(c0, chd, |k, j| {
            let idx = k.iadd(base, j);
            let v = k.load_f(oo, idx);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
        });
        let ss = k.load_var_f(acc);
        let invn = k.cf(1.0 / hd as f32);
        let mean = k.fmul(ss, invn);
        let ce = k.cf(eps);
        let me = k.fadd(mean, ce);
        let inv = k.ext1(GLSL_INVERSE_SQRT, me);
        let one = k.cf(1.0);
        k.loop_u(c0, chd, |k, j| {
            let idx = k.iadd(base, j);
            let v = k.load_f(oo, idx);
            let gain = k.load_f(nn, j);
            // z's value: the z projection's split-K fold (segs rows, ascending, the F32
            // reduce's own order); segs = 1 is the pre-fold read of row 0
            let zv = if segs == 1 {
                k.load_f(zz, idx)
            } else {
                k.store_var(vacc, z0);
                k.loop_u(c0, csegs, |k, r| {
                    let ro = k.imul(r, crow);
                    let zi = k.iadd(ro, idx);
                    let t = k.load_f(zz, zi);
                    let a0 = k.load_var_f(vacc);
                    let a1 = k.fadd(a0, t);
                    k.store_var(vacc, a1);
                });
                k.load_var_f(vacc)
            };
            let nz = k.e(OP_FNEG, f, &[zv]);
            let ez = k.ext1(GLSL_EXP, nz);
            let dz = k.fadd(one, ez);
            // the fork: silu(z) = z/(1+e⁻ᶻ) (qwen35), sigmoid(z) = 1/(1+e⁻ᶻ) (qwen4exp)
            let gate = if gate_sigmoid {
                k.fdiv(one, dz)
            } else {
                k.fdiv(zv, dz)
            };
            let sz = gate;
            let t0 = k.fmul(v, inv);
            let t1 = k.fmul(t0, gain);
            let out = k.fmul(t1, sz);
            k.store_f(oo, idx, out);
        });
    });
    k.finish(1)
}

/// [`deltanet_conv_silu_module`] as bytes.
pub fn deltanet_conv_silu_bytes(conv_dim: u32, d_conv: u32, segs: u32) -> Vec<u8> {
    words_to_bytes(&deltanet_conv_silu_module(conv_dim, d_conv, segs))
}

/// [`deltanet_l2_heads_module`] as bytes.
pub fn deltanet_l2_heads_bytes(heads: u32, hd: u32, eps: f32, off: u32) -> Vec<u8> {
    words_to_bytes(&deltanet_l2_heads_module(heads, hd, eps, off))
}

/// [`deltanet_gk_module`] as bytes.
pub fn deltanet_gk_bytes(n_v_heads: u32, segs: u32) -> Vec<u8> {
    words_to_bytes(&deltanet_gk_module(n_v_heads, segs))
}

/// [`deltanet_gate_norm_module`] as bytes.
pub fn deltanet_gate_norm_bytes(
    hd: u32,
    n_v_heads: u32,
    eps: f32,
    gate_sigmoid: bool,
    segs: u32,
) -> Vec<u8> {
    words_to_bytes(&deltanet_gate_norm_module(
        hd,
        n_v_heads,
        eps,
        gate_sigmoid,
        segs,
    ))
}

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

//! One (layer, q-head) attention read (`attn_head_into`) and the single-token forward that calls
//! it (`cpu_hidden`) — the sequential path the batched prefill re-uses verbatim.

use super::*;

/// `DEC_MEASURE_PR` read ONCE. It was a `std::env::var` **inside [`attn_head_into`]**, i.e. per
/// (layer, q-head, position): at 0.5B (24 layers × 14 heads) that is **336 env-lock acquisitions
/// per decoded token and 215 040 per 640-token [`cpu_prefill_batched`] window** — and the heads run
/// on the pool, so every one of them contends for the same global lock inside the parallel section.
/// [`portable_forced`] names this exact class one file over (*"a getenv per matvec takes the env
/// lock ~97×/token"*); this is the same defect at 3.5× the rate. `OnceLock` ⇒ the value cannot be
/// flipped mid-process, which is what the matvec face already accepts and what every consumer of
/// this flag does (set it in the environment before the run).
pub(crate) fn dec_measure_pr() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("DEC_MEASURE_PR").is_some())
}

/// `SERVEFOLD_TOPK` read ONCE — the same hoist, at 1 getenv/token on the decode path and
/// 1/window on the batched one. Shared by [`cpu_hidden`] and [`cpu_prefill_batched_core`] so the
/// two paths cannot read different values and the sparse read stays the same read in both.
pub(crate) fn env_topk() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("SERVEFOLD_TOPK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// **One (layer, q-head) attention read at `pos`** — the sequential decode's inner loop, lifted out of
/// [`cpu_hidden`] so the BATCHED prefill ([`cpu_prefill_batched`]) runs the SAME code rather than a
/// second copy of it. That is the bit-exactness argument for the attention stage: not "the two
/// reductions agree numerically" (they would not have to — f32 addition is not associative, and a
/// reordered softmax accumulation differs in the last ULP) but "there is only one reduction".
///
/// `qh` is this head's roped query (`hd` values); `st` is read-only here — every key/value this read
/// touches was written by `kv_write` before the call, which is what lets a whole batch of positions
/// write their KV first and then attend in parallel: position `i` reads `0..=i`, and positions past
/// `i` in the same batch are invisible to it, so batching cannot break causality.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_head_into(
    c: &Config,
    st: &CpuState,
    l: usize,
    hh: usize,
    pos: usize,
    qh: &[f64],
    topk: usize,
    att_h: &mut [f64],
) {
    let scale = 1.0 / (c.hd as f64).sqrt();
    let group = c.nh / c.nkv;
    let kvh = hh / group;
    let len = pos + 1;
    // scores: i-outer, s-inner — kc is i-major with s contiguous, so the walk is
    // sequential bytes (the old s-outer form strode kv_cap() bytes per element and was
    // the depth-1024 slowdown). f32 accumulation: i8→f32 widens 8-wide where f64 was
    // half the SIMD width; the score is an int8 dot, f32 holds it exactly enough.
    let mut sc32 = vec![0f32; len];
    for (i, &qi8) in qh.iter().enumerate() {
        let qv = qi8 as f32;
        let krow = &st.kc[l][(kvh * c.hd + i) * kv_cap()..(kvh * c.hd + i) * kv_cap() + len];
        for (scs, &kb) in sc32.iter_mut().zip(krow) {
            *scs += qv * kb as f32;
        }
    }
    let mut sc = vec![0f64; len];
    let mut mx = f64::NEG_INFINITY;
    for (s, scs) in sc.iter_mut().enumerate() {
        *scs = sc32[s] as f64 * st.ks[l][s * c.nkv + kvh] as f64 * scale;
        mx = mx.max(*scs);
    }
    // top-A threshold (the A-th largest score); keys below it are dropped from the read unless
    // they are a sink (first 4) or in the recent window (last 64) — coherence anchors.
    let thresh = if topk > 0 && len > topk {
        let mut v: Vec<f64> = sc.clone();
        v.sort_unstable_by(|a, b| b.total_cmp(a));
        v[topk - 1]
    } else {
        f64::NEG_INFINITY
    };
    // QUALITY cut (`READ_DROP` = δ): the threshold is the score of the last position needed to
    // cover `1 − δ` of the mass. Same anchor exemptions as the top-A cut — sinks and the recent
    // window are coherence structure, not mass, and `[FIDELITY]` measured that dropping them is
    // not a mass-sized error. δ and A compose by taking the STRICTER (higher) threshold.
    let dthresh = {
        let d = f64::from_bits(READ_DROP.load(std::sync::atomic::Ordering::Relaxed));
        if (d == -2.0 || d == -3.0) && len > 8 {
            let pr_rung = d == -3.0;
            // **THE DERIVED BUDGET — no δ, no tuning.** `SparseAttentionBudget`:
            // `heavy_count_le_PR` bounds the heavy-key count by `PR = 1/Σp²`, `PR_le_perplexity`
            // gives `PR ≤ exp H(p)` (Rényi R₂ ≤ R₁), and `budget_ceil_ppl_valid` chains them:
            // **`A = ⌈PPL⌉` is a valid budget**, read off THIS head's own attention shape at THIS
            // step. The sound cut is the `PR = exp H₂` end of that inequality — the SMALLEST
            // valid budget, which is why `[QCUT]` measured it starved. `PPL = exp H₁` is the
            // other end, and the ratio `PPL/PR` is a pure shape quantity: it differs per model
            // WITHOUT anyone choosing it, which is the whole point.
            let mut v: Vec<f64> = sc.iter().map(|z| (z - mx).exp()).collect();
            let tf: f64 = v.iter().sum();
            let mut h = 0.0f64;
            let mut s2 = 0.0f64;
            for &e in &v {
                let p = e / tf;
                if p > 0.0 {
                    h -= p * p.ln();
                }
                s2 += p * p;
            }
            // `-2` ⇒ the R₁ rung `A = ⌈PPL⌉`; `-3` ⇒ the tighter R₂ rung `A = ⌈PR⌉`. Both are
            // derived from this head's own shape — `PR_le_perplexity` is the inequality that
            // orders them, and which rung a model NEEDS is the scale question.
            let a = if pr_rung {
                (1.0 / s2).ceil()
            } else {
                h.exp().ceil()
            }
            .max(1.0)
            .min(len as f64) as usize;
            READ_KEPT.fetch_add(a as u64, std::sync::atomic::Ordering::Relaxed);
            READ_SEEN.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
            READ_PR.fetch_add(
                (1.0 / s2 * 1000.0) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            READ_PPL.fetch_add(
                (h.exp() * 1000.0) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            READ_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            v.sort_unstable_by(|x, y| y.total_cmp(x));
            v[a - 1].ln() + mx
        } else if d < 0.0 && len > 8 {
            // SENTINEL δ<0 ⇒ the SOUND cut `{s : p ≥ Σp²}` on the READ. This is the criterion
            // `[TLB]` prices against, so grading it in bits/token is what says whether that
            // pricing was measuring a sufficient support or a starved one.
            let mut v: Vec<f64> = sc.iter().map(|z| (z - mx).exp()).collect();
            let tf: f64 = v.iter().sum();
            let s2: f64 = v
                .iter()
                .map(|&e| {
                    let p = e / tf;
                    p * p
                })
                .sum();
            v.retain(|&e| e / tf >= s2);
            READ_KEPT.fetch_add(v.len() as u64, std::sync::atomic::Ordering::Relaxed);
            READ_SEEN.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
            (s2 * tf).ln() + mx
        } else if d > 0.0 && len > 8 {
            let mut v: Vec<f64> = sc.iter().map(|z| (z - mx).exp()).collect();
            let tf: f64 = v.iter().sum();
            v.sort_unstable_by(|a, b| b.total_cmp(a));
            let (mut acc, mut cut, need) = (0.0, f64::NEG_INFINITY, (1.0 - d) * tf);
            let mut n = 0u64;
            for e in v {
                acc += e;
                n += 1;
                if acc >= need {
                    cut = e;
                    break;
                }
            }
            READ_KEPT.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            READ_SEEN.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
            if cut.is_finite() {
                cut.ln() + mx
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        }
    };
    let lim = thresh.max(dthresh);
    let bounded = topk > 0 && len > topk || dthresh.is_finite();
    let keep = |s: usize| !bounded || s < 4 || s + 64 >= len || sc[s] >= lim;
    if dec_measure_pr() && len > 8 {
        let tf: f64 = sc.iter().map(|z| (z - mx).exp()).sum();
        let s2: f64 = sc
            .iter()
            .map(|z| {
                let p = (z - mx).exp() / tf;
                p * p
            })
            .sum();
        eprintln!(
            "PR layer {l} head {hh} len {len}: PR={:.1} ({:.1}% of ctx)",
            1.0 / s2,
            100.0 / s2 / len as f64
        );
    }
    // softmax weights ONCE per position (the old value loop recomputed exp per (i, s) —
    // hd× the exps; and exp once, not once for the total and again for the weight),
    // then values s-outer: vc rows are contiguous in i, f32 lanes.
    let mut wts = vec![0f64; len];
    let mut tot = 0f64;
    for s in 0..len {
        if keep(s) {
            let e = fast_exp((sc[s] - mx) as f32) as f64;
            wts[s] = e;
            tot += e;
        }
    }
    if WCAP_ON.load(std::sync::atomic::Ordering::Relaxed) && tot > 0.0 {
        let p: Vec<f32> = wts.iter().map(|&e| (e / tot) as f32).collect();
        if let Ok(mut g) = WCAP.lock() {
            g.push((l, kvh, p));
        }
    }
    if UNION_ON.load(std::sync::atomic::Ordering::Relaxed) && tot > 0.0 {
        let blk = UNION_DIMS.get().map(|&(_, _, b)| b).unwrap_or(64);
        let drop = f64::from_bits(UNION_DROP.load(std::sync::atomic::Ordering::Relaxed));
        // Precedence is TOPK > DROP > SOUND, and it MUST match the cut `servefold union` prints.
        // It did not: the test was `drop <= 0.0` first, so `UNION_TOPK` alone was unreachable —
        // the harness announced `cut: BUDGET, top-k blocks/head` and silently ran SOUND. A cut
        // that reports one rule and applies another makes every number wrong-by-label, so the
        // decision lives in one order here and is read off the same order there.
        if UNION_TOPK.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            // BUDGET cut: the top-`keep_blocks` blocks by mass — the read `[ATTN-PARITY]`
            // measured as matching full softmax in bits/token at 4x compression. This is the
            // DECISION-RELEVANT support: not what is provably sufficient, what is measured to be.
            let k = UNION_TOPK.load(std::sync::atomic::Ordering::Relaxed);
            let mut per_blk = vec![0f64; nblk_for(len, blk)];
            for (s, &e) in wts.iter().enumerate() {
                per_blk[s / blk] += e / tot;
            }
            let mut idx: Vec<usize> = (0..per_blk.len()).collect();
            idx.sort_unstable_by(|&a, &b| per_blk[b].total_cmp(&per_blk[a]));
            for &b in idx.iter().take(k) {
                union_mark(l, kvh, b);
            }
        } else if drop <= 0.0 {
            // SOUND cut, DERIVED: `heavy_count_le_PR` says {s : p_s ≥ S}, S = Σp², has
            // cardinality ≤ PR. Conservative — it provably contains every heavy key, and
            // `cpu_hidden_cold`'s own note records that a sound gather keeps ~everything.
            let s2: f64 = wts
                .iter()
                .map(|&e| {
                    let p = e / tot;
                    p * p
                })
                .sum();
            for (s, &e) in wts.iter().enumerate() {
                if e / tot >= s2 {
                    union_mark(l, kvh, s / blk);
                }
            }
        } else {
            // MASS cut: the minimal block set covering `1 − drop` of the attention mass.
            // `bounded_support_gap` is exactly this parameterization — dropping mass `δ` costs
            // a bounded read error — so `drop` IS the corpus's own dial, named, not hidden.
            let mut per_blk = vec![0f64; nblk_for(len, blk)];
            for (s, &e) in wts.iter().enumerate() {
                per_blk[s / blk] += e / tot;
            }
            let mut idx: Vec<usize> = (0..per_blk.len()).collect();
            idx.sort_unstable_by(|&a, &b| per_blk[b].total_cmp(&per_blk[a]));
            let mut acc = 0f64;
            for &b in &idx {
                if acc >= 1.0 - drop {
                    break;
                }
                acc += per_blk[b];
                union_mark(l, kvh, b);
            }
        }
    }
    let mut ah32 = vec![0f32; c.hd];
    for (s, &wt) in wts.iter().enumerate() {
        if wt == 0.0 {
            continue;
        }
        let p = (wt / tot * st.vs[l][s * c.nkv + kvh] as f64) as f32;
        let vrow = &st.vc[l][(kvh * kv_cap() + s) * c.hd..(kvh * kv_cap() + s) * c.hd + c.hd];
        for (a, &vb) in ah32.iter_mut().zip(vrow) {
            *a += p * vb as f32;
        }
    }
    for (a, &v) in att_h.iter_mut().zip(&ah32) {
        *a = v as f64;
    }
}

/// The single-token forward, unchanged: [`cpu_hidden_with`] against the no-op sink.
///
/// `impl GramSink for ()` files nothing, so this is the same arithmetic in the same order: the tap
/// adds five `&mut dyn` calls with empty bodies per layer against four matvecs over the whole weight
/// stream. **Bit-identical by construction, not by tolerance** — this function has no body of its
/// own, so there is nothing that can drift, which is the same warrant `attn_head_into` gives the
/// batched prefill one screen up. (`Proved (riding)` in `THE_ONTOLOGY.md`'s vocabulary: it rides on
/// the single call site, and a numeric assertion would be weaker, not stronger.)
pub fn cpu_hidden(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    topk_arg: usize,
) -> Vec<f64> {
    cpu_hidden_with(m, st, pos, tok, topk_arg, &mut ())
}

/// **The served forward with a CALIBRATION TAP** — [`cpu_hidden`] plus a [`GramSink`] visiting
/// every matmul input on the way past.
///
/// This exists so that GPTQ's calibration walk is not a SECOND forward. It was: `calib_step` carried
/// its own hand-rolled attention reduction, and the two had already drifted three ways — f64
/// `s`-outer scores against this file's f32 `i`-outer, libm `exp` against [`fast_exp`], f64 values
/// against `ah32` — while [`calibrate`]'s own doc requires the Gram to reflect *"the activation
/// statistics inference actually sees"* and files the `O` Gram from `att`. So every packed weight
/// was fitted to an attention the product does not run. The fix is the one this file's own
/// [`attn_head_into`] docstring already states for the batched prefill: **not "the two reductions
/// agree numerically" but "there is only one reduction"** — a `Proved (riding)` argument in
/// `THE_ONTOLOGY.md`'s vocabulary, riding on there being a single call site rather than on a
/// tolerance nobody re-checks.
///
/// The sink is `&mut dyn` because the two ledgers differ in COST, not in arithmetic: [`Grams`] keeps
/// the full `XᵀX` GPTQ's error feedback needs (O(k²)/token, 5.01 GB at 0.5B), [`DiagGrams`] keeps
/// its diagonal for the merge (O(k)/token, 1.46 MB), and `()` keeps nothing — one walk, three
/// ledgers, the same `+` monoid.
pub fn cpu_hidden_with(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    topk_arg: usize,
    g: &mut dyn GramSink,
) -> Vec<f64> {
    let c = &m.cfg;
    let rope = rope_table(c.hd, c.theta, pos);
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    if LAYER_TRACE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        // index 0 = the EMBEDDING, before any attention. `RecomputeThesis.
        // embedding_layer_exact_under_truncation` says this entry must have discrepancy exactly zero
        // between the two arms — it reads the token id alone. It is the instrument's own control: a
        // non-zero e(0) means the probe is wrong, not the model.
        LAYER_TRACE.with(|t| t.borrow_mut().push(x.clone()));
    }
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        g.add(Which::Qkv, l, &h);
        let mut qkv = cpu_matvec(&lw.qkv, &h);
        if let Some(b) = &lw.qkv_bias {
            for (v, &bb) in qkv.iter_mut().zip(b) {
                *v += bb as f64;
            }
        }
        let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
        if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
            cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
        }
        cpu_rope_cached(&mut qkv[0..qn], c.nh, c.hd, &rope);
        cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, c.hd, &rope);
        for hh in 0..c.nkv {
            {
                let kh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + hh * c.hd + i]).collect();
                let vh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + hh * c.hd + i]).collect();
                st.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
            }
        }
        // SERVEFOLD_TOPK=A → the query-dependent SPARSE read: attend only to the A heaviest keys
        // (+ sinks + recent window). Exact on the heavy support (`AttentionSpinor.sparse_exact_on_support`),
        // and — unlike query-INDEPENDENT eviction — the needle is a heavy key FOR ITS OWN QUERY, so it is
        // retrieved at ANY depth (kills NIAH). The full KV is kept; only the READ is bounded.
        let topk = if topk_arg > 0 { topk_arg } else { env_topk() };
        let mut att = vec![0f64; qn];
        // heads in parallel on the persistent pool (disjoint att slices; the KV was written
        // above) — the attention was the sequential section otherwise, starved at depth.
        let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
        let stx: &CpuState = st;
        let qkvr: &[f64] = &qkv;
        apeiron::map::hashtrinity::par::Pool::global().dispatch(c.nh, |hh| {
            // SAFETY: head hh writes only att[hh*hd..(hh+1)*hd] — disjoint; barrier orders reads.
            let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * c.hd), c.hd) };
            attn_head_into(
                c,
                stx,
                l,
                hh,
                pos,
                &qkvr[hh * c.hd..(hh + 1) * c.hd],
                topk,
                att_h,
            );
        });
        g.add(Which::O, l, &att);
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        g.add(Which::GateUp, l, &h2);
        // The dense body is kept inline HERE, and only here, because of `g.add(Which::Down, ..)`:
        // the calibrator needs the SwiGLU activation, which is an intermediate `cpu_ffn` does not
        // return. On a MoE layer there is no single such activation — there are k of them, one per
        // routed expert — so the hook is simply not fed, and the routed FFN runs through the one
        // implementation. Reading `lw.gateup` unconditionally here is what panicked on the first
        // real MoE checkpoint: this is the decode path, and its dense faces are empty.
        if lw.experts.is_empty() {
            let gu = cpu_matvec(&lw.gateup, &h2);
            let a: Vec<f64> = (0..c.dff)
                .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[c.dff + i])
                .collect();
            g.add(Which::Down, l, &a);
            let d = cpu_matvec(&lw.down, &a);
            for i in 0..c.hidden {
                x[i] += d[i];
            }
        } else {
            let d = cpu_ffn(c, lw, l, &h2);
            for i in 0..c.hidden {
                x[i] += d[i];
            }
        }
        if LAYER_TRACE_ON.load(std::sync::atomic::Ordering::Relaxed) {
            LAYER_TRACE.with(|t| t.borrow_mut().push(x.clone()));
        }
    }
    let xf = cpu_rms(&x, &m.final_norm, c.eps); // the final hidden feature
    g.add(Which::Lm, 0, &xf);
    xf
}

/// [`cpu_rms`] writing a caller-owned buffer — same two passes, same order, no per-call Vec. The
/// batched prefill runs this `b · 2 · layers` times per window and the allocations showed.
pub(crate) fn cpu_rms_into(x: &[f64], g: &[f32], eps: f32, out: &mut [f64]) {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let r = (ss / x.len() as f64 + eps as f64).sqrt();
    for (o, (v, &gg)) in out.iter_mut().zip(x.iter().zip(g)) {
        *o = v / r * gg as f64;
    }
}

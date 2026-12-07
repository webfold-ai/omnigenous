//! The CPU f64 reference forward: norms, RoPE, the single-token steps (`cpu_step`,
//! `cpu_step_f32`), the lm head, and the Web-sweep prefill.

use super::*;

pub(crate) fn cpu_rms(x: &[f64], g: &[f32], eps: f32) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let r = (ss / x.len() as f64 + eps as f64).sqrt();
    x.iter().zip(g).map(|(v, &gg)| v / r * gg as f64).collect()
}

/// RMSNorm `qkv[base..base+width]` in place against `g`. The `.to_vec()` is the same copy the
/// eleven hand-written copies of this loop made; kept so the `[hd]` branch stays bit-identical.
fn rms_span(qkv: &mut [f64], base: usize, width: usize, g: &[f32], eps: f32) {
    let seg = cpu_rms(&qkv[base..base + width].to_vec(), g, eps);
    qkv[base..base + width].copy_from_slice(&seg);
}

/// **The QK-norm, shape-detected — the one place it happens on every f64 reference path.**
///
/// `attn`, `cold` (×3), `spine` (×3), `batch`, `calib` and `forward` (×2) each carried a
/// byte-identical copy of the per-head loop; `[DUPLICATION]` says one helper, not eleven patches.
///
/// The gain WIDTH selects the norm — never an architecture name, the `MoeNames::detect` rule:
///
/// * `gain.len() == hd` → **per-head**: RMS over each head's `hd` slice with the shared per-head
///   gain. Qwen3 (`q_norm` `[128]`), Gemma3 (`[256]`). Bit-identical to what the eleven copies did.
/// * `gain.len() == nh·hd` (Q) / `nkv·hd` (K) → **whole projection**: ONE RMS over the entire Q
///   (resp. K) vector before any head reshape, gains indexed by projection position. OLMoE's
///   `q_norm`/`k_norm` are `[2048] = n_embd = nh·hd`, and this is exactly what
///   `~/Workspace/llama.cpp/src/models/olmoe.cpp:92-101` computes: `build_norm(Qcur, attn_q_norm)`
///   on the un-reshaped projection, `ggml_reshape_3d` to `(hd, nh, T)` AFTER.
/// * anything else → panic naming the shapes. Silently normalising with the first `hd` gains of a
///   wider tensor is the `[AC4-LOADER]` failure mode: full speed, different model, no error.
///
/// `qkv` is the concatenated `[Q | K | V]` projection. V is never touched.
pub(crate) fn cpu_qk_norm(
    qkv: &mut [f64],
    qg: &[f32],
    kg: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    eps: f32,
) {
    // qn/kn are DERIVED, not passed: a caller that could disagree with `nh·hd` is a caller that
    // could put the K gains on the V span.
    let (qn, kn) = (nh * hd, nkv * hd);
    match qg.len() {
        n if n == hd => {
            for hh in 0..nh {
                rms_span(qkv, hh * hd, hd, qg, eps);
            }
        }
        n if n == qn => rms_span(qkv, 0, qn, qg, eps),
        n => panic!(
            "q_norm width {n} is neither the head dim {hd} (per-head) nor the Q projection {qn} \
             (nh {nh} x hd {hd}, whole-vector) — unknown QK-norm convention, refusing to serve"
        ),
    }
    match kg.len() {
        n if n == hd => {
            for hh in 0..nkv {
                rms_span(qkv, qn + hh * hd, hd, kg, eps);
            }
        }
        n if n == kn => rms_span(qkv, qn, kn, kg, eps),
        n => panic!(
            "k_norm width {n} is neither the head dim {hd} (per-head) nor the K projection {kn} \
             (nkv {nkv} x hd {hd}, whole-vector) — unknown QK-norm convention, refusing to serve"
        ),
    }
}

/// Fast f32 `e^x` (2^z split + degree-5 series for 2^frac, ~1e-7 rel err, clamped to the
/// normal range) — pure shift/poly code the compiler autovectorizes. The f64 libm exp was a
/// sequential-section hot spot: SiLU alone is dff·layers ≈ 117k calls/token, the attention
/// softmax another len·nh·layers at depth.
#[inline(always)]
pub(crate) fn fast_exp(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    let z = x.clamp(-87.0, 88.0) * LOG2_E;
    let zf = z.floor();
    let f = z - zf;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_129 + f * 0.001_333_355))));
    f32::from_bits((p.to_bits() as i32 + ((zf as i32) << 23)) as u32)
}

/// The per-position RoPE table `(cos, sin)` per rotary dim — position- and model-dependent but
/// LAYER-independent: computed once per token and reused across all layers (the per-layer
/// recompute burned ~10k libm sin/cos per token in the sequential section).
pub(crate) fn rope_table(hd: usize, theta: f32, pos: usize) -> Vec<(f64, f64)> {
    let d2 = hd / 2;
    (0..d2)
        .map(|j| {
            let invf = ((-2.0 * j as f32 / hd as f32) * theta.ln()).exp() as f64;
            let ang = pos as f64 * invf;
            (ang.cos(), ang.sin())
        })
        .collect()
}

/// Apply cached RoPE (see [`rope_table`]) to `heads` heads of width `hd`.
pub(crate) fn cpu_rope_cached(x: &mut [f64], heads: usize, hd: usize, tab: &[(f64, f64)]) {
    let d2 = hd / 2;
    for h in 0..heads {
        let b = h * hd;
        for (j, &(c, sn)) in tab.iter().enumerate().take(d2) {
            let (x0, x1) = (x[b + j], x[b + j + d2]);
            x[b + j] = x0 * c - x1 * sn;
            x[b + j + d2] = x1 * c + x0 * sn;
        }
    }
}

pub(crate) fn cpu_rope(x: &mut [f64], heads: usize, hd: usize, theta: f32, pos: usize) {
    let d2 = hd / 2;
    for h in 0..heads {
        let b = h * hd;
        for j in 0..d2 {
            let invf = ((-2.0 * j as f32 / hd as f32) * theta.ln()).exp() as f64;
            let ang = pos as f64 * invf;
            let (c, s) = (ang.cos(), ang.sin());
            let (x0, x1) = (x[b + j], x[b + j + d2]);
            x[b + j] = x0 * c - x1 * s;
            x[b + j + d2] = x1 * c + x0 * s;
        }
    }
}

/// One teacher-forced CPU step: token in, logits out (f64), caches updated.
pub fn cpu_step(m: &Model, st: &mut CpuState, pos: usize, tok: usize) -> Vec<f64> {
    // MLA checkpoints take Clay's absorbed forward; `is_mla()` is `q_lora > 0`, which no loader on
    // this side sets, so this is a no-op for every model the walker serves today.
    let xf = if m.cfg.is_mla() {
        cpu_hidden_glm(m, st, pos, tok)
    } else {
        cpu_hidden(m, st, pos, tok, 0)
    };
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

/// As `cpu_step` but with the query-dependent SPARSE read: attend to the `topk` heaviest keys
/// (+ sinks + recent window). Full KV kept, so the needle is present and — being heavy for its
/// own query — retrieved at any depth (`sparse_exact_on_support`; NIAH ✓). `topk = 0` ⇒ full softmax.
pub fn cpu_step_topk(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    topk: usize,
) -> Vec<f64> {
    let xf = cpu_hidden(m, st, pos, tok, topk);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

/// Apply the lm (unembed) head to a hidden state → logits. The one projection `cpu_hidden*` leaves off.
pub fn apply_lm(m: &Model, hidden: &[f64]) -> Vec<f64> {
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), hidden)
}

/// Max head dim the web-sweep prefill's fixed `Pod` node holds (qwen/smollm hd = 64; llama 128).
const SWEEP_HD_MAX: usize = 128;

/// A per-position attention node for `Web::sweep`: this head's roped `q`, its kv-head's `k`,`v`.
/// Fixed size (`Pod`) so it rides the typed `Wire<T>`; only the first `hd` lanes are used.
#[repr(C)]
#[derive(Clone, Copy)]
struct Head {
    q: [f32; SWEEP_HD_MAX],
    k: [f32; SWEEP_HD_MAX],
    v: [f32; SWEEP_HD_MAX],
}
unsafe impl wirefold::codec::web::Pod for Head {}

/// **Prefill forward as a Web sweep** — the attention layer is `wirefold::codec::web::Wire::sweep`
/// (the proven edge-reading couple, `Web.sweep`), not a hand-rolled loop: each position reads its
/// causal neighbourhood `0..=i` and the merge is `softmax(scale·q·k)·v`. Everything else (RMSNorm,
/// projections, RoPE, SwiGLU) matches `cpu_hidden`. Returns per-position logits for `toks`. This is
/// f64/f32 exact attention (no int8 KV), so it agrees with the int8-KV `cpu_step` on the ARGMAX, not
/// bit-for-bit. The point: the ML attention runs on the hashtrinity Web primitive.
///
/// **The four projections are BATCHED** ([`cpu_matmat_f32_into`]), and the lm head with them. They
/// were four sequential [`cpu_matvec`] calls per (layer, position) plus a full-vocab [`apply_lm`] per
/// position — at `n = 640` over 24 layers that is **61 440 matvec calls against 96 matmat calls**,
/// i.e. 640 redundant passes over the whole weight stream, in the one function whose name says it is
/// a PREFILL. Decode is bandwidth-bound because one activation streams the entire chart to do one dot
/// per row; a prefill does not have to be, because `b` positions share every row load — the surplus
/// `cpu_prefill_batched` was built to collect, which this path was leaving on the floor.
///
/// Bit-exact against the old per-position form for the same reason the batched dense prefill is:
/// [`cpu_matmat_f32_into`] is a loop REORDER around the identical per-row kernels, and `cpu_matvec`
/// is `cpu_matvec_f32` widened, so widening the batched f32 gives the same f64 bits. The stage split
/// (o → residual → norm → gateup → SwiGLU → down) preserves the data dependencies exactly; nothing
/// crosses a position boundary.
pub fn cpu_prefill_web(m: &Model, toks: &[usize]) -> Vec<Vec<f64>> {
    use wirefold::codec::web::{pack, Wire};
    let c = &m.cfg;
    let (hd, group) = (c.hd, c.nh / c.nkv);
    let (qn, kn) = (c.nh * hd, c.nkv * hd);
    let n = toks.len();
    assert!(hd <= SWEEP_HD_MAX, "head dim {hd} exceeds SWEEP_HD_MAX");
    let scale = 1.0 / (hd as f64).sqrt();

    // residual stream per position
    let mut x: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| {
            (0..c.hidden)
                .map(|k| m.embed.cpu[t * c.hidden + k] as f64)
                .collect()
        })
        .collect();

    // The batch-major projection scratch, sized for the widest of the four (`2·dff` for gateup).
    let mut proj32 = vec![0f32; n * m.layers[0].qkv.m.max(2 * c.dff)];
    for (l, lw) in m.layers.iter().enumerate() {
        // per-position q,k,v (roped) — the projections, over the WHOLE batch in one weight pass
        let hs: Vec<Vec<f64>> = (0..n).map(|p| cpu_rms(&x[p], &lw.ln1, c.eps)).collect();
        let hrefs: Vec<&[f64]> = hs.iter().map(|v| v.as_slice()).collect();
        let qkvm = lw.qkv.m;
        cpu_matmat_f32_into(&lw.qkv, &hrefs, &mut proj32[..n * qkvm]);
        let qkv_all: Vec<Vec<f64>> = (0..n)
            .map(|p| {
                let mut qkv: Vec<f64> = proj32[p * qkvm..(p + 1) * qkvm]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                if let Some(b) = &lw.qkv_bias {
                    for (v, &bb) in qkv.iter_mut().zip(b) {
                        *v += bb as f64;
                    }
                }
                if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
                    cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, hd, c.eps);
                }
                let rope = rope_table(hd, c.theta, p);
                cpu_rope_cached(&mut qkv[0..qn], c.nh, hd, &rope);
                cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, hd, &rope);
                qkv
            })
            .collect();

        // attention per q-head, each a Web sweep over the causal range
        let mut att_all = vec![vec![0f64; qn]; n];
        for hh in 0..c.nh {
            let kvh = hh / group;
            let nodes: Vec<Head> = (0..n)
                .map(|p| {
                    let mut nd = Head {
                        q: [0.0; SWEEP_HD_MAX],
                        k: [0.0; SWEEP_HD_MAX],
                        v: [0.0; SWEEP_HD_MAX],
                    };
                    for i in 0..hd {
                        nd.q[i] = qkv_all[p][hh * hd + i] as f32;
                        nd.k[i] = qkv_all[p][qn + kvh * hd + i] as f32;
                        nd.v[i] = qkv_all[p][qn + kn + kvh * hd + i] as f32;
                    }
                    nd
                })
                .collect();
            let seed = pack(&nodes);
            let out = Wire::<Head>::open(seed.as_bytes()).unwrap().sweep(
                |i| 0..i + 1,
                |_i, me: &Head, nbrs: &[Head]| {
                    let mut mx = f64::NEG_INFINITY;
                    let sc: Vec<f64> = nbrs
                        .iter()
                        .map(|nb| {
                            let d: f64 = (0..hd)
                                .map(|i| me.q[i] as f64 * nb.k[i] as f64)
                                .sum::<f64>()
                                * scale;
                            mx = mx.max(d);
                            d
                        })
                        .collect();
                    let ex: Vec<f64> = sc.iter().map(|&z| (z - mx).exp()).collect();
                    let z: f64 = ex.iter().sum();
                    let mut o = Head {
                        q: me.q,
                        k: me.k,
                        v: [0.0; SWEEP_HD_MAX],
                    };
                    for (nb, &e) in nbrs.iter().zip(&ex) {
                        for i in 0..hd {
                            o.v[i] += (e / z * nb.v[i] as f64) as f32;
                        }
                    }
                    o
                },
            );
            let ow = Wire::<Head>::open(out.as_bytes()).unwrap();
            for (p, row) in att_all[..n].iter_mut().enumerate() {
                let att = ow.get(p);
                for i in 0..hd {
                    row[hh * hd + i] = att.v[i] as f64;
                }
            }
        }

        // o-proj + residual + SwiGLU MLP — each projection over the whole batch, the elementwise
        // stages between them per position. Same dependency chain, one weight pass per projection.
        let arefs: Vec<&[f64]> = att_all.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.o, &arefs, &mut proj32[..n * c.hidden]);
        let h2s: Vec<Vec<f64>> = (0..n)
            .map(|p| {
                for (i, &o) in proj32[p * c.hidden..(p + 1) * c.hidden].iter().enumerate() {
                    x[p][i] += o as f64;
                }
                cpu_rms(&x[p], &lw.ln2, c.eps)
            })
            .collect();
        // ── A MoE LAYER HAS NO `gateup`/`down`, AND BATCHING IT DENSELY PANICS ───────────────────
        // On a mixture-of-experts checkpoint the FFN lives in `lw.experts`, so `lw.gateup` is
        // `Proj::empty()` and its `m` is 0 — while the slice below is sized from `c.dff`.
        // `cpu_matmat_f32_into`'s `out.len() == b·m` gate then fires with `right: 0`, which is what
        // `generate` did on OLMoE (measured: `left: 59392, right: 0`).
        //
        // The routed FFN is per-token by construction — each position selects its own experts, so
        // there is no shared row stream for a batched kernel to reuse, which is the entire reason
        // batching pays. So MoE positions take `cpu_ffn`, the same routed path the decode step uses,
        // and the four ATTENTION projections above stay batched. This is not a slow fallback pending
        // a kernel: a grouped-GEMM would need the token→expert permutation
        // (`results/unsloth-topology.md` §3), which is a different kernel, not this one widened.
        if !lw.experts.is_empty() {
            for p in 0..n {
                let d = cpu_ffn(c, lw, l, &h2s[p]);
                for (i, &v) in d.iter().enumerate() {
                    x[p][i] += v;
                }
            }
            continue;
        }
        let h2refs: Vec<&[f64]> = h2s.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.gateup, &h2refs, &mut proj32[..n * 2 * c.dff]);
        let acts: Vec<Vec<f64>> = (0..n)
            .map(|p| {
                let gu = &proj32[p * 2 * c.dff..(p + 1) * 2 * c.dff];
                (0..c.dff)
                    .map(|i| {
                        let g = gu[i] as f64;
                        g / (1.0 + (-g).exp()) * gu[c.dff + i] as f64
                    })
                    .collect()
            })
            .collect();
        let drefs: Vec<&[f64]> = acts.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.down, &drefs, &mut proj32[..n * c.hidden]);
        for p in 0..n {
            for (i, &d) in proj32[p * c.hidden..(p + 1) * c.hidden].iter().enumerate() {
                x[p][i] += d as f64;
            }
        }
    }

    // The lm head over the batch — `apply_lm` per position re-streamed the whole 151 936-row head
    // `n` times where one call shares every row load.
    let xfs: Vec<Vec<f64>> = (0..n)
        .map(|p| cpu_rms(&x[p], &m.final_norm, c.eps))
        .collect();
    let xrefs: Vec<&[f64]> = xfs.iter().map(|v| v.as_slice()).collect();
    let vocab = m.lm.as_ref().unwrap_or(&m.embed).m;
    let mut lg = vec![0f32; n * vocab];
    apply_lm_batch_f32(m, &xrefs, &mut lg);
    (0..n)
        .map(|p| {
            lg[p * vocab..(p + 1) * vocab]
                .iter()
                .map(|&v| v as f64)
                .collect()
        })
        .collect()
}

/// **Derive the per-(layer,kv-head) budget from the geometry** (`SparseAttentionBudget.heavy_count_le_PR`):
/// run one dense forward over `toks`, and per kv-head take `⌈max PR⌉` over its q-heads and all query
/// positions, `PR = 1/Σpᵢ²` (the participation ratio — the heavy-set size). No dial, no hardcoded
/// number: the retained-content budget is read off THIS model's attention on THIS calibration. Returns
/// `⌈max PR⌉` per `l*nkv + kvh` (add sink/window at `SpineState::per_head`). γ/carry-free — exact §10.
pub fn pr_budgets(m: &Model, toks: &[usize]) -> Vec<usize> {
    let c = &m.cfg;
    let (hd, group) = (c.hd, c.nh / c.nkv);
    let (qn, kn) = (c.nh * hd, c.nkv * hd);
    let n = toks.len();
    let scale = 1.0 / (hd as f64).sqrt();
    let mut pr_max = vec![1.0f64; c.layers * c.nkv];
    let mut x: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| {
            (0..c.hidden)
                .map(|k| m.embed.cpu[t * c.hidden + k] as f64)
                .collect()
        })
        .collect();

    for (l, lw) in m.layers.iter().enumerate() {
        let qkv_all: Vec<Vec<f64>> = (0..n)
            .map(|p| {
                let h = cpu_rms(&x[p], &lw.ln1, c.eps);
                let mut qkv = cpu_matvec(&lw.qkv, &h);
                if let Some(b) = &lw.qkv_bias {
                    for (v, &bb) in qkv.iter_mut().zip(b) {
                        *v += bb as f64;
                    }
                }
                if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
                    cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, hd, c.eps);
                }
                let rope = rope_table(hd, c.theta, p);
                cpu_rope_cached(&mut qkv[0..qn], c.nh, hd, &rope);
                cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, hd, &rope);
                qkv
            })
            .collect();
        let mut att_all = vec![vec![0f64; qn]; n];
        for hh in 0..c.nh {
            let kvh = hh / group;
            let idx = l * c.nkv + kvh;
            for p in 0..n {
                // query p attends its causal prefix 0..=p
                let mut sc = vec![0f64; p + 1];
                let mut mx = f64::NEG_INFINITY;
                for (s, scs) in sc.iter_mut().enumerate() {
                    *scs = (0..hd)
                        .map(|i| qkv_all[p][hh * hd + i] * qkv_all[s][qn + kvh * hd + i])
                        .sum::<f64>()
                        * scale;
                    mx = mx.max(*scs);
                }
                let mut z = 0f64;
                for scs in sc.iter_mut() {
                    *scs = (*scs - mx).exp();
                    z += *scs;
                }
                let mut sumsq = 0f64;
                for s in 0..=p {
                    let pr = sc[s] / z;
                    sumsq += pr * pr;
                    for i in 0..hd {
                        att_all[p][hh * hd + i] += pr * qkv_all[s][qn + kn + kvh * hd + i];
                    }
                }
                pr_max[idx] = pr_max[idx].max(1.0 / sumsq.max(1e-30)); // PR = 1/Σp²
            }
        }
        for p in 0..n {
            let o = cpu_matvec(&lw.o, &att_all[p]);
            for i in 0..c.hidden {
                x[p][i] += o[i];
            }
            let h2 = cpu_rms(&x[p], &lw.ln2, c.eps);
            let d = cpu_ffn(c, lw, l, &h2);
            for i in 0..c.hidden {
                x[p][i] += d[i];
            }
        }
    }
    pr_max.iter().map(|&pr| pr.ceil() as usize).collect()
}

/// As [`apply_lm`] but keeping the kernel's native f32 logits — the hot decode face. The kernels
/// only ever accumulate f32; the f64 API widens that same value, so f32 argmax/softmax over this
/// output picks the SAME token (widening is monotone). Skips a vocab-sized (151936 × 8 B ≈ 1.2 MB)
/// convert-write per token plus the doubled argmax read traffic.
pub fn apply_lm_f32(m: &Model, hidden: &[f64]) -> Vec<f32> {
    cpu_matvec_f32(m.lm.as_ref().unwrap_or(&m.embed), hidden)
}

/// **The lm head over a ROW SUBSET — the logits of `toks` and nothing else.**
///
/// [`apply_lm`], [`apply_lm_f32`] and `apply_lm_batch_f32` all project the full vocabulary. At
/// qwen2.5's **151 936 rows** a scorer that needs six token logits — a cross-entropy probe, a cloze
/// continuation grade, a forced-token check — was doing **25 322× more row dots than it read**, and
/// the repo has already paid for that: a cross-entropy probe was worked around by BATCHING the
/// prefill rather than by restricting the head, and `cpu_prefill_batched`'s own doc records that a
/// caller "can skip 639 of 640 head applications" while offering no face that lets it skip 151 930
/// of 151 936 ROWS.
///
/// Bit-exact against the full head: [`cpu_matvec_f32_rows`] runs the identical activation
/// quantization and the identical per-row kernel for every carrier `apply_lm_f32` dispatches on, and
/// the rows of a projection are independent. So `apply_lm_rows(m, h, &[t])[0] == apply_lm_f32(m, h)[t]`
/// bit-for-bit — which `model::tests::apply_lm_rows_is_the_full_head_restricted` asserts on
/// `to_bits()` over every chart, rather than on a tolerance.
pub fn apply_lm_rows(m: &Model, hidden: &[f64], toks: &[usize]) -> Vec<f32> {
    cpu_matvec_f32_rows(m.lm.as_ref().unwrap_or(&m.embed), hidden, toks)
}

/// [`cpu_step`] on the f32 logits path (same forward, no f64 widening of the lm head).
pub fn cpu_step_f32(m: &Model, st: &mut CpuState, pos: usize, tok: usize) -> Vec<f32> {
    let xf = cpu_hidden(m, st, pos, tok, 0);
    apply_lm_f32(m, &xf)
}

/// [`cpu_step_topk`] on the f32 logits path (same sparse read, no f64 widening of the lm head).
pub fn cpu_step_topk_f32(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    topk: usize,
) -> Vec<f32> {
    let xf = cpu_hidden(m, st, pos, tok, topk);
    apply_lm_f32(m, &xf)
}

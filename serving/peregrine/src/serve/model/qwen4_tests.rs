//! Forward tests for the qwen4exp hyper-connection step ([`super::cpu_step_qwen4exp`]).
//!
//! The loader-side pins live in [`super::qwen4_load_tests`]; these cover the FORWARD:
//!
//! * **(a)** the hc = 1 DEGENERATE case: a one-block model built in code with identity-like hc
//!   weights (gamma 1, zero down/inject/up) must reduce to the plain per-layer computation —
//!   rms-norm → mixer → add, rms-norm → FFN → add, final rms → lm head — checked against a
//!   closed form computed in plain loops on a fixed token.
//! * **(b)** first-BLOCK logits on the fixture against an INDEPENDENT computation: plain f64
//!   loops over the dequantized f32 weights read straight off the GGUF (no `cpu_matvec`), the
//!   forward side running the packed faces. TWO comparisons:
//!   * the **f32-grid mimic** — the same math with the forward's OWN grid (matvec inputs
//!     narrowed to f32, f32 dot accumulation, f32 delta-rule state) — must reproduce the
//!     forward to ≤1e-9 (measured 0, bit-exact): the forward's ARITHMETIC is exactly the
//!     specified math;
//!   * the **f64 oracle** pins the math against the grid: measured ≈6e-6 streams /
//!     8e-6 logits relative, bound 1e-4 — the gap is the forward's f32 activation narrowing
//!     and f32 dot accumulation, nothing else.
//!   The fixture loads at Carrier::F32 (whose mirror is the source verbatim) with only the lm
//!   face swapped off its Q4 chunk chart: carrier rounding (Q4 lm ≈4.5 bpw, the F16 mirror's
//!   f16 round-trip) belongs to the carrier lane, not this comparison.
//! * **(c)** hc-mix + hc-combine is an identity ROUND TRIP when the hc weights are
//!   identity-like: zero inject ⇒ scatter weight exactly 2·sigmoid(0) = 1, so two mix/combine
//!   passes leave the residual at `res + y1 + y2` within 1e-12 (exact in f64 here).
//! * **(d)** the qwen3.5 path is pinned by the pre-existing tests — the chunk-prefill and
//!   oracle tests in [`super::chunk_prefill_tests`], and
//!   `qwen35_dir_first_token_unchanged` in [`super::qwen4_load_tests`] (first token `<think>`)
//!   — nothing new to assert here: every qwen35 config carries `hc = 0`, so
//!   `fresh_decode_state` cannot reach the qwen4exp branch.
//! * **(e)** the fixture generates through `examples/generate.rs` — run outside the suite,
//!   recorded in the slice report.

use super::*;
use crate::serve::gguf::{Gguf, GGML_TYPE_F32};
use modelfold::simt::Carrier;
use std::path::PathBuf;
use std::sync::Arc;

fn fixtures() -> PathBuf {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir);
    assert!(
        p.is_dir(),
        "GGUF fixtures missing at {} — regenerate with: python3 -c \"from write_gguf import \
qwen4_fixture; qwen4_fixture('{}')\"",
        p.display(),
        p.display()
    );
    p
}

fn fixture1() -> String {
    fixtures()
        .join("tiny-qwen4-00001-of-00002.gguf")
        .to_string_lossy()
        .into_owned()
}

// ── code-built model plumbing (the tests' own packer: the f32-mirror face `cpu_matvec` reads) ───

fn proj(m: usize, k: usize, rows: &[Vec<f64>]) -> Proj {
    let mut p = Proj::empty();
    p.m = m;
    p.k = k;
    p.cpu = rows
        .iter()
        .flat_map(|r| r.iter().map(|v| *v as f32))
        .collect();
    assert_eq!(p.cpu.len(), m * k, "proj rows must be m×k");
    p
}

fn zeros(m: usize, k: usize) -> Proj {
    proj(m, k, &vec![vec![0.0; k]; m])
}

fn unit(rows: usize, cols: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|r| (0..cols).map(|c| if r == c { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// An identity-like [`HcMod`]: gamma **2** everywhere (the converter's folded `1 + w` at the
/// value that cancels the zero gate's `sigmoid(0) = ½` — the gate's sigmoid is PLAIN, only the
/// combine's `2·sigmoid` centres on 1), zero down/inject rows, zero gate rows. hc-mix then
/// returns exactly `mean_s rms_s(res)` — the per-stream rms norm at hc = 1 — and the inject
/// rows are 0, so [`hc_combine`] is a plain residual add.
fn identity_hc(hidden: usize, hc: usize, hc_lr: usize, down_only: bool) -> HcMod {
    HcMod {
        norm: vec![2.0; hidden * hc],
        up: zeros(hidden * hc, hc_lr),
        down_inject: zeros(if down_only { hc_lr } else { hc_lr + hc }, hidden * hc),
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// The one rms form every reference norm here uses: `x / sqrt(Σx²/n + eps)` against a gain.
fn rms(x: &[f64], eps: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let r = (ss / x.len() as f64 + eps).sqrt();
    x.iter().map(|v| v / r).collect()
}

/// **(a)** hc = 1 with identity-like hc weights IS the plain per-layer computation.
#[test]
fn hc1_degenerates_to_the_plain_per_layer_step() {
    const H: usize = 16; // hidden
    const DFF: usize = 8;
    const EPS: f64 = 1e-6;

    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden: H,
        layers: 1,
        nh: 1,
        nkv: 1,
        hd: 4,
        dff: DFF,
        vocab: H,
        eps: EPS as f32,
        theta: 1e4,
        has_bias: false,
        has_qk_norm: false,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: false,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        // the state constructor wants the delta-net SHAPES even though this one block is an
        // attention block: `dn` on the layer is None.
        dn: Some(DeltaNetCfg {
            head_dim: 4,
            n_k_heads: 1,
            n_v_heads: 1,
            d_conv: 2,
            eps: EPS as f32,
            gate_sigmoid: true,
        }),
        full_attn_interval: 1,
        attn_gate: false,
        rope_dims: 4,
        hc: 1,
        hc_low_rank: 4,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: vec![0],
        ple: None,
    };

    let v_rows = unit(4, H);
    let o_rows = unit(H, 4);
    // gate rows e_i (i<8) THEN up rows e_i again — the fused [gate | up] swiglu stack, so
    // a[i] = silu(h2[i])·h2[i] (NOT unit(16, H), whose second half would read h2[8+i])
    let mut gu_rows = unit(DFF, H);
    for i in 0..DFF {
        let mut row = vec![0.0; H];
        row[i] = 1.0;
        gu_rows.push(row);
    }
    let down_rows = unit(H, DFF);
    let mut qkv_rows = vec![vec![0.0f64; H]; 8]; // q rows, k rows: zero
    qkv_rows.extend(v_rows);

    let lw = LayerW {
        qa: Proj::empty(),
        qb: Proj::empty(),
        kva: Proj::empty(),
        kvb: Proj::empty(),
        qa_ln: vec![],
        kva_ln: vec![],
        dff: DFF,
        // q, k rows zero (softmax over the single key is 1 regardless); v picks x[0..4];
        // o scatters them back to dims 0..4 — the closed form needs no softmax arithmetic.
        qkv: proj(12, H, &qkv_rows),
        qkv_bias: None,
        o: proj(H, 4, &o_rows),
        gateup: proj(2 * DFF, H, &gu_rows),
        down: proj(H, DFF, &down_rows),
        router: Proj::empty(),
        experts: vec![],
        shared: None,
        shared_gate: Proj::empty(),
        router_bias: None,
        tiers: None,
        dn: None,
        hc: Some(LayerHc {
            attn: identity_hc(H, 1, 4, false),
            ffn: identity_hc(H, 1, 4, false),
        }),
        idx: None,
        ple: None,
        ln1: vec![],
        ln2: vec![],
        q_norm: None,
        k_norm: None,
    };

    // the token's raw embedding row, as F32 storage bytes so `RawRows::row_into` reads it back
    let row: Vec<f64> = (0..H)
        .map(|i| (i as f64 * 0.25 - 1.5).cos() * 0.7)
        .collect();
    let mut raw = Vec::with_capacity(H * 4);
    for v in &row {
        raw.extend_from_slice(&(*v as f32).to_le_bytes());
    }

    let m = Model {
        cfg: cfg.clone(),
        layers: vec![lw],
        embed: Proj::empty(),
        lm: Some(proj(H, H, &unit(H, H))),
        final_norm: vec![], // the head hc mixer IS the final norm
        head_hc: Some(identity_hc(H, 1, 4, true)),
        ple_table: None,
        embed_raw: Some(Arc::new(RawRows {
            raw,
            ggml_type: GGML_TYPE_F32,
            dim: H,
            rows: 1,
        })),
    };

    // the state is built literally: `Qwen4State::new` mirrors the LOADER's hc > 1 assert, and
    // this test deliberately sits one below it.
    let mut st = Qwen4State {
        base: HybridState::new(&m.cfg),
        hc: vec![0.0; H],
    };
    let got = cpu_step_qwen4exp(&m, &mut st, 0);

    // ── the closed form, plain loops ──
    // hc-mix at hc=1, identity weights: mixed = rms(res); inject = 0 ⇒ combine = res + delta
    let x1 = rms(&row, EPS);
    let mut x2 = row.clone();
    for i in 0..4 {
        x2[i] += x1[i]; // attn delta: o(v(mixed)) = [x1[0..4], 0…]
    }
    let h2 = rms(&x2, EPS);
    let mut x3 = x2.clone();
    for i in 0..DFF {
        x3[i] += silu(h2[i]) * h2[i]; // ffn delta: silu(gate)·up, then down (identity rows)
    }
    let want = rms(&x3, EPS); // head mix, identity weights, then the identity lm head

    let dmax = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("[hc1] max |got − closed form| = {dmax:.3e}");
    assert!(
        dmax < 1e-5,
        "hc=1 degenerate step differs from the closed form by {dmax}"
    );
    // and the state carries the final residual streams
    assert_eq!(st.hc.len(), H);
    assert_eq!(st.base.pos, 1);
}

/// **(c)** with identity-like hc weights, two hc-mix + hc-combine passes are an identity round
/// trip on the residual: zero inject ⇒ weight exactly 2·sigmoid(0) = 1.
#[test]
fn two_mix_combine_passes_round_trip_identity() {
    const HIDDEN: usize = 8;
    const HC: usize = 4;
    const HC_LR: usize = 8;
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden: HIDDEN,
        layers: 1,
        nh: 1,
        nkv: 1,
        hd: 4,
        dff: 8,
        vocab: 8,
        eps: 1e-6,
        theta: 1e4,
        has_bias: false,
        has_qk_norm: false,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: false,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 4,
        hc: HC,
        hc_low_rank: HC_LR,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: vec![0],
        ple: None,
    };
    let hcmod = identity_hc(HIDDEN, HC, HC_LR, false);

    // streams with DISTINCT per-stream values, so a stream swap or a flatten-order bug shows
    let mut res = vec![0f64; HIDDEN * HC];
    for s in 0..HC {
        for i in 0..HIDDEN {
            res[s * HIDDEN + i] = ((s * 31 + i * 7) % 13) as f64 / 6.0 - 1.0;
        }
    }
    let y1: Vec<f64> = (0..HIDDEN).map(|i| 0.5 - i as f64 * 0.1).collect();
    let y2: Vec<f64> = (0..HIDDEN).map(|i| -0.25 + i as f64 * 0.05).collect();

    let (mix1, inj1) = hc_mix(&cfg, &hcmod, &res, cfg.eps);
    assert_eq!(inj1.len(), HC);
    assert!(
        inj1.iter().all(|v| v.abs() < 1e-12),
        "zero down_inject rows must give zero inject rows"
    );
    let r1 = hc_combine(&res, &y1, &inj1);

    let (mix2, inj2) = hc_mix(&cfg, &hcmod, &r1, cfg.eps);
    let r2 = hc_combine(&r1, &y2, &inj2);

    // mix1/mix2 are the mixed (norm-replacement) vectors the mixers would read: at identity
    // weights that is the per-stream mean of the rms-normed streams — assert it is FINITE and
    // the round trip itself is exact.
    assert_eq!(mix1.len(), HIDDEN);
    assert_eq!(mix2.len(), HIDDEN);
    assert!(mix1.iter().all(|v| v.is_finite()));

    let dmax = r2
        .iter()
        .zip(&res)
        .zip(&y1.iter().zip(&y2).map(|(a, b)| a + b).collect::<Vec<_>>())
        .map(|((a, r), y)| (a - (r + y)).abs())
        .fold(0.0, f64::max);
    eprintln!("[round-trip] max |r2 − (res + y1 + y2)| = {dmax:.3e}");
    assert!(
        dmax < 1e-12,
        "identity-like hc mix/combine must round trip within 1e-12, got {dmax}"
    );
}

// ── (b) the fixture against an independent computation ──────────────────────────────────────────

/// Plain-loop matvec over a ROW-MAJOR f32 weight (`m` rows of width `k`) — the tests' own dot,
/// deliberately NOT the crate's `cpu_matvec`.
fn mv(w: &[f32], x: &[f64], k: usize) -> Vec<f64> {
    w.chunks_exact(k)
        .map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum())
        .collect()
}

fn l2_heads(x: &[f64], heads: usize, hd: usize, eps: f64) -> Vec<f64> {
    let mut y = x.to_vec();
    for h in 0..heads {
        let s = &mut y[h * hd..(h + 1) * hd];
        let ss: f64 = s.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss + eps).sqrt();
        for v in s.iter_mut() {
            *v *= inv;
        }
    }
    y
}

/// **(b)** first-block logits: the forward (packed faces) against an independent plain-loop
/// computation over the dequantized f32 weights, straight off the GGUF.
#[test]
fn first_block_logits_match_an_independent_computation() {
    let path = fixture1();
    // The F32 carrier: `pack_proj_for` fills `Proj.cpu` with the SOURCE weights verbatim (its
    // words face IS the weights), so every projection serves the exact f32 dequant and the
    // forward reads exactly the weights below. (F16 would round every mirror through f16 —
    // `pack.rs`'s `cpu[rr·k+kk] = f16_to_f32(f32_to_f16(v))` — which put a 1e-4-relative carrier
    // rounding into this comparison; the carrier's own rounding belongs to the carrier lane.)
    // ONE exception remains: the loader packs the lm head as a Q4 ROW CHART regardless of
    // carrier (its chunked pack) — swapped to the exact dequant mirror, same reason.
    let mut m = load_model_qwen4exp_gguf(&path, Carrier::F32, true);
    {
        let g0 = Gguf::open(&path).unwrap();
        let lm = m.lm.as_mut().unwrap();
        lm.cpu = g0.dequant("output.weight").unwrap();
        lm.rowq.clear();
        lm.qsub.clear();
        lm.qsup.clear();
        lm.dfr.clear();
        lm.lofr.clear();
    }
    let tok = 5usize;
    let mut st = Qwen4State::new(&m.cfg);
    let got = cpu_step_qwen4exp_layers(&m, &mut st, tok, 1);
    assert!(
        st.hc.iter().all(|v| v.is_finite()),
        "the forward must leave finite residual streams (a NaN here means a stage diverged — \
         past cause: a positive fixture ssm_a made decay exp(+softplus·a) overflow to Inf, and \
         deltanet_core's `state *= decay` turned the zero state into 0·Inf)"
    );

    // ── the independent computation, run on TWO grids ──
    // `narrow = false`: the f64 ORACLE — plain loops, f64 end to end, the math as specified.
    // `narrow = true`: the same math on the FORWARD's f32 grid — every matvec input narrowed
    // to f32 and accumulated in f32 (`cpu_matvec_f32_with`'s contract) and the delta rule's
    // state on the f32 grid (`DeltaNetState::recur` is f32; `deltanet_core` narrows each
    // `delta·k` update). The oracle bounds the truth; the mimic ATTRIBUTES any gap: if the
    // mimic reproduces the forward closely, the difference against the oracle is the f32 grid
    // and nothing else.
    let g = Gguf::open(&path).expect("open fixture");
    let deq = |n: &str| g.dequant(n).unwrap_or_else(|e| panic!("{n}: {e}"));
    let hidden = m.cfg.hidden as usize;
    let (hc, hc_lr) = (m.cfg.hc, m.cfg.hc_low_rank);
    let eps = m.cfg.eps as f64;
    let dnc = m.cfg.dn.as_ref().unwrap();

    let tok_embd = deq("token_embd.weight");
    let row = &tok_embd[tok * hidden..(tok + 1) * hidden];
    let hc_dim = hidden * hc;

    let attn_norm = deq("blk.0.hc_attn_norm.weight");
    let attn_up = deq("blk.0.hc_attn_up.weight");
    let attn_di = deq("blk.0.hc_attn_down_inject.weight");
    let qkv_gate = deq("blk.0.attn_qkv_gate.weight");
    let beta_alpha = deq("blk.0.ssm_beta_alpha.weight");
    let conv1d = deq("blk.0.ssm_conv1d.weight");
    let ssm_norm = deq("blk.0.ssm_norm.weight");
    let ssm_out = deq("blk.0.ssm_out.weight");
    let ffn_norm = deq("blk.0.hc_ffn_norm.weight");
    let ffn_up = deq("blk.0.hc_ffn_up.weight");
    let ffn_di = deq("blk.0.hc_ffn_down_inject.weight");
    let router_w = deq("blk.0.ffn_gate_inp.weight");
    let gate_exps = deq("blk.0.ffn_gate_exps.weight");
    let up_exps = deq("blk.0.ffn_up_exps.weight");
    let down_exps = deq("blk.0.ffn_down_exps.weight");
    let sg_w = deq("blk.0.ffn_gate_inp_shexp.weight");
    let sh_gate_w = deq("blk.0.ffn_gate_shexp.weight");
    let sh_up_w = deq("blk.0.ffn_up_shexp.weight");
    let sh_down_w = deq("blk.0.ffn_down_shexp.weight");
    let head_norm = deq("output_hc_norm.weight");
    let head_up = deq("output_hc_up.weight");
    let head_down = deq("output_hc_down.weight");
    let lm_w = deq("output.weight");

    let run_grid = |narrow: bool| -> (Vec<f64>, Vec<f64>) {
        let mvn = |w: &[f32], x: &[f64], k: usize| -> Vec<f64> {
            if narrow {
                let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                w.chunks_exact(k)
                    .map(|r| r.iter().zip(&xf).map(|(a, b)| a * b).sum::<f32>() as f64)
                    .collect()
            } else {
                mv(w, x, k)
            }
        };
        // hc streams: hc identical copies of the row
        let mut res = vec![0f64; hc_dim];
        for s in 0..hc {
            for i in 0..hidden {
                res[s * hidden + i] = row[i] as f64;
            }
        }

        let hcmix = |res: &[f64],
                     norm: &[f32],
                     up: &[f32],
                     down_inj: &[f32],
                     di_rows: usize|
         -> (Vec<f64>, Vec<f64>) {
            let mut xn = vec![0f64; hc_dim];
            for s in 0..hc {
                let ss: f64 = res[s * hidden..(s + 1) * hidden]
                    .iter()
                    .map(|v| v * v)
                    .sum();
                let inv = 1.0 / (ss / hidden as f64 + eps).sqrt();
                for i in 0..hidden {
                    xn[s * hidden + i] = res[s * hidden + i] * inv * norm[s * hidden + i] as f64;
                }
            }
            let lo_inj = mvn(down_inj, &xn, hc_dim);
            let has_inject = di_rows == hc_lr + hc;
            let n_lo = lo_inj.len() - if has_inject { hc } else { 0 };
            let inv_hc = 1.0 / hc as f64;
            let lo: Vec<f64> = lo_inj[..n_lo].iter().map(|v| v * inv_hc).collect();
            let inject: Vec<f64> = if has_inject {
                lo_inj[n_lo..].iter().map(|v| v * inv_hc).collect()
            } else {
                vec![]
            };
            let lo: Vec<f64> = lo.iter().map(|v| silu(*v)).collect();
            let gate = mvn(up, &lo, hc_lr);
            let mut mixed = vec![0f64; hidden];
            for s in 0..hc {
                for i in 0..hidden {
                    mixed[i] += xn[s * hidden + i] * sigmoid(gate[s * hidden + i]);
                }
            }
            for v in mixed.iter_mut() {
                *v *= inv_hc;
            }
            (mixed, inject)
        };
        let hccomb = |res: &[f64], d: &[f64], inject: &[f64]| -> Vec<f64> {
            let mut out = vec![0f64; res.len()];
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[s]);
                for i in 0..hidden {
                    out[s * hidden + i] = res[s * hidden + i] + d[i] * w;
                }
            }
            out
        };

        // ── token mixer: the delta-net, token 0, zero state ──
        let (mixed, inject) = hcmix(&res, &attn_norm, &attn_up, &attn_di, hc_lr + hc);
        let (hd, hk, hv) = (dnc.head_dim, dnc.n_k_heads, dnc.n_v_heads);
        let (kd, vd) = (hd * hk, hd * hv);
        let cd = 2 * kd + vd;
        let dneps = dnc.eps as f64;

        let qkv = mvn(&qkv_gate[..cd * hidden], &mixed, hidden);
        let z = mvn(&qkv_gate[cd * hidden..], &mixed, hidden);
        let beta_raw = mvn(&beta_alpha[..hv * hidden], &mixed, hidden);
        let alpha = mvn(&beta_alpha[hv * hidden..], &mixed, hidden);

        // causal conv, zero history: only the current tap fires, then silu
        let taps = dnc.d_conv - 1;
        let mut y = vec![0f64; cd];
        for ch in 0..cd {
            let mut acc = 0f64;
            for r in 0..taps {
                acc += conv1d[ch * dnc.d_conv + r] as f64 * 0.0;
            }
            acc += conv1d[ch * dnc.d_conv + taps] as f64 * qkv[ch];
            y[ch] = silu(acc);
        }
        let q = l2_heads(&y[..kd], hk, hd, dneps);
        let k = l2_heads(&y[kd..2 * kd], hk, hd, dneps);
        let v = &y[2 * kd..2 * kd + vd];
        let beta: Vec<f64> = beta_raw.iter().map(|v| sigmoid(*v)).collect();
        // `decay = exp(softplus(alpha + dt_bias) · a)` multiplies only the CARRIED state, which
        // is zero at token 0 — a no-op in this first step, exactly as `deltanet_core` computes
        // it (0 · decay = 0), so the delta carries no decay factor either.

        let scale = 1.0 / (hd as f64).sqrt();
        let mut o = vec![0f64; vd];
        for h in 0..hv {
            let kh = h % hk;
            // M[j] starts 0 and the delta rule has no decay term on the DELTA: M[j] = v_j·beta·k
            // and o[j] = dot(M[j], q)/√hd. On the forward's grid the state rows are f32, and
            // each `delta·k` update is narrowed on write.
            let mut mrows = vec![0f64; hd * hd];
            for j in 0..hd {
                let dj = v[h * hd + j] * beta[h];
                for i in 0..hd {
                    let upd = dj * k[kh * hd + i];
                    mrows[j * hd + i] = if narrow { upd as f32 as f64 } else { upd };
                }
            }
            for j in 0..hd {
                o[h * hd + j] = (mrows[j * hd..(j + 1) * hd]
                    .iter()
                    .zip(&q[kh * hd..(kh + 1) * hd])
                    .map(|(a, b)| a * b)
                    .sum::<f64>())
                    * scale;
            }
        }
        // gated norm: rms per v-head, gain ssm_norm, sigmoid(z) — THE qwen4exp fork
        let mut gated = vec![0f64; vd];
        for h in 0..hv {
            let ss: f64 = o[h * hd..(h + 1) * hd].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / hd as f64 + dneps).sqrt();
            for j in 0..hd {
                gated[h * hd + j] =
                    o[h * hd + j] * inv * ssm_norm[j] as f64 * sigmoid(z[h * hd + j]);
            }
        }
        let d = mvn(&ssm_out, &gated, vd);
        let res = hccomb(&res, &d, &inject);

        // ── the MoE FFN: 2 experts, top-2 of 2, renormalised softmax; shared expert behind its
        // sigmoid gate ──
        let (mixed, inject) = hcmix(&res, &ffn_norm, &ffn_up, &ffn_di, hc_lr + hc);
        let logits = mvn(&router_w, &mixed, hidden);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let mut score: Vec<f64> = ex.iter().map(|v| v / zsum).collect();
        let s: f64 = score.iter().sum();
        for v in score.iter_mut() {
            *v /= s;
        }
        let mut f = vec![0f64; hidden];
        let dff = m.cfg.moe_dff;
        for (e, w) in score.iter().enumerate() {
            let gu_gate = &gate_exps[e * dff * hidden..(e + 1) * dff * hidden];
            let gu_up = &up_exps[e * dff * hidden..(e + 1) * dff * hidden];
            let gate = mvn(gu_gate, &mixed, hidden);
            let up = mvn(gu_up, &mixed, hidden);
            let act: Vec<f64> = (0..dff).map(|i| silu(gate[i]) * up[i]).collect();
            let ed = mvn(
                &down_exps[e * dff * hidden..(e + 1) * dff * hidden],
                &act,
                dff,
            );
            for i in 0..hidden {
                f[i] += w * ed[i];
            }
        }
        let sgate = sigmoid(mvn(&sg_w, &mixed, hidden)[0]);
        let sh_gate = mvn(&sh_gate_w, &mixed, hidden);
        let sh_up = mvn(&sh_up_w, &mixed, hidden);
        let sh_act: Vec<f64> = (0..m.cfg.shared_dff)
            .map(|i| silu(sh_gate[i]) * sh_up[i])
            .collect();
        let sh = mvn(&sh_down_w, &sh_act, m.cfg.shared_dff);
        for i in 0..hidden {
            f[i] += sgate * sh[i];
        }
        let res = hccomb(&res, &f, &inject);

        // ── the head: hc-mix with NO inject (the file's down rows only), then output ──
        let (hn, hinj) = hcmix(&res, &head_norm, &head_up, &head_down, hc_lr);
        assert!(
            hinj.is_empty(),
            "the head computation must see no inject rows"
        );
        let logits = mvn(&lm_w, &hn, hidden);
        (logits, res)
    };

    let (want, res_oracle) = run_grid(false);
    let (mimic, res_mimic) = run_grid(true);
    let mrel = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0.0, f64::max)
    };

    // ── ATTRIBUTION: the f32-grid mimic against the forward. The mimic is the SAME math on the
    // forward's OWN grid (matvec inputs narrowed to f32, f32 dot accumulation, f32 delta-rule
    // state), so it must reproduce the forward to ~1e-9 — anything larger would mean the
    // forward's arithmetic differs from the specified math, not merely its float grid.
    let mimic_streams = mrel(&res_mimic, &st.hc);
    let mimic_logits = mrel(&mimic, &got);
    eprintln!(
        "[first-block] f32-grid mimic vs forward: streams {mimic_streams:.3e}, logits \
         {mimic_logits:.3e}"
    );
    assert!(
        mimic_streams < 1e-9 && mimic_logits < 1e-9,
        "the f32-grid mimic must reproduce the forward ({mimic_streams:.3e} streams, \
         {mimic_logits:.3e} logits) — a larger gap means the forward's arithmetic differs from \
         the specified math, not merely its float grid"
    );

    // ── the ORACLE bound: forward vs the f64 math, the gap being the f32 grid alone ──
    let relmax = mrel(&got, &want);
    let srel = mrel(&st.hc, &res_oracle);
    eprintln!(
        "[first-block] forward vs f64 oracle: streams {srel:.3e}, logits {relmax:.3e} relative"
    );
    assert!(
        srel < 1e-4 && relmax < 1e-4,
        "first-block outputs differ from the f64 oracle: streams {srel:.3e}, logits {relmax:.3e} \
         relative (bounds 1e-4) — the forward narrows every activation to f32 between \
         projections and accumulates each row dot in f32; the f32-grid mimic reproduces the \
         forward to {mimic_logits:.1e}, so the whole gap is that grid"
    );
}

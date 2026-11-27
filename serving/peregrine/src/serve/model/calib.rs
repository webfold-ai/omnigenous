//! GPTQ/merge CALIBRATION: the per-matmul input Grams (full and diagonal) and the
//! on-distribution walk that fills them.

use super::*;

// ── GPTQ quantization: calibrate per-matrix input Grams, then error-feedback quantize ─────────────
// `pack_proj` above fits each 32-block by naive min/max — activation-blind, no error-feedback, so it
// collapses below ~4 bits (q2 GATE deviation ~4e0). GPTQ (`hashtrinity::gptq`) instead quantizes each
// column and pushes its residual onto the not-yet-quantized columns through H⁻¹ (H = XᵀX + damping),
// minimizing the OUTPUT distortion the forward feels. One calibration pass builds each matmul's input
// Gram; then every weight is re-quantized into the SAME carrier chart the GPU already reads.

/// Per-matmul calibration Grams `G = XᵀX` (`X` = that matrix's input activations over the calib
/// tokens), one per layer per projection, plus the shared final-hidden Gram for embed/lm.
pub struct Grams {
    pub qkv: Vec<Vec<f64>>,    // [layer] → hidden²   (input = rmsnorm(x, ln1))
    pub o: Vec<Vec<f64>>,      // [layer] → (nh·hd)²  (input = attention output)
    pub gateup: Vec<Vec<f64>>, // [layer] → hidden²   (input = rmsnorm(x, ln2))
    pub down: Vec<Vec<f64>>,   // [layer] → dff²      (input = swiglu activation)
    pub lm: Vec<f64>,          // hidden²             (input = rmsnorm(x, final); embed/lm share it)
}

/// Which matmul an activation is the input of — the address a [`GramSink`] files it under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Qkv,
    O,
    GateUp,
    Down,
    Lm,
}

/// The calibration walk's output surface. One forward ([`calib_step`]) visits every matmul input; a
/// sink decides what to keep. [`Grams`] keeps the full `XᵀX` (what GPTQ's error feedback needs,
/// O(k²)/token); [`DiagGrams`] keeps only its diagonal `Σ xᵢ²` (what the fold MERGE needs,
/// O(k)/token). One walk, two ledgers — the accumulate is the same `+` monoid either way.
pub trait GramSink {
    /// File one matmul input activation.
    fn add(&mut self, which: Which, layer: usize, x: &[f64]);
}

/// **The no-op ledger** — the sink [`cpu_hidden`] passes when nobody is calibrating. Keeping nothing
/// is the third ledger, not a special case: it is the `+` monoid's identity read at zero cost, and
/// it is what lets the served forward and the calibration walk be ONE function instead of two that
/// drift (see [`cpu_hidden_with`]).
impl GramSink for () {
    #[inline(always)]
    fn add(&mut self, _which: Which, _layer: usize, _x: &[f64]) {}
}

/// Per-matmul **diagonal** Grams `diag(XᵀX) = Σ_t x_t ⊙ x_t` — the per-input-channel activation
/// energy. This is the precision (Fisher-diagonal) weight the closed-form checkpoint MERGE solves
/// with: minimising `Σ_m ‖X_m(W − W_m)ᵀ‖²_F` over `M` checkpoints gives
/// `W = (Σ_m W_m G_m)(Σ_m G_m)⁻¹`, which for diagonal `G` is the elementwise
/// `W[i,j] = Σ_m g_m[j]·W_m[i,j] / Σ_m g_m[j]` — the fold's own normal equations
/// (`TrainingCollapse.gram_stack` for the sum, `ridgeHead_unique` for the solve,
/// `normal_equations_order_free` for the order-freedom, `stage_removal_exact` for the unmerge).
///
/// Why diagonal and not the full Gram: at Qwen2.5-0.5B the full `Grams` are **5.01 GB** (the `down`
/// Grams alone are 4.54 GB at `dff=4864 × 24` layers) and cost O(k²)/token; the diagonal is
/// **1.46 MB** and O(k)/token. The merge only ever reads the diagonal.
pub struct DiagGrams {
    pub qkv: Vec<Vec<f64>>,
    pub o: Vec<Vec<f64>>,
    pub gateup: Vec<Vec<f64>>,
    pub down: Vec<Vec<f64>>,
    pub lm: Vec<f64>,
    /// Tokens folded in — so two calibrations of different length can be compared/rescaled.
    pub ntok: usize,
}

impl DiagGrams {
    /// Zeroed diagonal ledgers for `c`'s geometry.
    pub fn new(c: &Config) -> DiagGrams {
        let qn = c.nh * c.hd;
        DiagGrams {
            qkv: (0..c.layers).map(|_| vec![0f64; c.hidden]).collect(),
            o: (0..c.layers).map(|_| vec![0f64; qn]).collect(),
            gateup: (0..c.layers).map(|_| vec![0f64; c.hidden]).collect(),
            down: (0..c.layers).map(|_| vec![0f64; c.dff]).collect(),
            lm: vec![0f64; c.hidden],
            ntok: 0,
        }
    }
    /// Total bytes held — the honesty column against the full Gram's.
    pub fn bytes(&self) -> usize {
        8 * (self
            .qkv
            .iter()
            .chain(&self.o)
            .chain(&self.gateup)
            .chain(&self.down)
            .map(|v| v.len())
            .sum::<usize>()
            + self.lm.len())
    }
}

impl GramSink for DiagGrams {
    fn add(&mut self, which: Which, layer: usize, x: &[f64]) {
        let g = match which {
            Which::Qkv => &mut self.qkv[layer],
            Which::O => &mut self.o[layer],
            Which::GateUp => &mut self.gateup[layer],
            Which::Down => &mut self.down[layer],
            Which::Lm => {
                self.ntok += 1; // the final-norm hidden is visited exactly once per token
                &mut self.lm
            }
        };
        for (gi, &xi) in g.iter_mut().zip(x) {
            *gi += xi * xi;
        }
    }
}

impl GramSink for Grams {
    fn add(&mut self, which: Which, layer: usize, x: &[f64]) {
        let n = x.len();
        let g = match which {
            Which::Qkv => &mut self.qkv[layer],
            Which::O => &mut self.o[layer],
            Which::GateUp => &mut self.gateup[layer],
            Which::Down => &mut self.down[layer],
            Which::Lm => &mut self.lm,
        };
        accum_gram(g, x, n);
    }
}

/// Accumulate the outer product `g += x⊗x` — the Gram's per-token contribution. O(n²)/token.
fn accum_gram(g: &mut [f64], x: &[f64], n: usize) {
    // The rank-1 Gram is the CORE's (`apeiron::learn::solve::syrk::wsyrk`). This function only
    // converts: `wsyrk`'s inputs must sit under its Q32.32 bound, so the row is scaled by a power of
    // two and the result is scaled back by its square (the Gram is quadratic in the row).
    const ONE: f64 = 4_294_967_296.0;
    let m = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut shift = 0u32;
    let mut s = m;
    while s > 8.0 {
        s *= 0.5;
        shift += 1;
    }
    let f = 1.0 / (1u64 << shift) as f64;
    let xq: Vec<i64> = x
        .iter()
        .map(|v| (v * f * ONE).round() as i64)
        .collect();
    if let Ok(gram) = apeiron::learn::solve::syrk::wsyrk(&xq, None, 1, n) {
        let back = 1.0 / (f * f);
        for (gi, gq) in g.iter_mut().zip(&gram) {
            *gi += (*gq as f64) / ONE * back;
        }
        return;
    }
    // The core refuses a row whose entries leave its domain; fall back to the direct accumulation
    // rather than dropping the row's contribution.
    for i in 0..n {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = &mut g[i * n..i * n + n];
        for (j, gj) in row.iter_mut().enumerate() {
            *gj += xi * x[j];
        }
    }
}

/// **The LEGACY calibration step — the second, drifted copy of the forward, kept ONLY as the
/// [`calibrate_into`] null control (`SERVEFOLD_CALIB_LEGACY=1`).**
///
/// Its doc used to say it *"mirrors `cpu_step`'s arithmetic exactly"*. It does not. Unlike the
/// batched prefill, which is bit-exact *because it calls [`attn_head_into`]*, this body writes its
/// own attention reduction, and the two had drifted three ways:
///
/// | stage | [`attn_head_into`] (served) | here |
/// |---|---|---|
/// | score accumulation | **f32**, `i`-outer / `s`-inner over the contiguous `kc` row | **f64**, `s`-outer / `i`-inner |
/// | softmax `exp` | [`fast_exp`] (f32, ~1e-7 relative) | f64 libm `.exp()` |
/// | value accumulation | **f32** (`ah32`) | f64 |
///
/// and in the *other* direction the SwiGLU here is `fast_exp` on f32 while [`cpu_hidden`]'s is f64
/// `.exp()`, and the RoPE is recomputed per layer rather than read from [`rope_table`]. None of
/// these is a ULP difference: `fast_exp`'s ~1e-7 is a thousand times an f32 ULP at unit scale.
///
/// **Why it mattered.** [`calibrate`]'s own doc states the requirement — *"the Gram reflects the
/// activation statistics inference actually sees"* — and the `O` Gram is filed from `att`, so every
/// packed weight was fitted to an attention the product does not run. The default walk now calls
/// [`cpu_hidden_with`], i.e. the served reduction, because there is only one of it.
///
/// This copy survives as the D3 null control: it is what reproduces every Gram, every packed weight
/// and every logit recorded before the merge, and it is the arm the gap was measured against.
fn calib_step_legacy(
    m: &Model,
    st: &mut CpuState,
    g: &mut dyn GramSink,
    pos: usize,
    tok: usize,
) -> Vec<f64> {
    let c = &m.cfg;
    let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        g.add(Which::Qkv, l, &h);
        let mut qkv = cpu_matvec(&lw.qkv, &h);
        if let Some(b) = &lw.qkv_bias {
            for (v, &bb) in qkv.iter_mut().zip(b) {
                *v += bb as f64;
            }
        }
        if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
            cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
        }
        cpu_rope(&mut qkv[0..qn], c.nh, c.hd, c.theta, pos);
        cpu_rope(&mut qkv[qn..qn + kn], c.nkv, c.hd, c.theta, pos);
        for hh in 0..c.nkv {
            {
                let kh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + hh * c.hd + i]).collect();
                let vh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + hh * c.hd + i]).collect();
                st.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
            }
        }
        let scale = 1.0 / (c.hd as f64).sqrt();
        let group = c.nh / c.nkv;
        let mut att = vec![0f64; qn];
        for hh in 0..c.nh {
            let kvh = hh / group;
            let len = pos + 1;
            let mut sc = vec![0f64; len];
            let mut mx = f64::NEG_INFINITY;
            for s in 0..len {
                let mut dot = 0.0;
                for i in 0..c.hd {
                    dot += qkv[hh * c.hd + i] * st.kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64;
                }
                sc[s] = dot * st.ks[l][s * c.nkv + kvh] as f64 * scale;
                mx = mx.max(sc[s]);
            }
            let tot: f64 = sc.iter().map(|z| (z - mx).exp()).sum();
            for i in 0..c.hd {
                att[hh * c.hd + i] = (0..len)
                    .map(|s| {
                        (sc[s] - mx).exp() / tot
                            * st.vc[l][(kvh * kv_cap() + s) * c.hd + i] as f64
                            * st.vs[l][s * c.nkv + kvh] as f64
                    })
                    .sum();
            }
        }
        g.add(Which::O, l, &att);
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        g.add(Which::GateUp, l, &h2);
        let gu = cpu_matvec(&lw.gateup, &h2);
        // SiLU on the fast exp (f32): the f64 libm exp here was dff·layers ≈ 117k sequential
        // calls per token.
        let a: Vec<f64> = (0..c.dff)
            .map(|i| {
                let g = gu[i] as f32;
                (g / (1.0 + fast_exp(-g)) * gu[c.dff + i] as f32) as f64
            })
            .collect();
        g.add(Which::Down, l, &a);
        let d = cpu_matvec(&lw.down, &a);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    let xf = cpu_rms(&x, &m.final_norm, c.eps);
    g.add(Which::Lm, 0, &xf);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

/// One calibration forward step, filing every matmul input on the way past — **the served forward,
/// not a copy of it.** [`cpu_hidden_with`] is [`cpu_hidden`] with the sink threaded through; the lm
/// head is the one projection it leaves off, applied here so the walk can chain greedily.
///
/// `topk_arg = 0` ⇒ [`env_topk`], i.e. whatever sparse read this process serves: calibrating a dense
/// attention for a `SERVEFOLD_TOPK` run would be the same off-distribution defect one level up.
fn calib_step(
    m: &Model,
    st: &mut CpuState,
    g: &mut dyn GramSink,
    pos: usize,
    tok: usize,
) -> Vec<f64> {
    let xf = cpu_hidden_with(m, st, pos, tok, 0, g);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

/// `SERVEFOLD_CALIB_LEGACY=1` — calibrate through [`calib_step_legacy`], the pre-merge hand-rolled
/// attention. The D3 null control for the merge: with it set, every Gram, every packed weight and
/// every served logit reproduce the tree before the change. Read once (a getenv per token would sit
/// inside the calibration walk).
pub fn calib_legacy() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("SERVEFOLD_CALIB_LEGACY").is_some())
}

/// **The calibration walk — one loop, any ledger.** [`calibrate`] and [`calibrate_diag`] were two
/// copies of this body differing only in which `GramSink` they allocated; the walk itself is the
/// same on-distribution greedy chain either way.
///
/// `legacy` selects the reduction: `false` (the default, and what [`calib_legacy`] returns unset) is
/// the served [`cpu_hidden_with`]; `true` is [`calib_step_legacy`]. It is an argument rather than a
/// process-global read so that one process can run BOTH arms — which is what measuring the gap
/// between them requires, and `STATE.md`'s DISCIPLINE section wants within-run.
///
/// **Returns the token chain the walk actually visited, and that return value is not a convenience.**
/// The walk is greedy and self-conditioning, so a reduction change can move the Gram two ways that
/// look identical in the numbers and mean opposite things: the same text seen through different
/// arithmetic (a real off-distribution defect), or *different text* (the chains forked, and the Gram
/// gap is mostly a corpus gap). Nothing downstream can tell those apart, so the chain leaves with
/// the ledger and any instrument comparing two arms must report where they diverge.
pub fn calibrate_into(
    m16: &Model,
    ncalib: usize,
    g: &mut dyn GramSink,
    legacy: bool,
) -> Vec<usize> {
    // Calibrate ON-DISTRIBUTION: fp16's OWN greedy continuation, so the Gram reflects the activation
    // statistics inference actually sees (pseudo-random token ids give an off-distribution Gram and
    // GPTQ then compensates for the wrong thing). Seed at token 1, greedy-chain for `ncalib` steps.
    let mut st = CpuState::new(&m16.cfg);
    let mut tok = 1usize;
    let mut chain = Vec::with_capacity(ncalib);
    for pos in 0..ncalib {
        chain.push(tok);
        let logits = if legacy {
            calib_step_legacy(m16, &mut st, g, pos, tok)
        } else {
            calib_step(m16, &mut st, g, pos, tok)
        };
        tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
    }
    chain
}

/// The calibration token sequence — the GATE's own pseudo-random ids, so calibration and eval share
/// a distribution. (`DEC_PROMPT`-style real text is the quality knob; this keeps it self-contained.)
fn calib_tokens(vocab: usize, n: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 9973 + 11) % vocab.min(50000)).collect()
}

/// Run the calibration forward over the f16 model and return the per-matmul input Grams.
pub fn calibrate(m16: &Model, ncalib: usize) -> Grams {
    let c = &m16.cfg;
    let qn = c.nh * c.hd;
    let mut g = Grams {
        qkv: (0..c.layers)
            .map(|_| vec![0f64; c.hidden * c.hidden])
            .collect(),
        o: (0..c.layers).map(|_| vec![0f64; qn * qn]).collect(),
        gateup: (0..c.layers)
            .map(|_| vec![0f64; c.hidden * c.hidden])
            .collect(),
        down: (0..c.layers).map(|_| vec![0f64; c.dff * c.dff]).collect(),
        lm: vec![0f64; c.hidden * c.hidden],
    };
    let _chain = calibrate_into(m16, ncalib, &mut g, calib_legacy());
    g
}

/// **The MERGE's calibration pass** — the same on-distribution walk as [`calibrate`], keeping only
/// the DIAGONAL of each matmul's input Gram. O(k)/token instead of O(k²), and 1.46 MB instead of
/// 5.01 GB at 0.5B. `ncalib` tokens of the model's own greedy continuation, so the activation
/// statistics are the ones inference actually sees.
pub fn calibrate_diag(m16: &Model, ncalib: usize) -> DiagGrams {
    let mut g = DiagGrams::new(&m16.cfg);
    let _chain = calibrate_into(m16, ncalib, &mut g, calib_legacy());
    g
}

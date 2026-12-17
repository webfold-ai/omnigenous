//! **The Qwen3.5/3.8 hybrid forward** — 3 gated-delta-net layers to every 1 gated full attention.
//!
//! Kept as its own forward rather than a branch inside `cpu_hidden_with`, for two reasons. The
//! dense path is pinned by a bit-exact digest test and this architecture shares almost none of it
//! (partial rope, an output gate, two kinds of layer, a carried state that is not a KV cache); and
//! the state here is a different object — `HybridState` holds a fixed-size recurrent carry for 3/4
//! of the layers and a growing KV for the rest.
//!
//! This is the f64 REFERENCE. It exists to be right, and to be graded against llama.cpp; the served
//! path will not run through it.
//!
//! Reference for every step: llama.cpp `src/models/qwen35.cpp`. The three details that are specific
//! to this family and easy to miss:
//!
//! * **`attn_output_gate`** — `q_proj` emits `[q(hd), gate(hd)]` INTERLEAVED per head, and the
//!   attention output is multiplied by `sigmoid(gate)` *before* `o_proj`, not after.
//! * **partial rope** — only `rope_dims` of each `hd`-wide head rotate (64 of 256 on Qwen3.8), and
//!   the rest passes through untouched.
//! * multimodal rope with sections `[11,11,10]` reduces to ordinary rope for TEXT, because all
//!   three position components are equal. No mrope is needed to serve text.

use super::*;

/// Per-sequence state for a hybrid model: a fixed-size recurrent carry on the delta-net layers and
/// a growing KV on the attention layers.
///
/// The asymmetry is the point. At 1M tokens on Qwen3.8-27B the recurrent half is **151 MB and
/// does not grow**, while the attention half is 32 KiB/token — so a tier only has to serve a
/// quarter of the stack.
#[derive(Clone)]
pub struct HybridState {
    /// one per layer; only the delta-net layers use theirs
    pub dn: Vec<DeltaNetState>,
    /// `[layer][pos * nkv * hd]`, f64 — the reference keeps KV uncompressed on purpose
    pub k: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    pub pos: usize,
    /// **qwen4exp:** the RAW indexer keys, `[layer][pos * idx_dim]` — one per attention layer
    /// that has a compress ratio, appended per token by the qwen4exp forward at the same point
    /// the KV extends ([`attn_step`]). **Per token per layer this is `idx_dim` values — 128 on
    /// Qwen4-35B-A3B (4 indexer heads share ONE raw key per token; `index_k_proj` emits
    /// `idx_dim` regardless of the head count)**: 1 KiB/token/layer in this f64 carry, one
    /// eighth of the same layer's KV (2·nkv·hd = 1024 values → 8 KiB). Pooled keys are derived
    /// from these at score time (mean over the pool's members, norm, rope at the pool's first
    /// position), which keeps the persistent state at one thing and lets the pooling rule change
    /// without a cache format — llama.cpp persists one pooled key per completed pool instead; the
    /// values are the same, since a pool's members never change once it completes.
    pub idx_k: Vec<Vec<f64>>,
    /// **qwen4exp:** the PLE depthwise conv history, `(kernel − 1) · dilation` taps per channel,
    /// oldest first — empty unless the model carries PLE.
    pub ple_hist: Vec<f32>,
    /// **qwen4exp:** the `ngram − 1` tokens before `pos`, oldest first — the hash window.
    pub ple_toks: Vec<usize>,
}

impl HybridState {
    pub fn new(c: &Config) -> HybridState {
        let dnc = c.dn.expect("hybrid state on a non-hybrid config");
        let ple_hist = match (&c.ple, c.hc) {
            (Some(p), h) if h > 0 => {
                vec![0f32; (p.conv_kernel - 1) * p.ngram_size * h * c.hidden]
            }
            _ => Vec::new(),
        };
        HybridState {
            dn: (0..c.layers).map(|_| DeltaNetState::new(&dnc)).collect(),
            k: vec![Vec::new(); c.layers],
            v: vec![Vec::new(); c.layers],
            pos: 0,
            idx_k: vec![Vec::new(); c.layers],
            ple_hist,
            ple_toks: Vec::new(),
        }
    }
}

/// RMSNorm one head-wide slice with its own gain — `q_norm`/`k_norm` are per-head, width `hd`.
fn rms_head(x: &mut [f64], g: &[f32], eps: f32) {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f64 + eps as f64).sqrt();
    for (v, gg) in x.iter_mut().zip(g) {
        *v = *v * inv * *gg as f64;
    }
}

/// Rotate the first `dims` of a head, NeoX pairing (`j` with `j + dims/2`). `dims == 0` rotates
/// nothing; `dims < hd` leaves the tail untouched, which is what `partial_rotary_factor` means.
/// `pub(crate)`: the qwen4exp indexer ropes its pooled keys and queries with the same walk.
pub(crate) fn rope_partial(x: &mut [f64], dims: usize, theta: f32, pos: usize) {
    if dims == 0 {
        return;
    }
    let half = dims / 2;
    for j in 0..half {
        let inv = ((-2.0 * j as f32 / dims as f32) * theta.ln()).exp() as f64;
        let ang = pos as f64 * inv;
        let (c, s) = (ang.cos(), ang.sin());
        let (a, b) = (x[j], x[j + half]);
        x[j] = a * c - b * s;
        x[j + half] = b * c + a * s;
    }
}

/// **FLOOR PROBES on the reference arm** — the twins of `DEC_NOATTNGATE`/`DEC_FULLROPE` in
/// `GpuDecode`. Wrong output by construction on both sides, and that is what makes them useful:
/// turning one mechanism off in BOTH arms and seeing whether they then AGREE says whether the fault
/// is in that mechanism's device implementation. Turning it off on one side only says nothing.
fn probe_off(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

/// `HYBRID_FULLROPE=1` rotates the whole head, matching `DEC_FULLROPE`.
fn probe_rope_dims(c: &Config) -> usize {
    if probe_off("HYBRID_FULLROPE") {
        c.hd
    } else {
        c.rope_dims
    }
}

/// One gated full-attention layer. Returns the residual delta. `pub(crate)`: the qwen4exp
/// forward ([`super::cpu_step_qwen4exp`]) reuses it, passing the QSA selection its indexer made:
/// `sel` lists the cache positions that take part (ascending, a subset of `0..n`) and REPLACES
/// the causal mask. `None` is the dense causal walk — the qwen3.5 path, and the qwen4exp
/// dense-compare mode.
pub(crate) fn attn_step(
    c: &Config,
    lw: &LayerW,
    h: &[f64],
    st: &mut HybridState,
    l: usize,
    sel: Option<&[usize]>,
) -> Vec<f64> {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let qkv = cpu_matvec(&lw.qkv, h);

    // q_proj emits [q(hd), gate(hd)] per head when attn_gate is set, so its width is nh*hd*2
    let qw = if c.attn_gate { 2 * hd } else { hd };
    let qspan = nh * qw;

    let cap = super::qsa_field::capture_on();
    let mut q_pre = if cap { Vec::with_capacity(nh * hd) } else { Vec::new() };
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
        if cap {
            q_pre.extend_from_slice(&q[hh * hd..(hh + 1) * hd]);
        }
        rope_partial(
            &mut q[hh * hd..(hh + 1) * hd],
            probe_rope_dims(c),
            c.theta,
            st.pos,
        );
    }

    let k_pre = if cap { qkv[qspan..qspan + nkv * hd].to_vec() } else { Vec::new() };
    let mut kk = qkv[qspan..qspan + nkv * hd].to_vec();
    let vv = qkv[qspan + nkv * hd..qspan + 2 * nkv * hd].to_vec();
    for kh in 0..nkv {
        if let Some(g) = lw.k_norm.as_ref().filter(|_| !probe_off("HYBRID_NOQKNORM")) {
            rms_head(&mut kk[kh * hd..(kh + 1) * hd], g, c.eps);
        }
        rope_partial(
            &mut kk[kh * hd..(kh + 1) * hd],
            c.rope_dims,
            c.theta,
            st.pos,
        );
    }
    st.k[l].extend_from_slice(&kk);
    st.v[l].extend_from_slice(&vv);

    // attention over the cache. `sel` REPLACES the causal mask (the qwen4exp QSA selection): the
    // walk visits exactly the listed positions, ascending — a selection covering the whole cache
    // visits every t in the dense order, which is why the two walks are bit-identical there
    // (reference: build_attn_qsa feeds `sel` where build_attn would feed the kq_mask; "all
    // retained cells are in the token's sequence, so the kq_mask is not needed", qwen4exp.cpp
    // lines 938-940).
    let n = st.k[l].len() / (nkv * hd);
    if let Some(s) = sel {
        debug_assert!(
            s.windows(2).all(|w| w[0] < w[1]),
            "selection must be ascending"
        );
        debug_assert!(
            s.last().is_none_or(|&t| t < n),
            "selection reaches past the cache"
        );
    }
    let walk: Vec<usize> = match sel {
        Some(s) => s.to_vec(),
        None => (0..n).collect(),
    };
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0f64; nh * hd];
    for hh in 0..nh {
        let kvh = hh * nkv / nh; // GQA: heads share a kv head in contiguous groups
        let qh = &q[hh * hd..(hh + 1) * hd];
        let mut sc = vec![0f64; walk.len()];
        let mut mx = f64::NEG_INFINITY;
        for (i, &t) in walk.iter().enumerate() {
            let kt = &st.k[l][(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
            let d: f64 = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f64>() * scale;
            sc[i] = d;
            mx = mx.max(d);
        }
        let mut z = 0f64;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            z += *s;
        }
        for (i, &t) in walk.iter().enumerate() {
            let p = sc[i] / z;
            let vt = &st.v[l][(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
            for j in 0..hd {
                out[hh * hd + j] += p * vt[j];
            }
        }
    }

    if cap {
        super::qsa_field::observe_attn(l, st.pos, &q_pre, &q, &k_pre, &kk, &vv, &gate, &out, sel);
    }
    // the gate multiplies the attention output BEFORE o_proj
    if c.attn_gate && !probe_off("HYBRID_NOATTNGATE") {
        for i in 0..nh * hd {
            out[i] *= 1.0 / (1.0 + (-gate[i]).exp());
        }
    }
    // `HYBRID_DUMP_ATTN=<layer>` dumps the PRE-o-projection readout, which is what the device's
    // `att` buffer holds — comparing against the post-projection residual delta compares two
    // different quantities and reads as a fault that is not there.
    if std::env::var("HYBRID_DUMP_ATTN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        == Some(l)
    {
        let p4 = |n: &str, v: &[f64]| {
            eprintln!("  CPU L{l} {n}[0..4] {:?}", v[..4.min(v.len())].to_vec());
        };
        p4("att ", &out);
        p4("gate", &gate);
        p4("q   ", &q);
        p4("k   ", &kk);
        p4("v   ", &vv);
    }
    cpu_matvec(&lw.o, &out)
}

/// **One decode step of a Qwen3.5/3.8 hybrid model.** Token in, f64 logits out, state advanced.
pub fn cpu_step_qwen35(m: &Model, st: &mut HybridState, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let dnc = c.dn.expect("hybrid forward on a non-hybrid model");

    let mut x: Vec<f64> = (0..c.hidden)
        .map(|i| m.embed.cpu[tok * c.hidden + i] as f64)
        .collect();

    let trace = std::env::var_os("HYBRID_TRACE").is_some();
    // **`HYBRID_LAYERS=n` runs the first `n` blocks and heads the result.** Wrong output by
    // construction, and that is the point: paired with `DEC_LAYERS=n` on the device it turns "the
    // logits disagree" into "they first disagree at block n", which is a layer index instead of a
    // search. The alternative is re-reading three kernels and a chain looking for a fault that
    // could be in any of them.
    let nl = std::env::var("HYBRID_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(m.layers.len())
        .min(m.layers.len());
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    for (l, lw) in m.layers.iter().enumerate().take(nl) {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let d = match &lw.dn {
            Some(w) => deltanet_step(&dnc, w, &h, &mut st.dn[l]),
            None => attn_step(c, lw, &h, st, l, None),
        };
        for i in 0..c.hidden {
            x[i] += d[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let f = cpu_ffn(c, lw, l, &h2);
        for i in 0..c.hidden {
            x[i] += f[i];
        }
        if trace {
            eprintln!(
                "  L{l:>2} {} |h|{:.4} |attn/dn|{:.4} |ffn|{:.4} -> |x|{:.4}",
                if lw.dn.is_some() { "dn  " } else { "attn" },
                rms(&h),
                rms(&d),
                rms(&f),
                rms(&x)
            );
        }
    }
    st.pos += 1;

    let hn = cpu_rms(&x, &m.final_norm, c.eps);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
}

// ── THE CHUNKED PREFILL (`SERVEFOLD_CHUNKED_PREFILL`) ───────────────────────────────────────────

/// Positions per chunked hybrid prefill chunk (`SERVEFOLD_CHUNKED_PREFILL=<1..=64>`, unset or `0`
/// = the sequential prefill). Upper bound is apeiron's `CHUNK_MAX` — the composed kernel refuses
/// anything longer, so a larger value must be a refusal, not a silent narrow. Read once.
pub(crate) fn chunked_prefill_chunk() -> usize {
    let v = CHUNKED_PREFILL.load(std::sync::atomic::Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let e = match std::env::var("SERVEFOLD_CHUNKED_PREFILL") {
        Err(_) => 0,
        Ok(s) => match s.trim().parse::<usize>() {
            Ok(n) => n,
            Err(_) => panic!(
                "SERVEFOLD_CHUNKED_PREFILL={s:?} is not a number — refusing rather than silently \
                 running the sequential prefill"
            ),
        },
    };
    assert!(
        e <= CHUNK_MAX,
        "SERVEFOLD_CHUNKED_PREFILL={e} is above CHUNK_MAX ({}) — the kernel composes at most that \
         many steps per call",
        CHUNK_MAX
    );
    CHUNKED_PREFILL.store(e, std::sync::atomic::Ordering::Relaxed);
    e
}

static CHUNKED_PREFILL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Set the chunked hybrid prefill chunk at runtime (`0` = the sequential prefill). Mirrors
/// [`crate::serve::set_prefill_batch`]: the equivalence gate needs both settings inside ONE
/// process, and a `OnceLock` env read would freeze whichever the first test touched.
pub fn set_chunked_prefill(n: usize) {
    assert!(
        n <= CHUNK_MAX,
        "chunk {n} is above CHUNK_MAX ({})",
        CHUNK_MAX
    );
    CHUNKED_PREFILL.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// **The chunked hybrid prefill** — [`cpu_prefill_qwen35_chunked_with`] at the dial's width.
/// Unset dial (`0`) returns the empty schedule; callers must fall back to the sequential loop.
pub(crate) fn cpu_prefill_qwen35_chunked(
    m: &Model,
    st: &mut HybridState,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let chunk = chunked_prefill_chunk();
    if chunk == 0 {
        return Vec::new();
    }
    cpu_prefill_qwen35_chunked_with(m, st, toks, chunk)
}

/// **A prompt of tokens through the hybrid stack in chunks of at most `chunk`.** The f64 LOGITS
/// per position (the head ran inside the forward, like [`cpu_step_qwen35`]).
///
/// Per chunk of at most `chunk` tokens: the attention layers run token by token exactly as the
/// sequential step does (same rope position, same growing KV); the delta-net layers run conv and
/// their four projections per token, then ONE [`deltanet_chunk`] call per layer — the composed
/// kernel carrying the whole chunk per head. `st.pos` and every conv history are left exactly as
/// the same tokens through `cpu_step_qwen35` would leave them; the recurrent carry is the
/// composed exit state on the f32 grid.
pub(crate) fn cpu_prefill_qwen35_chunked_with(
    m: &Model,
    st: &mut HybridState,
    toks: &[usize],
    chunk: usize,
) -> Vec<Vec<f64>> {
    assert!(
        (1..=CHUNK_MAX).contains(&chunk),
        "chunk {chunk} outside 1..=CHUNK_MAX ({})",
        CHUNK_MAX
    );
    let mut out = Vec::with_capacity(toks.len());
    for sub in toks.chunks(chunk) {
        out.extend(hybrid_chunk_forward(m, st, sub));
    }
    out
}

/// One chunk of at most `CHUNK_MAX` tokens through the hybrid stack. `st.pos` on entry is the
/// first position of the chunk; on exit it is advanced by the chunk length.
fn hybrid_chunk_forward(m: &Model, st: &mut HybridState, toks: &[usize]) -> Vec<Vec<f64>> {
    let c = &m.cfg;
    let dnc = c.dn.expect("hybrid forward on a non-hybrid model");
    let n = toks.len();
    let base_pos = st.pos;

    let mut x: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| {
            (0..c.hidden)
                .map(|i| m.embed.cpu[t * c.hidden + i] as f64)
                .collect()
        })
        .collect();

    for (l, lw) in m.layers.iter().enumerate() {
        match &lw.dn {
            Some(w) => {
                // norms + four projections per token, then one composed kernel call per head
                let hs: Vec<Vec<f64>> = x.iter().map(|xi| cpu_rms(xi, &lw.ln1, c.eps)).collect();
                let qkv: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.qkv, h)).collect();
                let z: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.z, h)).collect();
                let beta_raw: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.beta, h)).collect();
                let alpha: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.alpha, h)).collect();
                let oo = deltanet_chunk(&dnc, w, &qkv, &z, &beta_raw, &alpha, &mut st.dn[l]);
                for (xt, ot) in x.iter_mut().zip(&oo) {
                    let d = cpu_matvec(&w.out, ot);
                    for (xi, di) in xt.iter_mut().zip(&d) {
                        *xi += *di;
                    }
                    let h2 = cpu_rms(xt, &lw.ln2, c.eps);
                    let f = cpu_ffn(c, lw, l, &h2);
                    for (xi, fi) in xt.iter_mut().zip(&f) {
                        *xi += *fi;
                    }
                }
            }
            None => {
                // attention, token by token: `attn_step` reads `st.pos` for rope and extends the
                // KV at that position, so the chunk walks positions base..base+n in order —
                // exactly what the sequential loop does.
                for (t, xt) in x.iter_mut().enumerate() {
                    st.pos = base_pos + t;
                    let h = cpu_rms(xt, &lw.ln1, c.eps);
                    let d = attn_step(c, lw, &h, st, l, None);
                    for (xi, di) in xt.iter_mut().zip(&d) {
                        *xi += *di;
                    }
                    let h2 = cpu_rms(xt, &lw.ln2, c.eps);
                    let f = cpu_ffn(c, lw, l, &h2);
                    for (xi, fi) in xt.iter_mut().zip(&f) {
                        *xi += *fi;
                    }
                }
            }
        }
    }
    st.pos = base_pos + n;

    toks.iter()
        .enumerate()
        .map(|(t, _)| {
            let hn = cpu_rms(&x[t], &m.final_norm, c.eps);
            cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
        })
        .collect()
}

// ── THE COLD TIER ON THE ATTENTION QUARTER ──────────────────────────────────────────────────────

/// **The hybrid state with its KV in a cold tier** — the 1M-context form of [`HybridState`].
///
/// This architecture is the favourable case for a tier and the reason `qwen38-27b-target.md` picked
/// it: the recurrent three quarters are already flat (151 MB at Qwen3.8-27B, **constant in
/// context**), so only **16 of 64 blocks** hold anything that grows, and those 16 are ordinary
/// causal attention that [`ColdDecode`] already serves exactly.
///
/// The `ColdDecode` is sized for the ATTENTION layers alone, not for all 64. That is the whole
/// saving and it is why `attn_ix` exists: the ball index is
/// `[(l·nkv + kvh)·maxblk + b]`-shaped, so indexing it by the MODEL's layer number would allocate —
/// and leave unread — four times the index it needs. `attn_ix` maps model layer → cold layer, and
/// `usize::MAX` marks the recurrent ones so a mis-wired lookup traps instead of aliasing layer 0.
pub struct HybridCold {
    /// one per MODEL layer; only the delta-net layers use theirs
    pub dn: Vec<DeltaNetState>,
    /// the int8 KV + ball index, sized for the attention layers ONLY
    pub cold: ColdDecode,
    /// model layer → cold layer, `usize::MAX` for a recurrent layer
    attn_ix: Vec<usize>,
    /// the config the cold structures were SIZED with (`layers` = attention layers)
    cfg_attn: Config,
    pub pos: usize,
}

impl HybridCold {
    pub fn new(m: &Model, block: usize, keep_blocks: usize) -> HybridCold {
        let c = &m.cfg;
        let dnc = c.dn.expect("hybrid cold state on a non-hybrid config");
        // Which layers attend is read off the LOADED WEIGHTS (`lw.dn.is_some()`), not recomputed
        // from `full_attn_interval` — the loader already decided it per layer, and a second opinion
        // on that is a second thing to keep in sync.
        let mut attn_ix = vec![usize::MAX; c.layers];
        let mut n = 0usize;
        for (l, lw) in m.layers.iter().enumerate() {
            if lw.dn.is_none() {
                attn_ix[l] = n;
                n += 1;
            }
        }
        assert!(n > 0, "hybrid model with no full-attention layer");
        let cfg_attn = Config {
            layers: n,
            dn: None,
            ..c.clone()
        };
        HybridCold {
            dn: (0..c.layers).map(|_| DeltaNetState::new(&dnc)).collect(),
            cold: ColdDecode::new(&cfg_attn, block, keep_blocks),
            attn_ix,
            cfg_attn,
            pos: 0,
        }
    }

    /// Bytes the ball index costs — the hot footprint that is NOT the KV.
    pub fn index_bytes(&self) -> usize {
        self.cold.index_bytes()
    }
    /// How many of the model's layers hold a KV at all.
    pub fn attn_layers(&self) -> usize {
        self.cfg_attn.layers
    }
}

/// One gated full-attention layer, reading through the cold tier. The residual delta, as
/// [`attn_step`] returns — everything before the attention read is identical, because the output
/// gate, the partial rope and the per-head QK-norm are properties of the PROJECTION, not of how the
/// keys are stored.
fn attn_step_cold(
    c: &Config,
    lw: &LayerW,
    h: &[f64],
    cd: &mut ColdDecode,
    cfg_attn: &Config,
    li: usize,
    pos: usize,
) -> Vec<f64> {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let qkv = cpu_matvec(&lw.qkv, h);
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
        rope_partial(&mut q[hh * hd..(hh + 1) * hd], c.rope_dims, c.theta, pos);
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

    // AMORTIZED SEAL then the shared head grid — the same two-phase borrow the dense cold path
    // uses: the seal is the only writer of the ball index, so past it `cd` is read-only and every
    // head gathers at once.
    let mut att = vec![0f64; nh * hd];
    let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
    let (stx, mut ixr) = cd.split();
    cold_seal_range(cfg_attn, stx, &mut ixr, li, pos, 1);
    let (stx, ixr) = (&*stx, &ixr);
    let qr = &q;
    apeiron::map::hashtrinity::par::Pool::global().dispatch(nh, |hh| {
        // SAFETY: head hh owns att[hh*hd..(hh+1)*hd] — disjoint across tasks.
        let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * hd), hd) };
        cold_attn_head_into(
            cfg_attn,
            stx,
            ixr,
            li,
            hh,
            pos,
            &qr[hh * hd..hh * hd + hd],
            None,
            att_h,
        );
    });

    if c.attn_gate {
        for i in 0..nh * hd {
            att[i] *= 1.0 / (1.0 + (-gate[i]).exp());
        }
    }
    cpu_matvec(&lw.o, &att)
}

/// **One decode step of a hybrid model with its KV in the cold tier.** Token in, f64 logits out.
///
/// Identical to [`cpu_step_qwen35`] except that the attention quarter reads through
/// [`cold_attn_head_into`] instead of a growing in-memory KV. The softmax over the gathered
/// survivors is EXACT — the tier changes which keys are SCORED, never how the kept ones combine —
/// so this is not an approximation of the reference forward at the attention layers, it is the
/// same read over a bounded selection.
///
/// That exactness is `SparseSelection.ball_gather_complete`, and it is a claim about the KEPT SET,
/// not about the answer: with sound balls (`SparseSelection.dot_ball_bound`, whose hypothesis
/// `cold_seal_range` establishes) the gather provably contains every key above the cut. Where the
/// budget puts the cut is a separate question with a separate, measured answer —
/// `attnOut_budget_gap` bounds the DROPPED MASS, not the argmax, so a budget below the block count
/// trades accuracy on purpose. `qwen35_cold_gate` measures the two apart and asserts only the
/// covering case.
pub fn cpu_step_qwen35_cold(m: &Model, st: &mut HybridCold, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let dnc = c.dn.expect("hybrid cold forward on a non-hybrid model");
    let pos = st.pos;

    let mut x: Vec<f64> = (0..c.hidden)
        .map(|i| m.embed.cpu[tok * c.hidden + i] as f64)
        .collect();

    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let d = match &lw.dn {
            Some(w) => deltanet_step(&dnc, w, &h, &mut st.dn[l]),
            None => {
                let li = st.attn_ix[l];
                debug_assert_ne!(li, usize::MAX, "layer {l} attends but has no cold slot");
                attn_step_cold(c, lw, &h, &mut st.cold, &st.cfg_attn, li, pos)
            }
        };
        for i in 0..c.hidden {
            x[i] += d[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let f = cpu_ffn(c, lw, l, &h2);
        for i in 0..c.hidden {
            x[i] += f[i];
        }
    }
    st.pos += 1;

    let hn = cpu_rms(&x, &m.final_norm, c.eps);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn)
}

/// **The chunked hybrid prefill over the cold tier** — [`cpu_prefill_qwen35_cold_chunked_with`] at
/// the dial's width. Unset dial (`0`) returns the empty schedule; callers fall back to the
/// sequential loop.
pub(crate) fn cpu_prefill_qwen35_cold_chunked(
    m: &Model,
    st: &mut HybridCold,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let chunk = chunked_prefill_chunk();
    if chunk == 0 {
        return Vec::new();
    }
    cpu_prefill_qwen35_cold_chunked_with(m, st, toks, chunk)
}

/// [`cpu_prefill_qwen35_chunked_with`] for the cold tier: identical delta-net schedule, and the
/// attention quarter goes through [`attn_step_cold`] at the same positions the sequential cold
/// step would write, so the tier sees exactly the KV N sequential steps would have left.
pub(crate) fn cpu_prefill_qwen35_cold_chunked_with(
    m: &Model,
    st: &mut HybridCold,
    toks: &[usize],
    chunk: usize,
) -> Vec<Vec<f64>> {
    assert!(
        (1..=CHUNK_MAX).contains(&chunk),
        "chunk {chunk} outside 1..=CHUNK_MAX ({})",
        CHUNK_MAX
    );
    let c = &m.cfg;
    let dnc = c.dn.expect("hybrid cold forward on a non-hybrid model");

    let mut out = Vec::with_capacity(toks.len());
    for sub in toks.chunks(chunk) {
        let n = sub.len();
        let base_pos = st.pos;

        let mut x: Vec<Vec<f64>> = sub
            .iter()
            .map(|&t| {
                (0..c.hidden)
                    .map(|i| m.embed.cpu[t * c.hidden + i] as f64)
                    .collect()
            })
            .collect();

        for (l, lw) in m.layers.iter().enumerate() {
            match &lw.dn {
                Some(w) => {
                    let hs: Vec<Vec<f64>> =
                        x.iter().map(|xi| cpu_rms(xi, &lw.ln1, c.eps)).collect();
                    let qkv: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.qkv, h)).collect();
                    let z: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.z, h)).collect();
                    let beta_raw: Vec<Vec<f64>> =
                        hs.iter().map(|h| cpu_matvec(&w.beta, h)).collect();
                    let alpha: Vec<Vec<f64>> = hs.iter().map(|h| cpu_matvec(&w.alpha, h)).collect();
                    let oo = deltanet_chunk(&dnc, w, &qkv, &z, &beta_raw, &alpha, &mut st.dn[l]);
                    for (xt, ot) in x.iter_mut().zip(&oo) {
                        let d = cpu_matvec(&w.out, ot);
                        for (xi, di) in xt.iter_mut().zip(&d) {
                            *xi += *di;
                        }
                        let h2 = cpu_rms(xt, &lw.ln2, c.eps);
                        let f = cpu_ffn(c, lw, l, &h2);
                        for (xi, fi) in xt.iter_mut().zip(&f) {
                            *xi += *fi;
                        }
                    }
                }
                None => {
                    let li = st.attn_ix[l];
                    debug_assert_ne!(li, usize::MAX, "layer {l} attends but has no cold slot");
                    for (t, xt) in x.iter_mut().enumerate() {
                        let h = cpu_rms(xt, &lw.ln1, c.eps);
                        let d =
                            attn_step_cold(c, lw, &h, &mut st.cold, &st.cfg_attn, li, base_pos + t);
                        for (xi, di) in xt.iter_mut().zip(&d) {
                            *xi += *di;
                        }
                        let h2 = cpu_rms(xt, &lw.ln2, c.eps);
                        let f = cpu_ffn(c, lw, l, &h2);
                        for (xi, fi) in xt.iter_mut().zip(&f) {
                            *xi += *fi;
                        }
                    }
                }
            }
        }
        st.pos = base_pos + n;
        for xt in &x {
            let hn = cpu_rms(xt, &m.final_norm, c.eps);
            out.push(cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &hn));
        }
    }
    out
}

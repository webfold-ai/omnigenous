//! The O(1)-carry SPINE variant — a fixed retained set per (layer, kv-head) instead of a growing KV.

use super::*;

// ── the O(1)-carry spine variant (the "transformer projected onto the fixed carry") ─────────────
// The full-KV `CpuState` above stores O(context) keys/values. This variant carries a FIXED-size
// retained set per (layer, kv-head) — `state_spine`'s bounded carry `α`, one `op` per token
// (`song/Song/Foundation.lean:state_spine_step`, O(1) state). The retained set is sink + recent
// window + heavy-hitters (top by accumulated attention mass — query-independent, so evictable
// before future queries arrive). Softmax stays exact over the retained set: `LocalSupportRidge`
// makes that lossless when far coupling is inert, `SparseAttentionBudget` bounds the heavy count.

/// One retained key/value with its accumulated attention mass (heavy-hitter) and ingest surprisal
/// (novelty — the gate that keeps a needle, `bounded_niah` bff15ac: mass evicts it, novelty retains it).
pub struct Retained {
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub mass: f64,
    pub nov: f64,
    pub pos: usize,
}

/// The bounded carry: `budgets[l*nkv+kvh]` retained slots per (layer, kv-head), always keeping the
/// first `n_sink` tokens and the most-recent `window`. A single global budget (`new`) or the DERIVED
/// per-head budget `⌈PR⌉ + sink + window` from `pr_budgets` (`per_head`) — the latter holds §10-exact
/// at far less total state because most heads are peaked (PR ≪ the diffuse max).
pub struct SpineState {
    pub ret: Vec<Vec<Vec<Retained>>>, // [layer][kv-head][slot]
    pub budgets: Vec<usize>,          // [layer*nkv]
    pub n_sink: usize,
    pub window: usize,
}

impl SpineState {
    pub fn new(c: &Config, budget: usize, n_sink: usize, window: usize) -> SpineState {
        SpineState {
            ret: (0..c.layers)
                .map(|_| (0..c.nkv).map(|_| Vec::new()).collect())
                .collect(),
            budgets: vec![budget.max(n_sink + window); c.layers * c.nkv],
            n_sink,
            window,
        }
    }
    /// Per-(layer,kv-head) budgets from the derived `⌈PR⌉` content (`pr_budgets`) plus the protected
    /// sink+window — the geometry-read budget, no dial.
    pub fn per_head(c: &Config, content: &[usize], n_sink: usize, window: usize) -> SpineState {
        SpineState {
            ret: (0..c.layers)
                .map(|_| (0..c.nkv).map(|_| Vec::new()).collect())
                .collect(),
            budgets: content.iter().map(|&pr| pr + n_sink + window).collect(),
            n_sink,
            window,
        }
    }
    /// The largest retained set across all (layer, head) — the flat state size to report.
    pub fn max_retained(&self) -> usize {
        self.ret
            .iter()
            .flatten()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
    }
    /// Total retained slots summed over all (layer, kv-head) — the O(budget) storage.
    pub fn total_slots(&self) -> usize {
        self.budgets.iter().sum()
    }
}

/// One teacher-forced CPU step on the bounded carry: token in, logits out (f64), the retained set
/// updated (append the new K/V, evict the lowest-mass non-protected entry past `budget`). Byte-for
/// -byte identical to `cpu_step` except the attention memory. When `budget ≥ ctx`, no eviction ever
/// fires and the output is bit-identical to `cpu_step` (the full-KV limit).
pub fn cpu_step_spine(m: &Model, st: &mut SpineState, pos: usize, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
    let group = c.nh / c.nkv;
    let scale = 1.0 / (c.hd as f64).sqrt();
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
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
        // append the new K/V for this token to each kv-head's carry (causal: the token attends to
        // itself), then attend over the (bounded) retained set.
        for kvh in 0..c.nkv {
            let k: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kvh * c.hd + i]).collect();
            let v: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + kvh * c.hd + i]).collect();
            st.ret[l][kvh].push(Retained {
                k,
                v,
                mass: 0.0,
                nov: 0.0,
                pos,
            });
        }
        let mut att = vec![0f64; qn];
        for hh in 0..c.nh {
            let kvh = hh / group;
            let len = st.ret[l][kvh].len();
            let mut sc = vec![0f64; len];
            let mut mx = f64::NEG_INFINITY;
            for (s, scs) in sc.iter_mut().enumerate() {
                let dot: f64 = (0..c.hd)
                    .map(|i| qkv[hh * c.hd + i] * st.ret[l][kvh][s].k[i])
                    .sum();
                *scs = dot * scale;
                mx = mx.max(*scs);
            }
            let tot: f64 = sc.iter().map(|z| (z - mx).exp()).sum();
            for i in 0..c.hd {
                att[hh * c.hd + i] = (0..len)
                    .map(|s| (sc[s] - mx).exp() / tot * st.ret[l][kvh][s].v[i])
                    .sum();
            }
            for (s, slot) in st.ret[l][kvh].iter_mut().enumerate() {
                slot.mass += (sc[s] - mx).exp() / tot; // heavy-hitter accumulation
            }
        }
        // evict per kv-head: drop lowest-mass entries that are neither sink nor in the window.
        for kvh in 0..c.nkv {
            let (n_sink, window, budget) = (st.n_sink, st.window, st.budgets[l * c.nkv + kvh]);
            let slots = &mut st.ret[l][kvh];
            while slots.len() > budget {
                let worst = slots
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.pos >= n_sink && r.pos + window <= pos)
                    .min_by(|(_, a), (_, b)| a.mass.total_cmp(&b.mass))
                    .map(|(i, _)| i);
                match worst {
                    Some(i) => {
                        slots.remove(i);
                    }
                    None => break, // everything is protected (sink+window) — the floor
                }
            }
        }
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let gu = cpu_matvec(&lw.gateup, &h2);
        let a: Vec<f64> = (0..c.dff)
            .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[c.dff + i])
            .collect();
        let d = cpu_matvec(&lw.down, &a);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    let xf = cpu_rms(&x, &m.final_norm, c.eps);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

/// **THE BATCHED SPINE PREFILL — the four projections over the whole window in one weight pass, the
/// attention still one token at a time.** Returns the post-final-norm hidden per position (the lm
/// head is left to the caller, so a prefill that only needs the boundary logits applies it once).
///
/// `STATE.md` OPEN #3 records this path as *"`Spine` (k) still prefills one token at a time"* and
/// gives the reason: *"its eviction depends on the previous step"*. **That reason binds the
/// ATTENTION READ and nothing else.** Position `i`'s attention must see the retained set left by
/// `i−1`'s eviction — so the append/attend/mass/evict block below stays strictly sequential over
/// positions, verbatim from [`cpu_step_spine`]. The four PROJECTIONS have no such dependency: `qkv`
/// reads `rmsnorm(x_i, ln1)`, and every `x_i` at layer `l` is finished before any position attends at
/// layer `l`, exactly as in [`cpu_prefill_batched`]. So the batchable half is batched and the
/// serialized half is named, instead of the whole layer paying for the dependency of one stage.
///
/// The count that makes it worth doing: [`cpu_step_spine`] issues **5 `cpu_matvec` per (layer,
/// token)** — qkv, o, gateup, down, and the lm head — so a 640-token window over 24 layers streams
/// the chart 640 times per projection. Here each projection streams it once per window.
///
/// **Bit-exact against `n` sequential [`cpu_step_spine`] calls**, and the argument is the batched
/// dense prefill's: [`cpu_matmat_f32_into`] is a loop reorder around the identical per-row kernels
/// (each output is the dot `cpu_matvec_f32` would have produced on that activation), `cpu_matvec` is
/// that f32 widened, and norms / RoPE / SwiGLU / the attention reduction / the eviction are the same
/// code in the same order. `model::tests::spine_prefill_is_the_sequential_spine` asserts it on
/// `to_bits()` over the hidden states AND over the surviving carry, because a batching bug that
/// evicted in the wrong order would leave the hiddens plausible and the carry wrong.
pub fn cpu_prefill_spine(
    m: &Model,
    st: &mut SpineState,
    pos0: usize,
    toks: &[usize],
) -> Vec<Vec<f64>> {
    let c = &m.cfg;
    let n = toks.len();
    if n == 0 {
        return Vec::new();
    }
    let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
    let group = c.nh / c.nkv;
    let scale = 1.0 / (c.hd as f64).sqrt();
    let mut x: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| {
            (0..c.hidden)
                .map(|k| m.embed.cpu[t * c.hidden + k] as f64)
                .collect()
        })
        .collect();
    let mut proj32 = vec![0f32; n * m.layers[0].qkv.m.max(2 * c.dff)];
    for (l, lw) in m.layers.iter().enumerate() {
        // ── pre-norm + QKV over the batch ──
        let hs: Vec<Vec<f64>> = (0..n).map(|i| cpu_rms(&x[i], &lw.ln1, c.eps)).collect();
        let hrefs: Vec<&[f64]> = hs.iter().map(|v| v.as_slice()).collect();
        let qkvm = lw.qkv.m;
        cpu_matmat_f32_into(&lw.qkv, &hrefs, &mut proj32[..n * qkvm]);
        let qkvs: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut qkv: Vec<f64> = proj32[i * qkvm..(i + 1) * qkvm]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                if let Some(b) = &lw.qkv_bias {
                    for (v, &bb) in qkv.iter_mut().zip(b) {
                        *v += bb as f64;
                    }
                }
                if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
                    cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
                }
                cpu_rope(&mut qkv[0..qn], c.nh, c.hd, c.theta, pos0 + i);
                cpu_rope(&mut qkv[qn..qn + kn], c.nkv, c.hd, c.theta, pos0 + i);
                qkv
            })
            .collect();
        // ── THE SEQUENTIAL SECTION, and the only one: append → attend → mass → evict, per position,
        //    in position order, because `i`'s read is over the set `i−1`'s eviction left behind ──
        let mut att_all = vec![vec![0f64; qn]; n];
        for i in 0..n {
            let (pos, qkv) = (pos0 + i, &qkvs[i]);
            for kvh in 0..c.nkv {
                let k: Vec<f64> = (0..c.hd).map(|j| qkv[qn + kvh * c.hd + j]).collect();
                let v: Vec<f64> = (0..c.hd).map(|j| qkv[qn + kn + kvh * c.hd + j]).collect();
                st.ret[l][kvh].push(Retained {
                    k,
                    v,
                    mass: 0.0,
                    nov: 0.0,
                    pos,
                });
            }
            let att = &mut att_all[i];
            for hh in 0..c.nh {
                let kvh = hh / group;
                let len = st.ret[l][kvh].len();
                let mut sc = vec![0f64; len];
                let mut mx = f64::NEG_INFINITY;
                for (s, scs) in sc.iter_mut().enumerate() {
                    let dot: f64 = (0..c.hd)
                        .map(|j| qkv[hh * c.hd + j] * st.ret[l][kvh][s].k[j])
                        .sum();
                    *scs = dot * scale;
                    mx = mx.max(*scs);
                }
                let tot: f64 = sc.iter().map(|z| (z - mx).exp()).sum();
                for j in 0..c.hd {
                    att[hh * c.hd + j] = (0..len)
                        .map(|s| (sc[s] - mx).exp() / tot * st.ret[l][kvh][s].v[j])
                        .sum();
                }
                for (s, slot) in st.ret[l][kvh].iter_mut().enumerate() {
                    slot.mass += (sc[s] - mx).exp() / tot;
                }
            }
            for kvh in 0..c.nkv {
                let (n_sink, window, budget) = (st.n_sink, st.window, st.budgets[l * c.nkv + kvh]);
                let slots = &mut st.ret[l][kvh];
                while slots.len() > budget {
                    let worst = slots
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| r.pos >= n_sink && r.pos + window <= pos)
                        .min_by(|(_, a), (_, b)| a.mass.total_cmp(&b.mass))
                        .map(|(i2, _)| i2);
                    match worst {
                        Some(i2) => {
                            slots.remove(i2);
                        }
                        None => break,
                    }
                }
            }
        }
        // ── o + residual + SwiGLU MLP, each projection over the whole batch ──
        let arefs: Vec<&[f64]> = att_all.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.o, &arefs, &mut proj32[..n * c.hidden]);
        let h2s: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                for (j, &o) in proj32[i * c.hidden..(i + 1) * c.hidden].iter().enumerate() {
                    x[i][j] += o as f64;
                }
                cpu_rms(&x[i], &lw.ln2, c.eps)
            })
            .collect();
        let h2refs: Vec<&[f64]> = h2s.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.gateup, &h2refs, &mut proj32[..n * 2 * c.dff]);
        let acts: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let gu = &proj32[i * 2 * c.dff..(i + 1) * 2 * c.dff];
                (0..c.dff)
                    .map(|j| {
                        let g = gu[j] as f64;
                        g / (1.0 + (-g).exp()) * gu[c.dff + j] as f64
                    })
                    .collect()
            })
            .collect();
        let drefs: Vec<&[f64]> = acts.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32_into(&lw.down, &drefs, &mut proj32[..n * c.hidden]);
        for i in 0..n {
            for (j, &d) in proj32[i * c.hidden..(i + 1) * c.hidden].iter().enumerate() {
                x[i][j] += d as f64;
            }
        }
    }
    (0..n)
        .map(|i| cpu_rms(&x[i], &m.final_norm, c.eps))
        .collect()
}

/// The FUSE: per-head `⌈PR⌉` budget (`SpineState::per_head`, derived from `pr_budgets`) but eviction
/// drops the LOWEST-NOVELTY key, not the lowest mass — so the surprising heavy support is retained at
/// the derived size, and a needle (high ingest surprisal `nov_now`) survives for any later query where
/// mass-eviction would drop it (`bounded_niah` bff15ac). `nov_now` = this token's surprisal (the driver
/// reads it from the previous step's logits); a high `nov_now` retro-rescues its `span`-token phrase.
pub fn cpu_step_spine_nov(
    m: &Model,
    st: &mut SpineState,
    pos: usize,
    tok: usize,
    nov_now: f64,
) -> Vec<f64> {
    let c = &m.cfg;
    let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
    let group = c.nh / c.nkv;
    let scale = 1.0 / (c.hd as f64).sqrt();
    let span = 4usize; // the phrase-span a novel token rescues (glue tokens, `bounded_niah`)
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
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
        for kvh in 0..c.nkv {
            let k: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kvh * c.hd + i]).collect();
            let v: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + kvh * c.hd + i]).collect();
            st.ret[l][kvh].push(Retained {
                k,
                v,
                mass: 0.0,
                nov: nov_now,
                pos,
            });
            let slots = &mut st.ret[l][kvh];
            let n = slots.len();
            for slot in &mut slots[n.saturating_sub(span + 1)..n] {
                slot.nov = slot.nov.max(nov_now); // novelty rescues its phrase
            }
        }
        let mut att = vec![0f64; qn];
        for hh in 0..c.nh {
            let kvh = hh / group;
            let len = st.ret[l][kvh].len();
            let mut sc = vec![0f64; len];
            let mut mx = f64::NEG_INFINITY;
            for (s, scs) in sc.iter_mut().enumerate() {
                let dot: f64 = (0..c.hd)
                    .map(|i| qkv[hh * c.hd + i] * st.ret[l][kvh][s].k[i])
                    .sum();
                *scs = dot * scale;
                mx = mx.max(*scs);
            }
            let tot: f64 = sc.iter().map(|z| (z - mx).exp()).sum();
            for i in 0..c.hd {
                att[hh * c.hd + i] = (0..len)
                    .map(|s| (sc[s] - mx).exp() / tot * st.ret[l][kvh][s].v[i])
                    .sum();
            }
        }
        for kvh in 0..c.nkv {
            let (n_sink, window, budget) = (st.n_sink, st.window, st.budgets[l * c.nkv + kvh]);
            let slots = &mut st.ret[l][kvh];
            while slots.len() > budget {
                let worst = slots
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.pos >= n_sink && r.pos + window <= pos)
                    .min_by(|(_, a), (_, b)| a.nov.total_cmp(&b.nov)) // drop the LEAST novel
                    .map(|(i, _)| i);
                match worst {
                    Some(i) => {
                        slots.remove(i);
                    }
                    None => break,
                }
            }
        }
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let gu = cpu_matvec(&lw.gateup, &h2);
        let a: Vec<f64> = (0..c.dff)
            .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[c.dff + i])
            .collect();
        let d = cpu_matvec(&lw.down, &a);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    let xf = cpu_rms(&x, &m.final_norm, c.eps);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

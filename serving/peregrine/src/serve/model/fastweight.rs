//! The weight-update form of the context for GLM+MLA: fold K,V into a fixed-size fast weight
//! through the positive feature map instead of caching them.

use super::*;

// ── the O(1)-carry spine variant (the "transformer projected onto the fixed carry") ─────────────
// The full-KV `CpuState` above stores O(context) keys/values. This variant carries a FIXED-size
// retained set per (layer, kv-head) — `state_spine`'s bounded carry `α`, one `op` per token
// (`song/Song/Foundation.lean:state_spine_step`, O(1) state). The retained set is sink + recent
// window + heavy-hitters (top by accumulated attention mass — query-independent, so evictable
// before future queries arrive). Softmax stays exact over the retained set: `LocalSupportRidge`
// makes that lossless when far coupling is inert, `SparseAttentionBudget` bounds the heavy count.

// ── the weight-update form: the context is folded INTO a fixed-size weight, not cached ──────────
// `Train.lean`: `XᵀX`/`XᵀY` accumulate additively into fixed d×d / d×e (`gram_stack`) — the
// forward updates a weight (the fast-weight / Gram state), reads from it, and never stores K,V.
// Removal is the exact group inverse (`streaming_exact_removal`) — checkpoint/revert/unlearn for
// free. It is the Table's accumulate merge (`Song/Table.lean:only_four_merges`), insert-with-(+),
// the same data structure literally. O(hd²) per head, independent of context length.

/// `φ(x) = elu(x)+1` — the positive feature map (the kernel that makes softmax a linear fold).
fn phi(x: f64) -> f64 {
    if x > 0.0 {
        x + 1.0
    } else {
        x.exp()
    }
}

/// Fast-weight state for GLM+MLA: folds the KV latent (lc) through the φ feature map into
/// a fixed-size matrix per KV head. Replaces the KV cache — O(kv_lora²) per head regardless of
/// context length. The rope component extends the feature map dimension.
pub struct FwMlaState {
    /// M[idx] = Σ_t φ(lc_t, rc_t) ⊗ lc_t — [(nkv) × (kv_lora+qk_rope) * kv_lora]
    pub m: Vec<Vec<f32>>,
    /// z[idx] = Σ_t φ(lc_t, rc_t) — [(nkv) × (kv_lora+qk_rope)]
    pub z: Vec<Vec<f32>>,
    pub kv_lora: usize,
    pub qk_rope: usize,
    pub nkv: usize,
}

impl FwMlaState {
    pub fn new(c: &Config) -> Self {
        let feat = c.kv_lora + c.qk_rope;
        FwMlaState {
            m: vec![vec![0f32; feat * c.kv_lora]; c.nkv],
            z: vec![vec![0f32; feat]; c.nkv],
            kv_lora: c.kv_lora,
            qk_rope: c.qk_rope,
            nkv: c.nkv,
        }
    }
}

/// One teacher-forced step on the GLM+MLA fast-weight carry. The fold is in the KV latent space
/// (`kv_lora` = 512): `M += φ(lc, rc)⊗lc`, `z += φ(lc, rc)` replaces the KV cache. The attention
/// read absorbs Q through kvb into the latent space, scores via M/z, and expands back through kvb
/// to get per-head V. No KV stored, O(kv_lora² + v_head·kv_lora) per head per token.
pub fn cpu_step_fw_glm(m: &Model, st: &mut FwMlaState, pos: usize, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let kv_lora = c.kv_lora;
    let qk_rope = c.qk_rope;
    let qk_nope = c.qk_nope();
    let qk_head = c.qk_head();
    let v_head = c.v_head;
    let nkv = c.nkv;
    let nh = c.nh;
    let group = nh / nkv;
    let feat = kv_lora + qk_rope;

    let mut x = if m.embed.cpu.is_empty() {
        chart_get_row(&m.embed, tok)
    } else {
        (0..c.hidden)
            .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
            .collect()
    };

    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let c_q = cpu_matvec(&lw.qa, &h);
        let q_all = cpu_matvec(&lw.qb, &c_q);
        let c_kv = cpu_matvec(&lw.kva, &h);
        let mut lc: Vec<f64> = c_kv[..kv_lora].to_vec();
        let mut rc: Vec<f64> = c_kv[kv_lora..].to_vec();
        let lc_rms =
            (lc.iter().map(|v| v * v).sum::<f64>() / lc.len() as f64 + c.eps as f64).sqrt();
        for (v, &g) in lc.iter_mut().zip(lw.kva_ln.iter()) {
            *v /= lc_rms;
            *v *= g as f64;
        }
        cpu_rope(&mut rc, 1, qk_rope, c.theta, pos);

        // Fold this token into the fast weight: feature = φ(lc, rc) concatenated
        let mut feat_vec = Vec::with_capacity(feat);
        for j in 0..kv_lora {
            feat_vec.push(phi(lc[j]));
        }
        for j in 0..qk_rope {
            feat_vec.push(phi(rc[j]));
        }
        let idx = l % nkv;
        let midx = &mut st.m[idx];
        let zidx = &mut st.z[idx];
        for j in 0..feat {
            let fj = feat_vec[j];
            let mrow = &mut midx[j * kv_lora..(j + 1) * kv_lora];
            for i in 0..kv_lora {
                mrow[i] += (fj * lc[i]) as f32;
            }
            zidx[j] += fj as f32;
        }

        // Read attention from the fast weight: absorb Q through kvb into latent space
        let mut att = vec![0f64; nh * v_head];
        let kvb_k = kv_lora;
        let _scale = 1.0 / (qk_head as f64).sqrt();
        for hh in 0..nh {
            let q_start = hh * qk_head;
            let q_nope = &q_all[q_start..q_start + qk_nope];
            let q_rope = &q_all[q_start + qk_nope..q_start + qk_head];
            let mut q_rope_owned = q_rope.to_vec();
            cpu_rope(&mut q_rope_owned, 1, qk_rope, c.theta, pos);
            let kvh = hh / group;
            let midx = &st.m[kvh];
            let zidx = &st.z[kvh];

            // Absorb Q_nope through kvb into the latent space: q_absorbed[j] = Σ_i q_nope[i] · kvb[hh][i][j]
            let mut q_absorbed = vec![0f64; kv_lora];
            let k_rows_start = hh * (qk_nope + v_head);
            for i in 0..qk_nope {
                let qi = q_nope[i];
                let row_base = (k_rows_start + i) * kvb_k;
                for j in 0..kv_lora {
                    q_absorbed[j] += qi * lw.kvb.cpu[row_base + j] as f64;
                }
            }

            // Feature-map the query: φ(q_absorbed, q_rope) concatenated
            let mut q_feat = Vec::with_capacity(feat);
            for j in 0..kv_lora {
                q_feat.push(phi(q_absorbed[j]));
            }
            for j in 0..qk_rope {
                q_feat.push(phi(q_rope_owned[j]));
            }

            // Read: att_latent[i] = Σ_j q_feat[j] · M[j][i] / max(Σ_j q_feat[j] · z[j], 1e-9)
            let mut den = 0f64;
            for j in 0..feat {
                den += q_feat[j] * zidx[j] as f64;
            }
            den = den.max(1e-9);
            let mut att_latent = vec![0f64; kv_lora];
            for i in 0..kv_lora {
                let mut s = 0f64;
                for j in 0..feat {
                    s += q_feat[j] * midx[j * kv_lora + i] as f64;
                }
                att_latent[i] = s / den;
            }

            // Expand to head value space: att[hh][v] = Σ_i att_latent[i] · kvb[hh][qk_nope+v][i]
            let v_start = hh * v_head;
            let kvb_v_offset = hh * (qk_nope + v_head) + qk_nope;
            for v in 0..v_head {
                let mut s = 0f64;
                let row_base = (kvb_v_offset + v) * kvb_k;
                for i in 0..kv_lora {
                    s += att_latent[i] * lw.kvb.cpu[row_base + i] as f64;
                }
                att[v_start + v] = s;
            }
        }

        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }

        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        // MoE or dense: use lw.dff for the gate/up/down dimensions
        let gate = cpu_matvec(&lw.gateup, &h2);
        let gu_len = lw.dff;
        let a: Vec<f64> = (0..gu_len)
            .map(|i| {
                let g = gate[i];
                g / (1.0 + (-g).exp()) * gate[gu_len + i]
            })
            .collect();
        let d = cpu_matvec(&lw.down, &a);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    let xf = cpu_rms(&x, &m.final_norm, c.eps);
    cpu_matvec(m.lm.as_ref().unwrap_or(&m.embed), &xf)
}

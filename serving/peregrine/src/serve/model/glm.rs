//! The absorbed MLA (GLM) forward and its LayerNorm. Reachable only when `Config::is_mla()`.

use super::*;

/// Absorbed MLA CPU step: token → hidden state.
pub fn cpu_hidden_glm(m: &Model, st: &mut CpuState, pos: usize, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let qk_nope = c.qk_nope();
    let kv_lora = c.kv_lora;
    let qk_rope = c.qk_rope;
    let v_head = c.v_head;
    let nH = c.nh;
    let kvb_k = kv_lora;

    let mut x: Vec<f64> = if m.embed.cpu.is_empty() {
        chart_get_row(&m.embed, tok)
    } else {
        (0..c.hidden)
            .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
            .collect()
    };

    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);

        // Q latent: compress then expand
        let c_q = cpu_matvec(&lw.qa, &h);
        let q_all = cpu_matvec(&lw.qb, &c_q);
        // q_all: [nH * qk_head] — split into per-head nope + rope, rope in place

        // KV latent: compress once
        let c_kv = cpu_matvec(&lw.kva, &h);
        let mut lc: Vec<f64> = c_kv[..kv_lora].to_vec();
        let mut rc: Vec<f64> = c_kv[kv_lora..].to_vec();

        // Norm Lc, rope Rc
        let lc_rms = {
            let ss: f64 = lc.iter().map(|v| v * v).sum();
            (ss / lc.len() as f64 + c.eps as f64).sqrt()
        };
        for (v, &g) in lc.iter_mut().zip(lw.kva_ln.iter()) {
            *v /= lc_rms;
            *v *= g as f64;
        }
        cpu_rope(&mut rc, 1, qk_rope, c.theta, pos);

        // Store latent + rope in cache
        let lc_slice = &mut st.lc_cache[l][pos * kv_lora..(pos + 1) * kv_lora];
        lc_slice.copy_from_slice(&lc);
        let rc_slice = &mut st.rc_cache[l][pos * qk_rope..(pos + 1) * qk_rope];
        rc_slice.copy_from_slice(&rc);

        // Absorbed attention: for each head
        let scale = 1.0 / (c.qk_head() as f64).sqrt();
        let mut att = vec![0f64; nH * v_head];
        let len = pos + 1;

        for hh in 0..nH {
            let q_start = hh * c.qk_head();
            let q_nope = &q_all[q_start..q_start + qk_nope];
            let q_rope = &q_all[q_start + qk_nope..q_start + c.qk_head()];
            // rope in place, but already applied to q_all above — wait, NO! We applied rope
            // above to a single q_rope slice that we just took from q_all
            let mut q_rope_owned = q_rope.to_vec();
            cpu_rope(&mut q_rope_owned, 1, qk_rope, c.theta, pos);

            // Absorb Q_nope through K_proj: qk_absorbed[j] = sum_i Q_nope[i] * Kproj[hh][i][j]
            let k_rows_start = hh * (qk_nope + v_head); // +0 for K
            let mut qk_absorbed = vec![0f64; kv_lora];
            for i in 0..qk_nope {
                let qi = q_nope[i];
                let row_base = (k_rows_start + i) * kvb_k;
                let kvb_data = if lw.kvb.cpu.is_empty() {
                    panic!("kvb must be in cpu mode for absorbed MLA");
                } else {
                    &lw.kvb.cpu
                };
                for j in 0..kv_lora {
                    qk_absorbed[j] += qi * kvb_data[row_base + j] as f64;
                }
            }

            // Score all cached positions
            let mut scores = vec![0f64; len];
            let mut mx = f64::NEG_INFINITY;
            for t in 0..len {
                let lc_t = &st.lc_cache[l][t * kv_lora..(t + 1) * kv_lora];
                let rc_t = &st.rc_cache[l][t * qk_rope..(t + 1) * qk_rope];
                let dot_lc: f64 = qk_absorbed.iter().zip(lc_t).map(|(a, b)| a * b).sum();
                let dot_rc: f64 = q_rope_owned.iter().zip(rc_t).map(|(a, b)| a * b).sum();
                scores[t] = (dot_lc + dot_rc) * scale;
                mx = mx.max(scores[t]);
            }

            // Softmax
            let tot: f64 = scores.iter().map(|z| (z - mx).exp()).sum();
            let soft: Vec<f64> = scores.iter().map(|z| (z - mx).exp() / tot).collect();

            // Weighted Lc average over positions
            let mut weighted_lc = vec![0f64; kv_lora];
            for t in 0..len {
                let w = soft[t];
                let lc_t = &st.lc_cache[l][t * kv_lora..(t + 1) * kv_lora];
                for j in 0..kv_lora {
                    weighted_lc[j] += w * lc_t[j];
                }
            }

            // Apply V_proj[hh] to weighted_lc -> context for this head
            let v_rows_start = k_rows_start + qk_nope;
            for i in 0..v_head {
                let row_base = (v_rows_start + i) * kvb_k;
                let kvb_data_ref = &lw.kvb.cpu;
                let mut ctx = 0.0;
                for j in 0..kv_lora {
                    ctx += kvb_data_ref[row_base + j] as f64 * weighted_lc[j];
                }
                att[hh * v_head + i] = ctx;
            }
        }

        // Output projection: att -> hidden space (standard o_proj)
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }

        // MoE or standard FFN (uses per-layer dff)
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let gu = cpu_matvec(&lw.gateup, &h2);
        let dff = lw.dff;
        let a: Vec<f64> = (0..dff)
            .map(|i| {
                let g = gu[i];
                let u = gu[dff + i];
                // GLM shared expert gate: sigmoid on g, then multiply by u
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        let d = cpu_matvec(&lw.down, &a);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }

    cpu_rms(&x, &m.final_norm, c.eps)
}

/// LayerNorm: `y = (x - μ) / σ · g + b`
pub(crate) fn cpu_layernorm(x: &[f64], g: &[f32], b: &[f32], eps: f32) -> Vec<f64> {
    let mean: f64 = x.iter().sum::<f64>() / x.len() as f64;
    let var: f64 = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let r = (var + eps as f64).sqrt();
    let zeros = vec![0.0f32; x.len()];
    let bias = if b.len() >= x.len() { b } else { &zeros };
    x.iter()
        .zip(g)
        .zip(bias)
        .map(|((&v, &gg), &bb)| (v - mean) / r * gg as f64 + bb as f64)
        .collect()
}

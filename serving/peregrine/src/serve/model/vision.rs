//! Vision encoders (CLIP/SAM-style ViT): the feature forward and its loader.

use super::*;

/// GELU activation (approximate).
fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x.powi(3))).tanh())
}

/// Vision forward pass: patch embeddings → [CLS token (optional)] → N transformer blocks →
/// mean-pool or CLS readout → [h] feature vector.
///
/// `patch_embeds` is a `[n_patches x hidden]` matrix — the result of the ViT's patch embedding
/// projection (loadable from the checkpoint or computed from raw pixels).
/// Returns the mean-pooled final hidden state over all patches: `[hidden]`.
pub fn vit_feature(
    layers: &[LayerW],
    cfg: &Config,
    x: Vec<Vec<f64>>,
    ln_pre_g: &[f32],
    ln_pre_b: &[f32],
) -> Vec<f64> {
    let h = cfg.hidden;
    let eps = cfg.eps;
    let n = x.len();
    if n == 0 {
        return vec![0.0; h];
    }

    // Pre-LayerNorm on each patch independently
    let mut state: Vec<f64> = Vec::with_capacity(n * h);
    for patch in &x {
        let normed = cpu_layernorm(patch, ln_pre_g, ln_pre_b, eps);
        state.extend_from_slice(&normed);
    }

    // Per-patch transformer: each patch is processed independently through
    // the transformer layers (no cross-patch attention — that's handled by
    // TokenCountLM during the fold). This is equivalent to running the ViT
    // as a per-patch feature extractor.
    //
    // Each layer: LayerNorm → QKV-self-attention (to itself only) → residual
    //            → LayerNorm → MLP → residual
    //            → features accumulate in `state`
    for lw in layers {
        let mut new_state = vec![0.0; n * h];

        for i in 0..n {
            let base = i * h;
            if base + h > state.len() {
                eprintln!(
                    "  WARNING: state len={}, i={}, h={}, base+h={}",
                    state.len(),
                    i,
                    h,
                    base + h
                );
                break;
            }
            let patch = &state[base..base + h];

            // LayerNorm
            let normed = cpu_layernorm(patch, &lw.ln1, &[], eps);

            // Self-attention: QKV projection
            let qkvm = &lw.qkv.cpu;
            if qkvm.len() >= 3 * h * h {
                // Full QKV [3*h*h] — Q[h,h], K[h,h], V[h,h]
                let q_mat = &qkvm[0..h * h];
                let k_mat = &qkvm[h * h..2 * h * h];
                let v_mat = &qkvm[2 * h * h..3 * h * h];
                let mut q = vec![0.0; h];
                let mut k = vec![0.0; h];
                let mut v = vec![0.0; h];
                for j in 0..h {
                    for kk in 0..h {
                        q[j] += q_mat[j * h + kk] as f64 * normed[kk];
                        k[j] += k_mat[j * h + kk] as f64 * normed[kk];
                        v[j] += v_mat[j * h + kk] as f64 * normed[kk];
                    }
                }
                // Self-attention: single-token softmax (no cross-patch)
                // score = q·k/√d, softmax = exp(score)/exp(score) = 1
                // att_out = v (identity after softmax)
                // Output projection
                let o_mat = &lw.o.cpu;
                for j in 0..h {
                    for kk in 0..h {
                        new_state[base + j] += o_mat[j * h + kk] as f64 * v[kk];
                    }
                }
            }

            // First residual
            for j in 0..h {
                new_state[base + j] += patch[j];
            }

            // MLP: LayerNorm → fc1 → GELU → fc2
            let mlp_in = &new_state[base..base + h];
            let mlp_norm = cpu_layernorm(mlp_in, &lw.ln2, &[], eps);
            let dff = cfg.dff;
            let gateup_cpu = &lw.gateup.cpu;
            let down_cpu = &lw.down.cpu;
            if gateup_cpu.len() >= dff * h && down_cpu.len() >= h * dff {
                let mut up = vec![0.0; dff];
                for j in 0..dff {
                    for kk in 0..h {
                        up[j] += gateup_cpu[j * h + kk] as f64 * mlp_norm[kk];
                    }
                }
                for j in 0..h {
                    for kk in 0..dff {
                        new_state[base + j] += down_cpu[j * dff + kk] as f64 * gelu(up[kk]);
                    }
                }
            }
        }

        state = new_state;
    }

    // Mean-pool over patches
    let mut feat = vec![0.0; h];
    for i in 0..n {
        for j in 0..h {
            feat[j] += state[i * h + j];
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    feat.iter_mut().for_each(|v| *v *= inv);
    feat
}
/// Load a vision model from a safetensors directory (detects CLIP/ViT vs SAM config).
/// Returns (layers, cfg, ln_pre_g, ln_pre_b) for use with `vit_feature`.
pub fn load_vision_model(dir: &str) -> (Vec<LayerW>, Config, Vec<f32>, Vec<f32>) {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);

    // Detect model type — CLIP, Chandra/Qwen3.5, or generic
    let is_clip = sh.has("vision_model.encoder.layers.0.self_attn.q_proj.weight");
    let is_chandra = sh.has("model.visual.blocks.0.attn.qkv.weight");
    let has_vision_cfg = json_num(&cfg_s, "width").is_some()
        || json_num(&cfg_s, "hidden_size").is_some()
        || sh.has("vision_config");

    let (hidden, layers, nh, hd, dff, eps, patch_size) = if is_chandra {
        // Chandra/Qwen3.5: vision_config is nested — extract it
        let vc = if let Some(pos) = cfg_s.find("\"vision_config\"") {
            let colon = cfg_s[pos..].find(':').map(|i| pos + i + 1).unwrap_or(pos);
            let curly = cfg_s[colon..].find('{').map(|i| colon + i).unwrap_or(colon);
            let mut depth = 0i32;
            let mut end = curly;
            for (i, b) in cfg_s[curly..].bytes().enumerate() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        end = curly + i + 1;
                        break;
                    }
                }
            }
            &cfg_s[curly..end]
        } else {
            ""
        };
        let hidden = json_num(vc, "hidden_size").unwrap_or(1024.0) as usize;
        let layers = json_num(vc, "depth").unwrap_or(24.0) as usize;
        let nh = json_num(vc, "num_heads").unwrap_or(16.0) as usize;
        let hd = hidden / nh;
        let dff = json_num(vc, "intermediate_size").unwrap_or(4096.0) as usize;
        let eps = json_num(vc, "layer_norm_eps").unwrap_or(1e-6) as f32;
        let patch = json_num(vc, "patch_size").unwrap_or(16.0) as usize;
        (hidden, layers, nh, hd, dff, eps, patch)
    } else if is_clip {
        // CLIP vision model: config is nested in vision_config
        let vc = if let Some(pos) = cfg_s.find("\"vision_config\"") {
            let curly = cfg_s[pos..].find('{').map(|i| pos + i).unwrap_or(pos);
            let mut depth = 0i32;
            let mut end = curly;
            for (i, b) in cfg_s[curly..].bytes().enumerate() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        end = curly + i + 1;
                        break;
                    }
                }
            }
            &cfg_s[curly..end]
        } else {
            ""
        };
        let hidden = json_num(vc, "hidden_size")
            .or_else(|| json_num(&cfg_s, "hidden_size"))
            .unwrap() as usize;
        let layers = json_num(vc, "num_hidden_layers")
            .or_else(|| json_num(&cfg_s, "num_hidden_layers"))
            .unwrap() as usize;
        let nh = json_num(vc, "num_attention_heads")
            .or_else(|| json_num(&cfg_s, "num_attention_heads"))
            .unwrap() as usize;
        let hd = hidden / nh;
        let dff = json_num(vc, "intermediate_size")
            .or_else(|| json_num(&cfg_s, "intermediate_size"))
            .unwrap_or(4.0 * hidden as f64) as usize;
        let eps = json_num(vc, "layer_norm_eps").unwrap_or(1e-5) as f32;
        let patch = json_num(vc, "patch_size")
            .or_else(|| json_num(&cfg_s, "patch_size"))
            .unwrap_or(14.0) as usize;
        (hidden, layers, nh, hd, dff, eps, patch)
    } else if has_vision_cfg {
        // Flat vision config (width, layers, heads)
        let w = json_num(&cfg_s, "width")
            .or_else(|| json_num(&cfg_s, "hidden_size"))
            .unwrap() as usize;
        let l = json_num(&cfg_s, "layers")
            .or_else(|| json_num(&cfg_s, "num_hidden_layers"))
            .unwrap() as usize;
        let n = json_num(&cfg_s, "heads")
            .or_else(|| json_num(&cfg_s, "num_attention_heads"))
            .unwrap() as usize;
        let d = w / n;
        let f = json_num(&cfg_s, "intermediate_size").unwrap_or(w as f64 * 4.0) as usize;
        (w, l, n, d, f, 1e-6, 14)
    } else {
        // LLaMA-style config (fallback)
        let n = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
        let h = json_num(&cfg_s, "hidden_size").unwrap() as usize;
        let d = json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(h / n);
        (
            h,
            json_num(&cfg_s, "num_hidden_layers").unwrap() as usize,
            n,
            d,
            json_num(&cfg_s, "intermediate_size").unwrap_or(4.0 * h as f64) as usize,
            1e-6,
            14,
        )
    };

    let cfg = Config {
        hidden,
        layers,
        nh,
        nkv: nh,
        hd,
        dff,
        vocab: 0,
        eps,
        theta: 1e4,
        has_bias: false,
        has_qk_norm: false,
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: hd,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
    };

    let prefix = if is_chandra {
        "model.visual.blocks."
    } else if is_clip {
        "vision_model.encoder.layers."
    } else {
        ""
    };

    let mut layer_weights = Vec::with_capacity(layers);
    for l in 0..layers {
        let p = format!("{prefix}{l}.");
        let load_w = |name: &str, s: &mut Shards| -> Vec<f32> {
            let full = format!("{p}{name}");
            if s.has(&full) {
                s.get_f32(&full)
            } else {
                vec![]
            }
        };

        if is_chandra {
            let qkv_w = load_w("attn.qkv.weight", &mut sh);
            let mut qkv_cpu = vec![0.0; 3 * hidden * hidden];
            if qkv_w.len() >= 3 * hidden * hidden {
                qkv_cpu.copy_from_slice(&qkv_w[..3 * hidden * hidden]);
            }
            let o_w = load_w("attn.proj.weight", &mut sh);
            let fc1_w = load_w("mlp.linear_fc1.weight", &mut sh);
            let fc2_w = load_w("mlp.linear_fc2.weight", &mut sh);
            let ln1_g = load_w("norm1.weight", &mut sh);
            let ln1_b = load_w("norm1.bias", &mut sh);
            let ln2_g = load_w("norm2.weight", &mut sh);
            let empty = Proj {
                cb: Vec::new(),
                cbc: Vec::new(),
                cbs: Vec::new(),
                cbs32: Vec::new(),
                dmf: vec![],
                rowq: vec![],
                rowq2: vec![],
                rowq2s: vec![],
                dsb: vec![],
                qsub: vec![],
                qsup: vec![],
                rowh: vec![],
                dfr: vec![],
                lofr: vec![],
                words: vec![],
                dm: vec![],
                cpu: vec![],
                m: 0,
                k: 0,
                rown: vec![],
                rown_ty: 0,
                planes: vec![],
                pq2: None,
            };
            layer_weights.push(LayerW {
                hc: None,
                idx: None,
                ple: None,
                qkv: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: qkv_cpu,
                    m: 3 * hidden,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                qkv_bias: if ln1_b.len() >= hidden {
                    Some(ln1_b[..hidden].to_vec())
                } else {
                    None
                },
                o: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: o_w,
                    m: hidden,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                gateup: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: fc1_w,
                    m: dff,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                down: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: fc2_w,
                    m: hidden,
                    k: dff,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                ln1: if ln1_g.len() >= hidden {
                    ln1_g
                } else {
                    vec![1.0; hidden]
                },
                ln2: if ln2_g.len() >= hidden {
                    ln2_g
                } else {
                    vec![1.0; hidden]
                },
                q_norm: None,
                k_norm: None,
                qa: empty.clone(),
                qb: empty.clone(),
                kva: empty.clone(),
                kvb: empty,
                qa_ln: vec![],
                kva_ln: vec![],
                dff,
                router: Proj::empty(),
                experts: vec![],
                tiers: None,
                shared: None,
                shared_gate: Proj::empty(),
                router_bias: None,
                dn: None,
            });
        } else {
            let mut qkv_cpu = vec![0.0; 3 * hidden * hidden];
            let q = load_w("self_attn.q_proj.weight", &mut sh);
            let k = load_w("self_attn.k_proj.weight", &mut sh);
            let v = load_w("self_attn.v_proj.weight", &mut sh);
            if !q.is_empty() {
                qkv_cpu[0..hidden * hidden].copy_from_slice(&q);
            }
            if !k.is_empty() {
                qkv_cpu[hidden * hidden..2 * hidden * hidden].copy_from_slice(&k);
            }
            if !v.is_empty() {
                qkv_cpu[2 * hidden * hidden..3 * hidden * hidden].copy_from_slice(&v);
            }
            let o_w = load_w("self_attn.out_proj.weight", &mut sh);
            let fc1_w = load_w("mlp.fc1.weight", &mut sh);
            let fc2_w = load_w("mlp.fc2.weight", &mut sh);
            let mut ln1 = load_w("layer_norm1.weight", &mut sh);
            if ln1.is_empty() {
                ln1 = load_w("input_layernorm.weight", &mut sh);
            }
            if ln1.is_empty() {
                ln1 = load_w("self_attn_layer_norm.weight", &mut sh);
            }
            let mut ln2 = load_w("layer_norm2.weight", &mut sh);
            if ln2.is_empty() {
                ln2 = load_w("post_attention_layernorm.weight", &mut sh);
            }
            if ln2.is_empty() {
                ln2 = load_w("final_layer_norm.weight", &mut sh);
            }
            let empty = Proj {
                cb: Vec::new(),
                cbc: Vec::new(),
                cbs: Vec::new(),
                cbs32: Vec::new(),
                dmf: vec![],
                rowq: vec![],
                rowq2: vec![],
                rowq2s: vec![],
                dsb: vec![],
                qsub: vec![],
                qsup: vec![],
                rowh: vec![],
                dfr: vec![],
                lofr: vec![],
                words: vec![],
                dm: vec![],
                cpu: vec![],
                m: 0,
                k: 0,
                rown: vec![],
                rown_ty: 0,
                planes: vec![],
                pq2: None,
            };
            layer_weights.push(LayerW {
                hc: None,
                idx: None,
                ple: None,
                qkv: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: qkv_cpu,
                    m: 3 * hidden,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                qkv_bias: None,
                o: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: o_w,
                    m: hidden,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                gateup: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: fc1_w,
                    m: dff,
                    k: hidden,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                down: Proj {
                    cb: Vec::new(),
                    cbc: Vec::new(),
                    cbs: Vec::new(),
                    cbs32: Vec::new(),
                    dmf: vec![],
                    rowq: vec![],
                    rowq2: vec![],
                    rowq2s: vec![],
                    dsb: vec![],
                    qsub: vec![],
                    qsup: vec![],
                    rowh: vec![],
                    dfr: vec![],
                    lofr: vec![],
                    words: vec![],
                    dm: vec![],
                    cpu: fc2_w,
                    m: hidden,
                    k: dff,
                    rown: vec![],
                    rown_ty: 0,
                    planes: vec![],
                    pq2: None,
                },
                ln1,
                ln2,
                q_norm: None,
                k_norm: None,
                qa: empty.clone(),
                qb: empty.clone(),
                kva: empty.clone(),
                kvb: empty,
                qa_ln: vec![],
                kva_ln: vec![],
                dff,
                router: Proj::empty(),
                experts: vec![],
                tiers: None,
                shared: None,
                shared_gate: Proj::empty(),
                router_bias: None,
                dn: None,
            });
        }
    }

    let ln_pre_g = if is_clip && sh.has("vision_model.pre_layernorm.weight") {
        sh.get_f32("vision_model.pre_layernorm.weight")
    } else {
        vec![1.0; hidden]
    };
    let ln_pre_b = if is_clip && sh.has("vision_model.pre_layernorm.bias") {
        sh.get_f32("vision_model.pre_layernorm.bias")
    } else {
        vec![0.0; hidden]
    };

    let model_type = if is_chandra {
        "chandra"
    } else if is_clip {
        "clip"
    } else {
        "generic"
    };
    println!("  loaded vision model: type={model_type}, hidden={hidden}, layers={layers}, heads={nh}, dff={dff}, patch={patch_size}");

    (layer_weights, cfg, ln_pre_g, ln_pre_b)
}

//! The MODEL LOADERS — safetensors -> packed `Model`, one per carrier recipe, plus the dead-face
//! shedder and the one predicate that says whether the GPU weight face is read at all.

use super::*;
use modelfold::simt::Carrier;

pub fn load_model(dir: &str, carrier: Carrier, mirror: bool) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);
    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: json_num(&cfg_s, "num_hidden_layers").unwrap() as usize,
        nh,
        nkv: json_num(&cfg_s, "num_key_value_heads").unwrap() as usize,
        hd: json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh),
        dff: json_num(&cfg_s, "intermediate_size").unwrap() as usize,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e4) as f32,
        has_bias: sh.has("model.layers.0.self_attn.q_proj.bias"),
        has_qk_norm: sh.has("model.layers.0.self_attn.q_norm.weight"),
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
    };
    let tied = json_bool(&cfg_s, "tie_word_embeddings").unwrap_or(false);
    assert!(
        tied || sh.has("lm_head.weight"),
        "need tied embeddings or an lm_head tensor"
    );
    // A 2-bit level is a RECIPE (`q2_keep_set`), and it is the SAME recipe the lean loader runs.
    let keep = q2_keep_set();
    let mut layers = Vec::new();
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let (qw, kw, vw) = (
            g("self_attn.q_proj.weight"),
            g("self_attn.k_proj.weight"),
            g("self_attn.v_proj.weight"),
        );
        let qkv = pack_proj(
            carrier_of(carrier, "qkv", &keep),
            &[&qw, &kw, &vw],
            cfg.hidden,
            mirror,
        );
        drop((qw, kw, vw));
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let qkv_bias = cfg.has_bias.then(|| {
            let mut b = f32_vec(&g("self_attn.q_proj.bias"));
            b.extend(f32_vec(&g("self_attn.k_proj.bias")));
            b.extend(f32_vec(&g("self_attn.v_proj.bias")));
            b
        });
        let ow = g("self_attn.o_proj.weight");
        let o = pack_proj(
            carrier_of(carrier, "o", &keep),
            &[&ow],
            cfg.nh * cfg.hd,
            mirror,
        );
        drop(ow);
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let (gw, uw) = (g("mlp.gate_proj.weight"), g("mlp.up_proj.weight"));
        let gateup = pack_proj(
            carrier_of(carrier, "gateup", &keep),
            &[&gw, &uw],
            cfg.hidden,
            mirror,
        );
        drop((gw, uw));
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let dw = g("mlp.down_proj.weight");
        let down = pack_proj(carrier_of(carrier, "down", &keep), &[&dw], cfg.dff, mirror);
        drop(dw);
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        layers.push(LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: cfg.dff,
            qkv,
            qkv_bias,
            o,
            gateup,
            down,
            ln1: f32_vec(&g("input_layernorm.weight")),
            ln2: f32_vec(&g("post_attention_layernorm.weight")),
            q_norm: cfg
                .has_qk_norm
                .then(|| f32_vec(&sh.get(&format!("{p}self_attn.q_norm.weight")))),
            k_norm: cfg
                .has_qk_norm
                .then(|| f32_vec(&sh.get(&format!("{p}self_attn.k_norm.weight")))),
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
        });
    }
    let et = sh.get("model.embed_tokens.weight");
    let embed = pack_proj(
        carrier_of(carrier, "embed", &keep),
        &[&et],
        cfg.hidden,
        mirror,
    );
    drop(et);
    let lm = (!tied).then(|| {
        let t = sh.get("lm_head.weight");
        pack_proj(carrier_of(carrier, "lm", &keep), &[&t], cfg.hidden, mirror)
    });
    let final_norm = f32_vec(&sh.get("model.norm.weight"));
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
    }
}
/// **Shed every dead face in a layer.** At Qwen3-30B-A3B the expert charts measured **43.49 GB**
/// resident where the serving stream is ~19 GB: a Q4 pack builds BOTH the col-major GPU chart
/// (`words`/`dm`/`dmf`, ~0.875 B/weight) and the row-major CPU chart (`rowq`/`dfr`/`lofr`,
/// ~0.625 B/weight), and on a CPU run nothing uploads the former. 128 experts x 48 layers makes
/// that the single largest term in the model, so [`shed_dead_faces`] has to run per expert rather
/// than only on the attention projections the dense loaders shed.
fn shed_layer(lw: &mut LayerW, keep_mirror: bool) {
    for p in [
        &mut lw.qkv,
        &mut lw.o,
        &mut lw.gateup,
        &mut lw.down,
        &mut lw.router,
        &mut lw.shared_gate,
    ] {
        shed_dead_faces(p, keep_mirror);
    }
    for e in &mut lw.experts {
        if let Some(w) = e.resident_mut() {
            shed_dead_faces(&mut w.gateup, keep_mirror);
            shed_dead_faces(&mut w.down, keep_mirror);
        }
    }
    if let Some(s) = &mut lw.shared {
        shed_dead_faces(&mut s.gateup, keep_mirror);
        shed_dead_faces(&mut s.down, keep_mirror);
    }
    if let Some(d) = &mut lw.dn {
        for p in [&mut d.qkv, &mut d.z, &mut d.beta, &mut d.alpha, &mut d.out] {
            shed_dead_faces(p, keep_mirror);
        }
    }
}

/// **Does this checkpoint route through experts?** Read from `config.json` alone, before a single
/// tensor is touched, because the answer decides WHICH loader runs. Both spellings are accepted —
/// `num_experts` (Qwen, DeepSeek, GLM) and `num_local_experts` (Mixtral).
pub fn is_moe_checkpoint(dir: &str) -> bool {
    let Ok(s) = std::fs::read_to_string(format!("{dir}/config.json")) else {
        return false;
    };
    json_num(&s, "num_experts")
        .or_else(|| json_num(&s, "num_local_experts"))
        .unwrap_or(0.0)
        > 0.0
}

/// **Is this a gated-delta-net HYBRID checkpoint** (Qwen3.5 / Qwen3.8) — one whose stack interleaves
/// recurrent blocks with full attention, so it needs [`load_model_qwen35`] / [`load_model_qwen35_gguf`]
/// and a [`HybridState`] rather than a KV cache alone?
///
/// Detected, not named, for the same reason [`is_moe_checkpoint`] is: the thing that decides the
/// forward is the presence of the recurrent machinery, not a string. A `.gguf` declares it in
/// `general.architecture`; an HF directory declares it as the `linear_*` shape keys its config
/// carries and a dense model does not.
pub fn is_hybrid_checkpoint(path: &str) -> bool {
    if path.ends_with(".gguf") {
        return crate::serve::gguf::Gguf::open(path)
            .map(|g| matches!(g.arch(), "qwen35" | "qwen35moe"))
            .unwrap_or(false);
    }
    let Ok(s) = std::fs::read_to_string(format!("{path}/config.json")) else {
        return false;
    };
    // `linear_key_head_dim` / `linear_num_value_heads` are the delta-net's own shape keys; a dense
    // or plain-MoE config has neither.
    json_num(&s, "linear_key_head_dim").is_some()
        || json_num(&s, "linear_num_value_heads").is_some()
}

/// **Load a mixture-of-experts checkpoint — ANY of them, by detection rather than by name.**
///
/// The attention half is byte-for-byte what [`load_model`] does. The FFN is the only new mechanism,
/// and it is read through [`MoeNames::detect`], so Mixtral (`block_sparse_moe.w1/w3/w2`),
/// Qwen2/3-MoE, DeepSeek-V3 and GLM-4.5 all land here without an architecture branch. What varies
/// is data — naming, scoring, shared expert, which layers are sparse — and each is *probed*:
///
/// * **which layers are MoE** comes from tensor presence per layer, not from `first_k_dense_replace`
///   / `decoder_sparse_step` / `mlp_only_layers`. Three config spellings of one fact, and a
///   checkpoint whose config disagrees with its own tensors still loads correctly.
/// * **scoring** is sigmoid iff the config says so or a router bias tensor exists.
/// * **the shared expert** is loaded iff its tensors are there.
///
/// **Why per-expert and not one fused chart.** The chart word layout is `words[(kk/pack)*m + rr]`,
/// so a fused `[n_experts * moe_dff, hidden]` tensor would stride each expert's bytes across the
/// whole thing. Kept separate, one expert is one contiguous blob — the unit the cache in
/// `results/moe-route-locality.md` moves, measured at 96% of bulk PCIe bandwidth for a 1.46 MB
/// transfer of exactly this shape.
///
/// **Shard discipline.** `Shards::load_shard` reads an ENTIRE shard file, so the loop walks layer
/// by layer and expert by expert — the order the checkpoint is written in. Any other order re-reads
/// multi-GB shards per tensor.
pub fn load_model_moe(dir: &str, carrier: Carrier, mirror: bool) -> Model {
    load_model_moe_tiers(dir, carrier, mirror, tier_opts_from_env())
}

/// [`load_model_moe`] with the tier plan supplied explicitly: `None` is the gate-off path; `Some`
/// prices and applies the plan WITHOUT reading the environment or the process route tally. Tests
/// use this to pin budgets and traffic; the env-gated entry point is [`load_model_moe`].
pub(crate) fn load_model_moe_tiers(
    dir: &str,
    carrier: Carrier,
    mirror: bool,
    tier_opts: Option<TierOpts>,
) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);
    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let n_layers = json_num(&cfg_s, "num_hidden_layers").unwrap() as usize;

    // expert count: `num_experts` (Qwen, DeepSeek) or `num_local_experts` (Mixtral)
    let n_experts = json_num(&cfg_s, "num_experts")
        .or_else(|| json_num(&cfg_s, "num_local_experts"))
        .unwrap_or(0.0) as usize;
    let n_used = json_num(&cfg_s, "num_experts_per_tok")
        .or_else(|| json_num(&cfg_s, "num_experts_per_token"))
        .unwrap_or(0.0) as usize;
    assert!(
        n_experts > 0 && n_used > 0,
        "load_model_moe on a checkpoint with no expert count — use load_model"
    );

    // the per-expert width: `moe_intermediate_size` (Qwen/DeepSeek/GLM) or, for Mixtral, the
    // dense `intermediate_size`, which IS the expert width there
    let dense_dff = json_num(&cfg_s, "intermediate_size").unwrap_or(0.0) as usize;
    let moe_dff = json_num(&cfg_s, "moe_intermediate_size").unwrap_or(dense_dff as f64) as usize;

    let names0 = (0..n_layers).find_map(|l| MoeNames::detect(&mut sh, l));
    let names = names0.expect("no MoE tensors found in any layer — use load_model");
    eprintln!("[moe-load] dialect: {names:?}");

    let scoring = if json_str(&cfg_s, "scoring_func").as_deref() == Some("sigmoid")
        || names.router_bias.is_some()
    {
        MoeScoring::Sigmoid
    } else {
        MoeScoring::Softmax
    };

    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: n_layers,
        nh,
        nkv: json_num(&cfg_s, "num_key_value_heads").unwrap() as usize,
        hd: json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh),
        dff: dense_dff,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e4) as f32,
        has_bias: sh.has("model.layers.0.self_attn.q_proj.bias"),
        has_qk_norm: sh.has("model.layers.0.self_attn.q_norm.weight"),
        n_experts,
        n_experts_used: n_used,
        moe_dff,
        norm_topk_prob: json_bool(&cfg_s, "norm_topk_prob").unwrap_or(true),
        scoring,
        shared_dff: json_num(&cfg_s, "shared_expert_intermediate_size")
            .or_else(|| json_num(&cfg_s, "n_shared_experts").map(|n| n * moe_dff as f64))
            .unwrap_or(0.0) as usize,
        routed_scale: json_num(&cfg_s, "routed_scaling_factor").unwrap_or(1.0) as f32,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
    };
    let tied = json_bool(&cfg_s, "tie_word_embeddings").unwrap_or(false);
    assert!(
        tied || sh.has("lm_head.weight"),
        "need tied embeddings or an lm_head tensor"
    );
    let keep = q2_keep_set();
    let mut layers = Vec::new();
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let (qw, kw, vw) = (
            g("self_attn.q_proj.weight"),
            g("self_attn.k_proj.weight"),
            g("self_attn.v_proj.weight"),
        );
        let qkv = pack_proj(
            carrier_of(carrier, "qkv", &keep),
            &[&qw, &kw, &vw],
            cfg.hidden,
            mirror,
        );
        drop((qw, kw, vw));
        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let qkv_bias = cfg.has_bias.then(|| {
            let mut b = f32_vec(&g("self_attn.q_proj.bias"));
            b.extend(f32_vec(&g("self_attn.k_proj.bias")));
            b.extend(f32_vec(&g("self_attn.v_proj.bias")));
            b
        });
        let ow = g("self_attn.o_proj.weight");
        let o = pack_proj(
            carrier_of(carrier, "o", &keep),
            &[&ow],
            cfg.nh * cfg.hd,
            mirror,
        );
        drop(ow);

        // THIS layer's sparsity, from its own tensors
        let ln = MoeNames::detect(&mut sh, l);
        let (mut gateup, mut down) = (Proj::empty(), Proj::empty());
        let mut router = Proj::empty();
        let mut router_bias = None;
        let mut experts = Vec::new();
        let mut tier_table: Option<TierTable> = None;
        let mut shared = None;
        let mut shared_gate = Proj::empty();
        let mut layer_dff = moe_dff;

        match &ln {
            None => {
                // a dense layer inside a MoE stack — normal, and read with the dense names
                let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
                let (gw, uw) = (g("mlp.gate_proj.weight"), g("mlp.up_proj.weight"));
                gateup = pack_proj(
                    carrier_of(carrier, "gateup", &keep),
                    &[&gw, &uw],
                    cfg.hidden,
                    mirror,
                );
                drop((gw, uw));
                let dw = sh.get(&format!("{p}mlp.down_proj.weight"));
                down = pack_proj(
                    carrier_of(carrier, "down", &keep),
                    &[&dw],
                    dense_dff,
                    mirror,
                );
                drop(dw);
                layer_dff = dense_dff;
            }
            Some(nm) => {
                // the router: n_experts rows against the experts' n_experts*moe_dff, so a cheaper
                // carrier saves nothing here and its logits decide the whole top-k
                let rw = sh.get(&nm.block_of(l, &nm.router));
                router = pack_proj(
                    carrier_of(carrier, "qkv", &keep),
                    &[&rw],
                    cfg.hidden,
                    mirror,
                );
                drop(rw);
                if let Some(b) = &nm.router_bias {
                    router_bias = Some(f32_vec(&sh.get(&nm.block_of(l, b))));
                }

                // THE TIER PLAN (`SERVEFOLD_MOE_TIERS`): where each expert of this layer lives.
                // Traffic from the caller when a prior pass completed a window (else uniform),
                // bytes from `chart_bytes` on the carriers packed below, caps from the device
                // constant, the tier-1 budget and the unbounded disk tier. A refusal falls back
                // to all-resident and is logged, never swallowed — unreachable through this
                // loader (disk is unbounded), which is why the refusal itself is exercised on
                // `plan_expert_tiers` directly.
                if let Some(o) = tier_opts.as_ref() {
                    let per_expert = expert_plan_bytes(carrier, &keep, cfg.hidden, cfg.moe_dff);
                    let bytes = vec![per_expert; cfg.n_experts];
                    let traffic = o.traffic.as_ref().map_or_else(
                        || vec![1u64; cfg.n_experts],
                        |per_layer| {
                            assert!(
                                per_layer[l].len() == cfg.n_experts,
                                "tier traffic row {} has {} entries, want {}",
                                l,
                                per_layer[l].len(),
                                cfg.n_experts
                            );
                            per_layer[l].clone()
                        },
                    );
                    let caps = tier_caps(o.device_budget, o.cpu_budget);
                    let plan = match plan_expert_tiers(&traffic, &bytes, &caps) {
                        Ok(p) => p,
                        Err(err) => {
                            eprintln!(
                                "[moe-tiers] layer {l}: planner refused ({err:?}) — all {} experts resident",
                                cfg.n_experts
                            );
                            vec![1u32; cfg.n_experts]
                        }
                    };
                    let mut per_tier = [0usize; 3];
                    for &t in &plan {
                        per_tier[usize::from(u8::try_from(t).expect("a tier id fits u8"))] += 1;
                    }
                    eprintln!(
                        "[moe-tiers] layer {l}: {} experts → tier0 {}, tier1 {}, tier2 {} (caps {} B / {} B / disk)",
                        cfg.n_experts,
                        per_tier[0],
                        per_tier[1],
                        per_tier[2],
                        o.device_budget,
                        o.cpu_budget
                    );
                    tier_table = Some(TierTable {
                        tier: plan
                            .iter()
                            .map(|&t| u8::try_from(t).expect("a tier id fits u8"))
                            .collect(),
                        bytes,
                        device_budget: o.device_budget,
                        cpu_budget: o.cpu_budget,
                        gateup_carrier: carrier_of(carrier, "gateup", &keep),
                        down_carrier: carrier_of(carrier, "down", &keep),
                        mirror,
                        hidden: cfg.hidden,
                        moe_dff: cfg.moe_dff,
                        src: std::sync::Mutex::new(TierSource::open(dir)),
                        cache: std::sync::Mutex::new(TierCache::default()),
                    });
                }

                // SERVEFOLD_CODEBOOK_BITS fits the ROUTED experts here, and only them: the dense
                // arm above and the shared expert below keep their carrier. On the tiered path a
                // tier-2 expert is NOT read here: its slot keeps the file location and costs zero
                // resident bytes; it is fetched on demand through this same read-and-pack body.
                experts.reserve(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    let home = tier_table.as_ref().map_or(0, |t| t.tier[e]);
                    if home <= 1 {
                        let gw = sh.get(&nm.expert_of(l, e, &nm.gate));
                        let uw = sh.get(&nm.expert_of(l, e, &nm.up));
                        let eg = pack_proj_codebook(
                            carrier_of(carrier, "gateup", &keep),
                            &[&gw, &uw],
                            cfg.hidden,
                            mirror,
                        );
                        drop((gw, uw));
                        let dw = sh.get(&nm.expert_of(l, e, &nm.down));
                        let ed = pack_proj_codebook(
                            carrier_of(carrier, "down", &keep),
                            &[&dw],
                            moe_dff,
                            mirror,
                        );
                        drop(dw);
                        experts.push(ExpertSlot::Resident(ExpertW {
                            gateup: eg,
                            down: ed,
                        }));
                    } else {
                        experts.push(ExpertSlot::OnDisk(Box::new(ExpertLoc {
                            dir: dir.to_string(),
                            layer: l,
                            expert: e,
                            gate: nm.expert_of(l, e, &nm.gate),
                            up: nm.expert_of(l, e, &nm.up),
                            down: nm.expert_of(l, e, &nm.down),
                        })));
                    }
                }

                if let Some(s) = &nm.shared {
                    let gw = sh.get(&nm.block_of(l, &format!("{s}{}", nm.gate)));
                    let uw = sh.get(&nm.block_of(l, &format!("{s}{}", nm.up)));
                    let sg = pack_proj(
                        carrier_of(carrier, "gateup", &keep),
                        &[&gw, &uw],
                        cfg.hidden,
                        mirror,
                    );
                    drop((gw, uw));
                    let dw = sh.get(&nm.block_of(l, &format!("{s}{}", nm.down)));
                    let sd = pack_proj(
                        carrier_of(carrier, "down", &keep),
                        &[&dw],
                        cfg.shared_dff,
                        mirror,
                    );
                    drop(dw);
                    shared = Some(ExpertW {
                        gateup: sg,
                        down: sd,
                    });
                }
                if let Some(sgn) = &nm.shared_gate {
                    let w = sh.get(&nm.block_of(l, sgn));
                    shared_gate =
                        pack_proj(carrier_of(carrier, "qkv", &keep), &[&w], cfg.hidden, mirror);
                }
            }
        }

        let mut g = |suf: &str| sh.get(&format!("{p}{suf}"));
        let mut lw = LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: layer_dff,
            qkv,
            qkv_bias,
            o,
            gateup,
            down,
            router,
            experts,
            tiers: tier_table,
            shared,
            shared_gate,
            router_bias,
            ln1: f32_vec(&g("input_layernorm.weight")),
            ln2: f32_vec(&g("post_attention_layernorm.weight")),
            q_norm: cfg
                .has_qk_norm
                .then(|| f32_vec(&sh.get(&format!("{p}self_attn.q_norm.weight")))),
            k_norm: cfg
                .has_qk_norm
                .then(|| f32_vec(&sh.get(&format!("{p}self_attn.k_norm.weight")))),
            dn: None,
        };
        shed_layer(&mut lw, mirror);
        layers.push(lw);
        if l % 4 == 0 {
            eprintln!(
                "[moe-load] layer {l}/{} packed ({})",
                cfg.layers,
                if ln.is_some() { "moe" } else { "dense" }
            );
        }
    }
    let et = sh.get("model.embed_tokens.weight");
    let mut embed = pack_proj(
        carrier_of(carrier, "embed", &keep),
        &[&et],
        cfg.hidden,
        true, // the embed forward is a GATHER out of the f32 mirror
    );
    shed_dead_faces(&mut embed, true);
    drop(et);
    let lm = (!tied).then(|| {
        let t = sh.get("lm_head.weight");
        let mut p = pack_proj(carrier_of(carrier, "lm", &keep), &[&t], cfg.hidden, mirror);
        shed_dead_faces(&mut p, false);
        p
    });
    let final_norm = f32_vec(&sh.get("model.norm.weight"));
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
    }
}

/// **Does anything in this process read the GPU/portable weight face (`words`/`dm`/`dmf`)?** ONE
/// predicate, read by BOTH tern3 loaders, because the face is either uploaded or dead and the answer
/// is a property of the RUN, not of the loader.
///
/// It exists because the two loaders disagreed and the disagreement was a live trap:
/// `load_model_tern3_lean` shed the face unless `SERVEFOLD_GPU_FACE`/`SERVEFOLD_PREFILL_GPU` was set,
/// while `SERVEFOLD_GPU` (device decode) and `SERVEFOLD_PREFILL_STACK` are *separate* dials that also
/// consume it — so `SERVEFOLD_LEAN=1 SERVEFOLD_GPU=1` handed `GpuDecode::new` an empty chart. That is
/// `[AC4-LOADER]`'s empty-buffer failure, the one that reported 867.5 tok/s on all-zero logits, and it
/// was reachable by a flag pair the flag table calls independent. Naming every consumer in one place
/// is the fix; the three `gpu.rs` constructors' refusal is the second line of defence, not the first.
pub fn gpu_face_wanted() -> bool {
    // `SERVEFOLD_WALK_GPU` joined 2026-08-06: the walker's `sem_absorb`/`window_key` forwards run on
    // the prefill stack, which reads the same `words`/`dm` chart. Omitting it here is exactly the
    // `[AC4-LOADER]` empty-chart trap this predicate exists to close.
    [
        "SERVEFOLD_GPU_FACE",
        "SERVEFOLD_PREFILL_GPU",
        "SERVEFOLD_GPU",
        "SERVEFOLD_PREFILL_STACK",
        "SERVEFOLD_WALK_GPU",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some())
}

/// **`SERVEFOLD_FAT_LOAD=1` — the null control for [`shed_dead_faces`].** With it set the loaders keep
/// every face they built (the f32 mirror AND the GPU chart), i.e. the pre-2026-08-05 allocation, so
/// "did shedding move a number" is answerable on one binary (D3's standing requirement).
pub fn fat_load() -> bool {
    std::env::var_os("SERVEFOLD_FAT_LOAD").is_some()
}

/// `MemAvailable` from `/proc/meminfo`, in bytes — what the kernel thinks can be had without swapping.
/// `None` where the file is not readable, in which case the caller must not guess.
fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    l.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .map(|kb| kb * 1024)
}

/// **Refuse a carrier whose f32 mirror cannot fit in RAM, BEFORE the first tensor is packed.**
///
/// `declared_cpu_face` (pack.rs) says F32, F16 and Q8 all dispatch the CPU forward through the f32
/// mirror — 4 bytes per weight, whatever the source was quantised to. That is a fine default at
/// 0.5–8 B and it is 109 GB at Qwen3.8-27B, so on a 62 GB box those three carriers are not slow,
/// they are impossible.
///
/// This is enforced rather than documented because the documented version did not hold. 2026-08-16:
/// `qwen35_load`'s carrier argument defaulted to `q8` while the docstring in the same file stated
/// the constraint correctly; the 27B was loaded with the default and the GLOBAL OOM killer took the
/// browser, Steam, Mattermost and the terminal session with it. A default that cannot load the only
/// model its own docstring names is not a default, and a rule that lives in prose beside the code
/// that breaks it is not a rule.
///
/// The check is a BOUND, not an accounting: `weights` sums the whole tensor directory, so it counts
/// norms and biases that are never packed, and it ignores the transient dequantisation buffer and
/// the embed mirror that is deliberately kept. It overestimates the mirror slightly and
/// underestimates the peak; it exists to separate "will not fit by 3×" from "might be tight", which
/// is the only distinction that matters before a 4-minute load.
///
/// `SERVEFOLD_ALLOW_BIG_MIRROR=1` overrides it — for a box with more RAM, or to reproduce the
/// failure deliberately. Confine that to a `systemd-run --scope -p MemoryMax=…` with swap off, or
/// the thing it kills is the session.
pub(crate) fn assert_mirror_fits(carrier: Carrier, weights: u64, what: &str) {
    if declared_cpu_face(carrier) != "f32-mirror"
        || std::env::var_os("SERVEFOLD_ALLOW_BIG_MIRROR").is_some()
    {
        return;
    }
    let need = weights * 4;
    let Some(avail) = mem_available() else { return };
    let gb = |b: u64| b as f64 / 1e9;
    assert!(
        need <= avail,
        "carrier {} serves the CPU forward off the f32 MIRROR — 4 bytes per weight — and {what} has \
{weights} of them: {:.1} GB against {:.1} GB available. This will not load; it will drive the \
machine into a global OOM and take unrelated processes with it. Use a packed row chart (`q4`, `q2`), \
whose CPU face is the chart itself. Override with SERVEFOLD_ALLOW_BIG_MIRROR=1 (inside a \
`systemd-run --scope -p MemoryMax=…` with swap off, or it kills the session).",
        carrier.name(),
        gb(need),
        gb(avail)
    );
}

/// **Free the faces of a packed projection that NOTHING on this run reads.** Pure subtraction: it
/// deletes buffers, never writes one, so the forward is bit-identical with it applied.
///
/// * the **f32 mirror** (`cpu`, 4 B/weight — the single largest resident term in a served tern3
///   model) is unreachable once a row chart exists: `cpu_matvec_f32_with` and `cpu_matmat_f32_into`
///   both gate the mirror branch on `rowq.is_empty() && rowq2.is_empty()`, and every tern3 pack fills
///   `rowq`. The exceptions are named by their READER, not by taste — `embed`, whose forward is a
///   GATHER out of `m.embed.cpu[tok·hidden..]`, and the MLA `kvb`, which `cpu_forward_glm` indexes
///   directly — so those pass `keep_mirror`.
/// * the **GPU/portable face** (`words`/`dm`/`dmf`, ~1 B/weight) is dead unless something uploads it;
///   [`gpu_face_wanted`] is that question.
pub(crate) fn shed_dead_faces(p: &mut Proj, keep_mirror: bool) {
    if fat_load() {
        return;
    }
    if !keep_mirror {
        p.cpu = Vec::new();
    }
    if !gpu_face_wanted() {
        p.words = Vec::new();
        p.dm = Vec::new();
        p.dmf = Vec::new();
    }
}

/// Load and quantize a model to the 3-trit (coupled) basis — the 27-level code in a Q8 chart, run as
/// ONE int8 DP4A dot per matmul (uniform Q8: blocks, embed gather, and lm-head all the coupled code).
///
/// **RESIDENT MEMORY IS PART OF THE CONTRACT** (`ROADMAP`'s 4–6 GB beside a game). Measured at
/// qwen2.5-1.5b-instruct with `SERVEFOLD_MEM=1`, this loader used to hold **9.774 GB of weights** for a
/// model whose serving stream is 1.110 GB: a **7.108 GB f32 mirror** no kernel can reach, a **1.554 GB
/// GPU chart** nothing uploads on a CPU run, and a full duplicate pack of the tied embedding as `lm`.
/// All three are now shed ([`shed_dead_faces`], null control `SERVEFOLD_FAT_LOAD=1`) and the `m16`
/// source model is consumed layer by layer instead of held whole, which is also what the ~19 GB load
/// PEAK was. The charts are untouched, so every logit is bit-identical.
pub fn load_model_tern3(dir: &str, ncalib: usize, gptq: bool) -> Model {
    let mut m16 = load_model(dir, Carrier::F16, true);
    // The F16 source carries TWO faces — `words` (2 B/param, the GPU/portable f16 chart) and `cpu`
    // (4 B/param, the mirror) — and this loader reads only `cpu`. `calibrate` reads it too:
    // `cpu_matvec_f32_with` reaches the mirror branch exactly because an F16 `Proj` fills no row
    // chart. So `words` on the SOURCE is 2 B/param of pure load peak; shed it before packing.
    if !fat_load() {
        for lw in m16.layers.iter_mut() {
            for p in [&mut lw.qkv, &mut lw.o, &mut lw.gateup, &mut lw.down] {
                p.words = Vec::new();
            }
        }
        m16.embed.words = Vec::new();
        if let Some(lm) = m16.lm.as_mut() {
            lm.words = Vec::new();
        }
    }
    // `gptq` ⇒ calibrate + error-feedback (quality, O(k³)/matrix — small models); else the naive
    // fast pack (O(m·k), any size). Decode speed is identical either way (same one-dot Q8 kernel).
    let g = gptq.then(|| {
        let t = std::time::Instant::now();
        let g = calibrate(&m16, ncalib);
        eprintln!(
            "tern3: calibrated {ncalib} tokens ({} ms)",
            t.elapsed().as_millis()
        );
        g
    });
    eprintln!(
        "tern3: packing to the 3-trit basis ({})...",
        if gptq {
            "gptq error-feedback"
        } else {
            "naive fast"
        }
    );
    let t1 = std::time::Instant::now();
    let pk = |w: &[f32], m: usize, k: usize, gr: Option<&Vec<f64>>, keep_mirror: bool| -> Proj {
        let mut p = match gr {
            Some(gram) => tern3_pack(w, m, k, gram),
            None => tern3_pack_naive(w, m, k),
        };
        shed_dead_faces(&mut p, keep_mirror);
        p
    };
    // CONSUME `m16` layer by layer. Iterating it by reference held the whole f16+f32 source model
    // (6 B/param) resident for the length of the pack, on top of the growing chart — the load PEAK,
    // measured at **19.383 GB VmHWM** for a 1.5B. `into_iter` drops each source layer as soon as its
    // four charts exist, so the peak is one layer plus the output.
    let Model {
        cfg,
        layers: src_layers,
        embed: src_embed,
        lm: src_lm,
        final_norm,
    } = m16;
    let nlayers = src_layers.len();
    let layers: Vec<LayerW> = src_layers
        .into_iter()
        .enumerate()
        .map(|(l, lw)| LayerW {
            qa: lw.qa,
            qb: lw.qb,
            kva: lw.kva,
            kvb: lw.kvb,
            qa_ln: lw.qa_ln,
            kva_ln: lw.kva_ln,
            dff: lw.dff,
            qkv: pk(
                &lw.qkv.cpu,
                lw.qkv.m,
                lw.qkv.k,
                g.as_ref().map(|g| &g.qkv[l]),
                false,
            ),
            qkv_bias: lw.qkv_bias,
            o: pk(
                &lw.o.cpu,
                lw.o.m,
                lw.o.k,
                g.as_ref().map(|g| &g.o[l]),
                false,
            ),
            gateup: pk(
                &lw.gateup.cpu,
                lw.gateup.m,
                lw.gateup.k,
                g.as_ref().map(|g| &g.gateup[l]),
                false,
            ),
            down: pk(
                &lw.down.cpu,
                lw.down.m,
                lw.down.k,
                g.as_ref().map(|g| &g.down[l]),
                false,
            ),
            ln1: lw.ln1,
            ln2: lw.ln2,
            q_norm: lw.q_norm,
            k_norm: lw.k_norm,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
        })
        .collect();
    // TIED ⇒ NO SEPARATE HEAD. `head = m16.lm.unwrap_or(&m16.embed)` meant a tied checkpoint packed
    // the SAME 233M-row tensor twice into two Projs, and every reader is already
    // `m.lm.as_ref().unwrap_or(&m.embed)` — so the duplicate was never distinguishable from `embed`,
    // it was only resident. `None` here is what `load_model_tern3_lean` and `load_model_gptq` already
    // do, and it reads the identical chart bytes (same input, same packer).
    let lm = match src_lm {
        Some(p) => Some(pk(&p.cpu, p.m, p.k, g.as_ref().map(|g| &g.lm), false)),
        // the null control re-packs the duplicate so `SERVEFOLD_FAT_LOAD=1` reproduces the old
        // allocation EXACTLY (9.774 GB of weights at 1.5B), not approximately — a control that
        // reverts two of three terms cannot tell you which term moved a number.
        None if fat_load() => Some(pk(
            &src_embed.cpu,
            src_embed.m,
            src_embed.k,
            g.as_ref().map(|g| &g.lm),
            false,
        )),
        None => None,
    };
    let embed = pk(
        &src_embed.cpu,
        src_embed.m,
        src_embed.k,
        g.as_ref().map(|g| &g.lm),
        true,
    ); // gather ⇒ keep mirror
    eprintln!(
        "tern3: packed {} matrices ({} ms)",
        nlayers * 4 + 2,
        t1.elapsed().as_millis()
    );
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
    }
}

/// LEAN tern3 load — identical charts to `load_model_tern3(dir, 0, false)` (naive pack) but STREAMS:
/// each tensor is read from its shard as bf16, dequantized to f32, packed to the tern3 Q4 chart, and its
/// f32 mirror (`Proj.cpu`) dropped immediately — the full-model f32 mirror is never resident. The old
/// path built the whole f16+f32 `m16` (≈ 6 bytes/param) before packing, whose LOAD PEAK (~48 GB for an
/// 8B) thrashes swap on a 62 GB box; here peak ≈ one tensor's f32 (embed, ~2.5 GB @ 8B) + the growing
/// chart (~2 bytes/param). The tern3 CPU forward reads the int8 DP4A chart (`words`/`rowq`/`dfr`/`dm`),
/// NOT `.cpu` (that mirror is the f16-carrier fallback only), so clearing it leaves inference bit-identical.
/// Validated against `load_model_tern3` on qwen2.5-0.5b (identical argmax stream) — see examples/lean_eq.
pub fn load_model_tern3_lean(dir: &str) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);
    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: json_num(&cfg_s, "num_hidden_layers").unwrap() as usize,
        nh,
        nkv: json_num(&cfg_s, "num_key_value_heads").unwrap() as usize,
        hd: json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh),
        dff: json_num(&cfg_s, "intermediate_size").unwrap() as usize,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e4) as f32,
        has_bias: sh.has("model.layers.0.self_attn.q_proj.bias"),
        has_qk_norm: sh.has("model.layers.0.self_attn.q_norm.weight"),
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
    };
    let tied = json_bool(&cfg_s, "tie_word_embeddings").unwrap_or(false);
    assert!(
        tied || sh.has("lm_head.weight"),
        "need tied embeddings or an lm_head tensor"
    );
    // pack concatenated bf16 rows (all sharing k) straight to tern3. `keep_cpu` retains the f32 mirror
    // (needed ONLY for `embed`, whose forward is a GATHER from `.cpu`, not a matvec); every weight matrix
    // runs the int8 DP4A chart and drops the mirror — that's where the memory (≈30 GB @8B) is saved.
    // The AVX2 CPU decode streams ONLY rowq + dfr + lofr. Drop the GPU/portable face (words, dm, dmf)
    // and the f32 mirror (except embed's, which the gather reads) — ~6.6 GB of resident duplicates at
    // 8B that the CPU never touches. Lean ⇒ AVX2 (the rowq path); the portable words fallback is gone.
    // SERVEFOLD_Q2 → 2-bit ternary matvec weights (lever B, ~2× decode tok/s, quality cost). The embed
    // (keep_cpu, a gather not a per-token stream) stays 4-bit for quality; every streamed weight goes 2-bit.
    let q2 = std::env::var_os("SERVEFOLD_Q2").is_some();
    // **A 2-BIT LEVEL IS A RECIPE, NOT A UNIFORM APPLICATION — measured against llama.cpp.**
    // Asking llama.cpp for `Q2_K` on this very checkpoint produces **5.39 bpw**, not 2.6, with
    // `WARNING: 144 of 290 tensor(s) required fallback quantization`: qwen2.5-0.5B's k = 896 is not
    // a multiple of Q2_K's 256-weight superblock, so most of its matrices cannot be 2-bit at all and
    // llama.cpp silently keeps them wide. That mixture measures f16 PPL 3.7832 → 4.3517 (+15 %) on
    // the same text — usable, because it is not really two bits.
    //
    // Our per-32 chart DOES fit at k = 896 (28 blocks), so uniform 2-bit is reachable here, and
    // `[Q2-CARRIER]` measured what reaching it costs: the model. The fitted packer got the block to
    // the Lloyd–Max bound (0.316 relative residual against the ~0.343 optimum for a 2-bit scalar
    // quantizer on Gaussian data) and it is STILL 11.60 bits/token — so this is not a packer defect
    // any more, it is the bit budget. The fix is the one llama.cpp already ships: spend the bits
    // where the model is sensitive.
    //
    // The recipe itself is `q2_keep_set` — ONE definition, shared with `load_model`'s `Carrier::Q2`,
    // because two loaders reading one flag name into two different recipes is the other half of the
    // collision `[Q2-FIX]` left open. (`down,lm` was tried first and is NOT enough: `lm` is tied to
    // `embed` here, so it names nothing and the recipe collapses to `down` alone at 7.41.)
    let q2_keep = q2_keep_set();
    let pack_lean_named = |parts: &[Vec<f32>], k: usize, keep_cpu: bool, name: &str| -> Proj {
        let w: Vec<f32> = parts.concat();
        let m = w.len() / k;
        let wide = q2_keep.iter().any(|s| s == name);
        let mut p = match (q2 && !keep_cpu && !wide, q2sb_enabled()) {
            // SERVEFOLD_Q2SB picks the superblock chart for the same tensors SERVEFOLD_Q2 selects —
            // one dial over, so the two 2-bit carriers are A/B-able on one binary and one checkpoint.
            (true, true) => tern3_pack_q2sb_naive(&w, m, k),
            (true, false) => tern3_pack_q2_naive(&w, m, k),
            _ => tern3_pack_naive(&w, m, k),
        };
        // ONE shedder, shared with `load_model_tern3` (see `shed_dead_faces`): `keep_cpu` is the embed
        // gather's mirror, and the GPU face question is `gpu_face_wanted()`, which — unlike the
        // `SERVEFOLD_GPU_FACE`/`SERVEFOLD_PREFILL_GPU` pair this used to read — also names
        // `SERVEFOLD_GPU` and `SERVEFOLD_PREFILL_STACK`, the two dials that consume the face without
        // ever having been asked about here.
        shed_dead_faces(&mut p, keep_cpu);
        // `words`/`dm` are the GPU/portable face; `rowq`/`dfr`/`lofr` are the AVX2 CPU face. Dropping
        // the GPU face unconditionally made this loader CPU-ONLY — and since the non-lean path peaks
        // at ~48 GB for an 8B (thrashes swap here), that left the GPU decode with NO way to load an
        // 8B at all. It failed silently in the worst way: the upload pushed empty buffers, every GPU
        // logit came back 0.0000, and the decode still reported a (meaningless) 867.5 tok/s. Only the
        // argmax gate caught it. SERVEFOLD_GPU_FACE keeps the GPU face resident (~6.6 GB at 8B, vs the
        // 48 GB the non-lean path needs) so `simt_decode` can run the rungs the CPU path already can.
        // `SERVEFOLD_PREFILL_GPU` implies the face too: the GPU prefill reads the SAME `words`/`dm`
        // chart, so dropping it here would hand `GpuPrefill::new` an empty upload — the identical
        // trap, one dial over. MEASURED cost at qwen2.5-0.5B: the 97 projection charts are 313 MB
        // (81 MB of it the lm head), against ~6.6 GB at 8B by the same 4-bits-plus-scales arithmetic.
        p
    };
    let t0 = std::time::Instant::now();
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");
        let f = |sh: &mut Shards, suf: &str| f32_vec(&sh.get(&format!("{p}{suf}")));
        let qkv = pack_lean_named(
            &[
                f(&mut sh, "self_attn.q_proj.weight"),
                f(&mut sh, "self_attn.k_proj.weight"),
                f(&mut sh, "self_attn.v_proj.weight"),
            ],
            cfg.hidden,
            false,
            "qkv",
        );
        let qkv_bias = cfg.has_bias.then(|| {
            let mut b = f(&mut sh, "self_attn.q_proj.bias");
            b.extend(f(&mut sh, "self_attn.k_proj.bias"));
            b.extend(f(&mut sh, "self_attn.v_proj.bias"));
            b
        });
        let o = pack_lean_named(
            &[f(&mut sh, "self_attn.o_proj.weight")],
            cfg.nh * cfg.hd,
            false,
            "o",
        );
        let gateup = pack_lean_named(
            &[
                f(&mut sh, "mlp.gate_proj.weight"),
                f(&mut sh, "mlp.up_proj.weight"),
            ],
            cfg.hidden,
            false,
            "gateup",
        );
        let down = pack_lean_named(
            &[f(&mut sh, "mlp.down_proj.weight")],
            cfg.dff,
            false,
            "down",
        );
        layers.push(LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: cfg.dff,
            qkv,
            qkv_bias,
            o,
            gateup,
            down,
            ln1: f(&mut sh, "input_layernorm.weight"),
            ln2: f(&mut sh, "post_attention_layernorm.weight"),
            q_norm: cfg
                .has_qk_norm
                .then(|| f(&mut sh, "self_attn.q_norm.weight")),
            k_norm: cfg
                .has_qk_norm
                .then(|| f(&mut sh, "self_attn.k_norm.weight")),
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
        });
    }
    let embed = pack_lean_named(
        &[f32_vec(&sh.get("model.embed_tokens.weight"))],
        cfg.hidden,
        true,
        "embed",
    ); // gather ⇒ keep mirror
    let lm = (!tied).then(|| {
        pack_lean_named(
            &[f32_vec(&sh.get("lm_head.weight"))],
            cfg.hidden,
            false,
            "lm",
        )
    });
    let final_norm = f32_vec(&sh.get("model.norm.weight"));
    eprintln!(
        "tern3-lean: streamed {} matrices ({} ms)",
        cfg.layers * 4 + 2,
        t0.elapsed().as_millis()
    );
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
    }
}

/// Load a Bonsai-style NATIVE ternary llama (deepgrove/Bonsai: each weight is trits `.weight` + per-row
/// `.scales`; embed/lm_head are full bf16). Served EXACTLY at 2-bit via `bonsai_q2_proj` (no requant) —
/// the reference native-ternary model for our own training. Standard llama forward (no qk-norm, no bias).
/// Each packed tensor drops its f32 mirror as it is built (see the `q2` closure): peak RSS 3404.0 → 1743.4
/// MB at Bonsai-0.5B (−1660.6 MB, −48.8%), logit stream bit-identical (FNV-1a over every logit's bits,
/// 8 steps: `0x0edc7ca649e0da35` both sides).
pub fn load_model_bonsai(dir: &str) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);
    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: json_num(&cfg_s, "num_hidden_layers").unwrap() as usize,
        nh,
        nkv: json_num(&cfg_s, "num_key_value_heads").unwrap() as usize,
        hd: json_num(&cfg_s, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(hidden / nh),
        dff: json_num(&cfg_s, "intermediate_size").unwrap() as usize,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-5) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e4) as f32,
        has_bias: false,
        has_qk_norm: false,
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
    };
    // concat trits + scales across the named ternary weight matrices (all sharing `k`) → one q2 Proj,
    // then DROP the f32 mirror — the same `keep_cpu` distinction `load_model_tern3_lean` draws, which
    // this loader never had. `q2_chart` always materializes `cpu = d·code + lo` at 4 B/weight (1660.9 MB
    // here, 48.8% of the loader's 3404 MB peak RSS), and `cpu_matvec_f32_with` can never reach it: the
    // mirror fallback is gated on `rowq.is_empty() && rowq2.is_empty()`, and every Proj built here has
    // `rowq2` populated. `cpu_matmat_f32` gates the same way. The ONLY reader of `Proj.cpu` left in the
    // forward is the embed GATHER (`m.embed.cpu[tok·hidden..]`) — and embed does not come through here;
    // it is built by `full` below and keeps its mirror. The lm head is `rowh` (f16) with no mirror at all.
    // Dropping it is therefore bit-exact on the logits, not an approximation. `bonsai_q2_proj` itself
    // still builds the mirror: examples/bonsai_pack reads it as the reference face of the chart.
    let q2 = |sh: &mut Shards, bases: &[String], k: usize| -> Proj {
        let (mut trits, mut scales) = (Vec::new(), Vec::new());
        for b in bases {
            trits.extend(f32_vec(&sh.get(&format!("{b}.weight"))));
            scales.extend(f32_vec(&sh.get(&format!("{b}.scales"))));
        }
        let m = trits.len() / k;
        let mut p = if q2sb_enabled() {
            bonsai_q2sb_proj(&trits, &scales, m, k)
        } else {
            bonsai_q2_proj(&trits, &scales, m, k)
        };
        p.cpu = Vec::new();
        p
    };
    let full = |cpu: Vec<f32>, m: usize, k: usize| -> Proj {
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            words: vec![],
            dm: vec![],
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
            cpu,
            m,
            k,
            planes: vec![],
        }
    };
    let t0 = std::time::Instant::now();
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");
        let attn = format!("{p}self_attn.");
        let mlp = format!("{p}mlp.");
        let qkv = q2(
            &mut sh,
            &[
                format!("{attn}q_proj"),
                format!("{attn}k_proj"),
                format!("{attn}v_proj"),
            ],
            cfg.hidden,
        );
        let o = q2(&mut sh, &[format!("{attn}o_proj")], cfg.nh * cfg.hd);
        let gateup = q2(
            &mut sh,
            &[format!("{mlp}gate_proj"), format!("{mlp}up_proj")],
            cfg.hidden,
        );
        let down = q2(&mut sh, &[format!("{mlp}down_proj")], cfg.dff);
        layers.push(LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: cfg.dff,
            qkv,
            qkv_bias: None,
            o,
            gateup,
            down,
            ln1: f32_vec(&sh.get(&format!("{p}input_layernorm.weight"))),
            ln2: f32_vec(&sh.get(&format!("{p}post_attention_layernorm.weight"))),
            q_norm: None,
            k_norm: None,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
        });
    }
    // **embed and lm_head get a GPU chart too, beside their CPU faces.** A native-ternary
    // checkpoint keeps these at full precision BY DESIGN (Bonsai bf16 here, BitNet the same), so
    // they are NOT ternary and must not be forced into the layers' 2-bit chart. They are packed
    // Q4 — 16 levels, the carrier the Qwen path gates 6/6 exact on — and the decode now reads a
    // per-projection carrier so ternary layers and a Q4 head coexist. Without this the GPU path
    // uploaded empty `words` and served <unk> at a flattering 1290 tok/s.
    // bf16 round-trip is exact: the source IS bf16, so the low 16 mantissa bits are already zero.
    let to_bf16 =
        |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| (x.to_bits() >> 16) as u16).collect() };
    let ev = f32_vec(&sh.get("model.embed_tokens.weight"));
    let mut embed = full(ev.clone(), cfg.vocab, cfg.hidden);
    {
        let eb = to_bf16(&ev);
        let ec = pack_proj(Carrier::Q4, &[&eb[..]], cfg.hidden, false);
        embed.words = ec.words;
        embed.dm = ec.dm;
    }
    // lm_head serves on the FIRST-CLASS f16 row chart (`rowh` + the cvtph/FMA kernel), not the f32
    // reference mirror the old path dispatched (2 B/weight vs 4, and the mirror stays a pure
    // reference face). No mirror kept — nothing gathers from the head. bf16→f16 is exact in range.
    let lm = Some({
        let lv = f32_vec(&sh.get("lm_head.weight"));
        let mut p = f16_row_proj(&lv, cfg.vocab, cfg.hidden, false);
        let lb = to_bf16(&lv);
        let lc = pack_proj(Carrier::Q4, &[&lb[..]], cfg.hidden, false);
        p.words = lc.words;
        p.dm = lc.dm;
        p
    });
    let final_norm = f32_vec(&sh.get("model.norm.weight"));
    eprintln!(
        "bonsai: loaded {} ternary matrices + embed/lm ({} ms)",
        cfg.layers * 4,
        t0.elapsed().as_millis()
    );
    Model {
        cfg,
        layers,
        embed,
        lm,
        final_norm,
    }
}

/// Rebuild a model, replacing every weight matrix by `pack(w, m, k, gram)` (its GPTQ requantization
/// over its own calibration Gram). Norms/biases pass through. The 4·layers + embed/lm matrices are
/// independent — fanned across cores (the per-matrix O(n³) factorization is the cost).
pub fn quantize<P>(m16: &Model, g: &Grams, pack: P) -> Model
where
    P: Fn(&[f32], usize, usize, &[f64]) -> Proj + Sync,
{
    let layers: Vec<LayerW> = m16
        .layers
        .iter()
        .enumerate()
        .map(|(l, lw)| LayerW {
            qa: lw.qa.clone(),
            qb: lw.qb.clone(),
            kva: lw.kva.clone(),
            kvb: lw.kvb.clone(),
            qa_ln: lw.qa_ln.clone(),
            kva_ln: lw.kva_ln.clone(),
            dff: lw.dff,
            qkv: pack(&lw.qkv.cpu, lw.qkv.m, lw.qkv.k, &g.qkv[l]),
            qkv_bias: lw.qkv_bias.clone(),
            o: pack(&lw.o.cpu, lw.o.m, lw.o.k, &g.o[l]),
            gateup: pack(&lw.gateup.cpu, lw.gateup.m, lw.gateup.k, &g.gateup[l]),
            down: pack(&lw.down.cpu, lw.down.m, lw.down.k, &g.down[l]),
            ln1: lw.ln1.clone(),
            ln2: lw.ln2.clone(),
            q_norm: lw.q_norm.clone(),
            k_norm: lw.k_norm.clone(),
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
        })
        .collect();
    // serial (was rayon::join) — no rayon in the model path; `pack` may use the hashtrinity pool
    // internally, and nesting a pool dispatch would deadlock the single-batch dispatcher.
    let embed = pack(&m16.embed.cpu, m16.embed.m, m16.embed.k, &g.lm);
    let lm = m16.lm.as_ref().map(|p| pack(&p.cpu, p.m, p.k, &g.lm));
    Model {
        cfg: m16.cfg.clone(),
        layers,
        embed,
        lm,
        final_norm: m16.final_norm.clone(),
    }
}

/// Load and quantize a model with GPTQ error-feedback into a GPU carrier chart (`q8`/`q4`/`q2`) —
/// the 4-bit path. Calibrated on `ncalib` tokens over the f16 weights.
pub fn load_model_gptq(dir: &str, carrier: Carrier, ncalib: usize, mirror: bool) -> Model {
    assert!(
        carrier.is_chart(),
        "GPTQ targets a chart carrier (q8/q4/q2); f16 has no chart"
    );
    let m16 = load_model(dir, Carrier::F16, true);
    let t0 = std::time::Instant::now();
    let g = calibrate(&m16, ncalib);
    eprintln!(
        "gptq: calibrated {ncalib} tokens ({} ms); quantizing to {} ...",
        t0.elapsed().as_millis(),
        carrier.name()
    );
    let t1 = std::time::Instant::now();
    let model = quantize(&m16, &g, |w, m, k, gram| {
        gptq_pack(carrier, w, m, k, gram, mirror)
    });
    eprintln!("gptq: quantized ({} ms)", t1.elapsed().as_millis());
    model
}

/// **Load a Qwen3.5/3.8 hybrid checkpoint** — 3 gated-delta-net layers to every 1 full attention.
///
/// The layer KIND is read off the checkpoint (does `linear_attn.in_proj_qkv` exist?), never
/// computed from `full_attention_interval`. Same rule as the MoE dialect detection: a config key
/// that disagrees with the tensors loses.
///
/// Prefix is `model.language_model.` — these are vision-language checkpoints, and `model.visual.*`
/// is skipped because text serving does not read it.
///
/// **`A_log` is not `ssm_a`.** HF stores `A_log`; the forward needs `−exp(A_log)`, which is what
/// llama.cpp bakes into its `ssm_a` at conversion. Verified against the 27B GGUF, whose `ssm_a` is
/// all-negative with `log(−a)` landing on clean bf16 values. Loading `A_log` raw would flip the
/// decay from a contraction into a divergence.
/// **Qwen3.5 RMSNorm gains are stored as `w` and used as `1 + w`** — the Gemma convention. llama.cpp
/// bakes the `+1` at GGUF conversion; reading the HF tensor raw makes every norm ~5x too small and
/// the model becomes an identity map that predicts the token it was just given.
///
/// Verified per tensor against the converted GGUF, because the rule has an EXCEPTION: `attn_norm`,
/// `post_attention_norm`, `attn_q_norm`, `attn_k_norm` and the final `output_norm` all take the
/// `+1`, and the delta-net's internal `ssm_norm` does NOT — it matches the HF tensor exactly.
fn norm_plus_one(mut v: Vec<f32>) -> Vec<f32> {
    for x in v.iter_mut() {
        *x += 1.0;
    }
    v
}

pub fn load_model_qwen35(dir: &str, carrier: Carrier, mirror: bool) -> Model {
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let mut sh = Shards::open(dir);
    let p0 = "model.language_model.";

    let hidden = json_num(&cfg_s, "hidden_size").unwrap() as usize;
    let nh = json_num(&cfg_s, "num_attention_heads").unwrap() as usize;
    let hd = json_num(&cfg_s, "head_dim").unwrap_or((hidden / nh) as f64) as usize;
    let layers = json_num(&cfg_s, "num_hidden_layers").unwrap() as usize;
    let prf = json_num(&cfg_s, "partial_rotary_factor").unwrap_or(1.0);

    let dncfg = DeltaNetCfg {
        head_dim: json_num(&cfg_s, "linear_key_head_dim").unwrap_or(128.0) as usize,
        n_k_heads: json_num(&cfg_s, "linear_num_key_heads").unwrap_or(16.0) as usize,
        n_v_heads: json_num(&cfg_s, "linear_num_value_heads").unwrap_or(16.0) as usize,
        d_conv: json_num(&cfg_s, "linear_conv_kernel_dim").unwrap_or(4.0) as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
    };

    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers,
        nh,
        nkv: json_num(&cfg_s, "num_key_value_heads").unwrap() as usize,
        hd,
        dff: json_num(&cfg_s, "intermediate_size").unwrap() as usize,
        vocab: json_num(&cfg_s, "vocab_size").unwrap() as usize,
        eps: json_num(&cfg_s, "rms_norm_eps").unwrap_or(1e-6) as f32,
        theta: json_num(&cfg_s, "rope_theta").unwrap_or(1e7) as f32,
        has_bias: false,
        has_qk_norm: true,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: Some(dncfg),
        full_attn_interval: json_num(&cfg_s, "full_attention_interval").unwrap_or(4.0) as usize,
        attn_gate: json_bool(&cfg_s, "attn_output_gate").unwrap_or(false),
        rope_dims: ((hd as f64) * prf) as usize,
    };

    // Every projection below packs through `pack_proj_codebook`: with `SERVEFOLD_CODEBOOK_BITS`
    // set it fits the Lloyd codebook face from the same sources and releases the chart it
    // replaces. Two exemptions are deliberate: the embed (a GATHER out of the f32 mirror, not a
    // matvec — a carrier face would be dead weight and a lying `served_bytes`), and the dial's
    // experts-only rule in the MoE loader (routed experts only).
    let keep = q2_keep_set();
    let mut lws = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("{p0}layers.{l}.");
        let recurrent = sh.has(&format!("{p}linear_attn.in_proj_qkv.weight"));

        let (mut qkv, mut o) = (Proj::empty(), Proj::empty());
        let (mut q_norm, mut k_norm) = (None, None);
        let mut dn = None;

        if recurrent {
            let g = |sh: &mut Shards, n: &str| sh.get(&format!("{p}linear_attn.{n}"));
            let t = g(&mut sh, "in_proj_qkv.weight");
            let qkvp =
                pack_proj_codebook(carrier_of(carrier, "qkv", &keep), &[&t], cfg.hidden, mirror);
            drop(t);
            let t = g(&mut sh, "in_proj_z.weight");
            let z =
                pack_proj_codebook(carrier_of(carrier, "qkv", &keep), &[&t], cfg.hidden, mirror);
            drop(t);
            let t = g(&mut sh, "in_proj_b.weight");
            let beta =
                pack_proj_codebook(carrier_of(carrier, "qkv", &keep), &[&t], cfg.hidden, mirror);
            drop(t);
            let t = g(&mut sh, "in_proj_a.weight");
            let alpha =
                pack_proj_codebook(carrier_of(carrier, "qkv", &keep), &[&t], cfg.hidden, mirror);
            drop(t);
            let t = g(&mut sh, "out_proj.weight");
            let out = pack_proj_codebook(
                carrier_of(carrier, "o", &keep),
                &[&t],
                dncfg.value_dim(),
                mirror,
            );
            drop(t);
            // These five are stored F32 in the HF checkpoint while the projections are BF16, so
            // they go through `get_f32`, which accepts either. `sh.get` asserts BF16 and would
            // reject A_log outright.
            let gf = |sh: &mut Shards, n: &str| sh.get_f32(&format!("{p}linear_attn.{n}"));
            // `−exp(A_log)`, not `A_log`. See this function's doc block.
            let a_log = gf(&mut sh, "A_log");
            dn = Some(DeltaNetW {
                qkv: qkvp,
                z,
                beta,
                alpha,
                out,
                conv1d: gf(&mut sh, "conv1d.weight"),
                dt_bias: gf(&mut sh, "dt_bias"),
                a: a_log.iter().map(|v| -v.exp()).collect(),
                // NOT `+1` — the one norm in this architecture that is used as stored
                norm: gf(&mut sh, "norm.weight"),
            });
        } else {
            let mut g = |suf: &str| sh.get(&format!("{p}self_attn.{suf}"));
            let (qw, kw, vw) = (g("q_proj.weight"), g("k_proj.weight"), g("v_proj.weight"));
            qkv = pack_proj_codebook(
                carrier_of(carrier, "qkv", &keep),
                &[&qw, &kw, &vw],
                cfg.hidden,
                mirror,
            );
            drop((qw, kw, vw));
            let ow = sh.get(&format!("{p}self_attn.o_proj.weight"));
            o = pack_proj_codebook(
                carrier_of(carrier, "o", &keep),
                &[&ow],
                cfg.nh * cfg.hd,
                mirror,
            );
            drop(ow);
            q_norm = Some(norm_plus_one(
                sh.get_f32(&format!("{p}self_attn.q_norm.weight")),
            ));
            k_norm = Some(norm_plus_one(
                sh.get_f32(&format!("{p}self_attn.k_norm.weight")),
            ));
        }

        let (gw, uw) = (
            sh.get(&format!("{p}mlp.gate_proj.weight")),
            sh.get(&format!("{p}mlp.up_proj.weight")),
        );
        let gateup = pack_proj_codebook(
            carrier_of(carrier, "gateup", &keep),
            &[&gw, &uw],
            cfg.hidden,
            mirror,
        );
        drop((gw, uw));
        let dw = sh.get(&format!("{p}mlp.down_proj.weight"));
        let down = pack_proj_codebook(carrier_of(carrier, "down", &keep), &[&dw], cfg.dff, mirror);
        drop(dw);

        let mut lw = LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: cfg.dff,
            qkv,
            qkv_bias: None,
            o,
            gateup,
            down,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn,
            ln1: norm_plus_one(sh.get_f32(&format!("{p}input_layernorm.weight"))),
            ln2: norm_plus_one(sh.get_f32(&format!("{p}post_attention_layernorm.weight"))),
            q_norm,
            k_norm,
        };
        shed_layer(&mut lw, mirror);
        lws.push(lw);
        if l % 4 == 0 {
            eprintln!(
                "[qwen35-load] layer {l}/{} ({})",
                cfg.layers,
                if recurrent { "delta-net" } else { "attention" }
            );
        }
    }

    let et = sh.get(&format!("{p0}embed_tokens.weight"));
    let mut embed = pack_proj(
        carrier_of(carrier, "embed", &keep),
        &[&et],
        cfg.hidden,
        true, // the embed forward is a gather out of the f32 mirror
    );
    shed_dead_faces(&mut embed, true);
    drop(et);
    let lm = sh.has("lm_head.weight").then(|| {
        let t = sh.get("lm_head.weight");
        let mut q = pack_proj_codebook(carrier_of(carrier, "lm", &keep), &[&t], cfg.hidden, mirror);
        shed_dead_faces(&mut q, false);
        q
    });
    let final_norm = norm_plus_one(sh.get_f32(&format!("{p0}norm.weight")));
    Model {
        cfg,
        layers: lws,
        embed,
        lm,
        final_norm,
    }
}

/// **Load a Qwen3.5/3.8 hybrid model from a GGUF.**
///
/// The point is to reuse llama.cpp's / unsloth's quantisation rather than re-deriving it: their
/// mixed per-tensor recipes are measurably better than ours below ~5 bpw
/// (`results/qwen35-carriers.md`), and the weights are already on disk.
///
/// **Three conventions differ from the HF checkpoint, and all three are silent if missed.** They
/// are the same three `load_model_qwen35` documents from the other side:
///
/// * **norm gains already carry the `+1`** — the GGUF converter baked it in, so applying
///   `norm_plus_one` here would double it. `ssm_norm` is the exception on BOTH sides: no `+1`
///   anywhere.
/// * **`ssm_a` is already `−exp(A_log)`** — negating/exponentiating again flips the decay.
/// * **`ssm_conv1d` is TAP-major** `[d_conv, conv_dim]` where HF is channel-major
///   `[conv_dim, 1, d_conv]`. `DeltaNetW::conv1d` is canonically channel-major, so this transposes.
///
/// Shapes are `[ne0, ne1] = [k, m]`, reversed from HF's `[m, k]` — but the MEMORY order is the
/// same, so a dequantised block feeds the packer directly.
pub fn load_model_qwen35_gguf(path: &str, carrier: Carrier, mirror: bool) -> Model {
    use crate::serve::gguf::Gguf;
    let g = Gguf::open(path).expect("gguf open");
    let a = g.arch().to_string();
    assert!(
        a == "qwen35" || a == "qwen35moe",
        "load_model_qwen35_gguf on arch {a}"
    );
    // Before a single tensor is read: a mirror carrier at 27 B is 109 GB and takes the machine
    // down, not just the load. See `assert_mirror_fits`.
    assert_mirror_fits(
        carrier,
        g.tensors.iter().map(|t| t.n_elements()).sum::<u64>(),
        path,
    );
    let mi = |k: &str| g.meta_i64(&format!("{a}.{k}"));
    let hidden = mi("embedding_length").unwrap() as usize;
    let nh = mi("attention.head_count").unwrap() as usize;
    let hd = mi("attention.key_length").unwrap_or((hidden / nh) as i64) as usize;
    // block_count includes the MTP block; the trunk is what has an attn_norm
    let blocks = mi("block_count").unwrap() as usize;
    let nextn = mi("nextn_predict_layers").unwrap_or(0) as usize;
    let layers = blocks - nextn;

    let dncfg = DeltaNetCfg {
        head_dim: mi("ssm.state_size").unwrap_or(128) as usize,
        n_k_heads: mi("ssm.group_count").unwrap_or(16) as usize,
        n_v_heads: mi("ssm.time_step_rank").unwrap_or(16) as usize,
        d_conv: mi("ssm.conv_kernel").unwrap_or(4) as usize,
        eps: g
            .meta_f64(&format!("{a}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32,
    };

    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers,
        nh,
        nkv: mi("attention.head_count_kv").unwrap() as usize,
        hd,
        dff: mi("feed_forward_length").unwrap() as usize,
        vocab: 0, // filled from the embedding's own row count below
        eps: dncfg.eps,
        theta: g.meta_f64(&format!("{a}.rope.freq_base")).unwrap_or(1e7) as f32,
        has_bias: false,
        has_qk_norm: true,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: Some(dncfg),
        full_attn_interval: mi("full_attention_interval").unwrap_or(4) as usize,
        attn_gate: true,
        rope_dims: mi("rope.dimension_count").unwrap_or(hd as i64) as usize,
    };
    let mut cfg = cfg;

    // A dequantised GGUF block is f32, and it goes into the packer AS f32 (`pack_proj_f32`). The
    // owed entry point, now built: this used to round to bf16 first — 7 explicit mantissa bits
    // against a `Q8_0` value's ~17 — which put a lossy step BEFORE the carrier did its own work.
    // MEASURED, and the size of the win depends entirely on the carrier that follows, which is the
    // finding: at `Carrier::F16` the bf16 step is almost free (worst correlation against
    // llama.cpp's own logits over the same 13 token ids 0.99954 → 0.99955, 13/13 argmax either
    // way), because f16's 10 mantissa bits are the binding constraint two roundings later. At
    // `Carrier::F32` it is the WHOLE error: the pack is now the exact `Q8_0` dequant.
    // `results/qwen35-f32-carrier.md`.
    let deq =
        |g: &Gguf, n: &str| -> Vec<f32> { g.dequant(n).unwrap_or_else(|e| panic!("{n}: {e}")) };

    let keep = q2_keep_set();
    let mut lws = Vec::with_capacity(layers);
    for l in 0..layers {
        let p = format!("blk.{l}.");
        let recurrent = g.tensor(&format!("{p}ssm_out.weight")).is_some();
        let (mut qkv, mut o) = (Proj::empty(), Proj::empty());
        let (mut q_norm, mut k_norm) = (None, None);
        let mut dn = None;

        if recurrent {
            let pk = |n: &str, k: usize, role: &str| {
                pack_proj_f32(carrier_of(carrier, role, &keep), &[&deq(&g, n)], k, mirror)
            };
            // conv1d needs NO transpose, contrary to what an earlier draft of this comment said.
            // ggml's `ne[0]` is the FASTEST-varying dimension, and llama.cpp builds this tensor as
            // `{ d_conv, conv_dim }` — so each channel's `d_conv` taps are contiguous, which is
            // channel-major, the same order HF's `[conv_dim, 1, d_conv]` gives. Reading the shape
            // `[4, 6144]` as row-major "4 rows of 6144" is the trap; it is 6144 groups of 4.
            let conv = deq(&g, &format!("{p}ssm_conv1d.weight"));
            dn = Some(DeltaNetW {
                qkv: pk(&format!("{p}attn_qkv.weight"), hidden, "qkv"),
                z: pk(&format!("{p}attn_gate.weight"), hidden, "qkv"),
                beta: pk(&format!("{p}ssm_beta.weight"), hidden, "qkv"),
                alpha: pk(&format!("{p}ssm_alpha.weight"), hidden, "qkv"),
                out: pk(&format!("{p}ssm_out.weight"), dncfg.value_dim(), "o"),
                conv1d: conv,
                dt_bias: deq(&g, &format!("{p}ssm_dt.bias")),
                // already -exp(A_log): use as stored
                a: deq(&g, &format!("{p}ssm_a")),
                norm: deq(&g, &format!("{p}ssm_norm.weight")),
            });
        } else {
            let (qw, kw, vw) = (
                deq(&g, &format!("{p}attn_q.weight")),
                deq(&g, &format!("{p}attn_k.weight")),
                deq(&g, &format!("{p}attn_v.weight")),
            );
            qkv = pack_proj_f32(
                carrier_of(carrier, "qkv", &keep),
                &[&qw, &kw, &vw],
                hidden,
                mirror,
            );
            let ow = deq(&g, &format!("{p}attn_output.weight"));
            o = pack_proj_f32(carrier_of(carrier, "o", &keep), &[&ow], nh * hd, mirror);
            // GGUF norms already carry the +1
            q_norm = Some(deq(&g, &format!("{p}attn_q_norm.weight")));
            k_norm = Some(deq(&g, &format!("{p}attn_k_norm.weight")));
        }

        let (gw, uw) = (
            deq(&g, &format!("{p}ffn_gate.weight")),
            deq(&g, &format!("{p}ffn_up.weight")),
        );
        let gateup = pack_proj_f32(
            carrier_of(carrier, "gateup", &keep),
            &[&gw, &uw],
            hidden,
            mirror,
        );
        let dw = deq(&g, &format!("{p}ffn_down.weight"));
        let down = pack_proj_f32(carrier_of(carrier, "down", &keep), &[&dw], cfg.dff, mirror);

        let mut lw = LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: cfg.dff,
            qkv,
            qkv_bias: None,
            o,
            gateup,
            down,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn,
            ln1: deq(&g, &format!("{p}attn_norm.weight")),
            ln2: deq(&g, &format!("{p}post_attention_norm.weight")),
            q_norm,
            k_norm,
        };
        shed_layer(&mut lw, mirror);
        lws.push(lw);
        if l % 4 == 0 {
            eprintln!(
                "[gguf-load] layer {l}/{layers} ({})",
                if recurrent { "delta-net" } else { "attention" }
            );
        }
    }

    let et = deq(&g, "token_embd.weight");
    cfg.vocab = et.len() / hidden;
    let mut embed = pack_proj_f32(carrier_of(carrier, "embed", &keep), &[&et], hidden, true);
    shed_dead_faces(&mut embed, true);
    let lm = g.tensor("output.weight").map(|_| {
        let t = deq(&g, "output.weight");
        let mut q = pack_proj_f32(carrier_of(carrier, "lm", &keep), &[&t], hidden, mirror);
        shed_dead_faces(&mut q, false);
        q
    });
    let final_norm = deq(&g, "output_norm.weight");
    Model {
        cfg,
        layers: lws,
        embed,
        lm,
        final_norm,
    }
}

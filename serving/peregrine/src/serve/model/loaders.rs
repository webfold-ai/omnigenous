//! The MODEL LOADERS — safetensors -> packed `Model`, one per carrier recipe, plus the dead-face
//! shedder and the one predicate that says whether the GPU weight face is read at all.

use super::*;
use crate::serve::gguf::Gguf;
use nous::gpu::simt::Carrier;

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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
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
    if let Some(hc) = &mut lw.hc {
        for m in [&mut hc.attn, &mut hc.ffn] {
            shed_dead_faces(&mut m.up, keep_mirror);
            shed_dead_faces(&mut m.down_inject, keep_mirror);
        }
    }
    if let Some(ix) = &mut lw.idx {
        shed_dead_faces(&mut ix.q, keep_mirror);
        shed_dead_faces(&mut ix.k, keep_mirror);
    }
    if let Some(pl) = &mut lw.ple {
        shed_dead_faces(&mut pl.key, keep_mirror);
        shed_dead_faces(&mut pl.value, keep_mirror);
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
/// A GGUF file of architecture `qwen4exp`: the Qwen4 hybrid stack (hyper-connections, an
/// attention indexer, per-layer embeddings). Read from the file's `general.architecture`, so
/// `Engine::load` can route it to its own reader before the Qwen3.5 one, which asserts on it.
pub fn is_qwen4exp_gguf(path: &str) -> bool {
    path.ends_with(".gguf")
        && crate::serve::gguf::Gguf::open(path)
            .map(|g| g.arch() == "qwen4exp")
            .unwrap_or(false)
}

pub fn is_hybrid_checkpoint(path: &str) -> bool {
    if path.ends_with(".gguf") {
        return crate::serve::gguf::Gguf::open(path)
            .map(|g| matches!(g.arch(), "qwen35" | "qwen35moe" | "qwen4exp"))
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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
        let mut tier_table: Option<std::sync::Arc<TierTable>> = None;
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
                // Traffic from the caller — the process tally, or a `profile:<file>` tally —
                // uniform when the table does not name this layer; bytes from `chart_bytes` on
                // the carriers packed below, caps from the device budget
                // (`SERVEFOLD_MOE_TIER0_BYTES`, default [`DEVICE_TIER0_BYTES`]), the tier-1
                // budget and the unbounded disk tier. A refusal falls back to all-resident and
                // is logged, never swallowed — unreachable through this loader (disk is
                // unbounded), which is why the refusal itself is exercised on
                // `plan_expert_tiers` directly.
                if let Some(o) = tier_opts.as_ref() {
                    let per_expert = expert_plan_bytes(carrier, &keep, cfg.hidden, cfg.moe_dff);
                    let bytes = vec![per_expert; cfg.n_experts];
                    let traffic = tier_traffic_row(
                        o.traffic.as_ref(),
                        l,
                        cfg.layers,
                        cfg.n_experts,
                        per_expert,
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
                    tier_table = Some(std::sync::Arc::new(TierTable {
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
                        heads: route_heads_for_model(cfg.layers, cfg.n_experts),
                        profile: None,
                        decode_priority: std::sync::Mutex::new(None),
                        src: std::sync::Mutex::new(TierSource::Safetensors(
                            SafetensorsSource::open(dir),
                        )),
                        cache: std::sync::Mutex::new(TierCache::default()),
                    }))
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
                            slab: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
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

/// **One device-only qwen4 projection: the dense release's face group
/// ([`Proj::release_cpu_mirrors`]) plus the two faces the qwen4exp loader actually serves off.**
/// That release deliberately keeps `rowh` (the f16 row chart, the file-precision serving face)
/// and drops `rown` with the rest — right for the dense chain, wrong here twice over: on the
/// qwen4 device path BOTH are dead the moment `device_face` has built the device chart, and
/// `rown` is the face the hc mixers' seams read (which is why they are never handed here).
/// Returns the bytes freed.
fn release_qwen4_cpu_faces(p: &mut Proj) -> usize {
    let rowh = p.rowh.capacity() * 2;
    p.rowh = Vec::new();
    // The residual CPU streams a role chart can carry that `release_cpu_mirrors` leaves alone
    // (`rowq2s`/`dsb`, `dfr`/`lofr` — the two-level and dequant-scale faces): dead with `rowq`
    // gone, and not counted by it.
    let scales =
        p.rowq2s.capacity() + p.dsb.capacity() * 2 + p.dfr.capacity() * 2 + p.lofr.capacity() * 2;
    p.rowq2s = Vec::new();
    p.dsb = Vec::new();
    p.dfr = Vec::new();
    p.lofr = Vec::new();
    p.release_cpu_mirrors() + rowh + scales
}

/// **`SERVEFOLD_GPU_ONLY` on the qwen4 (hc) chain — release the CPU faces ONLY the device
/// reads.** The dense chain's [`Model::release_cpu_mirrors`] cannot run here: the host seams of
/// `GpuDecode::step_qwen4` read CPU faces on every token, so a blanket release would serve an
/// FFN that reads freed weights (`rowh` survives that release, `rown` and the experts' role
/// charts do not). This sheds the device-only roles through [`release_qwen4_cpu_faces`] and
/// keeps every seam-read role whole.
///
/// THE KEEP LIST, each entry named by the seam that reads it (`step_qwen4` is the truth; this
/// list restates it):
///
/// * `embed_raw` (the raw token rows — a `RawRows`, not a `Proj`) — the embedding gather
///   (`row_into`); `ple_table` likewise, `ple_step`'s streamed-from-disk gather.
/// * every `hc.attn.up` / `hc.attn.down_inject` / `hc.ffn.up` / `hc.ffn.down_inject` — the
///   `hc_mix` seams (the block's two mixes); the file-precision loader serves these off NATIVE
///   faces, which the dense release would drop.
/// * `lw.router` (+ `router_bias`, not a `Proj`) — the routed seam's `cpu_matvec`, the same f64
///   matvec `cpu_ffn` runs.
/// * `lw.shared_gate` — the shared expert's own sigmoid gate, read host-side per token.
/// * every RESIDENT expert's `gateup`/`down` row charts — the `routed_expert_weights` seam
///   (`cpu_expert_swiglu` on pool misses, and on every token when the VRAM pool is not armed).
///   Fetched on-disk experts live in the tier cache and are not touched.
/// * `lw.ple.key` / `lw.ple.value` — the `ple_step` seam's two matvecs.
/// * `head_hc` (`up` / `down_inject`) — the head seam: the mixer IS the final norm.
///
/// Everything else is device-only — the attention q/k/v/o, the QSA indexer's projections, the
/// delta-net projections and its depthwise conv, the shared expert's gateup/down pair (the host
/// reads only its device output; KEPT when `keep_shared_for_pool`, see below), the dense-FFN
/// pair on a block that has one, and the head's lm rows — and its CPU faces die the moment
/// `new_qwen4` has built the device chart. `words`/`dm` stay, the dense release's rule
/// (`carrier_of` decides a projection's carrier off their lengths); `planes` stays (tern3-only,
/// never filled here). The small f32 gains and biases (`q_norm`/`k_norm`, `dt_bias`, the norms)
/// stay too: bytes that do not move the number, named nowhere in the seam list, and cheap to be
/// wrong about in the safe direction.
///
/// `keep_shared_for_pool` — pass `vram_pool_enabled_from_env`. The pool arms at the FIRST
/// routed request — after this release — and the device chain's `shared_rides` ask then builds
/// the layer's shared set lazily (`gpu_pool`'s `build_shared` → the chain's `device_face`),
/// re-deriving the shared pair's device chart from its SERVED CPU face. Shedding that face
/// here left the conversion "a 1024x2048 projection carries no servable device face"
/// (`device_face`'s refusal) on the first routed request of every pool-on gpu-only serve — the
/// release and the pool's lazy ride disagreed about who owns the pair's face. So when the pool
/// may arm, the pair's served face is KEPT and nothing else: the file's own native `rown`
/// (Q5_K/Q6_K/Q8_0, 34/32 B per weight) or the f16 `rowh` (finer types, 2 B/weight) — on the
/// 35B's shapes 3·shared_dff·hidden weights a layer (the 4-layer medium fixture's measured
/// shed line: 13,369,344 B). Nothing else of the pair exists to keep — `pack_serve` fills no
/// `words`/`dm` chart and no rowq faces for shexp tensors — and a pool-off serve sheds as
/// before (the host reads only the pair's device output there). The pool-off contract is
/// pinned by `qwen4_gpu_only_release_keeps_seam_faces_and_sheds_device_only_faces` (it passes
/// `false`); the pool-on contract by
/// `qwen4_pool_arms_after_the_gpu_only_release_and_serves_the_first_request`.
///
/// Returns the bytes freed, per device-only role. Called from `engine.rs` after
/// `GpuDecode::new` has succeeded, under the flag; `fresh_decode_state` refuses the CPU reads
/// the release strands (cold/spinor/flat-store), the same statement the dense arm makes.
pub(crate) fn release_qwen4_device_only_faces(
    m: &mut Model,
    keep_shared_for_pool: bool,
) -> Vec<(&'static str, usize)> {
    let mut roles: Vec<(&'static str, usize)> = Vec::new();
    let mut attn = 0usize;
    let mut idx = 0usize;
    let mut dn = 0usize;
    let mut shared = 0usize;
    let mut dense_ffn = 0usize;
    for l in &mut m.layers {
        attn += release_qwen4_cpu_faces(&mut l.qkv);
        attn += release_qwen4_cpu_faces(&mut l.o);
        if let Some(ix) = l.idx.as_mut() {
            idx += release_qwen4_cpu_faces(&mut ix.q);
            idx += release_qwen4_cpu_faces(&mut ix.k);
        }
        if let Some(d) = l.dn.as_mut() {
            for p in [&mut d.qkv, &mut d.z, &mut d.beta, &mut d.alpha, &mut d.out] {
                dn += release_qwen4_cpu_faces(p);
            }
            // the depthwise conv runs on the device (`up_f32` at build time); the CPU forward
            // that streams it is refused under the flag
            dn += d.conv1d.capacity() * 4;
            d.conv1d = Vec::new();
        }
        if let Some(s) = l.shared.as_mut() {
            // THE POOL'S SHARED RIDE READS THE PAIR'S SERVED FACE BACK at the first routed
            // request (build_shared → device_face) — after this release ran. Keep the face
            // when the pool may arm; shed it for the pool-off path as before.
            if !keep_shared_for_pool {
                shared += release_qwen4_cpu_faces(&mut s.gateup);
                shared += release_qwen4_cpu_faces(&mut s.down);
            }
        }
        // empty on every qwen4exp block (`dff = 0` — no dense FFN); the release covers an hc
        // model that does carry one, whose pair uploads with the shared expert's
        dense_ffn += release_qwen4_cpu_faces(&mut l.gateup);
        dense_ffn += release_qwen4_cpu_faces(&mut l.down);
    }
    let mut head_lm = 0usize;
    if let Some(lm) = m.lm.as_mut() {
        head_lm += release_qwen4_cpu_faces(lm);
    }
    // the packed token mirror: empty on every qwen4exp load (the gather reads `embed_raw`),
    // released so a loader that fills both cannot strand a mirror the chain never reads
    let embed_mirror = release_qwen4_cpu_faces(&mut m.embed);
    for (role, b) in [
        ("attention", attn),
        ("qsa-indexer", idx),
        ("delta-net", dn),
        ("shared-expert", shared),
        ("dense-ffn", dense_ffn),
        ("lm-head", head_lm),
        ("embed-mirror", embed_mirror),
    ] {
        if b > 0 {
            roles.push((role, b));
        }
    }
    roles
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
        head_hc: src_head_hc,
        ple_table: src_ple_table,
        embed_raw: src_embed_raw,
    } = m16;
    let nlayers = src_layers.len();
    let layers: Vec<LayerW> = src_layers
        .into_iter()
        .enumerate()
        .map(|(l, lw)| LayerW {
            hc: lw.hc,
            idx: lw.idx,
            ple: lw.ple,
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
        head_hc: src_head_hc,
        ple_table: src_ple_table,
        embed_raw: src_embed_raw,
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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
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
        gate_sigmoid: false,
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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

/// The `Config` a `qwen35`/`qwen35moe` GGUF describes, read off its metadata keys exactly as
/// [`load_model_qwen35_gguf`] does — shared by the plain loader, the as-stored loader and the
/// forward's own control. `vocab` is 0 here; each loader fills it from the embedding's rows.
pub(crate) fn qwen35_gguf_config(g: &Gguf, a: &str) -> Config {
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
        gate_sigmoid: false,
    };

    Config {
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
        vocab: 0, // filled from the embedding's own row count by each loader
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
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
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
    let g = Gguf::open(path).expect("gguf open");
    let a = g.arch().to_string();
    assert!(
        a == "qwen35" || a == "qwen35moe",
        "load_model_qwen35_gguf on arch {a}"
    );
    // THE PRISMFOLD (Bonsai), Orca items 523 and 557: the PrismML GGUFs store most weights in a
    // rotated basis (`prism.hadamard.*`) as ternary PQ2_0 blocks. They are served AS STORED: every
    // folded tensor is kept as its own 34-byte blocks with the fold's contract (`Pq2AsStored`),
    // the dispatch applies the fold to the ACTIVATION (`HadamardFold::fold_activation`, on
    // apeiron's integer `fwht_fixed`, grouped for `ssm_out`) and the kernel reads the 2-bit codes
    // directly (`ternary_gemv`); the embedding row's inverse is the signed fold after the lookup.
    // No un-fold at load (it is test-only, the parity oracle), no requantization, no dense chart;
    // `carrier` is not consulted — the file's bytes ARE the carrier. That load is selected BY
    // NAME, through [`load_model_qwen35_as_stored_gguf`] (the `as-stored` carrier); this plain
    // loader refuses a folded file rather than serving it under another carrier silently — and
    // refuses it before any carrier arithmetic. An unrotated GGUF (no `prism.hadamard.version`)
    // takes the path it always did below.
    if let Some(fold) = HadamardFold::from_gguf(&g).unwrap_or_else(|e| panic!("{path}: {e}")) {
        panic!(
            "load_model_qwen35_gguf: {path} is a PrismML-folded GGUF (prism.hadamard {}): it is served as stored under the `as-stored` carrier, never as {carrier:?}",
            fold.version
        );
    }
    // Before a single tensor is read: a mirror carrier at 27 B is 109 GB and takes the machine
    // down, not just the load. See `assert_mirror_fits`.
    assert_mirror_fits(
        carrier,
        g.tensors.iter().map(|t| t.n_elements()).sum::<u64>(),
        path,
    );
    let mut cfg = qwen35_gguf_config(&g, &a);
    let hidden = cfg.hidden;
    let nh = cfg.nh;
    let hd = cfg.hd;
    let layers = cfg.layers;
    let dncfg = cfg.dn.expect("qwen35 is a hybrid architecture");

    // A dequantised GGUF block is f32, and it goes into the packer AS f32 (`pack_proj_f32`). The
    // owed entry point, now built: this used to round to bf16 first — 7 explicit mantissa bits
    // against a `Q8_0` value's ~17 — which put a lossy step BEFORE the carrier did its own work.
    // MEASURED, and the size of the win depends entirely on the carrier that follows, which is the
    // finding: at `Carrier::F16` the bf16 step is almost free (worst correlation against
    // llama.cpp's own logits over the same 13 token ids 0.99954 → 0.99955, 13/13 argmax either
    // way), because f16's 10 mantissa bits are the binding constraint two roundings later. At
    // `Carrier::F32` it is the WHOLE error: the pack is now the exact `Q8_0` dequant.
    // `results/qwen35-f32-carrier.md`.
    // A PrismML-folded file never reaches here: refused by name above (served as stored under
    // the `as-stored` carrier).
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
            hc: None,
            idx: None,
            ple: None,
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
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

/// **A folded (PrismML) qwen35 GGUF, served AS STORED** (Orca item 523; the compile-time lock is
/// PR #84's, Orca item 557).
///
/// **The as-stored load, selected BY NAME** (the `as-stored` carrier, Orca item 523): opens the
/// file, requires the PrismML fold contract (`prism.hadamard.*`) — a GGUF without it is refused
/// with its name and the reason, never served under another carrier — and requires every folded
/// tensor to be PQ2_0 ([`Pq2AsStored::from_gguf`] refuses any other type by name). The carrier
/// argument of the plain loaders does not reach here: the file's bytes ARE the carrier.
pub fn load_model_qwen35_as_stored_gguf(path: &str) -> Model {
    let g = Gguf::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let a = g.arch().to_string();
    assert!(
        a == "qwen35" || a == "qwen35moe",
        "load_model_qwen35_as_stored_gguf on arch {a}"
    );
    let fold = HadamardFold::from_gguf(&g)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .unwrap_or_else(|| {
            panic!(
                "carrier `as-stored` serves a PrismML-folded qwen35 GGUF (prism.hadamard.*) only: {path} carries no prism.hadamard contract"
            )
        });
    let cfg = qwen35_gguf_config(&g, &a);
    load_model_qwen35_as_stored(&g, &a, cfg, std::sync::Arc::new(fold), None)
}

/// Every projection the file folds (`prism.hadamard.weight_names`) is a [`Pq2AsStored`] face:
/// the tensor's own 34-byte blocks, verbatim, with the fold's contract. The forward is unchanged
/// — `cpu_matvec` on such a `Proj` folds the ACTIVATION and runs the direct ternary kernel — so
/// the fused projections the forward reads are the constituents' bytes back to back: `gateup` is
/// `ffn_gate` ++ `ffn_up`, an attention layer's `qkv` is `attn_q` ++ `attn_k` ++ `attn_v`. The GDN
/// `ssm_out` carries the grouped gather `(head_dim, n_k, rep)` of `prism.hadamard.gdn_v_grouped`.
/// `token_embd` is the inverse-listed tensor: its stored row's inverse is applied after the lookup
/// ([`Model::embed_row`]). The small float tensors — norms, the GDN's conv taps, decay, dt bias,
/// the F32 `ssm_beta`/`ssm_alpha` projections (not folded, not ternary) — are read as the plain
/// loader reads them; nothing else is dequantized, and `g.dequant` refuses a PQ2_0 tensor by name in
/// a release build anyway. Refused by name through [`Pq2AsStored::from_gguf`]: a folded tensor
/// that is not PQ2_0, not rank two, not a multiple of 128 wide.
///
/// `only` is the forward's own control (`cfg(test)`): load just those block indices (the config
/// still describes the whole file, so a `HybridState` sizes as it would for the full model). The
/// serving loader passes `None`.
pub(crate) fn load_model_qwen35_as_stored(
    g: &Gguf,
    a: &str,
    mut cfg: Config,
    fold: std::sync::Arc<HadamardFold>,
    only: Option<&[usize]>,
) -> Model {
    use crate::serve::gguf::GGML_TYPE_F32;
    use crate::serve::model::ternary_gemv::Pq2AsStored;
    let f32t = |n: &str| -> Vec<f32> {
        let t = g.tensor(n).unwrap_or_else(|| panic!("{n}: no such tensor"));
        assert_eq!(
            t.ggml_type, GGML_TYPE_F32,
            "{n}: ggml type {} is not F32 — the as-stored loader reads the small float tensors as stored",
            t.ggml_type
        );
        g.dequant(n).unwrap_or_else(|e| panic!("{n}: {e}"))
    };
    // a folded projection, or several of one input width back to back, as the serving face
    let pq = |names: &[&str], grouped: Option<(usize, usize, usize)>| -> Proj {
        Proj::pq2_as_stored(
            Pq2AsStored::from_gguf(g, fold.clone(), names, grouped)
                .unwrap_or_else(|e| panic!("{a}: {e}")),
        )
    };
    // an F32 tensor that is NOT folded, kept on the f32 mirror (its only face): the GDN's beta
    // and alpha projections, `[hidden, n_v_heads]`
    let f32proj = |n: &str, k: usize| -> Proj {
        let w = f32t(n);
        assert!(
            !fold.folds(n),
            "{n}: a folded tensor may not take the f32 mirror"
        );
        let mut p = Proj::empty();
        p.k = k;
        p.m = w.len() / k;
        p.cpu = w;
        p
    };
    let dncfg = cfg.dn.expect("qwen35 is hybrid");
    let grouped =
        (fold.gdn_v_grouped && dncfg.n_v_heads.is_multiple_of(dncfg.n_k_heads)).then(|| {
            (
                dncfg.head_dim,
                dncfg.n_k_heads,
                dncfg.n_v_heads / dncfg.n_k_heads,
            )
        });
    let (hidden, dff) = (cfg.hidden, cfg.dff);
    let which: Vec<usize> = only.map_or_else(|| (0..cfg.layers).collect(), <[usize]>::to_vec);
    let mut lws = Vec::with_capacity(which.len());
    for &l in &which {
        let p = format!("blk.{l}.");
        let recurrent = g.tensor(&format!("{p}ssm_out.weight")).is_some();
        let (mut qkv, mut o) = (Proj::empty(), Proj::empty());
        let (mut q_norm, mut k_norm) = (None, None);
        let mut dn = None;
        if recurrent {
            dn = Some(DeltaNetW {
                qkv: pq(&[&format!("{p}attn_qkv.weight")], None),
                z: pq(&[&format!("{p}attn_gate.weight")], None),
                beta: f32proj(&format!("{p}ssm_beta.weight"), hidden),
                alpha: f32proj(&format!("{p}ssm_alpha.weight"), hidden),
                out: pq(&[&format!("{p}ssm_out.weight")], grouped),
                conv1d: f32t(&format!("{p}ssm_conv1d.weight")),
                dt_bias: f32t(&format!("{p}ssm_dt.bias")),
                // already -exp(A_log): use as stored
                a: f32t(&format!("{p}ssm_a")),
                norm: f32t(&format!("{p}ssm_norm.weight")),
            });
        } else {
            qkv = pq(
                &[
                    &format!("{p}attn_q.weight"),
                    &format!("{p}attn_k.weight"),
                    &format!("{p}attn_v.weight"),
                ],
                None,
            );
            o = pq(&[&format!("{p}attn_output.weight")], None);
            // GGUF norms already carry the +1
            q_norm = Some(f32t(&format!("{p}attn_q_norm.weight")));
            k_norm = Some(f32t(&format!("{p}attn_k_norm.weight")));
        }
        let gateup = pq(
            &[&format!("{p}ffn_gate.weight"), &format!("{p}ffn_up.weight")],
            None,
        );
        let down = pq(&[&format!("{p}ffn_down.weight")], None);
        lws.push(LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff,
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
            hc: None,
            idx: None,
            ple: None,
            ln1: f32t(&format!("{p}attn_norm.weight")),
            ln2: f32t(&format!("{p}post_attention_norm.weight")),
            q_norm,
            k_norm,
        });
        if l % 4 == 0 {
            eprintln!(
                "[gguf-load] layer {l}/{} ({}, as stored)",
                cfg.layers,
                if recurrent { "delta-net" } else { "attention" }
            );
        }
    }
    let embed = Proj::pq2_as_stored(
        Pq2AsStored::from_gguf(g, fold.clone(), &["token_embd.weight"], None)
            .unwrap_or_else(|e| panic!("{a}: {e}")),
    );
    cfg.vocab = embed.m;
    assert_eq!(embed.k, hidden, "token_embd.weight width");
    // the untied head (version 1; the fold's loader refuses the tied one by name)
    let lm = g
        .tensor("output.weight")
        .map(|_| pq(&["output.weight"], None));
    let final_norm = f32t("output_norm.weight");
    Model {
        cfg,
        layers: lws,
        embed,
        lm,
        final_norm,
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

// ── QWEN4 (qwen4exp) ─────────────────────────────────────────────────────────────────────────────
//
// Reference: llama.cpp `src/models/qwen4exp.cpp`. The
// architecture is DeepSeek-V4-shaped: hyper-connections (4 parallel residual streams) instead of
// per-layer norms, a gated delta-net on every block but one in four, QSA (a pooled sparse indexer)
// on the attention quarter, MoE everywhere, one PLE n-gram hash block, and an MTP block.

/// **Load a Qwen4-35B-A3B hybrid (`qwen4exp`) from a GGUF — split or single-file.**
///
/// Streams: every tensor is seek-read off disk and packed immediately — the Q5_K/Q6_K/Q8_0
/// projections and the Q4_K gate/up experts straight from the file's own bytes (the native face,
/// the passthrough chart: nothing dequantized), the rest through [`Gguf::dequant`] /
/// [`Gguf::dequant_range`] on the one path that serves a chart or an f16 row; the one resident
/// bulk object is `token_embd` as [`RawRows`] (the file's own rows, read one at a time by the
/// forward's gather).
/// The PLE table does not load at all — 11.5 GB of rows for 16 gathers a token — and is read
/// per token through [`PleTable`]. The MTP block (`blk.<layers>.nextn.*`) is skipped: it is a
/// speculative-decoding draft, and serving it is not a load question.
///
/// **What the forward needs that the file stores fused:**
/// * `attn_qkv_gate [n_embd, 2·key_dim + 2·value_dim]` — qkv rows, then the z rows.
/// * `ssm_beta_alpha [n_embd, 2·dt_rank]` — beta rows, then the alpha rows.
/// * `hc_*_down_inject [hc_dim, hc_lr + hc]` — down rows, then the inject rows.
/// * `attn_q [n_embd, 2·hd·nh]` — `[q | gate]` interleaved per head (the `attn_gate` layout
///   `load_model_qwen35_gguf` already serves).
///
/// **Conventions carried over from the qwen35 GGUF loader, verified against this file:** norms
/// are read AS STORED (the converter folded `1 + w`); `ssm_a` is already `−exp(A_log)`; the
/// conv/ple conv tensors are CHANNEL-major (`ne = {d_conv, channels}`, tap fastest), which is
/// exactly what `DeltaNetW::conv1d` wants, so nothing transposes.
pub fn load_model_qwen4exp_gguf(path: &str, carrier: Carrier, mirror: bool) -> Model {
    load_model_qwen4exp_gguf_tiers(path, carrier, mirror, tier_opts_from_env())
}

pub fn load_model_qwen4exp_gguf_tiers(
    path: &str,
    carrier: Carrier,
    mirror: bool,
    tier_opts: Option<TierOpts>,
) -> Model {
    let env_prof = profile_path_from_env()
        .map(|p| WfProfile::load(&p).unwrap_or_else(|e| panic!("SERVEFOLD_PROFILE={p}: {e}")));
    load_model_qwen4exp_gguf_with_profile(path, carrier, mirror, tier_opts, env_prof.as_ref())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// **The chain's native face** (Orca item 700): the stored types this loader serves AS STORED on the
/// host - `Q5_K`/`Q6_K`/`Q8_0` through apeiron's exact `chart_native` row kernels, and `IQ4_XS`/
/// `IQ4_NL` through the nous iq4 carrier's row dot (`nous::engine::iq4_carrier::iq4_rows`, Orca
/// item 710: the owner law - the stored block is the carrier, no dequantizing step on the serving
/// path, so a serving build never reaches for the test-build oracle decoder or an f32 expansion).
/// A subset of the basis's [`crate::serve::gguf::BASIS_AS_STORED`]. ONE function, so the dense
/// pack, the expert loop and the tier fetch cannot drift apart, and the derivation test can hold
/// it to the basis.
pub(crate) fn chain_native_able(t: u32) -> bool {
    matches!(
        t,
        crate::serve::gguf::GGML_TYPE_Q5_K
            | crate::serve::gguf::GGML_TYPE_Q6_K
            | crate::serve::gguf::GGML_TYPE_Q8_0
            | crate::serve::gguf::GGML_TYPE_IQ4_XS
            | crate::serve::gguf::GGML_TYPE_IQ4_NL
    )
}

/// The two types the nous iq4 carrier serves (`iq4_rows`): the native face routes them to the
/// carrier's row dot instead of the `chart_native` kernels.
pub(crate) fn iq4_carrier_type(t: u32) -> bool {
    matches!(
        t,
        crate::serve::gguf::GGML_TYPE_IQ4_XS | crate::serve::gguf::GGML_TYPE_IQ4_NL
    )
}

/// The facts about a `qwen4exp` file the split pre-flight needs, as the loader derives them from the
/// header - kept apart from the loader so the rule is testable on a synthetic GGUF alone.
pub(crate) struct Qwen4Shape {
    /// The trunk layer count (`block_count` minus the nextn blocks).
    pub layers: usize,
    /// The header's `ple.layers`: the layers that carry the PLE module.
    pub ple_layers: Vec<usize>,
    /// The header's `attention.indexer.head_count`.
    pub idx_heads: usize,
    /// Whether the header declares `tie_word_embeddings` true (then the lm head is the embedding's).
    pub tie_head: bool,
    /// `Some(true)` / `Some(false)` when the header declares `expert_shared_feed_forward_length`
    /// above zero / zero; `None` when it names none.
    pub shared_declared: Option<bool>,
    /// Which trunk layers are recurrent (the delta-net arm).
    pub recurrent: Vec<bool>,
}

/// **THE SPLIT PRE-FLIGHT** (Orca item 710, fix round 1): every tensor the qwen4exp loader reads
/// for the trunk and the head, by name, over the parts that loaded; the rule the advisory split
/// rests on.
///
/// With every declared part loaded, the presence-gated families follow their markers as before:
/// the marker IS the file's own declaration. With a declared part MISSING the marker may be in
/// that part, so a marker's absence proves nothing: each gated family is then required by the
/// header's own declaration instead - the PLE module on every layer `ple.layers` names and its
/// table, the indexer on every attention layer when `attention.indexer.head_count` is above zero,
/// the shared expert unless `expert_shared_feed_forward_length` declares none, the lm head unless
/// `tie_word_embeddings` declares it tied - and an undeclared family's absent marker is itself
/// required, so its absence refuses by name. The split metadata is accounted against the loaded
/// parts first ([`Gguf::split_account`]): a header that names no count, or parts holding more
/// than it names, refuse. A deficit - tensors the metadata names that are in no loaded part - is
/// admitted ONLY once every tensor this loader reads is present, which leaves the skip list's
/// family ([`crate::serve::gguf::SPLIT_SKIP_LIST_INFIX`], the nextn/MTP block the loader never
/// reads) as the only one that can be absent; the admission is printed with its count. Any other
/// absence refuses by name, the absent tensors and the missing path in the message.
pub(crate) fn qwen4exp_split_preflight(g: &Gguf, shape: &Qwen4Shape) -> Result<(), String> {
    let short = !g.missing_splits.is_empty();
    let account = g.split_account()?;
    let has = |n: &str| g.tensor(n).is_some();
    // the gate: a missing part makes the header's declaration the requirement; a complete set
    // keeps the marker as the file's own word
    let gate = |declared: bool, marker: &str| -> bool {
        if short {
            declared
        } else {
            has(marker)
        }
    };
    let mut needed: Vec<String> = Vec::new();
    let mut ple_required = false;
    for l in 0..shape.layers {
        let p = format!("blk.{l}.");
        for nm in ["hc_attn", "hc_ffn"] {
            for s in ["norm.weight", "up.weight", "down_inject.weight"] {
                needed.push(format!("{p}{nm}_{s}"));
            }
        }
        if shape.recurrent[l] {
            for s in [
                "attn_qkv_gate.weight",
                "ssm_beta_alpha.weight",
                "ssm_out.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
            ] {
                needed.push(format!("{p}{s}"));
            }
        } else {
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ] {
                needed.push(format!("{p}{s}"));
            }
            if gate(shape.idx_heads > 0, &format!("{p}indexer.q_proj.weight")) {
                for s in [
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                    "indexer.q_norm.weight",
                    "indexer.k_norm.weight",
                ] {
                    needed.push(format!("{p}{s}"));
                }
            }
        }
        if gate(
            shape.ple_layers.contains(&l),
            &format!("{p}ple_key.weight"),
        ) {
            ple_required = true;
            for s in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
                "ple_conv1d.weight",
            ] {
                needed.push(format!("{p}{s}"));
            }
        }
        for s in [
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            needed.push(format!("{p}{s}"));
        }
        if gate(
            shape.shared_declared != Some(false),
            &format!("{p}ffn_gate_shexp.weight"),
        ) {
            for s in [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                needed.push(format!("{p}{s}"));
            }
        }
    }
    for s in [
        "output_hc_norm.weight",
        "output_hc_up.weight",
        "output_hc_down.weight",
        "token_embd.weight",
    ] {
        needed.push(s.to_string());
    }
    // the lm head: the loader's one optional family (absent, the forward ties to the embedding) -
    // optional only when the file says so, or when every part loaded and the marker is simply not
    // there
    if gate(!shape.tie_head, "output.weight") {
        needed.push("output.weight".to_string());
    }
    // the PLE table is needed exactly when a trunk block carries (or the header declares) the PLE
    // module (`qwen4.rs`: "a PLE block without the per-layer table" panics at the forward)
    if ple_required {
        needed.push("per_layer_token_embd.weight".to_string());
    }
    g.require_tensors(&needed)?;
    if short && account.absent > 0 {
        eprintln!(
            "[split] {} declared part(s) not on disk: {} of the {} tensors the split metadata names are in no loaded part - admitted under the skip list {:?} (the nextn/MTP block, which this loader never reads): every tensor the loader reads is present in the loaded parts{}",
            account.missing_parts,
            account.absent,
            account.declared,
            crate::serve::gguf::SPLIT_SKIP_LIST_INFIX,
            g.missing_note()
        );
    }
    Ok(())
}

/// The first tensor of the file (or of a sibling split) whose stored type is in
/// [`crate::serve::gguf::REFUSED_AS_STORED`] and is not an exempt row-gather table: `(name, ggml
/// type)`, or `None` when every tensor can be served as stored or is exempt. The `IQ4_NL` gather
/// tables are exempt BY ROLE (the owner's disposition of audit violation 3) and each logs one
/// stderr line per load, so no load is silent about the open violation.
pub(crate) fn refused_as_stored(g: &Gguf) -> Option<(&str, u32)> {
    use crate::serve::gguf::{iq4_nl_exempt_log_line, iq4_nl_gather_exempt, is_refused_as_stored};
    fn scan<'a>(
        tensors: impl Iterator<Item = &'a crate::serve::gguf::GTensor>,
    ) -> Option<(&'a str, u32)> {
        for t in tensors {
            if !is_refused_as_stored(t.ggml_type) {
                continue;
            }
            if iq4_nl_gather_exempt(&t.name, t.ggml_type) {
                eprintln!("{}", iq4_nl_exempt_log_line(&t.name));
                continue;
            }
            return Some((t.name.as_str(), t.ggml_type));
        }
        None
    }
    scan(g.tensors.iter()).or_else(|| scan(g.splits.iter().flat_map(|s| s.tensors.iter())))
}

/// The by-name refusal at the one place the qwen4exp loader forms a weight value: a type in
/// [`crate::serve::gguf::REFUSED_AS_STORED`] never reaches a dequantizer or a chart packer, in any
/// build.
pub(crate) fn refuse_rechart(name: &str, ggml_type: u32) {
    if crate::serve::gguf::iq4_nl_gather_exempt(name, ggml_type) {
        return;
    }
    if let Some((_, kind)) = crate::serve::gguf::REFUSED_AS_STORED
        .iter()
        .find(|(ty, _)| *ty == ggml_type)
    {
        panic!(
            "{name}: stored as {kind} — REFUSED: no as-stored form, and the serving path does not dequantize and re-chart it (Orca item 523)"
        );
    }
}

/// Load a `qwen4exp` GGUF with an explicit optional [`WfProfile`] sidecar, verifying the file's
/// `weights_sha256` and model shape fail-closed before reading tensor payloads.
pub fn load_model_qwen4exp_gguf_with_profile(
    path: &str,
    carrier: Carrier,
    mirror: bool,
    tier_opts: Option<TierOpts>,
    profile: Option<&WfProfile>,
) -> Result<Model, String> {
    use crate::serve::gguf::Gguf;
    let g = Gguf::open(path)?;
    let a = g.arch().to_string();
    assert!(a == "qwen4exp", "load_model_qwen4exp_gguf on arch {a}");
    // a refusal by name, never a silent carrier: a PrismML-folded file has no as-stored loader
    // for this architecture, and no other carrier may serve its rotated blocks
    if let Some(fold) = HadamardFold::from_gguf(&g)? {
        return Err(format!(
            "load_model_qwen4exp_gguf: {path} is a PrismML-folded GGUF (prism.hadamard {}): no as-stored loader exists for qwen4exp, and {carrier:?} cannot serve rotated blocks",
            fold.version
        ));
    }
    // a refusal by name, before any tensor byte is read: a stored type this loader has no
    // as-stored form for (no native face, no passthrough) is REFUSED — never dequantized and
    // re-charted (the owner law of Orca item 523). REFUSED_AS_STORED is derived from the basis
    // (Orca item 700), so this refuses every type chart_native cannot serve, IQ4_XS included.
    if let Some((name, ty)) = refused_as_stored(&g) {
        return Err(format!(
            "load_model_qwen4exp_gguf: {path}: {name} is stored as {} — REFUSED: this loader has no as-stored form for it (no native face, no passthrough) and does not dequantize and re-chart it (Orca item 523); the file is not served until the basis carries the {} carrier",
            crate::serve::gguf::ggml_type_name(ty),
            crate::serve::gguf::ggml_type_name(ty)
        ));
    }
    let mi = |k: &str| g.meta_i64(&format!("{a}.{k}"));

    // ── shapes ───────────────────────────────────────────────────────────────────────────────
    let hidden = mi("embedding_length").unwrap() as usize;
    let nh = mi("attention.head_count").unwrap() as usize;
    let nkv = mi("attention.head_count_kv").unwrap() as usize;
    let hd = mi("attention.key_length").unwrap_or((hidden / nh) as i64) as usize;
    let blocks = mi("block_count").unwrap() as usize;
    let nextn = mi("nextn_predict_layers").unwrap_or(0) as usize;
    let layers = blocks - nextn; // the trunk; the last `nextn` blocks are the MTP draft
    let n_experts = mi("expert_count").unwrap_or(0) as usize;

    let weight_mode = tier_weight_mode_from_env();
    let prof_traffic = if let Some(prof) = profile {
        prof.verify_shape(layers, n_experts)?;
        prof.verify_weights(path)?;
        Some(prof.tier_traffic(weight_mode))
    } else {
        None
    };
    let n_used = mi("expert_used_count").unwrap_or(0) as usize;
    // per-expert width: scalar, or a per-layer array this file does not carry
    let moe_dff = g
        .meta(&format!("{a}.expert_feed_forward_length"))
        .and_then(|v| v.as_arr().map(|arr| arr[0].as_i64().unwrap() as usize))
        .or_else(|| mi("expert_feed_forward_length").map(|v| v as usize))
        .expect("expert_feed_forward_length");
    let shared_dff = mi("expert_shared_feed_forward_length").unwrap_or(moe_dff as i64) as usize;
    let eps = g
        .meta_f64(&format!("{a}.attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6) as f32;
    let theta = g.meta_f64(&format!("{a}.rope.freq_base")).unwrap_or(1e7) as f32;
    let rope_dims = mi("rope.dimension_count").unwrap_or(hd as i64) as usize;

    // ── the gated delta-net ──────────────────────────────────────────────────────────────────
    let dncfg = DeltaNetCfg {
        head_dim: mi("ssm.state_size").unwrap_or(128) as usize,
        n_k_heads: mi("ssm.group_count").unwrap_or(16) as usize,
        n_v_heads: mi("ssm.time_step_rank").unwrap_or(16) as usize,
        d_conv: mi("ssm.conv_kernel").unwrap_or(4) as usize,
        eps,
        gate_sigmoid: true, // THE qwen4exp difference from qwen35's GDN
    };
    debug_assert_eq!(
        dncfg.value_dim(),
        mi("ssm.inner_size").unwrap_or(dncfg.value_dim() as i64) as usize,
        "ssm.inner_size disagrees with state_size · time_step_rank"
    );

    // ── hyper-connections ────────────────────────────────────────────────────────────────────
    let hc = mi("hyper_connection.count").unwrap_or(0) as usize;
    let hc_lr = mi("hyper_connection.low_rank").unwrap_or(0) as usize;
    assert!(
        hc > 1,
        "qwen4exp with hyper_connection.count {hc} — nothing to mix"
    );
    assert!(hc_lr > 0, "qwen4exp without hyper_connection.low_rank");
    let hc_dim = hc * hidden;

    // ── the sparse indexer / QSA ─────────────────────────────────────────────────────────────
    let idx_heads = mi("attention.indexer.head_count").unwrap_or(0) as usize;
    let idx_dim = mi("attention.indexer.key_length").unwrap_or(0) as usize;
    let idx_top_k = mi("attention.indexer.top_k").unwrap_or(0) as usize;
    // per-layer compress ratio; the trunk slice is what the forward reads
    let compress: Vec<usize> = g
        .meta(&format!("{a}.attention.compress_ratios"))
        .and_then(crate::serve::gguf::GVal::as_arr)
        .map(|arr| {
            arr[..layers]
                .iter()
                .map(|v| v.as_i64().unwrap_or(0) as usize)
                .collect()
        })
        .unwrap_or_else(|| vec![0; layers]);

    // ── which layers are recurrent: the file's own array, tensor presence as the tiebreak ────
    // The array is llama.cpp's `is_recr_impl` verbatim (llama-model.cpp fills the default as
    // `recurrent arch ? 1 : 0`): NONZERO = recurrent, 0 = full attention. qwen4exp reads the
    // array as the truth and only derives from `full_attention_interval` ((i+1) % interval != 0,
    // the same formula as the fallback below) when the key is absent.
    let recurrent_arr: Option<Vec<bool>> = g
        .meta(&format!("{a}.attention.recurrent_layers"))
        .and_then(crate::serve::gguf::GVal::as_arr)
        .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(1) != 0).collect());
    let is_recurrent = |l: usize| -> bool {
        match &recurrent_arr {
            Some(v) => v[l],
            None => !(l + 1).is_multiple_of(mi("full_attention_interval").unwrap_or(4) as usize),
        }
    };

    // ── PLE ──────────────────────────────────────────────────────────────────────────────────
    let ple_cfg: Option<PleCfg> = g.meta(&format!("{a}.ple.layers")).map(|_| PleCfg {
        ngram_size: mi("ple.ngram_size").unwrap_or(0) as usize,
        heads_per_ngram: mi("ple.heads_per_ngram").unwrap_or(0) as usize,
        conv_kernel: mi("ple.conv_kernel").unwrap_or(0) as usize,
        eos_token: mi("ple.eos_token_id").unwrap_or(0) as usize,
        image_token: mi("ple.image_token_id").unwrap_or(0) as usize,
        head_dim: mi("embedding_length_per_layer_input").unwrap_or(0) as usize,
        multipliers: g
            .meta(&format!("{a}.ple.layer_multipliers"))
            .and_then(crate::serve::gguf::GVal::as_arr)
            .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(0) as u64).collect())
            .unwrap_or_default(),
        head_offsets: g
            .meta(&format!("{a}.ple.head_offsets"))
            .and_then(crate::serve::gguf::GVal::as_arr)
            .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(0) as u64).collect())
            .unwrap_or_default(),
        head_vocab_sizes: g
            .meta(&format!("{a}.ple.head_vocab_sizes"))
            .and_then(crate::serve::gguf::GVal::as_arr)
            .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(0) as u64).collect())
            .unwrap_or_default(),
    });
    if let Some(p) = &ple_cfg {
        // llama.cpp reads the multipliers into a ZERO-FILLED `array<u64, MAX_PLE_NGRAM>` and
        // never validates the count — the hash multiplies whatever entries the file carries. The
        // real Qwen4 file ships ONE multiplier for ngram_size 3 (the fixture mirrors it), so an
        // exact-count assert refuses the real checkpoint; positions past the file's entries
        // contribute nothing, exactly as the reference reads them. Only a LONGER-than-ngram
        // array is nonsense.
        assert!(
            !p.multipliers.is_empty() && p.multipliers.len() <= p.ngram_size,
            "ple.layer_multipliers: {} entries for ngram_size {} — expected 1..={}",
            p.multipliers.len(),
            p.ngram_size,
            p.ngram_size
        );
        assert_eq!(
            p.head_offsets.len(),
            p.n_heads(),
            "ple.head_offsets must have one entry per hash head"
        );
    }

    // ── the completeness pre-flight (Orca item 710, fix round 1) ────────────────────────────
    // Every tensor this loader reads for the trunk and the head, BY NAME, checked before any
    // tensor byte is read; with a declared part missing, the split metadata is accounted against
    // the loaded parts and the presence-gated families (the indexer, the PLE module, the shared
    // expert, the lm head) are required by the HEADER'S OWN DECLARATIONS, never by a marker's
    // presence - a marker in the missing part must refuse by name, not drop its family. The rule
    // itself is `qwen4exp_split_preflight`, kept apart so it is testable on a synthetic GGUF.
    let ple_layers: Vec<usize> = g
        .meta(&format!("{a}.ple.layers"))
        .and_then(crate::serve::gguf::GVal::as_arr)
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_i64().unwrap_or(0) as usize)
                .collect()
        })
        .unwrap_or_default();
    let recurrent: Vec<bool> = (0..layers)
        .map(|l| is_recurrent(l) || g.tensor(&format!("blk.{l}.ssm_out.weight")).is_some())
        .collect();
    let shape = Qwen4Shape {
        layers,
        ple_layers: &ple_layers,
        idx_heads,
        tie_head: mi("tie_word_embeddings") == Some(1),
        shared_declared: g
            .meta_i64(&format!("{a}.expert_shared_feed_forward_length"))
            .map(|v| v > 0),
        recurrent: &recurrent,
    };
    qwen4exp_split_preflight(&g, &shape)
        .map_err(|e| format!("load_model_qwen4exp_gguf: {e}"))?;

    // ── the config ───────────────────────────────────────────────────────────────────────────
    let mut cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers,
        nh,
        nkv,
        hd,
        dff: 0, // there is no dense FFN: every trunk block routes through experts
        vocab: 0,
        eps,
        theta,
        has_bias: false,
        has_qk_norm: true,
        n_experts,
        n_experts_used: n_used,
        moe_dff,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff,
        routed_scale: 1.0,
        dn: Some(dncfg),
        full_attn_interval: mi("full_attention_interval").unwrap_or(4) as usize,
        attn_gate: true,
        rope_dims,
        hc,
        hc_low_rank: hc_lr,
        idx_heads,
        idx_dim,
        idx_top_k,
        compress: compress.clone(),
        ple: ple_cfg.clone(),
    };

    // RAM guard BEFORE a tensor is read. The f32 mirror is OFF in the serve dispatch (`mirror =
    // false`), so the Q2/Q4 carriers pass; an F16 carrier at 35 B would be 140 GB and refused here.
    // The PLE table is EXCLUDED: it never becomes resident in any form.
    let ple_elems = g
        .tensor("per_layer_token_embd.weight")
        .map(|t| t.n_elements())
        .unwrap_or(0);
    assert_mirror_fits(
        carrier,
        g.tensors.iter().map(|t| t.n_elements()).sum::<u64>()
            + g.splits
                .iter()
                .map(|s| s.tensors.iter().map(|t| t.n_elements()).sum::<u64>())
                .sum::<u64>()
            - ple_elems,
        path,
    );

    let deq =
        |g: &Gguf, n: &str| -> Vec<f32> { g.dequant(n).unwrap_or_else(|e| panic!("{n}: {e}")) };
    let keep = q2_keep_set();
    // ── FILE-PRECISION SERVING ───────────────────────────────────────────────────────────────
    // The GGUF's own quantization is finer than the 4-bit row chart on every projection except
    // the file's own 4/5-bit experts: Q8_0/BF16/F32 carry ~0.4% and Q6_K ~0.3% weight error
    // against the chart's measured ~9% weight RMS on this file (2026-12-07 taps, ref
    // factory/qwen4-ref: with the exact file weights the boundary prediction after
    // "The capital of France is" is ` known` with ` Paris` at rank 2; through the chart it is a
    // newline — the re-quantization alone breaks the decode at 35B). Serve the finer tensors on
    // the first-class f16 row chart (`rowh`, 2 B/weight, ~0.05% error) and leave only the file's
    // own 4/5-bit experts on the role chart. The f16 face costs ~2 B/weight over the chart on
    // ~13 GB of params: ~+6 GB resident, well inside RAM.
    // A part of a projection AS THE FILE NAMES IT: the tensor, the first element of the slab
    // inside it, and the slab's element count. The loader hands `pack_serve` these, never an f32
    // dequant: the native face (Q5_K/Q6_K/Q8_0) is cut from the file's own bytes and dequantizes
    // NOTHING, and only the f16/chart paths dequantize — the part alone, when they run. Before
    // this, every tensor was dequantized to f32 up front and the native branch dropped the
    // result on the floor: on the 35B that was ~115 GB of f32 written and discarded per load for
    // the ~14 GB of native-face weights (Orca item 523: no weight value is formed where the
    // as-stored face serves). The count is pinned by name in `qwen4_load_tests`.
    let elems_of = |n: &str| -> usize {
        g.tensor(n)
            .unwrap_or_else(|| panic!("{n}: no such tensor"))
            .n_elements() as usize
    };
    // a projection the file stores whole, as one part at offset 0 (a fn, not a closure: the
    // part borrows the caller's name)
    fn whole<'a>(g: &Gguf, n: &'a str) -> (&'a str, u64, usize) {
        let n_elem = g
            .tensor(n)
            .unwrap_or_else(|| panic!("{n}: no such tensor"))
            .n_elements() as usize;
        (n, 0, n_elem)
    }
    let pack_serve = |parts: &[(&str, u64, usize)], role: &str, k: usize| -> Proj {
        use crate::serve::gguf::{GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
        // The ggml type per part (an absent tensor packs as F32, the chart path's input anyway).
        let tys: Vec<u32> = parts
            .iter()
            .map(|(n, _, _)| g.tensor(n).map(|t| t.ggml_type).unwrap_or(GGML_TYPE_F32))
            .collect();
        let native_able = chain_native_able;
        // ── NATIVE FACE: every part Q5_K/Q6_K/Q8_0 of ONE type → the file's own blocks, verbatim.
        // Zero added weight error at the file's own bits per weight (5.5/6.6/8.5 vs rowh's 16);
        // the row dot runs apeiron's q8act row kernels over [`Proj::rown`]. A part that is not
        // native-able, or a MIX of native types (a per-part-type kernel would be a second
        // dispatch), falls through to the f16/chart paths below unchanged. SERVING only: the
        // reference load (mirror=true) must serve the VERBATIM dequant below — the dispatch
        // reads `rown` ahead of the mirror, so a native face here would act-quantize the
        // oracle's weights exactly the way the f16 chart rounded them (bf7e1687's break).
        if !mirror
            && !tys.is_empty()
            && tys.iter().all(|&t| native_able(t))
            && tys.windows(2).all(|w| w[0] == w[1])
        {
            let ty = tys[0];
            let mut rown = Vec::new();
            for (name, off, n) in parts {
                let (ty2, raw) = g
                    .raw_range(name, *off, *n as u64)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(ty2, ty, "{name}: native types mixed in one pack_serve call");
                rown.extend_from_slice(&raw);
            }
            let total: usize = parts.iter().map(|p| p.2).sum();
            return crate::serve::model::quant::native_face_proj(
                parts[0].0,
                ty,
                rown,
                total / k,
                k,
                false,
                &[],
            )
            .unwrap_or_else(|e| panic!("{e}"));
        }
        // ── the f16/chart paths: where this loader forms a weight value, and only for the parts
        // that take one (a non-native type, a mix of native types, or the reference load's
        // verbatim mirror). A refused type never gets here (the directory scan refused the file;
        // this is the same refusal at the dequantizer, in any build). One slab at a time.
        for ((name, _, _), &ty) in parts.iter().zip(&tys) {
            refuse_rechart(name, ty);
        }
        let rows: Vec<Vec<f32>> = parts
            .iter()
            .map(|(name, off, n)| {
                g.dequant_range(name, *off, *n as u64)
                    .unwrap_or_else(|e| panic!("{name}[{off}]: {e}"))
            })
            .collect();
        let ty = tys.first().copied().unwrap_or(GGML_TYPE_F32);
        let finer_than_chart = matches!(
            ty,
            crate::serve::gguf::GGML_TYPE_F32
                | crate::serve::gguf::GGML_TYPE_F16
                | crate::serve::gguf::GGML_TYPE_BF16
                | GGML_TYPE_Q8_0
                | GGML_TYPE_Q6_K
        );
        if finer_than_chart {
            if mirror {
                // THE REFERENCE LOAD (`Engine::load` with the mirror, the block oracle, the qsa
                // pins): the mirror face IS the file's own dequant, VERBATIM, and NO row chart
                // is built. The matvec dispatch reads a present row chart ahead of the mirror,
                // so a chart here would round the reference's weights through f16 and break the
                // source-verbatim contract `first_block_logits_match_an_independent_computation`
                // pins (bf7e1687 did exactly that: the oracle read f16-served weights and the
                // qsa recordings broke). The f16 row chart stays the SERVED (mirror=false) face
                // for the finer types.
                let total: usize = rows.iter().map(|r| r.len()).sum();
                let mut cpu = Vec::with_capacity(total);
                for r in &rows {
                    cpu.extend_from_slice(r);
                }
                return Proj {
                    cb: vec![],
                    cbc: vec![],
                    cbs: vec![],
                    cbs32: vec![],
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
                    rown: vec![],
                    rown_ty: 0,
                    cpu,
                    m: total / k,
                    k,
                    planes: vec![],
                    pq2: None,
                };
            }
            let total: usize = rows.iter().map(|r| r.len()).sum();
            let mut flat = Vec::with_capacity(total);
            for r in &rows {
                flat.extend_from_slice(r);
            }
            f16_row_proj(&flat, total / k, k, mirror)
        } else {
            let slices: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            pack_proj_f32(carrier_of(carrier, role, &keep), &slices, k, mirror)
        }
    };
    let mut res = LoadResidency::new("qwen4-load");
    let mut lws = Vec::with_capacity(layers);

    for l in 0..layers {
        let p = format!("blk.{l}.");
        let recurrent = is_recurrent(l) || g.tensor(&format!("{p}ssm_out.weight")).is_some();
        let hcmod = |name: &str| -> HcMod {
            HcMod {
                norm: deq(&g, &format!("{p}{name}_norm.weight")),
                up: pack_serve(
                    &[whole(&g, &format!("{p}{name}_up.weight"))],
                    "qkv",
                    hc_lr, // ne = { hc_lr, hc_dim }: the bottleneck is the INPUT width
                ),
                down_inject: pack_serve(
                    &[whole(&g, &format!("{p}{name}_down_inject.weight"))],
                    "qkv",
                    hc_dim,
                ),
            }
        };
        let hcw = LayerHc {
            attn: hcmod("hc_attn"),
            ffn: hcmod("hc_ffn"),
        };

        let (mut dn, mut idxw) = (None, None);
        let (mut q_norm, mut k_norm) = (None, None);
        let (mut qkv, mut o) = (Proj::empty(), Proj::empty());
        if recurrent {
            // fused qkv|z: [hidden, 2·key_dim + 2·value_dim] — qkv rows first, z rows last
            let kv_dim = dncfg.conv_dim(); // 2·key_dim + value_dim
            let qkv_name = format!("{p}attn_qkv_gate.weight");
            let qkv_p = pack_serve(&[(&qkv_name, 0, kv_dim * hidden)], "qkv", hidden);
            let z = pack_serve(
                &[(
                    &qkv_name,
                    (kv_dim * hidden) as u64,
                    elems_of(&qkv_name) - kv_dim * hidden,
                )],
                "qkv",
                hidden,
            );
            // fused beta|alpha: beta rows first, alpha rows last
            let ba_name = format!("{p}ssm_beta_alpha.weight");
            let beta = pack_serve(&[(&ba_name, 0, dncfg.n_v_heads * hidden)], "qkv", hidden);
            let alpha = pack_serve(
                &[(
                    &ba_name,
                    (dncfg.n_v_heads * hidden) as u64,
                    elems_of(&ba_name) - dncfg.n_v_heads * hidden,
                )],
                "qkv",
                hidden,
            );
            dn = Some(DeltaNetW {
                qkv: qkv_p,
                z,
                beta,
                alpha,
                out: pack_serve(
                    &[whole(&g, &format!("{p}ssm_out.weight"))],
                    "o",
                    dncfg.value_dim(),
                ),
                conv1d: deq(&g, &format!("{p}ssm_conv1d.weight")),
                dt_bias: deq(&g, &format!("{p}ssm_dt.bias")),
                // already −exp(A_log): use as stored
                a: deq(&g, &format!("{p}ssm_a")),
                norm: deq(&g, &format!("{p}ssm_norm.weight")),
            });
        } else {
            // [q | gate] interleaved per head in attn_q, then k, then v — one fused qkv pack
            qkv = pack_serve(
                &[
                    whole(&g, &format!("{p}attn_q.weight")),
                    whole(&g, &format!("{p}attn_k.weight")),
                    whole(&g, &format!("{p}attn_v.weight")),
                ],
                "qkv",
                hidden,
            );
            o = pack_serve(
                &[whole(&g, &format!("{p}attn_output.weight"))],
                "o",
                nh * hd,
            );
            // GGUF norms already carry the +1
            q_norm = Some(deq(&g, &format!("{p}attn_q_norm.weight")));
            k_norm = Some(deq(&g, &format!("{p}attn_k_norm.weight")));
            // the sparse indexer
            if g.tensor(&format!("{p}indexer.q_proj.weight")).is_some() {
                idxw = Some(IdxW {
                    q: pack_serve(
                        &[whole(&g, &format!("{p}indexer.q_proj.weight"))],
                        "qkv",
                        hidden,
                    ),
                    k: pack_serve(
                        &[whole(&g, &format!("{p}indexer.k_proj.weight"))],
                        "qkv",
                        hidden,
                    ),
                    q_norm: deq(&g, &format!("{p}indexer.q_norm.weight")),
                    k_norm: deq(&g, &format!("{p}indexer.k_norm.weight")),
                });
            }
        }

        // the PLE module, on its one block
        let plew = if ple_cfg.is_some() && g.tensor(&format!("{p}ple_key.weight")).is_some() {
            Some(PleW {
                key: pack_serve(&[whole(&g, &format!("{p}ple_key.weight"))], "qkv", hidden),
                value: pack_serve(&[whole(&g, &format!("{p}ple_value.weight"))], "qkv", hidden),
                norm_key: deq(&g, &format!("{p}ple_norm_key.weight")),
                norm_query: deq(&g, &format!("{p}ple_norm_query.weight")),
                norm_conv: deq(&g, &format!("{p}ple_norm_conv.weight")),
                conv1d: deq(&g, &format!("{p}ple_conv1d.weight")),
            })
        } else {
            None
        };

        // ── the MoE FFN ──────────────────────────────────────────────────────────────────────
        let router = pack_serve(
            &[whole(&g, &format!("{p}ffn_gate_inp.weight"))],
            "qkv",
            hidden,
        );
        let mut experts = Vec::with_capacity(n_experts);
        let (gate_name, up_name, down_name) = (
            format!("{p}ffn_gate_exps.weight"),
            format!("{p}ffn_up_exps.weight"),
            format!("{p}ffn_down_exps.weight"),
        );
        let per_gate = hidden * moe_dff;
        let per_down = moe_dff * hidden;
        // THE TIER PLAN (`SERVEFOLD_MOE_TIERS`), the safetensors loader's block at the GGUF's
        // fused tensors: same planner, same plan bytes, same caps; the traffic is the caller's
        // table — the process tally, or a `profile:<file>` tally — uniform where it does not
        // name this layer; the fetch source is the GGUF reader's tensor table (`tiers_gguf`),
        // preading each expert's slab from the split file that owns the tensor — at the file's
        // own precision for Q4_K (`q4k_passthrough`), so a fetched expert is the resident one
        // bitwise. A planner refusal falls back to all-resident and is logged, never swallowed
        // — unreachable here too (the disk tier is unbounded).
        let tier_table = tier_opts.as_ref().map(|o| {
            let per_expert = expert_plan_bytes(carrier, &keep, hidden, moe_dff);
            let bytes = vec![per_expert; n_experts];
            let effective_traffic = o.traffic.as_ref().or(prof_traffic.as_ref());
            let traffic = tier_traffic_row(effective_traffic, l, layers, n_experts, per_expert);
            let caps = tier_caps(o.device_budget, o.cpu_budget);
            let plan = match plan_expert_tiers(&traffic, &bytes, &caps) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!(
                        "[moe-tiers] layer {l}: planner refused ({err:?}) — all {n_experts} experts resident"
                    );
                    vec![1u32; n_experts]
                }
            };
            let mut per_tier = [0usize; 3];
            for &t in &plan {
                per_tier[usize::from(u8::try_from(t).expect("a tier id fits u8"))] += 1;
            }
            eprintln!(
                "[moe-tiers] layer {l}: {n_experts} experts → tier0 {}, tier1 {}, tier2 {} (caps {} B / {} B / disk)",
                per_tier[0],
                per_tier[1],
                per_tier[2],
                o.device_budget,
                o.cpu_budget
            );
            let heads = route_heads_for_model(layers, n_experts)
                .or_else(|| profile.map(|p| std::sync::Arc::new(p.heads.clone())));
            let prof_state =
                profile.map(|p| std::sync::Arc::new(p.layer_profile_state(l, weight_mode)));
            std::sync::Arc::new(TierTable {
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
                hidden,
                moe_dff,
                heads,
                profile: prof_state,
                decode_priority: std::sync::Mutex::new(None),
                src: std::sync::Mutex::new(TierSource::Gguf(GgufTierSource::open(
                    &g,
                    [
                        gate_name.as_str(),
                        up_name.as_str(),
                        down_name.as_str(),
                    ],
                ))),
                cache: std::sync::Mutex::new(TierCache::default()),
            })
        });
        for e in 0..n_experts {
            let home = tier_table.as_ref().map_or(0, |t| t.tier[e]);
            if home <= 1 {
                // ONE expert's slab at a time. FILE-PRECISION SERVING: a Q4_K expert slab serves
                // on its own codes through the passthrough chart (zero added error) and a
                // Q5_K/Q6_K/Q8_0 slab on its OWN block bytes through the native face — neither
                // dequantizes anything (Orca item 523); anything else takes the role chart, and
                // only then is the slab dequantized, one expert's f32 (4 MB), not the fused tensor.
                let native_able = |t: Option<u32>| t.is_some_and(chain_native_able);
                let gty = g.tensor(&gate_name).map(|t| t.ggml_type);
                let uty = g.tensor(&up_name).map(|t| t.ggml_type);
                let dty = g.tensor(&down_name).map(|t| t.ggml_type);
                let q4k = gty == Some(crate::serve::gguf::GGML_TYPE_Q4_K)
                    && uty == Some(crate::serve::gguf::GGML_TYPE_Q4_K);
                let eg = if !mirror && q4k {
                    let mut gt = crate::serve::model::quant::q4k_passthrough(
                        &g,
                        &gate_name,
                        (e * per_gate) as u64,
                        per_gate as u64,
                        hidden,
                    )
                    .unwrap_or_else(|er| panic!("{gate_name}[{e}]: {er}"));
                    let ut = crate::serve::model::quant::q4k_passthrough(
                        &g,
                        &up_name,
                        (e * per_gate) as u64,
                        per_gate as u64,
                        hidden,
                    )
                    .unwrap_or_else(|er| panic!("{up_name}[{e}]: {er}"));
                    gt.rowq.extend_from_slice(&ut.rowq);
                    gt.dfr.extend_from_slice(&ut.dfr);
                    gt.lofr.extend_from_slice(&ut.lofr);
                    gt.m += ut.m;
                    gt
                } else if !mirror && native_able(gty) && gty == uty {
                    let ty = gty.expect("native_able above");
                    let mut rown = Vec::new();
                    for (name, off) in [
                        (&gate_name, (e * per_gate) as u64),
                        (&up_name, (e * per_gate) as u64),
                    ] {
                        let (ty2, raw) = g
                            .raw_range(name, off, per_gate as u64)
                            .unwrap_or_else(|er| panic!("{name}[{e}]: {er}"));
                        assert_eq!(ty2, ty, "{name}: native types mixed in one expert slab");
                        rown.extend_from_slice(&raw);
                    }
                    crate::serve::model::quant::native_face_proj(
                        &gate_name,
                        ty,
                        rown,
                        2 * per_gate / hidden,
                        hidden,
                        false,
                        &[],
                    )
                    .unwrap_or_else(|er| panic!("{gate_name}[{e}]: {er}"))
                } else {
                    refuse_rechart(&gate_name, gty.unwrap_or(0));
                    refuse_rechart(&up_name, uty.unwrap_or(0));
                    let gw = g
                        .dequant_range(&gate_name, (e * per_gate) as u64, per_gate as u64)
                        .unwrap_or_else(|er| panic!("{gate_name}[{e}]: {er}"));
                    let uw = g
                        .dequant_range(&up_name, (e * per_gate) as u64, per_gate as u64)
                        .unwrap_or_else(|er| panic!("{up_name}[{e}]: {er}"));
                    pack_proj_f32(
                        carrier_of(carrier, "gateup", &keep),
                        &[&gw, &uw],
                        hidden,
                        mirror,
                    )
                };
                // the down slab: the native face is the POINT of this branch — the Q5_K
                // `ffn_down_exps` is 8.42 GB of file at 5.5 bits/weight, which f16 holds at
                // 31.8 GB and the old chart quantized at ~+8% weight RMS
                let ed = if !mirror && native_able(dty) {
                    let (ty, raw) = g
                        .raw_range(&down_name, (e * per_down) as u64, per_down as u64)
                        .unwrap_or_else(|er| panic!("{down_name}[{e}]: {er}"));
                    crate::serve::model::quant::native_face_proj(
                        &down_name,
                        ty,
                        raw,
                        per_down / moe_dff,
                        moe_dff,
                        false,
                        &[],
                    )
                    .unwrap_or_else(|er| panic!("{down_name}[{e}]: {er}"))
                } else {
                    refuse_rechart(&down_name, dty.unwrap_or(0));
                    let dw = g
                        .dequant_range(&down_name, (e * per_down) as u64, per_down as u64)
                        .unwrap_or_else(|er| panic!("{down_name}[{e}]: {er}"));
                    pack_proj_f32(carrier_of(carrier, "down", &keep), &[&dw], moe_dff, mirror)
                };
                experts.push(ExpertSlot::Resident(ExpertW {
                    gateup: eg,
                    down: ed,
                }));
            } else {
                // tier 2: the slab stays on disk at zero resident bytes; the slot names where a
                // fetch re-reads and re-serves it exactly as this loop would have — at the
                // file's own precision for Q4_K, so the fetch is the resident expert bitwise.
                experts.push(ExpertSlot::OnDisk(Box::new(ExpertLoc {
                    dir: std::path::Path::new(&g.path)
                        .parent()
                        .map_or_else(|| g.path.clone(), |d| d.to_string_lossy().into_owned()),
                    layer: l,
                    expert: e,
                    gate: gate_name.clone(),
                    up: up_name.clone(),
                    down: down_name.clone(),
                    slab: Some(ExpertSlab {
                        gate_off: (e * per_gate) as u64,
                        gate_len: per_gate as u64,
                        up_off: (e * per_gate) as u64,
                        up_len: per_gate as u64,
                        down_off: (e * per_down) as u64,
                        down_len: per_down as u64,
                    }),
                })));
            }
        }
        // the shared expert, behind its own per-token sigmoid gate
        let shared = g
            .tensor(&format!("{p}ffn_gate_shexp.weight"))
            .map(|_| ExpertW {
                gateup: pack_serve(
                    &[
                        whole(&g, &format!("{p}ffn_gate_shexp.weight")),
                        whole(&g, &format!("{p}ffn_up_shexp.weight")),
                    ],
                    "gateup",
                    hidden,
                ),
                down: pack_serve(
                    &[whole(&g, &format!("{p}ffn_down_shexp.weight"))],
                    "down",
                    shared_dff,
                ),
            });
        let shared_gate = g
            .tensor(&format!("{p}ffn_gate_inp_shexp.weight"))
            .map(|_| {
                pack_serve(
                    &[whole(&g, &format!("{p}ffn_gate_inp_shexp.weight"))],
                    "qkv",
                    hidden,
                )
            })
            .unwrap_or_else(Proj::empty);

        // hc replaces ln1/ln2: they stay EMPTY on this architecture
        let mut lw = LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: moe_dff,
            qkv,
            qkv_bias: None,
            o,
            gateup: Proj::empty(),
            down: Proj::empty(),
            router,
            experts,
            shared,
            shared_gate,
            router_bias: None,
            tiers: tier_table,
            dn,
            hc: Some(hcw),
            idx: idxw,
            ple: plew,
            ln1: vec![],
            ln2: vec![],
            q_norm,
            k_norm,
        };
        shed_layer(&mut lw, mirror);
        // THE LOAD-TIME ACCOUNTING: what this finished layer holds, bucketed per family — the
        // same walk `mem_report` makes on the whole model, made per layer while the load runs,
        // so a partial load still reports and the resident need is measured, not estimated
        // from the file size (the 35B's 36 GB file packs to far fewer resident bytes).
        res.proj("qkv", &lw.qkv);
        res.proj("o", &lw.o);
        res.proj("router", &lw.router);
        res.proj("shared-gate", &lw.shared_gate);
        for s in &lw.experts {
            if let ExpertSlot::Resident(w) = s {
                res.proj("experts", &w.gateup);
                res.proj("experts", &w.down);
            }
        }
        if let Some(s) = &lw.shared {
            res.proj("shared-expert", &s.gateup);
            res.proj("shared-expert", &s.down);
        }
        if let Some(d) = &lw.dn {
            for p in [&d.qkv, &d.z, &d.beta, &d.alpha, &d.out] {
                res.proj("delta-net", p);
            }
            res.f32s(
                "delta-net",
                d.conv1d.len() + d.dt_bias.len() + d.a.len() + d.norm.len(),
            );
        }
        if let Some(h) = &lw.hc {
            for mm in [&h.attn, &h.ffn] {
                res.proj("hc-mixers", &mm.up);
                res.proj("hc-mixers", &mm.down_inject);
                res.f32s("hc-mixers", mm.norm.len());
            }
        }
        if let Some(ix) = &lw.idx {
            res.proj("indexer", &ix.q);
            res.proj("indexer", &ix.k);
            res.f32s("indexer", ix.q_norm.len() + ix.k_norm.len());
        }
        if let Some(pl) = &lw.ple {
            res.proj("ple-module", &pl.key);
            res.proj("ple-module", &pl.value);
            res.f32s(
                "ple-module",
                pl.norm_key.len() + pl.norm_query.len() + pl.norm_conv.len() + pl.conv1d.len(),
            );
        }
        res.f32s(
            "attn-norms",
            lw.q_norm.as_ref().map_or(0, |v| v.len()) + lw.k_norm.as_ref().map_or(0, |v| v.len()),
        );
        let kind = if lw.dn.is_some() {
            "delta-net"
        } else {
            "attention"
        };
        lws.push(lw);
        if l % 4 == 0 {
            res.progress(&format!("block {l}/{layers} ({kind})"));
        }
    }

    // ── the head: hyper-connection mixer instead of a final norm ─────────────────────────────
    let head_hc = HcMod {
        norm: deq(&g, "output_hc_norm.weight"),
        up: pack_serve(&[whole(&g, "output_hc_up.weight")], "qkv", hc_lr), // ne = { hc_lr, hc_dim }
        down_inject: pack_serve(&[whole(&g, "output_hc_down.weight")], "qkv", hc_dim),
    };
    res.proj("head-hc", &head_hc.up);
    res.proj("head-hc", &head_hc.down_inject);
    res.f32s("head-hc", head_hc.norm.len());

    // ── the token embedding: RAW rows, dequantized per gather ────────────────────────────────
    // Packing it would build a 2 GB f32 mirror AND a chart for what is one row-gather per token.
    let et = g.tensor("token_embd.weight").expect("no token_embd");
    let et_raw = g
        .tensor_bytes(et)
        .unwrap_or_else(|e| panic!("token_embd: {e}"));
    cfg.vocab = (et.n_elements() / hidden as u64) as usize;
    let embed_raw = std::sync::Arc::new(RawRows {
        raw: et_raw,
        ggml_type: et.ggml_type,
        dim: hidden,
        rows: cfg.vocab,
    });
    res.raw("embed-raw-rows", embed_raw.raw.len());

    // ── the PLE table: OPENED, never read into RAM ───────────────────────────────────────────
    let ple_file_bytes = g
        .tensor("per_layer_token_embd.weight")
        .map(|t| t.n_bytes().unwrap_or(0))
        .unwrap_or(0);
    let ple_table = match (&ple_cfg, g.tensor("per_layer_token_embd.weight")) {
        (Some(pcfg), Some(t)) => {
            // the table may live in a sibling split; `owner` names the file that has it
            let owner = g.owner("per_layer_token_embd.weight").unwrap_or(&g);
            let at = owner.data0 + t.offset;
            let rows = (t.n_elements() / pcfg.head_dim as u64) as usize;
            match PleTable::open(&owner.path, at, t.ggml_type, pcfg.head_dim, rows) {
                Ok(pt) => Some(std::sync::Arc::new(pt)),
                Err(e) => panic!("ple table {}: {e}", owner.path),
            }
        }
        _ => None,
    };

    // ── the lm head, CHUNKED: the fused [hidden, vocab] Q6_K dequantizes to 2 GB of f32, so the
    // pack runs in 8192-row slices — each slice a whole valid Q4 row-chart (row-major), and the
    // concatenation of row-major faces is the whole-model face. Col-major faces must be empty:
    // they are only built when `mirror` or the GPU face is wanted, and this pack runs with
    // `mirror = false`. The head carrier is Q4 REGARDLESS of the model carrier: every logit is a
    // dot with this one matrix, so 2 bits here is 2 bits on the argmax — and it keeps the chunk
    // concat to one face geometry.
    let lm = g.tensor("output.weight").map(|_| {
        let rows = cfg.vocab;
        let chunk = 8192usize;
        // A Q5_K/Q6_K/Q8_0 head (Q6_K in the tiny fixture, Q8_0 in the 35B file) is native-able,
        // so it serves on its OWN block bytes through `pack_serve` (file-precision serving at
        // 5.5/6.6/8.5 bits/weight) and NO chunk is dequantized; a file whose head is BF16/F32
        // still takes the f16 row chart and an already-4/5-bit head the chart path, each chunk
        // dequantized inside `pack_serve` when its path runs.
        let mut rowh = Vec::new();
        let mut rowq = Vec::new();
        let mut dfr = Vec::new();
        let mut lofr = Vec::new();
        let mut qsub = Vec::new();
        let mut qsup = Vec::new();
        let mut rown = Vec::new();
        let mut rown_ty = 0u32;
        let mut cpu = Vec::new();
        let mut start = 0usize;
        while start < rows {
            let n = chunk.min(rows - start);
            let elems = n * hidden;
            let piece = pack_serve(
                &[("output.weight", (start * hidden) as u64, elems)],
                "o",
                hidden,
            );
            assert!(
                piece.words.is_empty() && piece.dm.is_empty(),
                "chunked lm pack built a col-major face — chunk packing is row-chart only"
            );
            if !piece.rown.is_empty() {
                if rown_ty == 0 {
                    rown_ty = piece.rown_ty;
                } else {
                    assert_eq!(
                        rown_ty, piece.rown_ty,
                        "chunked lm pack mixed native face types"
                    );
                }
                rown.extend_from_slice(&piece.rown);
            } else if !piece.cpu.is_empty() {
                // the reference load's verbatim chunks — a row chart must NOT be built here or
                // the dispatch would round the mirror through f16
                assert!(
                    piece.rowq.is_empty(),
                    "chunked lm pack mixed a mirror and a chart"
                );
                cpu.extend(piece.cpu);
            } else if !piece.rowh.is_empty() {
                rowh.extend(piece.rowh);
            } else {
                rowq.extend(piece.rowq);
                dfr.extend(piece.dfr);
                lofr.extend(piece.lofr);
                qsub.extend(piece.qsub);
                qsup.extend(piece.qsup);
            }
            start += n;
        }
        if !rown.is_empty() {
            assert!(
                rowh.is_empty()
                    && cpu.is_empty()
                    && rowq.is_empty()
                    && dfr.is_empty()
                    && lofr.is_empty()
                    && qsub.is_empty()
                    && qsup.is_empty(),
                "chunked lm pack mixed a native face with another face"
            );
            Proj {
                cb: vec![],
                cbc: vec![],
                cbs: vec![],
                cbs32: vec![],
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
                rown,
                rown_ty,
                cpu: vec![],
                m: rows,
                k: hidden,
                planes: vec![],
                pq2: None,
            }
        } else if !cpu.is_empty() {
            assert!(
                rowh.is_empty()
                    && rowq.is_empty()
                    && dfr.is_empty()
                    && lofr.is_empty()
                    && qsub.is_empty()
                    && qsup.is_empty(),
                "chunked lm pack mixed a mirror chunk with a chart chunk"
            );
            Proj {
                cb: vec![],
                cbc: vec![],
                cbs: vec![],
                cbs32: vec![],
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
                rown: vec![],
                rown_ty: 0,
                cpu,
                m: rows,
                k: hidden,
                planes: vec![],
                pq2: None,
            }
        } else if rowh.is_empty() {
            Proj {
                cb: vec![],
                cbc: vec![],
                cbs: vec![],
                cbs32: vec![],
                words: vec![],
                dm: vec![],
                dmf: vec![],
                rowq,
                rowq2: vec![],
                rowq2s: vec![],
                dsb: vec![],
                qsub,
                qsup,
                rowh: vec![],
                dfr,
                lofr,
                cpu: vec![],
                m: rows,
                k: hidden,
                rown: vec![],
                rown_ty: 0,
                planes: vec![],
                pq2: None,
            }
        } else {
            assert!(
                rowq.is_empty()
                    && dfr.is_empty()
                    && lofr.is_empty()
                    && qsub.is_empty()
                    && qsup.is_empty(),
                "chunked lm pack mixed an f16 face with a chart face"
            );
            Proj {
                cb: vec![],
                cbc: vec![],
                cbs: vec![],
                cbs32: vec![],
                words: vec![],
                dm: vec![],
                dmf: vec![],
                rowq: vec![],
                rowq2: vec![],
                rowq2s: vec![],
                dsb: vec![],
                qsub: vec![],
                qsup: vec![],
                rowh,
                dfr: vec![],
                lofr: vec![],
                cpu: vec![],
                m: rows,
                k: hidden,
                rown: vec![],
                rown_ty: 0,
                planes: vec![],
                pq2: None,
            }
        }
    });
    if let Some(lmproj) = &lm {
        res.proj("lm-head", lmproj);
    }
    eprintln!(
        "[qwen4-load] ple table stays file-backed: {ple_file_bytes} B streamed through the handle, never resident"
    );
    res.finish();
    let peak = peak_rss_bytes();
    eprintln!(
        "[qwen4-load] process peak RSS {peak} B ({:.2} GiB)",
        peak as f64 / (1 << 30) as f64
    );

    Ok(Model {
        cfg,
        layers: lws,
        embed: Proj::empty(),
        lm,
        final_norm: vec![], // the head hc mixer IS the final norm
        head_hc: Some(head_hc),
        ple_table,
        embed_raw: Some(embed_raw),
    })
}

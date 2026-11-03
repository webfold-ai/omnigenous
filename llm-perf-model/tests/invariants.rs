// SPDX-License-Identifier: Apache-2.0
//! Invariants (Calculon's `_misc_sanity_checks`, run inside every `evaluate`), monotonicity, and the new terms.

use cost_estimate::{Estimator, Query};
use llm_perf_model::estimator::{PerfEstimator, StrategyChoice};
use llm_perf_model::model::{Mlp, ModelSpec};
use llm_perf_model::search::{search, SearchSpace};
use llm_perf_model::strategy::{Overlap, Recompute, Strategy, SyncPolicy, TpComm};
use llm_perf_model::system::{Dtype, NetTier, SystemSpec};
use llm_perf_model::{evaluate, PerfError};

fn a100() -> SystemSpec {
    SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap()
}
fn m5b() -> ModelSpec {
    ModelSpec::from_calculon_json(include_str!("../upstream/models/megatron-5B.json"), "5B").unwrap()
}
fn llama() -> ModelSpec {
    ModelSpec::from_hf_config(include_str!("fixtures/hf/TinyLlama_TinyLlama-1.1B-Chat-v1.0.config.json"), "tinyllama", 2048).unwrap()
}
fn base() -> Strategy {
    let mut s = Strategy::simple(1, 8, 2, Dtype::Float16, Recompute::AttnOnly);
    s.tp = 4;
    s.dp = 2;
    s.num_procs = 8;
    s.global_batch = 16;
    s.dp_net = 1;
    s.pp_net = 1;
    s
}

#[test]
fn every_searched_strategy_passes_the_sanity_checks_and_the_product_holds() {
    let mut sp = SearchSpace::new(16, 32, Dtype::Float16);
    sp.threads = 4;
    let out = search(&m5b(), &a100(), &sp, None).unwrap();
    assert!(out.results.len() > 100);
    for r in out.results.iter().step_by(7) {
        let st = &r.item.strategy;
        assert_eq!(st.tp * st.pp * st.dp, st.num_procs);
        let again = evaluate(&m5b(), &a100(), st).unwrap();
        assert_eq!(again.total_time, r.step_s, "evaluation is deterministic");
        let s = &r.item.stats;
        let parts = s.fw_time
            + s.bw_time
            + s.optim_time
            + s.fw_offload_overhead
            + s.bw_offload_overhead
            + s.recompute_time
            + s.recomm_exposed
            + s.bubble
            + s.tp_exposed
            + s.pp_exposed
            + s.dp_exposed
            + s.vocab_time
            + s.sync_exposed;
        assert!((parts - s.total_time).abs() < 1e-9 * s.total_time);
        assert!(s.total_efficiency > 0.0 && s.total_efficiency <= 1.0, "{} mfu {}", st.summary(), s.total_efficiency);
    }
}

#[test]
fn more_bandwidth_never_slows_a_step() {
    let m = m5b();
    let sys = a100();
    let mut st = base();
    st.dp_overlap = true;
    st.tp_overlap = Overlap::Ring;
    let t0 = evaluate(&m, &sys, &st).unwrap().total_time;
    let mut prev = t0;
    for k in [1.5, 2.0, 4.0, 8.0] {
        // scale every network efficiency up (clamped at 1.0), which can only speed communication up
        let faster = sys.with_multipliers(1.0, 1.0, 1.0, &[k, k]);
        let t = evaluate(&m, &faster, &st).unwrap().total_time;
        assert!(t <= prev + 1e-12, "k={k}: {t} > {prev}");
        prev = t;
    }
    assert!(prev < t0, "and a faster network does help this strategy");
    // same for HBM bandwidth efficiency and matrix-engine efficiency
    let t_mem = evaluate(&m, &sys.with_multipliers(1.0, 1.0, 1.5, &[]), &st).unwrap().total_time;
    let t_mat = evaluate(&m, &sys.with_multipliers(1.3, 1.0, 1.0, &[]), &st).unwrap().total_time;
    assert!(t_mem <= t0 && t_mat <= t0);
}

#[test]
fn full_recompute_costs_time_and_saves_memory() {
    let m = m5b();
    let sys = a100();
    let mut st = base();
    let mk = |st: &Strategy, r| {
        let mut x = st.clone();
        x.recompute = r;
        evaluate(&m, &sys, &x).unwrap()
    };
    st.micro_batch = 1;
    let none = mk(&st, Recompute::None);
    let sel = mk(&st, Recompute::AttnOnly);
    let full = mk(&st, Recompute::Full);
    assert!(none.total_time < sel.total_time && sel.total_time < full.total_time);
    assert!(none.tier1_req > sel.tier1_req && sel.tier1_req > full.tier1_req);
    assert_eq!(none.recompute_time, 0.0);
    // Full recompute re-runs the forward pass once: about a third of fw+bw is added back.
    let ratio = full.recompute_time / full.fw_time;
    assert!(ratio > 0.9 && ratio < 1.1, "recompute/forward = {ratio}");
}

#[test]
fn contradictory_strategies_are_rejected_not_estimated() {
    let m = m5b();
    let sys = a100();
    let mut st = base();
    st.tp = 3; // 4096 hidden is not divisible by 3, and 3 * 2 != 8 procs
    assert!(matches!(evaluate(&m, &sys, &st), Err(PerfError::Invalid(_))));
    let mut st = base();
    st.tp = 16;
    st.dp = 1;
    st.num_procs = 16;
    st.global_batch = 16;
    assert!(matches!(evaluate(&m, &sys, &st), Err(PerfError::Infeasible(_))), "16 ranks do not fit the 8-GPU NVLink tier");
}

#[test]
fn pipeline_bubble_follows_the_1f1b_formula() {
    let m = m5b(); // 24 blocks
    let sys = a100();
    let mut st = Strategy::simple(1, 16, 1, Dtype::Float16, Recompute::AttnOnly);
    st.pp = 4;
    st.num_procs = 4;
    st.pp_net = 1;
    let s = evaluate(&m, &sys, &st).unwrap();
    // bubble = (pp - 1) * (time of one microbatch through this rank's chunk, forward + backward)
    let per_mb = (s.fw_time + s.bw_time + s.recompute_time) / s.num_microbatches as f64;
    let expect = 3.0 * per_mb;
    assert!((s.bubble - expect).abs() / expect < 0.02, "bubble {} vs 3 microbatches {}", s.bubble, expect);
    // more microbatches amortise the bubble; interleaving divides it
    st.global_batch = 64;
    let many = evaluate(&m, &sys, &st).unwrap();
    assert!(many.bubble / many.total_time < s.bubble / s.total_time);
    let mut il = st.clone();
    il.pp_interleave = 2;
    let i = evaluate(&m, &sys, &il).unwrap();
    assert!(i.bubble < many.bubble, "interleaving 2 shrinks the bubble");
}

#[test]
fn data_parallel_collective_costs_something_and_overlap_hides_part_of_it() {
    let m = llama();
    let sys = a100();
    let mut st = Strategy::simple(8, 64, 1, Dtype::Float16, Recompute::AttnOnly);
    st.dp_net = 1;
    let no = evaluate(&m, &sys, &st).unwrap();
    assert!(no.dp_exposed > 0.0 && no.dp_exposed == no.dp_link);
    st.dp_overlap = true;
    let ov = evaluate(&m, &sys, &st).unwrap();
    assert!(ov.dp_exposed < no.dp_exposed && ov.dp_link == no.dp_link);
    st.dp_overlap = false;
    st.opt_shard = true;
    let sh = evaluate(&m, &sys, &st).unwrap();
    assert!(sh.optimizer_space < no.optimizer_space / 7.0, "optimizer state is divided by dp");
    let one = Strategy::simple(1, 8, 2, Dtype::Float16, Recompute::AttnOnly);
    assert_eq!(evaluate(&m, &sys, &one).unwrap().dp_exposed, 0.0);
}

#[test]
fn sequence_parallelism_shrinks_activations() {
    let m = m5b();
    let sys = a100();
    let mut st = Strategy::simple(1, 8, 1, Dtype::Float16, Recompute::None);
    st.tp = 8;
    st.num_procs = 8;
    st.dp = 1;
    st.global_batch = 8;
    let ar = evaluate(&m, &sys, &st).unwrap();
    st.tp_comm = TpComm::RsAg;
    let sp = evaluate(&m, &sys, &st).unwrap();
    assert!(sp.act_space < ar.act_space);
}

// ---- new terms: vocabulary, GQA, SwiGLU, flash, tied embeddings, WAN sync ----

#[test]
fn vocab_terms_add_time_and_memory_and_scale_with_the_vocabulary() {
    let sys = a100();
    let st = Strategy::simple(1, 4, 2, Dtype::Bfloat16, Recompute::Full);
    let mut m = llama();
    let with = evaluate(&m, &sys, &st).unwrap();
    m.vocab = 0;
    let without = evaluate(&m, &sys, &st).unwrap();
    assert!(with.vocab_time > 0.0 && without.vocab_time == 0.0);
    assert!(with.total_time > without.total_time && with.tier1_req > without.tier1_req);
    // LM head forward = 2*tokens*h*V flops; at 4 sequences x 2048 tokens that is the lower bound of the head's matrix time.
    let head_flops = 2.0 * (4.0 * 2048.0) * m.hidden as f64 * 32000.0;
    let peak = 312e12;
    assert!(with.vocab_time > 3.0 * head_flops / peak, "fw + agrad + wgrad of the head cannot beat peak");
    let mut big = llama();
    big.vocab = 128_000;
    let bigger = evaluate(&big, &sys, &st).unwrap();
    assert!(bigger.vocab_time > 3.0 * with.vocab_time && bigger.vocab_mem > 3.0 * with.vocab_mem);
}

#[test]
fn logits_memory_is_large_for_small_models_with_big_vocabularies() {
    let sys = a100();
    let st = Strategy::simple(1, 8, 8, Dtype::Bfloat16, Recompute::Full);
    let mut m = llama();
    m.vocab = 128_256;
    let s = evaluate(&m, &sys, &st).unwrap();
    // bf16 logits + fp32 cross-entropy copy for 8 x 2048 tokens: at least 16384 * 128256 * (2 + 4) bytes = 11.7 GiB
    assert!(s.vocab_mem > 11.0 * 1073741824.0, "{}", s.vocab_mem / 1073741824.0);
}

#[test]
fn tied_embeddings_save_weight_memory() {
    let sys = a100();
    let st = Strategy::simple(1, 2, 1, Dtype::Bfloat16, Recompute::Full);
    let mut tied = llama();
    tied.tied_emb = true;
    let mut untied = llama();
    untied.tied_emb = false;
    let a = evaluate(&tied, &sys, &st).unwrap();
    let b = evaluate(&untied, &sys, &st).unwrap();
    assert!(a.vocab_mem < b.vocab_mem);
    let table = 32000.0 * 2048.0;
    // untied holds a second table: weights 2 + grads 2 + fp32 master/moments 12 bytes per parameter
    assert!(((b.vocab_mem - a.vocab_mem) - table * 16.0).abs() < 0.02 * table * 16.0);
}

#[test]
fn gqa_and_swiglu_change_flops_and_parameters_as_the_architecture_says() {
    let sys = a100();
    let st = Strategy::simple(1, 2, 1, Dtype::Bfloat16, Recompute::None);
    let mut mha = llama();
    mha.kv_heads = mha.heads;
    mha.vocab = 0;
    let mut gqa = mha.clone();
    gqa.kv_heads = 4;
    let a = evaluate(&mha, &sys, &st).unwrap();
    let b = evaluate(&gqa, &sys, &st).unwrap();
    assert!(b.block.fw_flops < a.block.fw_flops && b.block.params < a.block.params);
    let dropped = (mha.kv_dim() - gqa.kv_dim()) as f64 * mha.hidden as f64 * 2.0;
    assert_eq!(a.block.params - b.block.params, dropped, "K and V projections shrink by the dropped kv width");
    let mut gelu = mha.clone();
    gelu.mlp = Mlp::Gelu;
    let g = evaluate(&gelu, &sys, &st).unwrap();
    assert_eq!(a.block.params - g.block.params, (mha.hidden * mha.ffn) as f64, "SwiGLU has the third matrix");
}

#[test]
fn flash_attention_drops_the_quadratic_activation_and_traffic() {
    let sys = a100();
    let mut st = Strategy::simple(1, 1, 1, Dtype::Bfloat16, Recompute::None);
    let mut m = llama();
    m.seq = 4096;
    m.vocab = 0;
    let plain = evaluate(&m, &sys, &st).unwrap();
    st.flash_attn = true;
    let flash = evaluate(&m, &sys, &st).unwrap();
    assert!(flash.act_space < plain.act_space * 0.5, "{} vs {}", flash.act_space, plain.act_space);
    assert!(flash.block.fw_mem_accessed < plain.block.fw_mem_accessed);
    assert!(flash.total_time < plain.total_time);
    // same forward FLOPs for the attention matmuls (the fused layer counts exactly the two batched matmuls)
    let d = (flash.block.fw_flops - plain.block.fw_flops).abs() / plain.block.fw_flops;
    assert!(d < 0.01, "{d}");
}

fn with_wan(gbps: f64) -> (SystemSpec, usize) {
    let mut s = a100();
    let id = s.push_tier(NetTier::wan(gbps, 0.08, 0.9, 0.1).unwrap());
    (s, id)
}

#[test]
fn wan_sync_policies_order_as_the_model_predicts_and_leave_compute_unchanged() {
    let m = llama();
    let (sys, wan) = with_wan(0.5);
    let mut st = Strategy::simple(8, 32, 2, Dtype::Bfloat16, Recompute::Full);
    st.dp_net = 1;
    // Sync over the datacentre tier (tier 1) is Calculon's collective.
    let sync = evaluate(&m, &sys, &st).unwrap();
    let mut over_wan = st.clone();
    over_wan.dp_net = wan;
    let sync_wan = evaluate(&m, &sys, &over_wan).unwrap();
    let mut local = st.clone();
    local.sync = SyncPolicy::LocalSgd { h: 64, wan_net: wan, overlap: true, sync_bytes: 2.0 };
    let l = evaluate(&m, &sys, &local).unwrap();
    let mut distro = st.clone();
    distro.sync = SyncPolicy::Distro { topk: 8, chunk: 64, quantize_1bit: true, wan_net: wan };
    let d = evaluate(&m, &sys, &distro).unwrap();
    // A per-step all-reduce of a 1B model over 0.5 GB/s WAN is far worse than anything else.
    assert!(sync_wan.total_time > 5.0 * sync.total_time);
    assert!(l.total_time < sync_wan.total_time / 5.0 && d.total_time < sync_wan.total_time / 2.0);
    // Compute is identical across policies: only the exchange differs.
    assert_eq!(l.fw_time, sync.fw_time);
    assert_eq!(d.bw_time, sync.bw_time);
    assert!(l.sync_exposed > 0.0 && l.dp_exposed == 0.0 && d.dp_exposed == 0.0);
    assert!(d.sync_payload_bytes < 0.15 * m.num_parameters() as f64 * 2.0);
    assert!(l.sync_mem > 0.0 && d.tier1_req > sync.tier1_req - 1.0);
    // a slower WAN link slows both
    let (slow, w2) = with_wan(0.05);
    let mut local2 = local.clone();
    local2.sync = SyncPolicy::LocalSgd { h: 64, wan_net: w2, overlap: true, sync_bytes: 2.0 };
    let mut distro2 = distro.clone();
    distro2.sync = SyncPolicy::Distro { topk: 8, chunk: 64, quantize_1bit: true, wan_net: w2 };
    assert!(evaluate(&m, &slow, &local2).unwrap().total_time >= l.total_time);
    assert!(evaluate(&m, &slow, &distro2).unwrap().total_time > d.total_time);
    // Local SGD cost falls as h grows
    let mut h4 = local.clone();
    h4.sync = SyncPolicy::LocalSgd { h: 4, wan_net: wan, overlap: false, sync_bytes: 2.0 };
    let mut h256 = h4.clone();
    h256.sync = SyncPolicy::LocalSgd { h: 256, wan_net: wan, overlap: false, sync_bytes: 2.0 };
    assert!(evaluate(&m, &sys, &h4).unwrap().sync_exposed > 10.0 * evaluate(&m, &sys, &h256).unwrap().sync_exposed);
}

#[test]
fn search_with_a_wan_policy_never_uses_the_wan_tier_for_tp_or_pp() {
    let m = llama();
    let (sys, wan) = with_wan(1.0);
    let mut sp = SearchSpace::new(8, 32, Dtype::Bfloat16);
    sp.threads = 2;
    sp.sync = SyncPolicy::Distro { topk: 8, chunk: 64, quantize_1bit: false, wan_net: wan };
    let out = search(&m, &sys, &sp, Some(5)).unwrap();
    assert!(!out.results.is_empty());
    for r in out.results {
        let st = r.item.strategy;
        assert!(st.tp_net != wan && st.pp_net != wan);
        assert!(!st.opt_shard && !st.dp_overlap);
    }
}

#[test]
fn estimator_end_to_end_for_a_small_llama_run() {
    let est = PerfEstimator {
        model: llama(),
        system: a100(),
        choice: StrategyChoice::Search(Box::new(SearchSpace::new(8, 32, Dtype::Bfloat16))),
        calibration: None,
    };
    let e = est.estimate(&Query { tokens: Some(1_000_000_000), ..Query::default() }).unwrap();
    let step = e.step_s.unwrap();
    let total = e.total_s.unwrap();
    assert_eq!(step.hi, 2.0 * step.p50);
    assert!(total.p50 > 0.0 && e.mfu.unwrap() > 0.05);
    assert_eq!(e.canonical_json().unwrap(), e.canonical_json().unwrap());
}

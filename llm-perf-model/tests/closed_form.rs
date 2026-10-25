// SPDX-License-Identifier: Apache-2.0
//! Parameter counts against known HuggingFace configs, and FLOPs against the 6ND + attention closed form.
//!
//! Ground truth for the parameter counts is the sum of tensor shapes in each model's safetensors header, read from
//! huggingface.co on 2026-10-25 (HTTP range request of the header), not recalled:
//!   TinyLlama-1.1B-Chat-v1.0   1,100,048,384
//!   unsloth/Llama-3.2-1B       1,235,814,400 (tied embeddings)
//!   NousResearch/Llama-2-7b-hf 6,738,415,616 = (model.safetensors.index.json total_size 13,476,839,424 - 8,192 bytes of
//!                              fp32 rotary inv_freq buffers) / 2
//!   unsloth/llama-3-8b         8,030,261,248 = total_size 16,060,522,496 / 2
//!   openai-community/gpt2      124,439,808 = header sum 137,022,720 - 12 * 1024 * 1024 causal-mask buffers

use llm_perf_model::layers::Ctx;
use llm_perf_model::model::ModelSpec;
use llm_perf_model::strategy::{Recompute, Strategy};
use llm_perf_model::system::{Dtype, SystemSpec};
use llm_perf_model::{block, evaluate};

fn hf(name: &str, text: &str) -> ModelSpec {
    ModelSpec::from_hf_config(text, name, 0).unwrap()
}

#[test]
fn parameter_counts_match_the_safetensors_headers_exactly() {
    let cases = [
        ("tinyllama", include_str!("fixtures/hf/TinyLlama_TinyLlama-1.1B-Chat-v1.0.config.json"), 1_100_048_384u64),
        ("llama-3.2-1b", include_str!("fixtures/hf/unsloth_Llama-3.2-1B.config.json"), 1_235_814_400),
        ("llama-2-7b", include_str!("fixtures/hf/NousResearch_Llama-2-7b-hf.config.json"), 6_738_415_616),
        ("llama-3-8b", include_str!("fixtures/hf/unsloth_llama-3-8b.config.json"), 8_030_261_248),
        ("gpt2", include_str!("fixtures/hf/openai-community_gpt2.config.json"), 124_439_808),
    ];
    for (name, cfg, want) in cases {
        let m = hf(name, cfg);
        assert_eq!(m.num_parameters(), want, "{name}");
    }
}

#[test]
fn tied_embeddings_are_counted_once() {
    let m = hf("l32", include_str!("fixtures/hf/unsloth_Llama-3.2-1B.config.json"));
    assert!(m.tied_emb);
    let mut untied = m.clone();
    untied.tied_emb = false;
    assert_eq!(untied.num_parameters() - m.num_parameters(), m.vocab * m.hidden);
}

fn a100() -> SystemSpec {
    SystemSpec::from_json(include_str!("../upstream/systems/a100_80g.json"), "a100").unwrap()
}

/// Forward+backward matmul FLOPs per rank at tp=pp=dp=1, no recompute, summed over the layers, equal the closed form
/// `tokens * (6 * matmul_params + 12 * layers * seq * q_dim + 6 * vocab * hidden)` plus a small element-wise remainder.
#[test]
fn flops_follow_6nd_plus_attention() {
    for (name, cfg) in [
        ("tinyllama", include_str!("fixtures/hf/TinyLlama_TinyLlama-1.1B-Chat-v1.0.config.json")),
        ("llama-3.2-1b", include_str!("fixtures/hf/unsloth_Llama-3.2-1B.config.json")),
    ] {
        let mut m = hf(name, cfg);
        m.seq = 2048;
        let sys = a100();
        let mut st = Strategy::simple(1, 4, 4, Dtype::Bfloat16, Recompute::Full);
        st.training = true;
        let s = evaluate(&m, &sys, &st);
        // 4 x 2048 tokens of a 1B model with full recompute and a 128k vocabulary can exceed 80 GiB; use the stats anyway.
        let stats = match s {
            Ok(x) => x,
            Err(_) => {
                st.micro_batch = 1;
                evaluate(&m, &sys, &st).unwrap()
            }
        };
        let tokens = (st.global_batch * m.seq) as f64;
        let closed = m.flops_per_token_closed_form() * tokens;
        // useful_flops includes forward, backward and the optimizer (11 per weight), not recompute.
        let optim = 11.0 * m.num_parameters() as f64;
        let got = stats.useful_flops - optim;
        let rel = (got - closed) / closed;
        assert!(rel > 0.0 && rel < 0.03, "{name}: model {got:.4e} vs closed form {closed:.4e}, rel {rel:.4}");
    }
}

#[test]
fn six_nd_dominates_a_big_dense_model() {
    // Megatron-530B style: attention at seq 2048 is a few percent of 6*N*D, not more.
    let m = ModelSpec::from_calculon_json(include_str!("../upstream/models/turing-530B.json"), "530B").unwrap();
    let per_token = m.flops_per_token_closed_form();
    let six_n = 6.0 * m.num_parameters() as f64;
    assert!(per_token > six_n * 0.97 && per_token < six_n * 1.10, "{per_token:e} vs {six_n:e}");
}

#[test]
fn block_flops_scale_linearly_with_tokens() {
    let m = hf("tl", include_str!("fixtures/hf/TinyLlama_TinyLlama-1.1B-Chat-v1.0.config.json"));
    let sys = a100();
    let one = |mbs: u64| {
        let st = Strategy::simple(1, mbs, mbs, Dtype::Bfloat16, Recompute::None);
        let layers = block::build_block(&m, &st).unwrap();
        let cx = Ctx { sys: &sys, dtype: st.dtype };
        block::block_stats(&layers, &m, &st, &cx).unwrap().fw_flops
    };
    // attention is O(batch * s^2), also linear in the number of sequences
    assert!((one(4) / one(1) - 4.0).abs() < 1e-9);
}

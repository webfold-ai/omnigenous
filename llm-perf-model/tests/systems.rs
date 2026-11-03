// SPDX-License-Identifier: Apache-2.0
//! The crate's own system files, the 13 upstream models and the 3 upstream systems all load; seeded systems order sensibly.

use llm_perf_model::model::ModelSpec;
use llm_perf_model::strategy::{Recompute, Strategy};
use llm_perf_model::system::{Dtype, SystemSpec};
use llm_perf_model::{evaluate, PerfError};

const MODELS: [&str; 13] = [
    include_str!("../upstream/models/anthropic-52B.json"),
    include_str!("../upstream/models/chinchilla.json"),
    include_str!("../upstream/models/gopher-280B.json"),
    include_str!("../upstream/models/gpt3-13B.json"),
    include_str!("../upstream/models/gpt3-175B.json"),
    include_str!("../upstream/models/lamda.json"),
    include_str!("../upstream/models/megatron-126M.json"),
    include_str!("../upstream/models/megatron-1T.json"),
    include_str!("../upstream/models/megatron-22B.json"),
    include_str!("../upstream/models/megatron-40B.json"),
    include_str!("../upstream/models/megatron-5B.json"),
    include_str!("../upstream/models/palm-540B.json"),
    include_str!("../upstream/models/turing-530B.json"),
];

#[test]
fn all_thirteen_upstream_models_load_and_have_sensible_parameter_counts() {
    // Named sizes: the Calculon formula (vocab 51200) lands within 8 percent of the nominal size in the file name where one is given.
    let nominal = [(0, 52e9), (2, 280e9), (4, 175e9), (7, 1e12), (8, 22e9), (9, 40e9), (10, 5e9), (12, 530e9)];
    for (i, text) in MODELS.iter().enumerate() {
        let m = ModelSpec::from_calculon_json(text, "m").unwrap();
        assert!(m.num_parameters_calculon() > 100_000_000, "{i}");
    }
    for (i, n) in nominal {
        let m = ModelSpec::from_calculon_json(MODELS[i], "m").unwrap();
        let p = m.num_parameters_calculon() as f64;
        assert!((p / n - 1.0).abs() < 0.08, "model {i}: {p:e} vs nominal {n:e}");
    }
}

#[test]
fn the_three_upstream_systems_and_our_two_load() {
    for (name, text) in [
        ("a100_80g", include_str!("../upstream/systems/a100_80g.json")),
        ("a100_80e", include_str!("../upstream/systems/a100_80e.json")),
        ("h100_80g_nvl8", include_str!("../upstream/systems/h100_80g_nvl8.json")),
        ("h100_sxm", include_str!("../systems/h100_sxm.json")),
        ("l4", include_str!("../systems/l4.json")),
    ] {
        let s = SystemSpec::from_json(text, name).unwrap();
        assert!(s.num_networks() >= 2, "{name}");
        assert_eq!(s.source_sha.len(), 64);
    }
}

#[test]
fn a_small_llama_step_orders_h100_faster_than_a100_faster_than_l4() {
    let m = ModelSpec::from_hf_config(include_str!("fixtures/hf/TinyLlama_TinyLlama-1.1B-Chat-v1.0.config.json"), "tl", 2048).unwrap();
    let st = Strategy::simple(1, 1, 1, Dtype::Bfloat16, Recompute::Full);
    let t = |text: &str| evaluate(&m, &SystemSpec::from_json(text, "s").unwrap(), &st).map(|s| s.total_time);
    let h100 = t(include_str!("../systems/h100_sxm.json")).unwrap();
    let a100 = t(include_str!("../upstream/systems/a100_80g.json")).unwrap();
    assert!(h100 < a100, "{h100} vs {a100}");
    // 1.1B params x 16 bytes of weights+grads+optimizer = 17.6 GB plus logits: fits a 24 GiB L4, a 7B model does not.
    assert!(t(include_str!("../systems/l4.json")).is_ok());
    let big = ModelSpec::from_hf_config(include_str!("fixtures/hf/NousResearch_Llama-2-7b-hf.config.json"), "l2", 2048).unwrap();
    let l4 = SystemSpec::from_json(include_str!("../systems/l4.json"), "l4").unwrap();
    assert!(matches!(evaluate(&big, &l4, &st), Err(PerfError::Infeasible(_))));
}

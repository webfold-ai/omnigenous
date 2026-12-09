use super::chunk_prefill_tests::SCHEDULE_LOCK;
use super::tiers_tests::{COUNTER_LOCK, ENV_LOCK};
use super::*;
use crate::serve::{Engine, GenParams, Precision};
use apeiron::crypto::sha256::sha256;
use modelfold::auto::guard::{Guard, Sketch};
use modelfold::auto::switchyard::{Destination, Endpoint, Need, Switchyard, Tier};
use modelfold::simt::Carrier;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-foldprof-{tag}-{}-{}",
        std::process::id(),
        TEST_SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn tiny_qwen4_fixture1() -> String {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir).join("tiny-qwen4-00001-of-00002.gguf");
    assert!(
        p.is_file(),
        "tiny Qwen4 GGUF fixture missing at {}",
        p.display()
    );
    p.to_string_lossy().into_owned()
}

fn next_f64(st: &mut u64) -> f64 {
    *st ^= *st << 13;
    *st ^= *st >> 7;
    *st ^= *st << 17;
    ((*st >> 11) as f64) / ((1u64 << 53) as f64)
}

fn populate_synthetic_shard(
    weights_sha: [u8; 32],
    corpus_id: &str,
    seed: u64,
    n_trajs: usize,
    toks_per_traj: usize,
) -> FoldShard {
    let mut rng = seed | 1;
    let (layers, experts, top_k, hidden) = (3usize, 8usize, 2usize, 64usize);
    let shard = FoldShard::new(
        weights_sha,
        "UD-Q4_K_M",
        corpus_id,
        layers,
        experts,
        top_k,
        hidden,
        4,
    );
    begin_capture_session(shard);
    for _ in 0..n_trajs {
        capture_begin_trajectory(toks_per_traj);
        for _t in 0..toks_per_traj {
            for l in 0..layers {
                let mut h2 = vec![0.0f64; hidden];
                for v in &mut h2 {
                    *v = (next_f64(&mut rng) - 0.5) * 2.0;
                }
                let mut logits = vec![0.0f64; experts];
                for lg in &mut logits {
                    *lg = (next_f64(&mut rng) - 0.5) * 6.0;
                }
                let mut ord: Vec<usize> = (0..experts).collect();
                ord.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let sel: Vec<(usize, f64, f64)> = ord[..top_k]
                    .iter()
                    .enumerate()
                    .map(|(rank, &e)| {
                        let gw = 0.7 / (rank as f64 + 1.0);
                        let y_norm = 0.5 + 3.0 * next_f64(&mut rng);
                        (e, gw, y_norm)
                    })
                    .collect();
                record_moe_step(l, &[&h2], &[&logits], &[&sel]);
            }
        }
    }
    finish_capture_session().expect("capture session")
}

#[test]
fn sha256_streaming_matches_apeiron_sha256() {
    for len in [0usize, 1, 55, 56, 63, 64, 65, 128, 1000, 131_077] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) % 251) as u8).collect();
        let expected = sha256(&data);
        let mut h = Sha256Hasher::new();
        for chunk in data.chunks(17) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), expected, "mismatch at len={len}");
    }
    let dir = temp_dir("shafile");
    let fp = dir.join("blob.bin");
    let blob: Vec<u8> = (0..25_000usize).map(|i| (i % 256) as u8).collect();
    std::fs::write(&fp, &blob).unwrap();
    let got = compute_file_sha256(fp.to_str().unwrap()).expect("file sha");
    assert_eq!(got, sha256(&blob));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fold_shard_exact_merge_order_free_and_exact_unfold_all_six_folds() {
    let sha = [0x42u8; 32];
    let c1 = populate_synthetic_shard(sha, "c1", 0x1111, 3, 12);
    let c2 = populate_synthetic_shard(sha, "c2", 0x2222, 4, 10);
    let c3 = populate_synthetic_shard(sha, "c3", 0x3333, 2, 15);

    // Commutative & associative merge
    let m12 = FoldShard::mix(&[(1, &c1), (1, &c2)], "mix12").expect("mix12");
    let m21 = FoldShard::mix(&[(1, &c2), (1, &c1)], "mix12").expect("mix21");
    FoldShard::verify_equal(&m12, &m21).expect("order-free merge");

    // Exact unfold: (C1 + C2) - C2 == C1 across all 6 folds & canonical SHA-256
    let mut unfolded = m12.clone();
    unfolded.unfold(&c2).expect("unfold c2");
    FoldShard::verify_equal(&unfolded, &c1).expect("exact unfold C1");

    // CountLM reader distribution must also be bit-identical after merge + unfold
    let ctx: Vec<u8> = vec![0, 1, 2];
    for l in 0..c1.n_layers {
        let p_ref = c1.countlm[l].reader().dist(&ctx);
        let p_unf = unfolded.countlm[l].reader().dist(&ctx);
        assert_eq!(p_ref, p_unf, "CountLM reader dist drifted at layer {l}");
    }

    // Weighted dial: 3*C1 + 2*C2 + 1*C3, then unfold 2*C2 and 1*C3 -> 3*C1
    let mixed_w = FoldShard::mix(&[(3, &c1), (2, &c2), (1, &c3)], "weighted").expect("weighted mix");
    let mut restored = mixed_w.clone();
    restored.merge_weighted(&c2, -2).expect("subtract 2*C2");
    restored.merge_weighted(&c3, -1).expect("subtract 1*C3");
    restored.validate_nonnegative().expect("nonnegative");

    let expected_3c1 = FoldShard::mix(&[(3, &c1)], "weighted").expect("3*C1");
    FoldShard::verify_equal(&restored, &expected_3c1).expect("weighted mix/unfold exact");

    // Binary + JSON roundtrip
    let dir = temp_dir("shard_io");
    let p = dir.join("c1.wfshard");
    let (n_bytes, saved_sha) = c1.save(p.to_str().unwrap()).expect("save shard");
    assert!(n_bytes > 100);
    assert!(dir.join("c1.wfshard.json").is_file(), "JSON manifest written");
    let reloaded = FoldShard::load(p.to_str().unwrap()).expect("load shard");
    FoldShard::verify_equal(&reloaded, &c1).expect("disk roundtrip");
    assert_eq!(reloaded.canonical_sha256(), saved_sha);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fold_shard_refuses_incompatible_merge_and_negative_unfold() {
    let c1 = populate_synthetic_shard([0x11u8; 32], "c1", 0x11, 2, 8);
    let wrong_hash = populate_synthetic_shard([0x22u8; 32], "c2", 0x22, 2, 8);
    assert!(
        FoldShard::mix(&[(1, &c1), (1, &wrong_hash)], "bad").is_err(),
        "must refuse mismatched weights_sha256"
    );

    let mut wrong_quant = populate_synthetic_shard([0x11u8; 32], "c2", 0x22, 2, 8);
    wrong_quant.quant_tag = "Q8_0".to_string();
    assert!(
        FoldShard::mix(&[(1, &c1), (1, &wrong_quant)], "badq").is_err(),
        "must refuse mismatched quant_tag"
    );

    let big_c2 = populate_synthetic_shard([0x11u8; 32], "c2", 0x99, 5, 20);
    let mut only_c1 = c1.clone();
    assert!(
        only_c1.unfold(&big_c2).is_err(),
        "must refuse unfolding a corpus not included"
    );
}

#[test]
fn gram_ridge_solver_exact_and_invariant_under_merge_unfold() {
    let sha = [0x55u8; 32];
    let c1 = populate_synthetic_shard(sha, "c1", 0xaaa, 6, 40);
    let c2 = populate_synthetic_shard(sha, "c2", 0xbbb, 4, 30);

    let (heads_c1, rep_c1) = fit_route_heads(&c1, 1.0).expect("fit c1");
    for s in &rep_c1.pairs {
        assert!(
            s.max_solve_residual < 1e-8,
            "normal equation residual too high: {}",
            s.max_solve_residual
        );
        assert!(s.eff_rank_df > 0.0 && s.eff_rank_df <= c1.n_experts as f64);
    }

    let mut mixed = FoldShard::mix(&[(1, &c1), (1, &c2)], "mix").expect("mix");
    mixed.unfold(&c2).expect("unfold");
    let (heads_unf, _) = fit_route_heads(&mixed, 1.0).expect("fit unfolded");

    for (pa, pb) in heads_c1.pairs.iter().zip(&heads_unf.pairs) {
        assert_eq!(pa.mean, pb.mean);
        assert_eq!(pa.scale, pb.scale);
        assert_eq!(pa.bias, pb.bias);
        assert_eq!(pa.w, pb.w);
    }

    // Legacy SFHEAD01 compatibility check
    let sf_bytes = route_heads_to_sfhead01(&heads_c1);
    let parsed = RouteHeads::parse(&sf_bytes).expect("SFHEAD01 roundtrip");
    assert_eq!(parsed.n, heads_c1.n);
    assert_eq!(parsed.pairs.len(), heads_c1.pairs.len());
}

#[test]
fn saliency_tier_plan_differs_from_raw_count_when_norms_diverge_and_obeys_p1_p3() {
    let sha = [0x77u8; 32];
    // Expert 0: seen 10 times with tiny norm 0.05 (total REAP = 0.5)
    // Expert 1: seen 3 times with large norm 10.0 (total REAP = 30.0)
    // Expert 2: seen 2 times with large norm 12.0 (total REAP = 24.0)
    let shard = FoldShard::new(sha, "Q4_K_M", "sal", 1, 4, 2, 16, 4);
    begin_capture_session(shard);
    capture_begin_trajectory(12);
    let h2 = vec![1.0f64; 16];
    let logits = vec![1.0f64; 4];
    for _ in 0..10 {
        record_moe_step(0, &[&h2], &[&logits], &[&[(0, 1.0, 0.05)]]);
    }
    for _ in 0..3 {
        record_moe_step(0, &[&h2], &[&logits], &[&[(1, 1.0, 10.0)]]);
    }
    for _ in 0..2 {
        record_moe_step(0, &[&h2], &[&logits], &[&[(2, 1.0, 12.0)]]);
    }
    let shard = finish_capture_session().expect("shard");

    let count_traffic = shard.tier_traffic(TierWeightMode::Count);
    let reap_traffic = shard.tier_traffic(TierWeightMode::ReapSaliency);
    let bytes = vec![100u64; 4];
    let caps = tier_caps(0, 200); // fits 2 experts in tier 1

    let count_plan = plan_expert_tiers(&count_traffic[0], &bytes, &caps).expect("count plan");
    let reap_plan = plan_expert_tiers(&reap_traffic[0], &bytes, &caps).expect("reap plan");

    assert_eq!(count_plan, vec![1, 1, 2, 2], "T1 picks expert 0 and 1");
    assert_eq!(
        reap_plan,
        vec![2, 1, 1, 2],
        "REAP saliency promotes experts 1 and 2 over low-norm expert 0"
    );

    // Also verify Lloyd + choose_expert_format cold format analysis
    let cold = shard.lloyd_cold_analysis(32, 500).expect("lloyd cold");
    assert_eq!(cold[0].prune_order[0].0, 3, "unused expert 3 pruned first");
    assert_eq!(cold[0].prune_order[1].0, 0, "low-saliency expert 0 pruned before 1/2");
}

#[test]
fn wfprof_roundtrip_and_fail_closed_hash_rejection_on_tiny_qwen4_gguf() {
    let _eg = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _cg = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _sg = SCHEDULE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let gpath = tiny_qwen4_fixture1();
    let weights_sha = compute_file_sha256(&gpath).expect("fixture sha");
    let quant_tag = detect_quant_tag(&gpath);

    let engine_base = Engine::load_qwen4_with_profile(&gpath, Precision::Q4, None, None)
        .expect("load tiny qwen4 baseline");
    let cfg = engine_base.config();
    let shard = FoldShard::new(
        weights_sha,
        &quant_tag,
        "tiny-cal",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        4,
    );
    begin_capture_session(shard);
    let prompt: Vec<usize> = (0..16).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    capture_begin_trajectory(prompt.len());
    let base_logits = engine_base.prefill_qwen4_chunked(&prompt, 0, 0);
    let shard = finish_capture_session().expect("captured tiny shard");
    assert_eq!(shard.token_count, prompt.len() as i64);
    assert!(shard.t1[0].iter().sum::<i64>() > 0);

    let dir = temp_dir("wfprof_tiny");
    for heads_f16 in [false, true] {
        let (prof, _, _) =
            WfProfile::from_shard(&shard, TierWeightMode::ReapSaliency, 10.0, heads_f16, cfg.moe_dff, 500)
                .expect("build wfprof");
        let pfile = dir.join(if heads_f16 { "m_f16.wfprof" } else { "m_f32.wfprof" });
        let nbytes = prof.save(pfile.to_str().unwrap()).expect("save wfprof");
        assert!(nbytes > 64);

        let loaded_prof = WfProfile::load(pfile.to_str().unwrap()).expect("reload wfprof");
        let opts = TierOpts {
            device_budget: 0,
            cpu_budget: expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff),
            traffic: None,
        };
        let eng_prof = Engine::load_qwen4_with_profile(&gpath, Precision::Q4, Some(opts), Some(&loaded_prof))
            .expect("load tiny qwen4 with valid wfprof");
        let prof_logits = eng_prof.prefill_qwen4_chunked(&prompt, 0, 0);
        assert!(
            base_logits
                .iter()
                .zip(&prof_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "valid wfprof tiered load must stay bit-identical to baseline"
        );

        // Fail-closed on mismatched weights hash
        let mut bad_prof = loaded_prof;
        bad_prof.weights_sha256[0] ^= 0x01;
        let err = Engine::load_qwen4_with_profile(&gpath, Precision::Q4, None, Some(&bad_prof))
            .err()
            .expect("mismatched weights hash MUST fail closed");
        assert!(
            err.contains("weights_sha256 mismatch"),
            "refusal should name hash mismatch, got: {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn capture_chunked_prefill_matches_sequential_capture_on_qwen4_stack() {
    let _sg = SCHEDULE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Reuse the code-built qwen4 equivalence stack where delta_head_chunk is well-conditioned.
    let m = super::qwen4_prefill_tests::equiv_model_for_tests();
    let engine = Engine {
        model: m,
        precision: Precision::F16,
        spectral: None,
        adapter: None,
    };
    let cfg = engine.config();
    let toks: Vec<usize> = (0..12).map(|i| (i * 3 + 1) % cfg.vocab).collect();

    let s_seq = FoldShard::new(
        [0x99u8; 32],
        "F16",
        "seq",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        4,
    );
    begin_capture_session(s_seq);
    capture_begin_trajectory(toks.len());
    let _ = engine.prefill_qwen4_chunked(&toks, 0, 0);
    let seq_shard = finish_capture_session().expect("seq shard");

    let s_chk = FoldShard::new(
        [0x99u8; 32],
        "F16",
        "chk",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        4,
    );
    begin_capture_session(s_chk);
    capture_begin_trajectory(toks.len());
    let _ = engine.prefill_qwen4_chunked(&toks, 4, 6);
    let chk_shard = finish_capture_session().expect("chk shard");

    assert_eq!(seq_shard.token_count, chk_shard.token_count);
    assert_eq!(seq_shard.t1[0], chk_shard.t1[0], "layer 0 T1 exact");
    assert_eq!(
        seq_shard.countlm[0].nonzero_entries_sorted(),
        chk_shard.countlm[0].nonzero_entries_sorted(),
        "layer 0 CountLM exact between sequential and super-chunk capture"
    );
    let seq_reap: f64 = seq_shard.reap[0]
        .iter()
        .map(|r| r.total_saliency(seq_shard.reap_q_shift))
        .sum();
    let chk_reap: f64 = chk_shard.reap[0]
        .iter()
        .map(|r| r.total_saliency(chk_shard.reap_q_shift))
        .sum();
    assert!(
        (seq_reap - chk_reap).abs() < 1e-3,
        "layer 0 REAP closely matches ({seq_reap} vs {chk_reap})"
    );
}

#[test]
fn replan_after_prefill_updates_cache_priority_and_preserves_bit_identical_decode() {
    let _eg = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _cg = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // 1. Scale check at E=256, L=40
    let (l_count, e_count) = (40usize, 256usize);
    let mut states = Vec::with_capacity(l_count);
    for l in 0..l_count {
        let mut coact = vec![Vec::new(); e_count];
        for e in 0..e_count {
            coact[e].push((((e + 1) % e_count) as u16, 40_000));
            coact[e].push((((e + 7) % e_count) as u16, 20_000));
        }
        states.push(LayerProfileState {
            prior_traffic: (0..e_count).map(|e| (l as u64 + 1) * (e as u64 + 1)).collect(),
            t1_counts: vec![10; e_count],
            reap_total: vec![10.0; e_count],
            reap_mean: vec![1.0; e_count],
            coact_top8: coact,
        });
    }
    let state_refs: Vec<Option<&LayerProfileState>> = states.iter().map(Some).collect();
    let mut tally = PrefillRequestTally::new(l_count, e_count);
    for l in 0..l_count {
        tally.observe(l, &[(5, 0.8, 3.0), (19, 0.2, 2.0)]);
    }
    let exp_bytes = vec![1_966_080u64; e_count];
    let bytes_refs: Vec<&[u64]> = vec![exp_bytes.as_slice(); l_count];
    let caps = vec![tier_caps(0, 64 * 1_966_080); l_count];
    let rr = replan_all_layers(&state_refs, &tally, &bytes_refs, &caps, 0.5).expect("replan 40x256");
    assert_eq!(rr.plans.len(), l_count);
    assert!(rr.elapsed_us < 200_000, "replan took {} us", rr.elapsed_us);

    // 2. Live bit-identical decode on tiny Qwen4 fixture with SERVEFOLD_REPLAN=1
    let gpath = tiny_qwen4_fixture1();
    let sha = compute_file_sha256(&gpath).expect("sha");
    let eng_base = Engine::load_qwen4_with_profile(&gpath, Precision::Q4, None, None).expect("base");
    let cfg = eng_base.config();
    let shard = FoldShard::new(
        sha,
        &detect_quant_tag(&gpath),
        "replan-test",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        4,
    );
    begin_capture_session(shard);
    let prompt: Vec<usize> = (0..10).map(|i| (i * 3 + 2) % cfg.vocab).collect();
    capture_begin_trajectory(prompt.len());
    let _ = eng_base.prefill_qwen4_chunked(&prompt, 0, 0);
    let shard = finish_capture_session().expect("shard");
    let (prof, _, _) =
        WfProfile::from_shard(&shard, TierWeightMode::ReapSaliency, 10.0, false, cfg.moe_dff, 500)
            .expect("prof");
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff),
        traffic: None,
    };
    let eng_prof =
        Engine::load_qwen4_with_profile(&gpath, Precision::Q4, Some(opts), Some(&prof))
            .expect("load with prof");
    let p = GenParams {
        max_tokens: 6,
        temperature: 0.0,
        ..GenParams::default()
    };

    let mut sess_a = eng_base.new_session(&p);
    let out_a = eng_base.session_generate_stream(&mut sess_a, &prompt, &p, |_| true);

    std::env::set_var("SERVEFOLD_REPLAN", "1");
    let mut sess_b = eng_prof.new_session(&p);
    let out_b = eng_prof.session_generate_stream(&mut sess_b, &prompt, &p, |_| true);
    std::env::remove_var("SERVEFOLD_REPLAN");

    assert_eq!(out_a, out_b, "replan decode tokens must match baseline");
}

#[test]
fn switchyard_sketch_fleet_affinity_routing_with_domain_profiles() {
    // Domain A (math / AIME-style) vs Domain B (code / systems): each replica carries a
    // domain-tuned `<model>.wfprof`, and Switchyard + Sketch routes matching traffic onto it.
    let math_witnesses = vec![
        "Solve the AIME triangle polynomial equation modulo 1000".to_string(),
        "Compute the prime factorization of the binomial sum".to_string(),
        "Find the integer roots of the quadratic recurrence".to_string(),
    ];
    let code_witnesses = vec![
        "Implement a lock-free ring buffer in Rust with atomic indices".to_string(),
        "Optimize the Vulkan SPIR-V workgroup reduction kernel".to_string(),
        "Fix the async Tokio channel deadlock in the HTTP server".to_string(),
    ];

    let math_guard = Guard::calibrate(
        math_witnesses.iter().map(|s| Sketch::of(s)).collect(),
        100,
    );
    let math_yard = Switchyard::new(vec![
        Endpoint::new("qwen4-math-wfprof", "http://10.0.63.10:8081/v1", Tier::Small, 32768, false),
        Endpoint::new("qwen4-general-wfprof", "http://10.0.63.10:8082/v1", Tier::Frontier, 32768, false),
    ])
    .with_guard(math_guard);

    let code_guard = Guard::calibrate(
        code_witnesses.iter().map(|s| Sketch::of(s)).collect(),
        100,
    );
    let code_yard = Switchyard::new(vec![
        Endpoint::new("qwen4-code-wfprof", "http://10.0.63.10:8083/v1", Tier::Small, 32768, true),
        Endpoint::new("qwen4-general-wfprof", "http://10.0.63.10:8082/v1", Tier::Frontier, 32768, true),
    ])
    .with_guard(code_guard);

    let math_query = Need::new("Solve the AIME integer polynomial equation", 2048);
    match math_yard.route(&math_query) {
        Destination::Model { endpoint, .. } => assert_eq!(endpoint.name, "qwen4-math-wfprof"),
        Destination::Refused { reason } => panic!("unexpected refusal: {reason}"),
    }

    let code_query = Need::new("Implement a lock-free ring buffer in Rust", 2048).with_tools();
    match code_yard.route(&code_query) {
        Destination::Model { endpoint, .. } => assert_eq!(endpoint.name, "qwen4-code-wfprof"),
        Destination::Refused { reason } => panic!("unexpected refusal: {reason}"),
    }

    // Out-of-distribution query escalates to the general frontier replica.
    let ood_query = Need::new("Translate these Renaissance Venetian legal deeds into Latin", 2048);
    match math_yard.route(&ood_query) {
        Destination::Model { endpoint, .. } => assert_eq!(endpoint.name, "qwen4-general-wfprof"),
        Destination::Refused { reason } => panic!("unexpected refusal: {reason}"),
    }
}

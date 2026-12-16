//! The one-pass fold laws under test: the exact REAP kernels and their fixed-point-router
//! bridge, the group identity of every Abelian fold (associativity, commutativity, exact
//! unfold), the semilattice property of the maxima, the QSA fold's arithmetic, and the gate
//! audit's bound. Tests that name `tiny_qwen4_fixture1` need the box fixture directory
//! (`PEREGRINE_GGUF_FIXTURES`); the rest run anywhere the crate builds.

use super::chunk_prefill_tests::SCHEDULE_LOCK;
use super::tiers_tests::{COUNTER_LOCK, ENV_LOCK};
use super::*;
use crate::serve::{Engine, GenParams, Precision};
use apeiron::crypto::sha256::sha256;
use apeiron::engine::{gate_weights, route_topk as fixed_route_topk};
use apeiron::gpu::simt::Carrier;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

/// The fold sinks (capture, trace, re-plan tally) are process-global statics, so every test
/// that arms one holds this lock for its whole body: without it two parallel tests steal each
/// other's session.
static FOLD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fold_guard() -> std::sync::MutexGuard<'static, ()> {
    FOLD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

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

/// An observation of `expert` at `gate` whose output has exactly the L2 norm `norm` (a
/// one-hot output `[norm, 0, …]`), on the grid: `isqrt(ŷ²) = |ŷ| = q32_word(norm)`.
fn obs(expert: usize, gate: f64, norm: f64) -> ReapObservation {
    ReapObservation::new(expert, gate, &[norm])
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
    let mut shard = FoldShard::new(
        weights_sha,
        "UD-Q4_K_M",
        corpus_id,
        layers,
        experts,
        top_k,
        hidden,
        4,
    );
    // two QSA layers (1 and 2) with a 4-cell pool; the gate audit on, renormalised to 1.0
    shard.set_routing(true, 1.0);
    shard.set_kv_shape(&[0, 4, 4], 8, 2, 16, 2);
    begin_capture_session(shard);
    for _t in 0..n_trajs {
        capture_begin_trajectory(toks_per_traj);
        for tok in 0..toks_per_traj {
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
                // gate weights summing to 1 exactly, like a renormalised top-k
                let w0 = 0.5f64 + next_f64(&mut rng) * 0.25;
                let sel: Vec<ReapObservation> = ord[..top_k]
                    .iter()
                    .enumerate()
                    .map(|(rank, &e)| {
                        let gw = if rank == 0 { w0 } else { 1.0 - w0 };
                        let mut y = vec![0.0f64; 8];
                        for v in y.iter_mut() {
                            *v = (next_f64(&mut rng) - 0.5) * 4.0;
                        }
                        ReapObservation::new(e, gw, &y)
                    })
                    .collect();
                record_moe_step(l, &[&h2], &[&logits], &[&sel]);
            }
            // a QSA selection at every QSA layer: keep 2 of the visible pools, drifting by one
            // pool every other token so churn is non-zero
            for l in 1..layers {
                let pos = tok;
                let n_pool = (pos + 1) / 4;
                if n_pool >= 2 {
                    let first = (tok / 2) % (n_pool - 1);
                    record_qsa_select(l, pos, 4, &[first, first + 1]);
                }
            }
        }
    }
    finish_capture_session().expect("capture session")
}

// ── THE EXACT KERNELS ─────────────────────────────────────────────────────────────────────────────

#[test]
fn isqrt_is_exact_on_squares_and_floors_everywhere() {
    assert_eq!(isqrt_i128(-5), 0);
    assert_eq!(isqrt_i128(0), 0);
    assert_eq!(isqrt_i128(1), 1);
    assert_eq!(isqrt_i128(3), 1);
    assert_eq!(isqrt_i128(4), 2);
    assert_eq!(isqrt_i128(2_i128.pow(120)), 1_i128 << 60);
    // perfect squares and their floors either side
    for k in [
        1u64,
        2,
        3,
        7,
        255,
        256,
        4096,
        65_535,
        1 << 20,
        1 << 30,
        1 << 40,
        1 << 50,
    ] {
        let sq = i128::from(k) * i128::from(k);
        assert_eq!(isqrt_i128(sq), i128::from(k), "square {k}");
        assert_eq!(isqrt_i128(sq - 1), i128::from(k) - 1, "below square {k}");
        assert_eq!(isqrt_i128(sq + 1), i128::from(k), "above square {k}");
    }
    // the defining property r² ≤ n < (r+1)² over a dense range below 2^120, and agreement
    // with the f64 floor where f64 is exact (n < 2^52)
    let mut st = 0xdead_beefu64;
    for _ in 0..20_000 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let e = (st % 56) as u32;
        let n = i128::from(st) * (1_i128 << e) + i128::from(st >> 32) % (1_i128 << e.max(1));
        let r = isqrt_i128(n);
        assert!(
            r * r <= n && n < (r + 1) * (r + 1),
            "isqrt({n}) = {r} is not the floor"
        );
        if n < (1_i128 << 52) {
            let f = (n as f64).sqrt().floor();
            assert_eq!(r as f64, f, "isqrt({n}) = {r} vs the exact f64 floor {f}");
        }
    }
}

#[test]
fn round_shift_32_is_apeiron_s_ties_up_law() {
    for v in [
        0i128,
        1,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        1 << 32,
        (1 << 32) + (1 << 31),
        -1,
        -(1 << 31),
        -((1 << 31) + 1),
        -(1 << 32),
        -(1 << 33) + (1 << 31),
        123456789012345678i128 << 20,
    ] {
        assert_eq!(round_shift_32(v), (v + (1_i128 << 31)) >> 32, "v={v}");
    }
    assert_eq!(round_shift_32(1 << 31), 1, "a positive tie rounds up");
    assert_eq!(
        round_shift_32(-(1 << 31)),
        0,
        "a negative tie rounds up to zero"
    );
    // the product law: ŵ · ‖y‖ on the grid is ŵ‖y‖ / 2^32 rounded, ties up
    let w = 3_000_000_000i64;
    let n = 7_500_000_000i128;
    let o = ReapObservation {
        expert: 0,
        gate_q32: w,
        gate_f64_bits: 0,
        norm_q32: n,
        y2_q64: 0,
        max_abs_y_q32: 0,
    };
    assert_eq!(o.saliency_q32(), (i128::from(w) * n + (1 << 31)) >> 32);
}

#[test]
fn reap_observation_is_the_exact_integer_law() {
    let y = [0.25f64, -0.5, 1.0, 0.125, -2.0];
    let o = ReapObservation::new(3, 0.375, &y);
    let words: Vec<i64> = y.iter().map(|&v| q32_word(v)).collect();
    let y2: i128 = words.iter().map(|&q| i128::from(q) * i128::from(q)).sum();
    assert_eq!(o.gate_q32, 1_610_612_736, "0.375 · 2^32 exactly");
    assert_eq!(o.y2_q64, y2);
    assert_eq!(o.norm_q32, isqrt_i128(y2));
    assert_eq!(o.max_abs_y_q32, q32_word(2.0));
    assert_eq!(
        o.saliency_q32(),
        round_shift_32(i128::from(o.gate_q32) * o.norm_q32)
    );
    // the fully-fixed constructor agrees word for word with the encoding one
    let f = ReapObservation::from_fixed(3, o.gate_q32, &words);
    assert_eq!(f, ReapObservation::from_fixed_gate(3, o.gate_q32, &y));
    assert_eq!(f.norm_q32, o.norm_q32);
    assert_eq!(f.saliency_q32(), o.saliency_q32());
    assert_eq!(f.max_abs_y_q32, o.max_abs_y_q32);
    // empty output: gate and count fold, the norm does not
    let e = ReapObservation::new(1, 0.5, &[]);
    assert_eq!((e.norm_q32, e.y2_q64, e.saliency_q32()), (0, 0, 0));
    assert_eq!(e.gate_q32, 1 << 31);
}

/// apeiron's exact fixed-point router (`fixed_exp` softmax, one round-to-nearest division per
/// weight) hands Q32.32 gate words straight to the accumulator — the alignment the REAP law
/// claims. Its own law: `w_i = round(e_i·2^32 / T)`, so `|Σ w_i − 2^32| ≤ k/2`.
#[test]
fn fixed_point_router_words_fold_into_the_accumulator_unchanged() {
    let mut st = 0x1234_5678u64;
    let e = 16usize;
    let k = 4usize;
    for _ in 0..200 {
        let logits: Vec<i64> = (0..e)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                q32_word((st % 2000) as f64 / 250.0 - 4.0)
            })
            .collect();
        let sel = fixed_route_topk(&logits, k).expect("fixed route_topk");
        let gates = gate_weights(&logits, &sel, true).expect("fixed gate_weights");
        let y: Vec<f64> = (0..8).map(|i| i as f64 * 0.125 - 0.5).collect();
        let mut acc = ReapAcc::default();
        let mut manual = (0i128, 0i128, 0i64);
        for (&s, &g) in sel.iter().zip(&gates) {
            let o = ReapObservation::from_fixed_gate(s as usize, g, &y);
            assert_eq!(o.gate_q32, g, "the router's word is folded unchanged");
            acc.observe(&o);
            manual.0 += o.saliency_q32();
            manual.1 += i128::from(g);
            manual.2 += 1;
        }
        assert_eq!((acc.saliency_q32, acc.gate_q32, acc.count), manual);
        let sum: i128 = gates.iter().map(|&g| i128::from(g)).sum();
        assert!(
            (sum - (1_i128 << 32)).abs() <= (k / 2) as i128,
            "apeiron's renormalised weights sum to ONE within k/2 = {} units: {sum}",
            k / 2
        );
    }
}

// ── THE GROUP AND THE SEMILATTICE ────────────────────────────────────────────────────────────────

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
fn every_abelian_fold_merges_associatively_commutatively_and_unfolds_exactly() {
    let _fg = fold_guard();
    let sha = [0x42u8; 32];
    let c1 = populate_synthetic_shard(sha, "c1", 0x1111, 3, 12);
    let c2 = populate_synthetic_shard(sha, "c2", 0x2222, 4, 10);
    let c3 = populate_synthetic_shard(sha, "c3", 0x3333, 2, 15);
    for c in [&c1, &c2, &c3] {
        c.validate_nonnegative()
            .expect("a fresh shard is non-negative");
        assert!(
            c.qsa.selects[1] > 0 && c.gate.events[0] > 0 && c.qsa.churn_pairs[1] > 0,
            "the audits were recorded"
        );
    }

    // commutativity AND strict identity (maxima included): C1 + C2 == C2 + C1
    let m12 = FoldShard::mix(&[(1, &c1), (1, &c2)], "mix").expect("mix12");
    let m21 = FoldShard::mix(&[(1, &c2), (1, &c1)], "mix").expect("mix21");
    FoldShard::verify_equal(&m12, &m21).expect("order-free merge");

    // associativity over every Abelian fold: (C1 + C2) + C3 == C1 + (C2 + C3) == C3 + C2 + C1
    // (the provenance STRINGS differ — "mix", "bc", "cba" — so this is the group identity,
    // and the maxima, which do not depend on the order, are checked equal both ways)
    let mut a = m12.clone();
    a.merge_weighted(&c3, 1).unwrap();
    let mut b = FoldShard::mix(&[(1, &c2), (1, &c3)], "bc").unwrap();
    b.merge_weighted(&c1, 1).unwrap();
    let c = FoldShard::mix(&[(1, &c3), (1, &c2), (1, &c1)], "cba").unwrap();
    for other in [&b, &c] {
        FoldShard::verify_abelian_equal(&a, other).expect("associative");
        a.vmax_dominates(other).expect("maxima equal");
        other.vmax_dominates(&a).expect("maxima equal");
    }
    // with the SAME provenance the three orders are strictly identical, canonical bytes included
    let a2 = FoldShard::mix(&[(1, &c1), (1, &c2), (1, &c3)], "abc").unwrap();
    let c2_ = FoldShard::mix(&[(1, &c3), (1, &c2), (1, &c1)], "abc").unwrap();
    FoldShard::verify_equal(&a2, &c2_).expect("order-free over three");

    // exact unfold: (C1 + C2) − C2 == C1 on every Abelian fold; the maxima dominate
    let mut unfolded = m12.clone();
    unfolded.unfold(&c2).expect("unfold c2");
    FoldShard::verify_abelian_equal(&unfolded, &c1).expect("exact unfold C1");
    unfolded
        .vmax_dominates(&c1)
        .expect("maxima stay upper bounds");
    for l in 0..c1.n_layers {
        let p_ref = c1.countlm[l].reader().dist(&[0, 1, 2]);
        let p_unf = unfolded.countlm[l].reader().dist(&[0, 1, 2]);
        assert_eq!(p_ref, p_unf, "CountLM reader dist drifted at layer {l}");
    }

    // a weighted dial: 3·C1 + 2·C2 + C3, unfold 2·C2 and C3 → exactly 3·C1 on every Abelian fold
    let mixed_w = FoldShard::mix(&[(3, &c1), (2, &c2), (1, &c3)], "weighted").unwrap();
    let mut restored = mixed_w.clone();
    restored.merge_weighted(&c2, -2).unwrap();
    restored.merge_weighted(&c3, -1).unwrap();
    restored.validate_nonnegative().expect("nonnegative");
    let expected_3c1 = FoldShard::mix(&[(3, &c1)], "3c1").unwrap();
    FoldShard::verify_abelian_equal(&restored, &expected_3c1).expect("weighted unfold exact");
    restored.vmax_dominates(&expected_3c1).unwrap();

    // X + X − X == X strictly, maxima included (a max folded twice is the same max)
    let mut whole = FoldShard::mix(&[(1, &c1), (1, &c1)], "twice").unwrap();
    whole.unfold(&c1).unwrap();
    FoldShard::verify_equal(&whole, &c1).expect("2X − X == X exactly");

    // binary + JSON roundtrip
    let dir = temp_dir("shard_io");
    let p = dir.join("c1.wfshard");
    let (n_bytes, saved_sha) = c1.save(p.to_str().unwrap()).expect("save shard");
    assert!(n_bytes > 100);
    assert!(
        dir.join("c1.wfshard.json").is_file(),
        "JSON manifest written"
    );
    let manifest = std::fs::read_to_string(dir.join("c1.wfshard.json")).unwrap();
    assert!(
        manifest.contains("\"gate_audit\"") && manifest.contains("\"qsa\""),
        "the manifest carries the audits"
    );
    let reloaded = FoldShard::load(p.to_str().unwrap()).expect("load shard");
    FoldShard::verify_equal(&reloaded, &c1).expect("disk roundtrip");
    assert_eq!(reloaded.canonical_sha256(), saved_sha);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fold_shard_refuses_incompatible_merge_and_negative_unfold() {
    let _fg = fold_guard();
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

    let mut wrong_kv = populate_synthetic_shard([0x11u8; 32], "c2", 0x22, 2, 8);
    wrong_kv.qsa_top_k = 16;
    assert!(
        FoldShard::mix(&[(1, &c1), (1, &wrong_kv)], "badkv").is_err(),
        "must refuse a mismatched KV shape"
    );

    let big_c2 = populate_synthetic_shard([0x11u8; 32], "c2", 0x99, 5, 20);
    let mut only_c1 = c1.clone();
    assert!(
        only_c1.unfold(&big_c2).is_err(),
        "must refuse unfolding a corpus not included"
    );
}

// ── THE AUDITS' ARITHMETIC ────────────────────────────────────────────────────────────────────────

#[test]
fn gate_audit_bounds_the_renormalised_sum_in_k_ulps() {
    let _fg = fold_guard();
    let mut shard = FoldShard::new([7u8; 32], "Q4_K_M", "g", 1, 8, 2, 16, 4);
    shard.set_routing(true, 1.0);
    begin_capture_session(shard);
    capture_begin_trajectory(4);
    let h2 = vec![0.5f64; 16];
    let logits = vec![0.0f64; 8];
    let ulp = f64::EPSILON;
    // three good events (sum exactly 1) and one bad (sum off by 4 ulp > k = 2)
    for w1 in [0.5, 0.25, 0.75] {
        let sel = [obs(0, w1, 1.0), obs(1, 1.0 - w1, 1.0)];
        record_moe_step(0, &[&h2], &[&logits], &[&sel]);
    }
    let sel = [obs(2, 0.5, 1.0), obs(3, 0.5 + 4.0 * ulp, 1.0)];
    record_moe_step(0, &[&h2], &[&logits], &[&sel]);
    let s = finish_capture_session().unwrap();
    assert_eq!(s.gate.events, vec![4]);
    assert_eq!(s.gate.violations, vec![1]);
    let worst = s.gate_worst_ulp().expect("renormalising config");
    assert_eq!(worst.0, 0);
    assert!((worst.1 - 4.0).abs() < 0.01, "worst deviation {}", worst.1);
    assert_eq!(s.gate_violations(), (4, 1));
    // the vmax of the MoE input is |0.5| on the grid; of the expert output, 1.0
    let (h, _, y) = s.vmax_f64(0);
    assert!((h - 0.5).abs() < 1e-12);
    assert!((y - 1.0).abs() < 1e-12);
    // a config that does not renormalise audits nothing
    let mut plain = FoldShard::new([7u8; 32], "Q4_K_M", "g", 1, 8, 2, 16, 4);
    plain.set_routing(false, 1.0);
    begin_capture_session(plain);
    capture_begin_trajectory(1);
    record_moe_step(0, &[&h2], &[&logits], &[&[obs(0, 0.3, 1.0)]]);
    let plain = finish_capture_session().unwrap();
    assert!(plain.gate_worst_ulp().is_none());
    assert_eq!(plain.gate.events, vec![0]);
}

#[test]
fn qsa_fold_accounts_churn_and_block_skips_exactly() {
    let _fg = fold_guard();
    let mut shard = FoldShard::new([9u8; 32], "Q4_K_M", "q", 2, 8, 2, 16, 4);
    shard.set_kv_shape(&[0, 4], 8, 2, 16, 2);
    begin_capture_session(shard);
    // trajectory 1: positions 7 (pools {0,1} visible), 11 ({0,1,2}), 15 ({0,1,2,3})
    capture_begin_trajectory(16);
    record_qsa_select(1, 7, 4, &[1, 0]); // kept {0,1}
    record_qsa_select(1, 11, 4, &[2, 1]); // kept {1,2}: replaced 1 (pool 2), union 3
    record_qsa_select(1, 15, 4, &[3, 2]); // kept {2,3}: replaced 1, union 3
                                          // trajectory 2 restarts the churn window
    capture_begin_trajectory(4);
    record_qsa_select(1, 3, 4, &[0]); // n_pool = 1, kept {0}
    let s = finish_capture_session().unwrap();
    let q = &s.qsa;
    assert_eq!(q.selects, vec![0, 4]);
    assert_eq!(q.visible_pools, vec![0, 2 + 3 + 4 + 1]);
    assert_eq!(q.top_pools, vec![0, 2 + 2 + 2 + 1]);
    assert_eq!(q.visible_cells, vec![0, 8 + 12 + 16 + 4]);
    assert_eq!(q.selected_cells, vec![0, 8 + 8 + 8 + 4]); // kept pools' cells + tail
    assert_eq!(q.churn_pairs, vec![0, 2]);
    assert_eq!(q.churn_replaced, vec![0, 2]);
    assert_eq!(q.churn_union, vec![0, 6]);
    assert_eq!(q.churn_top, vec![0, 4]); // the two paired steps kept 2 pools each
    assert_eq!(q.max_visible_cells, vec![0, 16]);
    // blocks of 64 and of 256: one block per selection (n ≤ 16), always touched
    assert_eq!(q.blocks_visible[0], vec![0, 4]);
    assert_eq!(q.blocks_touched[0], vec![0, 4]);
    assert_eq!(q.blocks_visible[1], vec![0, 4]);
    assert_eq!(q.blocks_touched[1], vec![0, 4]);
    let sum = s.qsa_summary();
    assert_eq!(sum.layers.len(), 1);
    assert!((sum.churn_jaccard_dist - 2.0 / 6.0).abs() < 1e-12);
    assert!(
        (sum.layers[0].churn_replaced_frac - 0.5).abs() < 1e-12,
        "each step replaced one of the two kept pools"
    );
    assert!((sum.block_skip_frac[0] - 0.0).abs() < 1e-12);

    // a longer context where the middle blocks are skipped: 299 cells (74 complete pools of 4
    // plus a 3-cell tail), kept pools {0, 1} only
    let mut shard = FoldShard::new([9u8; 32], "Q4_K_M", "q", 1, 8, 2, 16, 4);
    shard.set_kv_shape(&[4], 8, 2, 16, 2);
    begin_capture_session(shard);
    capture_begin_trajectory(299);
    record_qsa_select(0, 298, 4, &[0, 1]); // cells 0..8 attended + the tail 296..299
    let s = finish_capture_session().unwrap();
    let sum = s.qsa_summary();
    assert_eq!(sum.layers[0].max_visible_cells, 299);
    assert_eq!(s.qsa.selected_cells, vec![8 + 3]);
    assert_eq!(s.qsa.blocks_visible[1], vec![2]); // two 256-blocks
    assert_eq!(s.qsa.blocks_touched[1], vec![2]); // block 0 and block 1 (the tail)
    assert!((sum.block_skip_frac[1] - 0.0).abs() < 1e-12);
    assert_eq!(s.qsa.blocks_visible[0], vec![5]); // five 64-blocks
    assert_eq!(s.qsa.blocks_touched[0], vec![2]); // block 0 (pools 0,1) and block 4 (the tail)
    assert!((sum.block_skip_frac[0] - 3.0 / 5.0).abs() < 1e-12);

    // the i8 summary byte accounting: 2 heads × 16 dims per block, against K and V at 2 B/elem
    let b = s.block_summary_bytes(64, 299, false, false);
    assert_eq!(b.n_blocks, 5);
    assert_eq!(b.per_block_bytes, 32);
    assert_eq!(b.summary_bytes, 160);
    assert_eq!(b.kv_bytes, 299 * 2 * 2 * 16 * 2);
    assert!((b.overhead_pct - 100.0 * 160.0 / (299.0 * 128.0)).abs() < 1e-9);
    let b2 = s.block_summary_bytes(256, 299, true, true);
    assert_eq!(b2.n_blocks, 2);
    assert_eq!(b2.per_block_bytes, 32 * 2 + 2);
    // 300 cells would be exactly 75 pools: no tail, so only block 0 is touched
    let mut shard = FoldShard::new([9u8; 32], "Q4_K_M", "q", 1, 8, 2, 16, 4);
    shard.set_kv_shape(&[4], 8, 2, 16, 2);
    begin_capture_session(shard);
    capture_begin_trajectory(300);
    record_qsa_select(0, 299, 4, &[0, 1]);
    let s = finish_capture_session().unwrap();
    assert_eq!(s.qsa.selected_cells, vec![8]);
    assert_eq!(s.qsa.blocks_touched[1], vec![1]);
}

// ── THE PLANNER ON REAL SHARDS ────────────────────────────────────────────────────────────────────

#[test]
fn gram_ridge_solver_exact_and_invariant_under_merge_unfold() {
    let _fg = fold_guard();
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

    let sf_bytes = route_heads_to_sfhead01(&heads_c1);
    let parsed = RouteHeads::parse(&sf_bytes).expect("SFHEAD01 roundtrip");
    assert_eq!(parsed.n, heads_c1.n);
    assert_eq!(parsed.pairs.len(), heads_c1.pairs.len());
}

#[test]
fn saliency_tier_plan_differs_from_raw_count_when_norms_diverge_and_obeys_p1_p3() {
    let _fg = fold_guard();
    let sha = [0x77u8; 32];
    // Expert 0: seen 10 times with norm 0.05 (sigma = 0.5)
    // Expert 1: seen 3 times with norm 10.0 (sigma = 30.0)
    // Expert 2: seen 2 times with norm 12.0 (sigma = 24.0)
    let shard = FoldShard::new(sha, "Q4_K_M", "sal", 1, 4, 2, 16, 4);
    begin_capture_session(shard);
    capture_begin_trajectory(12);
    let h2 = vec![1.0f64; 16];
    let logits = vec![1.0f64; 4];
    for _ in 0..10 {
        record_moe_step(0, &[&h2], &[&logits], &[&[obs(0, 1.0, 0.05)]]);
    }
    for _ in 0..3 {
        record_moe_step(0, &[&h2], &[&logits], &[&[obs(1, 1.0, 10.0)]]);
    }
    for _ in 0..2 {
        record_moe_step(0, &[&h2], &[&logits], &[&[obs(2, 1.0, 12.0)]]);
    }
    let shard = finish_capture_session().expect("shard");
    // the exact law at gate 1.0: sigma_e = n_e · isqrt(q32_word(norm_e)²) = n_e · q32_word(norm_e)
    assert_eq!(
        shard.reap[0][1].saliency_q32,
        3 * i128::from(q32_word(10.0))
    );
    assert_eq!(
        shard.reap[0][1].y2_q64,
        3 * i128::from(q32_word(10.0)).pow(2)
    );
    assert_eq!(shard.reap[0][1].norm_q32, 3 * i128::from(q32_word(10.0)));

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

    let cold = shard.lloyd_cold_analysis(32, 500).expect("lloyd cold");
    assert_eq!(cold[0].prune_order[0].0, 3, "unused expert 3 pruned first");
    assert_eq!(
        cold[0].prune_order[1].0, 0,
        "low-saliency expert 0 pruned before 1/2"
    );

    // the pruning inputs are the exact integers, and a carrier table prices all four carriers
    let (saliency, counts, _) = shard.prune_inputs(TierWeightMode::ReapSaliency);
    assert_eq!(saliency[0][1], 3 * i128::from(q32_word(10.0)));
    assert_eq!(counts[0], vec![10, 3, 2, 0]);
    let (cerr, cbytes) = shard.carrier_tables(32, 500).expect("carrier tables");
    assert_eq!(cerr[0][0], 0);
    assert!(cbytes[0] > cbytes[1] && cbytes[1] > cbytes[2] && cbytes[2] > cbytes[3]);
}

// ── THE TINY QWEN4 FIXTURE (the box) ──────────────────────────────────────────────────────────────

#[test]
fn wfprof_roundtrip_and_fail_closed_hash_rejection_on_tiny_qwen4_gguf() {
    let _fg = fold_guard();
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
    let mut shard = FoldShard::new(
        weights_sha,
        &quant_tag,
        "tiny-cal",
        cfg.layers,
        cfg.n_experts,
        cfg.n_experts_used,
        cfg.hidden,
        4,
    );
    shard.set_routing(cfg.norm_topk_prob, cfg.routed_scale);
    shard.set_kv_shape(&cfg.compress, cfg.idx_top_k, cfg.nkv, cfg.hd, 2);
    begin_capture_session(shard);
    let prompt: Vec<usize> = (0..16).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    capture_begin_trajectory(prompt.len());
    let base_logits = engine_base.prefill_qwen4_chunked(&prompt, 0, 0);
    let shard = finish_capture_session().expect("captured tiny shard");
    assert_eq!(shard.token_count, prompt.len() as i64);
    assert!(shard.t1[0].iter().sum::<i64>() > 0);
    assert_eq!(
        shard.gate.events[0],
        prompt.len() as i64,
        "one gate audit per token per layer"
    );
    if cfg.norm_topk_prob {
        assert_eq!(
            shard.gate_violations().1,
            0,
            "the tiny router renormalises within k ulp"
        );
    }

    let dir = temp_dir("wfprof_tiny");
    for heads_f16 in [false, true] {
        let (prof, _, _) = WfProfile::from_shard(
            &shard,
            TierWeightMode::ReapSaliency,
            10.0,
            heads_f16,
            cfg.moe_dff,
            500,
        )
        .expect("build wfprof");
        let pfile = dir.join(if heads_f16 {
            "m_f16.wfprof"
        } else {
            "m_f32.wfprof"
        });
        let nbytes = prof.save(pfile.to_str().unwrap()).expect("save wfprof");
        assert!(nbytes > 64);

        let loaded_prof = WfProfile::load(pfile.to_str().unwrap()).expect("reload wfprof");
        let opts = TierOpts {
            device_budget: 0,
            cpu_budget: expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff),
            traffic: None,
        };
        let eng_prof =
            Engine::load_qwen4_with_profile(&gpath, Precision::Q4, Some(opts), Some(&loaded_prof))
                .expect("load tiny qwen4 with valid wfprof");
        let prof_logits = eng_prof.prefill_qwen4_chunked(&prompt, 0, 0);
        assert!(
            base_logits
                .iter()
                .zip(&prof_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "valid wfprof tiered load must stay bit-identical to baseline"
        );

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
    let _fg = fold_guard();
    let _sg = SCHEDULE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (model, precision) = (
        super::qwen4_prefill_tests::equiv_model_for_tests(),
        Precision::F16,
    );
    let engine = Engine {
        model,
        precision,
        spectral: None,
        adapter: None,
    };
    let cfg = engine.config();
    let toks: Vec<usize> = (0..12).map(|i| (i * 3 + 1) % cfg.vocab).collect();

    let run = |chunk: usize, rows: usize, id: &str| {
        let mut s = FoldShard::new(
            [0x99u8; 32],
            "F16",
            id,
            cfg.layers,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.hidden,
            4,
        );
        s.set_routing(cfg.norm_topk_prob, cfg.routed_scale);
        s.set_kv_shape(&cfg.compress, cfg.idx_top_k, cfg.nkv, cfg.hd, 2);
        begin_capture_session(s);
        capture_begin_trajectory(toks.len());
        let _ = engine.prefill_qwen4_chunked(&toks, chunk, rows);
        finish_capture_session().expect("shard")
    };
    let seq_shard = run(0, 0, "seq");
    let chk_shard = run(4, 6, "chk");

    assert_eq!(seq_shard.token_count, chk_shard.token_count);
    assert_eq!(seq_shard.t1[0], chk_shard.t1[0], "layer 0 T1 exact");
    assert_eq!(
        seq_shard.countlm[0].nonzero_entries_sorted(),
        chk_shard.countlm[0].nonzero_entries_sorted(),
        "layer 0 CountLM exact between sequential and super-chunk capture"
    );
    // the code-built stack's QSA layer records the same pool accounting both ways
    for l in seq_shard.qsa_layers() {
        assert_eq!(
            seq_shard.qsa.top_pools[l], chk_shard.qsa.top_pools[l],
            "QSA top pools at layer {l}"
        );
        assert_eq!(
            seq_shard.qsa.churn_replaced[l], chk_shard.qsa.churn_replaced[l],
            "QSA churn at layer {l}"
        );
    }
    let sigma = |s: &FoldShard, l: usize| -> f64 {
        s.reap[l]
            .iter()
            .map(|a| a.total_saliency(s.reap_q_shift))
            .sum()
    };
    for l in 0..seq_shard.n_layers {
        let (a, b) = (sigma(&seq_shard, l), sigma(&chk_shard, l));
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(1.0),
            "layer {l} REAP sigma {a} vs {b}: the exact law on the two paths agrees to the f64 rounding of the inputs"
        );
    }
}

#[test]
fn replan_after_prefill_updates_cache_priority_and_preserves_bit_identical_decode() {
    let _fg = fold_guard();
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
            prior_traffic: (0..e_count)
                .map(|e| (l as u64 + 1) * (e as u64 + 1))
                .collect(),
            t1_counts: vec![10; e_count],
            reap_total: vec![10.0; e_count],
            reap_mean: vec![1.0; e_count],
            coact_top8: coact,
        });
    }
    let state_refs: Vec<Option<&LayerProfileState>> = states.iter().map(Some).collect();
    let mut tally = PrefillRequestTally::new(l_count, e_count);
    for l in 0..l_count {
        tally.observe(l, &[obs(5, 0.8, 3.0), obs(19, 0.2, 2.0)]);
    }
    let exp_bytes = vec![1_966_080u64; e_count];
    let bytes_refs: Vec<&[u64]> = vec![exp_bytes.as_slice(); l_count];
    let caps = vec![tier_caps(0, 64 * 1_966_080); l_count];
    let rr =
        replan_all_layers(&state_refs, &tally, &bytes_refs, &caps, 0.5).expect("replan 40x256");
    assert_eq!(rr.plans.len(), l_count);
    assert!(rr.elapsed_us < 200_000, "replan took {} us", rr.elapsed_us);

    // 2. Live bit-identical decode on tiny Qwen4 fixture with SERVEFOLD_REPLAN=1
    let gpath = tiny_qwen4_fixture1();
    let sha = compute_file_sha256(&gpath).expect("sha");
    let eng_base =
        Engine::load_qwen4_with_profile(&gpath, Precision::Q4, None, None).expect("base");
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
    let (prof, _, _) = WfProfile::from_shard(
        &shard,
        TierWeightMode::ReapSaliency,
        10.0,
        false,
        cfg.moe_dff,
        500,
    )
    .expect("prof");
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff),
        traffic: None,
    };
    let eng_prof = Engine::load_qwen4_with_profile(&gpath, Precision::Q4, Some(opts), Some(&prof))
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

/// `capture --tiered --tier-cap 1` is the untiered capture's shard EXACTLY, on the real
/// `qwen4exp` fixture (2 experts a layer, both routed by every token): ONE expert resident per
/// layer, the other left on file by the planner (tier 2) — re-packed from the file on its first
/// use in every layer's first super-chunk, served from the per-layer LRU afterwards — through
/// the same super-chunked prefill the CLI captures with. Every fold, the canonical bytes and
/// the trailing SHA-256 agree (`verify_equal`, strict; the saved files byte for byte), and the
/// fetch counters show the tiered pass really went through the tier table.
#[test]
fn tiered_capture_is_the_untiered_capture_bit_for_bit_on_tiny_qwen4() {
    let _fg = fold_guard();
    let _sg = SCHEDULE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _cg = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let gpath = tiny_qwen4_fixture1();
    let sha = compute_file_sha256(&gpath).expect("fixture sha");
    let quant_tag = detect_quant_tag(&gpath);
    // three super-chunks of 32 rows with the delta-net composed in chunks of 16 (rows >= chunk,
    // the CLI's 256:64 ratio): the CLI's schedule at the fixture's scale
    let (chunk, rows) = (16usize, 32usize);

    let capture = |engine: &Engine, prompt: &[usize]| -> FoldShard {
        let cfg = engine.config();
        let mut shard = FoldShard::new(
            sha,
            &quant_tag,
            "tiny-tiered",
            cfg.layers,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.hidden,
            4,
        );
        shard.set_routing(cfg.norm_topk_prob, cfg.routed_scale);
        shard.set_kv_shape(&cfg.compress, cfg.idx_top_k, cfg.nkv, cfg.hd, 2);
        begin_capture_session(shard);
        capture_begin_trajectory(prompt.len());
        let _ = engine.prefill_qwen4_chunked(prompt, chunk, rows);
        finish_capture_session().expect("captured shard")
    };

    let eng_base =
        Engine::load_qwen4_with_profile(&gpath, Precision::Q4, None, None).expect("untiered load");
    let cfg = eng_base.config().clone();
    assert_eq!(
        cfg.n_experts_used, cfg.n_experts,
        "the fixture routes every one of its experts at every token"
    );
    let n_super = 96usize.div_ceil(rows);
    // 96 tokens inside the fixture's vocabulary
    let prompt: Vec<usize> = (0..96).map(|i| (i * 7 + 3) % cfg.vocab.max(1)).collect();
    let base = capture(&eng_base, &prompt);
    drop(eng_base);

    let plan_bytes = expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff);
    tier_counters_reset();
    let eng_tiered = Engine::load_qwen4_with_profile(
        &gpath,
        Precision::Q4,
        Some(TierOpts {
            device_budget: 0,
            cpu_budget: plan_bytes,
            traffic: None,
        }),
        None,
    )
    .expect("tiered load");
    for (l, lw) in eng_tiered.model.layers.iter().enumerate() {
        let t = lw
            .tiers
            .as_ref()
            .unwrap_or_else(|| panic!("layer {l}: no tier table"));
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 1).count(),
            1,
            "layer {l}: one resident expert, plan {:?}",
            t.tier
        );
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 2).count(),
            1,
            "layer {l}: one expert on file, plan {:?}",
            t.tier
        );
    }
    let tiered = capture(&eng_tiered, &prompt);
    let (events, misses, hits) = (
        TIER_FETCHES.load(Relaxed),
        TIER_FETCH_MISSES.load(Relaxed),
        TIER_CACHE_HITS.load(Relaxed),
    );

    // 1. the shards are one shard: strictly, Abelian-identically, and as saved files
    FoldShard::verify_equal(&base, &tiered).expect("the tiered capture IS the untiered shard");
    FoldShard::verify_abelian_equal(&base, &tiered).expect("Abelian-identical");
    assert_eq!(
        base.canonical_sha256(),
        tiered.canonical_sha256(),
        "canonical SHA-256"
    );
    let dir = temp_dir("wfshard_tiered");
    let (pb, pt) = (dir.join("base.wfshard"), dir.join("tiered.wfshard"));
    let (nb, sb) = base.save(pb.to_str().unwrap()).expect("save base");
    let (nt, st) = tiered.save(pt.to_str().unwrap()).expect("save tiered");
    assert_eq!((nb, sb), (nt, st), "saved size and trailing SHA-256");
    assert_eq!(
        std::fs::read(&pb).unwrap(),
        std::fs::read(&pt).unwrap(),
        "the two saved shard files are byte for byte the same"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. the tiered pass went through the tier table: with both experts routed at every token
    //    the on-file expert is used once per row per layer, and the super-chunked prefill
    //    commits ONE fetch event per distinct on-file expert per layer per super-chunk — the
    //    first re-packs from the file (a miss), every later one is an LRU hit
    let uses: i64 = base.t1.iter().flat_map(|r| r.iter()).sum();
    assert_eq!(uses as usize, prompt.len() * cfg.layers * cfg.n_experts);
    assert_eq!(
        events as usize,
        n_super * cfg.layers,
        "one fetch event per super-chunk per layer"
    );
    assert_eq!(
        misses as usize, cfg.layers,
        "the on-file expert is re-packed from the file once per layer"
    );
    assert_eq!(hits as usize, (n_super - 1) * cfg.layers, "then LRU hits");
}

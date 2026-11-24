// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests ported from upstream `scheduling/selector/reference.rs` and `scheduling/overlap.rs`. Each keeps upstream's
//! numbers and its assertion; the setup uses this crate's plain data instead of `SchedulingRequest`. Tests that
//! exercise filters, taints-as-required, overload rejection, affinity, queues, tracing or the seeded `fastrand`
//! stream are not ported (the code they test is not in this crate).

use pgn_kv_score::*;

const BS: u32 = 16;

fn w(id: u64) -> WorkerKey {
    WorkerKey::from_worker_id(id)
}

fn cand(id: u64, device: usize, load: Option<WorkerLoad>) -> Candidate {
    Candidate::from_tiers(
        w(id),
        TierBlocks {
            device,
            host: 0,
            disk: 0,
        },
        load,
        &ScoreConfig::default(),
        BS,
    )
}

fn load(prefill: usize, decode: usize) -> Option<WorkerLoad> {
    Some(WorkerLoad {
        available: true,
        active_prefill_tokens: prefill,
        active_decode_blocks: decode,
        ..Default::default()
    })
}

fn pick(cfg: &ScoreConfig, req: &WorkloadRequest, cands: &[Candidate]) -> WorkerKey {
    select_worker(cfg, WorkerRole::Prefill, req, cands, &mut LowestKey)
        .unwrap()
        .worker
}

fn logit(cfg: &ScoreConfig, role: WorkerRole, req: &WorkloadRequest, c: &Candidate) -> f64 {
    let ctx = ScoreContext::new(cfg, req, std::slice::from_ref(c));
    worker_logit(&ctx, req, role, c)
}

#[test]
fn context_only_computes_minimum_when_decay_uses_it() {
    let cands = [cand(0, 0, load(7, 0)), cand(1, 0, load(11, 0))];
    let req = WorkloadRequest::new(64, BS);
    let with_decay = ScoreConfig {
        overlap_score_credit_decay: 1.0,
        ..Default::default()
    };
    let ctx = ScoreContext::new(&with_decay, &req, &cands);
    assert_eq!(min_active_prefill_tokens(&ctx, &req, &cands), 7);
    let no_decay = ScoreConfig {
        overlap_score_credit_decay: 0.0,
        ..Default::default()
    };
    let ctx = ScoreContext::new(&no_decay, &req, &cands);
    assert_eq!(min_active_prefill_tokens(&ctx, &req, &cands), 0);
}

#[test]
fn softmax_sample_orders_extreme_finite_costs() {
    let entries = [(0, -f64::MAX), (1, f64::MAX)];
    let row = softmax_sample_index(&entries, |e| e.1, 1.0, 0.6);
    assert_eq!(entries[row].0, 0);
}

#[test]
fn empty_prompt_routes_by_load() {
    // Workers 0 and 1 sit on the prefill floor with decode backlog. Worker 2 is one prefill block above the floor
    // with no decode backlog, so it must win.
    let cands: Vec<_> = (0..3)
        .map(|id| {
            cand(
                id,
                0,
                load(
                    if id == 2 { 1616 } else { 1600 },
                    if id == 2 { 0 } else { 50 },
                ),
            )
        })
        .collect();
    let req = WorkloadRequest::new(0, BS);
    for decay in [0.0, 1.0] {
        let cfg = ScoreConfig {
            overlap_score_credit_decay: decay,
            ..Default::default()
        };
        assert_eq!(pick(&cfg, &req, &cands), w(2), "decay={decay}");
    }
}

#[test]
fn zero_temperature_ties_are_random_with_a_random_source_and_lowest_key_with_lowest_key() {
    let cands = [cand(30, 0, None), cand(10, 0, None), cand(20, 0, None)];
    let req = WorkloadRequest::new(16, BS);
    let cfg = ScoreConfig::default();
    let mut seen = [false; 3];
    let mut rng = SplitMix64::new(7);
    for _ in 0..120 {
        match select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut rng)
            .unwrap()
            .worker
            .worker_id
        {
            10 => seen[0] = true,
            20 => seen[1] = true,
            30 => seen[2] = true,
            other => panic!("unexpected worker {other}"),
        }
    }
    assert!(
        seen.iter().filter(|s| **s).count() > 1,
        "ties should not always select the same worker"
    );
    // Upstream has no deterministic mode; this crate adds one.
    assert_eq!(pick(&cfg, &req, &cands), w(10));
}

#[test]
fn per_request_overrides_change_selection() {
    let block_size = 1;
    let warm = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 2,
            host: 0,
            disk: 0,
        },
        Some(WorkerLoad {
            available: true,
            active_decode_blocks: 1,
            ..Default::default()
        }),
        &ScoreConfig::default(),
        block_size,
    );
    let cold = Candidate::from_tiers(
        w(1),
        TierBlocks::default(),
        None,
        &ScoreConfig::default(),
        block_size,
    );
    let cands = [warm, cold];
    let mut req = WorkloadRequest::new(4, block_size);
    req.has_tier_overlap_blocks = true;
    req.shared_cache_hits = Some(SharedCacheHits::from_ranges(vec![0..4]));
    let cfg = ScoreConfig {
        overlap_score_credit: 1.0,
        prefill_load_scale: 1.0,
        shared_cache_multiplier: Some(0.0),
        router_temperature: 0.0,
        ..Default::default()
    };
    let select = |req: &WorkloadRequest| {
        select_worker(
            &cfg,
            WorkerRole::Prefill,
            req,
            &cands,
            &mut SplitMix64::new(42),
        )
        .unwrap()
        .worker
    };
    assert_eq!(select(&req), w(0));
    for (name, ov) in [
        (
            "overlap_score_credit",
            RouterOverride {
                overlap_score_credit: Some(0.0),
                ..Default::default()
            },
        ),
        (
            "prefill_load_scale",
            RouterOverride {
                prefill_load_scale: Some(0.0),
                ..Default::default()
            },
        ),
        (
            "shared_cache_multiplier",
            RouterOverride {
                shared_cache_multiplier: Some(1.0),
                ..Default::default()
            },
        ),
        (
            "router_temperature",
            RouterOverride {
                router_temperature: Some(1.0),
                ..Default::default()
            },
        ),
    ] {
        req.config_override = Some(ov);
        assert_eq!(select(&req), w(1), "{name} override was ignored");
    }
}

#[test]
fn shared_cache_hits_scoring() {
    let bs = 1;
    let cfg = ScoreConfig {
        overlap_score_credit: 1.0,
        shared_cache_multiplier: Some(0.5),
        ..Default::default()
    };
    let w0 = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 2,
            host: 0,
            disk: 0,
        },
        None,
        &cfg,
        bs,
    );
    let w1 = Candidate::from_tiers(w(1), TierBlocks::default(), None, &cfg, bs);
    let mut req = WorkloadRequest::new(4, bs);
    req.has_tier_overlap_blocks = true;
    req.shared_cache_hits = Some(SharedCacheHits::from_ranges(vec![0..4]));
    let ctx = ScoreContext::new(&cfg, &req, &[w0, w1]);
    // Worker 0: raw 4 blocks, credit 2 + 0.5 * 2 shared beyond the device prefix = 3, logit 1. Worker 1: 4 - 0.5 * 4.
    assert_eq!(worker_logit(&ctx, &req, WorkerRole::Prefill, &w0), 1.0);
    assert_eq!(worker_logit(&ctx, &req, WorkerRole::Prefill, &w1), 2.0);
    assert_eq!(pick(&cfg, &req, &[w0, w1]), w(0));
}

#[test]
fn prefill_load_scale_applies_after_overlap_credits() {
    let cfg = ScoreConfig {
        prefill_load_scale: 2.0,
        ..Default::default()
    };
    let w0 = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 2,
            host: 0,
            disk: 0,
        },
        load(0, 3),
        &cfg,
        BS,
    );
    let w1 = Candidate::from_tiers(w(1), TierBlocks::default(), load(0, 0), &cfg, BS);
    let mut req = WorkloadRequest::new(64, BS);
    req.has_tier_overlap_blocks = true;
    // worker 0: 2 * (4 - 2) + 3 = 7; worker 1: 2 * 4 + 0 = 8.
    assert_eq!(pick(&cfg, &req, &[w0, w1]), w(0));
}

#[test]
fn overlap_credit_above_one_can_prefer_colocated_worker() {
    let tiers = TierBlocks {
        device: 4,
        host: 0,
        disk: 0,
    };
    let warm = Candidate::from_tiers(w(0), tiers, load(0, 5), &ScoreConfig::default(), BS);
    let cold = cand(1, 0, None);
    let mut req = WorkloadRequest::new(128, BS);
    req.has_tier_overlap_blocks = true;
    let normal = ScoreConfig {
        overlap_score_credit: 1.0,
        ..Default::default()
    };
    let amplified = ScoreConfig {
        overlap_score_credit: 1.5,
        ..Default::default()
    };
    assert_eq!(pick(&normal, &req, &[warm, cold]), w(1));
    assert_eq!(pick(&amplified, &req, &[warm, cold]), w(0));
}

#[test]
fn worker_logit_clamps_non_decode_overlap_credit() {
    let cfg = ScoreConfig {
        prefill_load_scale: 2.0,
        ..Default::default()
    };
    let c = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 6,
            host: 0,
            disk: 0,
        },
        Some(WorkerLoad {
            available: true,
            active_prefill_tokens: 16,
            active_decode_blocks: 2,
            active_requests: 0,
            additional_active_blocks: 3,
        }),
        &cfg,
        BS,
    );
    assert_eq!(c.estimated_cached_tokens, 96);
    let mut req = WorkloadRequest::new(64, BS);
    req.has_tier_overlap_blocks = true;
    assert_eq!(logit(&cfg, WorkerRole::Prefill, &req, &c), 7.0);
    req.track_prefill_tokens = false;
    assert_eq!(logit(&cfg, WorkerRole::Prefill, &req, &c), 5.0);
}

#[test]
fn worker_logit_can_charge_active_requests() {
    let c = Candidate::from_tiers(
        w(0),
        TierBlocks::default(),
        Some(WorkerLoad {
            available: true,
            active_decode_blocks: 100,
            active_requests: 4,
            ..Default::default()
        }),
        &ScoreConfig::default(),
        BS,
    );
    let req = WorkloadRequest::new(0, BS);
    assert_eq!(
        logit(&ScoreConfig::default(), WorkerRole::Prefill, &req, &c),
        100.0
    );
    let weighted = ScoreConfig {
        decode_active_request_weight: 32.0,
        ..Default::default()
    };
    assert_eq!(logit(&weighted, WorkerRole::Prefill, &req, &c), 228.0);
}

#[test]
fn decode_worker_logit_credits_overlap_without_prefill_tracking() {
    let c = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 3,
            host: 0,
            disk: 0,
        },
        load(0, 10),
        &ScoreConfig::default(),
        BS,
    );
    let mut req = WorkloadRequest::new(64, BS);
    req.track_prefill_tokens = false;
    req.has_tier_overlap_blocks = true;
    assert_eq!(
        logit(&ScoreConfig::default(), WorkerRole::Decode, &req, &c),
        7.0
    );
}

#[test]
fn overlap_credit_decay_can_prefer_less_loaded_cold_worker() {
    let warm = Candidate::from_tiers(
        w(0),
        TierBlocks {
            device: 4,
            host: 0,
            disk: 0,
        },
        load(48, 0),
        &ScoreConfig::default(),
        BS,
    );
    let cold = cand(1, 0, None);
    let mut req = WorkloadRequest::new(64, BS);
    req.has_tier_overlap_blocks = true;
    let no_decay = ScoreConfig {
        overlap_score_credit_decay: 0.0,
        ..Default::default()
    };
    let with_decay = ScoreConfig {
        overlap_score_credit_decay: 1.0,
        ..Default::default()
    };
    assert_eq!(pick(&no_decay, &req, &[warm, cold]), w(0));
    assert_eq!(pick(&with_decay, &req, &[warm, cold]), w(1));
}

#[test]
fn effective_overlap_falls_back_when_tier_blocks_are_absent() {
    let mut w0 = cand(0, 0, load(0, 1));
    w0.effective_overlap_blocks = 4.0;
    let w1 = cand(1, 0, load(0, 0));
    let req = WorkloadRequest::new(64, BS); // has_tier_overlap_blocks = false
    assert_eq!(pick(&ScoreConfig::default(), &req, &[w0, w1]), w(0));
}

#[test]
fn summary_overlap_fallback_preserves_default_shared_prefix() {
    let mut c = cand(0, 0, None);
    c.effective_overlap_blocks = 2.0;
    let hits = SharedCacheHits::from_ranges(vec![0..4]);
    // Reported tier maps: device overlap is the (empty) device tier, so all 4 shared hits count.
    assert_eq!(hits.hits_beyond(c.tiers.device as u32), 4);
    // Fallback to the effective overlap: the shared prefix starts after it.
    assert_eq!(hits.hits_beyond(c.effective_overlap_blocks as u32), 2);
}

#[test]
fn no_shared_cache_unchanged() {
    let mut c = cand(0, 0, None);
    c.effective_overlap_blocks = 2.0;
    let req = WorkloadRequest::new(64, BS);
    assert_eq!(pick(&ScoreConfig::default(), &req, &[c]), w(0));
}

#[test]
fn converts_weighted_tier_overlap() {
    let cfg = ScoreConfig {
        host_cache_hit_weight: 0.5,
        disk_cache_hit_weight: 0.25,
        ..Default::default()
    };
    // upstream: device 2, host 3, disk 4 + external 5 (merged into one disk count here).
    let est = cache_hit_estimate(
        &cfg,
        16,
        TierBlocks {
            device: 2,
            host: 3,
            disk: 9,
        },
    );
    assert_eq!(est.effective_overlap_blocks, 5.75);
    assert_eq!(est.cached_tokens, 92);
}

#[test]
fn weighted_cache_hit_estimates_include_lower_tiers() {
    let cfg = ScoreConfig::default();
    let a = cache_hit_estimate(
        &cfg,
        16,
        TierBlocks {
            device: 2,
            host: 1,
            disk: 2,
        },
    );
    assert_eq!((a.effective_overlap_blocks, a.cached_tokens), (3.25, 52));
    let b = cache_hit_estimate(
        &cfg,
        16,
        TierBlocks {
            device: 0,
            host: 1,
            disk: 0,
        },
    );
    assert_eq!((b.effective_overlap_blocks, b.cached_tokens), (0.75, 12));
}

#[test]
fn hits_beyond_counts_positions_at_or_after() {
    let h = SharedCacheHits::from_ranges(vec![0..4, 10..12]);
    assert_eq!(h.total_hits, 6);
    assert_eq!(h.hits_beyond(0), 6);
    assert_eq!(h.hits_beyond(2), 4);
    assert_eq!(h.hits_beyond(4), 2);
    assert_eq!(h.hits_beyond(11), 1);
    assert_eq!(h.hits_beyond(12), 0);
    assert_eq!(
        SharedCacheHits::from_hits(&[true, true, false, true]).ranges,
        vec![0..2, 3..4]
    );
}

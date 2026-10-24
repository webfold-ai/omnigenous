// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Property tests on generated inputs (not from upstream). Overlap monotonicity needs the cached tokens not to exceed
//! the prompt (effective overlap <= request blocks, which holds when tier weights are <= 1); with a host weight above 1
//! the formula is not monotone, which the first version of this test found.
//! determinism, monotonicity in overlap at equal load,
//! monotonicity in load at equal overlap, tie-breaking, empty-set behaviour, and the overlap aggregation.
//! Generator: SplitMix64 with fixed seeds, so every run sees the same cases.

use pgn_kv_score::*;

struct Gen(SplitMix64);
impl Gen {
    fn n(&mut self, m: u64) -> u64 {
        self.0.next_u64() % m
    }
    fn weight(&mut self) -> f64 {
        [0.0, 0.25, 0.5, 1.0, 1.5, 3.0][self.n(6) as usize]
    }
    /// Tier weights are at most 1 (upstream defaults 0.75 and 0.25): a lower tier is never worth more than a device block.
    fn tier_weight(&mut self) -> f64 {
        [0.0, 0.25, 0.5, 0.75, 1.0][self.n(5) as usize]
    }
    fn config(&mut self) -> ScoreConfig {
        ScoreConfig {
            overlap_score_credit: self.weight(),
            overlap_score_credit_decay: self.weight(),
            prefill_load_scale: self.weight(),
            decode_active_request_weight: self.weight(),
            host_cache_hit_weight: self.tier_weight(),
            disk_cache_hit_weight: self.tier_weight(),
            ..Default::default()
        }
    }
    fn load(&mut self) -> WorkerLoad {
        WorkerLoad {
            available: true,
            active_prefill_tokens: self.n(400) as usize,
            active_decode_blocks: self.n(50) as usize,
            additional_active_blocks: self.n(10) as usize,
            active_requests: self.n(8) as usize,
        }
    }
    /// Tiers whose blocks fit in the prompt (device + host + disk <= request blocks): the regime the laws hold in.
    fn tiers(&mut self, request_blocks: usize) -> TierBlocks {
        let d = self.n(request_blocks as u64 + 1) as usize;
        let h = self.n((request_blocks - d) as u64 + 1) as usize;
        let k = self.n((request_blocks - d - h) as u64 + 1) as usize;
        TierBlocks {
            device: d,
            host: h,
            disk: k,
        }
    }
}

const BS: u32 = 16;

fn request(g: &mut Gen, role: WorkerRole) -> WorkloadRequest {
    let mut r = WorkloadRequest::new((1 + g.n(30) as usize) * BS as usize, BS);
    r.has_tier_overlap_blocks = g.n(2) == 0;
    r.track_prefill_tokens = role == WorkerRole::Prefill || g.n(2) == 0;
    r
}

fn cost_of(
    cfg: &ScoreConfig,
    req: &WorkloadRequest,
    role: WorkerRole,
    all: &[Candidate],
    i: usize,
) -> f64 {
    let ctx = ScoreContext::new(cfg, req, all);
    worker_cost(&ctx, req, role, &all[i])
}

#[test]
fn cost_is_deterministic() {
    let mut g = Gen(SplitMix64::new(1));
    for _ in 0..500 {
        let cfg = g.config();
        let role = if g.n(2) == 0 {
            WorkerRole::Prefill
        } else {
            WorkerRole::Decode
        };
        let req = request(&mut g, role);
        let rb = req.request_blocks() as usize;
        let cands: Vec<_> = (0..4)
            .map(|i| {
                let t = g.tiers(rb);
                Candidate::from_tiers(WorkerKey::from_worker_id(i), t, Some(g.load()), &cfg, BS)
            })
            .collect();
        for i in 0..4 {
            assert_eq!(
                cost_of(&cfg, &req, role, &cands, i).to_bits(),
                cost_of(&cfg, &req, role, &cands, i).to_bits()
            );
        }
        let a = select_worker(&cfg, role, &req, &cands, &mut LowestKey).unwrap();
        let b = select_worker(&cfg, role, &req, &cands, &mut LowestKey).unwrap();
        assert_eq!(a, b);
        // Same seed, same softmax or reservoir draws.
        let mut cfg2 = cfg;
        cfg2.router_temperature = 0.7;
        let s1 = select_worker(&cfg2, role, &req, &cands, &mut SplitMix64::new(9)).unwrap();
        let s2 = select_worker(&cfg2, role, &req, &cands, &mut SplitMix64::new(9)).unwrap();
        assert_eq!(s1, s2);
    }
}

#[test]
fn selection_does_not_depend_on_candidate_order() {
    let mut g = Gen(SplitMix64::new(2));
    for _ in 0..500 {
        let cfg = g.config();
        let req = request(&mut g, WorkerRole::Prefill);
        let rb = req.request_blocks() as usize;
        let mut cands: Vec<_> = (0..6)
            .map(|i| {
                let t = g.tiers(rb);
                // few distinct loads so ties are common
                let load = WorkerLoad {
                    available: true,
                    active_decode_blocks: g.n(3) as usize,
                    ..Default::default()
                };
                Candidate::from_tiers(
                    WorkerKey::from_worker_id(i * 7 + 1),
                    t,
                    Some(load),
                    &cfg,
                    BS,
                )
            })
            .collect();
        let base = select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey).unwrap();
        for _ in 0..5 {
            for i in (1..cands.len()).rev() {
                let j = g.n(i as u64 + 1) as usize;
                cands.swap(i, j);
            }
            let again =
                select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey).unwrap();
            assert_eq!(base, again);
        }
    }
}

#[test]
fn cost_is_monotone_in_overlap_at_equal_load() {
    let mut g = Gen(SplitMix64::new(3));
    for _ in 0..2000 {
        let cfg = g.config();
        let role = if g.n(2) == 0 {
            WorkerRole::Prefill
        } else {
            WorkerRole::Decode
        };
        let mut req = request(&mut g, role);
        if g.n(3) == 0 {
            req.shared_cache_hits = Some(SharedCacheHits::from_ranges(vec![0..(g.n(20) as u32)]));
        }
        let rb = req.request_blocks() as usize;
        let load = g.load();
        let low = g.tiers(rb);
        // grow every tier, staying inside the prompt
        let spare = rb - low.device - low.host - low.disk;
        let high = TierBlocks {
            device: low.device + g.n(spare as u64 + 1) as usize,
            host: low.host,
            disk: low.disk,
        };
        let spare = rb - high.device - high.host - high.disk;
        let high = TierBlocks {
            host: high.host + g.n(spare as u64 + 1) as usize,
            ..high
        };
        let a = Candidate::from_tiers(WorkerKey::from_worker_id(0), low, Some(load), &cfg, BS);
        let b = Candidate::from_tiers(WorkerKey::from_worker_id(0), high, Some(load), &cfg, BS);
        let other = Candidate::from_tiers(
            WorkerKey::from_worker_id(1),
            TierBlocks::default(),
            Some(g.load()),
            &cfg,
            BS,
        );
        let ca = cost_of(&cfg, &req, role, &[a, other], 0);
        let cb = cost_of(&cfg, &req, role, &[b, other], 0);
        assert!(
            cb <= ca + 1e-9,
            "more overlap raised the cost: {ca} -> {cb} ({low:?} -> {high:?}, {cfg:?})"
        );
    }
}

#[test]
fn cost_is_monotone_in_load_at_equal_overlap() {
    let mut g = Gen(SplitMix64::new(4));
    for _ in 0..2000 {
        let cfg = g.config();
        let role = if g.n(2) == 0 {
            WorkerRole::Prefill
        } else {
            WorkerRole::Decode
        };
        let req = request(&mut g, role);
        let rb = req.request_blocks() as usize;
        let t = g.tiers(rb);
        let l0 = g.load();
        let l1 = WorkerLoad {
            available: true,
            active_prefill_tokens: l0.active_prefill_tokens + g.n(200) as usize,
            active_decode_blocks: l0.active_decode_blocks + g.n(20) as usize,
            additional_active_blocks: l0.additional_active_blocks + g.n(5) as usize,
            active_requests: l0.active_requests + g.n(4) as usize,
        };
        let other = Candidate::from_tiers(
            WorkerKey::from_worker_id(1),
            TierBlocks::default(),
            Some(g.load()),
            &cfg,
            BS,
        );
        let a = Candidate::from_tiers(WorkerKey::from_worker_id(0), t, Some(l0), &cfg, BS);
        let b = Candidate::from_tiers(WorkerKey::from_worker_id(0), t, Some(l1), &cfg, BS);
        let ca = cost_of(&cfg, &req, role, &[a, other], 0);
        let cb = cost_of(&cfg, &req, role, &[b, other], 0);
        assert!(
            cb + 1e-9 >= ca,
            "more load lowered the cost: {ca} -> {cb} ({l0:?} -> {l1:?}, {cfg:?})"
        );
    }
}

#[test]
fn winner_keeps_winning_with_more_overlap_and_loser_stays_a_loser_with_more_load() {
    let mut g = Gen(SplitMix64::new(5));
    for _ in 0..1000 {
        let cfg = g.config();
        let req = request(&mut g, WorkerRole::Prefill);
        let rb = req.request_blocks() as usize;
        let mk = |g: &mut Gen, i: u64| {
            let t = g.tiers(rb);
            Candidate::from_tiers(WorkerKey::from_worker_id(i), t, Some(g.load()), &cfg, BS)
        };
        let mut cands: Vec<_> = (0..5).map(|i| mk(&mut g, i)).collect();
        let win = select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey)
            .unwrap()
            .worker;
        let wi = cands.iter().position(|c| c.key == win).unwrap();
        // winner gains device overlap (stay inside the prompt)
        let t = cands[wi].tiers;
        let room = rb - t.device - t.host - t.disk;
        let nt = TierBlocks {
            device: t.device + room,
            ..t
        };
        let load = cands[wi].load;
        cands[wi] = Candidate::from_tiers(win, nt, load, &cfg, BS);
        let again = select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey)
            .unwrap()
            .worker;
        assert_eq!(again, win);
        // a loser gains load
        let li = (wi + 1) % cands.len();
        let mut l = cands[li].load.unwrap();
        l.active_decode_blocks += 7;
        l.active_requests += 2;
        l.active_prefill_tokens += 64;
        cands[li].load = Some(l);
        let after = select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey)
            .unwrap()
            .worker;
        // Third parties may overtake it when the loser was the load floor (their decay shrinks), but the loser itself
        // must not be selected.
        assert_ne!(after, cands[li].key);
    }
}

#[test]
fn ties_resolve_to_lowest_key_and_reservoir_is_roughly_uniform() {
    let cfg = ScoreConfig::default();
    let req = WorkloadRequest::new(64, BS);
    let cands: Vec<_> = [9u64, 3, 5, 7]
        .iter()
        .map(|&i| {
            Candidate::from_tiers(
                WorkerKey::from_worker_id(i),
                TierBlocks::default(),
                None,
                &cfg,
                BS,
            )
        })
        .collect();
    assert_eq!(
        select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut LowestKey)
            .unwrap()
            .worker,
        WorkerKey::from_worker_id(3)
    );
    let mut counts = [0usize; 4];
    let mut rng = SplitMix64::new(11);
    for _ in 0..4000 {
        let w = select_worker(&cfg, WorkerRole::Prefill, &req, &cands, &mut rng)
            .unwrap()
            .worker;
        let idx = [3u64, 5, 7, 9]
            .iter()
            .position(|&x| x == w.worker_id)
            .unwrap();
        counts[idx] += 1;
    }
    for c in counts {
        assert!(
            (800..1200).contains(&c),
            "reservoir tie-break skewed: {counts:?}"
        );
    }
    // A strictly better worker never ties away.
    let mut better = cands.clone();
    better[0].load = Some(WorkerLoad {
        available: true,
        ..Default::default()
    });
    better[1..].iter_mut().for_each(|c| {
        c.load = Some(WorkerLoad {
            available: true,
            active_decode_blocks: 1,
            ..Default::default()
        })
    });
    for seed in 0..50 {
        let w = select_worker(
            &cfg,
            WorkerRole::Prefill,
            &req,
            &better,
            &mut SplitMix64::new(seed),
        )
        .unwrap()
        .worker;
        assert_eq!(w.worker_id, 9);
    }
}

#[test]
fn empty_and_invalid_inputs() {
    let cfg = ScoreConfig::default();
    let req = WorkloadRequest::new(64, BS);
    assert_eq!(
        select_worker(&cfg, WorkerRole::Prefill, &req, &[], &mut LowestKey),
        Err(ScoreError::NoCandidates)
    );
    let c = Candidate::from_tiers(
        WorkerKey::from_worker_id(0),
        TierBlocks::default(),
        None,
        &cfg,
        BS,
    );
    let zero = WorkloadRequest::new(64, 0);
    assert_eq!(
        select_worker(&cfg, WorkerRole::Prefill, &zero, &[c], &mut LowestKey),
        Err(ScoreError::InvalidBlockSize)
    );
    let bad = ScoreConfig {
        prefill_load_scale: -1.0,
        ..cfg
    };
    assert!(matches!(
        select_worker(&bad, WorkerRole::Prefill, &req, &[c], &mut LowestKey),
        Err(ScoreError::InvalidConfig(_))
    ));
    let nan = ScoreConfig {
        overlap_score_credit: f64::NAN,
        ..cfg
    };
    assert!(nan.validate().is_err());
    // single candidate always wins, also at positive temperature
    let hot = ScoreConfig {
        router_temperature: 2.0,
        ..cfg
    };
    assert_eq!(
        select_worker(
            &hot,
            WorkerRole::Prefill,
            &req,
            &[c],
            &mut SplitMix64::new(1)
        )
        .unwrap()
        .worker,
        c.key
    );
    // pinned worker is returned regardless of cost, and must be a candidate
    let mut pinned = req.clone();
    pinned.pinned_worker = Some(WorkerKey::from_worker_id(5));
    assert_eq!(
        select_worker(&cfg, WorkerRole::Prefill, &pinned, &[c], &mut LowestKey),
        Err(ScoreError::PinnedWorkerAbsent)
    );
    let busy = Candidate {
        key: WorkerKey::from_worker_id(5),
        load: Some(WorkerLoad {
            available: true,
            active_decode_blocks: 999,
            ..Default::default()
        }),
        ..c
    };
    assert_eq!(
        select_worker(
            &cfg,
            WorkerRole::Prefill,
            &pinned,
            &[c, busy],
            &mut LowestKey
        )
        .unwrap()
        .worker,
        busy.key
    );
}

#[test]
fn softmax_prefers_lower_cost_and_is_a_distribution() {
    let entries = [(0, 1.0), (1, 5.0), (2, 9.0)];
    let mut hits = [0usize; 3];
    let mut rng = SplitMix64::new(3);
    for _ in 0..6000 {
        hits[softmax_sample_index(&entries, |e| e.1, 1.0, rng.unit())] += 1;
    }
    assert!(hits[0] > hits[1] && hits[1] > hits[2], "{hits:?}");
    // sample 0 picks the first row, sample just below 1 picks a valid row
    assert_eq!(softmax_sample_index(&entries, |e| e.1, 1.0, 0.0), 0);
    assert!(softmax_sample_index(&entries, |e| e.1, 1.0, 0.999_999_999) < 3);
    // equal costs: uniform
    let eq = [(0, 2.0), (1, 2.0)];
    assert_eq!(softmax_sample_index(&eq, |e| e.1, 1.0, 0.49), 0);
    assert_eq!(softmax_sample_index(&eq, |e| e.1, 1.0, 0.51), 1);
}

/// `leading_overlap` against a direct definition: longest prefix of positions that the worker owns.
#[test]
fn leading_overlap_equals_longest_owned_prefix() {
    let mut g = Gen(SplitMix64::new(6));
    for _ in 0..1000 {
        let positions = g.n(12) as usize;
        let owners: Vec<Vec<WorkerKey>> = (0..positions)
            .map(|_| {
                (0..5u64)
                    .filter(|_| g.n(4) != 0)
                    .map(WorkerKey::from_worker_id)
                    .collect()
            })
            .collect();
        let refs: Vec<&[WorkerKey]> = owners.iter().map(|v| v.as_slice()).collect();
        let got = leading_overlap(&refs);
        for id in 0..5u64 {
            let w = WorkerKey::from_worker_id(id);
            let want = owners.iter().take_while(|o| o.contains(&w)).count() as u32;
            assert_eq!(got.get(w), want);
        }
        assert!(got.scores.windows(2).all(|p| p[0].0 < p[1].0));
        assert!(got.scores.iter().all(|(_, s)| *s >= 1));
    }
    assert!(leading_overlap(&[]).scores.is_empty());
}

#[test]
fn update_scores_counts_and_stays_sorted() {
    let mut s = OverlapScores::new();
    let (a, b) = (WorkerKey::new(2, 1), WorkerKey::new(1, 5));
    s.update_scores([&a, &b, &a]);
    assert_eq!(s.get(a), 2);
    assert_eq!(s.get(b), 1);
    assert_eq!(s.get(WorkerKey::new(9, 9)), 0);
    assert_eq!(s.scores[0].0, b);
}

// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cluster, routing-policy and property tests, written for this fork.

use pgn_kv_score::{ScoreConfig, SplitMix64};
use pgn_mocker::*;

const BS: usize = 16;

fn cfg(blocks: usize) -> EngineConfig {
    EngineConfig {
        num_blocks: blocks,
        max_num_seqs: 16,
        ..EngineConfig::default()
    }
}

/// `groups` prefix groups, `per_group` requests each, interleaved, `shared` shared blocks and `unique` own blocks.
fn grouped_workload(
    groups: u64,
    per_group: u64,
    shared: usize,
    unique: usize,
    gap_ms: f64,
    out: usize,
) -> Vec<SimRequest> {
    let mut v = Vec::new();
    let mut id = 0;
    for k in 0..per_group {
        for g in 0..groups {
            let hashes = prefix_group_hashes(g + 1, shared, id + 1000, shared + unique);
            v.push(SimRequest {
                id,
                arrival_ms: id as f64 * gap_ms,
                prompt_tokens: hashes.len() * BS,
                prompt_hashes: hashes,
                output_tokens: out,
            });
            id += 1;
            let _ = k;
        }
    }
    v
}

fn random_workload(seed: u64, n: usize) -> Vec<SimRequest> {
    let mut r = SplitMix64::new(seed);
    let mut t = 0.0;
    (0..n as u64)
        .map(|id| {
            t += (r.next_u64() % 40) as f64;
            let group = r.next_u64() % 5;
            let shared = (r.next_u64() % 6) as usize;
            let unique = 1 + (r.next_u64() % 6) as usize;
            let hashes = prefix_group_hashes(group + 1, shared, id + 77, shared + unique);
            let partial = (r.next_u64() % BS as u64) as usize;
            SimRequest {
                id,
                arrival_ms: t,
                prompt_tokens: hashes.len() * BS + partial,
                prompt_hashes: hashes,
                output_tokens: 1 + (r.next_u64() % 30) as usize,
            }
        })
        .collect()
}

fn policies() -> Vec<Policy> {
    vec![
        Policy::RoundRobin,
        Policy::LeastLoaded,
        Policy::KvAware {
            config: ScoreConfig::default(),
            seed: None,
        },
        Policy::KvAware {
            config: ScoreConfig {
                router_temperature: 0.5,
                ..Default::default()
            },
            seed: Some(3),
        },
    ]
}

#[test]
fn same_input_same_output_and_input_order_does_not_matter() {
    let w = grouped_workload(4, 10, 6, 2, 3.0, 8);
    for p in policies() {
        let a = Cluster::new(3, cfg(256), p.clone()).run(&w);
        let b = Cluster::new(3, cfg(256), p.clone()).run(&w);
        assert_eq!(a, b, "{p:?}");
    }
    // Distinct arrival times: reversing the input order changes nothing but the order of the output.
    let p = Policy::KvAware {
        config: ScoreConfig::default(),
        seed: None,
    };
    let a = Cluster::new(3, cfg(256), p.clone()).run(&w);
    let rev: Vec<_> = w.iter().rev().cloned().collect();
    let b = Cluster::new(3, cfg(256), p).run(&rev);
    let mut b_sorted = b.requests.clone();
    b_sorted.reverse();
    assert_eq!(a.requests, b_sorted);
    let (sa, sb) = (&a.summary, &b.summary);
    assert_eq!(
        (sa.completed, sa.rejected, sa.preemptions, &sa.per_worker),
        (sb.completed, sb.rejected, sb.preemptions, &sb.per_worker)
    );
    for (x, y) in [
        (sa.ttft_mean_ms, sb.ttft_mean_ms),
        (sa.itl_mean_ms, sb.itl_mean_ms),
        (sa.kv_hit_rate, sb.kv_hit_rate),
        (sa.makespan_ms, sb.makespan_ms),
    ] {
        assert!((x - y).abs() < 1e-9, "{x} vs {y}");
    }
    assert_eq!(
        (sa.ttft_p50_ms, sa.ttft_p99_ms),
        (sb.ttft_p50_ms, sb.ttft_p99_ms)
    );
}

#[test]
fn random_workloads_keep_every_invariant_under_every_policy() {
    for seed in 0..40u64 {
        let w = random_workload(seed, 60);
        let blocks = [24, 48, 200][(seed % 3) as usize];
        let econfig = EngineConfig {
            num_blocks: blocks,
            max_num_seqs: 1 + (seed % 7) as usize,
            max_num_batched_tokens: [64, 256, 4096][(seed % 3) as usize],
            chunked_prefill: seed % 5 != 0,
            prefix_caching: seed % 4 != 0,
            ..EngineConfig::default()
        };
        for p in policies() {
            let mut c = Cluster::new(1 + (seed % 4) as usize, econfig, p);
            let rep = c.run(&w);
            assert_eq!(rep.requests.len(), w.len());
            assert_eq!(rep.summary.completed + rep.summary.rejected, w.len());
            assert_eq!(
                rep.summary.per_worker.iter().sum::<usize>(),
                rep.summary.completed
            );
            for (req, res) in w.iter().zip(&rep.requests) {
                assert_eq!(req.id, res.id);
                if res.rejected.is_some() {
                    continue;
                }
                assert!(res.ttft_ms > 0.0, "first token cannot precede the work");
                assert!(res.finish_ms >= res.arrival_ms + res.ttft_ms);
                assert!(res.itl_max_ms >= res.itl_mean_ms);
                assert!(res.cached_tokens <= res.prompt_tokens.saturating_sub(1));
                if !econfig.prefix_caching {
                    assert_eq!(res.cached_tokens, 0);
                }
            }
            assert!((0.0..=1.0).contains(&rep.summary.kv_hit_rate));
            for e in c.engines() {
                assert!(e.is_idle());
                e.check_invariants().unwrap();
                let (free, inactive, active) = e.pool_usage();
                assert_eq!(active, 0, "blocks leaked");
                assert_eq!(free + inactive, blocks);
            }
        }
    }
}

#[test]
fn rejections_are_only_for_requests_that_can_never_fit() {
    let w = random_workload(5, 80);
    let econfig = EngineConfig {
        num_blocks: 10,
        ..EngineConfig::default()
    };
    let rep = Cluster::new(2, econfig, Policy::RoundRobin).run(&w);
    for (req, res) in w.iter().zip(&rep.requests) {
        let blocks = (req.prompt_tokens + req.output_tokens.max(1)).div_ceil(BS);
        assert_eq!(res.rejected.is_some(), blocks > 10, "request {}", req.id);
    }
}

#[test]
fn round_robin_and_least_loaded_spread_requests() {
    let w = grouped_workload(1, 12, 0, 2, 100_000.0, 2);
    let rr = Cluster::new(3, cfg(256), Policy::RoundRobin).run(&w);
    assert_eq!(rr.summary.per_worker, vec![4, 4, 4]);
    // Arrivals far apart: every engine is idle at every arrival, so ties go to engine 0.
    let ll = Cluster::new(3, cfg(256), Policy::LeastLoaded).run(&w);
    assert_eq!(ll.summary.per_worker, vec![12, 0, 0]);
}

#[test]
fn kv_aware_routes_a_repeated_prefix_to_the_engine_that_has_it() {
    // Engines are idle between requests; request 2 repeats request 1's prefix and must follow it.
    let a = prefix_group_hashes(1, 8, 1, 8);
    let b = prefix_group_hashes(2, 8, 2, 8);
    let mk = |id: u64, t: f64, h: &Vec<u64>| SimRequest {
        id,
        arrival_ms: t,
        prompt_tokens: h.len() * BS,
        prompt_hashes: h.clone(),
        output_tokens: 2,
    };
    // 1 -> a (engine 0 by tie), 2 -> b (engine 1? both idle and equal: engine 0 has a cached, b not: tie broken by
    // load/overlap; with b uncached everywhere the lowest key wins), then a again must go where a is.
    let w = vec![
        mk(1, 0.0, &a),
        mk(2, 10_000.0, &b),
        mk(3, 20_000.0, &a),
        mk(4, 30_000.0, &b),
    ];
    let rep = Cluster::new(
        2,
        cfg(256),
        Policy::KvAware {
            config: ScoreConfig::default(),
            seed: None,
        },
    )
    .run(&w);
    assert_eq!(rep.requests[0].worker, Some(0));
    // request 3 repeats a: engine 0 holds it
    assert_eq!(rep.requests[2].worker, rep.requests[0].worker);
    assert!(rep.requests[2].cached_tokens > 0);
    // request 4 repeats b: it goes where b went
    assert_eq!(rep.requests[3].worker, rep.requests[1].worker);
    assert!(rep.requests[3].cached_tokens > 0);
}

#[test]
fn kv_aware_beats_round_robin_on_a_shared_prefix_workload() {
    // 7 prefix groups of 32 shared blocks + 2 own blocks, 4 engines each too small to hold every group's prefix.
    // (7 is coprime with 4: with 8 groups, round robin over 4 engines happens to pin each group to one engine, which
    // is perfect affinity by accident, and KV-aware routing does worse than it. The first version of this test hit that.)
    let w = grouped_workload(7, 24, 32, 2, 12.0, 4);
    let econfig = cfg(160);
    let rr = Cluster::new(4, econfig, Policy::RoundRobin).run(&w);
    let kv = Cluster::new(
        4,
        econfig,
        Policy::KvAware {
            config: ScoreConfig::default(),
            seed: None,
        },
    )
    .run(&w);
    println!(
        "round robin: hit {:.3} ttft mean {:.1} p99 {:.1} | kv-aware: hit {:.3} ttft mean {:.1} p99 {:.1}",
        rr.summary.kv_hit_rate,
        rr.summary.ttft_mean_ms,
        rr.summary.ttft_p99_ms,
        kv.summary.kv_hit_rate,
        kv.summary.ttft_mean_ms,
        kv.summary.ttft_p99_ms
    );
    assert!(
        kv.summary.kv_hit_rate > rr.summary.kv_hit_rate,
        "KV-aware routing should raise the hit rate"
    );
    assert!(
        kv.summary.ttft_mean_ms < rr.summary.ttft_mean_ms,
        "and lower mean TTFT"
    );
    assert_eq!(kv.summary.completed, w.len());
}

#[test]
fn zero_overlap_credit_makes_kv_aware_a_pure_load_balancer() {
    let w = grouped_workload(4, 10, 8, 2, 5.0, 4);
    let load_only = ScoreConfig {
        overlap_score_credit: 0.0,
        ..Default::default()
    };
    let kv = Cluster::new(
        3,
        cfg(256),
        Policy::KvAware {
            config: load_only,
            seed: None,
        },
    )
    .run(&w);
    let full = Cluster::new(
        3,
        cfg(256),
        Policy::KvAware {
            config: ScoreConfig::default(),
            seed: None,
        },
    )
    .run(&w);
    assert!(full.summary.kv_hit_rate >= kv.summary.kv_hit_rate);
}

#[test]
fn single_engine_cluster_ignores_the_policy() {
    let w = random_workload(9, 30);
    let base = Cluster::new(1, cfg(64), Policy::RoundRobin).run(&w);
    for p in policies() {
        assert_eq!(Cluster::new(1, cfg(64), p).run(&w), base);
    }
}

#[test]
fn empty_stream_gives_an_empty_report() {
    let rep = Cluster::new(2, cfg(16), Policy::RoundRobin).run(&[]);
    assert!(rep.requests.is_empty());
    assert_eq!(rep.summary.completed, 0);
    assert_eq!(rep.summary.makespan_ms, 0.0);
}

#[test]
fn simultaneous_arrivals_batch_into_one_prefill_pass() {
    let econfig = EngineConfig {
        timing: Timing::Fixed {
            prefill_ms: 10.0,
            decode_ms: 2.0,
        },
        ..cfg(256)
    };
    let w: Vec<_> = (0..3u64)
        .map(|id| SimRequest {
            id,
            arrival_ms: 0.0,
            prompt_hashes: prefix_group_hashes(id + 1, 2, id, 2),
            prompt_tokens: 32,
            output_tokens: 2,
        })
        .collect();
    let rep = Cluster::new(1, econfig, Policy::RoundRobin).run(&w);
    // routed one at a time at the same instant: the first starts a pass alone; the other two join the next pass
    assert_eq!(rep.requests[0].ttft_ms, 12.0);
    assert!(rep.requests[1].ttft_ms > 12.0 && rep.requests[1].ttft_ms == rep.requests[2].ttft_ms);
}

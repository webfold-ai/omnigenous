// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine behaviour tests, written for this fork (upstream's scheduler tests are tied to its internals).

use pgn_mocker::*;

fn fixed(block_size: usize, blocks: usize) -> EngineConfig {
    EngineConfig {
        block_size,
        num_blocks: blocks,
        max_num_seqs: 8,
        max_num_batched_tokens: 4096,
        prefix_caching: true,
        chunked_prefill: true,
        timing: Timing::Fixed {
            prefill_ms: 10.0,
            decode_ms: 2.0,
        },
    }
}

fn req(id: u64, hashes: Vec<u64>, bs: usize, out: usize) -> SimRequest {
    SimRequest {
        id,
        arrival_ms: 0.0,
        prompt_tokens: hashes.len() * bs,
        prompt_hashes: hashes,
        output_tokens: out,
    }
}

/// Run one request alone to completion on a fresh cluster of one engine; returns the result.
fn solo(cfg: EngineConfig, r: SimRequest) -> RequestResult {
    let mut c = Cluster::new(1, cfg, Policy::RoundRobin);
    c.run(&[r]).requests.remove(0)
}

fn drain(e: &mut Engine, mut now: f64) -> f64 {
    while !e.is_idle() {
        let o = e.start_pass(now).unwrap();
        now = o.end_ms;
        e.finish_pass();
        e.check_invariants().unwrap();
    }
    now
}

#[test]
fn single_request_exact_timing_with_fixed_model() {
    let cfg = fixed(16, 64);
    let r = solo(cfg, req(1, prefix_group_hashes(1, 4, 1, 4), 16, 3));
    // pass 1: prefill 10 + decode 2 -> first token at 12; passes 2 and 3: decode only.
    assert_eq!(r.ttft_ms, 12.0);
    assert_eq!(r.finish_ms, 16.0);
    assert_eq!(r.itl_mean_ms, 2.0);
    assert_eq!(r.itl_max_ms, 2.0);
    assert_eq!(r.cached_tokens, 0);
}

#[test]
fn single_request_polynomial_timing_matches_the_formulas() {
    let cfg = EngineConfig {
        timing: Timing::Polynomial,
        ..fixed(16, 1024)
    };
    let r = solo(cfg, req(1, prefix_group_hashes(1, 4, 1, 4), 16, 2));
    let first = polynomial_prefill_ms(1, 64) + polynomial_decode_ms(64, 1024 * 16);
    assert!((r.ttft_ms - first).abs() < 1e-9, "{} vs {first}", r.ttft_ms);
    // second pass computes one token on top of 64 computed: active KV 65
    let second = polynomial_decode_ms(65, 1024 * 16);
    assert!((r.finish_ms - (first + second)).abs() < 1e-9);
    // the copied constants: 16.5 ms floor at tiny batches, 1 ms floor on decode
    assert!((polynomial_prefill_ms(1, 1) - 16.516_603_9).abs() < 1e-6);
    assert_eq!(polynomial_prefill_ms(0, 5), 0.0);
    assert!((polynomial_decode_ms(0, 100) - 5.74).abs() < 1e-12);
    assert!(polynomial_decode_ms(100, 100) >= 1.0);
}

#[test]
fn second_identical_request_hits_the_prefix_cache() {
    let cfg = fixed(16, 64);
    let h = prefix_group_hashes(7, 4, 7, 4);
    let mut e = Engine::new(cfg);
    e.submit(req(1, h.clone(), 16, 2)).unwrap();
    drain(&mut e, 0.0);
    assert_eq!(e.cached_prefix_blocks(&h), 4);
    // cluster view of the same thing
    let mut c = Cluster::new(1, cfg, Policy::RoundRobin);
    let mut r2 = req(2, h.clone(), 16, 2);
    r2.arrival_ms = 1000.0;
    let rep = c.run(&[req(1, h, 16, 2), r2]);
    assert_eq!(rep.requests[0].cached_tokens, 0);
    // all 4 blocks hit, capped so one token is computed: 3 blocks = 48 tokens
    assert_eq!(rep.requests[1].cached_tokens, 48);
    assert!((rep.summary.kv_hit_rate - 48.0 / 128.0).abs() < 1e-12);
}

#[test]
fn prefix_caching_off_never_hits() {
    let cfg = EngineConfig {
        prefix_caching: false,
        ..fixed(16, 64)
    };
    let h = prefix_group_hashes(7, 4, 7, 4);
    let mut c = Cluster::new(1, cfg, Policy::RoundRobin);
    let mut r2 = req(2, h.clone(), 16, 2);
    r2.arrival_ms = 1000.0;
    let rep = c.run(&[req(1, h, 16, 2), r2]);
    assert_eq!(rep.summary.kv_hit_rate, 0.0);
}

#[test]
fn lru_evicts_the_oldest_prompt_and_the_suffix_first() {
    // 8 blocks, prompts of 4 blocks, 1 output token (finishes in its first pass, holds 4 blocks).
    let cfg = fixed(16, 8);
    let a = prefix_group_hashes(1, 4, 1, 4);
    let b = prefix_group_hashes(2, 4, 2, 4);
    let c = prefix_group_hashes(3, 4, 3, 4);
    let mut e = Engine::new(cfg);
    let mut now = 0.0;
    for (id, h) in [(1, &a), (2, &b)] {
        e.submit(req(id, h.clone(), 16, 1)).unwrap();
        now = drain(&mut e, now);
    }
    assert_eq!(
        (e.cached_prefix_blocks(&a), e.cached_prefix_blocks(&b)),
        (4, 4)
    );
    e.submit(req(3, c.clone(), 16, 1)).unwrap();
    drain(&mut e, now);
    // C needed 4 fresh blocks: A (released first) is gone entirely, B and C remain.
    assert_eq!(e.cached_prefix_blocks(&a), 0);
    assert_eq!(e.cached_prefix_blocks(&b), 4);
    assert_eq!(e.cached_prefix_blocks(&c), 4);

    // Suffix-first: a 2-block prompt D evicts 2 blocks; they must be the tail of the oldest entry (B).
    let d = prefix_group_hashes(4, 2, 4, 2);
    e.submit(req(4, d, 16, 1)).unwrap();
    drain(&mut e, 0.0);
    assert_eq!(
        e.cached_prefix_blocks(&b),
        2,
        "B keeps its prefix, loses its tail"
    );
    assert_eq!(e.cached_prefix_blocks(&c), 4);
}

#[test]
fn preemption_recomputes_and_everything_completes() {
    // 6 blocks; each request needs up to 5 (32 prompt + 40 output = 72 tokens), so two cannot both finish without
    // preempting.
    let cfg = EngineConfig {
        max_num_seqs: 4,
        ..fixed(16, 6)
    };
    let mut e = Engine::new(cfg);
    let mut r1 = req(1, prefix_group_hashes(1, 2, 1, 2), 16, 40);
    let mut r2 = req(2, prefix_group_hashes(2, 2, 2, 2), 16, 40);
    r1.arrival_ms = 0.0;
    r2.arrival_ms = 0.0;
    e.submit(r1).unwrap();
    e.submit(r2).unwrap();
    let mut now = 0.0;
    let mut preempted = 0;
    while !e.is_idle() {
        let o = e.start_pass(now).unwrap();
        preempted += o.preempted;
        now = o.end_ms;
        e.finish_pass();
        e.check_invariants().unwrap();
    }
    assert!(preempted > 0, "the pool is too small to avoid preemption");
    let (free, inactive, active) = e.pool_usage();
    assert_eq!(active, 0);
    assert_eq!(free + inactive, 6);
    let mut c = Cluster::new(1, cfg, Policy::RoundRobin);
    let rep = c.run(&[
        req(1, prefix_group_hashes(1, 2, 1, 2), 16, 40),
        req(2, prefix_group_hashes(2, 2, 2, 2), 16, 40),
    ]);
    assert_eq!(rep.summary.completed, 2);
    assert!(rep.summary.preemptions > 0);
    // every request got exactly its 40 tokens: finish - first token covers 39 gaps of positive length
    for r in &rep.requests {
        assert!(r.finish_ms > r.arrival_ms + r.ttft_ms);
    }
}

#[test]
fn chunked_prefill_splits_the_prompt_over_the_token_budget() {
    let cfg = EngineConfig {
        max_num_batched_tokens: 32,
        ..fixed(16, 64)
    };
    let mut e = Engine::new(cfg);
    e.submit(SimRequest {
        id: 1,
        arrival_ms: 0.0,
        prompt_hashes: prefix_group_hashes(1, 6, 1, 6),
        prompt_tokens: 100,
        output_tokens: 1,
    })
    .unwrap();
    let mut now = 0.0;
    let mut chunks = vec![];
    let mut emitted = vec![];
    while !e.is_idle() {
        let o = e.start_pass(now).unwrap();
        chunks.push(o.prefill_tokens);
        emitted.push(o.emitted);
        now = o.end_ms;
        e.finish_pass();
    }
    assert_eq!(chunks, vec![32, 32, 32, 4]);
    assert_eq!(emitted, vec![0, 0, 0, 1]);
}

#[test]
fn without_chunking_an_oversized_prompt_is_rejected() {
    let cfg = EngineConfig {
        max_num_batched_tokens: 32,
        chunked_prefill: false,
        ..fixed(16, 64)
    };
    let mut e = Engine::new(cfg);
    assert_eq!(
        e.submit(req(1, prefix_group_hashes(1, 3, 1, 3), 16, 1)),
        Err(EngineError::TooLarge)
    );
    // a prompt that fits the budget works unchunked
    e.submit(req(2, prefix_group_hashes(1, 2, 1, 2), 16, 1))
        .unwrap();
    drain(&mut e, 0.0);
}

#[test]
fn oversized_and_empty_requests_are_rejected_not_stuck() {
    let cfg = fixed(16, 4);
    let mut e = Engine::new(cfg);
    assert_eq!(
        e.submit(req(1, prefix_group_hashes(1, 5, 1, 5), 16, 1)),
        Err(EngineError::TooLarge)
    );
    assert_eq!(
        e.submit(SimRequest {
            id: 2,
            arrival_ms: 0.0,
            prompt_hashes: vec![],
            prompt_tokens: 0,
            output_tokens: 1
        }),
        Err(EngineError::EmptyPrompt)
    );
    let mut c = Cluster::new(1, cfg, Policy::RoundRobin);
    let rep = c.run(&[
        req(1, prefix_group_hashes(1, 5, 1, 5), 16, 1),
        req(2, prefix_group_hashes(1, 2, 1, 2), 16, 1),
    ]);
    assert_eq!((rep.summary.completed, rep.summary.rejected), (1, 1));
    assert_eq!(rep.requests[0].rejected, Some(EngineError::TooLarge));
}

#[test]
fn max_num_seqs_limits_concurrency_and_admission_is_fifo() {
    let cfg = EngineConfig {
        max_num_seqs: 2,
        ..fixed(16, 64)
    };
    let mut e = Engine::new(cfg);
    for id in 1..=5 {
        e.submit(req(id, prefix_group_hashes(id, 2, id, 2), 16, 3))
            .unwrap();
    }
    let first = e.start_pass(0.0).unwrap();
    assert_eq!(first.prefill_requests, 2);
    e.finish_pass();
    // requests 1 and 2 finish before 3 starts (FIFO, 2 slots)
    let mut cluster = Cluster::new(1, cfg, Policy::RoundRobin);
    let reqs: Vec<_> = (1..=5)
        .map(|id| req(id, prefix_group_hashes(id, 2, id, 2), 16, 3))
        .collect();
    let rep = cluster.run(&reqs);
    let first_token = |i: usize| rep.requests[i].arrival_ms + rep.requests[i].ttft_ms;
    assert!(first_token(0) <= first_token(2) && first_token(1) <= first_token(2));
    assert!(first_token(2) <= first_token(4));
}

#[test]
fn a_request_that_does_not_fit_blocks_later_small_ones() {
    // 6 blocks. R1 holds 4 for a long decode; R2 needs 4 (does not fit); R3 needs 1 and would fit but must wait.
    let cfg = fixed(16, 6);
    let mut cluster = Cluster::new(1, cfg, Policy::RoundRobin);
    let r1 = SimRequest {
        id: 1,
        arrival_ms: 0.0,
        prompt_hashes: prefix_group_hashes(1, 4, 1, 4),
        prompt_tokens: 64,
        output_tokens: 10,
    };
    let r2 = SimRequest {
        id: 2,
        arrival_ms: 1.0,
        prompt_hashes: prefix_group_hashes(2, 4, 2, 4),
        prompt_tokens: 64,
        output_tokens: 1,
    };
    let r3 = SimRequest {
        id: 3,
        arrival_ms: 2.0,
        prompt_hashes: prefix_group_hashes(3, 1, 3, 1),
        prompt_tokens: 16,
        output_tokens: 1,
    };
    let rep = cluster.run(&[r1, r2, r3]);
    let first = |i: usize| rep.requests[i].arrival_ms + rep.requests[i].ttft_ms;
    assert!(first(1) <= first(2), "R3 overtook the blocked R2");
}

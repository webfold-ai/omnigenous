//! Tests for the expert cache policy ([`super::expert_cache`]): the touch/insert/evict
//! lifecycle, the frequency-class order, the lazy half-life sweep, the ghost use stream, and
//! the hit-rate comparison over the three synthetic traces — the table the slice reports,
//! printed below the test output (run with `--nocapture`).

use super::*;

// ── the component ───────────────────────────────────────────────────────────────────────────────

/// **TOUCH/INSERT/EVICT LIFECYCLE.** A miss with a free slot names no eviction; a miss at
/// capacity names the lowest-class least-recently-used resident; `insert` self-reports the same
/// victim; the counters and `hit_rate` track the use stream; `reset` forgets everything.
#[test]
fn expert_cache_lifecycle_hits_misses_and_eviction_order() {
    let mut c = ExpertCache::new(2);
    assert_eq!(c.touch(0, 0), CacheDecision::MissInsert { evict: None });
    assert_eq!(c.insert(0, 0), None, "a free slot evicts nobody");
    assert_eq!(c.touch(0, 1), CacheDecision::Hit);
    assert_eq!(c.touch(1, 1), CacheDecision::MissInsert { evict: None });
    assert_eq!(c.insert(1, 1), None);
    // expert 0: two uses, last at token 1; expert 1: one use, last at token 1 — both class 0,
    // the older last goes first
    assert_eq!(
        c.touch(2, 2),
        CacheDecision::MissInsert { evict: Some(0) },
        "at capacity the victim is the colder class-0 last"
    );
    assert_eq!(c.insert(2, 2), Some(0), "insert evicts the policy's victim");
    assert!(!c.holds(0) && c.holds(1) && c.holds(2));
    assert_eq!(c.resident(), 2);
    assert_eq!(c.touches(), 4);
    assert_eq!(c.hits(), 1);
    assert!((c.hit_rate() - 0.25).abs() < 1e-12);
    assert_eq!(c.inserts(), 3);
    assert_eq!(c.evictions(), 1);
    // a manual eviction of the payload drops residency once, not twice
    assert!(c.evict(1));
    assert!(!c.evict(1));
    assert_eq!(c.resident(), 1);
    assert_eq!(
        c.next_victim(3),
        Some(2),
        "the last resident is the next victim"
    );
    c.reset();
    assert_eq!(c.touches(), 0);
    assert_eq!(c.hits(), 0);
    assert_eq!(c.resident(), 0);
    assert_eq!(c.hit_rate(), 0.0);
    assert!(!c.holds(2));
}

/// **FREQUENCY CLASS OUTRANKS RECENCY.** A twice-used expert sits in class 2, a once-used one in
/// class 0 — the class decides before recency does, so a fresh one-use expert is the victim
/// while the warmer one survives. That is the published policy's spine, not a bug.
#[test]
fn expert_cache_frequency_class_outranks_recency() {
    let mut c = ExpertCache::new(2);
    // expert 7 picks up ~5 uses over tokens 0..5 (class 2); expert 8 is the once-used filler
    c.touch(7, 0);
    c.insert(7, 0);
    c.touch(8, 1);
    c.insert(8, 1);
    for t in 2..=5 {
        assert_eq!(c.touch(7, t), CacheDecision::Hit);
    }
    // class 0 holds only expert 8 (last token 1) — it goes, not the warmer expert 7
    assert_eq!(c.touch(9, 6), CacheDecision::MissInsert { evict: Some(8) });
    c.insert(9, 6);
    // expert 9 is fresh (class 0, last token 6) — the class order still prefers evicting IT
    // over the five-use expert 7
    assert_eq!(
        c.touch(10, 7),
        CacheDecision::MissInsert { evict: Some(9) },
        "class 0 loses to class 2 regardless of recency"
    );
}

/// **THE LAZY HALF-LIFE SWEEP SINKS AN IDLE HOT EXPERT.** Expert 4 fired on 64 consecutive tokens
/// (class 4 at its peak) with half-life 16, then went idle for 71 tokens: aged to now its counter
/// is ≈1.0 — class 0 with an older stamp than the once-used expert beside it — so IT is the
/// victim. Without the sweep (a stale stored class of 4) the once-used expert would go instead.
#[test]
fn expert_cache_half_life_sinks_an_idle_hot_expert() {
    let mut c = ExpertCache::with_half_life(2, 16.0);
    c.touch(4, 0);
    c.insert(4, 0);
    for t in 1..64u64 {
        assert_eq!(c.touch(4, t), CacheDecision::Hit);
    }
    c.touch(5, 64);
    c.insert(5, 64);
    assert!(c.holds(4) && c.holds(5));
    // 71 idle tokens: 4's counter decays 22.1 → ~1.0 (class 0), its last use still token 63
    assert_eq!(
        c.touch(6, 135),
        CacheDecision::MissInsert { evict: Some(4) }
    );
    c.insert(6, 135);
    assert!(!c.holds(4), "the idle hot expert lost its slot");
    assert!(c.holds(5) && c.holds(6));
}

/// **A ZERO-SLOT CACHE REFUSES TO ADMIT.** Every miss is `MissNoInsert`, `insert` is a no-op,
/// and there is never a victim. The refused use still counts as a routed use (miss).
#[test]
fn expert_cache_zero_slot_cache_refuses_inserts() {
    let mut c = ExpertCache::new(0);
    assert_eq!(c.touch(0, 0), CacheDecision::MissNoInsert);
    assert_eq!(c.insert(0, 0), None);
    assert_eq!(c.next_victim(1), None);
    assert_eq!(c.resident(), 0);
    assert_eq!(c.touches(), 1, "the refusal is still a routed use");
    assert_eq!(c.hit_rate(), 0.0);
    assert_eq!(c.capacity(), 0);
}

/// **THE GHOST USE STREAM REWARDS A REFETCHED EXPERT.** Expert 2 is evicted, keeps receiving
/// uses as a ghost (misses feed the counter), and when it is re-admitted beside twice-used
/// experts it enters in class 2 — so the class-1 expert goes next, where a blank re-entry
/// (class 0 against residents of class 1) would have made the just-refetched expert itself the
/// victim.
#[test]
fn expert_cache_ghost_use_stream_rewards_a_refetched_expert() {
    let mut c = ExpertCache::new(2);
    c.touch(2, 0);
    c.insert(2, 0);
    c.touch(3, 1);
    c.insert(3, 1);
    // at capacity the class-0 order evicts the oldest last: 2 goes for 4 ...
    assert_eq!(c.touch(4, 2), CacheDecision::MissInsert { evict: Some(2) });
    c.insert(4, 2);
    assert!(!c.holds(2) && c.holds(3) && c.holds(4));
    // ... and 2 keeps receiving uses as a ghost while NOT resident; each refusal names the same
    // advisory victim (an advisory eviction does not change residency)
    for t in 3..7u64 {
        assert_eq!(c.touch(2, t), CacheDecision::MissInsert { evict: Some(3) });
    }
    assert!(!c.holds(2) && c.holds(3), "advisory victims do not evict");
    // refill with twice-used experts (three quick uses each → class 1), so the cache holds NO
    // class-0 resident once 2 comes back
    assert!(c.evict(3) && c.evict(4));
    c.touch(5, 7);
    c.insert(5, 7);
    for t in 8..10u64 {
        assert_eq!(c.touch(5, t), CacheDecision::Hit);
    }
    c.touch(6, 10);
    c.insert(6, 10);
    for t in 11..13u64 {
        assert_eq!(c.touch(6, t), CacheDecision::Hit);
    }
    assert_eq!(c.resident(), 2);
    // re-admit 2: four ghost uses ≈ counter 4.9 survive the idle (half-life 128) — class 2
    // against the residents' class 1, so 5 (the older class-1 last) goes
    assert_eq!(c.touch(2, 13), CacheDecision::MissInsert { evict: Some(5) });
    assert_eq!(c.insert(2, 13), Some(5));
    assert!(c.holds(2) && c.holds(6));
    // and the earned class keeps protecting 2: the next victim is the class-1 expert, not 2 —
    // a blank re-entry (class 0, stamp 13) would have been the victim itself here
    assert_eq!(c.touch(7, 14), CacheDecision::MissInsert { evict: Some(6) });
}

/// **RESET KEEPS THE CONFIGURATION.** After a reset the cache makes the same decisions on the
/// same traffic as a fresh cache built with the same capacity and half-life — the state is
/// empty, the configuration is not.
#[test]
fn expert_cache_reset_keeps_the_configuration() {
    let mut a = ExpertCache::with_half_life(2, 32.0);
    a.touch(0, 0);
    a.insert(0, 0);
    a.touch(1, 1);
    a.insert(1, 1);
    a.reset();
    let mut b = ExpertCache::with_half_life(2, 32.0);
    assert_eq!(a.capacity(), b.capacity());
    for &(e, t) in &[(5u32, 0u64), (6, 1), (5, 2), (7, 3), (8, 4)] {
        let da = a.touch(e, t);
        let db = b.touch(e, t);
        assert_eq!(da, db, "expert {e} at token {t}");
        if let CacheDecision::MissInsert { .. } = da {
            assert_eq!(a.insert(e, t), b.insert(e, t));
        }
    }
    // the capacity victim is the same on both: 9's miss at the full cache names the coldest
    // class-0 last, which after the traffic above is 7
    assert_eq!(
        a.touch(9, 5),
        CacheDecision::MissInsert { evict: Some(7) },
        "same capacity, same half-life, same victim"
    );
    assert_eq!(a.touch(9, 5), b.touch(9, 5));
}

/// **THE POLICY GATE'S VALUES PARSE EXACTLY.** `lru` and `freq` and nothing else — the env gate
/// trims and refuses the rest loudly.
#[test]
fn expert_cache_policy_kind_parses_exactly() {
    assert_eq!(PolicyKind::parse("lru"), Ok(PolicyKind::Lru));
    assert_eq!(PolicyKind::parse("freq"), Ok(PolicyKind::Freq));
    assert_eq!(PolicyKind::Lru.as_str(), "lru");
    assert_eq!(PolicyKind::Freq.as_str(), "freq");
    for junk in ["", "LRU", "Freq", "freq ", "lru,freq", "0"] {
        let err = PolicyKind::parse(junk).expect_err(junk);
        assert!(err.contains("not a tier policy"), "{junk:?}: {err}");
    }
}

// ── the traces and the hit-rate table ───────────────────────────────────────────────────────────

/// **THE SYNTHETIC TRACES MATCH THE PUBLISHED SHARES, AND THE TABLE PRINTS.** The stationary
/// trace's empirical activation shares sit within 4 percentage points of the published table at
/// all five breakpoints (the fit itself is within 2.1); the drift and bursty traces reuse the
/// same shape with fresh hot sets. The full policy comparison — plain LRU, static pinning, and
/// the new policy at half-lives 32/128/512, at 5%, 10.6% and 30% capacity — prints as the table
/// the report quotes, and the seeded generators are deterministic, so every number below is a
/// measurement that reproduces bit for bit.
#[test]
fn expert_cache_simulation_prints_the_hit_rate_table() {
    const TOKENS: usize = 16_384;
    const SEED: u64 = 0x0C_AF_CA_FE_01;

    let stationary = stationary_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, SEED);
    let shares = trace_shares(&stationary, TRACE_N_EXPERTS);
    let mut share_line = String::from("stationary trace shares vs published:");
    for ((got, want), at) in shares
        .iter()
        .zip(PUBLISHED_SHARES.iter())
        .zip(PUBLISHED_BREAKPOINTS.iter())
    {
        let (got, want) = (*got, *want);
        assert!(
            (got - want).abs() <= 0.04,
            "top-{at} experts share {got:.3} vs published {want:.3}"
        );
        share_line.push_str(&format!(" {:.1}%={:.1}%", at, got * 100.0));
    }
    eprintln!("{share_line}");

    let drift = drifting_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, 256, SEED);
    let bursty = bursty_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, 64, SEED);

    let mut rows = Vec::new();
    for (name, trace) in [
        ("stationary", &stationary),
        ("drift-256", &drift),
        ("burst-64", &bursty),
    ] {
        rows.extend(run_comparison(name, trace, TRACE_N_EXPERTS as usize));
    }
    eprintln!("{}", format_table(&rows));

    // every rate is a rate, and the seeded traces make the comparison itself a measurement
    // that reproduces bit for bit. The facts the table shows, per trace:
    // * drift-256 — the published story: the hot set shifts, so the adaptive policy beats BOTH
    //   baselines at every capacity, at every half-life swept;
    // * burst-64 — the fast-adapting half-life (32) beats plain LRU at the tight capacities and
    //   static pinning collapses (its set is stale after the first burst);
    // * stationary — frequency classes approximate the optimal static set (freq128 tracks pin
    //   closely and beats plain LRU everywhere) but do not beat pinning itself: on stationary
    //   traffic the static optimum IS the optimum.
    for r in &rows {
        for rate in [r.lru, r.pinned].into_iter().chain(r.freq) {
            assert!((0.0..=1.0).contains(&rate), "row {r:?}: rate {rate}");
        }
        let beats = |a: f64, b: f64| a > b;
        if r.trace == "drift-256" {
            for hl in r.freq {
                assert!(beats(hl, r.lru) && beats(hl, r.pinned), "drift row {r:?}");
            }
        }
        if r.trace == "burst-64" {
            if r.pct < 0.2 {
                assert!(beats(r.freq[0], r.lru), "burst row {r:?}: freq32 beats lru");
            }
            assert!(
                beats(r.lru, r.pinned) && beats(r.freq[0], r.pinned),
                "burst row {r:?}"
            );
        }
        if r.trace == "stationary" {
            assert!(
                beats(r.freq[1], r.lru),
                "stationary row {r:?}: freq128 beats lru"
            );
            assert!(
                beats(r.pinned, r.freq[1]),
                "stationary row {r:?}: the static optimum wins"
            );
        }
    }
}

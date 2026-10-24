//! Sampled (not exhaustive) properties over many seeded random schedules of join, leave (failure detection), crash,
//! restart, heal, ready and commit. A failure message names the seed, so a run can be replayed.

use quorum::replica::{weights_at, Replica, ReplicaState};
use quorum::sim::Sim;
use quorum::{should_commit, Options};

const SEEDS: u64 = 3000;

#[test]
fn no_split_brain_no_commit_without_ready_over_3000_seeds() {
    // check() runs after every action: one member list per generation across all replica views and the record,
    // generation never decreases, and each commit's outcome equals the gate computed from the pre-state.
    let mut totals = quorum::sim::Stats::default();
    for seed in 0..SEEDS {
        let n = 2 + (seed % 5) as usize; // 2..=6 replicas
        let min = 1 + (seed / 5 % 3) as usize; // 1..=3
        let min = min.min(n);
        let mut sim = Sim::new(n, min, seed);
        sim.run(400)
            .unwrap_or_else(|e| panic!("seed {seed} n {n} min {min}: {e}"));
        totals.forms += sim.stats.forms;
        totals.commits += sim.stats.commits;
        totals.commit_rejected += sim.stats.commit_rejected;
        totals.heals += sim.stats.heals;
        totals.heal_failures += sim.stats.heal_failures;
        totals.crashes += sim.stats.crashes;
        totals.form_rejected += sim.stats.form_rejected;
    }
    // the sample must actually exercise the paths it claims to cover
    assert!(totals.forms > 10_000, "{totals:?}");
    assert!(totals.commits > 1_000, "{totals:?}");
    assert!(totals.commit_rejected > 100, "{totals:?}");
    assert!(totals.heals > 500, "{totals:?}");
    assert!(totals.heal_failures > 10, "{totals:?}");
    assert!(totals.crashes > 5_000, "{totals:?}");
    assert!(totals.form_rejected > 100, "{totals:?}");
}

#[test]
fn recovery_heals_from_a_max_step_member_and_commits_resume_over_3000_seeds() {
    let mut healed_in_settle = 0u64;
    for seed in 0..SEEDS {
        let n = 2 + (seed % 5) as usize;
        let min = (1 + (seed / 5 % 3) as usize).min(n);
        let mut sim = Sim::new(n, min, seed ^ 0xA5A5);
        sim.run(300)
            .unwrap_or_else(|e| panic!("seed {seed} chaos: {e}"));
        // random crashes happen in the chaos phase; now crash a random-looking subset, then recover
        let heals0 = sim.stats.heals;
        let committed0 = sim.q.committed;
        let done = sim
            .settle(3)
            .unwrap_or_else(|e| panic!("seed {seed} settle: {e}"));
        assert_eq!(done, 3);
        assert_eq!(sim.q.committed, committed0 + 3);
        healed_in_settle += sim.stats.heals - heals0;
        // all replicas agree on step and weights, and the weights are the right ones for that step
        let step = sim.replicas[0].step;
        for r in &sim.replicas {
            assert_eq!(r.state, ReplicaState::Healthy, "seed {seed}");
            assert_eq!(r.step, step, "seed {seed}");
            assert_eq!(r.weights, weights_at(step), "seed {seed}");
        }
        // a second chaos phase after recovery keeps every invariant
        sim.run(100)
            .unwrap_or_else(|e| panic!("seed {seed} chaos2: {e}"));
    }
    assert!(
        healed_in_settle > 300,
        "settle healed only {healed_in_settle} replicas"
    );
}

#[test]
fn simulation_is_deterministic_per_seed() {
    let run = |seed| {
        let mut s = Sim::new(5, 2, seed);
        s.run(500).unwrap();
        (s.q.clone(), s.replicas.clone(), s.stats)
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7).0, run(8).0);
}

#[test]
fn chaos_with_upstream_options_keeps_safety() {
    // With the upstream behaviours on the minimum-size guarantee is deliberately weaker (fast quorum), so the
    // simulator skips that one check and keeps the rest: generation monotone, one member list per generation,
    // commit only through the gate.
    for seed in 0..1000u64 {
        let n = 2 + (seed % 5) as usize;
        let mut sim = Sim::with_options(n, 2.min(n), seed, Options::upstream(5));
        sim.run(400).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        sim.settle(2)
            .unwrap_or_else(|e| panic!("seed {seed} settle: {e}"));
    }
}

#[test]
fn heal_hand_scenario() {
    // A and B at step 5, C fresh: C heals from a step-5 replica; C cannot be ready before it has healed.
    let mut a = Replica::new(0);
    let mut b = Replica::new(1);
    let mut c = Replica::new(2);
    for _ in 0..5 {
        a.local_commit();
        b.local_commit();
    }
    let steps = [(0, 5), (1, 5), (2, 0)];
    let members = [0, 1, 2];
    for r in [&mut a, &mut b, &mut c] {
        assert!(r.on_quorum(1, &members, &steps));
    }
    assert_eq!(a.state, ReplicaState::Healthy);
    assert_eq!(c.state, ReplicaState::Healing { src: 0, target: 5 });
    assert!(!c.is_ready_candidate(1));
    // the wrong source and a failed source are refused and change nothing
    assert!(c.heal_from(&b).is_err());
    let mut dead = a.clone();
    dead.crash();
    assert!(c.heal_from(&dead).is_err());
    assert_eq!(c.step, 0);
    c.heal_from(&a).unwrap();
    assert_eq!((c.step, c.weights), (5, weights_at(5)));
    assert!(c.is_ready_candidate(1));
}

#[test]
fn should_commit_matches_the_manager_vote_rule() {
    assert_eq!(should_commit(2, &[(0, true)]), None);
    assert_eq!(should_commit(2, &[(0, true), (1, true)]), Some(true));
    assert_eq!(should_commit(2, &[(0, true), (1, false)]), Some(false));
    assert_eq!(
        should_commit(2, &[(0, true), (0, true)]),
        None,
        "one rank twice is not two ranks"
    );
    assert_eq!(
        should_commit(2, &[(0, false), (0, true), (1, true)]),
        Some(true),
        "later vote replaces"
    );
    assert_eq!(should_commit(0, &[]), Some(true));
}

# quorum

A Rust implementation of a torchft-style training-group quorum, written to match the Lean model in
`../proof/Quorum.lean`. Std only (no dependencies, no std collections, no async, no I/O, no clock).

## What is implemented

* `Quorum` and `Event` (join, leave, ready, commit, form) with `apply` / `step` / `run`, the same state fields as the
  Lean `St` (generation, members, pending, joiners, ready, committed, formed), the same list order (prepend) and the
  same rule that `leave` does not remove a replica from `members`.
* `form_quorum` (minimum size, duplicates removed), `heal_source` (a max-step pair, ties keep the earlier one),
  `Quorum::can_commit` (non-empty quorum, every member ready) and `should_commit` (the manager's vote rule: decided
  once every rank has voted, true iff no vote is false).
* `Options`, off by default, for the three places where the Lean header says the model differs from upstream
  `quorum_compute` in torchft `src/lighthouse.rs`: `fast_quorum` (form at once, skipping the minimum-size check, when
  every previous member is still a healthy participant), `join_timeout_ms` (wait for healthy stragglers) and
  `half_healthy_check` (refuse when participants are not more than half of the healthy replicas). With any option on,
  participants are also limited to the healthy set (`set_healthy`), and the caller supplies the clock (`set_now`).
* `replica::Replica`: healthy, healing, failed. A crash loses all state; a replica behind the quorum's maximum step
  becomes healing from `heal_source`; healing copies step and weights (a `u64` that is a function of the step, so a
  wrong source is detectable) and fails, staying healing, if the source is gone (abort and retry with the next
  quorum, the PCCL idea).
* `sim::Sim`: N replicas, one lighthouse `Quorum`, a seeded splitmix64 RNG choosing among crash, restart, join,
  failure detection (leave), form, heal, ready, vote-gated commit and blind commit. `Sim::check` runs after every
  action; `Sim::settle` is a quiet phase (no crashes) that restarts, rejoins, forms, heals and commits.

## Tests (`cargo test --release`)

Exhaustive, in `tests/lean_theorems.rs`, one test per Lean theorem, over bounded spaces. Event sequences are all
sequences of length 1 to 6 over ids {1,2,3} (11 events), for `min_replicas` 0, 1, 2, 3 (7,794,864 transitions);
list tests use all lists up to length 7 over 3 ids:
`form_none_below` (`form_none_below`), `form_size_and_members_mem` (`form_size`, `form_members_mem`),
`gen_monotone_along_every_run` (`gen_step_mono`, `gen_run_mono`), `same_gen_same_members_in_every_run`
(`formedInv` and `same_gen_same_members`), `commit_needs_ready` and `can_commit_spec` (`commit_needs_ready`,
`canCommit_spec`), `leave_form_members` (`leave_form_members` and `joinInv_run`, depth 5, every reachable state and
every `r`), `heal_source_is_a_max_step_member_and_exists_iff_nonempty` (`healSource_mem_max`,
`healSource_some_of_ne_nil`, all 271,453 lists of up to 5 pairs, ids 0..2, steps 0..3).

Sampled, in `tests/simulation.rs`: 3000 seeds x 400 random actions with 2 to 6 replicas (no split-brain views,
generation monotone, commit outcome equals the gate computed from the pre-state), 3000 seeds of chaos then
`settle` (every recovering replica heals from the max-step source and commits resume, 3 commits per seed, steps and
weights equal afterwards), determinism per seed, and 1000 seeds with the upstream options on. The coverage
thresholds asserted in the test show that the runs do exercise forms, rejected forms, heals, failed heals, crashes,
commits and refused commits.

Options, in `tests/upstream_options.rs`: each of the three divergences with the option off and on, including
boundaries (exactly half of the healthy replicas, exactly the timeout), plus an exhaustive depth-5 check that with
the timeout and the half check on (fast quorum off) the minimum size, generation monotonicity and one member list per
generation still hold. Fast quorum is shown to break `form_none_below`, as the Lean header says.

## Not covered

* No network transport, no heartbeats as messages, no manager RPC, no training loop, no checkpoint bytes; this crate
  is not wired to webtrainer-harness or to anything else.
* The simulator has one lighthouse. "No split-brain" means replica views agree with the lighthouse record and with
  each other; two lighthouses, partitions and message loss are not modelled. Same-generation determinism is the
  sequential-run statement of the Lean file.
* Liveness holds only in the simulator's quiet phase (`settle`), where the driver restarts, rejoins and forms by
  hand. There is no argument that a quorum eventually forms in general.
* A crash loses all state (no checkpoint); the weights are a stand-in. Exhaustive bounds are small (3 ids, depth 6);
  nothing is claimed beyond them.
* The upstream behaviours are a reading of `lighthouse.rs`, not tested against a running torchft. The heartbeat
  timeout is replaced by an explicit healthy set.

## Relation to the Lean model

The Rust definitions are a hand port of the Lean definitions, and the exhaustive tests check the statements of the
Lean theorems on the port within the bounds above. This is testing, not a refinement proof: nothing links the Rust
code to the Lean file mechanically, and a change to either one is not caught unless a test fails.

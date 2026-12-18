# T3 - Cost-planned batching from measured kernel durations

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before the row is taken as
measured.
**Item:** Orca item 615 (GCPU take-in, row T3).

**Target:** apeiron's per-dispatch timestamp profiler (`apeiron src/gpu/decode.rs`) plus the
chunked-prefill policy (`serving/peregrine/src/serve/model/hybrid.rs:322`,
`serving/peregrine/src/serve/engine.rs:13`); the planner is pure Rust.

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) times its
graphs once at boot, refines from replays, and solves a small dynamic program that minimises
summed TTFT (`core/README.md` "Scheduling"). It is a scheduling idea, not a CUDA one.

## What exists now

At omnigenous `e669aaa` and apeiron `7c3362b0`:

- apeiron's decode carries a per-dispatch timestamp profiler: `prof_arm` sizes one query pair per
  dispatch, `rec_step` stamps each dispatch, `prof_take` returns `(dispatch name, GPU µs)` in tape
  order (`apeiron src/gpu/decode.rs`). `GpuDecode::step_profile` reads one step's per-node times
  (`apeiron src/gpu/decode/model.rs`).
- **That instrument measures dispatch-active GPU time only.** Its own contract says a dispatch's
  span is its own GPU time, "the second timestamp is written before the barrier that follows it -
  so no barrier or copy time is attributed to it" (`prof_take`'s doc, `apeiron src/gpu/decode.rs`).
  The excluded part was measured on the 0.5B decode path in apeiron#91: `(wall - GPU sum)/wall` =
  2.9% at batch 1 and 4.4% p50 / 4.9% p95 at batch 8 on the RTX 3060. That is a bound on that path,
  not on a larger model's prefill, and this page does not re-interpret it.
- The chunked hybrid prefill's width is a memory dial, `auto`-sized
  (`chunked_prefill_chunk_for`, `hybrid.rs:322`), and the batched-prefill width is its own policy
  (`prefill_batch`, `engine.rs:13`). Both widths are picked by a rule about memory, not by a
  measured cost of the schedule they produce.
- The device path serializes turns (`DEVICE_TURN`, `server.rs:70`, held at `:378`), so a schedule
  is a sequence of prefill chunks and decode steps, not a parallel set.

## Design

1. **A cost table from the profiler, carrying the term it omits.** At boot (and on replay), run
   the model's shapes once and record, per dispatch class (qkv, rope/flash, o, gu, dn, lm_head,
   norm), two numbers at the prefill chunk widths and at decode: the dispatch-active µs from
   `prof_take`, and the wall µs measured around the same step (submit + queue wait + barrier and
   copy). A row is `(class, width) -> (dispatch_us, wall_us)`, persisted with the run's identity.
   The DP prices with `wall_us`; `dispatch_us` is kept as the attribution. A ranking on the
   dispatch-active term alone is never a result.
2. **A trace-driven planner.** Given a mixed trace (prefill arrivals and an ongoing decode), the
   planner chooses the next operation - a prefill chunk of width w, or one decode step -
   minimising summed TTFT subject to the device being one queue. The state is
   `(pending_prefill_tokens, decode_batch)`: the tokens waiting to be prefilled and the number of
   sequences in the current decode batch, which sets a decode step's cost. `decode_deadline` is a
   CONSTRAINT, not state: the terminal cost is the summed TTFT of the trace's requests plus a
   penalty for any deadline miss, and a schedule that misses it is infeasible rather than merely
   expensive. `plan(state, costs, max_chunk) -> Op` takes the feasible width bound
   `max_chunk = C(auto)` - the memory-sized bound the dial applies today
   (`chunked_prefill_chunk_for`) - as a HARD constraint: every returned prefill width is
   `1..=max_chunk`, and an infeasible op is never returned. The planner is a pure function with
   no device handle, so it is unit-tested exhaustively on small traces.
3. **The policy seam.** `Engine` owns the width dials (`engine.rs:13`); the per-request
   prefill-vs-decode choice is the serving loop's (`server.rs:481-496`, under `DEVICE_TURN` at
   `:70`/`:378`). `plan` is called from that serving-loop decision point, and the chunk width
   becomes its output within the feasibility clamp, with `Engine`'s dials kept as overrides for
   the equivalence test.
4. **Refinement.** After each replay the measured µs update the table (exponential smoothing) and
   the next plan is solved. Bounded: one table update per step.

## Test plan

- **Planner unit:** for a hand-written trace with a known optimum (two prefills and a decode), the
  DP returns the optimal summed TTFT by brute-force enumeration over all schedules; a property
  test over 1000 random small traces. A schedule that misses the decode deadline is rejected as
  infeasible, not ranked by cost.
- **Feasibility clamp:** a trace whose unconstrained optimum is wider than `max_chunk` returns
  `max_chunk`, and a property test over random memory bounds never returns a width outside
  `1..=max_chunk`.
- **Cost table:** a recorded table from one boot is stable within 5% over three boots on the same
  device - 5% is a PROPOSAL with no source, to be fixed before the run - and a table entry for an
  unknown shape is a refusal, not a default.
- **Equivalence (planner ON vs OFF):** on a fixed greedy prompt, the planner is ENABLED with real
  inputs and the trace must make it choose a width different from the current dial (the test
  asserts the widths differ, or the check is vacuous and is reported as such); the token output
  must then be identical to the planner-off run, and any token difference fails the row. It proves
  numerics-equivalence at the chosen widths on that prompt; it does not prove it at every width -
  the fixture is bit-identical at every width today, which is why it must be run, not assumed
  (PR-95's `PREFILL_MATCH_DECODE` pin read 10-13 of 16).
- **Measurement (RTX 3060, under the shared-device lease):** a mixed trace (prefill arrivals
  during decode) at 1/4/16 concurrent requests; TTFT p50/p95 and decode tok/s p50/p95 for planner
  on vs off, 5 rounds x 200 steps.

## Measurement gate

TTFT under a mixed prefill/decode trace improves with no tok/s loss, as a number written before
the run: TTFT p50 at 16 sessions at least 10% below the planner-off control's p50 on the same
trace (5 rounds), and decode tok/s p50 not below the control's minimum round median. 10% is this
row's own PROPOSED threshold; PR-615-1's pre-registered 5% line is a submission-overhead
experiment and does not apply to a serving row. Both numbers, with the p50/p95 table and the raw
JSON, or the row is inconclusive.

## Not covered

rustc and LLVM code generation, the Vulkan driver and the GPU, the `unsafe` container. The cost
table's barrier/copy exclusion is named above and bounded only by the 0.5B decode number, not
measured for the prefill path. The plan is only as good as the cost table; a shape outside the
table is refused rather than guessed.

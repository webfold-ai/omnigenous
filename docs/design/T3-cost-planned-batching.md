# T3 - Cost-planned batching from measured kernel durations

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before any review.
**Item:** Orca item 615 (GCPU take-in, row T3).

**Target:** apeiron's per-dispatch timestamp profiler (`apeiron src/gpu/decode.rs`) plus the
chunked-prefill policy (`serving/peregrine/src/serve/model/hybrid.rs:322`,
`serving/peregrine/src/serve/engine.rs:13`); the planner is pure Rust.

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) times its
graphs once at boot, refines from replays, and solves a small dynamic program that minimises
summed TTFT (`core/README.md` "Scheduling"). It is a scheduling idea, not a CUDA one.

## What exists now

At omnigenous `e669aaa` and apeiron `main`:

- apeiron's decode carries a per-dispatch timestamp profiler: `prof_arm` sizes one query pair per
  dispatch, `rec_step` stamps each dispatch, `prof_take` returns `(dispatch name, GPU µs)` in tape
  order (`apeiron src/gpu/decode.rs`). `GpuDecode::step_profile` reads one step's per-node times
  (`apeiron src/gpu/decode/model.rs`).
- The chunked hybrid prefill's width is a memory dial, `auto`-sized
  (`chunked_prefill_chunk_for`, `hybrid.rs:322`), and the batched-prefill width is its own policy
  (`prefill_batch`, `engine.rs:13`). Both widths are picked by a rule about memory, not by a
  measured cost of the schedule they produce.
- The device path serializes turns (`DEVICE_TURN`), so a schedule is a sequence of prefill chunks
  and decode steps, not a parallel set.

## Design

1. **A cost table from the profiler.** At boot (and on replay), run the model's shapes once and
   record, per dispatch class (qkv, rope/flash, o, gu, dn, lm_head, norm), its GPU µs at the
   prefill chunk widths and at decode. The table is `(class, width) -> µs`, persisted with the
   run's identity.
2. **A trace-driven planner.** Given a mixed trace (prefill arrivals and an ongoing decode), the
   planner chooses the next operation - a prefill chunk of width w, or one decode step -
   minimising summed TTFT subject to the device being one queue. This is a small DP over
   `(pending_prefill_tokens, decode_deadline)`; the state is bounded and the cost is the table.
   The planner is a pure function `plan(state, costs) -> Op` with no device handle, so it is
   unit-tested exhaustively on small traces.
3. **The policy seam.** The planner replaces the width policy at one place: the prefill/decode
   choice in `Engine`. The chunk width becomes an output of `plan`, not an env dial, with the
   dials kept as overrides for the equivalence test.
4. **Refinement.** After each replay the measured µs update the table (exponential smoothing) and
   the next plan is solved. Bounded: one table update per step.

## Test plan

- **Planner unit:** for a hand-written trace with a known optimum (two prefills and a decode), the
  DP returns the optimal summed TTFT by brute-force enumeration over all schedules; a property
  test over 1000 random small traces.
- **Cost table:** a recorded table from one boot is stable within 5% over three boots on the same
  device; a table entry for an unknown shape is a refusal, not a default.
- **Equivalence:** with the planner disabled (the dials override to the current widths), the token
  output is identical.
- **Measurement (RTX 3060, under the shared-device lease):** a mixed trace (prefill arrivals
  during decode) at 1/4/16 concurrent requests; TTFT p50/p95 and decode tok/s p50/p95 for planner
  on vs off, 5 rounds x 200 steps.

## Measurement gate

TTFT under a mixed prefill/decode trace improves with no tok/s loss. Both numbers, with the
p50/p95 table and the raw JSON, or the row is inconclusive.

## Not covered

rustc and LLVM code generation, the Vulkan driver and the GPU, the `unsafe` container. The plan is
only as good as the cost table; a shape outside the table is refused rather than guessed.

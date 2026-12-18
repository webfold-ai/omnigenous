# T2 - Serve the rows agents feel: TTFT at concurrency and placement accounting

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before any review.
**Item:** Orca item 615 (GCPU take-in, row T2).

**Target:** `serving/peregrine` and `bench/` reporting, and any gateway metrics.

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) reports the
rows an agent actually feels - time to first token under concurrency - and accounts each call's
placement (`gpu/jail/net/denied`) (`agentd.cu:554`).

## What exists now

At omnigenous `e669aaa`:

- The server serializes device turns (`DEVICE_TURN`, `serving/peregrine/src/serve/server.rs:70`)
  and carries sessions (`Sessions`, `MAX_SESSIONS` at `server.rs:57-58`), so concurrency on the
  device path is a queue whose latency is exactly what a TTFT row has to show.
- apeiron's decode carries a per-dispatch timestamp profiler
  (`apeiron src/gpu/decode.rs`, `prof_arm` / `rec_step` / `prof_take`), and the runtime records the
  device and pipeline per dispatch (`apeiron src/gpu/runtime.rs`).
- apeiron's `examples/engine_profile.rs` measures `pp`/`tg` wall, process CPU and per-phase
  attribution for the single-stream engine - not the server.

## Design

1. **One report schema.** A JSON row per run: `concurrency`, `requests`, `ttft_us` samples,
   `decode_tok_s` samples, `placement` counters `{gpu, jail, net, denied}`, and the run identity
   (commit, weights sha256, device, clocks). One schema for the engine bench, the server bench and
   the gateway metrics, so a table from any of them is comparable.
2. **TTFT at concurrency.** The bench opens C concurrent chat requests (C in 1, 4, 16), each with a
   64-token prompt, and records the first streamed token's arrival per request. Report p50/p95,
   never only the mean. Decode tok/s is recorded on the same run so a TTFT win cannot hide a
   throughput loss.
3. **Placement accounting.** Each served call increments exactly one placement counter where the
   decision is made (device turn granted, jail admitted, network egress, denied). The counters are
   a struct passed to the session, not global side channels, so a test can assert them.
4. **The table.** `bench/` gets one Markdown table per run:
   `| concurrency | TTFT p50/p95 | tok/s p50/p95 | gpu | jail | net | denied |`, JSON beside it.

## Test plan

- **Unit:** the placement counter vector of a fixture request sequence equals the expected one; a
  denied request contributes to `denied` and to no other counter.
- **Schema:** the JSON of an engine run and a server run both deserialize into the same row type.
- **Server (device):** C = 1, 4, 16 requests on the RTX 3060; every request's TTFT is recorded and
  the count equals C; each request's output equals its serial run.
- **Regression:** the existing tok/s table is unchanged when the new columns are empty.

## Measurement gate

A run on the RTX 3060 that reports TTFT p50/p95 at 1/4/16 concurrency beside tok/s, and a
placement vector that a test can fail. The row is a reporting change, so the check is that the
numbers exist, are reproducible over 5 rounds, and are read from a log line, not estimated.

## Not covered

The gateway's own metrics pipeline (a separate service); the interpretation that a queue wait is
"bad" - on one device context it is the honest price (`DEVICE_TURN`'s doc). No model or kernel
change.

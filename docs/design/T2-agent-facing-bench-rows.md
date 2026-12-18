# T2 - Serve the rows agents feel: TTFT at concurrency and placement accounting

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before the row is taken as
measured.
**Item:** Orca item 615 (GCPU take-in, row T2).

**Target:** `serving/peregrine` and `bench/` reporting, and any gateway metrics.

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) reports the
rows an agent actually feels - time to first token under concurrency - and accounts each call's
placement (`gpu/jail/net/denied`) (`agentd.cu:554`).

## What exists now

At omnigenous `e669aaa`:

- The server serializes device turns (`DEVICE_TURN`, `serving/peregrine/src/serve/server.rs:70`,
  held across a whole request at `:378`) and carries sessions (`Sessions`, `MAX_SESSIONS = 4` at
  `server.rs:57-58`, LRU-capped at `:676-683`). A walking chat request resolves its session by
  conversation identity - `conv-<hash of the first 64 prompt tokens>` (`server.rs:435-437`) - and
  picks a carried one up from the shared table (`server.rs:438-468`), so on the device path a
  later request can inherit an earlier one's KV. Concurrency here is a queue, but a TTFT sample
  can be a PREFIX CARRY rather than that queue's wait. Longest-common-prefix selection is opt-in
  behind `SERVEFOLD_LCP_SESSIONS`, and the prefix path is validation-after-selection, not the
  selection rule (the PR #98 ruling).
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
2. **TTFT at concurrency, carry-controlled.** The bench opens C concurrent chat requests (C in
   1, 4, 16), each with a 64-token prompt and a UNIQUE named `session` (the deterministic path the
   server recommends), or distinct prompts past the shared template preamble; identical 64-token
   prompts are not allowed because they collide exactly on the conversation key, and every chat
   request shares the template preamble, so the first 64 tokens can coincide across different
   prompts too. Because a walking request can inherit a carried session, this arm is a queue-wait
   row only if every request is a REBUILD: the server's carry/rebuild line is recorded per
   request and the row asserts rebuild. A request that carried is reported in a separately
   labelled carry arm, never in the queue-wait numbers. Report p50/p95, never only the mean;
   decode tok/s on the same run so a TTFT win cannot hide a throughput loss.
3. **Placement accounting.** The counter unit is one DEVICE TURN - one request's hold of
   `DEVICE_TURN` (`server.rs:70`, `:378`) - not one kernel dispatch: a request that holds the
   turn across N calls makes ONE `gpu` increment, while `jail`/`net`/`denied` count per
   admission decision. The expected vector for a one-turn request is
   `{gpu: 1, jail: j, net: n, denied: 0}` (`j`, `n` from the fixture's admissions); a denied
   request is `{gpu: 0, jail: 0, net: 0, denied: 1}`. The counters are a struct passed to the
   session, not global side channels, so a test can assert them.
4. **The table.** `bench/` gets one Markdown table per run:
   `| concurrency | TTFT p50/p95 | tok/s p50/p95 | gpu | jail | net | denied |`, JSON beside it.

## Test plan

- **Unit:** the placement counter vector of a fixture request sequence equals the expected one; a
  denied request contributes to `denied` and to no other counter.
- **Schema:** the JSON of an engine run and a server run both deserialize into the same row type.
- **Server (device):** C = 1, 4, 16 requests on the RTX 3060, each with a unique named `session`;
  every request's TTFT is recorded and the count equals C; each request's output equals its
  serial run; the recorded carry/rebuild line says rebuild for every request. C = 16 is four
  times `MAX_SESSIONS = 4`: for one-turn requests the LRU does not change TTFT, and the
  named-session rule keeps a later multi-turn arm from folding a re-prefill into TTFT.
- **Regression:** the existing tok/s table is unchanged when the new columns are empty.

## Measurement gate

A run on the RTX 3060 that reports TTFT p50/p95 at 1/4/16 concurrency beside tok/s, every request
asserted a rebuild (no carried-session sample in the queue-wait row), and a placement vector that
a test can fail. The row is a reporting change, so the check is that the numbers exist, are
reproducible over 5 rounds, and are read from a log line, not estimated.

## Not covered

The gateway's own metrics pipeline (a separate service); the interpretation that a queue wait is
"bad" - on one device context it is the honest price (`DEVICE_TURN`'s doc). No model or kernel
change.

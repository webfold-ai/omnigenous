# T1 - Agent park/resume lifecycle

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before any review.
**Item:** Orca item 615 (GCPU take-in, row T1).

**Target:** `serving/peregrine` (`serve::Session`, `serve::server`), over apeiron `KvState` +
`PrefixCache`.

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) keeps an
agent's KV resident while the agent is parked, and resumes it by prefilling only the tool result
(`core/csrc/abi.h:17-20`, `:34-35`; `core/README.md` "Agents, prefix cache, preemption"). Nothing
in this page is GCPU code.

## What exists now

At omnigenous `e669aaa`:

- `apeiron::engine::KvState` is a position-major KV plane that can be owned or mapped over one
  writable cache file (`apeiron src/engine/attn.rs:1118` / `:1227`, `KvState::with_file`).
- `apeiron::engine::prefix::PrefixCache::longest_prefix` matches the longest cached prefix of a
  token sequence and returns the retained state (`apeiron src/engine/prefix/mod.rs:310`).
- The server keeps at most four carried chat sessions in an LRU
  (`serving/peregrine/src/serve/server.rs:57-58`, `MAX_SESSIONS = 4`; eviction at `:681`) and
  selects one by CONVERSATION IDENTITY, not by prefix: a named `session` wins, else
  `conv-<hash of the first 64 prompt tokens>` for a walking chat (`server.rs:439-447`).
  Longest-common-prefix selection is opt-in behind `SERVEFOLD_LCP_SESSIONS` (`server.rs:442`), and
  it was measured HARMFUL as a default on 2026-08-17 (Qwen3.8-27B through the server: the second
  and third requests of an identical prompt returned `''`, while the same requests answered
  correctly with reuse off).
- `Session::is_prefix_of`, `Session::lcp` and `Session::rewind_floor` are the reuse VALIDATION and
  rewind primitives (`serving/peregrine/src/serve/session.rs:407`, `:415`, `:429`), applied after
  selection (`generate.rs:56`), not the selection rule.
- Device turns are serialized by `DEVICE_TURN` (`server.rs:70`, `Engine::device_serialized`): one
  shared device context, so two turns cannot interleave. That is a queue, not corruption.

The gap is the lifecycle: a session is either carried in the LRU or dropped. There is no parked
state that retains KV without being eligible to run, no priority, and no preemption decision.

## Design

1. **Three states on `Session`** (`serve::Session`, `session.rs`):
   `Active` (holds `DEVICE_TURN` or is queued for it), `Parked` (KV retained, not queued),
   `Evicted` (KV released; the cold tier may hold it on disk through `KvState::with_file`).
   The state lives beside the session, not in the HTTP layer.
2. **Park on turn end.** When a chat turn finishes and the agent will wait for a tool result, the
   session goes `Parked` with `(last_use_tick, priority)` instead of competing for the LRU slot.
   A parked session never holds `DEVICE_TURN`.
3. **Resume by delta, identity first.** On the next request, match parked sessions by SESSION
   IDENTITY first - the same `session` name, else the conversation key the server selects by today
   (`server.rs:439-447`). Only once identity is established does the prefix path run: `is_prefix_of`
   validates the folded stream (`generate.rs:56`), `lcp` locates a BPE-boundary divergence,
   `rewind_floor` decides how far back is exact, and only `prompt[lcp..]` is prefilled.
   `PrefixCache` is the second-level match for a parked session whose folded stream diverged at a
   BPE junction. The `SERVEFOLD_LCP_SESSIONS` prefix-only path stays opt-in and is named as measured
   harmful as a default - it is never the selection rule.
4. **Preempt.** A request that cannot get KV memory evicts the lowest-priority parked session
   first: spill to the cold KV file when the session is resumable, drop otherwise. The policy is a
   small pure function `park_decision(parked, free_bytes, new_need) -> Action`, unit-tested
   without a device.
5. **Accounting.** Each transition records `parked_at`, `resumed_at`, `prefilled_tokens`,
   `evicted_bytes`; the bench reads them (row T2).

The apeiron side needs no new kernel: `KvState` already expresses file-backed planes and the
prefix cache already returns a retained state. Rewind exactness is `Session::rewind_floor`'s
existing argument.

## Test plan

- **Unit (CPU, no device):** park/resume preserves the folded stream; a resume prefills exactly
  `len - lcp` tokens (counted, not timed); the preemption policy picks the lowest priority and
  never an `Active` session; 16 parked requests against a KV budget read from the device's free
  memory that holds 4 states yield 12 evictions in priority order.
- **Equivalence (device):** a parked-and-resumed session's next token equals a cold session's,
  token for token, over 32 steps.
- **Concurrency:** 16 concurrent chat requests with a tool-result turn; every response is
  token-identical to its serial run; no panic in the LRU.
- **Measurement (RTX 3060, under the shared-device lease):** TTFT p50/p95 at 1, 4 and 16 sessions,
  5 rounds x 200 steps, parked sessions resuming from a 64-token prompt + 32-token tool result;
  decode tok/s recorded on the same runs.

## Measurement gate

TTFT at 1/4/16 sessions on the RTX 3060 improves, decode tok/s within noise. The page is accepted
only with the p50/p95 table and the raw JSON; a change inside the spread seen on unchanged code is
not an improvement.

## Not covered

rustc and LLVM code generation, the Vulkan driver and the GPU, and the `unsafe` container. The
cold-tier spill path is only exercised when the `cold-tier` feature is built.

# T5 - Lane/ring client ABI: a ring pair per client, lap tags, per-lane backpressure

**Status: DRAFT design page. GATES NOT RUN** - the maintainer's build seat runs the gates before
the row is taken as measured.
**Item:** Orca item 615 (GCPU take-in, row T5).

**Target:** the `transport` crate (`webfold-ai/transport`, pinned by omnigenous at
`52d413a66305ca17d81061c67e8acb85e87df059`) plus the server (`serving/peregrine`).

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) gives each
client a ring PAIR - a request ring the client alone writes and a token ring only the server writes
(`core/csrc/abi.h:7-14`; `core/README.md:102`) - validates entries by a lap tag plus a checksum,
serves the rings round-robin, and applies per-lane backpressure.

## What exists now

- `transport` is our transport-neutral crate: at the pinned rev `52d413a6` it provides a TCP
  transport (`native.rs`) and a UDP/QUIC one (`quic.rs`), and the seam a ring contract needs is the
  `Transport` trait (`transport/src/lib.rs:194`).
- The server accepts one connection per thread (`serving/peregrine/src/serve/server.rs:98`) and
  serializes device turns (`DEVICE_TURN`, `server.rs:70`, held from before prefill through the
  response write at `:378-380`; the module doc says CPU sessions are concurrent and device turns
  are queued, `:1-9`). There is no per-client lane, so a slow client occupies its own thread; the
  serialization that remains is the device turn, not the accept queue.

## Design

1. **Ring pair per client (host memory).** Each client owns TWO single-producer/single-consumer
   rings with fixed roles: a REQUEST ring (the client is the only producer, the server the only
   consumer) and a TOKEN ring (the server the only producer, the client the only consumer). Each
   ring has `head`, `tail` (monotonic u64; only the consumer writes `head`, only the producer
   writes `tail`) and a fixed slot array of
   `{lap_tag: u64, len: u32, checksum: u32, payload: [u8; SLOT]}`. `lap_tag` is the slot's
   sequence number, u64 like GCPU's record sequence (`abi.h:118`, `:135`), so it cannot alias
   within a process lifetime.
   Validity is per side, never the other side's index: a CONSUMER may pop position `h` iff
   `lap_tag == h + 1` and the checksum matches; a PRODUCER may fill position `t` iff
   `lap_tag == t` (the consumer's previous-lap release). A torn or half-written slot fails the tag
   test, not the checksum, and is a retry.
   Ordering: the producer writes payload and checksum, then RELEASE-stores `lap_tag = t + 1`; the
   consumer ACQUIRE-loads `lap_tag` before reading the payload, and RELEASE-stores
   `lap_tag = h + N` only after it is done with the bytes, then advances `head`. `head`/`tail` are
   release mirrors for backpressure and are never the validity source.
2. **The ABI.** In `transport`, a one-directional `Ring` trait:
   `try_push(&self, bytes: &[u8]) -> Result<(), Full>`,
   `try_pop(&self) -> Option<Record<'_>>`, `release(&self, r: Record<'_>)`,
   `poll_ready(&self) -> bool`, `close(&self)`. `Record` is a two-phase borrow: `head` advances
   only in `release`, so the consumer cannot move past bytes it is still reading (an
   implementation may copy out instead). A `Lane` is the pair `{ request: Ring, token: Ring }`,
   one per client. One implementation over a byte buffer (tests), one over the `Transport` seam.
   Each ring is SPSC and lock-free under the discipline above.
3. **Round-robin, turn release and backpressure.** The server owns `Vec<Lane>` and serves each
   ready request ring one slot per round; a full request ring is skipped, not waited on. The
   device turn is the scarce resource: the server takes `DEVICE_TURN` only for a lane already
   selected, hands the response tokens to that lane's token ring, releases the turn BEFORE
   draining the lane, and skips a lane whose token ring is full BEFORE taking the turn. That
   delivers host/transport-side fairness; the device still runs one turn at a time.
4. **Checksum, per direction.** CRC32C over the payload (a tiny in-tree table; no new dependency),
   validated on pop after the acquire load. A bad TOKEN record is dropped and counted (the next
   token supersedes it); a bad REQUEST record CLOSES the lane, because a dropped request is a lost
   submit the client cannot see. Neither ever feeds the decoder.

## Test plan

- **Ring unit:** wraparound at 2^k slots; a torn write is retried, not read (the tag test); a
  corrupted checksum is dropped and counted; the u64 lap tag is exercised past a wraparound;
  SPSC stress against a locked `VecDeque` model for 10^6 items.
- **Lane ABI:** the byte-buffer and `Transport` implementations pass one conformance suite; a
  two-phase pop cannot advance `head` before `release`.
- **Slow-lane test (the gate):** three clients, one deliberately slow consumer (sleeps every N
  pops) that never drains its token ring. The other two clients' throughput over 5 rounds must be
  at least 90% of the no-slow-client run's p50 and p95 (a PROPOSED threshold, fixed before the
  implementation runs), while the slow lane's token ring reports `Full` and the device turn is
  never taken for it.
- **Server integration:** the OpenAI-compatible surface over lanes produces token-identical
  responses.

## Measurement gate

A slow-lane test where the other lanes keep their throughput: per-lane items/s p50/p95 for the
slow and fast lanes, 5 rounds, raw JSON, judged against the pre-fixed 90% line. It is a
host/transport fairness gate; the device queue's serialization is not what it measures.

## Not covered

RDMA (GCPU's rings are shared HOST memory, `abi.h:7`, and GPUDirect is not used,
`core/README.md:115`; ours are host rings over our transports too), the Vulkan driver and GPU,
the `unsafe` container of the ring, and device-side fairness while `DEVICE_TURN` serializes turns.

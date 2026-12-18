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
   `{lap_tag: u64, len: u32, checksum: u32, payload: [u8; SLOT]}`; the slot for a position is
   `index = position % N_SLOTS` (N_SLOTS a power of two, so a mask). `lap_tag` is the slot's
   sequence number, u64 like GCPU's record sequence (`abi.h:118`, `:135`), so it cannot alias
   within a process lifetime.
   Validity is per side, never the other side's index: a CONSUMER may pop position `h` iff
   `lap_tag == h + 1` and the checksum matches; a PRODUCER may fill position `t` iff
   `lap_tag == t` (the consumer's previous-lap release). A torn or half-written slot fails the tag
   test, not the checksum, and is a retry.
   Ordering, per ring - the same table on both rings with the roles swapped (`REQUEST`:
   client producer, server consumer; `TOKEN`: server producer, client consumer):
   | operation | side | access | order | why |
   |---|---|---|---|---|
   | push: read `head` mirror | producer | load | ACQUIRE | full check; a stale value only refuses a free slot (conservative), and ACQUIRE keeps a later backpressure read from being a trap |
   | push: read `slot.lap_tag` | producer | load | ACQUIRE | pairs with the consumer's RELEASE `h + N`: the consumer's reads of the payload happen-before the overwrite |
   | push: write payload, `len`, `checksum` | producer | plain | - | covered by the tag release; as atomics they would be RELAXED for the same reason |
   | push: store `slot.lap_tag = t + 1` | producer | store | RELEASE | publishes the payload to the consumer |
   | push: store `tail = t + 1` | producer | store | RELEASE | mirror for the empty check |
   | pop: read `tail` mirror | consumer | load | ACQUIRE | empty check; stale = conservative, never admits a slot |
   | pop: read `slot.lap_tag` | consumer | load | ACQUIRE | pairs with the producer's RELEASE `t + 1`: the payload happens-before the read |
   | pop: read payload, `len`, `checksum` | consumer | plain | - | ordered by the tag acquire |
   | pop: store `slot.lap_tag = h + N` | consumer | store | RELEASE | returns the slot; pairs with the producer's next ACQUIRE |
   | pop: store `head = h + 1` | consumer | store | RELEASE | mirror |
   Nothing on a validity path is RELAXED. The mirrors COULD be RELAXED for the full/empty test
   alone (a stale mirror can only be conservative) but are ACQUIRE here so a later backpressure
   decision that reads them is not a trap. A stale mirror cannot admit a slot whose data is not
   visible: admission is the slot-tag test alone, and that test is an ACQUIRE paired with the
   peer's RELEASE; the mirror only decides whether to look.
2. **The ABI.** In `transport`, a one-directional `Ring` trait:
   `try_push(&self, bytes: &[u8]) -> Result<(), Full>`,
   `try_pop(&self) -> Option<Record<'_>>`, `release(&self, r: Record<'_>)`,
   `poll_ready(&self) -> bool`, `close(&self)`. `Record` is a two-phase borrow: `head` advances
   only in `release`, so the consumer cannot move past bytes it is still reading (an
   implementation may copy out instead). A second `try_pop` before `release` must not return the
   same slot: the ring carries one `in_use: AtomicBool` (compare-exchange ACQUIRE on pop, RELEASE
   store in `release`), so a double pop returns `None`, and the conformance suite tests it. A
   `Lane` is the pair `{ request: Ring, token: Ring }`, one per client. One implementation over a
   byte buffer (tests), one over the `Transport` seam. Each ring is SPSC and lock-free under the
   discipline above.
3. **Round-robin, threading, turn release and backpressure.** The accept-spawn model stays for
   connection I/O (`server.rs:98`): each connection thread is the ONLY producer of its request
   ring and the ONLY consumer of its token ring. ONE serving thread owns the device; it is the
   only consumer of every request ring and the only producer of every token ring, which is what
   keeps each ring SPSC. It serves each ready request ring one slot per round; a full request ring
   is skipped, not waited on. The device turn is taken only for a lane already selected, the
   response tokens are handed to that lane's token ring, and the turn is released BEFORE draining
   the lane; a lane whose token ring is full is skipped before the turn. If a token ring fills
   MID-generation, the turn is released and the request is parked (re-queued at the head of the
   round-robin, resuming when the ring drains below half) rather than holding the turn through the
   client's drain; the token ring is sized for one response's tokens as a memory dial. Per lane the
   server counts `turn_acquired`, `turn_released`, `ring_full_events`, `slots_written` and
   `slots_dropped`, exported in the run JSON, so the gate can assert that the slow lane's
   `turn_acquired` does not increase while its token ring is full. That delivers host/transport
   fairness; the device still runs one turn at a time.
4. **Checksum, per direction.** CRC32C over the payload (a tiny in-tree table; no new dependency),
   validated on pop after the acquire load. A bad TOKEN record is dropped and counted (the next
   token supersedes it); a bad REQUEST record CLOSES the lane, because a dropped request is a lost
   submit the client cannot see. Neither ever feeds the decoder.

## Test plan

- **Ring unit:** wraparound at 2^k slots; a torn write is retried, not read (the tag test); a
  corrupted checksum is dropped and counted; the u64 lap tag is exercised past a wraparound; a
  double pop before release returns `None`; SPSC stress against a locked `VecDeque` model for 10^6
  items.
- **Lane ABI:** the byte-buffer and `Transport` implementations pass one conformance suite; a
  two-phase pop cannot advance `head` before `release`.
- **Slow-lane test (the gate):** three clients, one deliberately slow consumer (sleeps every N
  pops) that never drains its token ring. The other two clients' throughput over 5 rounds must be
  at least 90% of the no-slow-client run's p50 and p95 (a PROPOSED threshold, fixed before the
  implementation runs), while the slow lane's token ring reports `Full`, its `turn_acquired`
  counter does not increase while it is full, and `ring_full_events` does.
- **Server integration:** the OpenAI-compatible surface over lanes produces token-identical
  responses.

## Measurement gate

A slow-lane test where the other lanes keep their throughput: per-lane items/s p50/p95 for the
slow and fast lanes, 5 rounds, raw JSON, judged against the pre-fixed 90% line, with the
per-lane turn counters beside it. It is a host/transport fairness gate; the device queue's
serialization is not what it measures.

## Not covered

RDMA (GCPU's rings are shared HOST memory, `abi.h:7`, and GPUDirect is not used,
`core/README.md:115`; ours are host rings over our transports too), the Vulkan driver and GPU,
the `unsafe` container of the ring, and device-side fairness while `DEVICE_TURN` serializes turns.

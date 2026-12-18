# T5 - Lane/ring client ABI: one ring per client, lap tags, per-lane backpressure

**Status: DRAFT design page. GATES NOT RUN** - the shared build host was at its compile limit
when this page was written; the maintainer's build seat runs the gates before any review.
**Item:** Orca item 615 (GCPU take-in, row T5).

**Target:** the `transport` crate (`webfold-ai/transport`, pinned by omnigenous at
`52d413a66305ca17d81061c67e8acb85e87df059`) plus the server (`serving/peregrine`).

## The idea, attributed

GCPU (Generated Computers, Apache-2.0, studied for ideas only - no code is copied) gives each
client its own ring, validates entries by a lap tag plus a checksum, serves the rings round-robin,
and applies per-lane backpressure (`core/README.md` "Client lanes and RDMA"; `core/csrc/abi.h`).

## What exists now

- `transport` is our transport-neutral crate (TCP, Unix socket, in-memory) with the framing and
  codec seams a ring contract needs.
- The server accepts one connection per thread and serializes device turns (`DEVICE_TURN`,
  `serving/peregrine/src/serve/server.rs:70`). There is no per-client lane, so one slow client is
  one slow connection: the next client waits in the accept queue, and on the device path behind
  the turn queue.

## Design

1. **Ring layout (host memory, one per client).** `head`, `tail` (monotonic u64; only the producer
   writes tail, only the consumer writes head), and a fixed slot array of
   `{lap_tag: u32, len: u32, checksum: u32, payload: [u8; SLOT]}`. A slot is valid iff
   `lap_tag == tail / N_SLOTS + 1` and the checksum matches; a torn slot is a retry, not a panic.
2. **The ABI.** A trait `Lane` in `transport`: `try_push(&self, bytes) -> Result<(), Full>`,
   `try_pop(&self) -> Option<&[u8]>`, `poll_ready(&self) -> bool`, `close(&self)`. One
   implementation over a byte buffer (tests), one over a socket pair. The ring is lock-free for
   one producer and one consumer.
3. **Round-robin with backpressure.** The server owns `Vec<Lane>` and serves each ready lane one
   slot per round. A lane whose ring is full is skipped, not waited on; its backpressure is
   visible as `Full`, never as a stall of the round.
4. **Checksum.** CRC32C over the payload (a tiny in-tree table; no new dependency), validated on
   pop. A bad checksum drops the slot and counts it; it never feeds the decoder.

## Test plan

- **Ring unit:** wraparound at 2^k slots; a torn write (producer mid-copy) is retried, not read; a
  corrupted checksum is dropped and counted; single-producer/single-consumer stress against a
  locked `VecDeque` model for 10^6 items.
- **Lane ABI:** the byte-buffer and socket-pair implementations pass one conformance suite.
- **Slow-lane test (the gate):** three clients, one deliberately slow consumer (sleeps every N
  pops). The other two clients' throughput over 5 rounds is within the spread of the
  no-slow-client run, while the slow lane's ring reports `Full`.
- **Server integration:** the OpenAI-compatible surface over lanes produces token-identical
  responses.

## Measurement gate

A slow-lane test where other lanes keep their throughput. Report per-lane items/s p50/p95 for the
slow and fast lanes, 5 rounds, with the raw JSON.

## Not covered

RDMA (GCPU's rings are device-memory rings; ours are host rings over our transports), the Vulkan
driver and GPU, and the `unsafe` container of the ring.

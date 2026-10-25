# Fork roadmap

Basis: modelfold's habits (exact merge, a count face for state, closed-form where possible) and the proof framework:
state a law, prove it in Lean, test the Rust against the model on generated data, and write down what is not proved.

## Done (tier 1a)

* `pgn-tokens`, `pgn-kv-hashing`: the KV identity contract. Upstream tests pass in the fork.
* `pgn-tokens/proof/KvIdentity.lean`, checked with Lean 4.30.0-rc2, no `sorry`, standard axioms only:
  * `go_append`, `seqHashes_prefix`: hashing is a fold, so extending a request never changes earlier block hashes.
  * `overlap_sound`: with no collision in the chain step, the router's overlap score over sequence hashes equals the
    true number of shared leading blocks. A false overlap needs a collision.
  * `store_comm`, `evict_comm`, `evict_store`, `store_evict`: count-style event application commutes and each remove
    exactly undoes its store. `presence_events_not_commutative`: set-style (presence flag) application does not, which is
    the case where a remove that arrives before its store leaves a ghost block.
* `tests/kv_identity_laws.rs`: the same laws checked against the real xxh3 chain on generated sequences.

Not proved: any bound on collision probability (a birthday argument over xxh3 output, separate from the chain), and that
the router's concurrent structures implement the model.

## What upstream's indexer actually does (read 2026-10-23, commit in UPSTREAM.md)

Read from `lib/kv-router/src/indexer`; nothing was run.

* **Presence semantics.** Each tree node keeps its owners in a hash set of workers (`WorkerSet` over `FxHashSet`, plus an XOR
  fingerprint). Insert and remove are idempotent, and the README says duplicate events produce no notifications.
* **A remove for an unknown block is dropped.** `apply_removed` logs "Block not found during remove; skipping" and moves on.
  A remove that arrives before its store is therefore lost, and the later store marks the block present: the ghost case that
  `presence_events_not_commutative` shows for presence flags.
* **Upstream avoids that by ordering, not by commutativity.** The local indexer requires consecutive event ids per worker
  (`event_id != last_event_id + 1` is treated as a gap) and recovers by dump plus buffered replay. So the model proved here
  is not a bug report: presence semantics are safe under ordered delivery with gap recovery, which upstream implements. What
  the count model buys is removing that requirement.
* **Removal is prefix-closed.** Removing the block at position `p` truncates a worker's coverage to `p` (`new_cutoff = pos`),
  because a prefix cache needs every earlier block. The Lean model is per-hash and does not capture this cutoff. A
  cutoff-based model is the next proof.
* **An open correctness note in upstream's own code.** A `TODO(CORRECTNESS)` in `remove.rs` says a mid-edge removal can leave
  stale descendants that are later reused as store parents or reactivated. Any fork of this path must fix or carry it.

## Done (tier 1b, first pass)

* `pgn-kv-score` (28 tests, no dependencies): the cost function and selection, with `proof/Scoring.lean` (determinism of lowest-key tie-breaking, monotone in overlap and in load, winner and loser stability; no `sorry`, standard axioms).
* `pgn-mocker` (21 tests): deterministic engines and a routing cluster producing per-request TTFT, ITL, finish time and KV hit rate under round robin, least loaded or the `pgn-kv-score` policy.

## Tier 1b: the router and the simulator

| Item | Upstream | Mode | Notes |
|---|---|---|---|
| Indexer event semantics | `lib/kv-router/src/indexer` (21k lines) | read (see above), model the cutoff semantics, then decide | Presence semantics with ordered delivery and gap recovery. Prove the cutoff model; consider counts only if ordered delivery is not available (for example cross-site). |
| Scoring and selection | `lib/kv-router/src/scheduling` (18.5k) | DONE for the cost function and selection: `pgn-kv-score` | Cost function, softmax and argmin selection, tie-breaking, tier-weighted overlap and shared-cache credit. NOT done: filters and taints, the policy queue (DRR, deadlines), plugins, overload rejection. |
| Sequence tracking | `lib/kv-router/src/sequences` (9.8k) | fork after the indexer | |
| Mocker (simulated engines) | `lib/mocker` (34k) over `aisimulate-core` (196k, crates.io) | DONE for the vLLM-style core: `pgn-mocker` | Audited: the mocker is an adapter, the engine is aisimulate-core. Forked the scheduler pass, block pool with LRU prefix cache, polynomial timing; added a routing cluster. NOT done: SGLang and TRT-LLM policies, offload tiers, disaggregation, performance-database timing, speculative decoding, trace replay. Not validated against upstream outputs. |
| Cache-aware radix router | PrimeIntellect-ai/router (Rust, Apache-2.0, 53k lines) | compare with the above | A second, independent implementation of the same idea; the two can be diffed for behaviour. |

Dependencies to remove over time, in this order: the async runtime in the pure paths, then serde in hot types, then the
derive-builder and derive-getters crates. Each removal gets the existing tests as its guard.

## Lessons lifted from the surveys (what each would add)

| Source | Take | Where it lands |
|---|---|---|
| torchft | Quorum rule: heartbeat health, fast path when the previous quorum is intact, more-than-half guard against split brain, join timeout, deterministic heal-source assignment from the max step. Step as a transaction (commit vote, discard on any error). | A dependency-free quorum state machine for the coordinator, proved in the same style: no two disjoint quorums, heal source always at max step. About 600 lines of logic. |
| torchft | Checkpoint transport interface (metadata, send, recv). | Over iroh blobs; for fold state a joiner merges its own ledger instead of copying. |
| hivemind | Group-key bucketing for matchmaking; ban a sender that misses a chunk deadline; bandwidth-proportional partitioning. | Ideas only; do not port the DHT. |
| torchtitan | Typed recipes as code; fake-backend dry run of a layout; safetensors as the interchange format. | Training service's run spec and checkpoint contract. Run torchtitan itself as a Python compute island. |
| PCCL / DiLoCo | Abort a collective and retry with fewer peers; shared-state revision and hash checks for a joiner. | A trusted-cluster mode, if wanted. |
| slime, verl | Weight sync over versioned disk or object storage with deltas (works across vendors); weight-version stamps on every rollout; staleness bounds. | Rollout and trainer pools in the control plane; port the version and staleness protocol. |
| verifiers | Task, Episode and Trace data model; interception proxy that builds traces live. | Rust port of the data model and proxy if RL is built. |
| toploc | Top-k activation commitment checked by a prefill pass. | Inference-time rollout verification only; calibrate per vendor. |
| Prime Intellect platform | REST API with a published OpenAPI spec, per-minute billing, Slurm clusters, one AMD entry (MI355X). | A provider adapter and a Slurm target behind the control plane. |

## Order of work

1. ~~Lean model of the indexer's cutoff semantics~~ done: `pgn-tokens/proof/IndexerCutoff.lean` (receiver state equals the sequential state under any loss, duplication or reordering of genuine events; dump recovery cannot fork; in-order arrival of the missing ids reaches the log end; one-chain cutoff is prefix-closed, removals commute, store and removal at one position do not). Not done: the tree of chains, and a differential test against the Rust indexer.
2. ~~Fork the pure scoring function and the mocker~~ done (`pgn-kv-score` with `proof/Scoring.lean`, `pgn-mocker`; see UPSTREAM.md). Not done: wiring `pgn-mocker` into the cost harness (it exposes `Cluster::run(requests) -> SimReport`), a differential test against upstream outputs, and a Lean model of the credit decay and the decode branch.
3. Quorum state machine with proofs.
4. Provider adapters (ssh, Prime Intellect) behind the control plane.

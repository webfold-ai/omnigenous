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

Not proved: any bound on collision probability (a birthday argument over xxh3 output, separate from the chain), that the
router's concurrent structures implement the model, and the event-order behaviour of the upstream indexer itself, which
has not been read to the point of saying whether it uses presence or counts. The next step below is to read it.

## Tier 1b: the router and the simulator

| Item | Upstream | Mode | Notes |
|---|---|---|---|
| Indexer event semantics | `lib/kv-router/src/indexer` (21k lines) | read first, then decide | Check whether store/remove are presence or counts. If presence, replace with the count model proved here, with event ids for idempotence. |
| Scoring and selection | `lib/kv-router/src/scheduling` (18.5k) | fork the pure cost function | Strip tokio and zmq; keep the cost model. |
| Sequence tracking | `lib/kv-router/src/sequences` (9.8k) | fork after the indexer | |
| Mocker (simulated engines) | `lib/mocker` (34k) | fork | Lets schedulers and cost models be tested with no GPUs. Depends on `aisimulate-core`, published separately: audit it before lifting. |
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

1. Read the upstream indexer; write the Lean model of its real event semantics; fix the gap if it is presence-based.
2. Fork the pure scoring function and the mocker; wire the mocker into the cost harness as a simulated engine.
3. Quorum state machine with proofs.
4. Provider adapters (ssh, Prime Intellect) behind the control plane.

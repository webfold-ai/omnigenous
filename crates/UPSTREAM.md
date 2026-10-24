# Upstream provenance

The crates in this directory are hard forks of code from NVIDIA Dynamo, used under the Apache License 2.0
(`LICENSE.dynamo`, the upstream LICENSE file unchanged).

| Here | Upstream path | Upstream commit |
|---|---|---|
| `pgn-tokens` | `lib/tokens` (crate `dynamo-tokens`) | `c3b7504607b1e138807bbdf71cb47e52c868471e` |
| `pgn-kv-hashing` | `lib/kv-hashing` (crate `dynamo-kv-hashing`) | `c3b7504607b1e138807bbdf71cb47e52c868471e` |

Upstream: https://github.com/ai-dynamo/dynamo , Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
Every copied source file keeps its SPDX header.

## Changes from upstream

1. Crates renamed `dynamo-tokens` to `pgn-tokens` and `dynamo-kv-hashing` to `pgn-kv-hashing`; every reference in sources,
   tests, benches and docs renamed to match (`dynamo_tokens` to `pgn_tokens`, and so on). No logic changed.
2. Each crate's `Cargo.toml` rewritten to stand alone: workspace-inherited fields replaced by their values, workspace
   dependencies replaced by the versions upstream's root manifest pins, and an empty `[workspace]` table added so each
   builds and tests without peregrine-ng's private git dependencies. Dependency set otherwise identical.
3. Added, not from upstream: `pgn-tokens/proof/KvIdentity.lean` (Lean proofs about the hash chain and the router's
   overlap score), `pgn-tokens/proof/IndexerCutoff.lean` (ordered delivery, gap recovery and prefix-closed removal; a model of
   upstream's indexer read from source, not linked to the Rust code), and `pgn-tokens/tests/kv_identity_laws.rs` (differential tests
   tying the identity proofs to the Rust code).
4. Behaviour changes in `pgn-tokens/src/lib.rs`, each found by review of the first fork PR and covered by
   `pgn-tokens/tests/fork_fixes.rs`:
   - `PositionalLineageHash` deserialization rejects mode 3 (upstream accepted any 16 bytes, after which `position()`
     and formatting hit `unreachable!`). The wire format of valid values is unchanged.
   - `TokenBlockSequence::extend` walks a slice instead of returning the leftover tokens as a new `Vec` per block
     (quadratic in batch size). Output is identical; `PartialTokenBlock::push_tokens` is now test-only.
   - `extend_with_mm` stores the caller's token ids at placeholder slots, as `new_with_mm` does, instead of zeros.
     Hashes are unchanged; stored token streams now agree between the two constructors. `push_mm_run` still writes
     zero sentinels, since it has no ids to store.

Known limitation, left as upstream (changing it would change every block hash): the block size is in neither the salt
nor the PLH, and the 4-byte text encoding and 13-byte multimodal encoding can produce identical buffers across block
sizes (a 13-token text block `[1, 0, ...]` and a 4-slot multimodal block `[0, 0, 0, 0]` with one placeholder at
offset 0, `mm_hash` 0). An index that mixes block sizes must put the block size in the salt; the test
`text_and_mm_blocks_collide_across_block_sizes_unless_salted` shows both the collision and the salted fix.

Upstream's own tests pass unchanged in the fork: 57 in `pgn-tokens` (plus 4 fork regression tests and 4 identity-law tests), 20 in `pgn-kv-hashing` (17 integration, 3 serde).

## Where the fork goes next

See `ROADMAP.md`. Changes to upstream-derived files should be listed here, so a later merge from upstream knows what
diverged.

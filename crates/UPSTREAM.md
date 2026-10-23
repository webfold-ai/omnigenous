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
   overlap score) and `pgn-tokens/tests/kv_identity_laws.rs` (differential tests tying those proofs to the Rust code).

Upstream's own tests pass unchanged in the fork: 57 in `pgn-tokens`, 20 in `pgn-kv-hashing` (17 integration, 3 serde).

## Where the fork goes next

See `ROADMAP.md`. Changes to upstream-derived files should be listed here, so a later merge from upstream knows what
diverged.

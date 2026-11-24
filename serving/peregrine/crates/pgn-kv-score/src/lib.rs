// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure worker scoring and selection for a KV-cache-aware router.
//!
//! This is a hard fork of the cost function in `dynamo-kv-router`
//! (`scheduling/selector/reference.rs`, `scheduling/overlap.rs`, and the overlap aggregation in the indexer).
//! Data goes in (per-worker cached blocks by tier, per-worker load, request size, weights) and a cost per worker and a
//! selected worker come out. There is no async runtime, no clock, no network, no global state and no randomness
//! except through the [`TieSource`] you pass in.
//!
//! The cost of a worker, lower is better, for the default (prefill) role:
//!
//! ```text
//! credit  = overlap_score_credit * decay * device_overlap
//!         + host_weight * host_overlap + disk_weight * disk_overlap + shared_multiplier * shared_beyond_device
//! raw     = (active_prefill + isl - cached) + cached            (tokens, divided by block size)
//! cost    = prefill_load_scale * max(0, raw - credit) + decode_blocks + active_request_weight * active_requests
//! ```
//!
//! See `proof/Scoring.lean` for the model that is proved, and `UPSTREAM.md` for what differs from upstream.

#![deny(missing_docs)]

mod cost;
mod overlap;
mod select;
mod types;

pub use cost::{ScoreContext, min_active_prefill_tokens, worker_cost, worker_logit};
pub use overlap::{
    CacheHitEstimate, OverlapScores, SharedCacheHits, TierMatches, cache_hit_estimate,
    leading_overlap,
};
pub use select::{
    LowestKey, ScoreError, Selection, SplitMix64, TieSource, select_worker, softmax_sample_index,
};
pub use types::{
    Candidate, RouterOverride, ScoreConfig, SharedCacheType, TierBlocks, WorkerKey, WorkerLoad,
    WorkerRole, WorkloadRequest,
};

// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plain data types. Field meanings follow upstream's `WorkerLoadProjection`, `KvRouterConfig` and
//! `SchedulingRequest`, reduced to what the cost function reads.

use crate::overlap::SharedCacheHits;

/// A worker and its data-parallel rank. Ordered by `(worker_id, dp_rank)`, which is the order every selection uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WorkerKey {
    /// Worker id.
    pub worker_id: u64,
    /// Data-parallel rank within the worker.
    pub dp_rank: u32,
}

impl WorkerKey {
    /// A key with the given ids.
    pub const fn new(worker_id: u64, dp_rank: u32) -> Self {
        Self { worker_id, dp_rank }
    }

    /// Rank 0 of `worker_id`.
    pub const fn from_worker_id(worker_id: u64) -> Self {
        Self::new(worker_id, 0)
    }
}

/// Load of one worker as seen by the router (upstream `WorkerLoadProjection` plus its `available` flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkerLoad {
    /// Whether a load projection exists for the worker. When false the prefill estimate falls back to `isl_tokens`.
    pub available: bool,
    /// Prefill tokens already queued or running on the worker.
    pub active_prefill_tokens: usize,
    /// Decode blocks already held by active requests.
    pub active_decode_blocks: usize,
    /// Blocks this request would add that no active request already holds.
    pub additional_active_blocks: usize,
    /// Number of active requests.
    pub active_requests: usize,
}

impl WorkerLoad {
    /// Decode blocks after admitting the request (upstream `potential_decode_blocks`).
    pub fn potential_decode_blocks(&self) -> usize {
        self.active_decode_blocks + self.additional_active_blocks
    }
}

/// Matched blocks of one worker per storage tier (upstream `TierOverlapBlocks`, one worker's entries).
/// `host` and `disk` count extension blocks beyond the device prefix, as in upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierBlocks {
    /// Leading blocks resident on the device.
    pub device: usize,
    /// Further blocks resident in pinned host memory.
    pub host: usize,
    /// Further blocks resident on disk or in external storage.
    pub disk: usize,
}

/// Whether and how a shared (cluster-wide) cache is credited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SharedCacheType {
    /// No shared cache; default multiplier 0.
    #[default]
    None,
    /// Hicache; default multiplier 0.5.
    Hicache,
}

/// Router weights (upstream `KvRouterConfig`, scoring fields only). `Default` equals upstream's default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreConfig {
    /// Credit per overlapping device block (upstream default 1.0).
    pub overlap_score_credit: f64,
    /// Rational decay of the credit with prefill backlog above the least-loaded worker (default 0.0, off).
    pub overlap_score_credit_decay: f64,
    /// Multiplier on the prefill term (default 1.0).
    pub prefill_load_scale: f64,
    /// Cost per active request (default 0.0).
    pub decode_active_request_weight: f64,
    /// Credit per host-tier block (default 0.75).
    pub host_cache_hit_weight: f64,
    /// Credit per disk-tier block (default 0.25).
    pub disk_cache_hit_weight: f64,
    /// Softmax temperature; 0.0 means argmin (default 0.0).
    pub router_temperature: f64,
    /// Credit per shared-cache block beyond the device prefix; `None` uses the `shared_cache_type` default.
    pub shared_cache_multiplier: Option<f64>,
    /// Shared cache kind.
    pub shared_cache_type: SharedCacheType,
}

impl Default for ScoreConfig {
    fn default() -> Self {
        Self {
            overlap_score_credit: 1.0,
            overlap_score_credit_decay: 0.0,
            prefill_load_scale: 1.0,
            decode_active_request_weight: 0.0,
            host_cache_hit_weight: 0.75,
            disk_cache_hit_weight: 0.25,
            router_temperature: 0.0,
            shared_cache_multiplier: None,
            shared_cache_type: SharedCacheType::None,
        }
    }
}

impl ScoreConfig {
    /// Every weight must be finite and non-negative (the monotonicity laws need this).
    pub fn validate(&self) -> Result<(), &'static str> {
        let ok = |v: f64| v.is_finite() && v >= 0.0;
        if !ok(self.overlap_score_credit)
            || !ok(self.overlap_score_credit_decay)
            || !ok(self.prefill_load_scale)
            || !ok(self.decode_active_request_weight)
            || !ok(self.host_cache_hit_weight)
            || !ok(self.disk_cache_hit_weight)
            || !ok(self.router_temperature)
            || !self.shared_cache_multiplier.is_none_or(ok)
        {
            return Err("scoring weights must be finite and non-negative");
        }
        Ok(())
    }
}

/// Per-request replacement of some weights (upstream `RouterConfigOverride`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RouterOverride {
    /// Replaces `overlap_score_credit`.
    pub overlap_score_credit: Option<f64>,
    /// Replaces `prefill_load_scale`.
    pub prefill_load_scale: Option<f64>,
    /// Replaces the shared cache multiplier.
    pub shared_cache_multiplier: Option<f64>,
    /// Replaces `router_temperature`.
    pub router_temperature: Option<f64>,
}

/// Which pool a selection is for. Upstream compares a string to `"decode"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkerRole {
    /// Prefill or aggregated workers: the prefill term is charged.
    #[default]
    Prefill,
    /// Decode workers: when prefill is not tracked and the credit is positive, overlap offsets decode backlog.
    Decode,
}

/// The request-level inputs of the cost function.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadRequest {
    /// Prompt length in tokens.
    pub isl_tokens: usize,
    /// Tokens per KV block; must be positive.
    pub block_size: u32,
    /// Whether prefill load is charged (upstream `track_prefill_tokens`).
    pub track_prefill_tokens: bool,
    /// Blocks of the tracked token sequence, used as `additional_active_blocks` for a worker with no load entry.
    pub tracked_blocks: usize,
    /// True when any per-tier overlap map was reported; then the device overlap comes from `tiers.device`, otherwise
    /// from the effective overlap (upstream `has_tier_overlap_blocks`).
    pub has_tier_overlap_blocks: bool,
    /// Shared-cache hit ranges, if a shared cache was consulted.
    pub shared_cache_hits: Option<SharedCacheHits>,
    /// Per-request weight overrides.
    pub config_override: Option<RouterOverride>,
    /// If set, this worker is chosen regardless of cost (pinned routing); its logit is still reported.
    pub pinned_worker: Option<WorkerKey>,
}

impl WorkloadRequest {
    /// A tracked prefill request with no overlap reporting, shared cache or overrides.
    pub fn new(isl_tokens: usize, block_size: u32) -> Self {
        Self {
            isl_tokens,
            block_size,
            track_prefill_tokens: true,
            tracked_blocks: 0,
            has_tier_overlap_blocks: false,
            shared_cache_hits: None,
            config_override: None,
            pinned_worker: None,
        }
    }

    /// Prompt length in blocks, rounded up (upstream `request_blocks`).
    pub fn request_blocks(&self) -> u64 {
        self.isl_tokens.div_ceil(self.block_size.max(1) as usize) as u64
    }
}

/// One worker the selector may pick, with everything the cost function reads about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Worker and rank.
    pub key: WorkerKey,
    /// Per-tier matched blocks.
    pub tiers: TierBlocks,
    /// Tier-weighted overlap in blocks (device + weighted host and disk), see [`crate::cache_hit_estimate`].
    pub effective_overlap_blocks: f64,
    /// Cached tokens implied by the effective overlap, `round(effective * block_size)`.
    pub estimated_cached_tokens: usize,
    /// Load, or `None` when the router has no projection for the worker yet.
    pub load: Option<WorkerLoad>,
    /// Multiplicative bias from preferred taints, already resolved (upstream resolves it from the worker's taints).
    pub preferred_taint_multiplier: Option<f64>,
}

impl Candidate {
    /// A candidate whose overlap fields are derived from `tiers` with the given weights and block size.
    pub fn from_tiers(
        key: WorkerKey,
        tiers: TierBlocks,
        load: Option<WorkerLoad>,
        config: &ScoreConfig,
        block_size: u32,
    ) -> Self {
        let est = crate::overlap::cache_hit_estimate(config, block_size, tiers);
        Self {
            key,
            tiers,
            effective_overlap_blocks: est.effective_overlap_blocks,
            estimated_cached_tokens: est.cached_tokens,
            load,
            preferred_taint_multiplier: None,
        }
    }
}

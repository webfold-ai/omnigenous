// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cost function. Ported from `DefaultWorkerScorer::worker_logit` and `worker_cost` in upstream's
//! `scheduling/selector/reference.rs` with tracing, the typed worker-input rows and the request struct removed.
//! The arithmetic and its order are unchanged.

use crate::types::{
    Candidate, ScoreConfig, SharedCacheType, WorkerLoad, WorkerRole, WorkloadRequest,
};

/// Weights after per-request overrides, plus the minimum backlog used by the credit decay.
#[derive(Debug, Clone, Copy)]
pub struct ScoreContext {
    overlap_score_credit: f64,
    overlap_score_credit_decay: f64,
    prefill_load_scale: f64,
    shared_cache_multiplier: f64,
    host_cache_hit_weight: f64,
    disk_cache_hit_weight: f64,
    decode_active_request_weight: f64,
    min_active_prefill_tokens: usize,
}

impl ScoreContext {
    /// Resolve overrides (upstream `selection_weights`) and compute the load floor over `candidates`.
    pub fn new(config: &ScoreConfig, request: &WorkloadRequest, candidates: &[Candidate]) -> Self {
        let ov = request.config_override.unwrap_or_default();
        let shared = ov
            .shared_cache_multiplier
            .or(config.shared_cache_multiplier)
            .unwrap_or(match config.shared_cache_type {
                SharedCacheType::None => 0.0,
                SharedCacheType::Hicache => 0.5,
            });
        let mut ctx = Self {
            overlap_score_credit: ov
                .overlap_score_credit
                .unwrap_or(config.overlap_score_credit),
            overlap_score_credit_decay: config.overlap_score_credit_decay,
            prefill_load_scale: ov.prefill_load_scale.unwrap_or(config.prefill_load_scale),
            shared_cache_multiplier: shared,
            host_cache_hit_weight: config.host_cache_hit_weight,
            disk_cache_hit_weight: config.disk_cache_hit_weight,
            decode_active_request_weight: config.decode_active_request_weight,
            min_active_prefill_tokens: 0,
        };
        ctx.min_active_prefill_tokens = min_active_prefill_tokens(&ctx, request, candidates);
        ctx
    }
}

fn load_of(request: &WorkloadRequest, cand: &Candidate) -> WorkerLoad {
    // A configured worker can precede its load projection: count the full tracked request (upstream `worker_load_for`).
    cand.load.unwrap_or(WorkerLoad {
        additional_active_blocks: request.tracked_blocks,
        ..Default::default()
    })
}

/// Least `active_prefill_tokens` over the candidates, but only when the decay can use it (upstream
/// `DefaultScoringContext::new`); 0 otherwise or when there are no candidates.
pub fn min_active_prefill_tokens(
    ctx: &ScoreContext,
    request: &WorkloadRequest,
    candidates: &[Candidate],
) -> usize {
    if request.track_prefill_tokens && ctx.overlap_score_credit_decay > 0.0 {
        candidates
            .iter()
            .map(|c| load_of(request, c).active_prefill_tokens)
            .min()
            .unwrap_or(0)
    } else {
        0
    }
}

/// The cost of one candidate before the taint bias (upstream `worker_logit`). Lower is better.
pub fn worker_logit(
    ctx: &ScoreContext,
    request: &WorkloadRequest,
    role: WorkerRole,
    cand: &Candidate,
) -> f64 {
    let load_row = load_of(request, cand);
    let available = cand.load.is_some();
    let block_size = request.block_size as f64;
    let device_overlap_blocks = if request.has_tier_overlap_blocks {
        cand.tiers.device as f64
    } else {
        cand.effective_overlap_blocks
    };
    let shared_beyond_device_blocks = request.shared_cache_hits.as_ref().map_or(0, |hits| {
        hits.hits_beyond(device_overlap_blocks.round().max(0.0) as u32)
    });
    let shared_overlap_blocks = ctx.shared_cache_multiplier * shared_beyond_device_blocks as f64;

    // Normalize backlog above the least-loaded worker by this request's size; rational decay of the credit.
    let overlap_credit_decay =
        if request.track_prefill_tokens && ctx.overlap_score_credit_decay > 0.0 {
            let excess_active_prefill_blocks = load_row
                .active_prefill_tokens
                .saturating_sub(ctx.min_active_prefill_tokens)
                as f64
                / block_size;
            // An empty prompt has no overlap to decay; clamp so a worker at the floor does not compute 0/0.
            let normalized_prefill_load =
                excess_active_prefill_blocks / request.request_blocks().max(1) as f64;
            1.0 / (1.0 + ctx.overlap_score_credit_decay * normalized_prefill_load)
        } else {
            1.0
        };
    let effective_overlap_score_credit = ctx.overlap_score_credit * overlap_credit_decay;
    let overlap_credit_blocks = effective_overlap_score_credit * device_overlap_blocks
        + ctx.host_cache_hit_weight * cand.tiers.host as f64
        + ctx.disk_cache_hit_weight * cand.tiers.disk as f64
        + shared_overlap_blocks;
    let decode_cost_blocks = load_row.potential_decode_blocks() as f64;
    let active_request_cost_blocks =
        ctx.decode_active_request_weight * load_row.active_requests as f64;

    // Decode pool with positive credit and no prefill tracking: overlap offsets decode backlog.
    if role == WorkerRole::Decode && !request.track_prefill_tokens && ctx.overlap_score_credit > 0.0
    {
        // Clamp at zero because taint multipliers assume non-negative scores.
        let overlap_adjusted_decode_blocks = (decode_cost_blocks - overlap_credit_blocks).max(0.0);
        return overlap_adjusted_decode_blocks + active_request_cost_blocks;
    }

    let raw_prefill_tokens = if request.track_prefill_tokens {
        if available {
            let cached_tokens = cand.estimated_cached_tokens;
            let uncached_tokens = request.isl_tokens.saturating_sub(cached_tokens);
            (load_row.active_prefill_tokens + uncached_tokens).saturating_add(cached_tokens)
        } else {
            request.isl_tokens
        }
    } else {
        0
    };
    let raw_prefill_blocks = raw_prefill_tokens as f64 / block_size;
    let adjusted_prefill_blocks = (raw_prefill_blocks - overlap_credit_blocks).max(0.0);
    let prefill_cost_blocks = ctx.prefill_load_scale * adjusted_prefill_blocks;
    prefill_cost_blocks + decode_cost_blocks + active_request_cost_blocks
}

/// [`worker_logit`] times the preferred-taint multiplier when there is one (upstream `worker_cost`). The multiplier
/// assumes a non-negative logit, as upstream notes.
pub fn worker_cost(
    ctx: &ScoreContext,
    request: &WorkloadRequest,
    role: WorkerRole,
    cand: &Candidate,
) -> f64 {
    let base = worker_logit(ctx, request, role, cand);
    match cand.preferred_taint_multiplier {
        Some(m) => base * m,
        None => base,
    }
}

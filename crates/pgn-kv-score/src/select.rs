// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection: argmin with reservoir tie-breaking at temperature 0, softmax sampling above it. Ported from
//! `pick_default_worker` and `softmax_sample_index` in upstream's `scheduling/selector/reference.rs`.
//! The one structural change: randomness comes from a [`TieSource`] argument instead of `fastrand`, and candidates are
//! always visited in ascending [`WorkerKey`] order (upstream does that only on its seeded test path; otherwise it
//! visits hash-map order).

use crate::cost::{ScoreContext, worker_cost, worker_logit};
use crate::types::{Candidate, ScoreConfig, WorkerKey, WorkerRole, WorkloadRequest};

/// Source of the two random draws a selection can need.
pub trait TieSource {
    /// A uniform integer in `0..n` (`n >= 1`), used by reservoir tie-breaking.
    fn below(&mut self, n: usize) -> usize;
    /// A uniform float in `[0, 1)`, used as the softmax sample.
    fn unit(&mut self) -> f64;
}

/// Deterministic tie-breaking: the lowest [`WorkerKey`] among equal costs wins; softmax samples the first row.
#[derive(Debug, Clone, Copy, Default)]
pub struct LowestKey;

impl TieSource for LowestKey {
    fn below(&mut self, n: usize) -> usize {
        // Reservoir replaces the incumbent when the draw is 0; returning n - 1 only gives 0 for n = 1, so for a tie
        // (n >= 2) the incumbent, which has the lower key, stays.
        n - 1
    }
    fn unit(&mut self) -> f64 {
        0.0
    }
}

/// A seeded SplitMix64 generator: same seed, same draws, on every platform. Not upstream's `fastrand` stream, so the
/// seeded sequences upstream's tests pin are not reproduced.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// A generator with the given seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl TieSource for SplitMix64 {
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Why a selection produced no worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreError {
    /// The candidate set is empty (upstream: no eligible endpoints).
    NoCandidates,
    /// `block_size` is zero.
    InvalidBlockSize,
    /// A weight is negative or not finite.
    InvalidConfig(&'static str),
    /// The pinned worker is not among the candidates.
    PinnedWorkerAbsent,
}

impl std::fmt::Display for ScoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoCandidates => write!(f, "no candidate workers"),
            Self::InvalidBlockSize => write!(f, "block size must be positive"),
            Self::InvalidConfig(m) => write!(f, "{m}"),
            Self::PinnedWorkerAbsent => write!(f, "pinned worker is not a candidate"),
        }
    }
}

impl std::error::Error for ScoreError {}

/// The chosen worker and its cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// The chosen worker.
    pub worker: WorkerKey,
    /// Its cost (after the taint multiplier; the plain logit for a pinned worker).
    pub cost: f64,
}

/// Softmax sampling over costs, lower cost more likely (copied from upstream `softmax_sample_index`, with the
/// probability buffer allocated here instead of reused). `sample` is in `[0, 1)`; the last row absorbs rounding.
pub fn softmax_sample_index<T>(
    entries: &[T],
    cost: impl Fn(&T) -> f64,
    temperature: f64,
    sample: f64,
) -> usize {
    assert!(!entries.is_empty(), "Empty entries for softmax sampling");
    debug_assert_ne!(temperature, 0.0);

    let (min_cost, max_cost) = entries
        .iter()
        .map(&cost)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| {
            (lo.min(c), hi.max(c))
        });

    let mut probabilities: Vec<f64> = Vec::with_capacity(entries.len());
    if min_cost == max_cost {
        probabilities.resize(entries.len(), 1.0 / entries.len() as f64);
    } else {
        let range = max_cost - min_cost;
        let magnitude = if range.is_finite() {
            1.0
        } else {
            min_cost.abs().max(max_cost.abs())
        };
        let min_normalized = min_cost / magnitude;
        let scale = -1.0 / ((max_cost / magnitude - min_normalized) * temperature);
        let max_scaled = min_normalized * scale;
        probabilities.extend(
            entries
                .iter()
                .map(|e| (cost(e) / magnitude * scale - max_scaled).exp()),
        );
    }

    let sum: f64 = probabilities.iter().sum();
    for p in probabilities.iter_mut() {
        *p /= sum;
    }
    let mut cumulative = 0.0;
    for (row, p) in probabilities.iter().enumerate() {
        cumulative += p;
        if sample <= cumulative {
            return row;
        }
    }
    entries.len() - 1
}

/// Score every candidate and pick one (upstream `pick_default_worker`).
///
/// * pinned worker: returned with its plain logit, no comparison;
/// * temperature 0 (after the per-request override): lowest cost, ties broken by reservoir sampling over `ties`;
/// * temperature above 0: softmax over costs, sampled with `ties.unit()`.
///
/// Candidates are visited in ascending key order; keys are expected to be distinct.
pub fn select_worker(
    config: &ScoreConfig,
    role: WorkerRole,
    request: &WorkloadRequest,
    candidates: &[Candidate],
    ties: &mut impl TieSource,
) -> Result<Selection, ScoreError> {
    if request.block_size == 0 {
        return Err(ScoreError::InvalidBlockSize);
    }
    config.validate().map_err(ScoreError::InvalidConfig)?;
    if candidates.is_empty() {
        return Err(ScoreError::NoCandidates);
    }
    let ctx = ScoreContext::new(config, request, candidates);
    if let Some(pinned) = request.pinned_worker {
        let cand = candidates
            .iter()
            .find(|c| c.key == pinned)
            .ok_or(ScoreError::PinnedWorkerAbsent)?;
        return Ok(Selection {
            worker: pinned,
            cost: worker_logit(&ctx, request, role, cand),
        });
    }

    let mut sorted: Vec<&Candidate> = candidates.iter().collect();
    sorted.sort_by_key(|c| c.key);

    let temperature = request
        .config_override
        .and_then(|o| o.router_temperature)
        .unwrap_or(config.router_temperature);

    if temperature == 0.0 {
        let mut best: Option<WorkerKey> = None;
        let mut best_cost = f64::INFINITY;
        let mut tie_count = 0usize;
        for cand in sorted {
            let cost = worker_cost(&ctx, request, role, cand);
            if cost < best_cost {
                best = Some(cand.key);
                best_cost = cost;
                tie_count = 1;
            } else if cost == best_cost {
                tie_count += 1;
                if ties.below(tie_count) == 0 {
                    best = Some(cand.key);
                }
            }
        }
        // `best` is None only if every cost is NaN or +inf-with-no-tie; fall back to the lowest key.
        let worker =
            best.unwrap_or_else(|| candidates.iter().map(|c| c.key).min().expect("non-empty"));
        return Ok(Selection {
            worker,
            cost: best_cost,
        });
    }

    let entries: Vec<(WorkerKey, f64)> = sorted
        .into_iter()
        .map(|c| (c.key, worker_cost(&ctx, request, role, c)))
        .collect();
    let row = softmax_sample_index(&entries, |(_, c)| *c, temperature, ties.unit());
    Ok(Selection {
        worker: entries[row].0,
        cost: entries[row].1,
    })
}

// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Overlap aggregation: per-worker leading-block scores from block ownership, the tier-weighted effective overlap,
//! and shared-cache range counting.

use crate::types::{ScoreConfig, TierBlocks, WorkerKey};
use std::ops::Range;

/// Shared cache hit information as sorted non-overlapping half-open ranges (copied from upstream `SharedCacheHits`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SharedCacheHits {
    /// Half-open ranges `[start, end)` of block positions present in the shared cache.
    pub ranges: Vec<Range<u32>>,
    /// Sum of range lengths.
    pub total_hits: u32,
}

impl SharedCacheHits {
    /// Create from sorted, non-overlapping ranges.
    pub fn from_ranges(ranges: Vec<Range<u32>>) -> Self {
        let total_hits = ranges.iter().map(|r| r.end - r.start).sum();
        Self { ranges, total_hits }
    }

    /// Create from a boolean hit vector, coalescing consecutive `true` entries.
    pub fn from_hits(hits: &[bool]) -> Self {
        let mut ranges = Vec::new();
        let mut i = 0;
        while i < hits.len() {
            if hits[i] {
                let start = i as u32;
                while i < hits.len() && hits[i] {
                    i += 1;
                }
                ranges.push(start..i as u32);
            } else {
                i += 1;
            }
        }
        Self::from_ranges(ranges)
    }

    /// Count hits at positions `>= from_position`.
    pub fn hits_beyond(&self, from_position: u32) -> u32 {
        self.ranges
            .iter()
            .map(|r| {
                if r.end <= from_position {
                    0
                } else if r.start >= from_position {
                    r.end - r.start
                } else {
                    r.end - from_position
                }
            })
            .sum()
    }
}

/// Tier-weighted overlap of one worker (upstream `CacheHitEstimates`, one worker's entries).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheHitEstimate {
    /// Device blocks plus weighted host and disk extension blocks.
    pub effective_overlap_blocks: f64,
    /// `round(effective_overlap_blocks * block_size)`, clamped at zero.
    pub cached_tokens: usize,
}

/// Matched blocks of one worker, in the form the indexer returns them. Alias of [`TierBlocks`].
pub type TierMatches = TierBlocks;

/// Port of upstream `cache_hit_estimates_from_tiered_matches` for one worker: the device score counts 1 per block, each
/// lower tier adds `hits * weight` (a tier with weight 0 or no hits is skipped, which changes nothing).
pub fn cache_hit_estimate(
    config: &ScoreConfig,
    block_size: u32,
    tiers: TierBlocks,
) -> CacheHitEstimate {
    let mut effective = tiers.device as f64;
    if config.host_cache_hit_weight != 0.0 && tiers.host != 0 {
        effective += tiers.host as f64 * config.host_cache_hit_weight;
    }
    if config.disk_cache_hit_weight != 0.0 && tiers.disk != 0 {
        effective += tiers.disk as f64 * config.disk_cache_hit_weight;
    }
    CacheHitEstimate {
        effective_overlap_blocks: effective,
        cached_tokens: (effective * block_size as f64).round().max(0.0) as usize,
    }
}

/// Per-worker overlap scores: the number of leading blocks of the request each worker holds.
/// Kept as a vector sorted by worker (no hash map); a worker with score 0 is absent, as in upstream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverlapScores {
    /// `(worker, score)` sorted by worker, scores `>= 1`.
    pub scores: Vec<(WorkerKey, u32)>,
}

impl OverlapScores {
    /// An empty score set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add 1 to the score of every listed worker (upstream `update_scores`).
    pub fn update_scores<'a, I: IntoIterator<Item = &'a WorkerKey>>(&mut self, workers: I) {
        for w in workers {
            match self.scores.binary_search_by(|(k, _)| k.cmp(w)) {
                Ok(i) => self.scores[i].1 += 1,
                Err(i) => self.scores.insert(i, (*w, 1)),
            }
        }
    }

    /// Score of `w`, 0 if absent.
    pub fn get(&self, w: WorkerKey) -> u32 {
        match self.scores.binary_search_by(|(k, _)| k.cmp(&w)) {
            Ok(i) => self.scores[i].1,
            Err(_) => 0,
        }
    }
}

/// The overlap semantics of the indexer's `find_matches`, rewritten without a tree: `owners[i]` is the set of workers
/// holding block `i` of the request chain. A worker's score is the length of the longest prefix `0..k` such that it
/// owns every block in it. This is the walk of upstream's radix tree (an active set that shrinks at each position and
/// scores every survivor), computed here directly from per-position ownership. Rewritten, not copied.
pub fn leading_overlap(owners: &[&[WorkerKey]]) -> OverlapScores {
    let mut scores = OverlapScores::new();
    let Some(first) = owners.first() else {
        return scores;
    };
    let mut active: Vec<WorkerKey> = first.to_vec();
    active.sort_unstable();
    active.dedup();
    for pos in owners {
        let mut here: Vec<WorkerKey> = pos.to_vec();
        here.sort_unstable();
        here.dedup();
        active.retain(|w| here.binary_search(w).is_ok());
        if active.is_empty() {
            break;
        }
        scores.update_scores(active.iter());
    }
    scores
}

// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers to build prompt block-hash chains for synthetic workloads. Not from upstream.
//! A real harness would use `pgn-tokens` sequence hashes; the simulator only needs each block's chain identity.

/// Mix a parent chain hash and a block content id into the next chain hash (SplitMix64 finalizer).
pub fn chain_hash(parent: u64, block_content: u64) -> u64 {
    let mut z = parent.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ block_content.wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A chain of `total_blocks` hashes whose first `shared_blocks` depend only on `group` (so requests of one group share
/// that prefix) and whose remaining blocks depend on `unique` (so they differ between requests).
pub fn prefix_group_hashes(
    group: u64,
    shared_blocks: usize,
    unique: u64,
    total_blocks: usize,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(total_blocks);
    let mut parent = 0u64;
    for i in 0..total_blocks {
        let content = if i < shared_blocks {
            (group << 20) ^ i as u64
        } else {
            (unique << 20) ^ 0x8000_0000_0000_0000 ^ i as u64
        };
        parent = chain_hash(parent, content);
        out.push(parent);
    }
    out
}

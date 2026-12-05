// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config(super::RoPEConfig)]
pub struct MultimodalRoPEConfig {
    pub frequency_pairs_per_axis: [u32; 3],
}

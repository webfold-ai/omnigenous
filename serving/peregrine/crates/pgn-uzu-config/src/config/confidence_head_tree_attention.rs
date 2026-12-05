// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config]
pub struct ConfidenceHeadTreeAttentionConfig {
    pub model_dim: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub hidden_dim: u32,
}

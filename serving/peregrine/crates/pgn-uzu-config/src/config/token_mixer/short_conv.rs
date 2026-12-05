// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

use crate::config::{linear::LinearConfig, token_mixer::convolutions::SeparableCausalConvConfig};

#[uzu_config(super::TokenMixerConfig)]
pub struct ShortConvConfig {
    pub in_projection_config: LinearConfig,
    pub conv_config: SeparableCausalConvConfig,
    pub out_projection_config: LinearConfig,

    pub kernel_size: u32,
}

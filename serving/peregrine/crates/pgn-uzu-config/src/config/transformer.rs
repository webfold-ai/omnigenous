// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

use crate::config::{
    normalization::NormalizationConfig, residual::AnyResidualConfig,
    transformer_layer::TransformerLayerConfig,
};

#[uzu_config]
pub struct TransformerConfig {
    pub residual_config: AnyResidualConfig,
    pub layer_configs: Box<[TransformerLayerConfig]>,
    pub output_norm_config: Option<NormalizationConfig>,
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub layer_order: Option<Box<[u32]>>,
}

// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config]
#[serde(rename_all = "snake_case")]
pub enum UpcastMode {
    OnlyNormalization,
    FullLayer,
}

#[uzu_config]
pub struct NormalizationConfig {
    pub epsilon: f32,
    pub scale_offset: Option<f32>,
    pub upcast_mode: UpcastMode,
    pub subtract_mean: bool,
    pub has_scale: bool,
    pub has_biases: bool,
}

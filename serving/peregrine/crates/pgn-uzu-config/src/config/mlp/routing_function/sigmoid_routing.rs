// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config]
#[serde(rename_all = "snake_case")]
pub enum RoutingBias {
    Gating,
    Weights,
    Both,
}

#[uzu_config(super::RoutingFunction)]
pub struct SigmoidRouting {
    pub bias_mode: Option<RoutingBias>,
    pub weight_scale: f32,
}

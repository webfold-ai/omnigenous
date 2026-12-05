// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

use crate::config::{
    linear::LinearConfig,
    mlp::{dense_mlp::DenseMLPConfig, routing_function::AnyRoutingFunction},
};

#[uzu_config(super::MLPConfig)]
pub struct MixtureOfExpertsConfig {
    pub expert_config: DenseMLPConfig,
    pub router_config: LinearConfig,
    pub routing_function: AnyRoutingFunction,

    #[serde(rename = "num_routed_experts")]
    pub num_routed_total_experts: u32,
    #[serde(rename = "num_active_routed_experts")]
    pub num_routed_active_experts: u32,
    pub router_has_biases: bool,

    pub num_shared_experts: u32,
    pub expert_hidden_dim: u32,
    pub gate_config: Option<LinearConfig>,
}

// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config_abstract;

pub mod dense_mlp;
pub mod mixture_of_experts;
pub mod routing_function;
pub mod ungated_mlp;

#[uzu_config_abstract(dense_mlp::DenseMLPConfig, mixture_of_experts::MixtureOfExpertsConfig)]
pub struct MLPConfig;

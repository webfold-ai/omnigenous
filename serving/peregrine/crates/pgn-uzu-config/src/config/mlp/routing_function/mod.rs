// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config_abstract;

pub mod sigmoid_routing;
pub mod softmax_routing;

#[uzu_config_abstract(softmax_routing::SoftmaxRouting, sigmoid_routing::SigmoidRouting)]
pub struct RoutingFunction;

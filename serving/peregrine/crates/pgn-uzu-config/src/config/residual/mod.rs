// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config_abstract;

pub mod additive;
pub mod block_attention;
pub mod gated;

#[uzu_config_abstract(
    additive::AdditiveResidualConfig,
    gated::GatedResidualConfig,
    block_attention::BlockAttnResConfig
)]
pub struct ResidualConfig;

#[uzu_config_abstract(
    block_attention::AttnResReadConfig,
    block_attention::AttnResQKVReadConfig
)]
pub struct ConnectionConfig;

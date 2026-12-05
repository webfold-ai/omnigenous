// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

use crate::config::{AnyDraftAdapterConfig, dflare::DFlareDraftConfig};

#[uzu_config(super::SpeculatorConfig)]
pub struct DFlareSpeculatorConfig {
    pub draft_config: DFlareDraftConfig,
    pub adapter_config: Option<AnyDraftAdapterConfig>,
}

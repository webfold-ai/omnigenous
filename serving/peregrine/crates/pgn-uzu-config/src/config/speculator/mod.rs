// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config_abstract;

pub mod dflare;
pub mod dflash;

#[uzu_config_abstract(dflash::DFlashSpeculatorConfig, dflare::DFlareSpeculatorConfig)]
pub struct SpeculatorConfig;

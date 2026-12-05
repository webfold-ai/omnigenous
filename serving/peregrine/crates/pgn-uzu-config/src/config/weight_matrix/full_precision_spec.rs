// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

use crate::config::weight_matrix::Layout;

#[uzu_config(super::WeightMatrixSpec)]
pub struct FullPrecisionSpec {
    pub layout: Layout,
}

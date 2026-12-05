// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config(super::Activation)]
pub struct SiLU {
    pub alpha: f32,
    pub soft_cap: Option<f32>,
}

impl Default for SiLU {
    fn default() -> Self {
        Self {
            ty: Default::default(),
            alpha: 1.0,
            soft_cap: None,
        }
    }
}

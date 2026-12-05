// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use pgn_uzu_macros::uzu_config;

#[uzu_config(super::RoPEConfig)]
pub struct LongRoPEConfig {
    pub short_factor: Box<[f32]>,
    pub long_factor: Box<[f32]>,
    pub original_context_length: u32,
    pub scaling_factor: f32,
}

// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
use bytemuck::NoUninit;
use pgn_uzu_macros::uzu_config;

pub const COLUMN_GROUP_COUNT: u32 = 4;
pub const MAX_DIMENSION: u32 = 20480;
pub const MIN_HADAMARD_SIZE: u32 = 512;
pub const MAX_HADAMARD_SIZE: u32 = 4096;

#[repr(C)]
#[derive(Copy, NoUninit)]
#[uzu_config]
pub struct TrellisCodebook {
    pub scale: f32,
    pub offsets: [f32; 4],
}

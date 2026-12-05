// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
/// Mixing matrix side length: columns divided by their largest power-of-two factor
pub fn mixing_dimension(columns: u32) -> u32 {
    columns >> columns.trailing_zeros()
}

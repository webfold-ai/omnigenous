// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationTransformOp {
    InputRht,
    OutputRht,
    Quantize,
    QuantizeWithGroupSums,
    PackHalf,
}

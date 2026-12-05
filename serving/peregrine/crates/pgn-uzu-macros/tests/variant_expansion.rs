// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
//
// Hard fork of uzu-engine-macros (trymirai/uzu, crates/uzu-engine-macros), upstream commit
// c8b1acda666bf4fed15c3b0efe3e55d0fd3af074. See ../UPSTREAM.md for the commit and the changes.

use pgn_uzu_macros::kernel;

/// A kernel body with no variant file present: the expansion must leave the body standing, so
/// the DSL is usable before any generator exists. Upstream's build script is not taken (it also
/// drives the Metal/Slang shader backends), so this is the case our fork has to hold.
#[kernel(cpu)]
pub fn add_one(x: u32) -> u32 {
    x + 1
}

#[test]
fn the_kernel_body_survives_without_a_variant_generator() {
    assert_eq!(add_one(1), 2);
}

// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
//
//! Fork of the `uzu-engine` model-configuration algebra (MIT, Copyright (c) 2025 Mirai Tech Inc.).
//! Provenance, the upstream commit and the list of changes from upstream: `UPSTREAM.md` beside this crate.

// The upstream attribute macros expand to paths naming their own crate (`uzu_engine_macros`). We fork that
// crate as `pgn-uzu-macros`, so the expansion is given the name it expects rather than editing every site.
extern crate pgn_uzu_macros as uzu_engine_macros;

pub mod backends {
    pub mod common {
        pub mod gpu_types;
    }
}
pub mod config;
pub mod data_type;
pub mod utils {
    pub mod strict_serde;
}

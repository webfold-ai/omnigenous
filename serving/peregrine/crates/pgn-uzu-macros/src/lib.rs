// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
//
// Hard fork of uzu-engine-macros (trymirai/uzu, crates/uzu-engine-macros/src),
// upstream commit c8b1acda666bf4fed15c3b0efe3e55d0fd3af074. See ../UPSTREAM.md for the
// commit and the changes. The upstream MIT licence file is kept unchanged beside the
// crates as ../LICENSE.uzu.

mod dsl;
mod uzu_config;
mod uzu_test;

use proc_macro::TokenStream;

// Kernel DSL
#[proc_macro_attribute]
pub fn kernel(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    dsl::kernel(args, input)
}

#[proc_macro_attribute]
pub fn gpu_type(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    dsl::gpu_type(args, input)
}

// Config DSL
#[proc_macro_attribute]
pub fn uzu_config_abstract(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    uzu_config::uzu_config_abstract(args, input)
}

#[proc_macro_attribute]
pub fn uzu_config(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    uzu_config::uzu_config(args, input)
}

// Test DSL
#[proc_macro_attribute]
pub fn uzu_test(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    uzu_test::uzu_test(args, input)
}

#[proc_macro_attribute]
pub fn uzu_bench(
    args: TokenStream,
    input: TokenStream,
) -> TokenStream {
    uzu_test::uzu_bench(args, input)
}

// SPDX-FileCopyrightText: Copyright (c) 2025 Mirai Tech Inc.
// SPDX-License-Identifier: MIT
//
// Hard fork of uzu-engine-macros (trymirai/uzu, crates/uzu-engine-macros/src),
// upstream commit c8b1acda666bf4fed15c3b0efe3e55d0fd3af074. See ../UPSTREAM.md for the
// commit and the changes. The upstream MIT licence file is kept unchanged beside the
// crates as ../LICENSE.uzu.

use proc_macro::TokenStream;
use quote::quote;
use syn::{Fields, FnArg, ItemFn, ItemStruct, parse_macro_input};

pub fn kernel(args: TokenStream, input: TokenStream) -> TokenStream {
    let file = format!("/cpu/{}.rs", args);

    let mut func = parse_macro_input!(input as ItemFn);

    func.attrs
        .retain(|attr| !attr.path().is_ident("variants") && !attr.path().is_ident("constraint"));

    for arg in &mut func.sig.inputs {
        if let FnArg::Typed(pat) = arg {
            pat.attrs.retain(|attr| {
                let attr_path = attr.path();

                !(attr_path.is_ident("specialize") || attr_path.is_ident("optional"))
            });
        }
    }
    // ── OUR CHANGE (see ../UPSTREAM.md, "Changes from upstream", item 1) ───────────────────────
    // Upstream ALWAYS includes the per-variant file its own build script wrote into OUT_DIR.
    // That build script (uzu-engine/build) also drives the Metal, Slang, Vulkan and WebGPU
    // shader backends, which we do not take, so a fork that hard-requires it would be a
    // macro that cannot expand for us. The expansion is therefore CONDITIONAL: when the
    // consumer's build script has written the variant file, upstream's behaviour is kept
    // exactly; when it has not, the kernel body stands alone — the single-variant case,
    // which is what our SPIR-V builders consume first.
    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    let candidates = [
        std::path::Path::new(&out_dir).join(file.trim_start_matches('/')),
        std::path::Path::new(&out_dir).join(
            file.trim_start_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or_default(),
        ),
    ];
    let expansion = if candidates.iter().any(|p| p.exists()) {
        quote! {
            include!(concat!(env!("OUT_DIR"), #file));
        }
    } else {
        quote! {}
    };
    quote! {
        #func
        #expansion
    }
    .into()
}

pub fn gpu_type(_args: TokenStream, input: TokenStream) -> TokenStream {
    let mut item = parse_macro_input!(input as ItemStruct);
    if let Fields::Named(fields) = &mut item.fields {
        for field in &mut fields.named {
            field.attrs.retain(|attr| !attr.path().is_ident("buffer"));
        }
    }
    quote! { #item }.into()
}

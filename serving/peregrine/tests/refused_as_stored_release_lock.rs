//! **The REFUSED_AS_STORED lock, pinned in a RELEASE-SHAPED build of the library** (Orca items
//! 523 and 700; the owner law is compile time). An integration test links `peregrine` compiled
//! WITHOUT `cfg(test)` and without the `oracle` feature, exactly as the serving binary does: in
//! that build `dequant_raw` refuses every refused type by name, `dequant_super_block` refuses each
//! super-block one by name at the dequantizer, and the block decoders do not exist (they are
//! `cfg(any(test, feature = "oracle"))`, so they cannot even be named here). The build-level form
//! of the same pin is the release-lib symbol check: `nm` over the release rlib finds none of the
//! refused decoders; the `oracle`-feature build finds them (the one door).

use peregrine::serve::gguf::{
    dequant_raw, dequant_super_block, iq4_nl_gather_exempt, is_refused_as_stored,
    super_block_bytes, BASIS_AS_STORED, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, QK_K, REFUSED_AS_STORED,
};

/// A whole number of blocks of zeros for `t` (4 blocks), or empty for a type this reader cannot
/// size: its refusal happens before the payload is touched.
fn raw_blocks(t: u32) -> Vec<u8> {
    if t == GGML_TYPE_Q8_0 {
        return vec![0u8; 4 * 34];
    }
    match super_block_bytes(t) {
        Some(bb) => vec![0u8; 4 * bb],
        None => Vec::new(),
    }
}

#[test]
fn dequant_raw_refuses_every_refused_type_by_name_in_a_release_shaped_build() {
    for &(t, name) in REFUSED_AS_STORED {
        assert!(is_refused_as_stored(t), "{name} is in the refused list");
        if t == GGML_TYPE_IQ4_NL {
            // IQ4_NL is the one refused type whose decoder stays in a serving build: the two
            // row-gather tables read through it by role (the exemption). A packed IQ4_NL tensor
            // is refused by the loader's directory scan and by `refuse_rechart`, not here.
            continue;
        }
        let raw = raw_blocks(t);
        let n = if raw.is_empty() { 0 } else { 4 * QK_K };
        let err = dequant_raw("t.weight", t, &raw, n)
            .err()
            .unwrap_or_else(|| panic!("a release-shaped build must refuse {name} by name"));
        for needle in [name, "AS STORED", "no dequantizer"] {
            assert!(
                err.contains(needle),
                "the refusal {err:?} for {name} must name {needle:?}"
            );
        }
    }
}

#[test]
fn iq4_nl_is_served_and_reads_through_the_gather_tables() {
    // At v0.5.0 IQ4_NL is served as stored by the iq4 carrier (`lattice_rows`), so it is no
    // longer a refused packed weight; the row-gather tables still read it by role.
    assert!(!is_refused_as_stored(GGML_TYPE_IQ4_NL));
    // the role exemption, never the type: the two gather tables by name suffix
    assert!(iq4_nl_gather_exempt("token_embd.weight", GGML_TYPE_IQ4_NL));
    assert!(iq4_nl_gather_exempt(
        "per_layer_token_embd.weight",
        GGML_TYPE_IQ4_NL
    ));
    assert!(!iq4_nl_gather_exempt(
        "blk.0.ffn_gate_exps.weight",
        GGML_TYPE_IQ4_NL
    ));
    // the gather's decoder is the exemption's reason: it still decodes in this build
    let raw = vec![0u8; 18];
    let v = dequant_raw("token_embd.weight", GGML_TYPE_IQ4_NL, &raw, 32)
        .expect("the exempt gather table reads through the crate decoder");
    assert_eq!(v.len(), 32);
}

#[test]
fn dequant_super_block_refuses_every_refused_super_block_type_by_name() {
    for &(t, name) in REFUSED_AS_STORED {
        let Some(_) = super_block_bytes(t) else {
            // no geometry and no decoder in this crate in any build: refused at dequant_raw
            continue;
        };
        let raw = raw_blocks(t);
        // the decoder arm is not compiled in this build: the call cannot decode, it refuses
        let held = std::panic::catch_unwind(|| dequant_super_block(t, &raw, 4 * QK_K));
        let msg = held
            .err()
            .map(|e| {
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        assert!(
            msg.contains(name) && msg.contains(&format!("no {name} decoder")),
            "the refusal {msg:?} must name {name}"
        );
    }
}

#[test]
fn the_basis_as_stored_face_still_decodes_in_a_release_shaped_build() {
    // The lock is the refused types alone: every type in the basis's as-stored face that the
    // serving dequantizer serves still decodes in the same build (zeros → zeros, a whole number
    // of blocks). Q2_K is the exception: the basis serves it through `row_dot_fast` (stored
    // blocks straight to the kernel), not through a dequantizer, and the chain does not route it
    // onto that face yet - `q2_k_is_basis_served_but_has_no_serving_dequantizer` pins that.
    for &(t, name) in BASIS_AS_STORED {
        assert!(!is_refused_as_stored(t), "{name} is served, not refused");
        if t == peregrine::serve::gguf::GGML_TYPE_Q2_K {
            continue;
        }
        if nous::gpu::simt::Carrier::lattice_of_ggml_type(t).is_some() {
            // Served by the iq4 carrier's lattice rows, not by a dequantizer: the decoder arms
            // stay cfg(test|oracle) and this release-shaped build rightly has none.
            continue;
        }
        let raw = raw_blocks(t);
        let n = if t == GGML_TYPE_Q8_0 {
            // Q8_0 is a 32-weight block, not a 256-weight super-block
            raw.len() / 34 * 32
        } else {
            4 * QK_K
        };
        let v = dequant_raw("t.weight", t, &raw, n)
            .unwrap_or_else(|e| panic!("{name} must decode in a release-shaped build: {e}"));
        assert_eq!(v.len(), n);
        assert!(v.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn q2_k_is_basis_served_but_has_no_serving_dequantizer() {
    // Q2_K is in BASIS_AS_STORED because apeiron's `row_dot_fast` serves it from stored blocks.
    // No as-stored entry needs a Q2_K DECODER, so its arms stay cfg(test|oracle); the dequant
    // entry the chart branch calls therefore cannot decode it in a serving build and refuses by
    // name. Routing Q2_K onto the fast face is the chain's open work, not a basis gap.
    let raw = raw_blocks(peregrine::serve::gguf::GGML_TYPE_Q2_K);
    let held = std::panic::catch_unwind(|| {
        dequant_raw(
            "t.weight",
            peregrine::serve::gguf::GGML_TYPE_Q2_K,
            &raw,
            4 * QK_K,
        )
    });
    let msg = held
        .err()
        .map(|e| {
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    assert!(
        msg.contains("Q2_K") && msg.contains("no Q2_K decoder"),
        "the refusal {msg:?} must name Q2_K"
    );
}

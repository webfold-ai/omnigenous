//! **The REFUSED_AS_STORED lock, pinned in a RELEASE-SHAPED build of the library** (Orca items
//! 523 and 700; the owner law is compile time). An integration test links `peregrine` compiled
//! WITHOUT `cfg(test)` and without the `oracle` feature, exactly as the serving binary does: in
//! that build `dequant_raw` refuses every refused type by name, `dequant_super_block` refuses each
//! super-block one by name at the dequantizer, and the block decoders do not exist (they are
//! `cfg(any(test, feature = "oracle"))`, so they cannot even be named here). The build-level form
//! of the same pin is the release-lib symbol check: `nm` over the release rlib finds none of the
//! refused decoders; the `oracle`-feature build finds them (the one door).

use peregrine::serve::gguf::{
    dequant_raw, dequant_super_block, is_refused_as_stored, super_block_bytes, BASIS_AS_STORED,
    GGML_TYPE_Q8_0, QK_K, REFUSED_AS_STORED,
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
    // The lock is the refused types alone: every type in the basis's as-stored face still
    // decodes in the same build (zeros → zeros, a whole number of blocks).
    for &(t, name) in BASIS_AS_STORED {
        assert!(!is_refused_as_stored(t), "{name} is served, not refused");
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

//! **The IQ4_XS lock, pinned in a RELEASE-SHAPED build of the library** (Orca item 523; the owner
//! law is compile time — PR 104's forward fix G1). An integration test links `peregrine` compiled
//! WITHOUT `cfg(test)` and without the `oracle` feature, exactly as the serving binary does: in
//! that build `dequant_raw` refuses IQ4_XS by name, `dequant_super_block` refuses it by name at the
//! dequantizer, and `dequant_iq4_xs_block` does not exist (it is `cfg(any(test, feature =
//! "oracle"))`, so it cannot even be named here). The build-level form of the same pin is the
//! release-lib symbol check: `nm` over the release rlib finds no IQ4_XS decode symbol.

use peregrine::serve::gguf::{
    dequant_raw, dequant_super_block, GGML_TYPE_IQ4_XS, IQ4_XS_BLOCK_BYTES, QK_K,
};

/// A whole IQ4_XS super-block of zeros: 4 blocks, so `n = 4·QK_K` is a whole number of blocks and
/// only the type can make the call refuse.
fn raw_blocks() -> Vec<u8> {
    vec![0u8; 4 * IQ4_XS_BLOCK_BYTES]
}

#[test]
fn dequant_raw_refuses_iq4_xs_by_name_in_a_release_shaped_build() {
    let raw = raw_blocks();
    let err = dequant_raw("t.weight", GGML_TYPE_IQ4_XS, &raw, 4 * QK_K)
        .err()
        .unwrap_or_else(|| panic!("a release-shaped build must refuse IQ4_XS by name"));
    for needle in ["IQ4_XS", "AS STORED", "no dequantizer"] {
        assert!(
            err.contains(needle),
            "the refusal {err:?} must name {needle:?}"
        );
    }
}

#[test]
fn dequant_super_block_refuses_iq4_xs_by_name_in_a_release_shaped_build() {
    let raw = raw_blocks();
    // the decoder arm is not compiled in this build: the call cannot decode, it refuses
    let held = std::panic::catch_unwind(|| dequant_super_block(GGML_TYPE_IQ4_XS, &raw, 4 * QK_K));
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
        msg.contains("IQ4_XS") && msg.contains("no IQ4_XS decoder"),
        "the refusal {msg:?} must name IQ4_XS"
    );
}

#[test]
fn the_other_super_block_decoders_still_decode_in_a_release_shaped_build() {
    // the lock is IQ4_XS alone: a Q8_0 block decodes in the same build (zeros → zeros, 32 weights)
    let raw = vec![0u8; 34];
    let v = dequant_raw("t.weight", peregrine::serve::gguf::GGML_TYPE_Q8_0, &raw, 32)
        .expect("Q8_0 decodes");
    assert_eq!(v.len(), 32);
    assert!(v.iter().all(|&x| x == 0.0));
}

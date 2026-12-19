//! **The vendored fork's `flash_partial` is RETIRED** (Orca item 703). The copy under
//! `vendor/modelfold` was the pre-apeiron-PR-89 form: 4 `wg_barrier`s and 12,528 bytes against
//! apeiron v0.4.2's 5 and 12,544 (the item 633 determinism fix). The serving chain already
//! dispatches apeiron's builder (`src/serve/gpu.rs`: `use apeiron::gpu::nn::*`), so the only
//! workspace caller of the fork's copy was `basis_identity`'s comparison row.
//!
//! This test is the retirement's source-level half: the basis_identity table lists no fork
//! `flash_partial_bytes`, and the chain's builder resolves to apeiron's surface. The byte half
//! pins apeiron's form at the chain's shape, so a re-pin to a pre-89 apeiron (or the fork row
//! coming back) fails here instead of reading as one more `DIFF` in a table.

use apeiron::gpu::nn::flash_partial_bytes;

const BASIS_IDENTITY: &str = include_str!("../examples/basis_identity.rs");
const GPU_RS: &str = include_str!("../src/serve/gpu.rs");

const OP_CONTROL_BARRIER: u32 = 224;

/// `OpControlBarrier` instructions in a SPIR-V word stream. The stream is walked instruction
/// by instruction (word count in the high 16 bits, opcode in the low 16): scanning every word
/// would count a 224 literal in an operand as a barrier.
fn barrier_count(spirv: &[u8]) -> usize {
    assert_eq!(spirv.len() % 4, 0, "SPIR-V is a word stream");
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let mut n = 0;
    let mut i = 5; // the SPIR-V header is five words
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        assert!(
            wc > 0 && i + wc <= words.len(),
            "malformed instruction at {i}"
        );
        if words[i] & 0xffff == OP_CONTROL_BARRIER {
            n += 1;
        }
        i += wc;
    }
    n
}

#[test]
fn the_basis_identity_table_lists_no_fork_flash_partial() {
    assert!(
        !BASIS_IDENTITY.contains("mnn::flash_partial_bytes"),
        "the table must not carry the fork's flash_partial row (retire, not re-vendor)"
    );
    assert!(
        !BASIS_IDENTITY.contains("\"flash_partial_bytes\""),
        "no flash_partial row at all: the chain carries apeiron's form only"
    );
}

#[test]
fn the_chain_builder_resolves_to_apeiron() {
    assert!(
        GPU_RS.contains("use apeiron::gpu::nn::*;"),
        "the chain must import apeiron's nn surface"
    );
    assert!(
        !GPU_RS.contains("modelfold::simt_nn"),
        "the chain must not reach the vendored fork's nn surface"
    );
    assert!(
        GPU_RS.contains("&flash_partial_bytes("),
        "the chain dispatches flash_partial_bytes"
    );
}

#[test]
fn apeiron_flash_partial_carries_the_item_633_barrier_and_size() {
    // the chain's shape: the row the basis_identity table used to compare
    let b = flash_partial_bytes(16, 2, 256, 4096, 0.125, 4, 64, true, false, false, 16);
    assert_eq!(
        b.len(),
        12_544,
        "apeiron v0.4.2's flash_partial is 12,544 B"
    );
    // 24 OpControlBarrier: 5 explicit wg_barrier, the absmax_reduce_global prologue (1 + its
    // tree_reduce over WG 64 = 7), and two more tree_reduce folds (log2 64 = 6 each) = 5 + 7 + 6
    // + 6. The pre-PR-89 fork form is 23 (4 explicit + the same 7 + 12): the item 633 fix, the
    // red[0]-reuse barrier, is the one-barrier difference.
    assert_eq!(
        barrier_count(&b),
        24,
        "the item 633 red[0]-reuse barrier is carried"
    );
}

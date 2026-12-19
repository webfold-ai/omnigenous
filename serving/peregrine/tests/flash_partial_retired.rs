//! **The vendored fork's `flash_partial` is RETIRED — the path is GONE** (Orca item 703, fix
//! round 1 for G1). The copy under `vendor/modelfold` was the pre-apeiron-PR-89 form: 4
//! `wg_barrier`s and 12,528 bytes against the basis's 5 and 12,544 (apeiron v0.4.2's form, the
//! item 633 determinism fix). The serving chain dispatches the basis's builder (`src/serve/gpu.rs`:
//! `use nous::gpu::nn::*`), and the fork's `flash_partial_module` / `flash_partial_bytes` are now
//! removed from the vendored crate outright, so `modelfold::simt_nn::flash_partial_bytes` is
//! unnameable.
//!
//! Why a source-level grep rather than a compile-fail: stable Rust has no `trybuild`-style
//! harness in this workspace, and a `#[deny(unreachable)]`-style lint cannot prove a public item
//! absent. The compiler loads exactly one module tree for `modelfold::simt_nn` — `lib.rs` says
//! `#[path = "simt_nn/mod.rs"]` — so walking every source file under that directory and
//! rejecting any non-comment line naming `flash_partial` is equivalent to asking the compiler.
//! `vendor/modelfold/src/simt_nn.rs` is a dead sibling (the explicit path means it is never
//! loaded); the test asserts the path declaration and walks only the compiled directory, so a
//! stale copy in dead code cannot mask a live one.
//!
//! The byte half pins the basis's form at the chain's shape, so a re-pin to a pre-89 basis (or a
//! fork copy coming back) fails here instead of reading as one more `DIFF` in a table.

use nous::gpu::nn::flash_partial_bytes;
use std::path::Path;

const BASIS_IDENTITY: &str = include_str!("../examples/basis_identity.rs");
const GPU_RS: &str = include_str!("../src/serve/gpu.rs");
const FORK_LIB: &str = include_str!("../../../vendor/modelfold/src/lib.rs");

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
fn the_vendored_fork_no_longer_names_flash_partial() {
    assert!(
        FORK_LIB.contains("#[path = \"simt_nn/mod.rs\"]"),
        "the compiled simt_nn tree is the directory's mod.rs"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/modelfold/src/simt_nn");
    let mut checked = 0;
    for entry in std::fs::read_dir(&root).expect("the vendored simt_nn directory") {
        let p = entry.expect("a directory entry").path();
        if p.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let src = std::fs::read_to_string(&p).expect("a vendored source file");
        for (n, line) in src.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            assert!(
                !line.contains("flash_partial"),
                "{}:{} still names flash_partial in code: {line}",
                p.display(),
                n + 1
            );
        }
        checked += 1;
    }
    assert!(checked >= 8, "walked only {checked} source files");
}

#[test]
fn the_basis_identity_table_lists_no_fork_flash_partial() {
    assert!(
        !BASIS_IDENTITY.contains("mnn::flash_partial_bytes"),
        "the table must not carry the fork's flash_partial row (retire, not re-vendor)"
    );
    assert!(
        !BASIS_IDENTITY.contains("\"flash_partial_bytes\""),
        "no flash_partial row at all: the chain carries the basis's form only"
    );
}

#[test]
fn the_chain_builder_resolves_to_the_basis() {
    assert!(
        GPU_RS.contains("use nous::gpu::nn::*;"),
        "the chain must import nous's nn surface"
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
fn the_basis_flash_partial_carries_the_item_633_barrier_and_size() {
    // the chain's shape: the row the basis_identity table used to compare
    let b = flash_partial_bytes(16, 2, 256, 4096, 0.125, 4, 64, true, false, false, 16);
    // MEASURED at the item 710 override (the post-split `nous`, the serving-chain re-port on
    // apeiron main): 34,792 B with 24 OpControlBarrier. v0.4.2 was 12,544 B / 24; the pre-PR-89
    // fork form was 12,528 B / 23 (4 explicit barriers). The 24 is the item 633 red[0]-reuse
    // barrier, so a re-pin to a pre-89 basis still fails here rather than reading as a DIFF.
    assert_eq!(
        (b.len(), barrier_count(&b)),
        (34_792, 24),
        "the basis's flash_partial (bytes, OpControlBarrier)"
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

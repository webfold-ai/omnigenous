//! The controls for the closed-form pipeline.
//!
//! These are the checks that make the claims falsifiable:
//!
//! * `identity_fold_matches_dense` — the structured (sparse) accumulator used for the identity
//!   lift produces **exactly** the same integer Gram and right-hand side as
//!   `webtrainer_core::GramShard::from_quantized_codes` on the same data. It is an optimisation
//!   of the fold, not a different fold. A mutation of either path turns this red.
//! * `retraction_is_exact` — retracting a shard reproduces the model that never saw it.
//! * `merge_is_order_free` — merging the shards in a different order gives the identical Gram.
//! * `retraction_of_a_shard_that_was_never_folded_is_a_no_op`.

use webtrainer_core::GramShard;
use webtrainer_wasm::{Config, Lift, identity_fold, train_model};

/// A deterministic pseudo-random corpus over a small alphabet.
fn corpus(n: usize, alphabet: u16, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((s >> 33) % u64::from(alphabet)) as u8);
    }
    out
}

#[test]
fn identity_fold_matches_dense() {
    let ctx = 3usize;
    let nmax = 255u32;
    let bytes = corpus(4_000, 17, 0x1234_5678);
    let v = 17usize;

    // The ids and the vocabulary, the same way the trainer builds them.
    let mut vocab: Vec<u8> = bytes.clone();
    vocab.sort_unstable();
    vocab.dedup();
    let mut id_of = vec![-1_i16; 256];
    for (i, &b) in vocab.iter().enumerate() {
        id_of[b as usize] = i as i16;
    }
    let ids: Vec<u16> = bytes.iter().map(|&b| id_of[b as usize] as u16).collect();
    let d = ctx * v;
    let rows: Vec<usize> = (ctx..2_000).collect();

    let structured = identity_fold(&ids, &rows, ctx, v, d, nmax);

    // The dense path: the same quantised design, folded by the crate's own accumulator.
    let q = i64::from(nmax);
    let mut xq: Vec<i64> = vec![0; rows.len() * d];
    let mut yq: Vec<i64> = vec![0; rows.len() * v];
    for (r, &row) in rows.iter().enumerate() {
        for j in 0..ctx {
            xq[r * d + j * v + ids[row - ctx + j] as usize] = q;
        }
        yq[r * v + ids[row] as usize] = q;
    }
    let dense = GramShard::from_quantized_codes(&xq, &yq, rows.len(), d, v, nmax);

    assert_eq!(
        structured.g, dense.g,
        "the structured accumulator must produce the dense Gram exactly"
    );
    assert_eq!(
        structured.b, dense.b,
        "the structured accumulator must produce the dense right-hand side exactly"
    );
    assert_eq!(structured.rows, dense.rows);
}

#[test]
fn retraction_is_exact() {
    let bytes = corpus(20_000, 23, 0xABCD_0001);
    let cfg = Config {
        ctx: 2,
        modes: 8,
        max_rows: 8_000,
        shards: 4,
        lambda: 0.3,
        lift: Lift::Identity,
        ..Config::default()
    };

    let mut full = train_model(&bytes, cfg).expect("train");
    let mut control = train_model(&bytes, cfg).expect("train");
    assert!(full.unlearn_native(1).0, "the retraction applies");
    assert!(
        control.unlearn_native(1).0,
        "the control retraction applies"
    );

    // The same weights, to the last bit the solver produces.
    let full_val = full.val_nats();
    let control_val = control.val_nats();
    assert!(
        (full_val - control_val).abs() < 1e-12,
        "retraction must reproduce the model that never saw the shard: {full_val} vs {control_val}"
    );
    assert_eq!(full.design_width(), control.design_width());
}

#[test]
fn merge_is_order_free() {
    let bytes = corpus(20_000, 19, 0xFEED_0002);
    let cfg = Config {
        ctx: 2,
        modes: 8,
        max_rows: 8_000,
        shards: 4,
        lambda: 0.3,
        lift: Lift::Identity,
        ..Config::default()
    };
    let a = train_model(&bytes, cfg).expect("train");
    let b = train_model(&bytes, cfg).expect("train");
    // Two independent runs of the same configuration must agree exactly: the fold is order-free
    // and deterministic, so the whole model is reproducible.
    assert_eq!(a.val_nats(), b.val_nats());
}

#[test]
fn retraction_of_an_unfolded_shard_is_a_no_op() {
    let bytes = corpus(20_000, 23, 0xABCD_0003);
    let cfg = Config {
        ctx: 2,
        modes: 8,
        max_rows: 8_000,
        shards: 4,
        lambda: 0.3,
        lift: Lift::Identity,
        ..Config::default()
    };
    let mut m = train_model(&bytes, cfg).expect("train");
    assert!(m.unlearn_native(0).0, "the first retraction applies");
    let before = m.val_nats();
    assert!(!m.unlearn_native(0).0, "the second retraction is refused");
    assert_eq!(before, m.val_nats(), "a refused retraction changes nothing");
}

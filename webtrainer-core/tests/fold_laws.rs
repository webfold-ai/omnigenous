//! The laws the closed-form fold states, as properties.
//!
//! These are the laws the AlgoPerf arm in `mlperf/algoperf/` relies on, and the laws the paper's
//! claims rest on. Each is stated as a property over arbitrary folds, not as an example.
//!
//! - **L1 (sufficient statistic).** The fold of a set of rows is exactly `X_qᵀ X_q` and
//!   `X_qᵀ Y_q` of the *quantized* codes — the fold loses the rows and keeps only what the read
//!   needs.
//! - **L2 (order-free monoid).** Merging shards in any order is bit-identical: `merge` is
//!   commutative and associative on `(G, B, rows)`.
//! - **L3 (exact retraction).** `unfold` is the group inverse of `merge`: a retracted shard leaves
//!   the fold exactly as if it had never been folded.
//! - **L4 (unique ridge minimizer).** `solve_ridge(λ)` returns the minimizer of
//!   `‖X_q W − Y_q‖² + λ‖W‖²` — checked against an independent Gaussian-elimination solve of the
//!   normal equations, not against another copy of the same Cholesky.
//!
//! `proptest` is a dev-dependency: it is the oracle here, not the implementation.

use proptest::prelude::*;

use webtrainer_core::GramShard;

/// A deterministic draw of a fold's raw inputs.
fn draw(seed: u64, rows: usize, d: usize, out_dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = z ^ (z >> 31);
        ((v >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
    };
    let x = (0..rows * d).map(|_| next()).collect();
    let y = (0..rows * out_dim).map(|_| next()).collect();
    (x, y)
}

/// An independent solve of the ridge normal equations by Gaussian elimination with partial
/// pivoting — deliberately *not* a second Cholesky, so L4 compares two different algorithms.
fn reference_ridge_solve(a: &[f64], b: &[f64], d: usize, k: usize) -> Vec<f64> {
    // Solve A X = B for X (d x k) by Gauss-Jordan with partial pivoting.
    let mut m: Vec<Vec<f64>> = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| a[i * d + j])
                .chain((0..k).map(|j| b[i * k + j]))
                .collect()
        })
        .collect();
    for col in 0..d {
        let (pivot, _) = (col..d)
            .map(|r| (r, m[r][col].abs()))
            .max_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
            .expect("non-empty pivot set");
        m.swap(col, pivot);
        let p = m[col][col];
        assert!(p.abs() > 1e-300, "singular normal equations");
        for cell in m[col].iter_mut().skip(col).take(d + k - col) {
            *cell /= p;
        }
        let pivot_row: Vec<f64> = m[col][col..(d + k)].to_vec();
        for (r, row) in m.iter_mut().enumerate().take(d) {
            if r == col {
                continue;
            }
            let f = row[col];
            if f == 0.0 {
                continue;
            }
            let (_, tail) = row.split_at_mut(col);
            for (cell, pivot_cell) in tail.iter_mut().zip(pivot_row.iter()).take(d + k - col) {
                *cell -= f * pivot_cell;
            }
        }
    }
    let mut w = vec![0.0_f64; d * k];
    for i in 0..d {
        for j in 0..k {
            w[i * k + j] = m[i][d + j];
        }
    }
    w
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// L1: the fold is the exact Gram of the quantized codes.
    #[test]
    fn fold_is_the_exact_gram_of_the_quantized_codes(
        rows in 1usize..24,
        d in 1usize..6,
        out_dim in 1usize..4,
        seed in any::<u64>(),
    ) {
        let nmax = 127u32;
        let (x, y) = draw(seed, rows, d, out_dim);
        let shard = GramShard::from_direct_int_grid(&x, &y, rows, d, out_dim, nmax);

        // Recompute the quantized codes independently and their Gram by definition.
        let scale = f64::from(nmax) / 16.0;
        let q = |v: f64| -> i64 {
            let m = (v.abs() * scale).round();
            let m = if m <= 0.0 { 0i64 } else { (m as u32).min(nmax) as i64 };
            if v >= 0.0 { m } else { -m }
        };
        let xq: Vec<i64> = x.iter().map(|&v| q(v)).collect();
        let yq: Vec<i64> = y.iter().map(|&v| q(v)).collect();

        let mut g = vec![0i64; d * d];
        let mut b = vec![0i64; d * out_dim];
        for r in 0..rows {
            for i in 0..d {
                for j in 0..d {
                    g[i * d + j] += xq[r * d + i] * xq[r * d + j];
                }
                for c in 0..out_dim {
                    b[i * out_dim + c] += xq[r * d + i] * yq[r * out_dim + c];
                }
            }
        }
        prop_assert_eq!(&shard.g, &g);
        prop_assert_eq!(&shard.b, &b);
        prop_assert_eq!(shard.rows, rows as u64);
    }

    /// L2: the merge is order-free and commutative.
    #[test]
    fn merge_is_order_free(
        rows_a in 1usize..12,
        rows_b in 1usize..12,
        d in 1usize..5,
        out_dim in 1usize..3,
        seed_a in any::<u64>(),
        seed_b in any::<u64>(),
    ) {
        let nmax = 127u32;
        let (xa, ya) = draw(seed_a, rows_a, d, out_dim);
        let (xb, yb) = draw(seed_b, rows_b, d, out_dim);
        let a = GramShard::from_direct_int_grid(&xa, &ya, rows_a, d, out_dim, nmax);
        let b = GramShard::from_direct_int_grid(&xb, &yb, rows_b, d, out_dim, nmax);

        let mut ab = GramShard::zeros(d, out_dim, nmax);
        ab.merge(&a);
        ab.merge(&b);
        let mut ba = GramShard::zeros(d, out_dim, nmax);
        ba.merge(&b);
        ba.merge(&a);

        prop_assert_eq!(ab, ba);
    }

    /// L3: `unfold` is the exact group inverse of `merge`.
    #[test]
    fn unfold_is_the_exact_inverse_of_merge(
        rows_a in 1usize..12,
        rows_b in 1usize..12,
        rows_c in 1usize..12,
        d in 1usize..5,
        out_dim in 1usize..3,
        seed_a in any::<u64>(),
        seed_b in any::<u64>(),
        seed_c in any::<u64>(),
    ) {
        let nmax = 127u32;
        let (xa, ya) = draw(seed_a, rows_a, d, out_dim);
        let (xb, yb) = draw(seed_b, rows_b, d, out_dim);
        let (xc, yc) = draw(seed_c, rows_c, d, out_dim);
        let a = GramShard::from_direct_int_grid(&xa, &ya, rows_a, d, out_dim, nmax);
        let b = GramShard::from_direct_int_grid(&xb, &yb, rows_b, d, out_dim, nmax);
        let c = GramShard::from_direct_int_grid(&xc, &yc, rows_c, d, out_dim, nmax);

        let mut retracted = GramShard::zeros(d, out_dim, nmax);
        retracted.merge(&a);
        retracted.merge(&b);
        retracted.merge(&c);
        retracted.unfold(&b);

        let mut kept = GramShard::zeros(d, out_dim, nmax);
        kept.merge(&a);
        kept.merge(&c);

        prop_assert_eq!(retracted, kept);
    }

    /// L4: the solve is the ridge minimizer — checked against an independent elimination.
    #[test]
    fn solve_is_the_ridge_minimizer(
        rows in 4usize..24,
        d in 1usize..6,
        out_dim in 1usize..4,
        seed in any::<u64>(),
        lambda in 1e-6f64..1e-2f64,
    ) {
        let nmax = 127u32;
        let (x, y) = draw(seed, rows, d, out_dim);
        let shard = GramShard::from_direct_int_grid(&x, &y, rows, d, out_dim, nmax);
        let w = shard.solve_ridge(lambda);

        let scale = (shard.rows.max(1) as f64) * f64::from(nmax).powi(2);
        let mut a = vec![0.0_f64; d * d];
        for (idx, &v) in shard.g.iter().enumerate() {
            a[idx] = (v as f64) / scale;
        }
        for i in 0..d {
            a[i * d + i] += lambda;
        }
        let mut b = vec![0.0_f64; d * out_dim];
        for (idx, &v) in shard.b.iter().enumerate() {
            b[idx] = (v as f64) / scale;
        }
        let reference = reference_ridge_solve(&a, &b, d, out_dim);

        for (got, want) in w.iter().zip(reference.iter()) {
            prop_assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "ridge solve disagrees with the reference: {got} vs {want}"
            );
        }
    }
}

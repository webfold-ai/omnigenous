//! The direct ternary GEMV over PQ2_0 blocks AS STORED (Orca item 557).
//!
//! A PQ2_0 block is 34 bytes: an fp16 scale `d`, then 32 bytes of 2-bit codes for 128 weights,
//! `w = (q - 1) * d` with `q ∈ {0, 1, 2}` (`q = 3` never occurs in the checkpoint; it is honoured
//! as `2 * d` so the block identity holds on any input). This module never forms a weight. For one
//! output row of input width `k` (a multiple of 128),
//!
//! ```text
//! y[r] = Σ_b d_rb · ( Σ_{i ∈ plus(rb)} x[i] − Σ_{i ∈ minus(rb)} x[i] ),
//! ```
//!
//! reading the codes bit by bit: weight `4m + l` of a block takes bits `2l..2l + 2` of byte `m`,
//! the measured `Q2_0` order that [`crate::serve::gguf::pq2_0_codes`] pins. The only floating
//! value the weights contribute is the block scale, applied once per block to the block's signed
//! partial sum of ACTIVATIONS. Nothing here allocates a dense or differently-quantized weight, at
//! load or at run time, and the release build has no PQ2_0 dequantizer at all
//! (`serve::gguf::dequant_pq2_0` is `#[cfg(test)]`).
//!
//! The PrismML rotation is applied on the same side, to the vector, by
//! [`crate::serve::model::hadamard::HadamardFold::fold_activation`] before this kernel runs, so
//! the stored row `w'` is used exactly as stored: `unfold(w') · x == w' · fold_activation(x)`.
//! This is the CPU reference of the kernel family; the device kernel reads the same bytes with
//! the same code order and must pass the same parity test.

use rayon::prelude::*;

use crate::serve::gguf::{PQ2_0_BLOCK_BYTES, PQ2_0_QK};
use crate::serve::model::f16_to_f32;

/// The raw 2-bit code of weight `i` (`i < 128`) in one block's 32 code bytes.
#[inline(always)]
pub fn pq2_code(qs: &[u8], i: usize) -> u8 {
    (qs[i >> 2] >> (2 * (i & 3))) & 3
}

/// One block's signed partial sum of activations, `Σ_plus x − Σ_minus x`. No weight is formed.
#[inline]
fn block_partial(qs: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for m in 0..32 {
        let byte = qs[m];
        let base = m * 4;
        for l in 0..4 {
            let xi = x[base + l];
            acc += match (byte >> (2 * l)) & 3 {
                0 => -xi,
                2 => xi,
                3 => 2.0 * xi,
                _ => 0.0,
            };
        }
    }
    acc
}

/// Blocks per row for an input width `k`; `k` must be a multiple of 128.
pub fn pq2_blocks_per_row(k: usize) -> usize {
    assert!(
        k.is_multiple_of(PQ2_0_QK),
        "PQ2_0: input width {k} is not a multiple of {PQ2_0_QK}"
    );
    k / PQ2_0_QK
}

/// One output row: `Σ_b d_b · partial_b(x)`, over the row's `k / 128` blocks, in f64.
pub fn pq2_row_dot(row: &[u8], x: &[f32], k: usize) -> f64 {
    let blocks = pq2_blocks_per_row(k);
    debug_assert_eq!(row.len(), blocks * PQ2_0_BLOCK_BYTES);
    let mut acc = 0f64;
    for (b, blk) in row.chunks_exact(PQ2_0_BLOCK_BYTES).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let partial = block_partial(
            &blk[2..PQ2_0_BLOCK_BYTES],
            &x[b * PQ2_0_QK..(b + 1) * PQ2_0_QK],
        );
        acc += f64::from(d) * f64::from(partial);
    }
    acc
}

/// `y[r] = pq2_row_dot(weights row r, x, k)` for every row. `weights` holds the rows' blocks
/// back to back, row-major: `y.len() * k / 128` blocks. The weights are read as stored.
pub fn pq2_gemv(y: &mut [f32], x: &[f32], weights: &[u8], k: usize) {
    let row_bytes = pq2_blocks_per_row(k) * PQ2_0_BLOCK_BYTES;
    assert!(
        weights.len().is_multiple_of(row_bytes) && weights.len() / row_bytes == y.len(),
        "PQ2_0: {} bytes are not {} rows of {k} weights ({row_bytes} bytes per row)",
        weights.len(),
        y.len()
    );
    assert!(
        x.len() >= k,
        "PQ2_0: {} activations for an input width of {k}",
        x.len()
    );
    y.par_iter_mut()
        .zip(weights.par_chunks_exact(row_bytes))
        .for_each(|(yr, row)| *yr = pq2_row_dot(row, x, k) as f32);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::gguf::{Gguf, GGML_TYPE_PQ2_0};
    use crate::serve::model::hadamard::HadamardFold;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed.max(1);
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10_0001) as f64 / 50_000.0 - 1.0
        }
    }

    /// Synthetic blocks: codes in {0, 1, 2}, scale in (0, 1). Returns the raw bytes.
    fn synthetic_rows(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut r = rng(seed);
        let mut raw = vec![0u8; rows * pq2_blocks_per_row(k) * PQ2_0_BLOCK_BYTES];
        let mut o = 0;
        for _ in 0..rows * pq2_blocks_per_row(k) {
            let d = (0.25 + 0.5 * (r() + 1.0) / 2.0) as f32;
            raw[o..o + 2].copy_from_slice(&crate::serve::model::f32_to_f16(d).to_le_bytes());
            for m in 0..32 {
                let mut byte = 0u8;
                for l in 0..4 {
                    byte |= (((r() * 1.5 + 1.5) as u8) & 3) << (2 * l);
                }
                raw[o + 2 + m] = byte;
            }
            o += PQ2_0_BLOCK_BYTES;
        }
        raw
    }

    /// The block identity on synthetic bytes: the direct kernel equals `(q - 1) * d` dotted with
    /// `x`, where the reference is formed in the TEST only (the release build has no dequantizer).
    #[test]
    fn pq2_gemv_matches_the_block_identity() {
        let (rows, k) = (16usize, 256usize);
        let raw = synthetic_rows(rows, k, 5);
        let mut r = rng(9);
        let x: Vec<f32> = (0..k).map(|_| r() as f32).collect();
        // reference: weights formed in the test
        let w = crate::serve::gguf::dequant_pq2_0(&raw, rows * k);
        let mut y = vec![0f32; rows];
        pq2_gemv(&mut y, &x, &raw, k);
        let mut max = 0f64;
        for row in 0..rows {
            let want: f64 = (0..k)
                .map(|i| f64::from(w[row * k + i]) * f64::from(x[i]))
                .sum();
            max = max.max((f64::from(y[row]) - want).abs());
        }
        eprintln!("synthetic PQ2_0 GEMV: max_abs_diff vs (q-1)*d reference = {max:e}");
        assert!(max < 1e-5, "max_abs_diff {max:e}");
    }

    /// The code order the kernel reads is the measured `Q2_0` order.
    #[test]
    fn pq2_code_is_the_measured_order() {
        let mut qs = [0u8; 32];
        qs[0] = 0b11_10_01_00;
        qs[31] = 0b01_00_11_10;
        assert_eq!(pq2_code(&qs, 0), 0);
        assert_eq!(pq2_code(&qs, 1), 1);
        assert_eq!(pq2_code(&qs, 2), 2);
        assert_eq!(pq2_code(&qs, 3), 3);
        assert_eq!(pq2_code(&qs, 124), 2);
        assert_eq!(pq2_code(&qs, 127), 1);
    }

    /// THE single-layer parity (owner lockdown, items 523 and 557): on the official Bonsai GGUF,
    /// one folded linear layer's output under the direct as-stored kernel equals the output under
    /// the test-only un-fold oracle, `max_abs_diff < 1e-3`. Skipped, with a line, when
    /// `BONSAI_GGUF` is unset so the suite stays green off the box.
    #[test]
    fn single_layer_parity_against_the_unfold_oracle() {
        let Ok(path) = std::env::var("BONSAI_GGUF") else {
            eprintln!("BONSAI_GGUF unset: single-layer parity skipped");
            return;
        };
        let g = Gguf::open(&path).expect("open the GGUF");
        let fold = HadamardFold::from_gguf(&g)
            .expect("prism.hadamard contract")
            .expect("a folded (PrismML) GGUF");
        let candidates: Vec<(String, u32, Vec<u64>)> = fold
            .names
            .iter()
            .filter_map(|n| {
                g.tensor(n)
                    .map(|t| (n.clone(), t.ggml_type, t.dims.clone()))
            })
            .collect();
        let pq2: Vec<&(String, u32, Vec<u64>)> = candidates
            .iter()
            .filter(|(_, ty, _)| *ty == GGML_TYPE_PQ2_0)
            .collect();
        let (name, t) = fold
            .names
            .iter()
            .filter_map(|n| g.tensor(n).map(|t| (n.as_str(), t)))
            .find(|(n, t)| {
                t.ggml_type == GGML_TYPE_PQ2_0
                    && t.dims.len() == 2
                    && (t.dims[0] as usize).is_multiple_of(fold.block)
                    && !n.contains(".ssm_out.")
                    && t.dims[0] as usize <= 8192
                    && t.dims[1] as usize <= 16384
            })
            .unwrap_or_else(|| {
                for (n, ty, d) in &candidates {
                    eprintln!("folded tensor {n}: type {ty} dims {d:?}");
                }
                panic!(
                    "no plain folded PQ2_0 linear layer found among {} folded names ({} PQ2_0)",
                    candidates.len(),
                    pq2.len()
                )
            });
        let (k, m) = (t.dims[0] as usize, t.dims[1] as usize);
        let raw = g.tensor_bytes(t).expect("tensor bytes");
        assert_eq!(raw.len(), m * pq2_blocks_per_row(k) * PQ2_0_BLOCK_BYTES);
        // the oracle: dequant (test-only) then un-fold (test-only), both f32 as the old path ran
        let mut w = g.dequant(name).expect("test-only dequant");
        fold.unfold(name, &mut w, k, None)
            .expect("test-only un-fold");
        let mut r = rng(2026);
        let x: Vec<f32> = (0..k).map(|_| r() as f32).collect();
        let y_oracle: Vec<f64> = (0..m)
            .map(|row| {
                (0..k)
                    .map(|i| f64::from(w[row * k + i]) * f64::from(x[i]))
                    .sum()
            })
            .collect();
        // the direct path: the fold on the ACTIVATION, then the as-stored kernel
        let mut xf = x.clone();
        fold.fold_activation(name, k, &mut xf, None)
            .expect("fold the activation");
        let mut y_direct = vec![0f32; m];
        pq2_gemv(&mut y_direct, &xf, &raw, k);
        let max_abs_diff = y_oracle
            .iter()
            .zip(&y_direct)
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0f64, f64::max);
        let rms = (y_oracle.iter().map(|v| v * v).sum::<f64>() / m as f64).sqrt();
        eprintln!(
            "PQ2_0 single-layer parity on {name} ({m} x {k}, {} blocks): max_abs_diff = {max_abs_diff:e} against the un-fold oracle, rms of the layer output {rms:e}; bound 1e-3",
            m * pq2_blocks_per_row(k)
        );
        assert!(
            max_abs_diff < 1e-3,
            "{name}: max_abs_diff {max_abs_diff:e} is not under 1e-3"
        );
    }
}

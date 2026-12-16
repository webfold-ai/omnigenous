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
//!
//! ITS ROLE (Orca item 523, the owner's orders e14693 and the apeiron re-base): the serving
//! matmul of the as-stored CPU path is now apeiron's — `apeiron::engine::chart_fold_pq2_row` over
//! the blocks `apeiron::engine::pq2_0_block` reads, one call per 128-weight scale group
//! ([`Pq2AsStored::chart_fold_rows`]), with the activation in a per-call fixed-point chosen so
//! the group term is exact in `i64` (apeiron's fold is a `ZMod (2^64)` identity; the host chooses
//! the scaling and sums the group terms in `i128`). The kernel below (`pq2_gemv`, PR #84) is
//! `#[cfg(test)]`: the single-layer parity control's harness, never a serving step.

use rayon::prelude::*;
use std::sync::Arc;

use crate::serve::gguf::{Gguf, GGML_TYPE_PQ2_0, PQ2_0_BLOCK_BYTES, PQ2_0_QK};
#[cfg(test)]
use crate::serve::model::f16_to_f32;
use crate::serve::model::hadamard::HadamardFold;

/// The raw 2-bit code of weight `i` (`i < 128`) in one block's 32 code bytes.
#[inline(always)]
pub fn pq2_code(qs: &[u8], i: usize) -> u8 {
    (qs[i >> 2] >> (2 * (i & 3))) & 3
}

#[cfg(test)]
/// The sign of every 2-bit code, per byte value and lane: `SIGN[b][l] = ((b >> 2l) & 3) − 1`,
/// the multiplier the kernel applies to the ACTIVATION at weight `4m + l` of byte `m` (`−1`,
/// `0`, `+1`, and `2` for the unused `q = 3`, honoured as the block identity needs). A table of
/// code signs, not of weights: no scale enters it.
#[cfg(test)]
static SIGN: [[f32; 4]; 256] = sign_table();

#[cfg(test)]
const fn sign_table() -> [[f32; 4]; 256] {
    let mut t = [[0f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut l = 0usize;
        while l < 4 {
            t[b][l] = ((b >> (2 * l)) & 3) as f32 - 1.0;
            l += 1;
        }
        b += 1;
    }
    t
}

/// One block's signed partial sum of activations, `Σ_plus x − Σ_minus x`. No weight is formed:
/// the code's sign multiplies the activation, lane by lane (four lanes so the compiler keeps four
/// dependent chains and vectorizes the lane), and the block scale is applied by the caller.
#[inline]
#[cfg(test)]
fn block_partial(qs: &[u8], x: &[f32]) -> f32 {
    let mut a = [0f32; 4];
    for m in 0..32 {
        let s = &SIGN[qs[m] as usize];
        let xb = &x[m * 4..m * 4 + 4];
        for l in 0..4 {
            a[l] += s[l] * xb[l];
        }
    }
    (a[0] + a[1]) + (a[2] + a[3])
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
#[cfg(test)]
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
#[cfg(test)]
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

// ── the face a projection carries when it serves the rotated basis (Orca item 523) ──────────────
//
// The qwen35 forward's every projection is a `cpu_matvec(&Proj, x)`; this is the `Proj` face that
// makes one of them the as-stored path: the fold on the ACTIVATION, then the kernel over the file's
// own blocks. The forward does not change shape — `fold_activation` runs inside the projection.

/// One folded PQ2_0 tensor AS STORED, the serving face of a projection in the rotated basis.
///
/// `raw` is the GGUF tensor's block bytes VERBATIM, row-major: `m` rows of `k / 128` blocks of
/// 34 bytes. A fused projection (`ffn_gate` ++ `ffn_up`, `attn_q` ++ `attn_k` ++ `attn_v`) holds
/// its constituents' bytes back to back, each a whole number of rows, and `names` lists them in
/// that order — every one a folded tensor of the same input width, so one activation fold serves
/// the whole face. `grouped` is the grouped-GDN gather `(head_dim, n_k, rep)` of an `ssm_out` under
/// `prism.hadamard.gdn_v_grouped`, `None` for every other tensor. Nothing here is dequantized,
/// requantized or un-rotated: the device kernel reads the same `raw` with the same code order.
#[derive(Clone, Debug)]
pub struct Pq2AsStored {
    pub raw: Vec<u8>,
    /// The GGUF tensor names whose rows sit in `raw`, in row order.
    pub names: Vec<String>,
    /// The file's `prism.hadamard.*` contract, shared across the model.
    pub fold: Arc<HadamardFold>,
    pub grouped: Option<(usize, usize, usize)>,
    /// Rows (`m`) and input width (`k`); `k` is a multiple of 128.
    pub m: usize,
    pub k: usize,
    /// The largest `|d|` over the face's blocks (the file's f16 scales, read once at load — the
    /// range check the chart fold's exact form needs; no weight value is formed).
    pub max_scale: f32,
}

impl Pq2AsStored {
    /// Read `names` (one or more folded tensors of the SAME input width, in row order) off `g`
    /// and lay them back to back. Refused by name: a tensor that is not PQ2_0, not rank two, whose
    /// input width is not a multiple of 128, that is not in the fold's lists, or whose width
    /// differs from the first's. `grouped` is recorded, validated by the fold at every use.
    pub fn from_gguf(
        g: &Gguf,
        fold: Arc<HadamardFold>,
        names: &[&str],
        grouped: Option<(usize, usize, usize)>,
    ) -> Result<Pq2AsStored, String> {
        assert!(!names.is_empty(), "Pq2AsStored: no tensors");
        let mut k = None;
        let mut m = 0usize;
        let mut raw: Vec<u8> = Vec::new();
        for n in names {
            if !fold.folds(n) {
                return Err(format!(
                    "{n}: not in the prism.hadamard lists — the as-stored face serves folded tensors only"
                ));
            }
            let t = g.tensor(n).ok_or_else(|| format!("{n}: no such tensor"))?;
            if t.ggml_type != GGML_TYPE_PQ2_0 {
                return Err(format!(
                    "{n}: ggml type {} is not PQ2_0 ({GGML_TYPE_PQ2_0}) — the as-stored face reads the ternary blocks",
                    t.ggml_type
                ));
            }
            if t.dims.len() != 2 {
                return Err(format!(
                    "{n}: rank {} — the as-stored face reads matrices",
                    t.dims.len()
                ));
            }
            let (tk, tm) = (t.dims[0] as usize, t.dims[1] as usize);
            if !tk.is_multiple_of(PQ2_0_QK) {
                return Err(format!(
                    "{n}: input width {tk} is not a multiple of {PQ2_0_QK}"
                ));
            }
            match k {
                None => k = Some(tk),
                Some(k0) if k0 != tk => {
                    return Err(format!(
                        "{n}: input width {tk} differs from the face's {k0} — one activation fold serves one width"
                    ));
                }
                Some(_) => {}
            }
            let bytes = g.tensor_bytes(t)?;
            assert_eq!(
                bytes.len(),
                tm * pq2_blocks_per_row(tk) * PQ2_0_BLOCK_BYTES,
                "{n}: block bytes"
            );
            raw.extend_from_slice(&bytes);
            m += tm;
        }
        let k = k.expect("one width");
        let mut max_scale = 0f32;
        for b in raw.chunks_exact(PQ2_0_BLOCK_BYTES) {
            let d = crate::serve::f16_to_f32(u16::from_le_bytes([b[0], b[1]])).abs();
            max_scale = max_scale.max(d);
        }
        Ok(Pq2AsStored {
            raw,
            names: names.iter().map(|s| s.to_string()).collect(),
            fold,
            grouped,
            m,
            k,
            max_scale,
        })
    }

    /// **The serving matmul, apeiron's chart fold:** the fold on the ACTIVATION
    /// ([`Self::fold_activation`], apeiron's `fwht_fixed`), then per 128-weight scale group
    /// `apeiron::engine::chart_fold_pq2_row(group_bytes, x_group, 128)` — `pq2_0_block`'s scale
    /// in Q32.32 times the signed code sum of the group's activations, no weight value formed —
    /// with the group terms summed in `i128` and the result returned as f32.
    ///
    /// The activation's fixed-point is chosen per call so every group term is EXACT in apeiron's
    /// wrapping `i64`: with `s` fractional bits the term `d·Σ(q−1)·x` carries `32 + s` of them, and
    /// `2^(32+s)` times `|d|·2·Σ|x|` over a group (the bound apeiron's fold can reach) must stay
    /// under `2^63`. The code takes `s = ⌊30 − log₂ worst⌋ − 1`, clamped to `8..=24` — one below
    /// the largest `s` the bound allows, so the product sits at or under `2^62` and the fold's
    /// rounding of the activation (each scaled code sum within 128 of the exact one: at most
    /// `2^39·max_scale` after the Q32.32 scale) cannot carry a term over `2^63` either. A face
    /// whose activation range leaves no `s` in `8..=24` is refused by name (a defect to surface,
    /// never a silent wrap).
    pub fn chart_fold_rows(&self, x: &[f32], rows: &[usize]) -> Result<Vec<f32>, String> {
        use apeiron::engine::chart_fold_pq2_row;
        let k = self.k;
        assert!(
            x.len() >= k,
            "chart_fold_rows: activation shorter than the face's width"
        );
        let mut xf = x[..k].to_vec();
        self.fold_activation(&mut xf);
        if xf.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{}: non-finite activation after the fold",
                self.names[0]
            ));
        }
        // the exact-range scaling: the widest term the groups can reach, in value
        let groups = pq2_blocks_per_row(k);
        let mut worst = 0f64;
        for g in 0..groups {
            let sum_abs: f64 = xf[g * PQ2_0_QK..(g + 1) * PQ2_0_QK]
                .iter()
                .map(|v| f64::from(v.abs()))
                .sum();
            worst = worst.max(f64::from(self.max_scale) * 2.0 * sum_abs);
        }
        // 2^(32+s) · worst < 2^62  ⇔  s < 30 − log2(worst)
        let s = if worst > 0.0 {
            let room = 30.0 - worst.log2().floor();
            if room < 8.0 {
                return Err(format!(
                    "{}: activation range leaves no exact fixed-point for apeiron's chart fold (group term bound {worst:.3e})",
                    self.names[0]
                ));
            }
            (room as i32 - 1).clamp(8, 24) as u32
        } else {
            24
        };
        let scale = 2f64.powi(s as i32);
        let xs: Vec<i64> = xf
            .iter()
            .map(|v| (f64::from(*v) * scale).round() as i64)
            .collect();
        let rb = self.row_bytes();
        let frac = 32 + s;
        let y: Vec<f32> = rows
            .par_iter()
            .map(|&r| {
                assert!(
                    r < self.m,
                    "row {r} out of range for a {}-row projection",
                    self.m
                );
                let row = &self.raw[r * rb..(r + 1) * rb];
                let mut sum = 0i128;
                for g in 0..groups {
                    let term = chart_fold_pq2_row(
                        &row[g * PQ2_0_BLOCK_BYTES..(g + 1) * PQ2_0_BLOCK_BYTES],
                        &xs[g * PQ2_0_QK..(g + 1) * PQ2_0_QK],
                        PQ2_0_QK,
                    );
                    sum += i128::from(term);
                }
                (sum as f64 / 2f64.powi(frac as i32)) as f32
            })
            .collect();
        Ok(y)
    }

    /// [`Self::chart_fold_rows`] over every row of the projection.
    pub fn chart_fold_matvec(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let rows: Vec<usize> = (0..self.m).collect();
        self.chart_fold_rows(x, &rows)
    }

    /// Bytes per row (`k / 128` blocks of 34).
    pub fn row_bytes(&self) -> usize {
        pq2_blocks_per_row(self.k) * PQ2_0_BLOCK_BYTES
    }

    /// The fold on the ACTIVATION (`HadamardFold::fold_activation`, the grouped form for an
    /// `ssm_out`), in place on `x[..k]`.
    pub fn fold_activation(&self, x: &mut [f32]) {
        self.fold
            .fold_activation(&self.names[0], self.k, x, self.grouped)
            .unwrap_or_else(|e| panic!("{}: {e}", self.names[0]));
    }
}

/// The as-stored projection through PR #84's kernel: the fold on `x[..k]` (a copy — the
/// caller's activation is not touched, it feeds sibling projections), then [`pq2_gemv`] over the
/// stored blocks. The test harness; the serving matmul is [`Pq2AsStored::chart_fold_matvec`].
#[cfg(test)]
pub fn pq2_matvec(pq: &Pq2AsStored, x: &[f32]) -> Vec<f32> {
    let mut xf = x[..pq.k].to_vec();
    pq.fold_activation(&mut xf);
    let mut y = vec![0f32; pq.m];
    pq2_gemv(&mut y, &xf, &pq.raw, pq.k);
    y
}

/// [`pq2_matvec`] restricted to `rows` of the projection, each the identical
/// [`pq2_row_dot`] the full kernel runs on that row.
#[cfg(test)]
pub fn pq2_rows(pq: &Pq2AsStored, x: &[f32], rows: &[usize]) -> Vec<f32> {
    let mut xf = x[..pq.k].to_vec();
    pq.fold_activation(&mut xf);
    let rb = pq.row_bytes();
    rows.iter()
        .map(|&r| {
            assert!(
                r < pq.m,
                "row {r} out of range for a {}-row projection",
                pq.m
            );
            pq2_row_dot(&pq.raw[r * rb..(r + 1) * rb], &xf, pq.k) as f32
        })
        .collect()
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

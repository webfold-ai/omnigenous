//! The as-stored PQ2_0 chart for apeiron's per-128-scale-group DP4A gemv
//! (`apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_module`), laid out by apeiron itself
//! (`apeiron::engine::pq2_0_chart_layout`) straight off the file's bytes, nothing dequantized.
//!
//! The file stores each row as `k / 128` blocks of 34 bytes — an fp16 scale `d`, then 32 code
//! bytes, weight `4m + l` at bits `2l..2l+2` of byte `m` (`Q2_0`'s order; the measured one, see
//! [`crate::serve::gguf::pq2_0_codes`]). The chart is the pure permutation apeiron's kernel
//! reads: codes k-packed, `W[c·M + r]` the 16 consecutive codes of row `r` at `k = 16c..16c+15`
//! (four file bytes, little-endian), and ONE f16 `d` per (128-weight group, row), two rows per
//! u32 word, byte-copied — `lo = −d` is formed in the kernel, so no second scale word exists and
//! the file's `d` is never requantized. 2.125 bpw: the file's bytes permuted, nothing else; the
//! 27B trunk at ≈ 6.5 GB, the chart that fits an 8 GB card.
//!
//! The reference dots here are the parity control's: [`AsStored::dot_f32`] is the exact float
//! product (ternary weights × float x) and [`AsStored::dot_kernel`] is the arithmetic the kernel
//! performs once the activations are quantized per 32 (int8 codes, a per-sub-block scale, and
//! the sub-block's true float sum for the `lo` term) — the difference between the two is the
//! activation quantization's, and the difference between the kernel and the second is the kernel's.

#[cfg(any(test, feature = "oracle"))]
use rayon::prelude::*;

use apeiron::engine::pq2_0_chart_layout;

use crate::serve::gguf::Gguf;
use crate::serve::gguf::GGML_TYPE_PQ2_0;
use crate::serve::gguf::PQ2_0_QK;

/// Bytes per PQ2_0 block in the file: the fp16 scale, then 32 code bytes.
pub const BLOCK_BYTES: usize = 34;

/// One tensor's chart, as stored.
#[derive(Clone, Debug)]
pub struct AsStored {
    /// `W[c·M + r]`: 16 codes of row `r` at `k = 16c..16c+15` (the file's bytes, permuted).
    pub words: Vec<u32>,
    /// `DM[g·⌈M/2⌉ + r/2]`: the file's f16 `d` of 128-group `g` of row `r` (two rows per word).
    pub dm: Vec<u32>,
    pub m: usize,
    pub k: usize,
    /// The raw tensor bytes, kept for the host reference dots (rows × blocks × 34).
    #[cfg(any(test, feature = "oracle"))]
    pub raw: Vec<u8>,
}

/// [`layout`] applied straight to tensor `name` of `g`: `(words, dm, m, k, device bytes)`. The
/// file's bytes are read once, laid out, and dropped — nothing stays on the host.
pub fn from_gguf_layout(g: &Gguf, name: &str) -> Result<Layout, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("{name}: no such tensor"))?;
    if t.ggml_type != GGML_TYPE_PQ2_0 {
        return Err(format!("{name}: ggml type {} is not PQ2_0", t.ggml_type));
    }
    if t.dims.len() != 2 {
        return Err(format!(
            "{name}: rank {} — the as-stored chart reads matrices",
            t.dims.len()
        ));
    }
    let (k, m) = (t.dims[0] as usize, t.dims[1] as usize);
    if !k.is_multiple_of(PQ2_0_QK) {
        return Err(format!(
            "{name}: input width {k} is not a multiple of {PQ2_0_QK}"
        ));
    }
    let raw = g.tensor_bytes(t)?;
    let (words, dm) = layout(&raw, m, k);
    let bytes = (words.len() + dm.len()) * 4;
    Ok(Layout {
        words,
        dm,
        m,
        k,
        bytes,
    })
}

/// A laid-out tensor: the two device faces, its shape and the bytes the device holds.
pub struct Layout {
    pub words: Vec<u32>,
    pub dm: Vec<u32>,
    pub m: usize,
    pub k: usize,
    pub bytes: usize,
}

/// The device layout of a row-major PQ2_0 tensor (`m` rows of `k` weights, `kb = k/128` groups
/// of 34 bytes each): apeiron's `engine::pq2_0_chart_layout(raw, m, kb)`, verbatim —
///
/// - code words, WORD-MAJOR: `words[c·m + r]` = the file's code bytes `4(c mod 8)..+4` of row
///   `r`'s group `c / 8` (16 weights; weight `4m + l` at bits `2l` of byte `m`) — the kernel
///   reads `W[c·M + r]`;
/// - scale words: `dm[g·⌈m/2⌉ + r/2]` = the file's two f16 scale bytes of group `g`, row `r` in
///   the low (even row) or high (odd row) half — the kernel forms `−d`.
///
/// Nothing is recomputed: every byte of the file lands in exactly one word (the odd row's empty
/// half is zero).
pub fn layout(raw: &[u8], m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    pq2_0_chart_layout(raw, m, k / PQ2_0_QK).unwrap_or_else(|e| panic!("pq2_0_chart_layout: {e:?}"))
}

/// The batch-tiled DP4A kernel's `DM` face for this PQ2_0 chart: one f16 pair `(d, -d)` per
/// 32-block and row (`DM32[b·M + r]`), where the file stores one f16 `d` per 128-group and two
/// rows per word. That kernel's epilogue is `acc += d·(Σ q·xq)·sx + lo·XS`; with `lo = -d` it is
/// exactly the as-stored law `d·Σ(Σ q·xq·sx) − d·Σ XS`, the expression `gemv_dp4a_pq2_module`
/// evaluates over the four sub-blocks of a group. Only the file's scale is read - `-d` is its
/// sign bit - and no weight value is formed.
///
/// `dm` is [`layout`]'s scale face (`(k/128)·⌈m/2⌉` words); the result is
/// `(k/32)·m` words, `m·k/8` bytes: the batch face is 8× the stored scale face, which is why it
/// is a per-projection scratch and not a second chart.
pub fn dm32(dm: &[u32], m: usize, k: usize) -> Vec<u32> {
    let half = m.div_ceil(2);
    let mut out = vec![0u32; (k / 32) * m];
    for g in 0..k / 128 {
        for r in 0..m {
            let w = dm[g * half + r / 2];
            let d16 = (w >> (16 * (r as u32 & 1))) & 0xffff;
            // the sign bit flip is exact negation in f16 (no rounding, no NaN form: `d` is a
            // finite stored scale), so the pair is (d, -d) byte for byte.
            out[(4 * g) * m + r] = (d16 ^ 0x8000) << 16 | d16;
            for j in 1..4 {
                out[(4 * g + j) * m + r] = out[(4 * g) * m + r];
            }
        }
    }
    out
}

impl AsStored {
    /// Lay out tensor `name` of `g` as the device chart AND keep its bytes for the host
    /// references — the oracle's side of the parity control (owner rule e14429: per-weight
    /// floats live only here, under test or the oracle feature). Refused by name: a type other
    /// than PQ2_0, a rank other than two, an input width that is not a multiple of 128, fewer
    /// bytes than the tensor's blocks need.
    #[cfg(any(test, feature = "oracle"))]
    pub fn from_gguf(g: &Gguf, name: &str) -> Result<AsStored, String> {
        let t = g
            .tensor(name)
            .ok_or_else(|| format!("{name}: no such tensor"))?;
        if t.ggml_type != GGML_TYPE_PQ2_0 {
            return Err(format!(
                "{name}: ggml type {} is not PQ2_0 ({GGML_TYPE_PQ2_0}) — the as-stored chart reads PQ2_0 only",
                t.ggml_type
            ));
        }
        if t.dims.len() != 2 {
            return Err(format!(
                "{name}: rank {} — the as-stored chart reads matrices",
                t.dims.len()
            ));
        }
        let (k, m) = (t.dims[0] as usize, t.dims[1] as usize);
        if !k.is_multiple_of(PQ2_0_QK) {
            return Err(format!(
                "{name}: input width {k} is not a multiple of {PQ2_0_QK}"
            ));
        }
        let raw = g.tensor_bytes(t)?;
        let need = m * (k / PQ2_0_QK) * BLOCK_BYTES;
        if raw.len() < need {
            return Err(format!(
                "{name}: {} bytes for a {m}×{k} PQ2_0 tensor, need {need}",
                raw.len()
            ));
        }
        let (words, dm) = layout(&raw, m, k);
        Ok(AsStored {
            words,
            dm,
            m,
            k,
            raw,
        })
    }

    /// Bytes the device holds for this chart (code words + the packed scale words).
    #[cfg(any(test, feature = "oracle"))]
    pub fn device_bytes(&self) -> usize {
        (self.words.len() + self.dm.len()) * 4
    }

    // ── the host references: exact and kernel-arithmetic products from the stored blocks, each
    // forming a weight value — the ORACLE's side of the parity control, never the serving path ──
    #[cfg(any(test, feature = "oracle"))]
    fn blocks_per_row(&self) -> usize {
        self.k / PQ2_0_QK
    }

    /// Row `r`'s block `b`: `(d, the 32 code bytes)`.
    #[cfg(any(test, feature = "oracle"))]
    fn block(&self, r: usize, b: usize) -> (f32, &[u8]) {
        let kb = self.blocks_per_row();
        let o = (r * kb + b) * BLOCK_BYTES;
        let d = crate::serve::f16_to_f32(u16::from_le_bytes([self.raw[o], self.raw[o + 1]]));
        (d, &self.raw[o + 2..o + BLOCK_BYTES])
    }

    /// The exact float product `W·x` for row `r`: ternary weights × float activations, f64 sums.
    #[cfg(any(test, feature = "oracle"))]
    pub fn dot_f32(&self, r: usize, x: &[f32]) -> f64 {
        let mut acc = 0f64;
        for b in 0..self.blocks_per_row() {
            let (d, qs) = self.block(r, b);
            let xb = &x[b * PQ2_0_QK..(b + 1) * PQ2_0_QK];
            let mut s = 0f64;
            for m in 0..32 {
                let byte = qs[m];
                for l in 0..4 {
                    let q = ((byte >> (2 * l)) & 3) as f64 - 1.0;
                    s += q * xb[m * 4 + l] as f64;
                }
            }
            acc += d as f64 * s;
        }
        acc
    }

    /// The arithmetic the kernel performs: per 32-block, int8 activation codes with a per-block
    /// scale `sx = max|x|/127` and the block's true float sum `xs`; `y += d·(sx·(Σ q·xq) − xs)`.
    #[cfg(any(test, feature = "oracle"))]
    pub fn dot_kernel(&self, r: usize, x: &[f32]) -> f64 {
        self.dot_kernel_offset(r, x, 1.0)
    }

    /// [`Self::dot_kernel`] with the offset term scaled by `offset` (1 is the kernel's; 0 and 2
    /// are the two ways a scale-word pairing can be wrong — the self-test reports against all
    /// three so a mismatch names its own cause).
    #[cfg(any(test, feature = "oracle"))]
    pub fn dot_kernel_offset(&self, r: usize, x: &[f32], offset: f64) -> f64 {
        let mut acc = 0f64;
        for b in 0..self.blocks_per_row() {
            let (d, qs) = self.block(r, b);
            for j in 0..4 {
                let xb = &x[b * PQ2_0_QK + j * 32..b * PQ2_0_QK + (j + 1) * 32];
                let sx = xb.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
                let xq: Vec<i32> = xb
                    .iter()
                    .map(|&v| {
                        if sx > 0.0 {
                            (v / sx).round().clamp(-128.0, 127.0) as i32
                        } else {
                            0
                        }
                    })
                    .collect();
                let xs: f64 = xb.iter().map(|&v| v as f64).sum();
                let mut dot = 0i64;
                // the sub-block's 32 weights are its 8 code bytes: weight m·4 + l at bits 2l of byte m
                for m in 0..8 {
                    let byte = qs[j * 8 + m];
                    for l in 0..4 {
                        let q = ((byte >> (2 * l)) & 3) as i64;
                        dot += q * xq[m * 4 + l] as i64;
                    }
                }
                acc += d as f64 * (sx as f64 * dot as f64 - offset * xs);
            }
        }
        acc
    }

    /// The whole product against one activation, both references: `(exact, kernel-arithmetic)`.
    #[cfg(any(test, feature = "oracle"))]
    pub fn matvec_refs(&self, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        assert_eq!(x.len(), self.k, "activation width");
        let ex: Vec<f64> = (0..self.m)
            .into_par_iter()
            .map(|r| self.dot_f32(r, x))
            .collect();
        let ke: Vec<f64> = (0..self.m)
            .into_par_iter()
            .map(|r| self.dot_kernel(r, x))
            .collect();
        (ex, ke)
    }
}

#[cfg(test)]
mod tests {
    const DPW: u32 = 4;
    use super::*;

    fn hand(r: usize, k: usize, raw: &[u8]) -> f64 {
        // Σ over the row of (q−1)·d·x for x = 127 at every fifth weight
        let kb = k / 128;
        let mut acc = 0f64;
        for b in 0..kb {
            let o = (r * kb + b) * BLOCK_BYTES;
            let d = crate::serve::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]])) as f64;
            for i in 0..128 {
                if (b * 128 + i) % 5 == 0 {
                    let byte = raw[o + 2 + i / 4];
                    let q = ((byte >> (2 * (i % 4))) & 3) as f64 - 1.0;
                    acc += q * d * 127.0;
                }
            }
        }
        acc
    }

    /// A synthetic 2×256 tensor (two rows, two blocks each): the scale words are the file's own
    /// f16 `d`s, two per word, the code word at `c` holds the file's code bytes `4c..4c+4`
    /// (weight `4m + l` at bits `2l` of byte `m`), and the two references agree with a hand sum
    /// when the activations sit exactly on the int8 grid (no quantization error to hide behind).
    /// The batch `DM` face is the stored scale face expanded: every 32-block of a 128-group
    /// carries the same `(d, -d)` pair for a row, `-d` is the exact f16 sign flip, and the odd
    /// row reads the high half of the stored word.
    #[test]
    fn the_batch_dm_is_the_stored_scale_expanded_with_its_negation() {
        let (m, k) = (3usize, 256usize);
        let kb = k / 128;
        let mut raw = vec![0u8; m * kb * BLOCK_BYTES];
        // one distinct positive scale per (row, group), exact in f16
        let d: Vec<f32> = (0..m * kb).map(|i| 0.125 * (i % 8 + 1) as f32).collect();
        for r in 0..m {
            for b in 0..kb {
                let o = (r * kb + b) * BLOCK_BYTES;
                raw[o..o + 2]
                    .copy_from_slice(&crate::serve::f32_to_f16(d[r * kb + b]).to_le_bytes());
            }
        }
        let (_, dm) = layout(&raw, m, k);
        let b = dm32(&dm, m, k);
        assert_eq!(b.len(), (k / 32) * m);
        for g in 0..k / 128 {
            for r in 0..m {
                let want = d[r * kb + g];
                for j in 0..4 {
                    let w = b[(4 * g + j) * m + r];
                    let lo = crate::serve::f16_to_f32((w & 0xffff) as u16);
                    let hi = crate::serve::f16_to_f32((w >> 16) as u16);
                    assert_eq!(lo, want, "group {g} row {r} block {j}");
                    assert_eq!(hi, -want, "group {g} row {r} block {j}");
                }
            }
        }
    }

    #[test]
    fn the_chart_is_a_permutation_of_the_file_bytes() {
        let (m, k) = (2usize, 256usize);
        let kb = k / 128;
        let mut raw = vec![0u8; m * kb * BLOCK_BYTES];
        let d = [0.5f32, 0.25, 1.0, 0.75];
        for r in 0..m {
            for b in 0..kb {
                let o = (r * kb + b) * BLOCK_BYTES;
                raw[o..o + 2]
                    .copy_from_slice(&crate::serve::f32_to_f16(d[r * kb + b]).to_le_bytes());
                for c in 0..32 {
                    raw[o + 2 + c] = (r * 7 + b * 3 + c) as u8;
                }
            }
        }
        let (words, dm) = layout(&raw, m, k);
        let ch = AsStored {
            words: words.clone(),
            dm: dm.clone(),
            m,
            k,
            raw: raw.clone(),
        };
        for r in 0..m {
            for b in 0..kb {
                let o = (r * kb + b) * BLOCK_BYTES;
                // the file's own f16 d, two rows per word (even row low, odd row high), one per group
                let word = dm[b * m.div_ceil(2) + r / 2];
                let half = (word >> (16 * (r as u32 & 1))) as u16;
                let dbits = u16::from_le_bytes([raw[o], raw[o + 1]]);
                assert_eq!(half, dbits);
                assert_eq!(crate::serve::f16_to_f32(dbits), d[r * kb + b]);
                for c in 0..8 {
                    // the word the kernel loads for (row r, 32-block j = 2b.., chunk c) is the
                    // file's four code bytes 4c..4c+4 of this block, and nothing else
                    let w = words[(b * 8 + c) * m + r];
                    for j in 0..4 {
                        assert_eq!((w >> (8 * j)) & 0xff, u32::from(raw[o + 2 + c * 4 + j]));
                    }
                }
            }
        }
        let x: Vec<f32> = (0..k)
            .map(|i| if i % 5 == 0 { 127.0 } else { 0.0 })
            .collect();
        let (ex, ke) = ch.matvec_refs(&x);
        for r in 0..m {
            let want = hand(r, k, &raw);
            assert!((ex[r] - want).abs() < 1e-9, "row {r}: {} vs {want}", ex[r]);
            assert!(
                (ke[r] - ex[r]).abs() < 1e-6 * ex[r].abs().max(1.0),
                "row {r}: {} vs {}",
                ke[r],
                ex[r]
            );
        }
    }
}

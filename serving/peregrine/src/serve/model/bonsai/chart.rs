//! The as-stored PQ2_0 chart: a PrismML GGUF tensor's 2-bit ternary blocks laid out for the DP4A
//! gemv WITHOUT being dequantized.
//!
//! The file stores each row as `k / 128` blocks of 34 bytes — an fp16 scale `d`, then 32 code
//! bytes, weight `4m + l` at bits `2l..2l+2` of byte `m` (`Q2_0`'s order; the measured one, see
//! [`crate::serve::gguf::pq2_0_codes`]). The kernel's layout is k-packed: `W[c·M + r]` holds the
//! 16 consecutive codes of row `r` at `k = 16c..16c+15`, which is exactly four consecutive code
//! bytes of that row read little-endian — so the code face is a pure PERMUTATION of the file's
//! bytes. The scale face is the file's own f16 `d`, two per u32 word (the kernel forms `−d`), the kernel's
//! `(d, lo)` pair with `lo = −d`, so `d·q + lo = d·(q − 1)` is the ternary value. 2 bits of codes
//! and its 2 bytes of scale per 128 weights: 2.125 bpw, the whole 27B trunk at ≈ 6.4 GB.
//!
//! The reference dots here are the parity control's: [`AsStored::dot_f32`] is the exact float
//! product (ternary weights × float x) and [`AsStored::dot_kernel`] is the arithmetic the kernel
//! performs once the activations are quantized per 32 (int8 codes, a per-block scale, and the
//! block's true float sum for the `lo` term) — the difference between the two is the activation
//! quantization's, and the difference between the kernel and the second is the kernel's.

use rayon::prelude::*;

use crate::serve::gguf::Gguf;
use crate::serve::gguf::GGML_TYPE_PQ2_0;
use crate::serve::gguf::PQ2_0_QK;
use modelfold::simt_nn::pq2_f32_layout;

/// Bytes per PQ2_0 block in the file: the fp16 scale, then 32 code bytes.
pub const BLOCK_BYTES: usize = 34;

/// Which gemv reads the stored blocks — the same file bytes, two layouts, both permutations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// The DP4A gemv over an int8-quantized activation (ONE pass): the k-packed chart of
    /// [`layout`], the file's f16 scales two per word.
    Int8,
    /// The DP4A gemv over a TWO-pass activation (the int8 chart of `x` and of its residual, two
    /// gemvs summed — 16 effective bits): the same k-packed chart as `Int8`.
    Int8Hl,
    /// The float gemv over the folded activation as it stands: the row-major chart of
    /// [`pq2_f32_layout`] (`gemv_pq2_f32`, the CPU kernel's arithmetic).
    F32,
}

impl Act {
    /// The int8 forms (a quantizer runs in front of the gemv).
    pub fn is_int8(self) -> bool {
        self != Act::F32
    }
}

/// One tensor's chart, as stored.
#[derive(Clone, Debug)]
pub struct AsStored {
    /// `W[c·M + r]`: 16 codes of row `r` at `k = 16c..16c+15` (the file's bytes, permuted).
    pub words: Vec<u32>,
    /// `DM[(b/2)·M + r]`: the file's f16 `d` of 128-block `b` of row `r`, in half `b & 1`.
    pub dm: Vec<u32>,
    pub m: usize,
    pub k: usize,
    /// The raw tensor bytes, kept for the host reference dots (rows × blocks × 34).
    #[cfg(any(test, feature = "oracle"))]
    pub raw: Vec<u8>,
}

/// [`layout`] (`Int8`) or [`pq2_f32_layout`] (`F32`) applied straight to tensor `name` of `g`:
/// `(words, dm, m, k, device bytes)`. The file's bytes are read once, laid out, and dropped —
/// nothing stays on the host.
pub fn from_gguf_layout(g: &Gguf, name: &str, act: Act) -> Result<Layout, String> {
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
    let (words, dm) = match act {
        Act::Int8 | Act::Int8Hl => layout(&raw, m, k),
        Act::F32 => pq2_f32_layout(&raw, m, k),
    };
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

/// The device layout of a row-major PQ2_0 tensor (`m` rows of `k` weights, `kb = k/128` blocks
/// of 34 bytes each), exactly as the gemv indexes them:
///
/// - code words, WORD-MAJOR: `words[(b·8 + c)·m + r]` = the file's code bytes `4c..4c+4` of
///   row `r`'s block `b` (16 weights; weight `4m + l` at bits `2l` of byte `m`) — the kernel reads
///   `W[c·M + r]` so that a warp's rows are contiguous;
/// - scale words: the FILE's own 2-byte f16 scales, two per word — `dm[(b/2)·m + r]` holds block
///   `b`'s `d` in half `b & 1` (the kernel's scale group is four 32-blocks; it forms the offset
///   `−d` itself). 2.125 bpw in all: the file's bytes, permuted, nothing else.
///
/// Nothing is recomputed: every byte of the file lands in exactly one word.
pub fn layout(raw: &[u8], m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let kb = k / PQ2_0_QK;
    let mut words = vec![0u32; (k / 16) * m];
    let mut dm = vec![0u32; kb.div_ceil(2) * m];
    let row_bytes = kb * BLOCK_BYTES;
    words
        .par_chunks_exact_mut(m)
        .enumerate()
        .for_each(|(c, wchunk)| {
            let (b, cc) = (c / 8, c % 8);
            for (r, w) in wchunk.iter_mut().enumerate() {
                let o = r * row_bytes + b * BLOCK_BYTES + 2 + cc * 4;
                *w = u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            }
        });
    dm.par_chunks_exact_mut(m)
        .enumerate()
        .for_each(|(jp, dchunk)| {
            let (b0, b1) = (2 * jp, 2 * jp + 1);
            for (r, w) in dchunk.iter_mut().enumerate() {
                let o0 = r * row_bytes + b0 * BLOCK_BYTES;
                let lo = u16::from_le_bytes([raw[o0], raw[o0 + 1]]);
                let hi = if b1 < kb {
                    let o1 = r * row_bytes + b1 * BLOCK_BYTES;
                    u16::from_le_bytes([raw[o1], raw[o1 + 1]])
                } else {
                    0
                };
                *w = u32::from(lo) | u32::from(hi) << 16;
            }
        });
    (words, dm)
}

impl AsStored {
    /// Lay out tensor `name` of `g` as the device chart AND keep its bytes for the host
    /// references — the oracle's side of the parity control (owner rule e14429: per-weight
    /// floats live only here, under test or the oracle feature).
    #[cfg(any(test, feature = "oracle"))]
    /// Lay out tensor `name` of `g` as the device chart. Refused by name: a type other than
    /// PQ2_0, a rank other than two, an input width that is not a multiple of 128.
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
    fn block(&self, r: usize, b: usize) -> (f32, &[u8]) {
        let kb = self.blocks_per_row();
        let o = (r * kb + b) * BLOCK_BYTES;
        let d = crate::serve::f16_to_f32(u16::from_le_bytes([self.raw[o], self.raw[o + 1]]));
        (d, &self.raw[o + 2..o + BLOCK_BYTES])
    }

    /// The exact float product `W·x` for row `r`: ternary weights × float activations, f64 sums.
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
    pub fn dot_kernel(&self, r: usize, x: &[f32]) -> f64 {
        self.dot_kernel_offset(r, x, 1.0)
    }

    /// [`Self::dot_kernel`] with the offset term scaled by `offset` (1 is the kernel's; 0 and 2
    /// are the two ways a scale-word pairing can be wrong — the self-test reports against all
    /// three so a mismatch names its own cause).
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
                // the file's own f16 d, in half b & 1 of word b >> 1
                let word = dm[(b / 2) * m + r];
                let half = (word >> (16 * (b as u32 & 1))) as u16;
                let dbits = u16::from_le_bytes([raw[o], raw[o + 1]]);
                assert_eq!(half, dbits);
                assert_eq!(crate::serve::f16_to_f32(half), d[r * kb + b]);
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

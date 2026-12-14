//! The Omnigenous `Carrier::Q4` chart at the BLOCK level: the pack, the reference dequant and the
//! CPU row face, with no model attached.
//!
//! The encoding is the one `pack_proj_for`'s chart path emits (model/pack.rs), transcribed so a
//! converter can stream it tensor by tensor and row chunk by row chunk:
//!
//! * per **32-weight block along k**: `lo = min(block)`, `hi = max(block)`, `d = (hi − lo) / 15`
//!   (a flat block keeps `d = 1`), both rounded to f16 (`d16`, `lo16`); code
//!   `q = clamp(round((w − lo) / d), 0, 15)` against the UNROUNDED pair, exactly as the packer
//!   does; the kernel reconstructs `w = d16·q + lo16`.
//! * **words** (the device face) are COLUMN-major over rows: `words[(kk / 8) · m + r]`, nibble
//!   `kk % 8` = the code of weight `kk` in row `r` — 8 codes per u32, 4 words per block.
//! * **dm** is one u32 per (block, row): `dm[b · m + r] = f16(d16) | f16(lo16) << 16`.
//! * the **CPU row face** (`rowq`, `dfr`, `lofr`) is the row-major repack `row_chart_of` makes of
//!   those two: `rowq[r·k/2 + b·16 + j] = q(b·32 + j) | q(b·32 + 16 + j) << 4`, and the f16 bits of
//!   the same two scales — what `row_dot_q4_avx2` streams.
//!
//! 5.0 bits per weight: 4 of code and 1.0 of scale (two f16 per 32). No float mirror anywhere.

use std::os::unix::fs::FileExt;

use super::super::{f16_to_f32, f32_to_f16, Proj};

/// Weights per chart block (the existing kernels' geometry).
pub const BLOCK: usize = 32;
/// Code words per block (32 codes, 8 per u32).
const WORDS_PER_BLOCK: usize = 4;
/// Codes per u32.
pub const PACK: usize = 8;

/// The smallest positive f16 (a subnormal): the step a block whose range is below f16
/// resolution keeps, so it still reconstructs to its own (tiny) values.
pub const F16_MIN_STEP: f32 = 1.0 / 16_777_216.0;

/// `(dm word, lo, d)` for one 32-weight block — the packer's arithmetic, bit for bit, with one
/// deliberate difference: where the packer replaces a step that rounded to f16 zero by a UNIT
/// step (which reconstructs such a block as values up to 15 — garbage), this keeps the smallest
/// f16 subnormal. The checkpoint has dead expert rows with ranges down to 1e-12 (layer 37
/// expert 6: 17,649 such blocks of 262,144), and the unit-step rule failed the layout check on
/// exactly that tensor; with the subnormal step those blocks reconstruct within 1e-6.
#[inline]
pub fn block_params(vals: &[f32]) -> (u32, f32, f32) {
    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = if hi > lo { (hi - lo) / 15.0 } else { 1.0 };
    let mut d16 = f16_to_f32(f32_to_f16(d));
    if d16 == 0.0 {
        d16 = F16_MIN_STEP;
    }
    let lo16 = f16_to_f32(f32_to_f16(lo));
    (
        (f32_to_f16(d16) as u32) | ((f32_to_f16(lo16) as u32) << 16),
        lo,
        d,
    )
}

/// One packed code for a weight against the unrounded `(lo, d)`.
#[inline]
pub fn code_of(v: f32, lo: f32, d: f32) -> u32 {
    (((v - lo) / d).round() as i64).clamp(0, 15) as u32
}

/// The code of weight `kk` in row `r` of a column-major chart.
#[inline]
pub fn code_at(words: &[u32], m: usize, r: usize, kk: usize) -> u32 {
    (words[(kk / PACK) * m + r] >> ((kk % PACK) * 4)) & 0xF
}

/// `(d16, lo16)` of block `b` in row `r`.
#[inline]
pub fn scales_at(dm: &[u32], m: usize, r: usize, b: usize) -> (f32, f32) {
    let w = dm[b * m + r];
    (f16_to_f32(w as u16), f16_to_f32((w >> 16) as u16))
}

/// A packed row chunk: `n` rows from `r0`, ROW-major WITHIN the chunk (`words[i·k/8 + c]`,
/// `dm[i·blocks + b]`) — the layout the row-parallel pack produces. The file's chart is
/// column-major over all `m` rows; [`write_chunk`] performs that gather per column segment.
pub struct Q4Chunk {
    pub words: Vec<u32>,
    pub dm: Vec<u32>,
    pub r0: usize,
    pub n: usize,
}

/// Pack rows `r0..r0+n` of an `m × k` matrix whose row `r` is produced by `row(r, out)`.
///
/// Row-parallel (rayon): every row owns its `words` slice and its `dm` slice, so the rows are
/// disjoint and order-free. `k` must be a whole number of blocks — a chart carrier's own
/// requirement, refused here by name rather than mis-packed.
pub fn pack_chunk(
    m: usize,
    k: usize,
    r0: usize,
    n: usize,
    row: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> Q4Chunk {
    assert!(
        k.is_multiple_of(BLOCK),
        "Q4 chart needs k % 32 == 0 (k={k})"
    );
    assert!(r0 + n <= m, "chunk {r0}..{} past {m} rows", r0 + n);
    let blocks = k / BLOCK;
    let mut words = vec![0u32; (k / PACK) * n];
    let mut dm = vec![0u32; blocks * n];
    use rayon::prelude::*;
    words
        .par_chunks_mut(k / PACK)
        .zip(dm.par_chunks_mut(blocks))
        .enumerate()
        .for_each_init(
            || vec![0f32; k],
            |buf, (i, (wrow, drow))| {
                row(r0 + i, buf);
                for b in 0..blocks {
                    let vals = &buf[b * BLOCK..b * BLOCK + BLOCK];
                    let (dmw, lo, d) = block_params(vals);
                    drow[b] = dmw;
                    for (j, &v) in vals.iter().enumerate() {
                        let kk = b * BLOCK + j;
                        let q = code_of(v, lo, d);
                        wrow[kk / PACK] |= q << ((kk % PACK) * 4);
                    }
                }
            },
        );
    Q4Chunk { words, dm, r0, n }
}

impl Q4Chunk {
    /// Write this chunk's two faces into the column-major chart regions of a file: every column
    /// `c` of the code face lands at `words_off + (c·m + r0)·4`, every scale column `b` at
    /// `dm_off + (b·m + r0)·4`. 2·(k/32) positioned writes of `n` u32 each.
    pub fn write_chunk(
        &self,
        f: &std::fs::File,
        m: usize,
        k: usize,
        words_off: u64,
        dm_off: u64,
    ) -> std::io::Result<()> {
        let (n, blocks) = (self.n, k / BLOCK);
        let cw = k / PACK;
        let col = |src: &[u32], stride: usize, c: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 4);
            for i in 0..n {
                v.extend_from_slice(&src[i * stride + c].to_le_bytes());
            }
            v
        };
        for c in 0..cw {
            let b = col(&self.words, cw, c);
            f.write_all_at(&b, words_off + ((c * m + self.r0) * 4) as u64)?;
        }
        for b in 0..blocks {
            let bytes = col(&self.dm, blocks, b);
            f.write_all_at(&bytes, dm_off + ((b * m + self.r0) * 4) as u64)?;
        }
        Ok(())
    }
}

/// Reference dequant of one row: `w = d16·q + lo16`, straight off the two faces.
pub fn dequant_row(words: &[u32], dm: &[u32], m: usize, k: usize, r: usize, out: &mut [f32]) {
    assert_eq!(out.len(), k, "dequant_row: out must be one row of k");
    for b in 0..k / BLOCK {
        let (d, lo) = scales_at(dm, m, r, b);
        for j in 0..BLOCK {
            let kk = b * BLOCK + j;
            out[kk] = d * code_at(words, m, r, kk) as f32 + lo;
        }
    }
}

/// The CPU row face of a column-major chart — `row_chart_of` for Q4, row-parallel, into a `Proj`
/// whose device face is left EMPTY (the chart lives in the file; the host serves on this face).
pub fn cpu_face(words: &[u32], dm: &[u32], m: usize, k: usize) -> Proj {
    assert!(
        words.len() == m * k / PACK && k.is_multiple_of(BLOCK),
        "Q4 chart is {} words, expected m·k/8 = {} (k={k})",
        words.len(),
        m * k / PACK
    );
    assert_eq!(dm.len(), m * (k / BLOCK), "Q4 chart dm length");
    let blocks = k / BLOCK;
    let mut rowq = vec![0u8; m * k / 2];
    let mut dfr = vec![0u16; m * blocks];
    let mut lofr = vec![0u16; m * blocks];
    use rayon::prelude::*;
    rowq.par_chunks_mut(k / 2)
        .zip(dfr.par_chunks_mut(blocks))
        .zip(lofr.par_chunks_mut(blocks))
        .enumerate()
        .for_each(|(rr, ((rq, df), lf))| {
            for b in 0..blocks {
                let w = dm[b * m + rr];
                df[b] = (w & 0xffff) as u16;
                lf[b] = (w >> 16) as u16;
                for j in 0..16 {
                    let get = |kk: usize| code_at(words, m, rr, kk) as u8;
                    rq[b * 16 + j] = get(b * BLOCK + j) | (get(b * BLOCK + 16 + j) << 4);
                }
            }
        });
    let mut p = Proj::empty();
    p.rowq = rowq;
    p.dfr = dfr;
    p.lofr = lofr;
    p.m = m;
    p.k = k;
    p
}

/**
 * Reference dequant of one row off the CPU row face (`rowq` + `dfr`/`lofr`).
 */
pub fn dequant_row_cpu(p: &Proj, r: usize, out: &mut [f32]) {
    let k = p.k;
    assert_eq!(out.len(), k, "dequant_row_cpu: out must be one row of k");
    assert!(
        !p.rowq.is_empty() && p.dfr.len() == p.lofr.len(),
        "no CPU row face"
    );
    let blocks = k / BLOCK;
    let half = k / 2;
    for b in 0..blocks {
        let d = f16_to_f32(p.dfr[r * blocks + b]);
        let lo = f16_to_f32(p.lofr[r * blocks + b]);
        let row = &p.rowq[r * half + b * 16..r * half + b * 16 + 16];
        for j in 0..16 {
            out[b * BLOCK + j] = d * (row[j] & 0xF) as f32 + lo;
            out[b * BLOCK + 16 + j] = d * (row[j] >> 4) as f32 + lo;
        }
    }
}

/// The bytes a chart of this shape occupies on the device: code words plus `dm`.
pub fn chart_bytes(m: usize, k: usize) -> usize {
    (m * k / PACK + m * (k / BLOCK)) * 4
}

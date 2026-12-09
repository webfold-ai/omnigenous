//! Extended algebra-lane measurements on the real Qwen4-35B-A3B weights (arch `qwen4exp`).
//!
//! Three measurements that `algebra_lane_test` (PR #56) did not make, each against a matched
//! Gaussian control and each stating its own floor. Weights only: no token is run, so every
//! "energy" here is a weight energy — the squared norm of a weight row, of a tile, or of a sum or
//! difference of two expert matrices — never an activation.
//!
//! 1. **Block-circulant energy check** ([`circulant_scan`], [`bccb_scan`]). Every expert matrix is
//!    tiled into `k x k` blocks and each tile is projected onto the nearest circulant matrix by
//!    diagonal averaging; residual energy over total energy. A two-level block-circulant (BCCB)
//!    projection — invariant under the block-cyclic and the in-block cyclic shift jointly, the
//!    matrices the 2-D DFT diagonalises — is applied to the leading `256 x 256` block. White noise
//!    keeps `1/k` (tile) or `1/(n1*n2)` (BCCB) of its energy under those projections; the control
//!    measures that floor beside the real weights.
//! 2. **Expert-pair difference-lane energy** ([`pair_series`]). Two whole experts are the slots of
//!    a hyperbolic cell: `U = W_i + s*W_j`, `L = W_i - s*W_j`,
//!    `E_lower = |L|^2 / (|U|^2 + |L|^2)`. Natural adjacent pairs `(2k, 2k+1)`, greedy cosine
//!    pairs over the `256 x 256` expert Gram, and signed greedy pairs, for every trunk layer and
//!    kind, with the per-pair std and the standard error of each series.
//! 3. **Non-DeltaNet attention geometry and RoPE frequency bands** ([`rope_band_audit`]). The
//!    exact `qwen4exp` metadata and the attention / sparse-indexer tensors of every full-attention
//!    layer (names, dims, ggml types); then, for `attn_q`, `attn_k`, `indexer.q_proj`,
//!    `indexer.k_proj` and the q/k norm gains, the weight-row energy per rotary pair `j`
//!    (pair `j` is dims `j` and `j + rope_dims/2`, frequency `theta^(-2j/rope_dims)`, so `j = 0`
//!    is the fastest rotation), split into the high- and low-frequency halves, with the unrotated
//!    (NoPE) tail per dimension beside it.
//!
//! The file is the DISTINCT Qwen4-35B-A3B. The binary refuses a path naming Qwen3 (exit 64) and a
//! file whose architecture is not `qwen4exp` (exit 66); `bench/results/algebra-lane/
//! box-run-qwen4-extended.sh` adds the Qwen3.6 digest refusal (exit 65).
//!
//! ```sh
//! cargo test -p peregrine --example algebra_extended_qwen4
//! cargo run --release -p peregrine --example algebra_extended_qwen4 -- \
//!   --gguf /mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
//! ```

use apeiron::format::quant as aq;
use peregrine::serve::gguf::{dequant_raw, ggml_type_name, Gguf, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

const DEFAULT_SEED: u64 = 0x517c_c1b7_2722_0a95;
/// A path that names Qwen3 — the one substitution the owner ruled out.
const EXIT_QWEN3_PATH: i32 = 64;
/// A file whose architecture is not `qwen4exp`.
const EXIT_WRONG_ARCH: i32 = 66;

/// Tile widths of the per-tile circulant projection, each matched to a dimension of this file
/// (the metadata keys each equals are printed at run time by [`tile_width_matches`]): 32 is the
/// Q8_0 block the attention projections are stored in and `B_w = 32` of the PR #56 receipt, 64 is
/// `rope.dimension_count` and apeiron's `engine::mixer::CHUNK_MAX`, 128 is `ssm.state_size`,
/// `attention.indexer.key_length` and `embedding_length_per_layer_input`, 256 is
/// `attention.key_length` (the head width), the QK_K super-block and `B_w = 256` of the PR #56
/// receipt.
const TILE_KS: [usize; 4] = [32, 64, 128, 256];
/// `(block count, block width)` of the two-level BCCB projections, on a `BCCB_BLOCK`-square block.
const BCCB_SHAPES: [(usize, usize); 2] = [(2, 128), (4, 64)];
const BCCB_BLOCK: usize = 256;

// ── accumulators ───────────────────────────────────────────────────────────────────────────────

/// One series of `num/den` ratios: the pooled ratio `sum num / sum den`, the per-item mean, std,
/// min and max, and the standard error `std/sqrt(n)` — the detection floor each series reports.
#[derive(Clone, Debug)]
struct Series {
    n: u64,
    sum_num: f64,
    sum_den: f64,
    sum_r: f64,
    sum_r2: f64,
    min: f64,
    max: f64,
}

impl Series {
    fn new() -> Self {
        Self {
            n: 0,
            sum_num: 0.0,
            sum_den: 0.0,
            sum_r: 0.0,
            sum_r2: 0.0,
            min: f64::INFINITY,
            max: 0.0,
        }
    }

    fn push(&mut self, num: f64, den: f64) {
        if den <= 0.0 || den.is_nan() {
            return;
        }
        let r = num / den;
        self.n += 1;
        self.sum_num += num;
        self.sum_den += den;
        self.sum_r += r;
        self.sum_r2 += r * r;
        self.min = self.min.min(r);
        self.max = self.max.max(r);
    }

    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.sum_num += o.sum_num;
        self.sum_den += o.sum_den;
        self.sum_r += o.sum_r;
        self.sum_r2 += o.sum_r2;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
    }

    fn pooled(&self) -> f64 {
        if self.sum_den > 0.0 {
            self.sum_num / self.sum_den
        } else {
            0.0
        }
    }

    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_r / self.n as f64
        }
    }

    fn std(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let m = self.mean();
        (self.sum_r2 / self.n as f64 - m * m).max(0.0).sqrt()
    }

    /// The standard error of the mean: the floor a series can resolve, read off its own spread.
    fn sem(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.std() / (self.n as f64).sqrt()
        }
    }
}

/// Per-tile (and BCCB) projection results of one matrix or one pooled set of matrices.
#[derive(Clone, Debug)]
struct CircSeries {
    /// Per tile width, in `TILE_KS` order: residual energy over total energy, one item per matrix.
    tiles: Vec<Series>,
    /// Per `(n1, n2)` in `BCCB_SHAPES` order: the same for the two-level projection.
    bccb: Vec<Series>,
}

impl CircSeries {
    fn new() -> Self {
        Self {
            tiles: TILE_KS.iter().map(|_| Series::new()).collect(),
            bccb: BCCB_SHAPES.iter().map(|_| Series::new()).collect(),
        }
    }

    fn merge(&mut self, o: &Self) {
        for (a, b) in self.tiles.iter_mut().zip(&o.tiles) {
            a.merge(b);
        }
        for (a, b) in self.bccb.iter_mut().zip(&o.bccb) {
            a.merge(b);
        }
    }
}

/// One pairing of a series of expert matrices (or one Gaussian replicate): `E_lower` per pair, the
/// pooled `|L|/|U|`, the mean cosine of the paired experts and the share of `s = -1` signs.
#[derive(Clone, Debug)]
struct PairSeries {
    e: Series,
    sum_u: f64,
    sum_l: f64,
    cos_sum: f64,
    cos_abs_sum: f64,
    pairs: u64,
    neg: u64,
}

impl PairSeries {
    fn new() -> Self {
        Self {
            e: Series::new(),
            sum_u: 0.0,
            sum_l: 0.0,
            cos_sum: 0.0,
            cos_abs_sum: 0.0,
            pairs: 0,
            neg: 0,
        }
    }

    fn push(&mut self, u_sq: f64, l_sq: f64, cos: f64, s: f64) {
        self.e.push(l_sq, u_sq + l_sq);
        self.sum_u += u_sq;
        self.sum_l += l_sq;
        self.cos_sum += cos;
        self.cos_abs_sum += cos.abs();
        self.pairs += 1;
        if s < 0.0 {
            self.neg += 1;
        }
    }

    fn merge(&mut self, o: &Self) {
        self.e.merge(&o.e);
        self.sum_u += o.sum_u;
        self.sum_l += o.sum_l;
        self.cos_sum += o.cos_sum;
        self.cos_abs_sum += o.cos_abs_sum;
        self.pairs += o.pairs;
        self.neg += o.neg;
    }

    fn l_over_u(&self) -> f64 {
        if self.sum_u > 0.0 {
            (self.sum_l / self.sum_u).sqrt()
        } else {
            0.0
        }
    }

    fn mean_cos(&self) -> f64 {
        if self.pairs == 0 {
            0.0
        } else {
            self.cos_sum / self.pairs as f64
        }
    }

    fn neg_frac(&self) -> f64 {
        if self.pairs == 0 {
            0.0
        } else {
            self.neg as f64 / self.pairs as f64
        }
    }
}

// ── random ─────────────────────────────────────────────────────────────────────────────────────

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) + 1;
        (u as f64) / ((1u64 << 53) as f64)
    }

    fn fill_gaussian(&mut self, out: &mut [f32]) {
        let mut i = 0usize;
        while i < out.len() {
            let u1 = self.next_open01().max(1e-15);
            let u2 = self.next_open01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out[i] = (r * theta.cos()) as f32;
            if i + 1 < out.len() {
                out[i + 1] = (r * theta.sin()) as f32;
            }
            i += 2;
        }
    }
}

fn gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; len];
    SplitMix64::new(seed).fill_gaussian(&mut v);
    v
}

// ── GGUF reads ─────────────────────────────────────────────────────────────────────────────────

/// Dequantize an expert slab `[elem_off, elem_off + n_elem)` through apeiron for `Q4_K`/`Q6_K`
/// and `peregrine::serve::gguf::dequant_raw` for every other type — the split `algebra_lane_test`
/// uses, so the two examples read the same bytes to the same f32.
fn dequant_slab(g: &Gguf, name: &str, elem_off: u64, n_elem: u64) -> Result<Vec<f32>, String> {
    let (ggml_type, raw) = g.raw_range(name, elem_off, n_elem)?;
    let n = usize::try_from(n_elem).map_err(|_| String::from("n_elem overflow"))?;
    match ggml_type {
        GGML_TYPE_Q4_K | GGML_TYPE_Q6_K => {
            if !n.is_multiple_of(aq::QK_K) {
                return Err(format!("{name}: len {n} not a multiple of 256"));
            }
            let q6 = ggml_type == GGML_TYPE_Q6_K;
            let block_bytes = if q6 {
                aq::Q6_K_BLOCK_BYTES
            } else {
                aq::Q4_K_BLOCK_BYTES
            };
            let mut out = vec![0.0f32; n];
            let mut blk_out = [0.0f32; aq::QK_K];
            for b in 0..(n / aq::QK_K) {
                let off = b * block_bytes;
                let res = if q6 {
                    aq::dequant_q6_k_block(&raw[off..off + block_bytes], &mut blk_out)
                } else {
                    aq::dequant_q4_k_block(&raw[off..off + block_bytes], &mut blk_out)
                };
                res.map_err(|e| format!("{name}: apeiron: {e}"))?;
                out[b * aq::QK_K..(b + 1) * aq::QK_K].copy_from_slice(&blk_out);
            }
            Ok(out)
        }
        _ => dequant_raw(name, ggml_type, &raw, n),
    }
}

/// Dequantize one whole tensor (the attention and indexer projections are a few MB each).
fn dequant_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    let raw = g.tensor_bytes(t)?;
    let n = usize::try_from(t.n_elements()).map_err(|_| String::from("n_elem overflow"))?;
    dequant_raw(name, t.ggml_type, &raw, n)
}

// ── (1) block-circulant energy ─────────────────────────────────────────────────────────────────

/// Diagonal-average one `k x k` tile at `(r0, c0)` of a row-major matrix of width `cols` onto the
/// nearest circulant matrix: `C[i][j] = mean of the tile over its (j - i) mod k diagonal`. The
/// circulant matrices are the span of the orthogonal cyclic shifts, so this average IS the
/// orthogonal projection and `residual = total - kept` is exact. Returns `(total, residual)`.
fn tile_residual(
    w: &[f32],
    cols: usize,
    r0: usize,
    c0: usize,
    k: usize,
    diag: &mut [f64],
) -> (f64, f64) {
    diag[..k].fill(0.0);
    let mut total = 0.0f64;
    for i in 0..k {
        let row = &w[(r0 + i) * cols + c0..(r0 + i) * cols + c0 + k];
        for (j, &v) in row.iter().enumerate() {
            let x = f64::from(v);
            total += x * x;
            diag[(j + k - i) % k] += x;
        }
    }
    let kept = diag[..k].iter().map(|d| d * d).sum::<f64>() / k as f64;
    (total, (total - kept).max(0.0))
}

/// The two-level projection of the leading `n1*n2`-square block: invariant under the block-cyclic
/// shift and the in-block cyclic shift applied JOINTLY to rows and columns, i.e. a block-circulant
/// matrix with circulant blocks (BCCB). The orbits of that action are the classes
/// `(i - j) in Z_n1 x Z_n2`, `n = n1*n2` orbits of `n` entries, so the orbit average is the
/// orthogonal projection and white noise keeps `1/n` of its energy. Returns `(total, residual)`.
fn bccb_residual(w: &[f32], cols: usize, n1: usize, n2: usize, class: &mut [f64]) -> (f64, f64) {
    let n = n1 * n2;
    class[..n].fill(0.0);
    let mut total = 0.0f64;
    for i in 0..n {
        let (ia, ib) = (i / n2, i % n2);
        let row = &w[i * cols..i * cols + n];
        for (j, &v) in row.iter().enumerate() {
            let (ja, jb) = (j / n2, j % n2);
            let x = f64::from(v);
            total += x * x;
            class[((ia + n1 - ja) % n1) * n2 + (ib + n2 - jb) % n2] += x;
        }
    }
    let kept = class[..n].iter().map(|c| c * c).sum::<f64>() / n as f64;
    (total, (total - kept).max(0.0))
}

/// Every tile of every width in `TILE_KS` that divides the matrix, plus the BCCB projections of its
/// leading `BCCB_BLOCK`-square block. One `push` per (matrix, width): the matrix's residual over
/// its total energy.
fn circulant_scan(
    w: &[f32],
    rows: usize,
    cols: usize,
    out: &mut CircSeries,
    diag: &mut [f64],
    class: &mut [f64],
) {
    for (ki, &k) in TILE_KS.iter().enumerate() {
        if !rows.is_multiple_of(k) || !cols.is_multiple_of(k) {
            continue;
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for r0 in (0..rows).step_by(k) {
            for c0 in (0..cols).step_by(k) {
                let (t, r) = tile_residual(w, cols, r0, c0, k, diag);
                den += t;
                num += r;
            }
        }
        out.tiles[ki].push(num, den);
    }
    if rows < BCCB_BLOCK || cols < BCCB_BLOCK {
        return;
    }
    for (si, &(n1, n2)) in BCCB_SHAPES.iter().enumerate() {
        let (t, r) = bccb_residual(w, cols, n1, n2, class);
        out.bccb[si].push(r, t);
    }
}

fn circ_scan_expert(w: &[f32], rows: usize, cols: usize) -> CircSeries {
    let mut out = CircSeries::new();
    let mut diag = vec![0.0f64; *TILE_KS.iter().max().unwrap_or(&1)];
    let mut class = vec![0.0f64; BCCB_BLOCK * BCCB_BLOCK];
    circulant_scan(w, rows, cols, &mut out, &mut diag, &mut class);
    out
}

fn circ_gaussian_control(rows: usize, cols: usize, draws: usize, seed: u64) -> CircSeries {
    (0..draws)
        .into_par_iter()
        .map(|d| {
            let w = gaussian(rows * cols, seed ^ d as u64);
            circ_scan_expert(&w, rows, cols)
        })
        .reduce(CircSeries::new, |mut a, b| {
            a.merge(&b);
            a
        })
}

fn print_circ_table(title: &str, rows: &[(&str, &CircSeries)]) {
    println!("\n=== {title} ===");
    println!(
        "{:<44} | {:>8} | {:>10} | {:>18} | {:>18} | {:>10} | {:>9} | {:>9}",
        "series / projection",
        "items",
        "pooled",
        "mean+-std",
        "min..max",
        "noise floor",
        "2*SEM",
        "excess"
    );
    println!("{}", "-".repeat(150));
    for (name, cs) in rows {
        for (ki, &k) in TILE_KS.iter().enumerate() {
            let s = &cs.tiles[ki];
            if s.n == 0 {
                continue;
            }
            println!(
                "{:<44} | {:>8} | {:>10.7} | {:>7.5}+/-{:<7.5} | {:>6.5}..{:<8.5} | {:>10.7} | {:>9.2e} | {:>+9.2e}",
                format!("{name} [k={k}]"),
                s.n,
                s.pooled(),
                s.mean(),
                s.std(),
                s.min,
                s.max,
                1.0 - 1.0 / k as f64,
                2.0 * s.sem(),
                s.pooled() - (1.0 - 1.0 / k as f64)
            );
        }
        for (si, &(n1, n2)) in BCCB_SHAPES.iter().enumerate() {
            let s = &cs.bccb[si];
            if s.n == 0 {
                continue;
            }
            let n = (n1 * n2) as f64;
            println!(
                "{:<44} | {:>8} | {:>10.7} | {:>7.5}+/-{:<7.5} | {:>6.5}..{:<8.5} | {:>10.7} | {:>9.2e} | {:>+9.2e}",
                format!("{name} [BCCB {n1}x{n2} on {BCCB_BLOCK}]"),
                s.n,
                s.pooled(),
                s.mean(),
                s.std(),
                s.min,
                s.max,
                1.0 - 1.0 / n,
                2.0 * s.sem(),
                s.pooled() - (1.0 - 1.0 / n)
            );
        }
    }
    println!(
        "noise floor = residual/total of white noise (kept fraction 1/k for a circulant tile, 1/(n1*n2) for BCCB); excess = pooled - floor; 2*SEM = 2 * std/sqrt(items)"
    );
}

// ── (2) expert-pair difference-lane energy ──────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct ColPair {
    a: usize,
    b: usize,
    s: f64,
    cos: f64,
}

/// `|W_i + s W_j|^2` and `|W_i - s W_j|^2` for two equally shaped matrices.
fn lane_energies(a: &[f32], b: &[f32], s: f64) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "lane_energies: shape mismatch");
    let mut u_sq = 0.0f64;
    let mut l_sq = 0.0f64;
    for (&va, &vb) in a.iter().zip(b) {
        let x = f64::from(va);
        let y = s * f64::from(vb);
        let u = x + y;
        let l = x - y;
        u_sq += u * u;
        l_sq += l * l;
    }
    (u_sq, l_sq)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let n = a.len();
    let chunks = n / 8;
    for c in 0..chunks {
        let o = c * 8;
        let x: [f32; 8] = a[o..o + 8].try_into().unwrap();
        let y: [f32; 8] = b[o..o + 8].try_into().unwrap();
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut sum = 0.0f32;
    for v in acc {
        sum += v;
    }
    for r in (chunks * 8)..n {
        sum += a[r] * b[r];
    }
    sum
}

/// The `n x n` cosine Gram of `n` equally shaped vectors (row `e`, column `f`), symmetric.
fn cosine_gram(exps: &[Vec<f32>]) -> Vec<f64> {
    let n = exps.len();
    let norms: Vec<f64> = exps
        .iter()
        .map(|e| {
            e.iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let halves: Vec<(usize, Vec<f32>)> = (0..n)
        .into_par_iter()
        .map(|e| {
            let row: Vec<f32> = (e..n)
                .map(|f| dot_f32(&exps[e], &exps[f]) / (norms[e] * norms[f]) as f32)
                .collect();
            (e, row)
        })
        .collect();
    let mut gram = vec![0.0f64; n * n];
    for (e, row) in halves {
        for (i, v) in row.into_iter().enumerate() {
            let c = f64::from(v.clamp(-1.0, 1.0));
            gram[e * n + e + i] = c;
            gram[(e + i) * n + e] = c;
        }
    }
    gram
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct OrderedF64(u64);

impl OrderedF64 {
    fn from_f64(v: f64) -> Self {
        // Total order on f64 that agrees with `>=` on the finite values a cosine can take.
        let bits = v.to_bits();
        let key = if (bits & 0x8000_0000_0000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000_0000_0000
        };
        Self(key)
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapEntry {
    score: OrderedF64,
    owner: usize,
    partner: usize,
    raw_bits: u64,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| other.owner.cmp(&self.owner))
            .then_with(|| other.partner.cmp(&self.partner))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn best_partner(
    i: usize,
    n: usize,
    gram: &[f64],
    used: &[bool],
    signed: bool,
) -> Option<(f64, usize, f64)> {
    let mut best: Option<(OrderedF64, usize, usize)> = None;
    let mut ret = (0.0f64, 0usize, 0.0f64);
    for j in 0..n {
        if j == i || used[j] {
            continue;
        }
        let raw = gram[i * n + j];
        let score = if signed { raw.abs() } else { raw };
        let key = (OrderedF64::from_f64(score), i.min(j), i.max(j));
        let better = match best {
            None => true,
            Some(cur) => {
                key.0 > cur.0
                    || (key.0 == cur.0 && (key.1 < cur.1 || (key.1 == cur.1 && key.2 < cur.2)))
            }
        };
        if better {
            best = Some(key);
            ret = (score, j, raw);
        }
    }
    best.map(|_| ret)
}

/// Exact global greedy matching over the Gram: repeatedly take the best remaining edge, the sign
/// folded into `s` when `signed`. Ties break toward the lower `(min, max)` pair, as
/// `algebra_lane_test` does for its column pairs.
fn greedy_pairs(n: usize, gram: &[f64], signed: bool, used: &mut [bool]) -> Vec<ColPair> {
    assert_eq!(n % 2, 0, "an even number of experts pairs completely");
    used[..n].fill(false);
    let mut heap = BinaryHeap::with_capacity(2 * n);
    for i in 0..n {
        if let Some((score, j, raw)) = best_partner(i, n, gram, used, signed) {
            heap.push(HeapEntry {
                score: OrderedF64::from_f64(score),
                owner: i,
                partner: j,
                raw_bits: raw.to_bits(),
            });
        }
    }
    let mut pairs = Vec::with_capacity(n / 2);
    while pairs.len() < n / 2 {
        let top = heap
            .pop()
            .expect("an even count always has a remaining pair");
        if used[top.owner] {
            continue;
        }
        if used[top.partner] {
            if let Some((score, j, raw)) = best_partner(top.owner, n, gram, used, signed) {
                heap.push(HeapEntry {
                    score: OrderedF64::from_f64(score),
                    owner: top.owner,
                    partner: j,
                    raw_bits: raw.to_bits(),
                });
            }
            continue;
        }
        used[top.owner] = true;
        used[top.partner] = true;
        let raw = f64::from_bits(top.raw_bits);
        let (s, cos) = if signed && raw < 0.0 {
            (-1.0, -raw)
        } else {
            (1.0, raw)
        };
        pairs.push(ColPair {
            a: top.owner.min(top.partner),
            b: top.owner.max(top.partner),
            s,
            cos,
        });
    }
    pairs
}

fn natural_pairs(n: usize, gram: &[f64]) -> Vec<ColPair> {
    (0..n / 2)
        .map(|k| {
            let (a, b) = (2 * k, 2 * k + 1);
            ColPair {
                a,
                b,
                s: 1.0,
                cos: gram[a * n + b],
            }
        })
        .collect()
}

/// The lane energies of every pair in `pairs`, folded into one series (pairs run in parallel).
fn pair_series(exps: &[Vec<f32>], pairs: &[ColPair]) -> PairSeries {
    pairs
        .par_iter()
        .fold(PairSeries::new, |mut acc, p| {
            let (u_sq, l_sq) = lane_energies(&exps[p.a], &exps[p.b], p.s);
            acc.push(u_sq, l_sq, p.cos, p.s);
            acc
        })
        .reduce(PairSeries::new, |mut a, b| {
            a.merge(&b);
            a
        })
}

fn load_experts(g: &Gguf, name: &str, per_exp: u64, idx: &[usize]) -> Vec<Vec<f32>> {
    idx.par_iter()
        .map(|&e| {
            dequant_slab(g, name, e as u64 * per_exp, per_exp)
                .unwrap_or_else(|er| panic!("{name}[{e}]: {er}"))
        })
        .collect()
}

fn gaussian_experts(len: usize, n: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..n)
        .into_par_iter()
        .map(|e| gaussian(len, seed ^ (e as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
        .collect()
}

fn print_pair_table(title: &str, rows: &[(&str, &PairSeries)]) {
    println!("\n=== {title} ===");
    println!(
        "{:<40} | {:>5} | {:>9} | {:>9} | {:>18} | {:>15} | {:>9} | {:>9} | {:>6} | {:>9} | {:>8}",
        "series / pairing",
        "pairs",
        "|L|/|U|",
        "E_lower",
        "mean+-std",
        "El_min..El_max",
        "mean_cos",
        "abs_cos",
        "neg_s%",
        "2*SEM",
        "L/U sq"
    );
    println!("{}", "-".repeat(160));
    for (name, s) in rows {
        if s.pairs == 0 {
            continue;
        }
        println!(
            "{:<40} | {:>5} | {:>9.5} | {:>9.5} | {:>6.4}+/-{:<8.4} | {:>6.4}..{:<6.4} | {:>9.5} | {:>9.5} | {:>5.2}% | {:>9.2e} | {:>8.4}",
            name,
            s.pairs,
            s.l_over_u(),
            s.e.pooled(),
            s.e.mean(),
            s.e.std(),
            if s.e.n == 0 { 0.0 } else { s.e.min },
            s.e.max,
            s.mean_cos(),
            if s.pairs == 0 { 0.0 } else { s.cos_abs_sum / s.pairs as f64 },
            100.0 * s.neg_frac(),
            2.0 * s.e.sem(),
            s.l_over_u() * s.l_over_u()
        );
    }
    println!(
        "E_lower = |L|^2/(|U|^2+|L|^2), U = W_i + s W_j, L = W_i - s W_j; 0.5 is an even split (uncorrelated experts); 2*SEM = 2*std/sqrt(pairs) is the floor a series resolves"
    );
}

// ── (3) geometry and RoPE bands ────────────────────────────────────────────────────────────────

struct Geometry {
    hidden: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    rope_dims: usize,
    theta: f64,
    idx_heads: usize,
    idx_dim: usize,
    layers: usize,
    /// Trunk layers that are full attention (not delta-net), ascending.
    attn_layers: Vec<usize>,
}

fn meta_arr_usize(g: &Gguf, key: &str) -> Option<Vec<usize>> {
    g.meta(key).and_then(|v| v.as_arr()).map(|arr| {
        arr.iter()
            .map(|e| e.as_i64().unwrap_or(0) as usize)
            .collect()
    })
}

fn read_geometry(g: &Gguf) -> Geometry {
    let a = g.arch();
    let mi = |k: &str| g.meta_i64(&format!("{a}.{k}")).unwrap_or(0) as usize;
    let hidden = mi("embedding_length");
    let nh = mi("attention.head_count");
    let nkv = mi("attention.head_count_kv");
    let hd = g
        .meta_i64(&format!("{a}.attention.key_length"))
        .unwrap_or((hidden / nh) as i64) as usize;
    let rope_dims = g
        .meta_i64(&format!("{a}.rope.dimension_count"))
        .unwrap_or(hd as i64) as usize;
    let theta = g.meta_f64(&format!("{a}.rope.freq_base")).unwrap_or(1e7);
    let idx_heads = mi("attention.indexer.head_count");
    let idx_dim = mi("attention.indexer.key_length");
    let blocks = mi("block_count");
    let nextn = mi("nextn_predict_layers");
    let layers = blocks.saturating_sub(nextn);
    let recurrent = meta_arr_usize(g, &format!("{a}.attention.recurrent_layers"));
    let interval = mi("full_attention_interval");
    let is_recurrent = |l: usize| match &recurrent {
        Some(v) if l < v.len() => v[l] != 0,
        _ => interval > 0 && !(l + 1).is_multiple_of(interval),
    };
    let attn_layers: Vec<usize> = (0..layers).filter(|&l| !is_recurrent(l)).collect();
    Geometry {
        hidden,
        nh,
        nkv,
        hd,
        rope_dims,
        theta,
        idx_heads,
        idx_dim,
        layers,
        attn_layers,
    }
}

fn print_metadata(g: &Gguf) {
    let a = g.arch();
    println!("\n=== {a} METADATA (every {a}.* key; arrays in full) ===");
    for (k, v) in &g.kv {
        if !k.starts_with(&format!("{a}.")) {
            continue;
        }
        match v.as_arr() {
            Some(arr) if arr.len() <= 128 => {
                let items: Vec<String> = arr.iter().map(|e| e.brief(2)).collect();
                println!("  {k} = [{}]", items.join(", "));
            }
            _ => println!("  {k} = {}", v.brief(8)),
        }
    }
}

fn print_tensor(g: &Gguf, l: usize, suffix: &str) {
    let name = format!("blk.{l}.{suffix}");
    match g.tensor(&name) {
        Some(t) => println!(
            "  {name:<40} dims={:?} (fastest first) type={} ({}) elements={}",
            t.dims,
            ggml_type_name(t.ggml_type),
            t.ggml_type,
            t.n_elements()
        ),
        None => println!("  {name:<40} ABSENT"),
    }
}

/// Print every `blk.{l}.*` tensor of one layer, exactly as the directory names it.
fn print_layer_tensors(g: &Gguf, l: usize) {
    let pre = format!("blk.{l}.");
    let names: Vec<&str> = g
        .tensors
        .iter()
        .chain(g.splits.iter().flat_map(|s| s.tensors.iter()))
        .filter(|t| t.name.starts_with(&pre))
        .map(|t| t.name.as_str())
        .collect();
    for n in &names {
        if let Some(t) = g.tensor(n) {
            println!(
                "  {n:<40} dims={:?} type={} ({}) elements={}",
                t.dims,
                ggml_type_name(t.ggml_type),
                t.ggml_type,
                t.n_elements()
            );
        }
    }
}

/// Per output row of a projection stored `[input (fastest), output]`: the row energy.
fn row_energy(w: &[f32], in_dim: usize) -> Vec<f64> {
    let mut e = vec![0.0f64; w.len() / in_dim];
    for (i, &v) in w.iter().enumerate() {
        let x = f64::from(v);
        e[i / in_dim] += x * x;
    }
    e
}

/// The RoPE band audit of one projection: per head, the rotary-pair energies and the unrotated
/// tail, folded into the band series and the per-pair profile.
#[derive(Clone, Debug)]
struct BandAudit {
    /// Fraction of a head's rotary energy in its high-frequency pairs (`j < half/2`).
    hi_half: Series,
    /// Fraction in the fastest quarter (`j < half/4`).
    hi_quarter: Series,
    /// Fraction in the slowest quarter (`j >= 3*half/4`).
    lo_quarter: Series,
    /// Per-dim unrotated energy over per-dim rotary energy, per head.
    nope_over_rope: Series,
    /// Pair-energy profile over all heads: `sum over heads of p_j / (rotary energy of that head)`.
    profile: Vec<f64>,
    heads: u64,
}

impl BandAudit {
    fn new(half: usize) -> Self {
        Self {
            hi_half: Series::new(),
            hi_quarter: Series::new(),
            lo_quarter: Series::new(),
            nope_over_rope: Series::new(),
            profile: vec![0.0; half],
            heads: 0,
        }
    }

    fn merge(&mut self, o: &Self) {
        self.hi_half.merge(&o.hi_half);
        self.hi_quarter.merge(&o.hi_quarter);
        self.lo_quarter.merge(&o.lo_quarter);
        self.nope_over_rope.merge(&o.nope_over_rope);
        for (a, b) in self.profile.iter_mut().zip(&o.profile) {
            *a += b;
        }
        self.heads += o.heads;
    }
}

/// `e` holds the per-output-row energies of a projection whose output is `heads` consecutive heads
/// of `stride` rows each, the audited `hd` rows starting at `off` in each head (the `[q | gate]`
/// interleave puts the gate at `off = hd`). Rotary pair `j` is rows `j` and `j + half`; the tail
/// `rope_dims..hd` is unrotated.
fn audit_heads(
    e: &[f64],
    heads: usize,
    stride: usize,
    off: usize,
    width: usize,
    rope_dims: usize,
    out: &mut BandAudit,
) {
    let half = rope_dims / 2;
    for h in 0..heads {
        let base = h * stride + off;
        let row = &e[base..base + width];
        let mut p = vec![0.0f64; half];
        let mut rope = 0.0f64;
        for j in 0..half {
            p[j] = row[j] + row[j + half];
            rope += p[j];
        }
        if rope <= 0.0 {
            continue;
        }
        let hi = p[..half / 2].iter().sum::<f64>();
        let hi_q = p[..(half / 4).max(1).min(half)].iter().sum::<f64>();
        let lo_q = p[half - half / 4..].iter().sum::<f64>();
        out.hi_half.push(hi, rope);
        out.hi_quarter.push(hi_q, rope);
        out.lo_quarter.push(lo_q, rope);
        for (j, &pj) in p.iter().enumerate() {
            out.profile[j] += pj / rope;
        }
        let nope_dims = width - rope_dims;
        if nope_dims > 0 {
            let nope: f64 = row[rope_dims..].iter().sum::<f64>() / nope_dims as f64;
            out.nope_over_rope.push(nope, rope / rope_dims as f64);
        }
        out.heads += 1;
    }
}

fn audit_tensor(
    g: &Gguf,
    geo: &Geometry,
    name: &str,
    heads: usize,
    stride: usize,
    off: usize,
    width: usize,
) -> Result<BandAudit, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    if t.dims.len() != 2 || t.dims[0] as usize != geo.hidden {
        return Err(format!(
            "{name}: dims {:?} are not [hidden={}, out]",
            t.dims, geo.hidden
        ));
    }
    let w = dequant_tensor(g, name)?;
    let e = row_energy(&w, geo.hidden);
    let mut out = BandAudit::new(geo.rope_dims / 2);
    audit_heads(&e, heads, stride, off, width, geo.rope_dims, &mut out);
    Ok(out)
}

/// The audit of a norm gain vector `[width, heads]` (`heads = 1` for the shared q/k vectors this
/// file stores): gains squared, per pair. The gain multiplies the head after its RMS norm, so
/// `gain^2` is the energy it puts a pair at, beside the projection rows' own energy.
fn audit_gains(
    g: &Gguf,
    geo: &Geometry,
    name: &str,
    heads: usize,
    width: usize,
) -> Result<BandAudit, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    if t.dims.first() != Some(&(width as u64)) {
        return Err(format!(
            "{name}: dims {:?} do not start with the head width {width}",
            t.dims
        ));
    }
    let w = dequant_tensor(g, name)?;
    if w.len() != width * heads {
        return Err(format!(
            "{name}: {} elements, expected width*heads = {}",
            w.len(),
            width * heads
        ));
    }
    let e: Vec<f64> = w.iter().map(|&v| f64::from(v) * f64::from(v)).collect();
    let mut out = BandAudit::new(geo.rope_dims / 2);
    audit_heads(&e, heads, width, 0, width, geo.rope_dims, &mut out);
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the control is the audit's own parameter list beside the draw count and seed"
)]
fn gaussian_band_control(
    out_dim: usize,
    heads: usize,
    stride: usize,
    off: usize,
    width: usize,
    geo: &Geometry,
    draws: usize,
    seed: u64,
) -> BandAudit {
    let half = geo.rope_dims / 2;
    (0..draws)
        .into_par_iter()
        .map(|d| {
            let w = gaussian(geo.hidden * out_dim, seed ^ d as u64);
            let e = row_energy(&w, geo.hidden);
            let mut one = BandAudit::new(half);
            audit_heads(&e, heads, stride, off, width, geo.rope_dims, &mut one);
            one
        })
        .reduce(
            || BandAudit::new(half),
            |mut a, b| {
                a.merge(&b);
                a
            },
        )
}

fn print_band_row(name: &str, b: &BandAudit) {
    println!(
        "{:<44} | {:>5} | {:>6.4}+/-{:<6.4} | {:>6.4}+/-{:<6.4} | {:>6.4}+/-{:<6.4} | {:>6.4}+/-{:<6.4} | {:>9.2e} | {:>8}",
        name,
        b.heads,
        b.hi_half.mean(),
        b.hi_half.std(),
        b.hi_quarter.mean(),
        b.hi_quarter.std(),
        b.lo_quarter.mean(),
        b.lo_quarter.std(),
        b.nope_over_rope.mean(),
        b.nope_over_rope.std(),
        2.0 * b.hi_half.sem(),
        format!("{:.3}", b.hi_half.pooled())
    );
}

fn print_profile(name: &str, b: &BandAudit, half: usize) {
    let total: f64 = b.profile.iter().sum::<f64>();
    if total <= 0.0 || b.heads == 0 {
        return;
    }
    // normalise so a flat profile prints 1.000: each pair's share of the head's rotary energy, times half
    let flat: Vec<String> = b
        .profile
        .iter()
        .map(|&p| format!("{:.3}", p / total * half as f64))
        .collect();
    println!(
        "{name} pair profile (j = 0 fastest .. j = {} slowest; 1.000 = flat):",
        half - 1
    );
    for (c, chunk) in flat.chunks(16).enumerate() {
        println!(
            "  j {:>3}..{:>3}: {}",
            c * 16,
            (c * 16 + chunk.len()).saturating_sub(1),
            chunk.join(" ")
        );
    }
}

// ── the suites ──────────────────────────────────────────────────────────────────────────────────

fn rope_band_suite(g: &Gguf, geo: &Geometry, draws: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let half = geo.rope_dims / 2;
    println!("\n=== ATTENTION / INDEXER GEOMETRY (non-DeltaNet layers) ===");
    println!(
        "hidden={} nh={} nkv={} hd(attention.key_length)={} rope_dims(rope.dimension_count)={} ({} pairs, freq_j = theta^(-2j/rope_dims), theta={}) idx_heads={} idx_dim={} trunk_layers={} attention_layers={:?}",
        geo.hidden,
        geo.nh,
        geo.nkv,
        geo.hd,
        geo.rope_dims,
        half,
        geo.theta,
        geo.idx_heads,
        geo.idx_dim,
        geo.layers,
        geo.attn_layers
    );
    assert!(
        geo.rope_dims.is_multiple_of(2) && geo.rope_dims <= geo.hd,
        "rope_dims {} must be even and <= hd {}",
        geo.rope_dims,
        geo.hd
    );
    assert!(
        !geo.attn_layers.is_empty(),
        "no full-attention layer in the trunk"
    );
    {
        let a = g.arch();
        let mi = |k: &str| g.meta_i64(&format!("{a}.{k}")).unwrap_or(0);
        println!(
            "delta-net layers ({} of {}): ssm.state_size={} ssm.group_count(q/k heads)={} ssm.time_step_rank(v heads)={} ssm.inner_size={} ssm.conv_kernel={}; hyper_connection.count={} low_rank={}; expert_used_count={}; context_length={}; rope.dimension_sections={:?}",
            geo.layers - geo.attn_layers.len(),
            geo.layers,
            mi("ssm.state_size"),
            mi("ssm.group_count"),
            mi("ssm.time_step_rank"),
            mi("ssm.inner_size"),
            mi("ssm.conv_kernel"),
            mi("hyper_connection.count"),
            mi("hyper_connection.low_rank"),
            mi("expert_used_count"),
            mi("context_length"),
            meta_arr_usize(g, &format!("{a}.rope.dimension_sections")),
        );
    }

    println!("\n--- every tensor of one delta-net layer (blk.0 if recurrent) and one attention layer ---");
    let first_recurrent = (0..geo.layers).find(|l| !geo.attn_layers.contains(l));
    if let Some(l) = first_recurrent {
        println!("blk.{l} (delta-net):");
        print_layer_tensors(g, l);
    }
    println!("blk.{} (attention):", geo.attn_layers[0]);
    print_layer_tensors(g, geo.attn_layers[0]);

    println!("\n--- attention and sparse-indexer tensors of every full-attention layer ---");
    for &l in &geo.attn_layers {
        for s in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.k_norm.weight",
        ] {
            print_tensor(g, l, s);
        }
    }

    println!("\n=== (3) ROPE FREQUENCY-BAND ENERGY AUDIT (weight-row energy per rotary pair; weights only, no activations) ===");
    println!(
        "{:<44} | {:>5} | {:>15} | {:>15} | {:>15} | {:>15} | {:>9} | {:>8}",
        "tensor / series",
        "heads",
        "hi_half",
        "hi_quarter",
        "lo_quarter",
        "nope/rope",
        "2*SEM",
        "pooled"
    );
    println!("{}", "-".repeat(150));

    let q_stride = 2 * geo.hd;
    let mut all: Vec<(&'static str, BandAudit)> = vec![
        ("attn_q (query rows)", BandAudit::new(half)),
        ("attn_k (key rows)", BandAudit::new(half)),
        ("attn_q_norm gains^2 (shared vector)", BandAudit::new(half)),
        ("attn_k_norm gains^2 (shared vector)", BandAudit::new(half)),
        ("indexer.q_proj", BandAudit::new(half)),
        ("indexer.k_proj", BandAudit::new(half)),
        (
            "indexer.q_norm gains^2 (shared vector)",
            BandAudit::new(half),
        ),
        (
            "indexer.k_norm gains^2 (shared vector)",
            BandAudit::new(half),
        ),
    ];
    let mut per_layer: Vec<(usize, Vec<BandAudit>)> = Vec::new();
    for &l in &geo.attn_layers {
        let p = format!("blk.{l}.");
        let has_idx = g.tensor(&format!("{}indexer.q_proj.weight", p)).is_some();
        let mut la = vec![
            audit_tensor(
                g,
                geo,
                &format!("{}attn_q.weight", p),
                geo.nh,
                q_stride,
                0,
                geo.hd,
            )?,
            audit_tensor(
                g,
                geo,
                &format!("{}attn_k.weight", p),
                geo.nkv,
                geo.hd,
                0,
                geo.hd,
            )?,
        ];
        if g.tensor(&format!("{}attn_q_norm.weight", p)).is_some() {
            // the q/k norm gains are ONE vector of the head width, shared by every head
            la.push(audit_gains(
                g,
                geo,
                &format!("{}attn_q_norm.weight", p),
                1,
                geo.hd,
            )?);
            la.push(audit_gains(
                g,
                geo,
                &format!("{}attn_k_norm.weight", p),
                1,
                geo.hd,
            )?);
        }
        if has_idx {
            let idx_stride = geo.idx_dim;
            la.push(audit_tensor(
                g,
                geo,
                &format!("{}indexer.q_proj.weight", p),
                geo.idx_heads,
                idx_stride,
                0,
                geo.idx_dim,
            )?);
            la.push(audit_tensor(
                g,
                geo,
                &format!("{}indexer.k_proj.weight", p),
                1,
                geo.idx_dim,
                0,
                geo.idx_dim,
            )?);
            la.push(audit_gains(
                g,
                geo,
                &format!("{}indexer.q_norm.weight", p),
                1,
                geo.idx_dim,
            )?);
            la.push(audit_gains(
                g,
                geo,
                &format!("{}indexer.k_norm.weight", p),
                1,
                geo.idx_dim,
            )?);
        }
        for (a, b) in all.iter_mut().zip(&la) {
            a.1.merge(b);
        }
        per_layer.push((l, la));
    }
    for (l, la) in &per_layer {
        for (name, b) in all.iter().zip(la) {
            print_band_row(&format!("blk.{l} {}", name.0), b);
        }
    }
    println!("{}", "-".repeat(150));
    for (name, b) in &all {
        print_band_row(&format!("ALL attention layers {name}"), b);
    }
    // Gaussian control: a white weight matrix puts equal energy in every pair, so hi_half = 0.500
    // by construction; the control's std is what the real weights are read against.
    let gq = gaussian_band_control(
        2 * geo.hd * geo.nh,
        geo.nh,
        q_stride,
        0,
        geo.hd,
        geo,
        draws,
        DEFAULT_SEED ^ 0xaaaa_0e01,
    );
    let gk = gaussian_band_control(
        geo.hd * geo.nkv,
        geo.nkv,
        geo.hd,
        0,
        geo.hd,
        geo,
        draws,
        DEFAULT_SEED ^ 0xbbbb_0e02,
    );
    let gi = gaussian_band_control(
        geo.idx_dim * geo.idx_heads.max(1),
        geo.idx_heads.max(1),
        geo.idx_dim,
        0,
        geo.idx_dim,
        geo,
        draws,
        DEFAULT_SEED ^ 0xcccc_0e03,
    );
    print_band_row("Gaussian control (attn_q shape)", &gq);
    print_band_row("Gaussian control (attn_k shape)", &gk);
    print_band_row("Gaussian control (indexer.q shape)", &gi);
    println!(
        "hi_half = share of a head's rotary-pair energy in its fastest-rotating half (pairs j < {}); hi_quarter / lo_quarter = the fastest / slowest fourth; nope/rope = per-dim energy of the unrotated tail over per-dim rotary energy; white weights give hi_half 0.500 exactly and nope/rope 1.000",
        half / 2
    );
    for (name, b) in &all {
        print_profile(&format!("ALL attention layers {name}"), b, half);
    }
    println!("(band audit elapsed: {:.1}s)", t0.elapsed().as_secs_f64());
    Ok(())
}

/// For each tile width, the `qwen4exp.*` integer keys whose value equals it — what the width is
/// "matched to" in this file, read off the metadata rather than asserted.
fn tile_width_matches(g: &Gguf) -> Vec<(usize, Vec<String>)> {
    let a = g.arch();
    let keys = [
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
        "ssm.conv_kernel",
        "attention.indexer.key_length",
        "attention.indexer.head_count",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
        "hyper_connection.low_rank",
        "embedding_length_per_layer_input",
    ];
    TILE_KS
        .iter()
        .map(|&k| {
            let hits: Vec<String> = keys
                .iter()
                .filter(|key| g.meta_i64(&format!("{a}.{key}")) == Some(k as i64))
                .map(|k2| (*k2).to_string())
                .collect();
            (k, hits)
        })
        .collect()
}

fn circulant_suite(
    g: &Gguf,
    geo: &Geometry,
    kinds: &[(&str, usize, usize)],
    idx: &[usize],
    draws: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!(
        "\n=== (1) BLOCK-CIRCULANT ENERGY CHECK ({} experts/layer x {} layers x {} kinds = {} matrices; tile widths {TILE_KS:?}, BCCB {BCCB_SHAPES:?} on the leading {BCCB_BLOCK}x{BCCB_BLOCK} block) ===",
        idx.len(),
        geo.layers,
        kinds.len(),
        idx.len() * geo.layers * kinds.len()
    );
    let static_notes: [&str; 4] = [
        "the Q8_0 block; B_w = 32 of the PR #56 receipt",
        "apeiron engine::mixer::CHUNK_MAX",
        "",
        "the QK_K super-block; B_w = 256 of the PR #56 receipt",
    ];
    for (ki, (k, hits)) in tile_width_matches(g).into_iter().enumerate() {
        println!(
            "  k = {k:>3}: metadata {}; {}",
            if hits.is_empty() {
                String::from("matches no key")
            } else {
                hits.join(", ")
            },
            static_notes[ki]
        );
    }
    if !TILE_KS.contains(&geo.hd) {
        println!(
            "NOTE: the head width {} is not among TILE_KS {TILE_KS:?}",
            geo.hd
        );
    }
    let mut per_layer_kind: Vec<(usize, usize, CircSeries)> = Vec::new();
    let mut by_kind: Vec<CircSeries> = kinds.iter().map(|_| CircSeries::new()).collect();
    for l in 0..geo.layers {
        for (ki, &(kind, rows, cols)) in kinds.iter().enumerate() {
            let name = format!("blk.{l}.{kind}.weight");
            let per_exp = (rows * cols) as u64;
            let res = idx
                .par_iter()
                .map_init(
                    || {
                        (
                            vec![0.0f64; *TILE_KS.iter().max().unwrap_or(&1)],
                            vec![0.0f64; BCCB_BLOCK * BCCB_BLOCK],
                        )
                    },
                    |(diag, class), &e| {
                        let w = dequant_slab(g, &name, e as u64 * per_exp, per_exp)
                            .unwrap_or_else(|er| panic!("{name}[{e}]: {er}"));
                        let mut out = CircSeries::new();
                        circulant_scan(&w, rows, cols, &mut out, diag, class);
                        out
                    },
                )
                .reduce(CircSeries::new, |mut a, b| {
                    a.merge(&b);
                    a
                });
            by_kind[ki].merge(&res);
            per_layer_kind.push((l, ki, res));
        }
    }
    let mut all = CircSeries::new();
    for s in &by_kind {
        all.merge(s);
    }
    let g_gate = circ_gaussian_control(kinds[0].1, kinds[0].2, draws, DEFAULT_SEED ^ 0x1111_0e10);
    let g_down = circ_gaussian_control(kinds[2].1, kinds[2].2, draws, DEFAULT_SEED ^ 0x2222_0e11);
    let names: Vec<String> = kinds.iter().map(|k| k.0.to_string()).collect();
    let mut rows: Vec<(&str, &CircSeries)> = names
        .iter()
        .zip(&by_kind)
        .map(|(n, s)| (n.as_str(), s))
        .collect();
    rows.push(("ALL_EXPS", &all));
    let gate_label = format!("Gaussian {}x{}", kinds[0].1, kinds[0].2);
    let down_label = format!("Gaussian {}x{}", kinds[2].1, kinds[2].2);
    rows.push((gate_label.as_str(), &g_gate));
    rows.push((down_label.as_str(), &g_down));
    print_circ_table(
        "Block-circulant projection: residual/total (pooled over the whole trunk)",
        &rows,
    );
    println!(
        "\n--- per layer and kind: residual/total at k=128 (the head width) and BCCB 2x128 ---"
    );
    println!(
        "{:<6} | {:<14} | {:>3} | {:>12} | {:>12} | {:>12}",
        "layer", "kind", "n", "k=128", "BCCB 2x128", "BCCB 4x64"
    );
    for (l, ki, cs) in &per_layer_kind {
        let a = &cs.tiles[TILE_KS.iter().position(|&k| k == 128).unwrap_or(0)];
        let (b, c) = (&cs.bccb[0], &cs.bccb[1]);
        println!(
            "{:<6} | {:<14} | {:>3} | {:>12.7} | {:>12.7} | {:>12.7}",
            format!("blk.{l}"),
            kinds[*ki].0,
            a.n,
            a.pooled(),
            b.pooled(),
            c.pooled()
        );
    }
    println!(
        "(block-circulant sweep elapsed: {:.1}s)",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn pair_suite_all(
    g: &Gguf,
    geo: &Geometry,
    kinds: &[(&str, usize, usize)],
    idx: &[usize],
    replicates: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let n = idx.len();
    println!(
        "\n=== (2) EXPERT-PAIR DIFFERENCE-LANE ENERGY ({} experts/layer x {} layers x {} kinds; {} pairs per series and pairing) ===",
        n,
        geo.layers,
        kinds.len(),
        n / 2
    );
    assert_eq!(
        n % 2,
        0,
        "the expert count must be even for the natural pairing"
    );
    let mut per_layer_kind: Vec<(usize, usize, [PairSeries; 3])> = Vec::new();
    let new3 = || [PairSeries::new(), PairSeries::new(), PairSeries::new()];
    let mut by_kind: Vec<[PairSeries; 3]> = kinds.iter().map(|_| new3()).collect();
    for l in 0..geo.layers {
        for (ki, &(kind, _rows, _cols)) in kinds.iter().enumerate() {
            let name = format!("blk.{l}.{kind}.weight");
            let per_exp = (kinds[ki].1 * kinds[ki].2) as u64;
            let exps = load_experts(g, &name, per_exp, idx);
            let gram = cosine_gram(&exps);
            let mut used = vec![false; n];
            let mut res = [
                pair_series(&exps, &natural_pairs(n, &gram)),
                PairSeries::new(),
                PairSeries::new(),
            ];
            let gp = greedy_pairs(n, &gram, false, &mut used);
            res[1] = pair_series(&exps, &gp);
            let sp = greedy_pairs(n, &gram, true, &mut used);
            res[2] = pair_series(&exps, &sp);
            for (a, b) in by_kind[ki].iter_mut().zip(&res) {
                a.merge(b);
            }
            per_layer_kind.push((l, ki, res));
        }
    }
    let mut all = [PairSeries::new(), PairSeries::new(), PairSeries::new()];
    for s in &by_kind {
        for (a, b) in all.iter_mut().zip(s) {
            a.merge(b);
        }
    }
    let modes = ["natural", "greedy_cos", "signed_greedy_cos"];
    println!(
        "\n{:;<6} | {:<14} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>6}",
        "layer", "kind", "nat_L/U", "nat_El", "grd_L/U", "grd_El", "sgn_L/U", "sgn_El", "neg_s%"
    );
    for (l, ki, res) in &per_layer_kind {
        println!(
            "blk.{:<2} | {:<14} | {:>9.5} {:>9.5} | {:>9.5} {:>9.5} | {:>9.5} {:>9.5} | {:>5.2}%",
            l,
            kinds[*ki].0,
            res[0].l_over_u(),
            res[0].e.pooled(),
            res[1].l_over_u(),
            res[1].e.pooled(),
            res[2].l_over_u(),
            res[2].e.pooled(),
            100.0 * res[2].neg_frac()
        );
    }
    let names: Vec<String> = kinds.iter().map(|k| k.0.to_string()).collect();
    let mut rows: Vec<(String, PairSeries)> = Vec::new();
    for (ki, name) in names.iter().enumerate() {
        for (m, mode) in modes.iter().enumerate() {
            rows.push((format!("40-layer {name} ({mode})"), by_kind[ki][m].clone()));
        }
    }
    for (m, mode) in modes.iter().enumerate() {
        rows.push((format!("40-layer ALL_EXPS ({mode})"), all[m].clone()));
    }
    let mut grows: Vec<(String, PairSeries)> = Vec::new();
    for (shape, seed) in [(kinds[0], 0xcccc_0e20u64), (kinds[2], 0xdddd_0e21u64)] {
        let len = shape.1 * shape.2;
        let mut acc = [PairSeries::new(), PairSeries::new(), PairSeries::new()];
        for r in 0..replicates {
            let exps = gaussian_experts(len, n, DEFAULT_SEED ^ seed ^ r as u64);
            let gram = cosine_gram(&exps);
            let mut used = vec![false; n];
            let mut res = [
                pair_series(&exps, &natural_pairs(n, &gram)),
                PairSeries::new(),
                PairSeries::new(),
            ];
            let gp = greedy_pairs(n, &gram, false, &mut used);
            res[1] = pair_series(&exps, &gp);
            let sp = greedy_pairs(n, &gram, true, &mut used);
            res[2] = pair_series(&exps, &sp);
            for (a, b) in acc.iter_mut().zip(&res) {
                a.merge(b);
            }
        }
        for (m, mode) in modes.iter().enumerate() {
            grows.push((
                format!("Gaussian {}x{} x{} ({mode})", shape.1, shape.2, replicates),
                acc[m].clone(),
            ));
        }
    }
    let refs: Vec<(&str, &PairSeries)> = rows.iter().map(|(s, a)| (s.as_str(), a)).collect();
    print_pair_table(
        "Expert-pair difference-lane energy: pooled by kind over the whole trunk",
        &refs,
    );
    let grefs: Vec<(&str, &PairSeries)> = grows.iter().map(|(s, a)| (s.as_str(), a)).collect();
    print_pair_table("Matched Gaussian controls (expert-pair)", &grefs);
    println!(
        "(expert-pair sweep elapsed: {:.1}s)",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn is_qwen3_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("qwen3")
}

fn strided_indices(total: usize, count: usize) -> Vec<usize> {
    if count >= total {
        return (0..total).collect();
    }
    if count == 0 {
        return Vec::new();
    }
    (0..count).map(|k| (k * total) / count).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut gguf_path: Option<String> = None;
    let mut experts = usize::MAX;
    let mut draws = 64usize;
    let mut replicates = 2usize;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => {
                i += 1;
                gguf_path = Some(args.get(i).expect("missing value for --gguf").clone());
            }
            "--experts" => {
                i += 1;
                experts = args
                    .get(i)
                    .expect("missing value for --experts")
                    .parse()
                    .expect("--experts");
            }
            "--gaussian-draws" => {
                i += 1;
                draws = args
                    .get(i)
                    .expect("missing value for --gaussian-draws")
                    .parse()
                    .expect("--gaussian-draws");
            }
            "--pair-replicates" => {
                i += 1;
                replicates = args
                    .get(i)
                    .expect("missing value for --pair-replicates")
                    .parse()
                    .expect("--pair-replicates");
            }
            other => {
                panic!(
                    "unknown arg '{other}'; usage: algebra_extended_qwen4 --gguf <path.gguf> [--experts N] [--gaussian-draws N] [--pair-replicates N]"
                );
            }
        }
        i += 1;
    }
    let path = gguf_path.unwrap_or_else(|| {
        eprintln!("usage: algebra_extended_qwen4 --gguf <path.gguf> [--experts N] [--gaussian-draws N] [--pair-replicates N]");
        std::process::exit(2);
    });
    if is_qwen3_path(&path) {
        eprintln!("REFUSING: {path} names Qwen3. This lane measures Qwen4-35B-A3B (arch qwen4exp), a distinct model.");
        std::process::exit(EXIT_QWEN3_PATH);
    }

    let t_all = Instant::now();
    let g = Gguf::open(&path).expect("gguf open");
    let block_count = g.arch_i64("block_count").unwrap_or(0) as usize;
    let nextn = g.arch_i64("nextn_predict_layers").unwrap_or(0) as usize;
    // The trailing MTP draft block is not trunk: the loader drops it, and so does this test.
    let n_layers = block_count.saturating_sub(nextn);
    let n_experts = g.arch_i64("expert_count").unwrap_or(0) as usize;
    let hidden = g.arch_i64("embedding_length").unwrap_or(0) as usize;
    let moe_dff = g.arch_i64("expert_feed_forward_length").unwrap_or(0) as usize;
    println!(
        "GGUF opened: path={path}, arch={}, layers={n_layers}, experts={n_experts}, hidden={hidden}, moe_dff={moe_dff}",
        g.arch()
    );
    if nextn > 0 {
        println!("MTP blocks skipped: block_count={block_count}, nextn_predict_layers={nextn}, measured trunk={n_layers}");
    }
    if g.arch() != "qwen4exp" {
        eprintln!(
            "REFUSING: arch '{}' is not qwen4exp (Qwen4-35B-A3B).",
            g.arch()
        );
        std::process::exit(EXIT_WRONG_ARCH);
    }
    assert!(
        n_experts > 0 && n_experts.is_multiple_of(2),
        "expert_count {n_experts} must be positive and even"
    );
    assert!(
        hidden > 0 && moe_dff > 0,
        "expert geometry missing from the metadata"
    );

    let geo = read_geometry(&g);
    print_metadata(&g);
    rope_band_suite(&g, &geo, draws).expect("band audit failed");

    let idx = strided_indices(n_experts, experts.min(n_experts));
    let kinds = [
        ("ffn_gate_exps", moe_dff, hidden),
        ("ffn_up_exps", moe_dff, hidden),
        ("ffn_down_exps", hidden, moe_dff),
    ];
    circulant_suite(&g, &geo, &kinds, &idx, draws).expect("circulant suite failed");
    pair_suite_all(&g, &geo, &kinds, &idx, replicates).expect("expert-pair suite failed");

    println!(
        "\nTOTAL EXTENDED SUITE ELAPSED: {:.1}s",
        t_all.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_refuse_qwen3_by_name() {
        assert!(is_qwen3_path(
            "/opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
        ));
        assert!(is_qwen3_path("/x/qwen3-0.6b.gguf"));
        assert!(!is_qwen3_path(
            "/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        ));
    }

    #[test]
    fn circulant_projection_is_exact_on_circulants_and_is_the_least_squares_average() {
        let k = 8usize;
        let mut c = vec![0.0f32; k];
        SplitMix64::new(7).fill_gaussian(&mut c);
        // a circulant tile: T[i][j] = c[(j - i) mod k]
        let t: Vec<f32> = (0..k * k).map(|i| c[(i % k + k - i / k) % k]).collect();
        let mut diag = vec![0.0f64; 16];
        let (tot, res) = tile_residual(&t, k, 0, 0, k, &mut diag);
        assert!(res <= 1e-12 * tot, "circulant tile residual {res}");

        // perturbed: the residual equals the explicit squared distance to the diagonal average
        let mut d = vec![0.0f32; k * k];
        SplitMix64::new(9).fill_gaussian(&mut d);
        let p: Vec<f32> = t.iter().zip(&d).map(|(&a, &b)| a + 0.25 * b).collect();
        let (tot, res) = tile_residual(&p, k, 0, 0, k, &mut diag);
        let mut diag_mean = vec![0.0f64; k];
        for i in 0..k {
            for j in 0..k {
                diag_mean[(j + k - i) % k] += f64::from(p[i * k + j]);
            }
        }
        for m in diag_mean.iter_mut() {
            *m /= k as f64;
        }
        let direct: f64 = (0..k * k)
            .map(|i| {
                let (r, cc) = (i / k, i % k);
                let x = f64::from(p[i]) - diag_mean[(cc + k - r) % k];
                x * x
            })
            .sum();
        assert!(
            (direct - res).abs() <= 1e-9 * tot,
            "direct {direct} vs residual {res}"
        );
        assert!(tot > 0.0);
    }

    #[test]
    fn bccb_projection_is_zero_on_a_shift_invariant_block() {
        let (n1, n2) = (2usize, 16usize);
        let n = n1 * n2;
        // invariant under (block shift, in-block shift) applied jointly: value depends on (i - j)
        let b: Vec<f32> = (0..n * n)
            .map(|i| {
                let (ia, ib) = (i / n / n2, i / n % n2);
                let (ja, jb) = (i % n / n2, i % n % n2);
                ((ia + n1 - ja) % n1 * 7 + (ib + n2 - jb) % n2 * 3) as f32
            })
            .collect();
        let mut class = vec![0.0f64; BCCB_BLOCK * BCCB_BLOCK];
        let (tot, res) = bccb_residual(&b, n, n1, n2, &mut class);
        assert!(res <= 1e-12 * tot, "BCCB residual {res}");
        // and white noise keeps about 1/n of its energy: the measured fraction sits within 6 sigma
        let w = gaussian(n * n, 11);
        let (tot, res) = bccb_residual(&w, n, n1, n2, &mut class);
        let kept = 1.0 - res / tot;
        let sigma = (2.0 / n as f64).sqrt() / n as f64;
        assert!(
            (kept - 1.0 / n as f64).abs() < 6.0 * sigma,
            "kept {kept} vs 1/n {} (sigma {sigma})",
            1.0 / n as f64
        );
    }

    #[test]
    fn white_noise_keeps_one_over_k_in_a_circulant_tile() {
        let k = 64usize;
        let mut diag = vec![0.0f64; 64];
        let mut acc = Series::new();
        for d in 0..64u64 {
            let w = gaussian(k * k, 100 + d);
            let (tot, res) = tile_residual(&w, k, 0, 0, k, &mut diag);
            acc.push(tot - res, tot);
        }
        let kept = acc.pooled();
        let sigma = (2.0 / k as f64).sqrt() / k as f64 / (acc.n as f64).sqrt();
        assert!(
            (kept - 1.0 / k as f64).abs() < 6.0 * sigma,
            "kept {kept} vs 1/k {} (sigma {sigma})",
            1.0 / k as f64
        );
        assert!(acc.sem() > 0.0 && acc.std() > 0.0);
    }

    #[test]
    fn lane_energies_follow_the_parallelogram_law() {
        let a = gaussian(257, 1);
        let mut s = PairSeries::new();
        let (u, l) = lane_energies(&a, &a, 1.0);
        assert!(l < 1e-18 && u > 0.0);
        s.push(u, l, 1.0, 1.0);
        assert!(s.e.pooled() < 1e-12);
        let (u, l) = lane_energies(&a, &a, -1.0);
        assert!(u < 1e-18 && l > 0.0);
        let na: f64 = a.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let b = gaussian(257, 2);
        let nb: f64 = b.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let (u, l) = lane_energies(&a, &b, 1.0);
        assert!((u + l - 2.0 * (na + nb)).abs() <= 1e-9 * (na + nb));
        // uncorrelated pairs sit at an even split
        let mut s = PairSeries::new();
        for d in 0..32u64 {
            let x = gaussian(4096, 10 + d);
            let y = gaussian(4096, 500 + d);
            let (u, l) = lane_energies(&x, &y, 1.0);
            s.push(u, l, 0.0, 1.0);
        }
        assert!(
            (s.e.pooled() - 0.5).abs() < 0.01,
            "E_lower {}",
            s.e.pooled()
        );
    }

    #[test]
    fn greedy_pairs_are_disjoint_and_take_the_best_edge_first() {
        let n = 8usize;
        // a planted perfect matching with distinct high cosines, everything else ~0
        let mut gram = vec![0.0f64; n * n];
        for i in 0..n {
            gram[i * n + i] = 1.0;
        }
        let planted = [(0, 5, 0.9), (1, 2, 0.8), (3, 6, 0.7), (4, 7, 0.6)];
        for &(a, b, c) in &planted {
            gram[a * n + b] = c;
            gram[b * n + a] = c;
        }
        let mut used = vec![false; n];
        let pairs = greedy_pairs(n, &gram, false, &mut used);
        assert_eq!(pairs.len(), 4);
        assert_eq!(pairs[0].a, 0);
        assert_eq!(pairs[0].b, 5);
        let mut seen = vec![false; n];
        for p in &pairs {
            assert!(!seen[p.a] && !seen[p.b]);
            seen[p.a] = true;
            seen[p.b] = true;
            assert!(planted.iter().any(|&(a, b, _)| a == p.a && b == p.b));
            assert_eq!(p.s, 1.0);
        }
        // signed: a negative planted edge is taken with s = -1
        let mut gram2 = vec![0.0f64; n * n];
        for i in 0..n {
            gram2[i * n + i] = 1.0;
        }
        gram2[0 * n + 1] = -0.95;
        gram2[1 * n + 0] = -0.95;
        for &(a, b, c) in &planted[1..] {
            gram2[a * n + b] = c;
            gram2[b * n + a] = c;
        }
        let pairs = greedy_pairs(n, &gram2, true, &mut used);
        assert_eq!((pairs[0].a, pairs[0].b, pairs[0].s), (0, 1, -1.0));
        assert_eq!(pairs[0].cos, 0.95);
        let nat = natural_pairs(n, &gram2);
        assert_eq!(nat[0].cos, -0.95);
        assert_eq!(nat[3].a, 6);
    }

    #[test]
    fn band_audit_splits_pairs_by_frequency_and_measures_the_nope_tail() {
        let (hd, rope) = (8usize, 4usize);
        // two heads, stride = hd: head 0 puts all rotary energy in pair 0 (fastest), head 1 in pair 1
        let mut e = vec![0.0f64; 2 * hd];
        e[0] = 5.0;
        e[2] = 5.0;
        e[8 + 1] = 3.0;
        e[8 + 3] = 3.0;
        e[8 + 4] = 8.0; // unrotated tail: 4 dims, total 8
        let mut out = BandAudit::new(rope / 2);
        audit_heads(&e, 2, hd, 0, hd, rope, &mut out);

        assert_eq!(out.heads, 2);
        // head 0: pair 0 = 5 + 5 = 10, all of it in the fast half -> 1.0; head 1: pair 1 = 6, fast half 0.0
        assert!(
            (out.hi_half.pooled() - 10.0 / 16.0).abs() < 1e-12,
            "{}",
            out.hi_half.pooled()
        );
        assert_eq!(out.profile, vec![1.0, 1.0]);
        // tail: head 0 has none (0 over 10/4 per rotary dim), head 1 has 8 over 4 dims (2.0 over 6/4)
        let nope = out.nope_over_rope.pooled();
        assert!((nope - 2.0 / 4.0).abs() < 1e-12, "{nope}");
        // the frequency formula of `rope_partial` and this audit agree: pair j <-> theta^(-2j/rope)
        let theta = 1e7f64;
        let freq = |j: usize| ((-2.0 * j as f64 / rope as f64) * theta.ln()).exp();
        assert!(freq(0) > freq(1));
        assert!((freq(1) - theta.powf(-2.0 / rope as f64)).abs() < 1e-9 * freq(1));
    }

    #[test]
    fn gaussian_band_control_is_flat() {
        let geo = Geometry {
            hidden: 64,
            nh: 4,
            nkv: 2,
            hd: 16,
            rope_dims: 8,
            theta: 1e7,
            idx_heads: 2,
            idx_dim: 16,
            layers: 1,
            attn_layers: vec![0],
        };
        let b = gaussian_band_control(
            2 * geo.hd * geo.nh,
            geo.nh,
            2 * geo.hd,
            0,
            geo.hd,
            &geo,
            32,
            3,
        );
        assert_eq!(b.heads, 128);
        // per head the share of a 4-pair head in 2 pairs ~ Beta(2,2) (std 0.22); pooled over 128 heads
        assert!(
            (b.hi_half.pooled() - 0.5).abs() < 0.08,
            "{}",
            b.hi_half.pooled()
        );
        assert!(
            (b.nope_over_rope.pooled() - 1.0).abs() < 0.2,
            "{}",
            b.nope_over_rope.pooled()
        );
        // every head's shares sum to 1, so the profile sums to the head count
        let total: f64 = b.profile.iter().sum::<f64>();
        assert!((total - 128.0).abs() < 1e-9, "{total}");
    }
}

//! Hyperbolic lane pairing & certified drop test on real Qwen3.6/Qwen4-35B-A3B expert matrices.
//!
//! The GGUF walk measures the trunk only: `block_count - nextn_predict_layers`, the same
//! slice the model loader keeps (the trailing blocks are the MTP draft).
//!
//! Measures how much column-pair energy concentrates into the hyperbolic upper channel
//! `upper = a + s*b` vs lower channel `lower = a - s*b` (`s in {+1, -1}`) across real
//! `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` weights, alongside matched-shape
//! Gaussian random matrices and an exact per-block Cauchy-Schwarz activation-slack bound.
//!
//! ```sh
//! cargo test -p peregrine --example algebra_lane_test
//! cargo run --release -p peregrine --example algebra_lane_test -- \
//!   --gguf /opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
//!   --rep-layers 0,19,39 --sweep-experts 32 --full-natural --gaussian-draws 64
//! ```

use apeiron::format::quant as aq;
use modelfold::arch::nht::core as nht_core;
use peregrine::serve::gguf::{dequant_raw, ggml_type_name, Gguf, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

const HIST_BINS: usize = 10_000;
const EPS_THRESHOLDS: [f64; 4] = [0.01, 0.05, 0.10, 0.20];
const DEFAULT_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairingKind {
    Natural,
    GreedyCos,
    SignedGreedyCos,
}

impl PairingKind {
    fn label(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::GreedyCos => "greedy_cos",
            Self::SignedGreedyCos => "signed_greedy_cos",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ColPair {
    a: usize,
    b: usize,
    s: f32,
    cos: f32,
}

#[derive(Clone, Debug)]
struct Histogram {
    bins: Vec<u64>,
    count: u64,
    zero_count: u64,
    max: f64,
    le_counts: [u64; 4],
}

impl Histogram {
    fn new() -> Self {
        Self {
            bins: vec![0u64; HIST_BINS],
            count: 0,
            zero_count: 0,
            max: 0.0,
            le_counts: [0u64; 4],
        }
    }

    fn record_block(&mut self, u_sq: f64, l_sq: f64) {
        let tot = u_sq + l_sq;
        if tot <= 0.0 {
            self.zero_count += 1;
            return;
        }
        let clamped = (l_sq / tot).sqrt().clamp(0.0, 1.0);
        let idx = ((clamped * HIST_BINS as f64) as usize).min(HIST_BINS - 1);
        self.bins[idx] += 1;
        self.count += 1;
        if clamped > self.max {
            self.max = clamped;
        }
        for (k, &eps) in EPS_THRESHOLDS.iter().enumerate() {
            if clamped <= eps {
                self.le_counts[k] += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        for (dst, &src) in self.bins.iter_mut().zip(&other.bins) {
            *dst += src;
        }
        self.count += other.count;
        self.zero_count += other.zero_count;
        if other.max > self.max {
            self.max = other.max;
        }
        for (dst, &src) in self.le_counts.iter_mut().zip(&other.le_counts) {
            *dst += src;
        }
    }

    fn total_blocks(&self) -> u64 {
        self.count + self.zero_count
    }

    fn zero_frac(&self) -> f64 {
        let tot = self.total_blocks();
        if tot == 0 {
            0.0
        } else {
            self.zero_count as f64 / tot as f64
        }
    }

    fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let target = ((self.count as f64) * q).ceil().max(1.0) as u64;
        let mut acc = 0u64;
        for (i, &c) in self.bins.iter().enumerate() {
            acc += c;
            if acc >= target {
                return (i as f64 + 0.5) / (HIST_BINS as f64);
            }
        }
        self.max
    }

    fn frac_le(&self, idx: usize) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.le_counts[idx] as f64 / self.count as f64
        }
    }
}

#[derive(Clone, Debug)]
struct SlackSummary {
    samples: u64,
    sum_rel_actual: f64,
    max_rel_actual: f64,
    sum_rel_bound_32: f64,
    max_rel_bound_32: f64,
    sum_tightness_32: f64,
    sum_rel_bound_256: f64,
    max_rel_bound_256: f64,
    sum_tightness_256: f64,
}

impl SlackSummary {
    fn new() -> Self {
        Self {
            samples: 0,
            sum_rel_actual: 0.0,
            max_rel_actual: 0.0,
            sum_rel_bound_32: 0.0,
            max_rel_bound_32: 0.0,
            sum_tightness_32: 0.0,
            sum_rel_bound_256: 0.0,
            max_rel_bound_256: 0.0,
            sum_tightness_256: 0.0,
        }
    }

    fn merge(&mut self, other: &Self) {
        self.samples += other.samples;
        self.sum_rel_actual += other.sum_rel_actual;
        self.max_rel_actual = self.max_rel_actual.max(other.max_rel_actual);
        self.sum_rel_bound_32 += other.sum_rel_bound_32;
        self.max_rel_bound_32 = self.max_rel_bound_32.max(other.max_rel_bound_32);
        self.sum_tightness_32 += other.sum_tightness_32;
        self.sum_rel_bound_256 += other.sum_rel_bound_256;
        self.max_rel_bound_256 = self.max_rel_bound_256.max(other.max_rel_bound_256);
        self.sum_tightness_256 += other.sum_tightness_256;
    }
}

#[derive(Clone, Debug)]
struct PairingAccum {
    matrices: u64,
    u_sq_sum: f64,
    l_sq_sum: f64,
    e_lower_sum: f64,
    e_lower_sq_sum: f64,
    e_lower_min: f64,
    e_lower_max: f64,
    cos_sum: f64,
    cos_abs_sum: f64,
    pair_count: u64,
    neg_sign_count: u64,
    block32: Histogram,
    block256: Histogram,
    slack: SlackSummary,
}

impl PairingAccum {
    fn new() -> Self {
        Self {
            matrices: 0,
            u_sq_sum: 0.0,
            l_sq_sum: 0.0,
            e_lower_sum: 0.0,
            e_lower_sq_sum: 0.0,
            e_lower_min: f64::INFINITY,
            e_lower_max: 0.0,
            cos_sum: 0.0,
            cos_abs_sum: 0.0,
            pair_count: 0,
            neg_sign_count: 0,
            block32: Histogram::new(),
            block256: Histogram::new(),
            slack: SlackSummary::new(),
        }
    }

    fn merge(&mut self, other: &Self) {
        self.matrices += other.matrices;
        self.u_sq_sum += other.u_sq_sum;
        self.l_sq_sum += other.l_sq_sum;
        self.e_lower_sum += other.e_lower_sum;
        self.e_lower_sq_sum += other.e_lower_sq_sum;
        self.e_lower_min = self.e_lower_min.min(other.e_lower_min);
        self.e_lower_max = self.e_lower_max.max(other.e_lower_max);
        self.cos_sum += other.cos_sum;
        self.cos_abs_sum += other.cos_abs_sum;
        self.pair_count += other.pair_count;
        self.neg_sign_count += other.neg_sign_count;
        self.block32.merge(&other.block32);
        self.block256.merge(&other.block256);
        self.slack.merge(&other.slack);
    }

    fn pooled_lower_over_upper(&self) -> f64 {
        if self.u_sq_sum > 0.0 {
            (self.l_sq_sum / self.u_sq_sum).sqrt()
        } else {
            0.0
        }
    }

    fn pooled_e_lower(&self) -> f64 {
        let denom = self.u_sq_sum + self.l_sq_sum;
        if denom > 0.0 {
            self.l_sq_sum / denom
        } else {
            0.0
        }
    }

    fn mean_e_lower(&self) -> f64 {
        if self.matrices == 0 {
            0.0
        } else {
            self.e_lower_sum / self.matrices as f64
        }
    }

    fn std_e_lower(&self) -> f64 {
        if self.matrices < 2 {
            return 0.0;
        }
        let m = self.mean_e_lower();
        let var = (self.e_lower_sq_sum / self.matrices as f64 - m * m).max(0.0);
        var.sqrt()
    }

    fn mean_cos(&self) -> f64 {
        if self.pair_count == 0 {
            0.0
        } else {
            self.cos_sum / self.pair_count as f64
        }
    }

    fn mean_abs_cos(&self) -> f64 {
        if self.pair_count == 0 {
            0.0
        } else {
            self.cos_abs_sum / self.pair_count as f64
        }
    }

    fn neg_frac(&self) -> f64 {
        if self.pair_count == 0 {
            0.0
        } else {
            self.neg_sign_count as f64 / self.pair_count as f64
        }
    }
}

#[derive(Clone, Debug)]
struct ThreeModeAccum {
    natural: PairingAccum,
    greedy: PairingAccum,
    signed: PairingAccum,
}

impl ThreeModeAccum {
    fn new() -> Self {
        Self {
            natural: PairingAccum::new(),
            greedy: PairingAccum::new(),
            signed: PairingAccum::new(),
        }
    }

    fn merge(&mut self, other: &Self) {
        self.natural.merge(&other.natural);
        self.greedy.merge(&other.greedy);
        self.signed.merge(&other.signed);
    }
}

struct Scratch {
    wt: Vec<f32>,
    unit_cols: Vec<f32>,
    gram: Vec<f32>,
    col_norms: Vec<f64>,
    pairs: Vec<ColPair>,
    used: Vec<bool>,
    u_row_32: Vec<f64>,
    l_row_32: Vec<f64>,
    u_row_256: Vec<f64>,
    l_row_256: Vec<f64>,
    row_l2_32: Vec<f64>,
    row_l2_256: Vec<f64>,
}

impl Scratch {
    fn new(max_rows: usize, max_cols: usize) -> Self {
        let max_elems = max_rows * max_cols;
        let max_b32 = max_cols.div_ceil(32);
        let max_b256 = max_cols.div_ceil(256);
        Self {
            wt: vec![0.0; max_elems],
            unit_cols: vec![0.0; max_elems],
            gram: vec![0.0; max_cols * max_cols],
            col_norms: vec![0.0; max_cols],
            pairs: Vec::with_capacity(max_cols / 2),
            used: vec![false; max_cols],
            u_row_32: vec![0.0; max_b32],
            l_row_32: vec![0.0; max_b32],
            u_row_256: vec![0.0; max_b256],
            l_row_256: vec![0.0; max_b256],
            row_l2_32: vec![0.0; max_rows * max_b32],
            row_l2_256: vec![0.0; max_rows * max_b256],
        }
    }

    fn ensure(&mut self, rows: usize, cols: usize) {
        let elems = rows * cols;
        if self.wt.len() < elems {
            self.wt.resize(elems, 0.0);
            self.unit_cols.resize(elems, 0.0);
        }
        if self.gram.len() < cols * cols {
            self.gram.resize(cols * cols, 0.0);
        }
        if self.col_norms.len() < cols {
            self.col_norms.resize(cols, 0.0);
        }
        if self.used.len() < cols {
            self.used.resize(cols, false);
        }
        let b32 = cols.div_ceil(32);
        let b256 = cols.div_ceil(256);
        if self.u_row_32.len() < b32 {
            self.u_row_32.resize(b32, 0.0);
            self.l_row_32.resize(b32, 0.0);
        }
        if self.u_row_256.len() < b256 {
            self.u_row_256.resize(b256, 0.0);
            self.l_row_256.resize(b256, 0.0);
        }
        if self.row_l2_32.len() < rows * b32 {
            self.row_l2_32.resize(rows * b32, 0.0);
        }
        if self.row_l2_256.len() < rows * b256 {
            self.row_l2_256.resize(rows * b256, 0.0);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct OrderedF32(u32);

impl OrderedF32 {
    fn from_f32(v: f32) -> Self {
        let bits = if v == 0.0 {
            0.0f32.to_bits()
        } else {
            v.to_bits()
        };
        let key = if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        };
        Self(key)
    }
}

impl Ord for OrderedF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl PartialOrd for OrderedF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapEntry {
    score: OrderedF32,
    u: usize,
    v: usize,
    owner: usize,
    partner: usize,
    raw_cos: u32,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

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
        // Map top 53 bits into (0, 1].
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

/// Dequantize an expert slab `[elem_off, elem_off + n_elem)` using `apeiron::format::quant` for
/// `Q4_K`/`Q6_K` and `peregrine::serve::gguf::dequant_raw` for `Q5_K` and other types.
fn dequant_expert_slab(
    g: &Gguf,
    tensor_name: &str,
    elem_off: u64,
    n_elem: u64,
) -> Result<(u32, Vec<f32>), String> {
    let (ggml_type, raw) = g.raw_range(tensor_name, elem_off, n_elem)?;
    let n = usize::try_from(n_elem).map_err(|_| String::from("n_elem overflow"))?;
    match ggml_type {
        GGML_TYPE_Q4_K => {
            if !n.is_multiple_of(aq::QK_K) {
                return Err(format!("{tensor_name}: Q4_K len {n} not a multiple of 256"));
            }
            let nb = n / aq::QK_K;
            let mut out = vec![0.0f32; n];
            let mut blk_out = [0.0f32; aq::QK_K];
            for b in 0..nb {
                let off = b * aq::Q4_K_BLOCK_BYTES;
                aq::dequant_q4_k_block(&raw[off..off + aq::Q4_K_BLOCK_BYTES], &mut blk_out)
                    .map_err(|e| format!("{tensor_name}: apeiron q4_k: {e}"))?;
                out[b * aq::QK_K..(b + 1) * aq::QK_K].copy_from_slice(&blk_out);
            }
            Ok((ggml_type, out))
        }
        GGML_TYPE_Q6_K => {
            if !n.is_multiple_of(aq::QK_K) {
                return Err(format!("{tensor_name}: Q6_K len {n} not a multiple of 256"));
            }
            let nb = n / aq::QK_K;
            let mut out = vec![0.0f32; n];
            let mut blk_out = [0.0f32; aq::QK_K];
            for b in 0..nb {
                let off = b * aq::Q6_K_BLOCK_BYTES;
                aq::dequant_q6_k_block(&raw[off..off + aq::Q6_K_BLOCK_BYTES], &mut blk_out)
                    .map_err(|e| format!("{tensor_name}: apeiron q6_k: {e}"))?;
                out[b * aq::QK_K..(b + 1) * aq::QK_K].copy_from_slice(&blk_out);
            }
            Ok((ggml_type, out))
        }
        _ => {
            let out = dequant_raw(tensor_name, ggml_type, &raw, n)?;
            Ok((ggml_type, out))
        }
    }
}

/// Transpose row-major `w[rows, cols]` into column-major `wt[cols, rows]` and fill unit-normed
/// columns `unit_cols[cols, rows]` plus `col_norms`. Returns total squared Frobenius norm.
fn prepare_columns(w: &[f32], rows: usize, cols: usize, scratch: &mut Scratch) -> f64 {
    scratch.ensure(rows, cols);
    let wt = &mut scratch.wt[..rows * cols];
    let unit = &mut scratch.unit_cols[..rows * cols];
    let norms = &mut scratch.col_norms[..cols];

    for x in norms.iter_mut() {
        *x = 0.0;
    }
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        for (c, (&v, norm)) in row.iter().zip(norms.iter_mut()).enumerate() {
            wt[c * rows + r] = v;
            *norm += f64::from(v) * f64::from(v);
        }
    }

    let mut total_sq = 0.0f64;
    for (c, &sq) in norms.iter().enumerate() {
        total_sq += sq;
        let inv = if sq > 0.0 {
            (1.0 / sq.sqrt()) as f32
        } else {
            0.0
        };
        let src = &wt[c * rows..(c + 1) * rows];
        let dst = &mut unit[c * rows..(c + 1) * rows];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
    }
    total_sq
}

#[inline]
fn dot_2x4_tile(
    a0: &[f32],
    a1: &[f32],
    b0: &[f32],
    b1: &[f32],
    b2: &[f32],
    b3: &[f32],
) -> [[f32; 4]; 2] {
    let mut s00 = [0.0f32; 8];
    let mut s01 = [0.0f32; 8];
    let mut s02 = [0.0f32; 8];
    let mut s03 = [0.0f32; 8];
    let mut s10 = [0.0f32; 8];
    let mut s11 = [0.0f32; 8];
    let mut s12 = [0.0f32; 8];
    let mut s13 = [0.0f32; 8];

    let n = a0.len();
    let chunks = n / 8;
    for k in 0..chunks {
        let o = k * 8;
        let x0: [f32; 8] = a0[o..o + 8].try_into().unwrap();
        let x1: [f32; 8] = a1[o..o + 8].try_into().unwrap();
        let y0: [f32; 8] = b0[o..o + 8].try_into().unwrap();
        let y1: [f32; 8] = b1[o..o + 8].try_into().unwrap();
        let y2: [f32; 8] = b2[o..o + 8].try_into().unwrap();
        let y3: [f32; 8] = b3[o..o + 8].try_into().unwrap();
        for l in 0..8 {
            s00[l] += x0[l] * y0[l];
            s01[l] += x0[l] * y1[l];
            s02[l] += x0[l] * y2[l];
            s03[l] += x0[l] * y3[l];
            s10[l] += x1[l] * y0[l];
            s11[l] += x1[l] * y1[l];
            s12[l] += x1[l] * y2[l];
            s13[l] += x1[l] * y3[l];
        }
    }

    let mut out = [[0.0f32; 4]; 2];
    for l in 0..8 {
        out[0][0] += s00[l];
        out[0][1] += s01[l];
        out[0][2] += s02[l];
        out[0][3] += s03[l];
        out[1][0] += s10[l];
        out[1][1] += s11[l];
        out[1][2] += s12[l];
        out[1][3] += s13[l];
    }
    for r in (chunks * 8)..n {
        let x0 = a0[r];
        let x1 = a1[r];
        let y0 = b0[r];
        let y1 = b1[r];
        let y2 = b2[r];
        let y3 = b3[r];
        out[0][0] += x0 * y0;
        out[0][1] += x0 * y1;
        out[0][2] += x0 * y2;
        out[0][3] += x0 * y3;
        out[1][0] += x1 * y0;
        out[1][1] += x1 * y1;
        out[1][2] += x1 * y2;
        out[1][3] += x1 * y3;
    }
    out
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let n = a.len();
    let chunks = n / 8;
    for k in 0..chunks {
        let o = k * 8;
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

/// Compute full symmetric `cols × cols` cosine similarity matrix in `scratch.gram`.
fn compute_cosine_gram(rows: usize, cols: usize, scratch: &mut Scratch) {
    let unit = &scratch.unit_cols[..rows * cols];
    let gram = &mut scratch.gram[..cols * cols];

    let mut i0 = 0usize;
    while i0 + 1 < cols {
        let a0 = &unit[i0 * rows..(i0 + 1) * rows];
        let a1 = &unit[(i0 + 1) * rows..(i0 + 2) * rows];

        // Diagonal 2x2 block for (i0, i0+1)
        let d01 = dot_slice(a0, a1).clamp(-1.0, 1.0);
        gram[i0 * cols + i0] = 1.0;
        gram[(i0 + 1) * cols + (i0 + 1)] = 1.0;
        gram[i0 * cols + i0 + 1] = d01;
        gram[(i0 + 1) * cols + i0] = d01;

        let mut j0 = i0 + 2;
        while j0 + 3 < cols {
            let b0 = &unit[j0 * rows..(j0 + 1) * rows];
            let b1 = &unit[(j0 + 1) * rows..(j0 + 2) * rows];
            let b2 = &unit[(j0 + 2) * rows..(j0 + 3) * rows];
            let b3 = &unit[(j0 + 3) * rows..(j0 + 4) * rows];
            let tile = dot_2x4_tile(a0, a1, b0, b1, b2, b3);
            for (di, row_vals) in tile.iter().enumerate() {
                let ii = i0 + di;
                for (dj, &raw_val) in row_vals.iter().enumerate() {
                    let jj = j0 + dj;
                    let val = raw_val.clamp(-1.0, 1.0);
                    gram[ii * cols + jj] = val;
                    gram[jj * cols + ii] = val;
                }
            }
            j0 += 4;
        }
        while j0 < cols {
            let b = &unit[j0 * rows..(j0 + 1) * rows];
            let v0 = dot_slice(a0, b).clamp(-1.0, 1.0);
            let v1 = dot_slice(a1, b).clamp(-1.0, 1.0);
            gram[i0 * cols + j0] = v0;
            gram[j0 * cols + i0] = v0;
            gram[(i0 + 1) * cols + j0] = v1;
            gram[j0 * cols + i0 + 1] = v1;
            j0 += 1;
        }
        i0 += 2;
    }
    if i0 < cols {
        gram[i0 * cols + i0] = 1.0;
    }
}

fn fill_natural_pairs(rows: usize, cols: usize, scratch: &mut Scratch) {
    assert_eq!(cols % 2, 0, "cols must be even");
    scratch.pairs.clear();
    let unit = &scratch.unit_cols[..rows * cols];
    for k in 0..(cols / 2) {
        let a = 2 * k;
        let b = a + 1;
        let cos = dot_slice(
            &unit[a * rows..(a + 1) * rows],
            &unit[b * rows..(b + 1) * rows],
        )
        .clamp(-1.0, 1.0);
        scratch.pairs.push(ColPair { a, b, s: 1.0, cos });
    }
}

fn best_partner_for(
    i: usize,
    cols: usize,
    gram: &[f32],
    used: &[bool],
    signed: bool,
) -> Option<(f32, usize, f32)> {
    let row = &gram[i * cols..(i + 1) * cols];
    let mut best_key: Option<(OrderedF32, usize, usize)> = None;
    let mut best_score = 0.0f32;
    let mut best_j = 0usize;
    let mut best_raw = 0.0f32;

    for (j, &raw) in row.iter().enumerate() {
        if j == i || used[j] {
            continue;
        }
        let score = if signed { raw.abs() } else { raw };
        let key = (OrderedF32::from_f32(score), i.min(j), i.max(j));
        let better = match best_key {
            None => true,
            Some(cur) => {
                key.0 > cur.0
                    || (key.0 == cur.0 && (key.1 < cur.1 || (key.1 == cur.1 && key.2 < cur.2)))
            }
        };
        if better {
            best_key = Some(key);
            best_score = score;
            best_j = j;
            best_raw = raw;
        }
    }
    best_key.map(|_| (best_score, best_j, best_raw))
}

/// Exact global greedy matching over `gram` using a lazy best-partner max-heap.
/// Tie-breaking matches descending `(score, -min(u,v), -max(u,v))`.
fn fill_greedy_pairs(cols: usize, signed: bool, scratch: &mut Scratch) {
    assert_eq!(cols % 2, 0, "cols must be even");
    scratch.pairs.clear();
    let used = &mut scratch.used[..cols];
    used.fill(false);
    let gram = &scratch.gram[..cols * cols];

    let mut heap = BinaryHeap::with_capacity(cols * 2);
    for i in 0..cols {
        if let Some((score, j, raw)) = best_partner_for(i, cols, gram, used, signed) {
            heap.push(HeapEntry {
                score: OrderedF32::from_f32(score),
                u: i.min(j),
                v: i.max(j),
                owner: i,
                partner: j,
                raw_cos: raw.to_bits(),
            });
        }
    }

    while scratch.pairs.len() < cols / 2 {
        let entry = heap.pop().expect("even cols always has a remaining pair");
        if used[entry.owner] {
            continue;
        }
        if used[entry.partner] {
            if let Some((score, j, raw)) = best_partner_for(entry.owner, cols, gram, used, signed) {
                heap.push(HeapEntry {
                    score: OrderedF32::from_f32(score),
                    u: entry.owner.min(j),
                    v: entry.owner.max(j),
                    owner: entry.owner,
                    partner: j,
                    raw_cos: raw.to_bits(),
                });
            }
            continue;
        }
        used[entry.owner] = true;
        used[entry.partner] = true;
        let raw = f32::from_bits(entry.raw_cos);
        let (s, cos) = if signed && raw < 0.0 {
            (-1.0f32, -raw)
        } else {
            (1.0f32, raw)
        };
        scratch.pairs.push(ColPair {
            a: entry.u,
            b: entry.v,
            s,
            cos,
        });
    }
}

/// Evaluate matrix-level, block-level (`B_w = 32` and `B_w = 256`), and optional activation-slack
/// metrics for the pairing currently in `scratch.pairs`.
fn evaluate_pairing(
    w: &[f32],
    rows: usize,
    cols: usize,
    total_w_sq: f64,
    scratch: &mut Scratch,
    accum: &mut PairingAccum,
    act_vectors: Option<&[Vec<f32>]>,
) {
    let n_pairs = cols / 2;
    debug_assert_eq!(scratch.pairs.len(), n_pairs);

    let b32 = n_pairs.div_ceil(16);
    let b256 = n_pairs.div_ceil(128);
    let compute_slack = act_vectors.is_some();

    let mut u_sq_mat = 0.0f64;
    let mut l_sq_mat = 0.0f64;

    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        scratch.u_row_32[..b32].fill(0.0);
        scratch.l_row_32[..b32].fill(0.0);
        scratch.u_row_256[..b256].fill(0.0);
        scratch.l_row_256[..b256].fill(0.0);

        for (k, p) in scratch.pairs.iter().enumerate() {
            let va = f64::from(row[p.a]);
            let vb = f64::from(p.s) * f64::from(row[p.b]);
            let u = va + vb;
            let l = va - vb;
            let uu = u * u;
            let ll = l * l;
            u_sq_mat += uu;
            l_sq_mat += ll;
            scratch.u_row_32[k / 16] += uu;
            scratch.l_row_32[k / 16] += ll;
            scratch.u_row_256[k / 128] += uu;
            scratch.l_row_256[k / 128] += ll;
        }

        for g in 0..b32 {
            let us = scratch.u_row_32[g];
            let ls = scratch.l_row_32[g];
            accum.block32.record_block(us, ls);
            if compute_slack {
                scratch.row_l2_32[r * b32 + g] = ls.sqrt();
            }
        }
        for g in 0..b256 {
            let us = scratch.u_row_256[g];
            let ls = scratch.l_row_256[g];
            accum.block256.record_block(us, ls);
            if compute_slack {
                scratch.row_l2_256[r * b256 + g] = ls.sqrt();
            }
        }
    }

    // Verify exact parallelogram law: ||U||_F^2 + ||L||_F^2 == 2 ||W||_F^2.
    let expected_two_w = 2.0 * total_w_sq;
    let sum_ul = u_sq_mat + l_sq_mat;
    debug_assert!(
        (sum_ul - expected_two_w).abs() <= 1e-4 * expected_two_w.max(1.0),
        "parallelogram mismatch: U+L={sum_ul} vs 2W={expected_two_w}"
    );

    let e_lower = if sum_ul > 0.0 { l_sq_mat / sum_ul } else { 0.0 };

    accum.matrices += 1;
    accum.u_sq_sum += u_sq_mat;
    accum.l_sq_sum += l_sq_mat;
    accum.e_lower_sum += e_lower;
    accum.e_lower_sq_sum += e_lower * e_lower;
    accum.e_lower_min = accum.e_lower_min.min(e_lower);
    accum.e_lower_max = accum.e_lower_max.max(e_lower);

    for p in &scratch.pairs {
        accum.cos_sum += f64::from(p.cos);
        accum.cos_abs_sum += f64::from(p.cos.abs());
        accum.pair_count += 1;
        if p.s < 0.0 {
            accum.neg_sign_count += 1;
        }
    }

    if let Some(xs) = act_vectors {
        let mut x_plus = vec![0.0f64; n_pairs];
        let mut slack_32 = vec![0.0f64; b32];
        let mut slack_256 = vec![0.0f64; b256];

        for x in xs {
            assert_eq!(x.len(), cols);
            slack_32.fill(0.0);
            slack_256.fill(0.0);

            for (k, p) in scratch.pairs.iter().enumerate() {
                let xa = f64::from(x[p.a]);
                let sxb = f64::from(p.s) * f64::from(x[p.b]);
                x_plus[k] = xa + sxb;
                let d = xa - sxb;
                let d2 = d * d;
                slack_32[k / 16] += d2;
                slack_256[k / 128] += d2;
            }
            for s in &mut slack_32 {
                *s = 0.5 * s.sqrt();
            }
            for s in &mut slack_256 {
                *s = 0.5 * s.sqrt();
            }

            let mut y_sq = 0.0f64;
            let mut e_sq = 0.0f64;
            let mut b32_sq = 0.0f64;
            let mut b256_sq = 0.0f64;

            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let mut y_r = 0.0f64;
                let mut y_up_r = 0.0f64;
                for (k, p) in scratch.pairs.iter().enumerate() {
                    let va = f64::from(row[p.a]);
                    let vb = f64::from(p.s) * f64::from(row[p.b]);
                    y_r += va * f64::from(x[p.a]) + f64::from(row[p.b]) * f64::from(x[p.b]);
                    y_up_r += 0.5 * (va + vb) * x_plus[k];
                }
                let e_r = y_r - y_up_r;

                let mut bound32 = 0.0f64;
                let l32_row = &scratch.row_l2_32[r * b32..(r + 1) * b32];
                for (&lval, &sl) in l32_row.iter().zip(&slack_32) {
                    bound32 += lval * sl;
                }

                let mut bound256 = 0.0f64;
                let l256_row = &scratch.row_l2_256[r * b256..(r + 1) * b256];
                for (&lval, &sl) in l256_row.iter().zip(&slack_256) {
                    bound256 += lval * sl;
                }

                assert!(
                    e_r.abs() <= bound32 + 1e-6 * bound32.max(1.0),
                    "B_w=32 Cauchy-Schwarz bound violated: |e_r|={} > B_32={bound32}",
                    e_r.abs()
                );
                assert!(
                    e_r.abs() <= bound256 + 1e-6 * bound256.max(1.0),
                    "B_w=256 Cauchy-Schwarz bound violated: |e_r|={} > B_256={bound256}",
                    e_r.abs()
                );

                y_sq += y_r * y_r;
                e_sq += e_r * e_r;
                b32_sq += bound32 * bound32;
                b256_sq += bound256 * bound256;
            }

            let y_norm = y_sq.sqrt().max(1e-30);
            let e_norm = e_sq.sqrt();
            let b32_norm = b32_sq.sqrt();
            let b256_norm = b256_sq.sqrt();

            let rel_actual = e_norm / y_norm;
            let rel_b32 = b32_norm / y_norm;
            let rel_b256 = b256_norm / y_norm;

            accum.slack.samples += 1;
            accum.slack.sum_rel_actual += rel_actual;
            accum.slack.max_rel_actual = accum.slack.max_rel_actual.max(rel_actual);
            accum.slack.sum_rel_bound_32 += rel_b32;
            accum.slack.max_rel_bound_32 = accum.slack.max_rel_bound_32.max(rel_b32);
            accum.slack.sum_rel_bound_256 += rel_b256;
            accum.slack.max_rel_bound_256 = accum.slack.max_rel_bound_256.max(rel_b256);
            if e_norm > 0.0 {
                accum.slack.sum_tightness_32 += b32_norm / e_norm;
                accum.slack.sum_tightness_256 += b256_norm / e_norm;
            }
        }
    }
}

fn evaluate_matrix_all_modes(
    w: &[f32],
    rows: usize,
    cols: usize,
    scratch: &mut Scratch,
    out: &mut ThreeModeAccum,
    act_vectors: Option<&[Vec<f32>]>,
) {
    let total_w_sq = prepare_columns(w, rows, cols, scratch);

    fill_natural_pairs(rows, cols, scratch);
    evaluate_pairing(
        w,
        rows,
        cols,
        total_w_sq,
        scratch,
        &mut out.natural,
        act_vectors,
    );

    compute_cosine_gram(rows, cols, scratch);

    fill_greedy_pairs(cols, false, scratch);
    evaluate_pairing(
        w,
        rows,
        cols,
        total_w_sq,
        scratch,
        &mut out.greedy,
        act_vectors,
    );

    fill_greedy_pairs(cols, true, scratch);
    evaluate_pairing(
        w,
        rows,
        cols,
        total_w_sq,
        scratch,
        &mut out.signed,
        act_vectors,
    );
}

fn make_act_vectors(cols: usize, n_act: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64::new(seed);
    let mut xs = Vec::with_capacity(n_act);
    for _ in 0..n_act {
        let mut x = vec![0.0f32; cols];
        rng.fill_gaussian(&mut x);
        xs.push(x);
    }
    xs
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

fn print_summary_table(title: &str, rows: &[(&str, &PairingAccum)]) {
    println!("\n=== {title} ===");
    println!(
        "{:<36} | {:>5} | {:>10} | {:>9} | {:>14} | {:>15} | {:>8} | {:>8} | {:>9} | {:>7}",
        "series / pairing",
        "mats",
        "||L||/||U||",
        "E_lower",
        "mean+-std",
        "El_min..El_max",
        "rmse_rel",
        "mean_cos",
        "abs_cos",
        "neg_s%"
    );
    println!("{}", "-".repeat(148));
    for (name, acc) in rows {
        let e = acc.pooled_e_lower();
        let el_min = if acc.matrices == 0 {
            0.0
        } else {
            acc.e_lower_min
        };
        println!(
            "{:<36} | {:>5} | {:>10.5} | {:>9.5} | {:>6.4}+/-{:<6.4} | {:>6.4}..{:<6.4}  | {:>8.5} | {:>8.5} | {:>9.5} | {:>6.2}%",
            name,
            acc.matrices,
            acc.pooled_lower_over_upper(),
            e,
            acc.mean_e_lower(),
            acc.std_e_lower(),
            el_min,
            acc.e_lower_max,
            e.sqrt(),
            acc.mean_cos(),
            acc.mean_abs_cos(),
            100.0 * acc.neg_frac()
        );
    }
}

fn print_block_table(title: &str, rows: &[(&str, &PairingAccum)]) {
    println!(
        "\n=== {title} (live blocks with ||w_b||>0; zero% = exact all-zero weight blocks) ==="
    );
    println!(
        "{:<36} | {:>10} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>7} {:>7} {:>7} {:>7} | {:>6} {:>6} {:>6}",
        "series / pairing",
        "live_blks",
        "zero%",
        "p50",
        "p90",
        "p99",
        "max",
        "<=1%",
        "<=5%",
        "<=10%",
        "<=20%",
        "l/w_50",
        "l/w_90",
        "l/w_mx"
    );
    println!("{}", "-".repeat(154));
    for (name, acc) in rows {
        for (bw, hist) in [(32usize, &acc.block32), (256usize, &acc.block256)] {
            let tag = format!("{name} [B={bw}]");
            let p50 = hist.quantile(0.50);
            let p90 = hist.quantile(0.90);
            let p99 = hist.quantile(0.99);
            let mx = hist.max;
            let rt2 = std::f64::consts::SQRT_2;
            println!(
                "{:<36} | {:>10} {:>5.2}% | {:>6.4} {:>6.4} {:>6.4} {:>6.4} | {:>6.2}% {:>6.2}% {:>6.2}% {:>6.2}% | {:>6.4} {:>6.4} {:>6.4}",
                tag,
                hist.count,
                100.0 * hist.zero_frac(),
                p50,
                p90,
                p99,
                mx,
                100.0 * hist.frac_le(0),
                100.0 * hist.frac_le(1),
                100.0 * hist.frac_le(2),
                100.0 * hist.frac_le(3),
                rt2 * p50,
                rt2 * p90,
                rt2 * mx,
            );
        }
    }
}

fn print_slack_table(title: &str, rows: &[(&str, &PairingAccum)]) {
    println!("\n=== {title} ===");
    println!(
        "{:<36} | {:>7} | {:>10} {:>10} | {:>10} {:>10} {:>8} | {:>10} {:>10} {:>8}",
        "series / pairing",
        "samples",
        "actual_avg",
        "actual_max",
        "B32_avg",
        "B32_max",
        "tight32",
        "B256_avg",
        "B256_max",
        "tight256"
    );
    println!("{}", "-".repeat(142));
    for (name, acc) in rows {
        let s = &acc.slack;
        if s.samples == 0 {
            continue;
        }
        let n = s.samples as f64;
        println!(
            "{:<36} | {:>7} | {:>10.5} {:>10.5} | {:>10.4} {:>10.4} {:>7.2}x | {:>10.4} {:>10.4} {:>7.2}x",
            name,
            s.samples,
            s.sum_rel_actual / n,
            s.max_rel_actual,
            s.sum_rel_bound_32 / n,
            s.max_rel_bound_32,
            s.sum_tightness_32 / n,
            s.sum_rel_bound_256 / n,
            s.max_rel_bound_256,
            s.sum_tightness_256 / n,
        );
    }
}

fn run_gaussian_control(
    rows: usize,
    cols: usize,
    draws: usize,
    slack_draws: usize,
    acts: &[Vec<f32>],
    seed_base: u64,
) -> ThreeModeAccum {
    (0..draws)
        .into_par_iter()
        .map_init(
            || (Scratch::new(rows, cols), vec![0.0f32; rows * cols]),
            |(scratch, w), d| {
                let mut rng =
                    SplitMix64::new(seed_base ^ ((d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                rng.fill_gaussian(w);
                let mut acc = ThreeModeAccum::new();
                let act = if d < slack_draws { Some(acts) } else { None };
                evaluate_matrix_all_modes(w, rows, cols, scratch, &mut acc, act);
                acc
            },
        )
        .reduce(ThreeModeAccum::new, |mut a, b| {
            a.merge(&b);
            a
        })
}

fn run_gguf_suite(
    gguf_path: &str,
    rep_layers: &[usize],
    sweep_experts: usize,
    full_natural: bool,
    gaussian_draws: usize,
) -> Result<(), String> {
    let t_all = Instant::now();
    let g = Gguf::open(gguf_path)?;
    let block_count = g.arch_i64("block_count").unwrap_or(40) as usize;
    let nextn = g.arch_i64("nextn_predict_layers").unwrap_or(0) as usize;
    // The MTP draft block(s) at the end of a Qwen4 file are not trunk layers: the model
    // loader drops them (`layers = blocks - nextn`), so the lane test does too.
    let n_layers = block_count.saturating_sub(nextn);
    let n_experts = g.arch_i64("expert_count").unwrap_or(256) as usize;
    let hidden = g.arch_i64("embedding_length").unwrap_or(2048) as usize;
    let moe_dff = g.arch_i64("expert_feed_forward_length").unwrap_or(512) as usize;

    println!(
        "GGUF opened: path={gguf_path}, arch={}, layers={n_layers}, experts={n_experts}, hidden={hidden}, moe_dff={moe_dff}",
        g.arch()
    );
    if nextn > 0 {
        println!(
            "MTP blocks skipped: block_count={block_count}, nextn_predict_layers={nextn}, measured trunk={n_layers}"
        );
    }

    let kinds = [
        ("ffn_gate_exps", moe_dff, hidden),
        ("ffn_up_exps", moe_dff, hidden),
        ("ffn_down_exps", hidden, moe_dff),
    ];

    // Print exact tensor inventory summary across all layers.
    println!("\n=== EXPERT TENSOR INVENTORY ===");
    for &(kind, exp_rows, exp_cols) in &kinds {
        let mut by_type: Vec<(u32, Vec<usize>)> = Vec::new();
        for l in 0..n_layers {
            let tname = format!("blk.{l}.{kind}.weight");
            let t = g
                .tensor(&tname)
                .ok_or_else(|| format!("missing tensor {tname}"))?;
            assert_eq!(
                t.dims,
                vec![exp_cols as u64, exp_rows as u64, n_experts as u64],
                "{tname} dims mismatch"
            );
            if let Some((_, list)) = by_type.iter_mut().find(|(ty, _)| *ty == t.ggml_type) {
                list.push(l);
            } else {
                by_type.push((t.ggml_type, vec![l]));
            }
        }
        for (ty, ls) in by_type {
            println!(
                "  {kind:<14} dims=[{exp_cols}, {exp_rows}, {n_experts}] ({exp_rows}x{exp_cols} per expert) type={} ({ty}) layers={ls:?}",
                ggml_type_name(ty)
            );
        }
    }

    let acts_2048 = make_act_vectors(hidden, 32, DEFAULT_SEED ^ 0x1111);
    let acts_512 = make_act_vectors(moe_dff, 32, DEFAULT_SEED ^ 0x2222);

    // 1. Representative layers: all 256 experts, all 3 pairings, plus activation slack on 32 experts.
    for &layer in rep_layers {
        let t_layer = Instant::now();
        let mut layer_res: Vec<(&str, ThreeModeAccum)> = Vec::new();
        for &(kind, rows, cols) in &kinds {
            let tname = format!("blk.{layer}.{kind}.weight");
            let per_exp = (rows * cols) as u64;
            let acts = if cols == hidden {
                &acts_2048
            } else {
                &acts_512
            };
            let res = (0..n_experts)
                .into_par_iter()
                .map_init(
                    || Scratch::new(rows, cols),
                    |scratch, e| {
                        let (_, w) = dequant_expert_slab(&g, &tname, (e as u64) * per_exp, per_exp)
                            .unwrap_or_else(|er| panic!("{tname}[{e}]: {er}"));
                        let mut acc = ThreeModeAccum::new();
                        let act_opt = if e % (n_experts / 32).max(1) == 0 {
                            Some(acts.as_slice())
                        } else {
                            None
                        };
                        evaluate_matrix_all_modes(&w, rows, cols, scratch, &mut acc, act_opt);
                        acc
                    },
                )
                .reduce(ThreeModeAccum::new, |mut a, b| {
                    a.merge(&b);
                    a
                });
            layer_res.push((kind, res));
        }
        println!(
            "\n--- Representative layer blk.{layer} (256 experts/kind, {:.1}s) ---",
            t_layer.elapsed().as_secs_f64()
        );
        let mut s_rows: Vec<(String, &PairingAccum)> = Vec::new();
        for (kind, r) in &layer_res {
            s_rows.push((
                format!("blk.{layer}.{kind} ({})", PairingKind::Natural.label()),
                &r.natural,
            ));
            s_rows.push((
                format!("blk.{layer}.{kind} ({})", PairingKind::GreedyCos.label()),
                &r.greedy,
            ));
            s_rows.push((
                format!(
                    "blk.{layer}.{kind} ({})",
                    PairingKind::SignedGreedyCos.label()
                ),
                &r.signed,
            ));
        }
        let refs: Vec<(&str, &PairingAccum)> =
            s_rows.iter().map(|(s, a)| (s.as_str(), *a)).collect();
        print_summary_table(&format!("Layer blk.{layer} Matrix Concentration"), &refs);
        print_block_table(
            &format!("Layer blk.{layer} Per-Block rho_b Distribution"),
            &refs,
        );
        print_slack_table(
            &format!("Layer blk.{layer} Certified Activation Slack"),
            &refs,
        );
    }

    // 2. Full 40-layer sweep across `sweep_experts` strided experts per layer (all 3 pairings).
    if sweep_experts > 0 {
        let t_sw = Instant::now();
        let idx_list = strided_indices(n_experts, sweep_experts);
        let mut sweep_by_kind = [
            ThreeModeAccum::new(),
            ThreeModeAccum::new(),
            ThreeModeAccum::new(),
        ];

        println!(
            "\n=== 40-LAYER STRIDED SWEEP ({} experts/layer x {} layers x 3 kinds = {} matrices) ===",
            idx_list.len(),
            n_layers,
            idx_list.len() * n_layers * 3
        );
        println!(
            "{:<5} | {:<13} | {:>8} {:>8} | {:>8} {:>8} | {:>8} {:>8} | {:>6}",
            "layer",
            "kind",
            "nat_L/U",
            "nat_El",
            "grd_L/U",
            "grd_El",
            "sgn_L/U",
            "sgn_El",
            "neg_s%"
        );
        println!("{}", "-".repeat(100));

        for l in 0..n_layers {
            for (ki, &(kind, rows, cols)) in kinds.iter().enumerate() {
                let tname = format!("blk.{l}.{kind}.weight");
                let per_exp = (rows * cols) as u64;
                let res = idx_list
                    .par_iter()
                    .map_init(
                        || Scratch::new(rows, cols),
                        |scratch, &e| {
                            let (_, w) =
                                dequant_expert_slab(&g, &tname, (e as u64) * per_exp, per_exp)
                                    .unwrap_or_else(|er| panic!("{tname}[{e}]: {er}"));
                            let mut acc = ThreeModeAccum::new();
                            evaluate_matrix_all_modes(&w, rows, cols, scratch, &mut acc, None);
                            acc
                        },
                    )
                    .reduce(ThreeModeAccum::new, |mut a, b| {
                        a.merge(&b);
                        a
                    });

                println!(
                    "blk.{:<2}| {:<13} | {:>8.5} {:>8.5} | {:>8.5} {:>8.5} | {:>8.5} {:>8.5} | {:>5.2}%",
                    l,
                    kind,
                    res.natural.pooled_lower_over_upper(),
                    res.natural.pooled_e_lower(),
                    res.greedy.pooled_lower_over_upper(),
                    res.greedy.pooled_e_lower(),
                    res.signed.pooled_lower_over_upper(),
                    res.signed.pooled_e_lower(),
                    100.0 * res.signed.neg_frac()
                );
                sweep_by_kind[ki].merge(&res);
            }
        }
        println!(
            "(40-layer strided sweep elapsed: {:.1}s)",
            t_sw.elapsed().as_secs_f64()
        );

        let mut pooled_all = ThreeModeAccum::new();
        for s in &sweep_by_kind {
            pooled_all.merge(s);
        }
        let mut s_rows: Vec<(String, &PairingAccum)> = Vec::new();
        for (ki, &(kind, _, _)) in kinds.iter().enumerate() {
            s_rows.push((
                format!("40-layer {kind} (natural)"),
                &sweep_by_kind[ki].natural,
            ));
            s_rows.push((
                format!("40-layer {kind} (greedy_cos)"),
                &sweep_by_kind[ki].greedy,
            ));
            s_rows.push((
                format!("40-layer {kind} (signed_greedy_cos)"),
                &sweep_by_kind[ki].signed,
            ));
        }
        s_rows.push(("40-layer ALL_EXPS (natural)".into(), &pooled_all.natural));
        s_rows.push(("40-layer ALL_EXPS (greedy_cos)".into(), &pooled_all.greedy));
        s_rows.push((
            "40-layer ALL_EXPS (signed_greedy_cos)".into(),
            &pooled_all.signed,
        ));
        let refs: Vec<(&str, &PairingAccum)> =
            s_rows.iter().map(|(s, a)| (s.as_str(), *a)).collect();
        print_summary_table("40-Layer Strided Sweep Pooled by Kind", &refs);
        print_block_table("40-Layer Strided Sweep Per-Block rho_b", &refs);
    }

    // 3. Full natural sweep across ALL 40 layers x ALL 256 experts x 3 kinds = 30,720 matrices.
    if full_natural {
        let t_nat = Instant::now();
        let mut nat_by_kind = [
            PairingAccum::new(),
            PairingAccum::new(),
            PairingAccum::new(),
        ];
        for l in 0..n_layers {
            for (ki, &(kind, rows, cols)) in kinds.iter().enumerate() {
                let tname = format!("blk.{l}.{kind}.weight");
                let per_exp = (rows * cols) as u64;
                let res = (0..n_experts)
                    .into_par_iter()
                    .map_init(
                        || Scratch::new(rows, cols),
                        |scratch, e| {
                            let (_, w) =
                                dequant_expert_slab(&g, &tname, (e as u64) * per_exp, per_exp)
                                    .unwrap_or_else(|er| panic!("{tname}[{e}]: {er}"));
                            let total_w_sq = prepare_columns(&w, rows, cols, scratch);
                            fill_natural_pairs(rows, cols, scratch);
                            let mut acc = PairingAccum::new();
                            evaluate_pairing(&w, rows, cols, total_w_sq, scratch, &mut acc, None);
                            acc
                        },
                    )
                    .reduce(PairingAccum::new, |mut a, b| {
                        a.merge(&b);
                        a
                    });
                nat_by_kind[ki].merge(&res);
            }
        }
        let mut nat_all = PairingAccum::new();
        for n in &nat_by_kind {
            nat_all.merge(n);
        }
        println!(
            "\n(Full 40-layer x 256-expert natural sweep: 30,720 matrices in {:.1}s)",
            t_nat.elapsed().as_secs_f64()
        );
        let rows = [
            ("all-40x256 ffn_gate_exps (natural)", &nat_by_kind[0]),
            ("all-40x256 ffn_up_exps (natural)", &nat_by_kind[1]),
            ("all-40x256 ffn_down_exps (natural)", &nat_by_kind[2]),
            ("all-40x256 ALL_EXPS (natural)", &nat_all),
        ];
        print_summary_table("Full 30,720-Matrix Natural Pairing Summary", &rows);
        print_block_table("Full 30,720-Matrix Natural Per-Block rho_b", &rows);
    }

    // 4. Matched-shape random Gaussian controls.
    if gaussian_draws > 0 {
        let t_g = Instant::now();
        let g_gate = run_gaussian_control(
            moe_dff,
            hidden,
            gaussian_draws,
            16.min(gaussian_draws),
            &acts_2048,
            DEFAULT_SEED ^ 0xaaaa_1111,
        );
        let g_down = run_gaussian_control(
            hidden,
            moe_dff,
            gaussian_draws,
            16.min(gaussian_draws),
            &acts_512,
            DEFAULT_SEED ^ 0xbbbb_2222,
        );
        println!(
            "\n(Matched Gaussian controls: {gaussian_draws} draws x 2 shapes in {:.1}s)",
            t_g.elapsed().as_secs_f64()
        );
        let g_rows = [
            ("Gaussian 512x2048 (natural)", &g_gate.natural),
            ("Gaussian 512x2048 (greedy_cos)", &g_gate.greedy),
            ("Gaussian 512x2048 (signed_greedy)", &g_gate.signed),
            ("Gaussian 2048x512 (natural)", &g_down.natural),
            ("Gaussian 2048x512 (greedy_cos)", &g_down.greedy),
            ("Gaussian 2048x512 (signed_greedy)", &g_down.signed),
        ];
        print_summary_table("Matched Random Gaussian Controls", &g_rows);
        print_block_table("Gaussian Controls Per-Block rho_b", &g_rows);
        print_slack_table("Gaussian Controls Certified Activation Slack", &g_rows);
    }

    println!(
        "\nTOTAL GGUF SUITE ELAPSED: {:.1}s",
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

fn q2mat_to_f32(m: &nht_core::Q2Mat<'_>) -> Vec<f32> {
    let mut out = vec![0.0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row(r, &mut out[r * m.cols..(r + 1) * m.cols]);
    }
    out
}

fn run_nht_suite(nht_path: &str, gaussian_draws: usize) -> Result<(), String> {
    let t_start = Instant::now();
    let m = nht_core::load(nht_path).map_err(|e| format!("nht load {nht_path}: {e}"))?;
    let moe_layers: Vec<usize> = m
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.moe.as_ref().map(|_| i))
        .collect();
    println!(
        "\nNHT opened: path={nht_path}, layers={}, moe_layers={}, routed_experts={}, hidden={}, moe_inter={}",
        m.cfg.n_layers,
        moe_layers.len(),
        m.cfg.n_routed_experts,
        m.cfg.hidden,
        m.cfg.moe_intermediate
    );
    if moe_layers.is_empty() {
        return Ok(());
    }
    let mut pick = vec![
        moe_layers[0],
        moe_layers[moe_layers.len() / 2],
        moe_layers[moe_layers.len() - 1],
    ];
    pick.sort_unstable();
    pick.dedup();
    let n_exp = m.cfg.n_routed_experts;
    let exp_idx = strided_indices(n_exp, 32.min(n_exp));
    let mut up_acc = ThreeModeAccum::new();
    let mut down_acc = ThreeModeAccum::new();

    for &li in &pick {
        let moe = m.layers[li].moe.as_ref().expect("moe layer");
        let up_res = exp_idx
            .par_iter()
            .map_init(
                || Scratch::new(m.cfg.moe_intermediate, m.cfg.hidden),
                |scratch, &e| {
                    let mat = &moe.experts_up[e];
                    let w = q2mat_to_f32(mat);
                    let mut acc = ThreeModeAccum::new();
                    evaluate_matrix_all_modes(&w, mat.rows, mat.cols, scratch, &mut acc, None);
                    acc
                },
            )
            .reduce(ThreeModeAccum::new, |mut a, b| {
                a.merge(&b);
                a
            });
        let down_res = exp_idx
            .par_iter()
            .map_init(
                || Scratch::new(m.cfg.hidden, m.cfg.moe_intermediate),
                |scratch, &e| {
                    let mat = &moe.experts_down[e];
                    let w = q2mat_to_f32(mat);
                    let mut acc = ThreeModeAccum::new();
                    evaluate_matrix_all_modes(&w, mat.rows, mat.cols, scratch, &mut acc, None);
                    acc
                },
            )
            .reduce(ThreeModeAccum::new, |mut a, b| {
                a.merge(&b);
                a
            });
        up_acc.merge(&up_res);
        down_acc.merge(&down_res);
    }

    let g_up = run_gaussian_control(
        m.cfg.moe_intermediate,
        m.cfg.hidden,
        gaussian_draws,
        0,
        &[],
        DEFAULT_SEED ^ 0xcccc_3333,
    );
    let g_down = run_gaussian_control(
        m.cfg.hidden,
        m.cfg.moe_intermediate,
        gaussian_draws,
        0,
        &[],
        DEFAULT_SEED ^ 0xdddd_4444,
    );

    let rows = [
        ("Nemotron experts_up (natural)", &up_acc.natural),
        ("Nemotron experts_up (greedy_cos)", &up_acc.greedy),
        ("Nemotron experts_up (signed_greedy)", &up_acc.signed),
        ("Gaussian up-shape (signed_greedy)", &g_up.signed),
        ("Nemotron experts_down (natural)", &down_acc.natural),
        ("Nemotron experts_down (greedy_cos)", &down_acc.greedy),
        ("Nemotron experts_down (signed_greedy)", &down_acc.signed),
        ("Gaussian down-shape (signed_greedy)", &g_down.signed),
    ];
    print_summary_table(
        &format!(
            "Nemotron-30B-A3B Cross-Check (MoE layers {:?}, {} experts/layer)",
            pick,
            exp_idx.len()
        ),
        &rows,
    );
    println!("NHT SUITE ELAPSED: {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn parse_csv_usize(s: &str) -> Result<Vec<usize>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|part| {
            part.trim()
                .parse::<usize>()
                .map_err(|e| format!("bad integer '{part}': {e}"))
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut gguf_path: Option<String> = None;
    let mut nht_path: Option<String> = None;
    let mut rep_layers = vec![0usize, 19, 39];
    let mut sweep_experts = 32usize;
    let mut full_natural = false;
    let mut gaussian_draws = 64usize;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => {
                i += 1;
                gguf_path = Some(args.get(i).expect("missing value for --gguf").clone());
            }
            "--nht" => {
                i += 1;
                nht_path = Some(args.get(i).expect("missing value for --nht").clone());
            }
            "--rep-layers" => {
                i += 1;
                let v = args.get(i).expect("missing value for --rep-layers");
                rep_layers = parse_csv_usize(v).expect("--rep-layers");
            }
            "--sweep-experts" => {
                i += 1;
                sweep_experts = args
                    .get(i)
                    .expect("missing value for --sweep-experts")
                    .parse()
                    .expect("--sweep-experts");
            }
            "--full-natural" => {
                full_natural = true;
            }
            "--gaussian-draws" => {
                i += 1;
                gaussian_draws = args
                    .get(i)
                    .expect("missing value for --gaussian-draws")
                    .parse()
                    .expect("--gaussian-draws");
            }
            other => {
                panic!(
                    "unknown arg '{other}'; usage: algebra_lane_test [--gguf PATH] [--rep-layers 0,19,39] [--sweep-experts N] [--full-natural] [--gaussian-draws N] [--nht PATH]"
                );
            }
        }
        i += 1;
    }

    if gguf_path.is_none() && nht_path.is_none() {
        eprintln!(
            "usage: algebra_lane_test --gguf <path.gguf> [--rep-layers 0,19,39] [--sweep-experts 32] [--full-natural] [--gaussian-draws 64] [--nht <path.nht>]"
        );
        std::process::exit(2);
    }

    if let Some(ref p) = gguf_path {
        run_gguf_suite(p, &rep_layers, sweep_experts, full_natural, gaussian_draws)
            .expect("GGUF suite failed");
    }
    if let Some(ref p) = nht_path {
        run_nht_suite(p, gaussian_draws).expect("NHT suite failed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apeiron::cell::{fold, fold_is_order_free, Cell, Sigma};
    use apeiron::map::keystore::{after_storing, after_storing_exact, key_cell};
    use apeiron::scalar::{Dyadic, Ring};

    #[test]
    fn algebra_readme_worked_example_and_faces() {
        let x = Cell::<i64>::of(3, 2);
        let y = Cell::<i64>::of(1, 5);

        let h = x.mul(Sigma::Hyperbolic, y);
        assert_eq!((h.a, h.b), (13, 17));
        assert_eq!(x.norm_form(Sigma::Hyperbolic), 5);
        assert_eq!(y.norm_form(Sigma::Hyperbolic), -24);
        assert_eq!(h.norm_form(Sigma::Hyperbolic), -120);
        assert_eq!(5 * (-24), -120);
        assert_eq!(x.upper(Sigma::Hyperbolic), Some(5));
        assert_eq!(x.lower(Sigma::Hyperbolic), Some(1));
        assert_eq!(y.upper(Sigma::Hyperbolic), Some(6));
        assert_eq!(y.lower(Sigma::Hyperbolic), Some(-4));
        assert_eq!(h.upper(Sigma::Hyperbolic), Some(30));
        assert_eq!(h.lower(Sigma::Hyperbolic), Some(-4));

        let e = x.mul(Sigma::Elliptic, y);
        assert_eq!((e.a, e.b), (-7, 17));
        assert_eq!(x.norm_form(Sigma::Elliptic), 13);
        assert_eq!(y.norm_form(Sigma::Elliptic), 26);
        assert_eq!(e.norm_form(Sigma::Elliptic), 338);

        assert_eq!(Sigma::Elliptic.channels(), 0);
        assert_eq!(Sigma::Parabolic.channels(), 1);
        assert_eq!(Sigma::Hyperbolic.channels(), 2);
        assert!(!Sigma::Elliptic.discards());
        assert!(!Sigma::Parabolic.discards());
        assert!(Sigma::Hyperbolic.discards());
        assert_eq!(x.upper(Sigma::Elliptic), None);
        assert_eq!(x.lower(Sigma::Parabolic), None);
        assert_eq!(x.channel(Sigma::Parabolic), Some(3));

        for s in [Sigma::Elliptic, Sigma::Parabolic, Sigma::Hyperbolic] {
            assert!(fold_is_order_free(s));
        }
        let cells = [Cell::<i64>::of(3, 2), Cell::of(1, 5), Cell::of(-2, 7)];
        let rev = [cells[2], cells[0], cells[1]];
        for s in [Sigma::Elliptic, Sigma::Parabolic, Sigma::Hyperbolic] {
            assert_eq!(fold(s, &cells), fold(s, &rev));
        }
    }

    #[test]
    fn algebra_crt_idempotents_and_zmod64_kernel() {
        let ep = Cell::<Dyadic>::idem_plus();
        let em = Cell::<Dyadic>::idem_minus();
        let s = Sigma::Hyperbolic;
        assert_eq!(ep.mul(s, ep), ep);
        assert_eq!(em.mul(s, em), em);
        assert_eq!(ep.mul(s, em), Cell::<Dyadic>::zero());
        assert_eq!(ep.add(em), Cell::<Dyadic>::one());

        let z = Cell::<Dyadic>::new(Dyadic::whole(3), Dyadic::whole(2));
        let recon = Cell::<Dyadic>::of_halves(s, z.upper(s).unwrap(), z.lower(s).unwrap()).unwrap();
        assert_eq!(recon, z);

        // Over Z/2^64, (2^63, 2^63) = (i64::MIN, i64::MIN) lies in the CRT kernel (0, 0).
        let half_word = Cell::<i64>::of(i64::MIN, i64::MIN);
        assert_ne!(half_word, Cell::<i64>::zero());
        assert_eq!(half_word.upper(s), Some(0));
        assert_eq!(half_word.lower(s), Some(0));

        // Shared lane parity: (a + b) - (a - b) = 2b is always even mod 2^64.
        for a in -8i64..=8 {
            for b in -8i64..=8 {
                let c = Cell::<i64>::of(a, b);
                let u = c.upper(s).unwrap();
                let l = c.lower(s).unwrap();
                assert_eq!(u & 1, l & 1, "shared parity failed for ({a}, {b})");
            }
        }

        // Newton modular inverse for odd norm N(3, 2) = 5 in Z/2^64.
        let n = 5i64;
        let mut inv = n;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2i64.wrapping_sub(n.wrapping_mul(inv)));
        }
        assert_eq!(n.wrapping_mul(inv), 1);

        // after_storing (scale-2 over i64) vs after_storing_exact (idempotent over Dyadic).
        let k_i64 = key_cell(3i64, 1i64);
        let once = after_storing(s, k_i64);
        let twice = after_storing(s, once);
        assert_eq!(once, Cell::of(4, 4));
        assert_eq!(twice, Cell::of(8, 8));

        let k_dy = key_cell(Dyadic::whole(3), Dyadic::whole(1));
        let exact_once = after_storing_exact(s, k_dy);
        let exact_twice = after_storing_exact(s, exact_once);
        assert_eq!(exact_once, exact_twice);
        assert_eq!(exact_once.lower(s), Some(Dyadic::ZERO));
    }

    #[test]
    fn lane_math_parallelogram_and_edge_cases() {
        let rows = 16usize;
        let cols = 64usize;
        let mut scratch = Scratch::new(rows, cols);

        // Identical pairs: w_{2k} == w_{2k+1} -> lower == 0 -> E_lower == 0.
        let mut w_ident = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for k in 0..(cols / 2) {
                let val = ((r * 7 + k * 3 + 1) as f32) * 0.25;
                w_ident[r * cols + 2 * k] = val;
                w_ident[r * cols + 2 * k + 1] = val;
            }
        }
        let acts = make_act_vectors(cols, 4, DEFAULT_SEED ^ 0x4242);
        let mut out_ident = ThreeModeAccum::new();
        evaluate_matrix_all_modes(
            &w_ident,
            rows,
            cols,
            &mut scratch,
            &mut out_ident,
            Some(&acts),
        );
        assert!(out_ident.natural.pooled_e_lower() < 1e-12);
        assert!(out_ident.natural.slack.max_rel_actual < 1e-6);

        // Anti-correlated pairs: w_{2k+1} = -w_{2k}, paired at distance (col k vs col k+32) so
        // natural order doesn't cancel while signed greedy finds s = -1 and zeroes lower.
        let mut w_anti = vec![0.0f32; rows * cols];
        let mut rng = SplitMix64::new(DEFAULT_SEED ^ 0x7777);
        let mut base_cols = vec![0.0f32; rows * (cols / 2)];
        rng.fill_gaussian(&mut base_cols);
        for r in 0..rows {
            for k in 0..(cols / 2) {
                let v = base_cols[r * (cols / 2) + k];
                w_anti[r * cols + k] = v;
                w_anti[r * cols + (cols / 2) + k] = -v;
            }
        }
        let mut out_anti = ThreeModeAccum::new();
        evaluate_matrix_all_modes(
            &w_anti,
            rows,
            cols,
            &mut scratch,
            &mut out_anti,
            Some(&acts),
        );
        assert!(out_anti.signed.pooled_e_lower() < 1e-10);
        assert!((out_anti.signed.neg_frac() - 1.0).abs() < 1e-12);
        assert!(out_anti.greedy.pooled_e_lower() > 0.2);
    }

    #[test]
    fn lazy_global_greedy_matches_sorted_edge_reference() {
        let rows = 32usize;
        let cols = 64usize;
        let mut rng = SplitMix64::new(DEFAULT_SEED ^ 0x9999);
        let mut w = vec![0.0f32; rows * cols];
        rng.fill_gaussian(&mut w);

        let mut scratch = Scratch::new(rows, cols);
        prepare_columns(&w, rows, cols, &mut scratch);
        compute_cosine_gram(rows, cols, &mut scratch);

        for signed in [false, true] {
            fill_greedy_pairs(cols, signed, &mut scratch);
            let got = scratch.pairs.clone();

            // Brute-force sorted-edge global greedy reference.
            let mut edges: Vec<(OrderedF32, usize, usize, f32)> = Vec::new();
            for u in 0..cols {
                for v in (u + 1)..cols {
                    let raw = scratch.gram[u * cols + v];
                    let score = if signed { raw.abs() } else { raw };
                    edges.push((OrderedF32::from_f32(score), u, v, raw));
                }
            }
            edges.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut used = vec![false; cols];
            let mut ref_pairs = Vec::new();
            for (_, u, v, raw) in edges {
                if !used[u] && !used[v] {
                    used[u] = true;
                    used[v] = true;
                    let s = if signed && raw < 0.0 { -1.0 } else { 1.0 };
                    ref_pairs.push((u, v, s));
                }
            }
            assert_eq!(got.len(), ref_pairs.len());
            for (g, r) in got.iter().zip(&ref_pairs) {
                assert_eq!((g.a, g.b, g.s), *r, "mismatch for signed={signed}");
            }
        }
    }

    #[test]
    fn gaussian_control_sanity() {
        let acts = make_act_vectors(256, 4, DEFAULT_SEED ^ 0x5555);
        let acc = run_gaussian_control(64, 256, 16, 4, &acts, DEFAULT_SEED ^ 0x1234);
        let e = acc.natural.pooled_e_lower();
        let r = acc.natural.pooled_lower_over_upper();
        assert!(
            (0.45..=0.55).contains(&e),
            "unexpected Gaussian E_lower={e}"
        );
        assert!((0.90..=1.10).contains(&r), "unexpected Gaussian L/U={r}");
        assert!(acc.signed.pooled_e_lower() < acc.natural.pooled_e_lower());
    }
}

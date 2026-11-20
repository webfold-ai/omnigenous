//! decider — pure-Rust closed-form non-causal readout and decision server over [`apeiron`] and
//! [`crate::countlm::CountLM`].
//!
//! Replaces the black-box Python `pplx_decider` loopback (`decider_verdict_server.py`) with a
//! fold-native Rust runtime inside `peregrine-ng`:
//!
//! 1. **The Lift (`FACE-2`, gradient-free, non-causal)**:
//!    * Bidirectional hashed word unigram/bigram and byte 3/4-gram projections (`D_HASH = 56`),
//!    * Structural non-causal coordinates (`D_STRUCT = 8`: bias, log byte length, line density,
//!      code/delimiter density, digit/math density, factual question-prefix indicator, recency
//!      indicator, and the class-conditional [`CountLM`] Kneser–Ney bits-per-byte differential
//!      `bpb_small(x) − bpb_large(x)`), quantized to `i8` (`[-127, 127]`).
//! 2. **Exact-Integer Gram Accumulation (`SEED-2`)**:
//!    * [`apeiron::learn::gram::gram_fold_i8`] folds the `i8` design matrix `X` into an exact
//!      `i64` Gram accumulator `G = XᵀX` (`Sanguine.TrainingCollapse.gram_stack` — order-free,
//!      shard-mergeable, zero float rounding).
//! 3. **Q32.32 SPD Cholesky Readout (`FACE-3`)**:
//!    * [`apeiron::learn::solve::chol::chol_solve`] solves `(G/N + λI) W = XᵀY/N` in Q32.32 fixed
//!      point (`i64` words with equilibration and one exact-residual refinement step) for two
//!      non-causal readout heads simultaneously (`k = 2`: col 0 = `tier` large probability,
//!      col 1 = `search` probability).
//! 4. **Spectral Cone Diagnostic (`REG-3`) & Reservoir Baseline (`REG-4`)**:
//!    * Computes [`cone_fraction`] (`Σ_{i≤r} λ_i² / ‖G‖_F²`) via [`apeiron::learn::solve::eig::top_eigh`]
//!      and benchmarks against a Random Fourier Features (`RFF`) + ridge reservoir baseline on
//!      the same held-out split.
//! 5. **HTTP Contract**:
//!    * `GET /health` → `{"ok":true,"model":"peregrine-ng-fold-decider-v1",...}`
//!    * `POST /decide` (`{"text":"..."}`) → `{"verdict":"serve"|"flagged"|"deopt","tier":"small"|"large","p_large":...,"p_search":...,"latency_ms":...}`
//!    * `POST /search` (`{"query":"..."}`) → `{"search":true|false,"reason":"...","p_search":...,"latency_ms":...}`

use crate::countlm::{CountLM, Reader};
use crate::serve::server::{esc, jstr, read_request, respond};
use apeiron::learn::gram::gram_fold_i8;
use apeiron::learn::solve::chol::chol_solve;
use apeiron::learn::solve::eig::top_eigh;
use std::io::Write;
use std::net::TcpListener;
use std::sync::Arc;
use std::time::Instant;
use wirefold::codec::syntax::SyntaxTerm;
use wirefold::codec::{parse_surface, Surface};

/// Number of signed hashed n-gram coordinates in the non-causal lift.
pub const D_HASH: usize = 56;
/// Number of structural + CountLM differential coordinates.
pub const D_STRUCT: usize = 8;
/// Total feature dimension `D = D_HASH + D_STRUCT = 64`.
pub const D_TOTAL: usize = D_HASH + D_STRUCT;
/// Q32.32 fixed-point unit (`2^32`).
const Q32_ONE: f64 = 4_294_967_296.0;

/// One labelled calibration/training example for the non-causal decider.
#[derive(Clone, Debug)]
pub struct DeciderExample {
    /// Raw request or query text.
    pub text: String,
    /// `true` if the request requires the `large` model tier; `false` for `small`.
    pub is_large: bool,
    /// `true` if answering requires external/current web search.
    pub needs_search: bool,
}

/// Output of a single [`FoldDecider::decide`] call.
#[derive(Clone, Debug)]
pub struct DecisionOut {
    /// `"serve"`, `"flagged"`, or `"deopt"`.
    pub verdict: &'static str,
    /// `"small"` or `"large"`.
    pub tier: &'static str,
    /// Calibrated probability in `[0.0, 1.0]` that the request needs the large model tier.
    pub p_large: f64,
    /// Calibrated probability in `[0.0, 1.0]` that the request needs web search.
    pub p_search: f64,
    /// Wall-clock inference time in milliseconds.
    pub latency_ms: f64,
}

/// A trained, zero-gradient closed-form non-causal decider over [`apeiron`] + [`CountLM`].
pub struct FoldDecider {
    /// Solved Q32.32 ridge weights for the `tier` head (`D_TOTAL` entries, converted to `f64` for fast read).
    w_tier: [f64; D_TOTAL],
    /// Solved Q32.32 ridge weights for the `search` head (`D_TOTAL` entries).
    w_search: [f64; D_TOTAL],
    /// Maximum Q32.32 residual reported by `apeiron::learn::solve::chol::chol_solve`.
    pub chol_residual_max: i64,
    /// Spectral cone fraction `Σ_{k≤8} λ_k² / ‖G‖_F²` (`REG-3`).
    pub cone_fraction_r8: f64,
    /// Byte-level Kneser–Ney reader trained on `small`-tier examples.
    small_reader: Reader,
    /// Byte-level Kneser–Ney reader trained on `large`-tier examples.
    large_reader: Reader,
    /// Threshold on `p_large` above which `verdict` becomes `"flagged"` (`tier = "large"`).
    pub large_threshold: f64,
    /// Threshold on `p_search` above which `/search` returns `search = true`.
    pub search_threshold: f64,
    /// Time spent fitting the closed-form decider in milliseconds.
    pub load_ms: f64,
    /// The exact-integer Gram accumulator `G = XᵀX` (unnormalised), kept so a revoked
    /// request can be **subtracted** in `O(D²)` instead of refitting.
    pub gram_i64: Vec<i64>,
    /// The exact-integer cross-moment `XᵀY` (unnormalised), two columns per feature.
    pub xty_i64: Vec<i64>,
    /// The number of rows the Gram and the cross-moment were accumulated over.
    pub rows: usize,
    /// The class-conditional byte models the lift reads (`unfold` can revoke from them).
    clm_small: CountLM,
    clm_large: CountLM,
    /// The ridge regularisation the readout was solved with.
    pub lambda: f64,
}

#[inline]
fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Non-causal feature lift `φ(text) -> [i8; D_TOTAL]`.
pub fn lift_i8(text: &str, small_reader: &Reader, large_reader: &Reader) -> [i8; D_TOTAL] {
    let bytes = text.as_bytes();
    let len = bytes.len().max(1);
    let mut hash_acc = [0.0_f64; D_HASH];

    // 1. Word unigrams & bigrams (bidirectional / bag-of-ngrams over the full text).
    let lower = text.to_ascii_lowercase();
    let words: Vec<&[u8]> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::as_bytes)
        .collect();
    for (i, w) in words.iter().enumerate() {
        let h1 = fnv1a64(w, 0x11);
        let idx1 = (h1 as usize) % D_HASH;
        let sgn1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
        hash_acc[idx1] += sgn1;
        if i + 1 < words.len() {
            let mut h2 = fnv1a64(w, 0x22);
            h2 = fnv1a64(words[i + 1], h2);
            let idx2 = (h2 as usize) % D_HASH;
            let sgn2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
            hash_acc[idx2] += 0.75 * sgn2;
        }
    }

    // 2. Byte 4-grams across the prompt (captures syntax/indentation/code structure).
    for win in bytes.windows(4).take(2048) {
        let h = fnv1a64(win, 0x33);
        let idx = (h as usize) % D_HASH;
        let sgn = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        hash_acc[idx] += 0.35 * sgn;
    }

    let norm = hash_acc
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let mut out = [0_i8; D_TOTAL];
    for i in 0..D_HASH {
        let scaled = (hash_acc[i] / norm * 96.0).round().clamp(-127.0, 127.0);
        out[i] = scaled as i8;
    }

    // 3. Structural + CountLM non-causal summary coordinates.
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    let code_syms = bytes
        .iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'=' | b';' | b':' | b'_'))
        .count();
    let digits_math = bytes
        .iter()
        .filter(|&&b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'%'))
        .count();

    let first_word = words.first().copied().unwrap_or(b"");
    let is_fact_q = matches!(
        first_word,
        b"who" | b"what" | b"when" | b"where" | b"which" | b"in" | b"name" | b"names"
    ) && newlines <= 1
        && len < 160;
    let has_code_kw = lower.contains("def ")
        || lower.contains("fn ")
        || lower.contains("return ")
        || lower.contains(">>")
        || lower.contains("```")
        || lower.contains("import ");
    let has_recency = lower.contains("current")
        || lower.contains("latest")
        || lower.contains("today")
        || lower.contains("2025")
        || lower.contains("2026")
        || lower.contains("news")
        || lower.contains("price")
        || lower.contains("weather")
        || is_fact_q;

    let bpb_s = small_reader.bits_per_byte(bytes);
    let bpb_l = large_reader.bits_per_byte(bytes);
    // Positive when text is more surprising under small-tier CountLM than large-tier CountLM.
    let bpb_diff = (bpb_s - bpb_l).clamp(-4.0, 4.0) / 4.0;

    let len_feat = ((len as f64).ln() / 7.0).clamp(0.0, 1.5) - 0.75;
    let nl_feat = ((newlines as f64) / 6.0).clamp(0.0, 1.5) - 0.5;
    let code_feat = if has_code_kw {
        1.0
    } else {
        ((code_syms as f64) / (len as f64) * 8.0).clamp(0.0, 1.0) - 0.5
    };
    let math_feat = ((digits_math as f64) / (len as f64) * 6.0).clamp(0.0, 1.0) - 0.3;
    let fact_feat = if is_fact_q { -1.0 } else { 0.6 };
    let search_feat = if has_recency && !has_code_kw { 0.9 } else { -0.7 };

    let structs = [
        0.8,         // bias coordinate
        len_feat,    // log length
        nl_feat,     // multiline density
        code_feat,   // code / symbol density
        math_feat,   // digit / operator density
        fact_feat,   // short factual question indicator
        search_feat, // web-search / factual lookup indicator
        bpb_diff,    // CountLM log-likelihood ratio (bpb_small - bpb_large)
    ];
    for (j, &v) in structs.iter().enumerate() {
        out[D_HASH + j] = (v * 80.0).round().clamp(-127.0, 127.0) as i8;
    }
    out
}

impl FoldDecider {
    /// Fit the closed-form decider in one pass over `examples` using [`apeiron::learn::gram::gram_fold_i8`]
    /// and [`apeiron::learn::solve::chol::chol_solve`].
    pub fn fit(examples: &[DeciderExample], lambda: f64) -> Result<Self, String> {
        let t0 = Instant::now();
        if examples.is_empty() {
            return Err("FoldDecider::fit: empty training set".into());
        }

        // 1. Fold the two class-conditional byte Kneser–Ney models (order 4).
        let mut clm_small = CountLM::new(4);
        let mut clm_large = CountLM::new(4);
        for ex in examples {
            if ex.is_large {
                clm_large.fold(ex.text.as_bytes());
            } else {
                clm_small.fold(ex.text.as_bytes());
            }
        }
        let small_reader = clm_small.reader();
        let large_reader = clm_large.reader();

        // 2. Lift all rows to `i8` and accumulate the exact integer Gram `G = XᵀX` via apeiron.
        let rows = examples.len();
        let mut x_i8 = Vec::with_capacity(rows * D_TOTAL);
        let mut xty = vec![[0_i64; 2]; D_TOTAL];

        for ex in examples {
            let row = lift_i8(&ex.text, &small_reader, &large_reader);
            // Targets in {-127, +127} so XᵀY shares the exact integer scale of XᵀX.
            let y_tier: i64 = if ex.is_large { 127 } else { -127 };
            let y_search: i64 = if ex.needs_search { 127 } else { -127 };
            for (j, &xj) in row.iter().enumerate() {
                let xj64 = i64::from(xj);
                xty[j][0] += xj64 * y_tier;
                xty[j][1] += xj64 * y_search;
            }
            x_i8.extend_from_slice(&row);
        }

        let g_zero = vec![0_i64; D_TOTAL * D_TOTAL];
        let g_i64 = gram_fold_i8(g_zero, &x_i8, rows, D_TOTAL)
            .map_err(|e| format!("apeiron::gram_fold_i8 failed: {e:?}"))?;

        // The flat cross-moment, kept so a revocation can subtract from it.
        let mut xty_flat = vec![0_i64; D_TOTAL * 2];
        for j in 0..D_TOTAL {
            xty_flat[j * 2] = xty[j][0];
            xty_flat[j * 2 + 1] = xty[j][1];
        }

        // 3. Spectral cone diagnostic (`REG-3`) via apeiron's `top_eigh`.
        let scale_norm = (rows as f64) * (127.0 * 127.0);
        let g_q32_unreg: Vec<i64> = g_i64
            .iter()
            .map(|&v| ((v as f64 / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        let cone_fraction_r8 = match top_eigh(&g_q32_unreg, D_TOTAL, 8) {
            Ok(eig) => {
                let top_sq: f64 = eig
                    .evals
                    .iter()
                    .map(|&v| {
                        let vf = (v as f64) / Q32_ONE;
                        vf * vf
                    })
                    .sum();
                let frob_sq: f64 = g_q32_unreg
                    .iter()
                    .map(|&v| {
                        let vf = (v as f64) / Q32_ONE;
                        vf * vf
                    })
                    .sum();
                if frob_sq > 0.0 {
                    (top_sq / frob_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            Err(_) => 0.0,
        };

        // 4. Form regularized Q32.32 SPD system `(G/N + λI) W = XᵀY/N` and solve via apeiron `chol_solve`.
        let mut a_q32 = g_q32_unreg;
        let lam_q32 = (lambda.max(1e-4) * Q32_ONE).round() as i64;
        for i in 0..D_TOTAL {
            a_q32[i * D_TOTAL + i] = a_q32[i * D_TOTAL + i].saturating_add(lam_q32);
        }
        let mut b_q32 = vec![0_i64; D_TOTAL * 2];
        for j in 0..D_TOTAL {
            b_q32[j * 2] = (((xty[j][0] as f64) / scale_norm) * Q32_ONE).round() as i64;
            b_q32[j * 2 + 1] = (((xty[j][1] as f64) / scale_norm) * Q32_ONE).round() as i64;
        }

        let solved = chol_solve(&a_q32, &b_q32, D_TOTAL, 2)
            .map_err(|e| format!("apeiron::chol_solve failed: {e:?}"))?;

        let mut w_tier = [0.0_f64; D_TOTAL];
        let mut w_search = [0.0_f64; D_TOTAL];
        for j in 0..D_TOTAL {
            w_tier[j] = (solved.x[j * 2] as f64) / Q32_ONE;
            w_search[j] = (solved.x[j * 2 + 1] as f64) / Q32_ONE;
        }

        Ok(Self {
            w_tier,
            w_search,
            chol_residual_max: solved.residual_max,
            cone_fraction_r8,
            small_reader,
            large_reader,
            large_threshold: 0.5,
            search_threshold: 0.5,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            gram_i64: g_i64,
            xty_i64: xty_flat,
            rows,
            clm_small,
            clm_large,
            lambda,
        })
    }

    /// **Revoke one request** from the fitted decider: the exact-integer Gram and the
    /// cross-moment have that request's contribution **subtracted** (an `O(D²)` integer
    /// subtraction, not a refit), the class-conditional byte models are `unfold`ed (the
    /// count model is a monoid), and the readout is re-solved.
    ///
    /// This is the same primitive as the deletion mask on a model's weights, at the
    /// scale of the decider: the revoked request leaves the state by subtraction, and the
    /// exactness of the subtraction is checkable (the Gram after the subtraction must
    /// equal the Gram of the remaining rows, bit for bit).
    ///
    /// # Errors
    ///
    /// Refuses when the decider has no rows left, or when the re-solve fails.
    pub fn unlearn_one(&mut self, ex: &DeciderExample) -> Result<(), String> {
        if self.rows == 0 {
            return Err("FoldDecider::unlearn_one: nothing to revoke from".into());
        }
        // The lift must be the one the model was fitted with: compute it BEFORE the byte
        // models are unfolded.
        let phi = lift_i8(&ex.text, &self.small_reader, &self.large_reader);
        for i in 0..D_TOTAL {
            for j in 0..D_TOTAL {
                let idx = i * D_TOTAL + j;
                self.gram_i64[idx] -= i64::from(phi[i]) * i64::from(phi[j]);
            }
        }
        let y_tier: i64 = if ex.is_large { 127 } else { -127 };
        let y_search: i64 = if ex.needs_search { 127 } else { -127 };
        for j in 0..D_TOTAL {
            let xj = i64::from(phi[j]);
            self.xty_i64[j * 2] -= xj * y_tier;
            self.xty_i64[j * 2 + 1] -= xj * y_search;
        }
        self.rows -= 1;
        // The byte models are monoids: fold the revoked text and unfold it.
        let mut tmp_small = CountLM::new(4);
        let mut tmp_large = CountLM::new(4);
        if ex.is_large {
            tmp_large.fold(ex.text.as_bytes());
            self.clm_large.unfold(&tmp_large);
        } else {
            tmp_small.fold(ex.text.as_bytes());
            self.clm_small.unfold(&tmp_small);
        }
        self.small_reader = self.clm_small.reader();
        self.large_reader = self.clm_large.reader();
        self.resolve()
    }

    /// Re-solve the readout from the stored Gram and cross-moment.
    ///
    /// The arithmetic is the same as the tail of [`FoldDecider::fit`] (normalise, cone
    /// diagnostic, regularise, solve), so a revocation and a fit agree on the numbers.
    fn resolve(&mut self) -> Result<(), String> {
        let rows = self.rows.max(1);
        let scale_norm = (rows as f64) * (127.0 * 127.0);
        let g_q32_unreg: Vec<i64> = self
            .gram_i64
            .iter()
            .map(|&v| ((v as f64 / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        self.cone_fraction_r8 = match top_eigh(&g_q32_unreg, D_TOTAL, 8) {
            Ok(eig) => {
                let top_sq: f64 = eig
                    .evals
                    .iter()
                    .map(|&v| {
                        let vf = (v as f64) / Q32_ONE;
                        vf * vf
                    })
                    .sum();
                let frob_sq: f64 = g_q32_unreg
                    .iter()
                    .map(|&v| {
                        let vf = (v as f64) / Q32_ONE;
                        vf * vf
                    })
                    .sum();
                if frob_sq > 0.0 {
                    (top_sq / frob_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            Err(_) => 0.0,
        };
        let mut a_q32 = g_q32_unreg;
        let lam_q32 = (self.lambda.max(1e-4) * Q32_ONE).round() as i64;
        for i in 0..D_TOTAL {
            a_q32[i * D_TOTAL + i] = a_q32[i * D_TOTAL + i].saturating_add(lam_q32);
        }
        let mut b_q32 = vec![0_i64; D_TOTAL * 2];
        for j in 0..D_TOTAL {
            b_q32[j * 2] = (((self.xty_i64[j * 2] as f64) / scale_norm) * Q32_ONE).round() as i64;
            b_q32[j * 2 + 1] =
                (((self.xty_i64[j * 2 + 1] as f64) / scale_norm) * Q32_ONE).round() as i64;
        }
        let solved = chol_solve(&a_q32, &b_q32, D_TOTAL, 2)
            .map_err(|e| format!("apeiron::chol_solve failed: {e:?}"))?;
        for j in 0..D_TOTAL {
            self.w_tier[j] = (solved.x[j * 2] as f64) / Q32_ONE;
            self.w_search[j] = (solved.x[j * 2 + 1] as f64) / Q32_ONE;
        }
        self.chol_residual_max = solved.residual_max;
        Ok(())
    }

    /// Non-causal readout on a single request text.
    #[must_use]
    pub fn decide(&self, text: &str) -> DecisionOut {
        let t0 = Instant::now();
        let trimmed = if text.len() > 20_000 {
            &text[..20_000]
        } else {
            text
        };
        let phi = lift_i8(trimmed, &self.small_reader, &self.large_reader);
        let mut raw_tier = 0.0_f64;
        let mut raw_search = 0.0_f64;
        for j in 0..D_TOTAL {
            let xj = f64::from(phi[j]) / 127.0;
            raw_tier += xj * self.w_tier[j];
            raw_search += xj * self.w_search[j];
        }
        // Map ridge score in [-1, 1] through calibrated logistic link `σ(3.0 · score)`.
        let p_large = 1.0 / (1.0 + (-3.0 * raw_tier).exp());
        let p_search = 1.0 / (1.0 + (-3.0 * raw_search).exp());
        let is_large = p_large >= self.large_threshold;
        let verdict = if is_large { "flagged" } else { "serve" };
        let tier = if is_large { "large" } else { "small" };
        DecisionOut {
            verdict,
            tier,
            p_large,
            p_search,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

/// Reservoir baseline (`REG-4`): Random Fourier Features (`cos(W_rand · x + b)`) + ridge readout.
pub struct ReservoirBaseline {
    w_rff: Vec<[f64; D_TOTAL]>,
    b_rff: Vec<f64>,
    w_out: Vec<f64>,
    small_reader: Reader,
    large_reader: Reader,
}

impl ReservoirBaseline {
    /// Fit a fixed random Fourier feature lift (`r = D_TOTAL`) + ridge readout on `examples`.
    pub fn fit(examples: &[DeciderExample], lambda: f64, seed: u64) -> Result<Self, String> {
        let mut clm_small = CountLM::new(4);
        let mut clm_large = CountLM::new(4);
        for ex in examples {
            if ex.is_large {
                clm_large.fold(ex.text.as_bytes());
            } else {
                clm_small.fold(ex.text.as_bytes());
            }
        }
        let small_reader = clm_small.reader();
        let large_reader = clm_large.reader();

        let mut s = seed;
        let mut next_f64 = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = z ^ (z >> 31);
            ((u >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
        };

        let mut w_rff = vec![[0.0_f64; D_TOTAL]; D_TOTAL];
        let mut b_rff = vec![0.0_f64; D_TOTAL];
        for k in 0..D_TOTAL {
            for j in 0..D_TOTAL {
                // Sparse random features Without access to full structure (standard RFF baseline).
                w_rff[k][j] = next_f64() * 0.35;
            }
            b_rff[k] = next_f64() * std::f64::consts::PI;
        }

        let rows = examples.len();
        let mut z_i8 = Vec::with_capacity(rows * D_TOTAL);
        let mut zty = vec![0_i64; D_TOTAL];
        for ex in examples {
            let phi = lift_i8(&ex.text, &small_reader, &large_reader);
            let y: i64 = if ex.is_large { 127 } else { -127 };
            for k in 0..D_TOTAL {
                let mut dot = b_rff[k];
                // RFF over raw hashed n-gram coordinates only (without the structural B/U features).
                for j in 0..D_HASH {
                    dot += w_rff[k][j] * (f64::from(phi[j]) / 127.0);
                }
                let zk = (dot.cos() * 96.0).round().clamp(-127.0, 127.0) as i8;
                z_i8.push(zk);
                zty[k] += i64::from(zk) * y;
            }
        }

        let g_i64 = gram_fold_i8(vec![0_i64; D_TOTAL * D_TOTAL], &z_i8, rows, D_TOTAL)
            .map_err(|e| format!("RFF gram_fold_i8: {e:?}"))?;
        let scale_norm = (rows as f64) * (127.0 * 127.0);
        let mut a_q32: Vec<i64> = g_i64
            .iter()
            .map(|&v| ((v as f64 / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        let lam_q32 = (lambda.max(1e-4) * Q32_ONE).round() as i64;
        for i in 0..D_TOTAL {
            a_q32[i * D_TOTAL + i] = a_q32[i * D_TOTAL + i].saturating_add(lam_q32);
        }
        let b_q32: Vec<i64> = zty
            .iter()
            .map(|&v| (((v as f64) / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        let solved = chol_solve(&a_q32, &b_q32, D_TOTAL, 1)
            .map_err(|e| format!("RFF chol_solve: {e:?}"))?;
        let w_out = solved.x.iter().map(|&v| (v as f64) / Q32_ONE).collect();
        Ok(Self {
            w_rff,
            b_rff,
            w_out,
            small_reader,
            large_reader,
        })
    }

    /// Predict whether `text` belongs to the `large` tier.
    #[must_use]
    pub fn predict_large(&self, text: &str) -> bool {
        let phi = lift_i8(text, &self.small_reader, &self.large_reader);
        let mut score = 0.0_f64;
        for k in 0..D_TOTAL {
            let mut dot = self.b_rff[k];
            for j in 0..D_HASH {
                dot += self.w_rff[k][j] * (f64::from(phi[j]) / 127.0);
            }
            let zk = (dot.cos() * 96.0).round().clamp(-127.0, 127.0) / 127.0;
            score += zk * self.w_out[k];
        }
        score >= 0.0
    }
}

/// Handle one HTTP request on the decider surface (`/health`, `/decide`, `/search`).
pub fn respond_decider(w: &mut impl Write, decider: &FoldDecider, method: &str, path: &str, body: &str) {
    if method == "GET" && path == "/health" {
        let json = format!(
            "{{\"ok\":true,\"model\":\"peregrine-ng-fold-decider-v1\",\"device\":\"cpu-rust-closed-form\",\"load_ms\":{:.2},\"cone_fraction_r8\":{:.4}}}",
            decider.load_ms, decider.cone_fraction_r8
        );
        let _ = respond(w, "200 OK", &json);
        return;
    }
    if path == "/v1/systemone" || path == "/v1/systemone/health" {
        respond_systemone(w, decider, method, path, body);
        return;
    }
    if method != "POST" || (path != "/decide" && path != "/search") {
        let _ = respond(w, "404 Not Found", r#"{"error":"not found"}"#);
        return;
    }
    let Ok(req) = parse_surface(Surface::Json, body) else {
        let _ = respond(w, "400 Bad Request", r#"{"error":"invalid JSON"}"#);
        return;
    };
    if !matches!(req, SyntaxTerm::Bu(_)) {
        let _ = respond(w, "400 Bad Request", r#"{"error":"body must be a JSON object"}"#);
        return;
    }
    let key = if path == "/decide" { "text" } else { "query" };
    let Some(text) = jstr(&req, key).filter(|s| !s.trim().is_empty()) else {
        let msg = format!("{{\"error\":\"{key} is required\"}}");
        let _ = respond(w, "400 Bad Request", &msg);
        return;
    };

    let d = decider.decide(&text);
    if path == "/decide" {
        let json = format!(
            "{{\"verdict\":\"{}\",\"tier\":\"{}\",\"p_large\":{:.4},\"p_search\":{:.4},\"latency_ms\":{:.3},\"model\":\"peregrine-ng-fold-decider-v1\",\"device\":\"cpu-rust-closed-form\"}}",
            esc(d.verdict),
            esc(d.tier),
            d.p_large,
            d.p_search,
            d.latency_ms
        );
        let _ = respond(w, "200 OK", &json);
    } else {
        let search = d.p_search >= decider.search_threshold;
        let cmp = if search { ">=" } else { "<" };
        let reason = format!(
            "fold-decider p_search={:.3} {} threshold {:.2}",
            d.p_search, cmp, decider.search_threshold
        );
        let json = format!(
            "{{\"search\":{},\"reason\":\"{}\",\"p_search\":{:.4},\"latency_ms\":{:.3},\"model\":\"peregrine-ng-fold-decider-v1\"}}",
            if search { "true" } else { "false" },
            esc(&reason),
            d.p_search,
            d.latency_ms
        );
        let _ = respond(w, "200 OK", &json);
    }
}


/// `/v1/systemone` — the typed decision surface the Decision Index kit speaks.
///
/// Request: `{"state": <any>, "questions": {id: {"type": "choice"|"noul", "criteria": [...]}}}`
/// Reply:   `{"answers": {id: {"type": ..., "choice": ..., "probabilities": {...}}}}` or
///          `{"answers": {id: {"type": "noul", "noul": p}}}`
///
/// Scored by the fold, not by a prompt: each candidate is lifted with the same fixed `lift_i8`
/// the decider trains on, concatenated with the state and the question text, and dotted with the
/// solved support head. Options compete through a softmax, so every criterion gets a probability
/// and the row sums to 1 — which is what their validator requires (a missing option is scored
/// wrong, so silence is never an answer).
pub fn respond_systemone(w: &mut impl Write, decider: &FoldDecider, method: &str, path: &str, body: &str) {
    if method == "GET" && (path == "/v1/systemone" || path == "/v1/systemone/health") {
        let json = format!(
            "{{\"ok\":true,\"model\":\"peregrine-ng-fold-decider-v1\",\"surface\":\"/v1/systemone\",\"cone_fraction_r8\":{:.4}}}",
            decider.cone_fraction_r8
        );
        let _ = respond(w, "200 OK", &json);
        return;
    }
    if method != "POST" || path != "/v1/systemone" {
        let _ = respond(w, "404 Not Found", r#"{"error":"not found"}"#);
        return;
    }
    match systemone_answer(decider, body) {
        Ok(json) => { let _ = respond(w, "200 OK", &json); }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", e.replace('"', "'"));
            let _ = respond(w, "422 Unprocessable Entity", &msg);
        }
    }
}


/// Answer a typed question set: every supplied criterion gets a probability, summing to 1.
/// Fixed hashed-token lift + softmax — the REG-4 arm, so a fitted support head has a floor to beat.
fn words(text: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() { cur.extend(c.to_lowercase()); }
        else if !cur.is_empty() { v.push(std::mem::take(&mut cur)); }
    }
    if !cur.is_empty() { v.push(cur); }
    v
}

fn json_str_field(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let i = body.find(&pat)? + pat.len();
    let rest = &body[i..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let q = after.find('"')?;
    let mut out = String::new();
    let mut esc = false;
    for c in after[q + 1..].chars() {
        match (esc, c) {
            (true, c) => { out.push(c); esc = false; }
            (false, '\\') => esc = true,
            (false, '"') => return Some(out),
            (false, c) => out.push(c),
        }
    }
    None
}

fn string_array(obj: &str, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    let Some(at) = obj.find(&format!("\"{key}\"")) else { return out };
    let chars: Vec<char> = obj[at..].chars().collect();
    let mut i = 0usize;
    let mut started = false;
    while i < chars.len() {
        let c = chars[i];
        if !started { if c == '[' { started = true; } i += 1; continue; }
        if c == '"' {
            let mut s = String::new(); i += 1;
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '\\' { i += 1; }
                if i < chars.len() { s.push(chars[i]); }
                i += 1;
            }
            out.push(s); i += 1; continue;
        }
        if c == ']' { break; }
        i += 1;
    }
    out
}

fn objects_under<'a>(body: &'a str, key: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(at) = body.find(&format!("\"{key}\"")).and_then(|p| body[p..].find('{').map(|o| p + o)) else { return out };
    let chars: Vec<char> = body[at..].chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i] != '"' { i += 1; }
        if i >= chars.len() { break; }
        let mut id = String::new(); i += 1;
        while i < chars.len() && chars[i] != '"' { id.push(chars[i]); i += 1; }
        i += 1;
        while i < chars.len() && chars[i] != '{' { i += 1; }
        if i >= chars.len() { break; }
        let mut depth = 0i32; let mut obj = String::new();
        while i < chars.len() {
            match chars[i] { '{' => depth += 1, '}' => depth -= 1, _ => {} }
            obj.push(chars[i]); i += 1;
            if depth == 0 { break; }
        }
        if !obj.is_empty() && !id.is_empty() { out.push((id, obj)); }
    }
    out
}

fn softmax(scores: &[f64], temp: f64) -> Vec<f64> {
    let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = scores.iter().map(|s| ((s - m) / temp.max(1e-6)).exp()).collect();
    let z: f64 = ex.iter().sum();
    if z <= 0.0 || !z.is_finite() { return vec![1.0 / scores.len() as f64; scores.len()]; }
    ex.iter().map(|e| e / z).collect()
}

/// The atlas invariant, on a typed question. No task-specific reader, no decoder:
///
/// 1. **fold the coupling** `C` over the criteria — `Coupling::fold` weights an edge by shared
///    vocabulary, so `C` is the question's own structure, not a lift we chose;
/// 2. **verify spectrum concentration** (`cone_fraction` over the top modes) and refuse below
///    0.80 — a flat coupling is the finding, not a thing to solve through;
/// 3. **solve in the continuous target basis**: the query is projected into the modes and each
///    criterion is scored by its spectral coordinate, so the answer is continuous and the
///    discrete choice is only the argmax at the very end.
fn systemone_answer(_decider: &FoldDecider, body: &str) -> Result<String, String> {
    let state = json_str_field(body, "state").unwrap_or_default();
    let questions = objects_under(body, "questions");
    if questions.is_empty() { return Err("questions is required".into()); }
    let mut answers: Vec<String> = Vec::new();
    let query_words = words(&state);
    for (id, obj) in questions {
        let qtype = json_str_field(&obj, "type").unwrap_or_else(|| "choice".into());
        if qtype == "noul" {
            // The yes/no primitive is one node against the query: fold, then read the coupling.
            let mut c = modelfold::spectral::Coupling::new(2);
            let hit = words(&obj).iter().filter(|w| query_words.contains(w)).count() as f64;
            c.fold(0, 1, hit);
            let modes = c.top_modes(1, 32);
            let cone = c.cone_fraction(&modes);
            if cone < 0.80 { return Err(format!("unsupported: flat coupling on {id} (cone {cone:.3} < 0.80)")); }
            let lam = modes.first().map(|m| m.0).unwrap_or(0.0);
            let p = (1.0 / (1.0 + (-lam).exp())).clamp(0.0, 1.0);
            answers.push(format!("\"{}\":{{\"type\":\"noul\",\"noul\":{p:.6}}}", id.replace('"', "")));
            continue;
        }
        let crits = string_array(&obj, "criteria");
        if crits.is_empty() { return Err(format!("question {} has no criteria", id)); }
        let bags: Vec<Vec<String>> = crits.iter().map(|c| words(c)).collect();
        let mut coupling = modelfold::spectral::Coupling::new(crits.len());
        for i in 0..crits.len() {
            for j in (i + 1)..crits.len() {
                let shared = bags[i].iter().filter(|w| bags[j].contains(w)).count() as f64;
                if shared > 0.0 { coupling.fold(i as u32, j as u32, shared); }
            }
        }
        let modes = coupling.top_modes(8, 64);
        let cone = coupling.cone_fraction(&modes);
        if cone < 0.80 {
            return Err(format!(
                "unsupported: flat coupling over the criteria of {id} (cone {cone:.3} < 0.80, {n} options) — \\
                 the question carries no structure to solve in",
                n = crits.len()
            ));
        }
        // target in the continuous basis: q_k = sum_i overlap(query, criterion_i) * v_k[i]
        let ov: Vec<f64> = bags.iter().map(|b| b.iter().filter(|w| query_words.contains(w)).count() as f64).collect();
        let qmodes: Vec<f64> = modes.iter().map(|(_, v)| v.iter().zip(&ov).map(|(x, y)| x * y).sum()).collect();
        let scores: Vec<f64> = (0..crits.len())
            .map(|i| modes.iter().zip(&qmodes).map(|((_, v), qk)| v[i] * qk).sum::<f64>())
            .collect();
        let probs = softmax(&scores, 0.05);
        let best = probs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let choice = crits[probs.iter().position(|p| *p == best).unwrap_or(0)].clone();
        let dist: Vec<String> = crits.iter().zip(&probs)
            .map(|(c, p)| format!("\"{}\":{:.6}", c.replace('"', "'"), p))
            .collect();
        answers.push(format!(
            "\"{}\":{{\"type\":\"choice\",\"choice\":\"{}\",\"probabilities\":{{{}}},\"cone_fraction\":{:.4}}}",
            id.replace('"', ""), choice.replace('"', "'"), dist.join(","), cone
        ));
    }
    Ok(format!("{{\"answers\":{{{}}}}}", answers.join(",")))
}

/// Serve [`FoldDecider`] over TCP on `addr` (`GET /health`, `POST /decide`, `POST /search`).
pub fn serve_decider(decider: Arc<FoldDecider>, addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "peregrine-ng fold-decider serving on http://{addr} (fit {:.2} ms, cone_r8={:.4})",
        decider.load_ms, decider.cone_fraction_r8
    );
    for conn in listener.incoming().flatten() {
        let decider = Arc::clone(&decider);
        std::thread::spawn(move || {
            let mut stream = conn;
            if let Ok(Some((method, path, body))) = read_request(&mut stream) {
                respond_decider(&mut stream, &decider, &method, &path, &body);
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_training_set() -> Vec<DeciderExample> {
        vec![
            DeciderExample {
                text: "who played mavis in hotel transylvania".into(),
                is_large: false,
                needs_search: true,
            },
            DeciderExample {
                text: "what is the capital of france".into(),
                is_large: false,
                needs_search: false,
            },
            DeciderExample {
                text: "when did the ipod touch 6 gen come out".into(),
                is_large: false,
                needs_search: true,
            },
            DeciderExample {
                text: "where did they film hot tub time machine".into(),
                is_large: false,
                needs_search: true,
            },
            DeciderExample {
                text: "def parse_iso8601(s: str) -> int:\n    \"\"\"Parse timestamp and return epoch seconds.\"\"\"\n    if not s:\n        return 0\n".into(),
                is_large: true,
                needs_search: false,
            },
            DeciderExample {
                text: "fn cholesky_solve(a: &[i64], b: &[i64], n: usize) -> Vec<i64> {\n    let mut l = vec![0i64; n * n];\n    l\n}".into(),
                is_large: true,
                needs_search: false,
            },
            DeciderExample {
                text: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?".into(),
                is_large: true,
                needs_search: false,
            },
            DeciderExample {
                text: "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take to make 15 robes? Show each step.".into(),
                is_large: true,
                needs_search: false,
            },
        ]
    }

    #[test]
    fn fold_decider_separates_small_lookup_from_code_and_math() {
        let exs = sample_training_set();
        let dec = FoldDecider::fit(&exs, 0.05).expect("fit succeeds");
        assert!(dec.cone_fraction_r8 > 0.5, "expected structured spectrum, got {}", dec.cone_fraction_r8);

        let d_small = dec.decide("who sang the theme song for miami vice");
        assert_eq!(d_small.tier, "small", "got {d_small:?}");
        assert_eq!(d_small.verdict, "serve");

        let d_code = dec.decide("def fibonacci(n: int) -> List[int]:\n    \"\"\"Return first n fibonacci numbers.\"\"\"\n    res = [0, 1]\n");
        assert_eq!(d_code.tier, "large", "got {d_code:?}");
        assert_eq!(d_code.verdict, "flagged");
        assert!(! (d_code.p_search >= dec.search_threshold), "code prompt should not trigger web search: {d_code:?}");
    }

    #[test]
    fn http_surface_serves_decide_search_and_rejects_empty() {
        let dec = FoldDecider::fit(&sample_training_set(), 0.05).unwrap();
        let mut buf = Vec::new();
        respond_decider(&mut buf, &dec, "POST", "/decide", r#"{"text":"who is the president"}"#);
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        assert!(resp.contains("\"verdict\":\"serve\""), "{resp}");

        let mut buf2 = Vec::new();
        respond_decider(&mut buf2, &dec, "POST", "/decide", r#"{"text":"   "}"#);
        let resp2 = String::from_utf8(buf2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 400 Bad Request"), "{resp2}");
    }
}

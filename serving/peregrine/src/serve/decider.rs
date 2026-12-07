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
//!    * [`apeiron::learn::syrk_i8::syrk_fold`] folds the `i8` design matrix `X` into an exact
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
//! 5. **HTTP Contract (text only; no image encoder or held-out probability calibration)**:
//!    * `GET /health` → `{"ok":true,"model":"peregrine-ng-fold-decider-v1",...}`
//!    * `POST /decide` (`{"text":"..."}`) → `{"verdict":"serve"|"flagged"|"deopt","tier":"small"|"large","p_large":...,"p_search":...,"latency_ms":...}`
//!    * `POST /search` (`{"query":"..."}`) → `{"search":true|false,"reason":"...","p_search":...,"latency_ms":...}`

use crate::countlm::{CountLM, Reader};
use crate::serve::server::{esc, field, jnum, jstr, read_request, respond};
use apeiron::learn::solve::chol::chol_solve;
use apeiron::learn::solve::eig::top_eigh;
use apeiron::learn::syrk_i8::syrk_fold;
use apeiron::map::hashtrinity::base64::engine::general_purpose::STANDARD;
use apeiron::map::hashtrinity::base64::Engine;
use modalities::spectral_image::{RgbImage, SpectralImage};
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
/// The text part of the lift: hashed n-grams plus the structural coordinates.
pub const D_TEXT: usize = D_HASH + D_STRUCT;
/// The image part of the lift: the fold-native image lift's coordinates per image.
pub const D_IMAGE: usize = 24;
/// Total feature dimension `D = D_TEXT + D_IMAGE = 88`.
pub const D_TOTAL: usize = D_TEXT + D_IMAGE;
/// Q32.32 fixed-point unit (`2^32`).
const Q32_ONE: f64 = 4_294_967_296.0;

const TEXT_ONLY_CAPABILITIES: &str =
    r#""input_modalities":["text"],"max_images":0,"calibrated":false"#;
const TEXT_AND_IMAGE_CAPABILITIES: &str =
    r#""input_modalities":["text","image"],"max_images":1,"calibrated":false"#;
const IMAGE_INPUT_UNSUPPORTED: &str =
    "image_input_unsupported: this FoldDecider has no image lift; omit image fields for text-only requests";
const IMAGE_URL_UNSUPPORTED: &str =
    "image_input_unsupported: image URLs are not fetched; send the pixels as an image field";
const IMAGE_LIST_UNSUPPORTED: &str =
    "image_input_unsupported: only a single `image` object is supported";

/// The capabilities this decider actually has: text always, an image only when the lift was fitted.
fn input_capabilities(decider: &FoldDecider) -> &'static str {
    if decider.has_image_lift() {
        TEXT_AND_IMAGE_CAPABILITIES
    } else {
        TEXT_ONLY_CAPABILITIES
    }
}

/// The image shapes this surface does not read: a list of images, or a URL to fetch.
///
/// Both are refused rather than ignored: a request that carries an image we did not read must
/// not be answered as if it had not.
fn unsupported_image_shape(req: &SyntaxTerm) -> Option<&'static str> {
    if field(req, "image_url").is_some() || field(req, "image_urls").is_some() {
        return Some(IMAGE_URL_UNSUPPORTED);
    }
    if field(req, "images").is_some() {
        return Some(IMAGE_LIST_UNSUPPORTED);
    }
    None
}

/// Refuse explicit image inputs before the text lift can silently discard their evidence.
/// Checks only top-level transport fields; an image filename inside state remains textual data.
/// Time `O(f)` for `f` top-level fields, space `O(1)`; no image URL is fetched or decoded.
fn has_image_input(req: &SyntaxTerm) -> bool {
    matches!(req, SyntaxTerm::Bu(fields) if fields.iter().any(|(key, _)| {
        matches!(key.as_str(), "image" | "images" | "image_url" | "image_urls")
    }))
}

/// Read the request's image field: raw RGB pixels, base64 in a JSON object.
///
/// The wire is `{"width": W, "height": H, "channels": 3, "data_base64": "..."}`. Only
/// three-channel RGB is accepted: the lift reads three planes, and accepting a channel
/// count it cannot read would be a lie about the input.
fn image_of(req: &SyntaxTerm) -> Result<Option<RgbImage>, String> {
    let Some(image) = field(req, "image") else {
        return Ok(None);
    };
    let width = jnum(image, "width")
        .filter(|v| *v >= 1.0 && v.fract() == 0.0)
        .ok_or("image.width must be a positive whole number")? as u32;
    let height = jnum(image, "height")
        .filter(|v| *v >= 1.0 && v.fract() == 0.0)
        .ok_or("image.height must be a positive whole number")? as u32;
    let channels = jnum(image, "channels")
        .filter(|v| *v == 3.0)
        .ok_or("image.channels must be 3 (RGB)")?;
    let _ = channels;
    let data = jstr(image, "data_base64").ok_or("image.data_base64 must be a string")?;
    let bytes = STANDARD
        .decode(data.as_bytes())
        .map_err(|e| format!("image.data_base64 is not valid base64: {e}"))?;
    let expected = (width as usize) * (height as usize) * 3;
    if bytes.len() != expected {
        return Err(format!(
            "image.data_base64 holds {} bytes, expected {expected} for {width}x{height} RGB",
            bytes.len()
        ));
    }
    let mut pixels = vec![0.0_f64; expected];
    for (i, b) in bytes.iter().enumerate() {
        pixels[i] = f64::from(*b) / 255.0;
    }
    Ok(Some((width, height, pixels)))
}

/// One labelled calibration/training example for the non-causal decider.
#[derive(Clone, Debug)]
pub struct DeciderExample {
    /// Raw request or query text.
    pub text: String,
    /// `true` if the request requires the `large` model tier; `false` for `small`.
    pub is_large: bool,
    /// `true` if answering requires external/current web search.
    pub needs_search: bool,
    /// The image the request carries, when it carries one: `(width, height, planar RGB)`.
    ///
    /// The image is evidence, not a label: two examples with the same text and different images
    /// are different rows, and the lift reads both.
    pub image: Option<RgbImage>,
}

/// Output of a single [`FoldDecider::decide`] call.
#[derive(Clone, Debug)]
pub struct DecisionOut {
    /// `"serve"`, `"flagged"`, or `"deopt"`.
    pub verdict: &'static str,
    /// `"small"` or `"large"`.
    pub tier: &'static str,
    /// Uncalibrated logistic score in `[0.0, 1.0]` for the large model tier.
    pub p_large: f64,
    /// Uncalibrated logistic score in `[0.0, 1.0]` for web search.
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
    /// The dimension of the basis: `D_TEXT` for a text-only decider, `D_TOTAL` with an image lift.
    ///
    /// A text-only decider pays for the text basis and nothing else: the image coordinates do not
    /// exist in its Gram, so the read is the same size it was before images existed.
    pub dim: usize,
    /// The inverse of the regularised Gram, `(G/scale + λI)⁻¹`, symmetric, `dim × dim`.
    ///
    /// Pre-solved once at fit time. A typed question adds a RANK-ONE shard to the Gram
    /// (`G + φqφqᵀ`), and Sherman-Morrison turns that into a few matrix-vector products instead of
    /// a per-question Cholesky: the question costs O(D²) rather than O(D³).
    gram_inv: Vec<f64>,
    /// The fold-native image lift, fitted on the corpus' own images. `None` for a text-only decider.
    image_lift: Option<SpectralImage>,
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

impl FoldDecider {
    /// Lift one text with **this decider's own** class-conditional readers — the same `φ` the Gram
    /// was accumulated over, so a read from it lands inside the trained basis.
    pub fn lift(&self, text: &str) -> [i8; D_TOTAL] {
        self.lift_with_image(text, None)
    }

    /// Lift one text together with the image the request carries.
    ///
    /// The image block is read by the fold-native image lift (the codebook plus the coupling
    /// modes, fitted in one pass on the corpus' own images). A request without an image leaves
    /// that block zero: the text basis is unchanged, and the image coordinates are exactly zero
    /// rather than an approximation.
    pub fn lift_with_image(&self, text: &str, image: Option<&RgbImage>) -> [i8; D_TOTAL] {
        let coords = self.image_coords(image);
        lift_i8_with_image(text, &self.small_reader, &self.large_reader, &coords)
    }

    /// The image coordinates of one image, quantized to the lift's `i8` scale.
    ///
    /// Zero when the decider has no image lift, or when the request carries no image.
    fn image_coords(&self, image: Option<&RgbImage>) -> [f32; D_IMAGE] {
        let mut out = [0.0_f32; D_IMAGE];
        let (Some(lift), Some((w, h, pixels))) = (self.image_lift.as_ref(), image) else {
            return out;
        };
        let embedded = lift.embed_image(pixels, *w, *h);
        for (slot, v) in out.iter_mut().zip(embedded.iter()) {
            *slot = (v * 96.0).round().clamp(-127.0, 127.0);
        }
        out
    }

    /// The inverse of the regularised Gram, for the rank-one anchored read.
    fn gram_inv(&self) -> &[f64] {
        &self.gram_inv
    }

    /// Whether this decider can read an image: the lift was fitted on a corpus that had one.
    #[must_use]
    pub fn has_image_lift(&self) -> bool {
        self.image_lift.is_some()
    }

    /// The cone fraction of the image lift itself (`REG-3`): how concentrated the image
    /// spectrum is. A flat image spectrum means the image block carries little.
    #[must_use]
    pub fn image_cone_fraction(&self) -> f64 {
        self.image_lift.as_ref().map_or(0.0, |l| l.cone_fraction())
    }

    /// The fitted heads as unit directions: `[tier, search]`.
    ///
    /// They are the columns of the solved readout — the only *labelled* thing in the basis — and a
    /// typed option is scored partly by how far it lies along them. That is what makes
    /// `{"criteria": ["needs the large model tier", "small tier lookup"]}` reproduce `/decide`
    /// instead of re-learning the tier axis from the words in the criterion.
    pub fn head_dirs(&self) -> [[f64; D_TOTAL]; 2] {
        let mut out = [[0.0_f64; D_TOTAL]; 2];
        for (h, w) in [&self.w_tier, &self.w_search].iter().enumerate() {
            let n = w.iter().map(|v| v * v).sum::<f64>().sqrt();
            if n > 0.0 {
                for j in 0..D_TOTAL {
                    out[h][j] = w[j] / n;
                }
            }
        }
        out
    }
}

/// Softmax over the anchored reads. Temperature 1 is not a choice: `anchor_read` returns
/// `φ̂qᵀ(Ḡ+λI)⁻¹φ̂ĉ`, a similarity between two unit vectors, so λ is already inside the score.
fn softmax(scores: &[f64], temp: f64) -> Vec<f64> {
    let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = scores
        .iter()
        .map(|s| ((s - m) / temp.max(1e-9)).exp())
        .collect();
    let z: f64 = ex.iter().sum();
    if !(z > 0.0 && z.is_finite()) {
        return vec![1.0 / scores.len().max(1) as f64; scores.len()];
    }
    ex.iter().map(|e| e / z).collect()
}

/// The inverse of a regularised Q32.32 SPD system, symmetric, in `f64`.
///
/// One Cholesky with `dim` right-hand sides, at fit time. The result is symmetrised: the exact
/// inverse is symmetric, and the fixed-point solve leaves a little drift that would otherwise show
/// up as an asymmetry in the anchored read.
fn gram_inverse(a_q32: &[i64], dim: usize) -> Result<Vec<f64>, String> {
    let mut b = vec![0_i64; dim * dim];
    for i in 0..dim {
        b[i * dim + i] = Q32_ONE as i64;
    }
    let solved = chol_solve(a_q32, &b, dim, dim)
        .map_err(|e| format!("apeiron::chol_solve (inverse) failed: {e:?}"))?;
    let mut inv = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            inv[i * dim + j] = (solved.x[i * dim + j] as f64) / Q32_ONE;
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let m = 0.5 * (inv[i * dim + j] + inv[j * dim + i]);
            inv[i * dim + j] = m;
            inv[j * dim + i] = m;
        }
    }
    Ok(inv)
}

/// `φ / ‖φ‖` over the first `dim` coordinates, so every read below is a similarity.
fn unit_lift_dim(x: &[i8; D_TOTAL], dim: usize) -> Vec<f64> {
    let mut o = vec![0.0_f64; dim];
    let n = x[..dim]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if n > 0.0 {
        for j in 0..dim {
            o[j] = f64::from(x[j]) / n;
        }
    }
    o
}

/// The anchored read of a typed question: a RANK-ONE UPDATE of the pre-solved inverse.
///
/// The question's own contribution to the statistic is the shard `φqφqᵀ`, so the matrix the read
/// needs is `A + uuᵀ` with `A = (Ḡ + λI)⁻¹` pre-solved at fit time and `u = φq/√scale`.
/// Sherman-Morrison gives `(A + uuᵀ)⁻¹ = A − (Au)(uᵀA)/(1 + uᵀAu)`, so the read is a few
/// matrix-vector products instead of a per-question Cholesky: O(D²) per question, not O(D³).
///
/// The maths is the same read the per-question Cholesky computed — the anchored shard is still
/// the question's own shard — and it is the same number, up to the fixed-point drift.
fn anchored_read(
    inv: &[f64],
    dim: usize,
    scale: f64,
    q_raw: &[f64],
    q_unit: &[f64],
    cols: &[Vec<f64>],
) -> Vec<f64> {
    // w = A u, with u the raw query lift.
    let mut w = vec![0.0_f64; dim];
    for i in 0..dim {
        let row = &inv[i * dim..i * dim + dim];
        w[i] = row.iter().zip(q_raw).map(|(a, b)| a * b).sum();
    }
    let s: f64 = q_raw.iter().zip(&w).map(|(a, b)| a * b).sum();
    let qu: f64 = q_unit.iter().zip(&w).map(|(a, b)| a * b).sum();
    let denom = scale + s;
    cols.iter()
        .map(|c| {
            let mut v = vec![0.0_f64; dim];
            for i in 0..dim {
                let row = &inv[i * dim..i * dim + dim];
                v[i] = row.iter().zip(c).map(|(a, b)| a * b).sum();
            }
            let t: f64 = q_unit.iter().zip(&v).map(|(a, b)| a * b).sum();
            let u_c: f64 = w.iter().zip(c).map(|(a, b)| a * b).sum();
            t - qu * u_c / denom
        })
        .collect()
}

/// Non-causal feature lift `φ(text) -> [i8; D_TOTAL]`, with the image block zero.
pub fn lift_i8(text: &str, small_reader: &Reader, large_reader: &Reader) -> [i8; D_TOTAL] {
    lift_i8_with_image(text, small_reader, large_reader, &[0.0_f32; D_IMAGE])
}

/// The lift of one row: the text coordinates plus the image coordinates, on the same scale.
fn lift_with_image_coords(
    text: &str,
    small_reader: &Reader,
    large_reader: &Reader,
    image_lift: &Option<SpectralImage>,
    image: Option<&RgbImage>,
) -> [i8; D_TOTAL] {
    let mut coords = [0.0_f32; D_IMAGE];
    if let (Some(lift), Some((w, h, pixels))) = (image_lift.as_ref(), image) {
        let embedded = lift.embed_image(pixels, *w, *h);
        for (slot, v) in coords.iter_mut().zip(embedded.iter()) {
            *slot = (v * 96.0).round().clamp(-127.0, 127.0);
        }
    }
    lift_i8_with_image(text, small_reader, large_reader, &coords)
}

/// Non-causal feature lift `φ(text, image) -> [i8; D_TOTAL]`.
pub fn lift_i8_with_image(
    text: &str,
    small_reader: &Reader,
    large_reader: &Reader,
    image_coords: &[f32; D_IMAGE],
) -> [i8; D_TOTAL] {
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

    let norm = hash_acc.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);

    let mut out = [0_i8; D_TOTAL];
    for i in 0..D_HASH {
        let scaled = (hash_acc[i] / norm * 96.0).round().clamp(-127.0, 127.0);
        out[i] = scaled as i8;
    }

    // 3. Structural + CountLM non-causal summary coordinates.
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    let code_syms = bytes
        .iter()
        .filter(|&&b| {
            matches!(
                b,
                b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'=' | b';' | b':' | b'_'
            )
        })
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
    let search_feat = if has_recency && !has_code_kw {
        0.9
    } else {
        -0.7
    };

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
    // The image block: the lift's own coordinates, on the same `i8` scale as the text block.
    for (j, &v) in image_coords.iter().enumerate() {
        out[D_TEXT + j] = (v * 96.0).round().clamp(-127.0, 127.0) as i8;
    }
    out
}

impl FoldDecider {
    /// Fit the closed-form decider in one pass over `examples` using [`apeiron::learn::syrk_i8::syrk_fold`]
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

        // 2. Fit the image lift on the corpus' own images: one pass, no gradient. A corpus with
        //    no image has no image lift, and the decider stays text-only.
        let images: Vec<RgbImage> = examples.iter().filter_map(|e| e.image.clone()).collect();
        let image_lift = if images.is_empty() {
            None
        } else {
            Some(SpectralImage::fit_from_images(&images, 64))
        };

        // 3. Lift all rows to `i8` and accumulate the exact integer Gram `G = XᵀX` via apeiron.
        //    The dimension is the basis this decider actually has: a text-only decider folds 64
        //    columns, an image-aware one folds 88. Nothing is paid for a block that is not there.
        let dim = if image_lift.is_some() {
            D_TOTAL
        } else {
            D_TEXT
        };
        let rows = examples.len();
        let mut x_i8 = Vec::with_capacity(rows * dim);
        let mut xty = vec![[0_i64; 2]; dim];

        for ex in examples {
            let row = lift_with_image_coords(
                &ex.text,
                &small_reader,
                &large_reader,
                &image_lift,
                ex.image.as_ref(),
            );
            // Targets in {-127, +127} so XᵀY shares the exact integer scale of XᵀX.
            let y_tier: i64 = if ex.is_large { 127 } else { -127 };
            let y_search: i64 = if ex.needs_search { 127 } else { -127 };
            for (j, &xj) in row.iter().enumerate().take(dim) {
                let xj64 = i64::from(xj);
                xty[j][0] += xj64 * y_tier;
                xty[j][1] += xj64 * y_search;
            }
            x_i8.extend_from_slice(&row[..dim]);
        }

        let g_zero = vec![0_i64; dim * dim];
        let g_i64 = syrk_fold(g_zero, &x_i8, rows, dim)
            .map_err(|e| format!("apeiron::syrk_fold failed: {e:?}"))?;

        // The flat cross-moment, kept so a revocation can subtract from it.
        let mut xty_flat = vec![0_i64; dim * 2];
        for j in 0..dim {
            xty_flat[j * 2] = xty[j][0];
            xty_flat[j * 2 + 1] = xty[j][1];
        }

        // 3. Spectral cone diagnostic (`REG-3`) via apeiron's `top_eigh`.
        let scale_norm = (rows as f64) * (127.0 * 127.0);
        let g_q32_unreg: Vec<i64> = g_i64
            .iter()
            .map(|&v| ((v as f64 / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        let cone_fraction_r8 = match top_eigh(&g_q32_unreg, dim, 8) {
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
        for i in 0..dim {
            a_q32[i * dim + i] = a_q32[i * dim + i].saturating_add(lam_q32);
        }
        let mut b_q32 = vec![0_i64; dim * 2];
        for j in 0..dim {
            b_q32[j * 2] = (((xty[j][0] as f64) / scale_norm) * Q32_ONE).round() as i64;
            b_q32[j * 2 + 1] = (((xty[j][1] as f64) / scale_norm) * Q32_ONE).round() as i64;
        }

        let solved = chol_solve(&a_q32, &b_q32, dim, 2)
            .map_err(|e| format!("apeiron::chol_solve failed: {e:?}"))?;

        let mut w_tier = [0.0_f64; D_TOTAL];
        let mut w_search = [0.0_f64; D_TOTAL];
        for j in 0..dim {
            w_tier[j] = (solved.x[j * 2] as f64) / Q32_ONE;
            w_search[j] = (solved.x[j * 2 + 1] as f64) / Q32_ONE;
        }

        // The inverse of the regularised Gram, for the rank-one anchored read. One solve, at fit
        // time: a typed question is then a few matrix-vector products, not a Cholesky.
        let gram_inv = gram_inverse(&a_q32, dim)?;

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
            dim,
            gram_inv,
            image_lift,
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
        let phi = lift_with_image_coords(
            &ex.text,
            &self.small_reader,
            &self.large_reader,
            &self.image_lift,
            ex.image.as_ref(),
        );
        let dim = self.dim;
        for i in 0..dim {
            for j in 0..dim {
                let idx = i * dim + j;
                self.gram_i64[idx] -= i64::from(phi[i]) * i64::from(phi[j]);
            }
        }
        let y_tier: i64 = if ex.is_large { 127 } else { -127 };
        let y_search: i64 = if ex.needs_search { 127 } else { -127 };
        for (j, &pj) in phi.iter().enumerate() {
            let xj = i64::from(pj);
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
        let dim = self.dim;
        let g_q32_unreg: Vec<i64> = self
            .gram_i64
            .iter()
            .map(|&v| ((v as f64 / scale_norm) * Q32_ONE).round() as i64)
            .collect();
        self.cone_fraction_r8 = match top_eigh(&g_q32_unreg, self.dim, 8) {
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
        let dim = self.dim;
        let mut a_q32 = g_q32_unreg;
        let lam_q32 = (self.lambda.max(1e-4) * Q32_ONE).round() as i64;
        for i in 0..dim {
            a_q32[i * dim + i] = a_q32[i * dim + i].saturating_add(lam_q32);
        }
        let mut b_q32 = vec![0_i64; dim * 2];
        for j in 0..dim {
            b_q32[j * 2] = (((self.xty_i64[j * 2] as f64) / scale_norm) * Q32_ONE).round() as i64;
            b_q32[j * 2 + 1] =
                (((self.xty_i64[j * 2 + 1] as f64) / scale_norm) * Q32_ONE).round() as i64;
        }
        let solved = chol_solve(&a_q32, &b_q32, dim, 2)
            .map_err(|e| format!("apeiron::chol_solve failed: {e:?}"))?;
        for j in 0..dim {
            self.w_tier[j] = (solved.x[j * 2] as f64) / Q32_ONE;
            self.w_search[j] = (solved.x[j * 2 + 1] as f64) / Q32_ONE;
        }
        self.chol_residual_max = solved.residual_max;
        self.gram_inv = gram_inverse(&a_q32, dim)?;
        Ok(())
    }

    /// Non-causal readout on a single request text.
    #[must_use]
    pub fn decide(&self, text: &str) -> DecisionOut {
        self.decide_with_image(text, None)
    }

    /// The readout on a request that carries an image: the image coordinates join the text
    /// coordinates in the same basis, so the read can use both.
    pub fn decide_with_image(&self, text: &str, image: Option<&RgbImage>) -> DecisionOut {
        let t0 = Instant::now();
        let trimmed = if text.len() > 20_000 {
            &text[..20_000]
        } else {
            text
        };
        let phi = self.lift_with_image(trimmed, image);
        let mut raw_tier = 0.0_f64;
        let mut raw_search = 0.0_f64;
        for (j, &pj) in phi.iter().enumerate() {
            let xj = f64::from(pj) / 127.0;
            raw_tier += xj * self.w_tier[j];
            raw_search += xj * self.w_search[j];
        }
        // Fixed logistic link `σ(3.0 · score)`; this is not held-out probability calibration.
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
            // Sparse random features Without access to full structure (standard RFF baseline).
            for w in &mut w_rff[k] {
                *w = next_f64() * 0.35;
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

        let g_i64 = syrk_fold(vec![0_i64; D_TOTAL * D_TOTAL], &z_i8, rows, D_TOTAL)
            .map_err(|e| format!("RFF syrk_fold: {e:?}"))?;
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
        let solved =
            chol_solve(&a_q32, &b_q32, D_TOTAL, 1).map_err(|e| format!("RFF chol_solve: {e:?}"))?;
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
            for (j, &pj) in phi.iter().take(D_HASH).enumerate() {
                dot += self.w_rff[k][j] * (f64::from(pj) / 127.0);
            }
            let zk = (dot.cos() * 96.0).round().clamp(-127.0, 127.0) / 127.0;
            score += zk * self.w_out[k];
        }
        score >= 0.0
    }
}

/// Handle one HTTP request on the decider surface (`/health`, `/decide`, `/search`).
pub fn respond_decider(
    w: &mut impl Write,
    decider: &FoldDecider,
    method: &str,
    path: &str,
    body: &str,
) {
    if method == "GET" && path == "/health" {
        let capabilities = input_capabilities(decider);
        let json = format!(
            "{{\"ok\":true,\"model\":\"peregrine-ng-fold-decider-v1\",\"device\":\"cpu-rust-closed-form\",\"load_ms\":{:.2},\"cone_fraction_r8\":{:.4},{capabilities}}}",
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
        let _ = respond(
            w,
            "400 Bad Request",
            r#"{"error":"body must be a JSON object"}"#,
        );
        return;
    }
    if has_image_input(&req) {
        if let Some(reason) = unsupported_image_shape(&req) {
            let msg = format!("{{\"error\":\"{reason}\"}}");
            let _ = respond(w, "422 Unprocessable Entity", &msg);
            return;
        }
        let image = match image_of(&req) {
            Ok(image) => image,
            Err(e) => {
                let msg = format!("{{\"error\":\"{}\"}}", e.replace('"', "'"));
                let _ = respond(w, "422 Unprocessable Entity", &msg);
                return;
            }
        };
        if image.is_some() && !decider.has_image_lift() {
            let msg = format!("{{\"error\":\"{IMAGE_INPUT_UNSUPPORTED}\"}}");
            let _ = respond(w, "422 Unprocessable Entity", &msg);
            return;
        }
        let key = if path == "/decide" { "text" } else { "query" };
        let Some(text) = jstr(&req, key).filter(|s| !s.trim().is_empty()) else {
            let msg = format!("{{\"error\":\"{key} is required\"}}");
            let _ = respond(w, "400 Bad Request", &msg);
            return;
        };
        let d = decider.decide_with_image(&text, image.as_ref());
        let json = if path == "/decide" {
            format!(
                "{{\"verdict\":\"{}\",\"tier\":\"{}\",\"p_large\":{:.4},\"p_search\":{:.4},\"latency_ms\":{:.3},\"model\":\"peregrine-ng-fold-decider-v1\",\"device\":\"cpu-rust-closed-form\"}}",
                esc(d.verdict),
                esc(d.tier),
                d.p_large,
                d.p_search,
                d.latency_ms
            )
        } else {
            let search = d.p_search >= decider.search_threshold;
            let cmp = if search { ">=" } else { "<" };
            let reason = format!(
                "fold-decider p_search={:.3} {} threshold {:.2}",
                d.p_search, cmp, decider.search_threshold
            );
            format!(
                "{{\"search\":{},\"reason\":\"{}\",\"p_search\":{:.4},\"latency_ms\":{:.3},\"model\":\"peregrine-ng-fold-decider-v1\"}}",
                if search { "true" } else { "false" },
                esc(&reason),
                d.p_search,
                d.latency_ms
            )
        };
        let _ = respond(w, "200 OK", &json);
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
pub fn respond_systemone(
    w: &mut impl Write,
    decider: &FoldDecider,
    method: &str,
    path: &str,
    body: &str,
) {
    if method == "GET" && (path == "/v1/systemone" || path == "/v1/systemone/health") {
        let capabilities = input_capabilities(decider);
        let json = format!(
            "{{\"ok\":true,\"model\":\"peregrine-ng-fold-decider-v1\",\"surface\":\"/v1/systemone\",\"cone_fraction_r8\":{:.4},{capabilities}}}",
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
        Ok(json) => {
            let _ = respond(w, "200 OK", &json);
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", e.replace('"', "'"));
            let _ = respond(w, "422 Unprocessable Entity", &msg);
        }
    }
}

/// A JSON value as the text the lift reads. Strings verbatim; objects/arrays as `key=value` so a
/// structured state still reaches the basis.
fn flatten_json(t: &SyntaxTerm) -> String {
    use wirefold::codec::syntax::Atom;
    match t {
        SyntaxTerm::B(Atom::Str(s)) => s.clone(),
        SyntaxTerm::B(Atom::Num(n)) => n.clone(),
        SyntaxTerm::B(Atom::Bool(b)) => b.to_string(),
        SyntaxTerm::Bu(fields) => fields
            .iter()
            .map(|(k, v)| format!("{k}={}", flatten_json(v)))
            .collect::<Vec<_>>()
            .join(" "),
        SyntaxTerm::Fourth(items) => items.iter().map(flatten_json).collect::<Vec<_>>().join(" "),
        _ => String::new(),
    }
}

/// `(label, text)` per criterion. A bare string is both; an object names itself with
/// `id`/`label`/`name` and describes itself with `text`/`criterion`/`description`.
fn criteria_of(q: &SyntaxTerm) -> Result<Vec<(String, String)>, String> {
    let items = match field(q, "criteria") {
        Some(SyntaxTerm::Fourth(v)) => v.as_slice(),
        Some(SyntaxTerm::Bu(fields)) => {
            return Ok(fields
                .iter()
                .map(|(k, v)| (k.clone(), flatten_json(v)))
                .collect())
        }
        _ => return Err("a question needs a criteria array".into()),
    };
    if items.is_empty() {
        return Err("unsupported: a choice needs at least two options — criteria is empty".into());
    }
    Ok(items
        .iter()
        .map(|it| {
            let text = match it {
                SyntaxTerm::B(wirefold::codec::syntax::Atom::Str(s)) => s.clone(),
                other => flatten_json(other),
            };
            let label = ["id", "label", "name", "criterion"]
                .iter()
                .find_map(|k| jstr(it, k))
                .unwrap_or_else(|| text.clone());
            (label, text)
        })
        .collect())
}

/// `φ / ‖φ‖`, so every read below is a similarity and the softmax needs no temperature but 1.
fn unit_lift(x: &[i8; D_TOTAL]) -> [f64; D_TOTAL] {
    let n = x
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let mut o = [0.0_f64; D_TOTAL];
    if n > 0.0 {
        for j in 0..D_TOTAL {
            o[j] = f64::from(x[j]) / n;
        }
    }
    o
}

/// `(gram + λI) X = B` in Q32.32 via the house solver, with the Gram normalised by the statistic's
/// own scale so the diagonal is `O(1)` — which is what makes λ a real regulariser here, instead of
/// 328 added to a diagonal of millions.
///
/// The row rounded to six decimals with the residue on the largest entry, so it sums to exactly 1.0
/// — the kit rejects a row that does not.
fn unit_row(p: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = p.iter().map(|v| (v * 1e6).round() / 1e6).collect();
    let best = out
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let residue = 1.0 - out.iter().sum::<f64>();
    out[best] = (out[best] + residue).clamp(0.0, 1.0);
    out
}

/// `/v1/systemone`, answered out of the Gram the decider already spans — no support head fitted.
///
/// 1. **The statistic is the fold's own.** `gram_i64 = XᵀX` was accumulated once at fit time. A
///    typed question is a *one-shot anchored shard*: `G_q = G + φqφqᵀ`, an `O(D²)` add, never a
///    refit (the same `G_img + G_prompt` shape SAM uses).
/// 2. **The read is the model's read.** An option scores `κ_i = φ̂qᵀ (Ḡ_q + λI)⁻¹ φ̂c_i` — the
///    ridge read, in the same fixed-point solver, on the same lift, with the same λ. `φ̂` is unit
///    normalised and `Ḡ = G/(rows·127²)`, so κ is a dimensionless similarity and the softmax
///    temperature is 1 by construction, not a constant chosen against a fixture.
/// 3. **`noul` is a measurement, not a guess.** The part of `φ̂q` that `span{φ̂c_i}` cannot reach:
///    `1 − Σ α_i b_i` with `α = (CᵀC + λI)⁻¹Cᵀφ̂q`. That is `1 − cone_fraction` (`REG-3`)
///    restricted to the criteria.
///
/// Twin of the `tier`/`search` heads: those solve for *two fixed* criteria; this solves for the
/// criteria the question names.
fn systemone_answer(decider: &FoldDecider, body: &str) -> Result<String, String> {
    if body.trim().is_empty() {
        return Err("unsupported: options per choice — empty body".into());
    }
    let Ok(req) = parse_surface(Surface::Json, body) else {
        return Err("unsupported: options per choice — invalid JSON".into());
    };
    if let Some(reason) = unsupported_image_shape(&req) {
        return Err(reason.into());
    }
    let image = image_of(&req)?;
    if image.is_some() && !decider.has_image_lift() {
        return Err(IMAGE_INPUT_UNSUPPORTED.into());
    }
    let state = field(&req, "state").map(flatten_json).unwrap_or_default();
    let Some(SyntaxTerm::Bu(questions)) = field(&req, "questions") else {
        return Err("unsupported: options per choice — questions must be an object of {id: {type, criteria}}".into());
    };
    if questions.is_empty() {
        return Err("unsupported: options per choice — questions is empty".into());
    }

    let mut answers = String::new();
    for (id, q) in questions.iter() {
        let qtype = jstr(q, "type").unwrap_or_else(|| "choice".into());
        let criteria = criteria_of(q)?;
        let prompt = jstr(q, "text")
            .or_else(|| jstr(q, "question"))
            .or_else(|| jstr(q, "prompt"))
            .or_else(|| jstr(q, "instructions"))
            .unwrap_or_default();
        let query = format!("{state} {prompt}").trim().to_string();
        if query.is_empty() {
            return Err(format!(
                "unsupported: options per choice — question {id} carries neither a state nor a prompt"
            ));
        }
        let dim = decider.dim;
        let raw_q = decider.lift_with_image(&query, image.as_ref());
        let phi_q = unit_lift_dim(&raw_q, dim);

        // 1. the anchored shard: G_q = G + φqφqᵀ. The shard is the question's own contribution to
        //    the statistic, and the read of `G_q + λI` is a RANK-ONE UPDATE of the inverse that was
        //    pre-solved at fit time (Sherman-Morrison): a few matrix-vector products, not a
        //    per-question Cholesky.
        let scale = (decider.rows as f64) * (127.0 * 127.0);

        let entry = if qtype == "noul" {
            let p = cone_residual(decider, &phi_q, &criteria);
            format!(r#"{{"type":"noul","noul":{p:.6}}}"#)
        } else {
            let phis: Vec<Vec<f64>> = criteria
                .iter()
                .map(|(_, t)| unit_lift_dim(&decider.lift_with_image(t, image.as_ref()), dim))
                .collect();
            // 2. the anchored read: one rank-one update, one column per criterion.
            let q_raw: Vec<f64> = (0..dim).map(|j| f64::from(raw_q[j])).collect();
            let reads = anchored_read(decider.gram_inv(), dim, scale, &q_raw, &phi_q, &phis);
            // Two dimensionless reads, summed: (a) the fitted heads — the labelled part of the
            // basis, so a criterion naming a head's axis scores by that head's own answer; (b) the
            // anchored similarity — the part that generalises to criteria no head was fitted on.
            let heads = decider.head_dirs();
            let head_q: Vec<f64> = heads
                .iter()
                .map(|h| (0..dim).map(|j| phi_q[j] * h[j]).sum())
                .collect();
            let mut score = Vec::with_capacity(phis.len());
            for (i, kappa) in reads.iter().enumerate() {
                let mut s = *kappa;
                for (h, hq) in heads.iter().zip(&head_q) {
                    let hc: f64 = (0..dim).map(|j| phis[i][j] * h[j]).sum();
                    s += hq * hc;
                }
                score.push(s);
            }
            let probs = unit_row(&softmax(&score, 1.0));
            let best = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let dist: Vec<String> = criteria
                .iter()
                .zip(&probs)
                .map(|((label, _), p)| format!("\"{}\":{p:.6}", esc(label)))
                .collect();
            format!(
                r#"{{"type":"choice","choice":"{}","probabilities":{{{}}}}}"#,
                esc(&criteria[best].0),
                dist.join(",")
            )
        };
        if !answers.is_empty() {
            answers.push(',');
        }
        answers.push_str(&format!("\"{}\":{entry}", esc(id)));
    }
    Ok(format!(r#"{{"answers":{{{answers}}}}}"#))
}

/// `1 − Σ α_i b_i`: the share of the unit query the criteria's span does not cover.
fn cone_residual(decider: &FoldDecider, phi_q: &[f64], criteria: &[(String, String)]) -> f64 {
    let d = decider.dim;
    let n = criteria.len();
    let phis: Vec<Vec<f64>> = criteria
        .iter()
        .map(|(_, t)| unit_lift_dim(&decider.lift_with_image(t, None), d))
        .collect();
    let mut a = vec![0_i64; n * n];
    let mut b = vec![0_i64; n];
    for i in 0..n {
        for j in 0..n {
            let g: f64 = (0..d).map(|k| phis[i][k] * phis[j][k]).sum();
            a[i * n + j] = (g * Q32_ONE).round() as i64;
        }
        let bi: f64 = (0..d).map(|k| phis[i][k] * phi_q[k]).sum();
        b[i] = (bi * Q32_ONE).round() as i64;
    }
    let lam = (decider.lambda.max(1e-4) * Q32_ONE).round() as i64;
    for i in 0..n {
        a[i * n + i] = a[i * n + i].saturating_add(lam);
    }
    let Ok(solved) = chol_solve(&a, &b, n, 1) else {
        return 1.0;
    };
    let mut projected = 0.0_f64;
    for (i, xi) in solved.x[..n].iter().enumerate() {
        let alpha = (*xi as f64) / Q32_ONE;
        projected += alpha * ((b[i] as f64) / Q32_ONE);
    }
    (1.0 - projected).clamp(0.0, 1.0)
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
            image: None,
            },
            DeciderExample {
                text: "what is the capital of france".into(),
                is_large: false,
                needs_search: false,
            image: None,
            },
            DeciderExample {
                text: "when did the ipod touch 6 gen come out".into(),
                is_large: false,
                needs_search: true,
            image: None,
            },
            DeciderExample {
                text: "where did they film hot tub time machine".into(),
                is_large: false,
                needs_search: true,
            image: None,
            },
            DeciderExample {
                text: "def parse_iso8601(s: str) -> int:\n    \"\"\"Parse timestamp and return epoch seconds.\"\"\"\n    if not s:\n        return 0\n".into(),
                is_large: true,
                needs_search: false,
            image: None,
            },
            DeciderExample {
                text: "fn cholesky_solve(a: &[i64], b: &[i64], n: usize) -> Vec<i64> {\n    let mut l = vec![0i64; n * n];\n    l\n}".into(),
                is_large: true,
                needs_search: false,
            image: None,
            },
            DeciderExample {
                text: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?".into(),
                is_large: true,
                needs_search: false,
            image: None,
            },
            DeciderExample {
                text: "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take to make 15 robes? Show each step.".into(),
                is_large: true,
                needs_search: false,
            image: None,
            },
        ]
    }

    #[test]
    fn fold_decider_separates_small_lookup_from_code_and_math() {
        let exs = sample_training_set();
        let dec = FoldDecider::fit(&exs, 0.05).expect("fit succeeds");
        assert!(
            dec.cone_fraction_r8 > 0.5,
            "expected structured spectrum, got {}",
            dec.cone_fraction_r8
        );

        let d_small = dec.decide("who sang the theme song for miami vice");
        assert_eq!(d_small.tier, "small", "got {d_small:?}");
        assert_eq!(d_small.verdict, "serve");

        let d_code = dec.decide("def fibonacci(n: int) -> List[int]:\n    \"\"\"Return first n fibonacci numbers.\"\"\"\n    res = [0, 1]\n");
        assert_eq!(d_code.tier, "large", "got {d_code:?}");
        assert_eq!(d_code.verdict, "flagged");
        assert!(
            !(d_code.p_search >= dec.search_threshold),
            "code prompt should not trigger web search: {d_code:?}"
        );
    }

    #[test]
    fn http_surface_serves_decide_search_and_rejects_empty() {
        let dec = FoldDecider::fit(&sample_training_set(), 0.05).unwrap();
        let mut buf = Vec::new();
        respond_decider(
            &mut buf,
            &dec,
            "POST",
            "/decide",
            r#"{"text":"who is the president"}"#,
        );
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        assert!(resp.contains("\"verdict\":\"serve\""), "{resp}");

        let mut buf2 = Vec::new();
        respond_decider(&mut buf2, &dec, "POST", "/decide", r#"{"text":"   "}"#);
        let resp2 = String::from_utf8(buf2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 400 Bad Request"), "{resp2}");
    }

    /// `/v1/systemone` is answered from the Gram the decider already spans: the criteria get a
    /// distribution summing to 1, and the criterion that names the question's subject wins.
    #[test]
    fn systemone_answers_typed_questions_from_the_gram_basis() {
        let dec = FoldDecider::fit(&sample_training_set(), 0.08).expect("fit");
        let mut buf = Vec::new();
        let body = r#"{"state":"write a rust function that parses an rfc 3339 timestamp",
            "questions":{"q1":{"type":"choice","criteria":[
              "how to parse a timestamp in rust",
              "how to bake sourdough bread",
              "who won the 1998 world cup"]}}}"#;
        respond_systemone(&mut buf, &dec, "POST", "/v1/systemone", body);
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        assert!(
            resp.contains("\"choice\":\"how to parse a timestamp in rust\""),
            "{resp}"
        );
        assert!(resp.contains("\"probabilities\""), "{resp}");

        // the row sums to 1 (the kit's validator rejects a row that does not)
        let probs: Vec<f64> = resp
            .split("\"probabilities\":{")
            .nth(1)
            .expect("probabilities")
            .split("}}")
            .next()
            .unwrap()
            .split(',')
            .filter_map(|p| p.rsplit(':').next().and_then(|v| v.parse().ok()))
            .collect();
        assert_eq!(probs.len(), 3, "{resp}");
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{resp}");
    }

    /// The negative control: the answer is read from the state, not from the criteria's position.
    /// Reverse the criteria and the same question must reverse its pick.
    #[test]
    fn systemone_reads_the_state_and_not_the_option_order() {
        let dec = FoldDecider::fit(&sample_training_set(), 0.08).expect("fit");
        let ask = |crits: &str, state: &str| {
            let mut buf = Vec::new();
            let body = format!(
                r#"{{"state":"{state}","questions":{{"q":{{"type":"choice","criteria":{crits}}}}}}}"#
            );
            respond_systemone(&mut buf, &dec, "POST", "/v1/systemone", &body);
            String::from_utf8(buf).unwrap()
        };
        let rust = ask(
            r#"["parse a timestamp in rust","bake sourdough bread"]"#,
            "rust timestamp parsing with chrono",
        );
        let bread = ask(
            r#"["parse a timestamp in rust","bake sourdough bread"]"#,
            "sourdough starter hydration and bulk fermentation",
        );
        assert!(
            rust.contains("\"choice\":\"parse a timestamp in rust\""),
            "{rust}"
        );
        assert!(
            bread.contains("\"choice\":\"bake sourdough bread\""),
            "{bread}"
        );
    }

    /// `noul` is a coverage measurement, not a guess: a question the criteria cannot reach scores
    /// high, and one they name scores low.
    #[test]
    fn systemone_noul_measures_criteria_coverage() {
        let dec = FoldDecider::fit(&sample_training_set(), 0.08).expect("fit");
        let noul = |state: &str, crits: &str| {
            let mut buf = Vec::new();
            let body = format!(
                r#"{{"state":"{state}","questions":{{"q":{{"type":"noul","criteria":{crits}}}}}}}"#
            );
            respond_systemone(&mut buf, &dec, "POST", "/v1/systemone", &body);
            let resp = String::from_utf8(buf).unwrap();
            resp.rsplit("\"noul\":")
                .next()
                .and_then(|v| v.trim_end_matches('}').trim().parse::<f64>().ok())
                .unwrap_or_else(|| panic!("{resp}"))
        };
        let unrelated = noul(
            "sourdough starter hydration",
            r#"["quantum chromodynamics","renaissance oil painting"]"#,
        );
        let related = noul(
            "sourdough starter hydration",
            r#"["sourdough starter hydration schedule","bulk fermentation timing"]"#,
        );
        // The floor is real, not a bug: in a 56-bucket signed hash, two *unrelated* short phrases
        // still share roughly half their squared norm, so coverage never reaches 1.0. What carries
        // the signal is the ordering, and it has to be wide enough to survive the floor.
        eprintln!("noul related={related:.4} unrelated={unrelated:.4} (hash floor ~0.5)");
        assert!(
            unrelated > 0.4,
            "unrelated coverage {unrelated} — the lift's hash floor moved"
        );
        assert!(
            related + 0.15 < unrelated,
            "related {related} vs unrelated {unrelated}: less than a 0.15 gap"
        );
    }
}

//! The `prism.hadamard.*` fold of the PrismML GGUFs: the contract, the fold on the ACTIVATION
//! (the serving path), the inverse-after-lookup on the stored embedding row (the serving path),
//! and the un-fold of a dequantized tensor (test-only, the parity oracle).
//!
//! Bonsai's ternary weights are stored in a ROTATED basis and served AS STORED (Orca items 523,
//! 557): a folded matmul is `y = W'·(H·(s ⊙ x))` — `H` the normalized Sylvester–Hadamard of
//! `block` inputs, `s` an explicit ±1 sign vector keyed by the tensor's INPUT width — so the
//! forward applies [`HadamardFold::fold_activation`] to the activation before the as-stored kernel
//! ([`crate::serve::model::ternary_gemv`]) reads the stored row, and the embedding lookup is
//! `e = s ⊙ (H·e')` on the looked-up row ([`HadamardFold::inverse_lookup_stored`]). Under
//! `gdn_v_grouped` the `ssm_out` fold lives in the grouped `[head_dim, rep, n_k]` order of the GDN
//! value heads rather than the tiled one the forward reads, so that tensor's activation fold gathers
//! first. Because `H` is a symmetric involution and `s² = 1` the fold ALSO composes into a
//! DEQUANTIZED weight (`w = s ⊙ (H·w')` per block, grouped then scattered for `ssm_out`) — that is
//! [`HadamardFold::unfold`], `#[cfg(test)]`: the oracle the as-stored path is checked against,
//! never a load step.
//!
//! Reference: llama.cpp PR #29600 (the converter keys) and PR #29077 (`build_lora_mm` /
//! `build_inp_embd`), as transcribed in the item's 12 December report. The laws below pin the
//! algebra against a dense `H` (parity, involution, `unfold ∘ fold = id`, the grouped contract as a
//! linear-functional identity, Parseval); the real-model parity against the reference runtime is
//! the bench's control, not this module's.

#[cfg(test)]
use rayon::prelude::*;

use crate::serve::gguf::{GVal, Gguf};

/// The transform and axis names the fork's loader accepts; anything else is a refusal.
pub const HADAMARD_TRANSFORM: &str = "normalized-sylvester-walsh-hadamard";
pub const HADAMARD_AXIS: &str = "input-last-dimension";

/// A validated `prism.hadamard.*` contract.
#[derive(Clone, Debug, PartialEq)]
pub struct HadamardFold {
    pub version: u32,
    /// The rotation block width, a power of two.
    pub block: usize,
    /// The folded tensor names (`prism.hadamard.weight_names`).
    pub names: Vec<String>,
    /// The inverse-after-lookup names (`prism.hadamard.inverse_weight_names`): the embedding, whose
    /// lookup is un-rotated after the gather — the same per-row law as every other tensor.
    pub inverse_names: Vec<String>,
    /// `sign_widths` paired with `sign_values`: the ±1 vector for each input width.
    pub signs: Vec<(usize, Vec<f32>)>,
    /// `prism.hadamard.gdn_v_grouped`.
    pub gdn_v_grouped: bool,
}

impl HadamardFold {
    /// Read the contract off a GGUF: `Ok(None)` for an unrotated model (no `prism.hadamard.version`),
    /// `Err` for every value the fork's loader would refuse.
    pub fn from_gguf(g: &Gguf) -> Result<Option<HadamardFold>, String> {
        let Some(v) = g.meta_i64("prism.hadamard.version") else {
            return Ok(None);
        };
        let bad = |m: &str| format!("prism.hadamard: {m}");
        if v != 1 && v != 2 {
            return Err(bad("version is not 1 or 2"));
        }
        // the fork: version 2 IS the tied output, version 1 forbids it; a tied head is the latent
        // embedding itself and this loader serves an untied `output.weight` only
        let tied_output = g
            .meta("prism.hadamard.tied_output")
            .and_then(GVal::as_i64)
            .unwrap_or(0)
            != 0;
        if (v == 2) != tied_output {
            return Err(bad(
                "version 2 requires tied_output=true; version 1 forbids it",
            ));
        }
        if tied_output {
            return Err(bad(
                "tied_output: the output head is the latent embedding (version 2); this loader serves an untied head only",
            ));
        }
        let block = g
            .meta_i64("prism.hadamard.block_size")
            .ok_or_else(|| bad("block_size missing"))?;
        if block <= 0 || !(block as u64).is_power_of_two() {
            return Err(bad("block_size is not a positive power of two"));
        }
        let req_str = |k: &str| {
            g.meta_str(k)
                .map(str::to_string)
                .ok_or_else(|| bad(&format!("{k} missing")))
        };
        if req_str("prism.hadamard.transform")? != HADAMARD_TRANSFORM {
            return Err(bad("unsupported transform"));
        }
        if req_str("prism.hadamard.axis")? != HADAMARD_AXIS {
            return Err(bad("unsupported axis"));
        }
        let sign_mode = req_str("prism.hadamard.sign_mode")?;
        let names = string_array(g, "prism.hadamard.weight_names")
            .ok_or_else(|| bad("weight_names missing"))?;
        if names.is_empty() {
            return Err(bad("weight_names is empty"));
        }
        let mut seen = std::collections::HashSet::new();
        for n in &names {
            if !is_foldable_weight(n) {
                return Err(bad(&format!(
                    "weight '{n}' is not on the fork's Hadamard-aware matmul path"
                )));
            }
            if !seen.insert(n.as_str()) {
                return Err(bad(&format!("duplicate weight '{n}'")));
            }
        }
        let inverse_names =
            string_array(g, "prism.hadamard.inverse_weight_names").unwrap_or_default();
        for n in &inverse_names {
            if n != "token_embd.weight" {
                return Err(bad(&format!(
                    "'{n}' is not a verified inverse-after-lookup table"
                )));
            }
            if seen.contains(n.as_str()) {
                return Err(bad(&format!("'{n}' is both folded and inverse")));
            }
        }
        let gdn_v_grouped = g
            .meta("prism.hadamard.gdn_v_grouped")
            .and_then(GVal::as_i64)
            .unwrap_or(0)
            != 0;
        let signs = match sign_mode.as_str() {
            "identity" => Vec::new(),
            "explicit" => {
                let widths: Vec<usize> = int_array(g, "prism.hadamard.sign_widths")
                    .ok_or_else(|| bad("sign_widths missing under sign_mode=explicit"))?
                    .iter()
                    .map(|&w| w as usize)
                    .collect();
                let values: Vec<i8> = int_array(g, "prism.hadamard.sign_values")
                    .ok_or_else(|| bad("sign_values missing under sign_mode=explicit"))?
                    .iter()
                    .map(|&x| x as i8)
                    .collect();
                let mut out = Vec::with_capacity(widths.len());
                let mut off = 0usize;
                let mut widths_seen: Vec<usize> = Vec::new();
                for &w in &widths {
                    if w == 0 || !w.is_multiple_of(block as usize) || off + w > values.len() {
                        return Err(bad(
                            "a sign width is not a positive multiple of block_size, or the widths do not tile sign_values",
                        ));
                    }
                    if widths_seen.contains(&w) {
                        return Err(bad(&format!("duplicate sign width {w}")));
                    }
                    widths_seen.push(w);
                    for &x in &values[off..off + w] {
                        if x != 1 && x != -1 {
                            return Err(bad("sign values must be ±1"));
                        }
                    }
                    out.push((w, values[off..off + w].iter().map(|&x| x as f32).collect()));
                    off += w;
                }
                if off != values.len() {
                    return Err(bad("sign_values length mismatch"));
                }
                out
            }
            _ => return Err(bad("unsupported sign_mode")),
        };
        Ok(Some(HadamardFold {
            version: v as u32,
            block: block as usize,
            names,
            inverse_names,
            signs,
            gdn_v_grouped,
        }))
    }

    /// Does `name` carry the fold (either list)?
    pub fn folds(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name) || self.inverse_names.iter().any(|n| n == name)
    }

    fn signs_for(&self, k: usize) -> Result<Vec<f32>, String> {
        Ok(match self.signs.iter().find(|(w, _)| *w == k) {
            Some((_, s)) => s.clone(),
            None if self.signs.is_empty() => vec![1.0; k],
            None => {
                return Err(format!(
                    "prism.hadamard: no sign vector of input width {k} (have {:?})",
                    self.signs.iter().map(|(w, _)| w).collect::<Vec<_>>()
                ))
            }
        })
    }

    /// Un-rotate the rows of tensor `name` in place (`w` is `[m rows × k]`, row-major, `k` the
    /// input width). `grouped` is `Some((head_dim, n_k, rep))` for a grouped-GDN `ssm_out` and
    /// `None` for every other tensor; it must tile `k`. Refused by name: a tensor that is not
    /// folded, a width without a sign vector, a block that does not tile the width.
    /// Test-only: the release build has no un-fold. The serving path applies the fold to the
    /// ACTIVATION ([`Self::fold_activation`]) and reads the stored row as stored.
    #[cfg(test)]
    pub fn unfold(
        &self,
        name: &str,
        w: &mut [f32],
        k: usize,
        grouped: Option<(usize, usize, usize)>,
    ) -> Result<(), String> {
        if !self.folds(name) {
            return Err(format!("prism.hadamard: {name} is not a folded tensor"));
        }
        if k == 0 || !w.len().is_multiple_of(k) {
            return Err(format!(
                "prism.hadamard: {name}: {} values are not whole rows of {k}",
                w.len()
            ));
        }
        if !k.is_multiple_of(self.block) {
            return Err(format!(
                "prism.hadamard: {name}: block {} does not tile input width {k}",
                self.block
            ));
        }
        let s = self.signs_for(k)?;
        if let Some((hd, nk, rep)) = grouped {
            if hd * nk * rep != k {
                return Err(format!(
                    "prism.hadamard: {name}: grouped shape {hd}×{nk}×{rep} is not the input width {k}"
                ));
            }
        }
        // A scratch row per thread: f64 through the butterflies, f32 back.
        let block = self.block;
        w.par_chunks_mut(k).for_each_init(
            || vec![0f64; block],
            |buf, row| {
                if let Some((hd, nk, rep)) = grouped {
                    // The row is STORED in the grouped order; un-fold it there, then scatter
                    // to the tiled order the forward reads: w_tiled[d + hd·k_i + hd·nk·r_i] =
                    // u[d + hd·r_i + hd·rep·k_i].
                    let mut u = vec![0f32; k];
                    u.copy_from_slice(row);
                    self.unfold_row(&mut u, &s, buf);
                    for d in 0..hd {
                        for ki in 0..nk {
                            for ri in 0..rep {
                                row[d + hd * ki + hd * nk * ri] = u[d + hd * ri + hd * rep * ki];
                            }
                        }
                    }
                } else {
                    self.unfold_row(row, &s, buf);
                }
            },
        );
        Ok(())
    }

    #[cfg(test)]
    fn unfold_row(&self, row: &mut [f32], s: &[f32], buf: &mut [f64]) {
        let block = self.block;
        for (bi, chunk) in row.chunks_mut(block).enumerate() {
            for (j, x) in chunk.iter_mut().enumerate() {
                buf[j] = *x as f64;
            }
            fwht_f64(buf);
            for (j, x) in chunk.iter_mut().enumerate() {
                *x = (s[bi * block + j] as f64 * buf[j]) as f32;
            }
        }
    }

    /// The fold applied to the ACTIVATION vector: the adjoint of the un-fold, so that for every
    /// stored row `w'` and every input `x`, `unfold(w') · x == w' · fold_activation(x)`. No weight
    /// is touched. Non-grouped: per block, the sign vector, then the FWHT (`z = H (s ⊙ x)`).
    /// Grouped `ssm_out` (`grouped = Some((head_dim, n_k, rep))`): first gather `x` from the
    /// tiled order the forward reads into the stored grouped order (the adjoint of the un-fold's
    /// scatter), then the same per-block law. Refused by name, width, block tiling and shape,
    /// exactly as the un-fold is.
    pub fn fold_activation(
        &self,
        name: &str,
        k: usize,
        x: &mut [f32],
        grouped: Option<(usize, usize, usize)>,
    ) -> Result<(), String> {
        self.check(name, k, x.len(), grouped)?;
        let s = self.signs_for(k)?;
        if let Some((hd, nk, rep)) = grouped {
            let mut g = vec![0f32; k];
            for d in 0..hd {
                for ki in 0..nk {
                    for ri in 0..rep {
                        g[d + hd * ri + hd * rep * ki] = x[d + hd * ki + hd * nk * ri];
                    }
                }
            }
            x.copy_from_slice(&g);
        }
        // apeiron's exact integer rotation over the whole row: the signs, the integer
        // Walsh-Hadamard per block, the `C[k]` normalization with the round-to-nearest `>> 32`
        // (an exact isometry at even k) — the Q32.32 image of the activation in and out
        let signs: Vec<i8> = s.iter().map(|v| *v as i8).collect();
        let mut fixed: Vec<i64> = x.iter().map(|v| to_fixed(*v)).collect::<Result<_, _>>()?;
        fwht_fixed_row(&mut fixed, &signs, self.block)?;
        for (v, q) in x.iter_mut().zip(&fixed) {
            *v = from_fixed(*q);
        }
        Ok(())
    }

    /// The inverse-after-lookup on a looked-up row (the embedding), in the FLOAT transform —
    /// `e = s ⊙ (H · e')`, the FWHT first and the signs after: the test oracle's twin of
    /// [`Self::inverse_lookup_stored`] (the serving path, on apeiron's `fwht_fixed`), never a
    /// serving step. No weight is touched.
    #[cfg(test)]
    pub fn inverse_lookup(&self, name: &str, k: usize, e: &mut [f32]) -> Result<(), String> {
        if !self.inverse_names.iter().any(|n| n == name) {
            return Err(format!(
                "prism.hadamard: {name} is not an inverse-listed tensor"
            ));
        }
        self.check(name, k, e.len(), None)?;
        let s = self.signs_for(k)?;
        let block = self.block;
        for (bi, chunk) in e.chunks_mut(block).enumerate() {
            fwht_f32(chunk);
            for (j, v) in chunk.iter_mut().enumerate() {
                *v *= s[bi * block + j];
            }
        }
        Ok(())
    }

    /// The inverse-after-lookup on a LOOKED-UP STORED row — the embedding as the file stores it,
    /// PQ2_0 blocks in the rotated basis — evaluated as the SIGNED FOLD, never as a weight value
    /// (Orca item 523: `e = s ⊙ (H·e')`, with `e'` read off the 34-byte blocks and no `(q−1)·d`
    /// formed anywhere).
    ///
    /// For one rotation block of the row and one of its 128-weight sub-blocks, what the sub-block
    /// adds to `e[j]` is `d · (Σ_{q=2} H[j][i] − Σ_{q=0} H[j][i])`: the block scale applied once to
    /// the sub-block's signed partial sum of the TRANSFORM's rows — the projection kernel's law
    /// ([`crate::serve::model::ternary_gemv`]) with the activation `x = H[j][·]`. By linearity, all
    /// `j` of the block at once are `d · FWHT(χ)`, `χ` the signed indicator of the sub-block's
    /// codes (`+1` where `q = 2`, `−1` where `q = 0`, `+2` where `q = 3`, as the kernel honours
    /// it), so the row's inverse is `s ⊙ Σ_sub d_sub · FWHT(χ_sub)` per rotation block: `k / 128`
    /// transforms of width `block`, f64 between them. `raw` is the row's `k / 128` blocks, verbatim.
    /// Refused by name exactly as [`Self::inverse_lookup`] is.
    pub fn inverse_lookup_stored(
        &self,
        name: &str,
        k: usize,
        raw: &[u8],
        e: &mut [f32],
    ) -> Result<(), String> {
        use crate::serve::gguf::{pq2_0_codes, pq2_0_scale, PQ2_0_BLOCK_BYTES, PQ2_0_QK};
        if !self.inverse_names.iter().any(|n| n == name) {
            return Err(format!(
                "prism.hadamard: {name} is not an inverse-listed tensor"
            ));
        }
        self.check(name, k, e.len(), None)?;
        let block = self.block;
        if !block.is_multiple_of(PQ2_0_QK) {
            return Err(format!(
                "prism.hadamard: block {block} is not a multiple of the {PQ2_0_QK}-weight PQ2_0 block"
            ));
        }
        let s = self.signs_for(k)?;
        let kb = k / PQ2_0_QK;
        if raw.len() != kb * PQ2_0_BLOCK_BYTES {
            return Err(format!(
                "prism.hadamard: {name}: {} bytes are not {kb} PQ2_0 blocks of a {k}-wide row",
                raw.len()
            ));
        }
        let mut acc = vec![0f64; k];
        // the signed indicator of one sub-block's codes, exact in the integers; apeiron's
        // `fwht_fixed` (no signs here: they come after the sum) rotates it per block
        let mut chi = vec![0i64; block];
        let mut codes = [0u8; PQ2_0_QK];
        for b in 0..kb {
            let d = f64::from(pq2_0_scale(raw, b));
            pq2_0_codes(raw, b, &mut codes);
            let (blk, sub) = ((b * PQ2_0_QK) / block, (b * PQ2_0_QK) % block);
            chi.fill(0);
            for (i, &q) in codes.iter().enumerate() {
                // the signed indicator in Q32.32: −1, +1, +2 as whole units
                chi[sub + i] = match q {
                    0 => -4294967296,
                    2 => 4294967296,
                    3 => 2 * 4294967296,
                    _ => 0,
                };
            }
            fwht_fixed_row(&mut chi, &[], block)?;
            let o = blk * block;
            for j in 0..block {
                acc[o + j] += d * from_fixed_f64(chi[j]);
            }
        }
        for (bi, chunk) in e.chunks_mut(block).enumerate() {
            for (j, v) in chunk.iter_mut().enumerate() {
                *v = (acc[bi * block + j] * f64::from(s[bi * block + j])) as f32;
            }
        }
        Ok(())
    }

    /// The refusals the un-fold and the activation fold share: a tensor that is not folded, a
    /// width without a sign vector, a block that does not tile the width, a grouped shape that is
    /// not the width, a buffer that is not one row.
    fn check(
        &self,
        name: &str,
        k: usize,
        len: usize,
        grouped: Option<(usize, usize, usize)>,
    ) -> Result<(), String> {
        if !self.folds(name) {
            return Err(format!("prism.hadamard: {name} is not a folded tensor"));
        }
        if k == 0 || !len.is_multiple_of(k) {
            return Err(format!(
                "prism.hadamard: {name}: {len} values are not whole rows of {k}"
            ));
        }
        if !k.is_multiple_of(self.block) {
            return Err(format!(
                "prism.hadamard: {name}: block {} does not tile input width {k}",
                self.block
            ));
        }
        if let Some((hd, nk, rep)) = grouped {
            if hd * nk * rep != k {
                return Err(format!(
                    "prism.hadamard: {name}: grouped shape {hd}×{nk}×{rep} is not the input width {k}"
                ));
            }
        }
        Ok(())
    }
}

/// The fork's own `is_foldable_weight`: `output.weight`, or `blk.<n>.<kind>.weight` for a kind the
/// graph builds through its Hadamard-aware matmul. Anything else is refused by name, as upstream
/// refuses it (`llama-model.cpp`, `load_hparams_hadamard`).
fn is_foldable_weight(name: &str) -> bool {
    const KINDS: [&str; 17] = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_qkv",
        "attn_gate",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
        "ffn_gate_up_exps",
        "ffn_gate_shexp",
        "ffn_up_shexp",
        "ffn_down_shexp",
        "ssm_out",
    ];
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let Some(after) = rest.get(digits..) else {
        return false;
    };
    let Some(kind) = after.strip_prefix('.') else {
        return false;
    };
    KINDS.iter().any(|k| kind == format!("{k}.weight"))
}

fn string_array(g: &Gguf, key: &str) -> Option<Vec<String>> {
    g.meta(key).and_then(GVal::as_arr).map(|a| {
        a.iter()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect()
    })
}

fn int_array(g: &Gguf, key: &str) -> Option<Vec<i64>> {
    g.meta(key)
        .and_then(GVal::as_arr)
        .map(|a| a.iter().filter_map(GVal::as_i64).collect())
}

/// The in-place normalized fast Walsh–Hadamard transform over `block`-sized segments of `x`:
/// `x' = H·x` with `H[r][c] = (−1)^popcount(r & c) / √block`. Its own inverse. The TEST ORACLE's
/// float transform (the un-fold and the float inverse); the serving path rotates through
/// apeiron's integer `engine::fwht_fixed` ([`fwht_fixed_row`]) and the release build carries no
/// float transform.
#[cfg(test)]
pub fn fwht_f64(x: &mut [f64]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1;
    while len < n {
        let mut i = 0;
        while i < n {
            for j in i..i + len {
                let (a, b) = (x[j], x[j + len]);
                x[j] = a + b;
                x[j + len] = a - b;
            }
            i += 2 * len;
        }
        len *= 2;
    }
    let s = 1.0 / (n as f64).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// [`fwht_f64`] over every `block`-sized segment of `x` (the test oracle's).
#[cfg(test)]
pub fn fwht_blocks_f64(x: &mut [f64], block: usize) {
    for c in x.chunks_mut(block.max(1)) {
        fwht_f64(c);
    }
}

/// The Q32.32 image of an f32 activation, round-to-nearest at `2^-32` — apeiron's
/// `f32_to_fixed` law for the load boundary (the `F32` boundary type itself is crate-private in
/// apeiron at the pinned revision, so the conversion is restated here to the same rule). A
/// non-finite activation, or one whose Q32.32 image leaves `i64`, is REFUSED, as apeiron's
/// conversion refuses it: an out-of-range activation is a defect to surface, never to clamp.
fn to_fixed(v: f32) -> Result<i64, String> {
    if !v.is_finite() {
        return Err(format!("prism.hadamard: non-finite activation {v}"));
    }
    let q = f64::from(v) * 4294967296.0;
    // 2^63 in f64 is exact; anything at or beyond it has no i64 image
    if q.abs() >= 9223372036854775808.0 {
        return Err(format!(
            "prism.hadamard: activation {v} has no Q32.32 image (|{q:e}| ≥ 2^63)"
        ));
    }
    Ok(q.round() as i64)
}

/// The f32 of a Q32.32 word.
fn from_fixed(q: i64) -> f32 {
    from_fixed_f64(q) as f32
}

/// The f64 of a Q32.32 word.
fn from_fixed_f64(q: i64) -> f64 {
    q as f64 / 4294967296.0
}

/// The serving-side rotation: apeiron's `engine::fwht_fixed` over a row (`x.len() / block`
/// blocks), the signs applied by it — one call per block, the blocks across the thread pool
/// (apeiron's function transforms each block on its own: the sign multiply, the butterflies and
/// the one normalization never cross a block). Nothing of the transform is re-implemented here.
fn fwht_fixed_row(x: &mut [i64], signs: &[i8], block: usize) -> Result<(), String> {
    use rayon::prelude::*;
    assert!(
        x.len().is_multiple_of(block),
        "fwht_fixed_row: {block} ∤ {}",
        x.len()
    );
    let unsigned = signs.is_empty();
    assert!(
        unsigned || signs.len() == x.len(),
        "fwht_fixed_row: {} signs for {} words",
        signs.len(),
        x.len()
    );
    x.par_chunks_exact_mut(block)
        .enumerate()
        .map(|(bi, chunk)| {
            let sg = if unsigned {
                None
            } else {
                Some(&signs[bi * block..(bi + 1) * block])
            };
            apeiron::engine::fwht_fixed(chunk, sg, block)
                .map_err(|e| format!("apeiron::engine::fwht_fixed (block {bi}): {e:?}"))
        })
        .collect::<Result<(), String>>()
}

/// [`fwht_f64`] in `f32` — the test oracle's float inverse on a looked-up row. Its own inverse.
#[cfg(test)]
pub fn fwht_f32(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1;
    while len < n {
        let mut i = 0;
        while i < n {
            for j in i..i + len {
                let (a, b) = (x[j], x[j + len]);
                x[j] = a + b;
                x[j + len] = a - b;
            }
            i += 2 * len;
        }
        len *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Sign-map for tests: an index map `signs` and `widths` → `Vec<(usize, Vec<f32>)>`.
pub fn signs_from(widths: &[usize], values: &[i8]) -> Vec<(usize, Vec<f32>)> {
    let mut out = Vec::new();
    let mut off = 0;
    for &w in widths {
        out.push((w, values[off..off + w].iter().map(|&x| x as f32).collect()));
        off += w;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense reference: `H[r][c] = (−1)^popcount(r & c) / √n`.
    fn dense_h(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| {
                        let pc = (r & c).count_ones() as i32;
                        (if pc % 2 == 0 { 1.0 } else { -1.0 }) / (n as f64).sqrt()
                    })
                    .collect()
            })
            .collect()
    }

    fn matvec(h: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        h.iter()
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    fn fold_test(block: usize, widths: &[usize], values: &[i8], grouped: bool) -> HadamardFold {
        HadamardFold {
            version: 1,
            block,
            names: vec!["w".into(), "blk.0.ssm_out.weight".into()],
            inverse_names: vec!["token_embd.weight".into()],
            signs: signs_from(widths, values),
            gdn_v_grouped: grouped,
        }
    }

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10_0001) as f64 / 50_000.0 - 1.0
        }
    }

    /// The butterfly IS the dense Sylvester matrix, and it is its own inverse.
    #[test]
    fn fwht_matches_the_dense_matrix_and_is_an_involution() {
        for n in [2usize, 8, 64] {
            let h = dense_h(n);
            let mut r = rng(7);
            let x: Vec<f64> = (0..n).map(|_| r()).collect();
            let mut y = x.clone();
            fwht_f64(&mut y);
            let want = matvec(&h, &x);
            for i in 0..n {
                assert!(
                    (y[i] - want[i]).abs() < 1e-12,
                    "n={n} i={i}: {} vs {}",
                    y[i],
                    want[i]
                );
            }
            fwht_f64(&mut y);
            for i in 0..n {
                assert!((y[i] - x[i]).abs() < 1e-12);
            }
            // Parseval: the rotation preserves energy
            let (e0, e1): (f64, f64) = (
                x.iter().map(|v| v * v).sum(),
                matvec(&h, &x).iter().map(|v| v * v).sum(),
            );
            assert!((e0 - e1).abs() < 1e-9);
        }
    }

    /// `unfold ∘ fold = id` for a plain tensor: the quantizer folds with the signs BEFORE the
    /// transform (`fold(x) = H(s ⊙ x)`), the loader un-folds with them AFTER (`s ⊙ H y`).
    #[test]
    fn unfold_inverts_the_fold() {
        let block = 8;
        let k = 16;
        let fold = fold_test(
            block,
            &[k],
            &[1, -1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1],
            false,
        );
        let h = dense_h(block);
        let mut r = rng(11);
        let x: Vec<f64> = (0..k).map(|_| r()).collect();
        let s = &fold.signs[0].1;
        // the fold: per block, signs then H
        let mut y = vec![0f64; k];
        for (bi, c) in y.chunks_mut(block).enumerate() {
            let sx: Vec<f64> = (0..block)
                .map(|j| x[bi * block + j] * s[bi * block + j] as f64)
                .collect();
            c.copy_from_slice(&matvec(&h, &sx));
        }
        let mut w: Vec<f32> = y.iter().map(|v| *v as f32).collect();
        fold.unfold("w", &mut w, k, None).unwrap();
        for i in 0..k {
            assert!(
                (w[i] as f64 - x[i]).abs() < 1e-6,
                "i={i}: {} vs {}",
                w[i],
                x[i]
            );
        }
        // the inverse-listed embedding is folded by the same law
        let mut e: Vec<f32> = y.iter().map(|v| *v as f32).collect();
        fold.unfold("token_embd.weight", &mut e, k, None).unwrap();
        assert!((e[3] as f64 - x[3]).abs() < 1e-6);
        // refused by name: a tensor outside the lists, a width without signs, a width the block
        // does not tile
        let mut z = vec![0f32; k];
        assert!(fold.unfold("blk.0.attn_q.weight", &mut z, k, None).is_err());
        assert!(fold.unfold("w", &mut z, 24, None).is_err());
        let odd = fold_test(8, &[12], &[1; 12], false);
        assert!(odd.unfold("w", &mut vec![0f32; 12], 12, None).is_err());
    }

    /// The grouped-GDN contract as the linear functional it is: with the weight stored in the
    /// grouped order and the fold applied there, `w_primal · x = w' · (H (s ⊙ (P x)))` for every
    /// tiled-order input `x`, where `P` is the tiled `[hd, nk, rep]` → grouped `[hd, rep, nk]`
    /// permutation. Checked against the dense `H`.
    #[test]
    fn grouped_ssm_out_unfold_is_the_adjoint_of_the_fold() {
        let (hd, nk, rep, block) = (4usize, 2usize, 2usize, 4usize);
        let k = hd * nk * rep;
        let fold = fold_test(
            block,
            &[k],
            &[1, -1, 1, -1, -1, 1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1],
            true,
        );
        let name = "blk.0.ssm_out.weight";
        let h = dense_h(block);
        let s = &fold.signs[0].1;
        let mut r = rng(3);
        // a folded weight row in GROUPED order
        let w_stored: Vec<f64> = (0..k).map(|_| r()).collect();
        let mut wp: Vec<f32> = w_stored.iter().map(|v| *v as f32).collect();
        fold.unfold(name, &mut wp, k, Some((hd, nk, rep))).unwrap();
        // several tiled-order inputs
        for _ in 0..8 {
            let x: Vec<f64> = (0..k).map(|_| r()).collect();
            // P x: grouped order from tiled
            let mut px = vec![0f64; k];
            for d in 0..hd {
                for ki in 0..nk {
                    for ri in 0..rep {
                        px[d + hd * ri + hd * rep * ki] = x[d + hd * ki + hd * nk * ri];
                    }
                }
            }
            // the reference: s ⊙ (P x), H per block, then the stored (grouped) row
            let mut z = vec![0f64; k];
            for (bi, c) in z.chunks_mut(block).enumerate() {
                let sx: Vec<f64> = (0..block)
                    .map(|j| px[bi * block + j] * s[bi * block + j] as f64)
                    .collect();
                c.copy_from_slice(&matvec(&h, &sx));
            }
            let reference: f64 = w_stored.iter().zip(&z).map(|(a, b)| a * b).sum();
            let native: f64 = wp.iter().zip(&x).map(|(a, b)| *a as f64 * b).sum();
            assert!(
                (reference - native).abs() < 1e-4 * reference.abs().max(1.0),
                "{reference} vs {native}"
            );
        }
        // a grouped shape that is not the width is refused
        assert!(fold
            .unfold(name, &mut vec![0f32; k], k, Some((hd, nk, rep + 1)))
            .is_err());
    }

    /// The serving-side law: for a folded row stored as `w'`, `unfold(w') · x` equals
    /// `w' · fold_activation(x)` to f32 rounding, for a plain tensor and for the grouped one.
    #[test]
    fn fold_activation_is_the_adjoint_of_unfold() {
        // plain
        let (block, k) = (8usize, 32usize);
        let fold = fold_test(
            block,
            &[k],
            &[
                1, -1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1,
                -1, 1, -1, -1, 1, 1, -1, 1,
            ],
            true,
        );
        let mut r = rng(23);
        for _ in 0..8 {
            let stored: Vec<f32> = (0..k).map(|_| r() as f32).collect();
            let mut primal = stored.clone();
            fold.unfold("w", &mut primal, k, None).unwrap();
            let x: Vec<f32> = (0..k).map(|_| r() as f32).collect();
            let mut xf = x.clone();
            fold.fold_activation("w", k, &mut xf, None).unwrap();
            let lhs: f64 = primal
                .iter()
                .zip(&x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let rhs: f64 = stored
                .iter()
                .zip(&xf)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            assert!(
                (lhs - rhs).abs() < 1e-4 * lhs.abs().max(1.0),
                "{lhs} vs {rhs}"
            );
        }
        // grouped
        let (hd, nk, rep, block) = (4usize, 2usize, 2usize, 4usize);
        let k = hd * nk * rep;
        let fold = fold_test(
            block,
            &[k],
            &[1, -1, 1, -1, -1, 1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1],
            true,
        );
        let name = "blk.0.ssm_out.weight";
        for _ in 0..8 {
            let stored: Vec<f32> = (0..k).map(|_| r() as f32).collect();
            let mut primal = stored.clone();
            fold.unfold(name, &mut primal, k, Some((hd, nk, rep)))
                .unwrap();
            let x: Vec<f32> = (0..k).map(|_| r() as f32).collect();
            let mut xf = x.clone();
            fold.fold_activation(name, k, &mut xf, Some((hd, nk, rep)))
                .unwrap();
            let lhs: f64 = primal
                .iter()
                .zip(&x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let rhs: f64 = stored
                .iter()
                .zip(&xf)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            assert!(
                (lhs - rhs).abs() < 1e-4 * lhs.abs().max(1.0),
                "{lhs} vs {rhs}"
            );
        }
        // the inverse lookup is undone by the activation fold on the same row: lookup then fold restores it
        let fold = fold_test(
            8,
            &[16],
            &[1, -1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1],
            false,
        );
        let e: Vec<f32> = (0..16).map(|_| r() as f32).collect();
        let mut e2 = e.clone();
        fold.inverse_lookup("token_embd.weight", 16, &mut e2)
            .unwrap();
        fold.fold_activation("token_embd.weight", 16, &mut e2, None)
            .unwrap();
        for i in 0..16 {
            assert!((e2[i] - e[i]).abs() < 1e-5, "i={i}: {} vs {}", e2[i], e[i]);
        }
        // refusals mirror the un-fold's
        assert!(fold
            .fold_activation("blk.0.attn_q.weight", 16, &mut vec![0f32; 16], None)
            .is_err());
        assert!(fold
            .fold_activation("w", 24, &mut vec![0f32; 24], None)
            .is_err());
    }

    /// The foldable-name rule is the fork's: the output head and the block projections it builds
    /// through its Hadamard-aware matmul; never a norm, the embedding, or a malformed name.
    #[test]
    fn foldable_names_follow_the_fork() {
        for yes in [
            "output.weight",
            "blk.0.attn_qkv.weight",
            "blk.63.ssm_out.weight",
            "blk.7.ffn_gate.weight",
            "blk.7.ffn_down.weight",
        ] {
            assert!(is_foldable_weight(yes), "{yes}");
        }
        for no in [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.bias",
            "blk.x.attn_q.weight",
            "blk.0.attn_q",
            "output.norm.weight",
            "",
        ] {
            assert!(!is_foldable_weight(no), "{no}");
        }
    }

    /// The stored-row inverse IS the float-row inverse: on a synthetic PQ2_0 row (codes in
    /// {0,1,2}, scales in (0,1)), `inverse_lookup_stored` on the blocks equals `inverse_lookup` on
    /// the dequantized row — the test-only dequantizer is the oracle — to f32 rounding, and the
    /// activation fold undoes it on the same row. Refused by name like its float twin.
    #[test]
    fn inverse_lookup_stored_is_the_float_inverse() {
        use crate::serve::gguf::{dequant_pq2_0, PQ2_0_BLOCK_BYTES, PQ2_0_QK};
        let block = 128;
        let k = 512;
        let fold = fold_test(
            block,
            &[k],
            &(0..k)
                .map(|i| if i % 3 == 0 { -1 } else { 1 })
                .collect::<Vec<i8>>(),
            false,
        );
        let mut r = rng(41);
        let kb = k / PQ2_0_QK;
        let mut raw = vec![0u8; kb * PQ2_0_BLOCK_BYTES];
        let mut o = 0;
        for _ in 0..kb {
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
        let name = "token_embd.weight";
        // the oracle: the row's values, formed in the TEST, then the float inverse
        let mut e_oracle = dequant_pq2_0(&raw, k);
        fold.inverse_lookup(name, k, &mut e_oracle).unwrap();
        // the serving path: the blocks, never a weight value
        let mut e = vec![0f32; k];
        fold.inverse_lookup_stored(name, k, &raw, &mut e).unwrap();
        let max = e
            .iter()
            .zip(&e_oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("stored-row inverse vs float-row inverse: max_abs_diff {max:e}");
        assert!(max < 1e-6, "max_abs_diff {max:e}");
        // and the activation fold on the same row undoes it, as for the float form
        fold.fold_activation(name, k, &mut e, None).unwrap();
        let back = dequant_pq2_0(&raw, k);
        let max2 = e
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max2 < 1e-6, "fold ∘ inverse: max_abs_diff {max2:e}");
        // a width the blocks do not make, or a name outside the list, is refused
        assert!(fold
            .inverse_lookup_stored(name, k, &raw[..PQ2_0_BLOCK_BYTES], &mut e)
            .is_err());
        assert!(fold
            .inverse_lookup_stored("blk.0.attn_q.weight", k, &raw, &mut e)
            .is_err());
    }
}

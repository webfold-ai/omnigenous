//! GGUF reader. PQ2_0 is read AS STORED (34-byte blocks: fp16 scale + 32 bytes of 2-bit codes);
//! its dequantizer is `#[cfg(test)]`, so no release build can turn a ternary weight into a
//! value (Orca item 557).
//!
//! GGUF is the binary twin of the safetensors header that [`crate::serve::model::parse_safetensors`]
//! already lifts: a fixed header, a typed key→value table, a tensor directory, then an aligned
//! data blob. Same shape, so the same house style applies — the name lookups are hashtrinity's
//! own `Table` (one probe, exact key), never a `std::collections` map and never a linear `.find`
//! per tensor per layer.
//!
//! **PQ2_0** (ggml type `142`) is a CUSTOM quant from the PrismML llama.cpp fork. Mainline
//! `GGML_TYPE_COUNT` is 42, so 142 is far outside the upstream enum and stock llama.cpp cannot
//! load a file that uses it — reading it is the whole reason this module exists. The block is
//! TQ2_0's shape narrowed to 128 elements:
//!
//! ```text
//! block_pq2_0 { fp16 d; u8 qs[32]; }   // 34 bytes / 128 weights = 2.125 bits/weight
//! w = (q - 1) * d                      // q ∈ {0,1,2} → w ∈ {-d, 0, +d}: native ternary
//! ```
//!
//! The code order inside a block is `Q2_0`'s: weight `4m + l` takes bits `2l..2l+2` of `qs[m]`. (It
//! was first read in ggml's `dequantize_row_tq2_0` plane order, `l*32 + m`; that permutation is a
//! bijection of the truth, so every statistic this module reports — code histogram, zero fraction,
//! scales, byte arithmetic — was invariant to it, and on the real 27B file it scored 20.09 bits per
//! token where the reference runtime's own dequantization scores 3.07. [`pq2_0_codes`] carries the
//! measurement that settled it: a vote against a reference-dequantized copy over 20,000 blocks.)

use apeiron::map::hashtrinity::Table;
use rayon::prelude::*;
use std::io::Read;
use std::os::unix::fs::FileExt;

/// `GGML_TYPE_Q8_0` — 32 weights per block as `{ f16 d; i8 qs[32] }`, 34 bytes. The simplest ggml
/// quant and the one a GGUF load path should be proven on before the codebook i-quants.
pub const GGML_TYPE_Q8_0: u32 = 8;
/// Weights per Q8_0 block.
pub const Q8_0_QK: usize = 32;
/// Bytes per Q8_0 block: one f16 scale plus 32 int8 codes.
pub const Q8_0_BLOCK_BYTES: usize = 2 + 32;

/// The ggml type id the PrismML fork assigns to PQ2_0 (mainline stops at 41).
pub const GGML_TYPE_PQ2_0: u32 = 142;
/// Weights per PQ2_0 block.
pub const PQ2_0_QK: usize = 128;
/// Bytes per PQ2_0 block: `fp16` scale + 32 bytes of 2-bit codes.
pub const PQ2_0_BLOCK_BYTES: usize = 34;
/// ggml `F32`.
pub const GGML_TYPE_F32: u32 = 0;
/// ggml `F16`.
pub const GGML_TYPE_F16: u32 = 1;
/// ggml `BF16` — an f32 truncated to its top 16 bits, widened as `f32::from_bits(b << 16)`.
/// Qwen4's indexer and PLE projections ship in it.
pub const GGML_TYPE_BF16: u32 = 30;

// ── the k-quant / i-quant super-block family ────────────────────────────────────────────────────
//
// All seven types Qwen3.8-27B carries are 256-weight super-blocks. The struct layouts below are
// `ggml/src/ggml-common.h`'s, field for field and in field ORDER — which is not uniform: `block_q2_K`
// and `block_q3_K` put their `ggml_half` scale LAST, every i-quant puts it first, and `block_iq1_m`
// has no scale field at all (it is four nibbles scattered across `scales[8]`).

/// Weights per k-quant/i-quant super-block. ggml's `QK_K`.
pub const QK_K: usize = 256;

/// ggml `Q2_K` — `{ u8 scales[16]; u8 qs[64]; f16 d; f16 dmin }`, 84 bytes, 2.625 bpw.
pub const GGML_TYPE_Q2_K: u32 = 10;
/// Bytes per Q2_K super-block.
pub const Q2_K_BLOCK_BYTES: usize = QK_K / 16 + QK_K / 4 + 4;
/// ggml `Q3_K` — `{ u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }`, 110 bytes, 3.4375 bpw.
pub const GGML_TYPE_Q3_K: u32 = 11;
/// Bytes per Q3_K super-block.
pub const Q3_K_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 4 + 12 + 2;
/// ggml `Q4_K` — `{ f16 d; f16 dmin; u8 scales[12]; u8 qs[128] }`, 144 bytes, 4.5 bpw. The twelve
/// scale bytes pack eight 6-bit `(scale, min)` pairs ([`q4k_scale_min`]); `qs` holds 4-bit codes as
/// 32 low nibbles then 32 high nibbles per 64-weight group. Qwen4's `ffn_*_exps` ship in it.
pub const GGML_TYPE_Q4_K: u32 = 12;
/// Bytes per Q4_K super-block.
pub const Q4_K_BLOCK_BYTES: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 2;
/// ggml `Q5_K` — `{ f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }`, 176 bytes, 5.5 bpw.
/// Q4_K plus one high bit per weight. The `qh` plane is NOT walked per group: bit `2j` (low
/// nibbles) and bit `2j+1` (high nibbles) of `qh[l]` serve group `j` at position `l`.
pub const GGML_TYPE_Q5_K: u32 = 13;
/// Bytes per Q5_K super-block.
pub const Q5_K_BLOCK_BYTES: usize = Q4_K_BLOCK_BYTES + QK_K / 8;
/// ggml `Q6_K` — `{ u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }`, 210 bytes, 6.5625 bpw. The
/// super-block scale lives LAST (the Q2_K surprise, bigger); codes are 6-bit sign-magnitude biased
/// by −32. Qwen4's `output` head ships in it.
pub const GGML_TYPE_Q6_K: u32 = 14;
/// Bytes per Q6_K super-block.
pub const Q6_K_BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
/// Packed 6-bit `(scale, min)` bytes shared by Q4_K and Q5_K — ggml's `K_SCALE_SIZE`.
pub const K_SCALE_SIZE: usize = 12;
/// ggml `IQ3_XXS` — `{ f16 d; u8 qs[96] }`, 98 bytes, 3.0625 bpw. `qs[0..64]` are `iq3xxs_grid`
/// indices; `qs[64..96]` are eight `u32` words each carrying a 4-bit scale and 4×7 sign bits.
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
/// Bytes per IQ3_XXS super-block.
pub const IQ3_XXS_BLOCK_BYTES: usize = 2 + 3 * QK_K / 8;
/// ggml `IQ3_S` — `{ f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4] }`, 110 bytes, 3.4375 bpw.
pub const GGML_TYPE_IQ3_S: u32 = 21;
/// Bytes per IQ3_S super-block.
pub const IQ3_S_BLOCK_BYTES: usize = 2 + 13 * (QK_K / 32) + QK_K / 64;
/// ggml `IQ2_S` — `{ f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8] }`, 82 bytes, 2.5625 bpw. The sign
/// bytes live in the SECOND half of `qs`, which the struct does not say and the unpack does.
pub const GGML_TYPE_IQ2_S: u32 = 22;
/// Bytes per IQ2_S super-block.
pub const IQ2_S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 16;
/// ggml `IQ4_XS` — `{ f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }`, 136 bytes, 4.25 bpw.
pub const GGML_TYPE_IQ4_XS: u32 = 23;
/// Bytes per IQ4_XS super-block.
pub const IQ4_XS_BLOCK_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2;
/// ggml `IQ1_M` — `{ u8 qs[32]; u8 qh[16]; u8 scales[8] }`, 56 bytes, 1.75 bpw. No `f16` field: the
/// super-block scale is four nibbles stolen from the tops of `scales[8]` read as four `u16`.
pub const GGML_TYPE_IQ1_M: u32 = 29;
/// Bytes per IQ1_M super-block.
pub const IQ1_M_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 16 + QK_K / 32;
/// ggml `IQ4_NL` — the NON-super-block 4-bit i-quant: 32 weights per block as
/// `{ f16 d; u8 qs[16] }`, 18 bytes, 4.5 bpw, values `d·kvalues_iq4nl[nibble]`. Qwen4's
/// `token_embd` and the 11.5 GB PLE table ship in it.
pub const GGML_TYPE_IQ4_NL: u32 = 20;
/// Weights per IQ4_NL block.
pub const IQ4_NL_QK: usize = 32;
/// Bytes per IQ4_NL block: one f16 scale plus 16 bytes of nibbles.
pub const IQ4_NL_BLOCK_BYTES: usize = 2 + IQ4_NL_QK / 2;
/// ggml `IQ2_XXS` (type id 16): no decoder in this crate and no as-stored form on the basis.
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
/// ggml `IQ2_XS` (type id 17): the same, no decoder and no as-stored form.
pub const GGML_TYPE_IQ2_XS: u32 = 17;
/// ggml `IQ1_S` (type id 19): the same, no decoder and no as-stored form.
pub const GGML_TYPE_IQ1_S: u32 = 19;

// ── the GGUF type table: what the basis serves as stored, what is refused by name ─────────────

/// **The packed weight types the qwen4exp path can meet** (Orca item 700) — the GGUF type
/// table's quantized weight entries that this reader understands or that the task's GSQ-RCO
/// file carries, in type-id order, with ggml's own names. It is the union of
/// [`BASIS_AS_STORED`] and [`REFUSED_AS_STORED`] and nothing else, so a type added to one table
/// without the other is a test failure, not a silent gap.
///
/// `IQ4_NL` is a packed weight type here: a packed `IQ4_NL` tensor (a matrix a kernel serves) is
/// refused by name. The two ROW-GATHER tables ([`IQ4_NL_GATHER_TABLES`]) are exempt by ROLE at the
/// loader, never by type - the owner's disposition on PR 104 of the audit's OPEN violation 3.
///
/// Not weight-matrix entries here: the float types (`F32`/`F16`/`BF16`) are read as stored on the
/// f32/f16 row faces; `PQ2_0` is the Bonsai as-stored chart's own fork id; `I8`/`I16`/`I32`/
/// `I64`/`F64` are scalars, not weights.
pub const GGUF_PACKED_WEIGHT_TYPES: &[(u32, &str)] = &[
    (GGML_TYPE_Q2_K, "Q2_K"),
    (GGML_TYPE_Q3_K, "Q3_K"),
    (GGML_TYPE_Q4_K, "Q4_K"),
    (GGML_TYPE_Q5_K, "Q5_K"),
    (GGML_TYPE_Q6_K, "Q6_K"),
    (GGML_TYPE_Q8_0, "Q8_0"),
    (GGML_TYPE_IQ2_XXS, "IQ2_XXS"),
    (GGML_TYPE_IQ2_XS, "IQ2_XS"),
    (GGML_TYPE_IQ3_XXS, "IQ3_XXS"),
    (GGML_TYPE_IQ1_S, "IQ1_S"),
    (GGML_TYPE_IQ4_NL, "IQ4_NL"),
    (GGML_TYPE_IQ3_S, "IQ3_S"),
    (GGML_TYPE_IQ2_S, "IQ2_S"),
    (GGML_TYPE_IQ4_XS, "IQ4_XS"),
    (GGML_TYPE_IQ1_M, "IQ1_M"),
];

/// **The basis's as-stored serving face at apeiron v0.5.0** (Orca item 700): every type that
/// `nous::engine::chart_native` serves straight from stored block bytes through one of its
/// public serving entries - the exact `row_dot_native`/`row_dot_plan` face (Q8_0, Q4_K, Q5_K,
/// Q6_K) and the bounded-error `row_dot_fast` face the chain's native row dot calls (Q8_0, Q2_K,
/// Q5_K, Q6_K). A type here is served by the basis without being loaded into another
/// quantization (the exact face) or through the basis's own stored-block kernel (the fast face);
/// a type outside it has no native entry at all. The derivation test
/// (`qwen4_load_tests::refused_as_stored_is_derived_from_the_basis`) probes EACH entry with the
/// pinned apeiron and fails if this table and the basis disagree.
pub const BASIS_AS_STORED: &[(u32, &str)] = &[
    (GGML_TYPE_Q8_0, "Q8_0"),
    (GGML_TYPE_Q2_K, "Q2_K"),
    (GGML_TYPE_Q4_K, "Q4_K"),
    (GGML_TYPE_Q5_K, "Q5_K"),
    (GGML_TYPE_Q6_K, "Q6_K"),
    (GGML_TYPE_IQ4_XS, "IQ4_XS"),
    (GGML_TYPE_IQ4_NL, "IQ4_NL"),
    (GGML_TYPE_IQ2_XXS, "IQ2_XXS"),
    (GGML_TYPE_IQ2_XS, "IQ2_XS"),
    (GGML_TYPE_IQ2_S, "IQ2_S"),
    (GGML_TYPE_IQ1_S, "IQ1_S"),
    (GGML_TYPE_IQ3_XXS, "IQ3_XXS"),
    (GGML_TYPE_IQ3_S, "IQ3_S"),
    (GGML_TYPE_IQ1_M, "IQ1_M"),
];

/// **Stored weight types the basis cannot serve as stored** (Orca item 700; the owner law of
/// item 523): [`GGUF_PACKED_WEIGHT_TYPES`] minus [`BASIS_AS_STORED`]. The loader refuses every
/// one by name before any tensor byte is read, and in a serving build the dequantizer refuses
/// them too. At v0.5.0 only `Q3_K` is left: the CPU chart serves `Q2_K`/`Q4_K`/`Q5_K`/`Q6_K`/
/// `Q8_0`, the DP4A table and the IQ4 carrier serve the nine lattice types.
pub const REFUSED_AS_STORED: &[(u32, &str)] = &[(GGML_TYPE_Q3_K, "Q3_K")];

/// Whether `t` is in [`REFUSED_AS_STORED`].
pub fn is_refused_as_stored(t: u32) -> bool {
    REFUSED_AS_STORED.iter().any(|(ty, _)| *ty == t)
}

/// **The row-gather tables exempt from the `IQ4_NL` refusal, BY ROLE** (Orca item 700; the owner's
/// disposition on PR 104): the embedding and the PLE table are read one row at a time as f32
/// through this crate's decoder, which the audit records as OPEN violation 3 until the basis has
/// the gather forms - the `IQ4_NL` lattice lookup is the carrier the research chat builds under
/// item 676 (the `Q5_K` embedding rows need apeiron `dequant_row_fixed` arms). The exemption is a
/// list of TENSOR-NAME SUFFIXES, never a type: any other `IQ4_NL` tensor in the file or its
/// splits is refused by name.
pub const IQ4_NL_GATHER_TABLES: &[&str] = &["token_embd.weight", "per_layer_token_embd.weight"];

/// Whether `name` is one of the exempt row-gather tables ([`IQ4_NL_GATHER_TABLES`]) stored as
/// `IQ4_NL`. By role: the same type on any other tensor is not exempt.
pub fn iq4_nl_gather_exempt(name: &str, ggml_type: u32) -> bool {
    ggml_type == GGML_TYPE_IQ4_NL
        && IQ4_NL_GATHER_TABLES
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

/// The one stderr line an exempt gather table produces per load: the exemption is the
/// owner-dispositioned OPEN violation, never a carrier.
pub fn iq4_nl_exempt_log_line(name: &str) -> String {
    format!(
        "IQ4_NL gather table {name}: read through the crate decoder - open violation 3, carrier item 676"
    )
}

/// The by-name refusal of a stored weight type with no as-stored form on the basis. ONE message
/// for the loader and every dequant entry, so a refusal always names the tensor, the type and the
/// reason.
pub fn refused_as_stored_error(name: &str, ggml_type: u32) -> String {
    format!(
        "{name}: {} is served AS STORED or not at all: this basis (apeiron v0.4.2) has no as-stored form for it and this build has no dequantizer for it (Orca item 523)",
        ggml_type_name(ggml_type)
    )
}

/// ggml `IQ1S_DELTA` — the constant offset added to every `iq1s_grid` code before scaling, its sign
/// carried per group of 8 by a bit of `qh`.
pub const IQ1S_DELTA: f32 = 0.125;

// ── the 13 GGUF value types ─────────────────────────────────────────────────────────────────────

/// One GGUF metadata value. Arrays keep their declared element type so a dump can name it without
/// re-deriving it from the payload.
#[derive(Clone, Debug, PartialEq)]
pub enum GVal {
    /// The ten integer types (`UINT8`…`INT64`), widened to `i128` so one arm covers them all
    /// without losing a `u64`'s top bit. Carries the declared type id.
    Int(i128, u32),
    /// `FLOAT32` / `FLOAT64`, with the declared type id.
    Flt(f64, u32),
    /// `BOOL`.
    Bool(bool),
    /// `STRING`.
    Str(String),
    /// `ARRAY`: element type id, then the elements (arrays nest).
    Arr(u32, Vec<GVal>),
}

impl GVal {
    /// The value as an integer, if it is one (or a bool).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GVal::Int(v, _) => Some(*v as i64),
            GVal::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }
    /// The value as a float, widening integers.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GVal::Flt(v, _) => Some(*v),
            GVal::Int(v, _) => Some(*v as f64),
            _ => None,
        }
    }
    /// The value as a string slice, if it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GVal::Str(s) => Some(s),
            _ => None,
        }
    }
    /// The elements, if this is an array.
    pub fn as_arr(&self) -> Option<&[GVal]> {
        match self {
            GVal::Arr(_, v) => Some(v),
            _ => None,
        }
    }
    /// A one-line rendering that never dumps a 151k-entry vocabulary: arrays print their element
    /// type, their length, and the first `head` entries.
    pub fn brief(&self, head: usize) -> String {
        match self {
            GVal::Int(v, t) => format!("{v} ({})", type_name(*t)),
            GVal::Flt(v, t) => format!("{v} ({})", type_name(*t)),
            GVal::Bool(b) => format!("{b} (bool)"),
            GVal::Str(s) => {
                let s = if s.chars().count() > 96 {
                    format!("{}…", s.chars().take(96).collect::<String>())
                } else {
                    s.clone()
                };
                format!("{s:?}")
            }
            GVal::Arr(t, v) => {
                let sample: Vec<String> = v.iter().take(head).map(|e| e.brief(2)).collect();
                format!(
                    "[{} x {}] {}{}",
                    type_name(*t),
                    v.len(),
                    sample.join(", "),
                    if v.len() > head { ", …" } else { "" }
                )
            }
        }
    }
}

/// The spec name for a GGUF metadata value type id.
pub fn type_name(t: u32) -> &'static str {
    match t {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "str",
        9 => "arr",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "?",
    }
}

/// The ggml tensor type name for the ids this reader meets, plus PQ2_0's fork id.
pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        GGML_TYPE_IQ3_XXS => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        GGML_TYPE_IQ3_S => "IQ3_S",
        GGML_TYPE_IQ2_S => "IQ2_S",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        GGML_TYPE_IQ1_M => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        GGML_TYPE_PQ2_0 => "PQ2_0",
        _ => "?",
    }
}

/// One tensor's directory entry: name, shape (GGUF's own dim order, fastest-varying first), ggml
/// type, and the byte offset from the start of the aligned data section.
#[derive(Clone, Debug)]
pub struct GTensor {
    /// GGUF-style name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions as stored, fastest-varying first.
    pub dims: Vec<u64>,
    /// ggml type id (see [`ggml_type_name`]).
    pub ggml_type: u32,
    /// Offset from the start of the data section.
    pub offset: u64,
}

impl GTensor {
    /// Total element count (a 0-dim tensor holds one scalar).
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product::<u64>()
    }
    /// Storage size in bytes implied by the type and element count, or `None` for a type this
    /// reader does not know how to size.
    pub fn n_bytes(&self) -> Option<u64> {
        let (qk, bb) = block_geom(self.ggml_type)?;
        Some(self.n_elements().div_ceil(qk as u64) * bb as u64)
    }
}

/// `(weights per block, bytes per block)` for every ggml type this reader implements, or `None`.
/// ONE table, so the directory's size arithmetic, the prefix read and the dequantizer dispatch
/// cannot drift apart — a type present in one and absent from another is how a loader reports a
/// plausible tensor made of the next tensor's bytes.
pub fn block_geom(t: u32) -> Option<(usize, usize)> {
    Some(match t {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_F16 => (1, 2),
        GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_Q8_0 => (Q8_0_QK, Q8_0_BLOCK_BYTES),
        GGML_TYPE_PQ2_0 => (PQ2_0_QK, PQ2_0_BLOCK_BYTES),
        // IQ4_NL is a 32-weight block type, NOT a 256-weight super-block — it must be named here
        // ahead of the super-block fallback, whose QK_K stride would mis-size every offset.
        GGML_TYPE_IQ4_NL => (IQ4_NL_QK, IQ4_NL_BLOCK_BYTES),
        _ => (QK_K, super_block_bytes(t)?),
    })
}

/// Bytes per 256-weight super-block for the k-quant/i-quant types this reader implements, or `None`
/// for anything else.
pub fn super_block_bytes(t: u32) -> Option<usize> {
    Some(match t {
        GGML_TYPE_Q2_K => Q2_K_BLOCK_BYTES,
        GGML_TYPE_Q3_K => Q3_K_BLOCK_BYTES,
        GGML_TYPE_Q4_K => Q4_K_BLOCK_BYTES,
        GGML_TYPE_Q5_K => Q5_K_BLOCK_BYTES,
        GGML_TYPE_Q6_K => Q6_K_BLOCK_BYTES,
        GGML_TYPE_IQ3_XXS => IQ3_XXS_BLOCK_BYTES,
        GGML_TYPE_IQ3_S => IQ3_S_BLOCK_BYTES,
        GGML_TYPE_IQ2_S => IQ2_S_BLOCK_BYTES,
        GGML_TYPE_IQ4_XS => IQ4_XS_BLOCK_BYTES,
        GGML_TYPE_IQ1_M => IQ1_M_BLOCK_BYTES,
        _ => return None,
    })
}

// ── the byte cursor ─────────────────────────────────────────────────────────────────────────────

struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.i.checked_add(n)?;
        let s = self.b.get(self.i..end)?;
        self.i = end;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Option<String> {
        let n = self.u64()? as usize;
        Some(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// One typed value. `depth` bounds array nesting so a corrupt length cannot recurse forever.
    fn value(&mut self, t: u32, depth: u32) -> Option<GVal> {
        Some(match t {
            0 => GVal::Int(i128::from(self.u8()?), t),
            1 => GVal::Int(i128::from(self.u8()? as i8), t),
            2 => GVal::Int(
                i128::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
                t,
            ),
            3 => GVal::Int(
                i128::from(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
                t,
            ),
            4 => GVal::Int(i128::from(self.u32()?), t),
            5 => GVal::Int(i128::from(self.u32()? as i32), t),
            6 => GVal::Flt(f64::from(f32::from_bits(self.u32()?)), t),
            7 => GVal::Bool(self.u8()? != 0),
            8 => GVal::Str(self.string()?),
            9 => {
                if depth == 0 {
                    return None;
                }
                let et = self.u32()?;
                let n = self.u64()? as usize;
                // A bogus length must not pre-allocate the machine to death: the smallest element
                // is one byte, so n elements need at least n bytes of buffer left.
                if n > self.b.len().saturating_sub(self.i) {
                    return None;
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et, depth - 1)?);
                }
                GVal::Arr(et, v)
            }
            10 => GVal::Int(i128::from(self.u64()?), t),
            11 => GVal::Int(i128::from(self.u64()? as i64), t),
            12 => GVal::Flt(f64::from_le_bytes(self.take(8)?.try_into().unwrap()), t),
            _ => return None,
        })
    }
}

// ── the file ────────────────────────────────────────────────────────────────────────────────────

/// A parsed GGUF file: header, KV table, tensor directory, and the offset of the aligned data
/// section. Tensor payloads are NOT resident — [`Gguf::tensor_bytes`] seeks and reads on demand,
/// so opening a 463 MB checkpoint costs only its metadata.
pub struct Gguf {
    /// Path the file was opened from.
    pub path: String,
    /// GGUF version (3 for this file).
    pub version: u32,
    /// Metadata in file order.
    pub kv: Vec<(String, GVal)>,
    kidx: Table<String, usize>,
    /// Tensor directory in file order.
    pub tensors: Vec<GTensor>,
    tidx: Table<String, usize>,
    /// Sibling splits (`split.count > 1`), each opened metadata-only by [`Gguf::open`] and merged
    /// into the tensor lookup below. Split tensor names are disjoint across the set — llama.cpp
    /// distributes whole tensors over whole files — so the fall-through order is irrelevant. Qwen4
    /// ships as `…-00001-of-00002.gguf` + `…-00002-of-00002.gguf`, the second holding ONLY the PLE
    /// table (11.5 GB), so a single-file open would make every PLE read "no tensor".
    pub splits: Vec<Gguf>,
    /// The sibling splits the split KVs NAME that are not on disk (Orca item 710). The split KVs
    /// are advisory: a publisher's file may be a whole model named as part one of two (the GSQ-RCO
    /// IQ2_S shard: `split.count = 2`, 911 of 912 tensors present, the absent one in the nextn block
    /// the loader skips), and the load goes on with the parts that exist. What refuses is an absent
    /// NEEDED tensor - by name, through [`Gguf::require_tensors`] - and every `no tensor` refusal
    /// carries these paths. A sibling that IS on disk but does not parse is still a hard error.
    pub missing_splits: Vec<String>,
    /// `general.alignment` (default 32).
    pub alignment: u64,
    /// File offset where the tensor data section begins.
    pub data0: u64,
    /// Total file size in bytes.
    pub file_len: u64,
    /// Bytes of metadata consumed, before the alignment padding.
    pub header_end: u64,
}

fn read_prefix(path: &str, n: usize) -> std::io::Result<(Vec<u8>, u64)> {
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut buf = vec![0u8; n.min(len as usize)];
    f.read_exact(&mut buf)?;
    Ok((buf, len))
}

/// Seek `path` to `at` and read exactly `n` bytes. The one disk read every block-range read goes
/// through; a range past EOF fails here as a plain io error.
///
/// **READ-ONCE, CACHE-RELEASED** (`posix_fadvise(POSIX_FADV_DONTNEED)` after the pread): every
/// GGUF byte read lands in a heap `Vec` the caller packs or holds; the file's own page-cache
/// copy is dead weight the moment the copy exists — and a MoE load preads every tier-1 expert's
/// slab, so without the release the whole tier's RAW bytes stay cached beside the packed rows,
/// charged to the server's cgroup. That charge was the 64-experts-a-layer load transient (the
/// 9 Dec fixture run: `file` grew to 1.40 GB during a 3.4 s load whose resident faces are
/// 1.32 GiB, and STAYED after exit). Release at the choke point, not per caller, so a new read
/// path cannot quietly reintroduce it. THE FETCH PATH IS DELIBERATELY EXEMPT: its own handles
/// keep the cache — a re-fetch of an LRU-evicted expert is served warm at 1.35 ms against
/// 3.7 ms with a release (9 Dec, the medium fixture, 614 re-fetches of a 1.5×LRU working
/// set), so releasing there would trade a 2.7× slower serving miss for RAM the scope rule
/// already bounds (desktop: the scope at resident plus 6 GiB; file pages are reclaimed before
/// anything dies).
pub(crate) fn read_at(path: &str, at: u64, n: u64) -> Result<Vec<u8>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut buf = vec![0u8; n as usize];
    f.read_exact_at(&mut buf, at)
        .map_err(|e| format!("{path} at {at}: {e}"))?;
    // the bytes are in `buf`; drop the page-cache copy now
    // SAFETY: libc's fadvise takes a valid fd; errors (tmpfs, old kernels) are advice-only.
    unsafe {
        libc::posix_fadvise(
            std::os::unix::io::AsRawFd::as_raw_fd(&f),
            at as i64,
            n as i64,
            libc::POSIX_FADV_DONTNEED,
        );
    }
    Ok(buf)
}

/// **The one family the advisory split rule forgives when a declared part is missing** (Orca item
/// 710, fix round 1): the nextn/MTP block's tensors, BY NAME - llama.cpp names them
/// `blk.<layers>.nextn.<suffix>` (the GSQ-RCO shard carries `eh_proj`, `enorm`, `hc_head_down`,
/// `hc_head_norm`, `hc_head_up`, `hnorm` there; the toy fixture `eh_proj`, `enorm`, `hnorm`). The
/// loader never reads the draft block, so their absence cannot change the served model; every
/// other absence - a presence-gated family's marker included - refuses by name.
pub const SPLIT_SKIP_LIST_INFIX: &str = ".nextn.";

/// Whether `name` is on the split rule's skip list: a tensor of the nextn/MTP block.
#[must_use]
pub fn split_skip_listed(name: &str) -> bool {
    name.starts_with("blk.") && name.contains(SPLIT_SKIP_LIST_INFIX)
}

/// The split metadata against the loaded parts (Orca item 710, fix round 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitAccount {
    /// `split.tensors.count` as the header declares it (the whole set).
    pub declared: u64,
    /// The tensors the loaded parts hold.
    pub loaded: usize,
    /// `declared - loaded`: the tensors in no loaded part (0 when every part loaded).
    pub absent: u64,
    /// The named parts that are not on disk.
    pub missing_parts: usize,
}

impl Gguf {
    /// Account the split metadata against the loaded parts. When every declared part loaded, the
    /// count is read and returned as is (a header may name no count: `declared` is then the loaded
    /// count and `absent` 0). When a declared part is MISSING the header's own count is the only
    /// account of what is absent: a header that names none refuses, and parts holding more tensors
    /// than the count names refuse. The deficit is returned, not judged here - the caller admits it
    /// only by proving every tensor the loader reads is present ([`Gguf::require_tensors`]), which
    /// leaves the skip list's family as the only one that can be absent.
    pub fn split_account(&self) -> Result<SplitAccount, String> {
        let loaded =
            self.tensors.len() + self.splits.iter().map(|s| s.tensors.len()).sum::<usize>();
        let missing_parts = self.missing_splits.len();
        let declared = self.meta_i64("split.tensors.count").map(|v| v as u64);
        let declared = match declared {
            Some(d) => d,
            None if missing_parts == 0 => loaded as u64,
            None => {
                return Err(format!(
                    "{}: {} declared part(s) not on disk and the header names no split.tensors.count - the absent tensors cannot be accounted for{}",
                    self.path, missing_parts, self.missing_note()
                ))
            }
        };
        if (declared as usize) < loaded {
            return Err(format!(
                "{}: the loaded parts hold {loaded} tensors, more than the split.tensors.count {declared} the header names - a corrupt split set",
                self.path
            ));
        }
        Ok(SplitAccount {
            declared,
            loaded,
            absent: declared - loaded as u64,
            missing_parts,
        })
    }
}

impl Gguf {
    /// Read and parse a GGUF file's metadata. The prefix read grows (8 MB → … → whole file) until
    /// the header parses, so a model with a huge embedded vocabulary still opens. A split set
    /// (`split.count > 1`) opens its siblings here too, metadata-only. THE SPLIT KVs ARE ADVISORY
    /// (Orca item 710): a sibling that is not on disk is recorded in [`Gguf::missing_splits`], never
    /// an error - the load succeeds if and only if every tensor the architecture needs is in the
    /// parts that loaded ([`Gguf::require_tensors`]); a sibling that is on disk but unopenable is an
    /// error naming it.
    pub fn open(path: &str) -> Result<Gguf, String> {
        let mut g = Gguf::open_single(path)?;
        g.open_splits()?;
        Ok(g)
    }

    /// [`Gguf::open`] for ONE file, never following its own `split.*` keys — the recursion guard
    /// that keeps a sibling's parse from re-deriving its siblings.
    fn open_single(path: &str) -> Result<Gguf, String> {
        let mut want = 8usize << 20;
        loop {
            let (buf, len) = read_prefix(path, want).map_err(|e| format!("{path}: {e}"))?;
            match Gguf::parse(path, &buf, len) {
                Ok(g) => return Ok(g),
                Err(e) => {
                    if want as u64 >= len {
                        return Err(e);
                    }
                    want = (want * 4).min(len as usize);
                }
            }
        }
    }

    /// Open every sibling split named by `split.no`/`split.count`. The on-disk pattern is
    /// llama.cpp's: file `i+1` of `count` carries `split.no = i` and is named
    /// `<base>-<i+1:05>-of-<count:05>.gguf`. THE SPLIT KVs ARE ADVISORY (Orca item 710): a named
    /// sibling that is not on disk goes to [`Gguf::missing_splits`] and the load goes on with the
    /// parts that exist - the architecture's loader refuses by name when a tensor it needs is in
    /// no loaded part ([`Gguf::require_tensors`]), so a whole model named as part one of two loads
    /// and a half model does not look whole. A path the pattern cannot name (no `.gguf`, no
    /// `-NNNNN-of-NNNNN` suffix) names no sibling and is not an error either. A sibling that IS on
    /// disk but does not parse is a hard error naming it.
    fn open_splits(&mut self) -> Result<(), String> {
        let count = self.meta_i64("split.count").unwrap_or(1);
        let no = self.meta_i64("split.no").unwrap_or(0);
        if count <= 1 {
            return Ok(());
        }
        let Some(stem) = self.path.strip_suffix(".gguf") else {
            return Ok(());
        };
        let suffix = format!("-{:05}-of-{:05}", no + 1, count);
        let Some(base) = stem.strip_suffix(&suffix) else {
            return Ok(());
        };
        for s in 0..count {
            if s == no {
                continue; // this file, already parsed
            }
            let p = format!("{base}-{:05}-of-{:05}.gguf", s + 1, count);
            match std::path::Path::new(&p).try_exists() {
                // not on disk: advisory, recorded - the needed-tensor check decides
                Ok(false) => self.missing_splits.push(p),
                Ok(true) => {
                    let part =
                        Gguf::open_single(&p).map_err(|e| format!("sibling split {p}: {e}"))?;
                    // tensor names are DISJOINT across a split set (llama.cpp distributes whole
                    // tensors over whole files); a name in two parts is a corrupt set, refused by
                    // name rather than silently served from the first (`owner` returns the first)
                    for t in &part.tensors {
                        if self.owner(&t.name).is_some() {
                            return Err(format!(
                                "split set: tensor {} is in both {} and {p} - a split set names each tensor once",
                                t.name, self.path
                            ));
                        }
                    }
                    self.splits.push(part);
                }
                Err(e) => return Err(format!("sibling split {p}: {e}")),
            }
        }
        Ok(())
    }

    /// The file that owns `name` — this one, else the first split holding it.
    pub(crate) fn owner(&self, name: &str) -> Option<&Gguf> {
        if self.tidx.get(&name.to_string()).is_some() {
            return Some(self);
        }
        self.splits
            .iter()
            .find(|s| s.tidx.get(&name.to_string()).is_some())
    }

    /// The tail every `no tensor` refusal carries when the split set is short a part (Orca item
    /// 710): the paths the split KVs named that are not on disk, so a refusal names the absent
    /// tensor AND the missing file. Empty when every named part loaded.
    pub(crate) fn missing_note(&self) -> String {
        if self.missing_splits.is_empty() {
            return String::new();
        }
        format!(
            " — the split set names a part that is not on disk: {}",
            self.missing_splits.join(", ")
        )
    }

    /// The names in `needed` that no loaded part holds, in the order given. The architecture's
    /// needed set is the caller's (its own read sites; the nextn/MTP block is never in it).
    pub fn absent_tensors<'a>(&self, needed: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
        needed
            .into_iter()
            .filter(|n| self.owner(n).is_none())
            .collect()
    }

    /// REFUSE BY NAME when any tensor in `needed` is in no loaded part (Orca item 710): the
    /// refusal lists every absent tensor and every split path that is not on disk; `Ok` when the
    /// set is complete. This is the whole of the advisory split rule - a missing part is not
    /// itself a refusal, an absent NEEDED tensor is - so the caller passes exactly the tensors its
    /// loader reads.
    pub fn require_tensors(&self, needed: &[String]) -> Result<(), String> {
        let absent = self.absent_tensors(needed.iter().map(String::as_str));
        if absent.is_empty() {
            return Ok(());
        }
        let mut msg = format!(
            "{}: {} needed tensor(s) in no loaded part: {}",
            self.path,
            absent.len(),
            absent.join(", ")
        );
        msg.push_str(&self.missing_note());
        Err(msg)
    }

    fn parse(path: &str, buf: &[u8], file_len: u64) -> Result<Gguf, String> {
        let mut c = Cur { b: buf, i: 0 };
        let magic = c.take(4).ok_or("truncated: magic")?;
        if magic != b"GGUF" {
            return Err(format!("bad magic {magic:?} — not a GGUF file"));
        }
        let version = c.u32().ok_or("truncated: version")?;
        if !(2..=3).contains(&version) {
            return Err(format!(
                "GGUF version {version} unsupported (this reader handles 2 and 3)"
            ));
        }
        let n_tensors = c.u64().ok_or("truncated: tensor count")? as usize;
        let n_kv = c.u64().ok_or("truncated: kv count")? as usize;

        let mut kv: Vec<(String, GVal)> = Vec::with_capacity(n_kv.min(1 << 16));
        for i in 0..n_kv {
            let key = c
                .string()
                .ok_or_else(|| format!("truncated: kv[{i}] key"))?;
            let t = c.u32().ok_or_else(|| format!("truncated: kv[{i}] type"))?;
            let v = c
                .value(t, 8)
                .ok_or_else(|| format!("truncated: kv[{i}] ({key}) value of type {t}"))?;
            kv.push((key, v));
        }

        let mut tensors: Vec<GTensor> = Vec::with_capacity(n_tensors.min(1 << 16));
        for i in 0..n_tensors {
            let name = c
                .string()
                .ok_or_else(|| format!("truncated: tensor[{i}] name"))?;
            let nd = c
                .u32()
                .ok_or_else(|| format!("truncated: tensor[{i}] n_dims"))?
                as usize;
            if nd > 4 {
                return Err(format!("tensor[{i}] {name}: n_dims {nd} > 4"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(
                    c.u64()
                        .ok_or_else(|| format!("truncated: tensor[{i}] dims"))?,
                );
            }
            let ggml_type = c
                .u32()
                .ok_or_else(|| format!("truncated: tensor[{i}] type"))?;
            let offset = c
                .u64()
                .ok_or_else(|| format!("truncated: tensor[{i}] offset"))?;
            tensors.push(GTensor {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        // The two name→index maps are hashtrinity's map face, collected straight from the parse.
        let kidx: Table<String, usize> = kv
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.clone(), i))
            .collect();
        let tidx: Table<String, usize> = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        let alignment = kidx
            .get(&"general.alignment".to_string())
            .and_then(|&i| kv[i].1.as_i64())
            .map(|v| v as u64)
            .filter(|v| *v > 0)
            .unwrap_or(32);
        let header_end = c.i as u64;
        let data0 = header_end.div_ceil(alignment) * alignment;

        Ok(Gguf {
            path: path.to_string(),
            version,
            kv,
            kidx,
            tensors,
            tidx,
            splits: Vec::new(),
            missing_splits: Vec::new(),
            alignment,
            data0,
            file_len,
            header_end,
        })
    }

    /// One-probe metadata lookup.
    pub fn meta(&self, key: &str) -> Option<&GVal> {
        self.kidx.get(&key.to_string()).map(|&i| &self.kv[i].1)
    }
    /// Metadata as an integer.
    pub fn meta_i64(&self, key: &str) -> Option<i64> {
        self.meta(key).and_then(GVal::as_i64)
    }
    /// Metadata as a float.
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta(key).and_then(GVal::as_f64)
    }
    /// Metadata as a string.
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(GVal::as_str)
    }
    /// The architecture prefix (`general.architecture`) — the `<arch>.*` keys hang off it.
    pub fn arch(&self) -> &str {
        self.meta_str("general.architecture").unwrap_or("")
    }
    /// `<arch>.<suffix>` as an integer, e.g. `block_count`.
    pub fn arch_i64(&self, suffix: &str) -> Option<i64> {
        self.meta_i64(&format!("{}.{suffix}", self.arch()))
    }
    /// `<arch>.<suffix>` as a float.
    pub fn arch_f64(&self, suffix: &str) -> Option<f64> {
        self.meta_f64(&format!("{}.{suffix}", self.arch()))
    }

    /// One-probe tensor lookup — this file first, then the sibling splits. Names are disjoint
    /// across a split set, so the fall-through order never matters.
    pub fn tensor(&self, name: &str) -> Option<&GTensor> {
        if let Some(&i) = self.tidx.get(&name.to_string()) {
            return Some(&self.tensors[i]);
        }
        self.splits
            .iter()
            .find_map(|s| s.tidx.get(&name.to_string()).map(|&i| &s.tensors[i]))
    }

    /// Read a tensor's raw payload straight off disk (no whole-file resident copy). A tensor that
    /// lives in a sibling split is read from THAT file via [`Gguf::owner`].
    pub fn tensor_bytes(&self, t: &GTensor) -> Result<Vec<u8>, String> {
        let n = t
            .n_bytes()
            .ok_or_else(|| format!("{}: unsized ggml type {}", t.name, t.ggml_type))?;
        self.tensor_bytes_prefix(t, n)
    }

    /// Read the first `n` bytes of a tensor's payload. The point is the two 1.27e9-element tensors
    /// in Qwen3.8-27B (`token_embd` Q2_K, `output` Q3_K): dequantizing either in full is 5 GB of
    /// `f32`, and a check over whole leading BLOCKS is the same arithmetic on a prefix. Reads route
    /// through [`Gguf::owner`] so a split's tensor reads its own file's bytes, not this file's.
    pub fn tensor_bytes_prefix(&self, t: &GTensor, n: u64) -> Result<Vec<u8>, String> {
        let g = self.owner(&t.name).unwrap_or(self);
        let at = g.data0 + t.offset;
        if at + n > g.file_len {
            return Err(format!(
                "{}: [{at}, {}) past EOF {}",
                t.name,
                at + n,
                g.file_len
            ));
        }
        // through [`read_at`], so the kernel's page-cache copy is released as the heap copy
        // lands (the embed's raw rows are held in RAM; their file copy must not be held too)
        read_at(&g.path, at, n)
    }

    /// Dequantize a tensor to `f32`. PQ2_0 goes through [`dequant_pq2_0`]; the k-quant/i-quant
    /// super-blocks through [`dequant_super_block`]; IQ4_NL through [`dequant_iq4_nl`]; F32/F16/BF16
    /// are widened. Split sets route through [`Gguf::owner`] so a tensor living in a sibling file
    /// reads from that file.
    pub fn dequant(&self, name: &str) -> Result<Vec<f32>, String> {
        self.dequant_prefix(name, usize::MAX)
    }

    /// [`Gguf::dequant`] over the first `max` elements, rounded DOWN to whole blocks (so no block is
    /// half-read) and clamped to the tensor. `usize::MAX` is the whole tensor.
    pub fn dequant_prefix(&self, name: &str, max: usize) -> Result<Vec<f32>, String> {
        let t = self
            .tensor(name)
            .ok_or_else(|| format!("no tensor {name}{}", self.missing_note()))?;
        let (qk, bb) = block_geom(t.ggml_type).ok_or_else(|| {
            format!(
                "{name}: no dequantizer for ggml type {} ({})",
                t.ggml_type,
                ggml_type_name(t.ggml_type)
            )
        })?;
        let n = if max == usize::MAX {
            t.n_elements() as usize
        } else {
            (max / qk * qk).min(t.n_elements() as usize)
        };
        let raw = self.tensor_bytes_prefix(t, n.div_ceil(qk) as u64 * bb as u64)?;
        dequant_raw(name, t.ggml_type, &raw, n)
    }

    /// Dequantize a BLOCK-ALIGNED element range `[elem_off, elem_off + n_elem)` of a tensor — the
    /// expert-slice reader. `ffn_*_exps` stores 256 experts along the LAST dimension with the
    /// per-expert slab contiguous, so expert `e` of `[k, dff, n_exp]` starts at element `e·k·dff`;
    /// that count is a whole number of super-blocks, which is what makes a slice dequantizable at
    /// all. Per-expert reads cap the load peak at ONE expert's f32 slab (4 MB here) instead of the
    /// whole `[k, dff, 256]` tensor (1.07 GB of f32), which is the difference between fitting and
    /// not fitting the machine. A tensor living in a sibling split reads from that file, and the
    /// range is checked against the tensor's own bounds — never a byte past it.
    pub fn dequant_range(
        &self,
        name: &str,
        elem_off: u64,
        n_elem: u64,
    ) -> Result<Vec<f32>, String> {
        let t = self
            .tensor(name)
            .ok_or_else(|| format!("no tensor {name}{}", self.missing_note()))?;
        let (qk, bb) = block_geom(t.ggml_type).ok_or_else(|| {
            format!(
                "{name}: no dequantizer for ggml type {} ({})",
                t.ggml_type,
                ggml_type_name(t.ggml_type)
            )
        })?;
        let (qk, bb) = (qk as u64, bb as u64);
        if !elem_off.is_multiple_of(qk) || !n_elem.is_multiple_of(qk) {
            return Err(format!(
                "{name}: dequant_range [{elem_off}, {}) is not whole {qk}-blocks",
                elem_off + n_elem
            ));
        }
        if elem_off + n_elem > t.n_elements() {
            return Err(format!(
                "{name}: range [{elem_off}, {}) past the tensor's {} elements",
                elem_off + n_elem,
                t.n_elements()
            ));
        }
        let g = self.owner(name).unwrap_or(self);
        let at = g.data0 + t.offset + elem_off / qk * bb;
        let raw = read_at(&g.path, at, n_elem / qk * bb)?;
        dequant_raw(name, t.ggml_type, &raw, n_elem as usize)
    }

    /// One tensor's RAW storage bytes for an element range — whole blocks only, the file's own
    /// bytes VERBATIM. The native-face packers (`quant::native_face_proj`, `q4k_passthrough`)
    /// read through this: the whole point of those faces is that nothing re-quantizes or
    /// re-decodes on the way in. Returns the ggml type beside the bytes so a caller cannot
    /// mislabel the face it just built.
    pub fn raw_range(
        &self,
        name: &str,
        elem_off: u64,
        n_elem: u64,
    ) -> Result<(u32, Vec<u8>), String> {
        let t = self
            .tensor(name)
            .ok_or_else(|| format!("no tensor {name}{}", self.missing_note()))?;
        let (qk, bb) = block_geom(t.ggml_type).ok_or_else(|| {
            format!(
                "{name}: no block geometry for ggml type {} ({})",
                t.ggml_type,
                ggml_type_name(t.ggml_type)
            )
        })?;
        let (qk, bb) = (qk as u64, bb as u64);
        if !elem_off.is_multiple_of(qk) || !n_elem.is_multiple_of(qk) {
            return Err(format!(
                "{name}: raw_range [{elem_off}, {}) is not whole {qk}-blocks",
                elem_off + n_elem
            ));
        }
        if elem_off + n_elem > t.n_elements() {
            return Err(format!(
                "{name}: raw_range [{elem_off}, {}) past the tensor's {} elements",
                elem_off + n_elem,
                t.n_elements()
            ));
        }
        let g = self.owner(name).unwrap_or(self);
        let at = g.data0 + t.offset + elem_off / qk * bb;
        let raw = read_at(&g.path, at, n_elem / qk * bb)?;
        Ok((t.ggml_type, raw))
    }
}

// Under test only: the elements [`dequant_raw`] has formed on this thread, per ggml type — the
// pin that a serving load forms no weight value where the as-stored face serves (Orca item 523;
// `qwen4_load_tests::native_faces_dequantize_nothing_at_load`). Thread-local because the
// loaders dequantize on their calling thread and the tests run in parallel.
#[cfg(test)]
thread_local! {
    static FORMED: std::cell::RefCell<std::collections::BTreeMap<u32, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

#[cfg(test)]
fn note_formed(ggml_type: u32, n: u64) {
    FORMED.with(|m| *m.borrow_mut().entry(ggml_type).or_insert(0) += n);
}

/// Takes this thread's tally — elements formed by [`dequant_raw`] per ggml type since the last
/// take — and clears it. `cfg(test)`: the serving build carries no counter.
#[cfg(test)]
pub(crate) fn dequant_formed_take() -> std::collections::BTreeMap<u32, u64> {
    FORMED.with(|m| std::mem::take(&mut *m.borrow_mut()))
}

/// The dequantizer dispatch [`Gguf::dequant_prefix`] and [`Gguf::dequant_range`] share, so a type
/// present in one and absent from the other cannot drift apart — the same one-table rule
/// [`block_geom`] states for the sizing arithmetic. `pub` because a row-gather that streams a
/// resident RAW table ([`crate::serve::model::RawRows`]) dequants single-row slices through it.
pub fn dequant_raw(name: &str, ggml_type: u32, raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    #[cfg(test)]
    note_formed(ggml_type, n as u64);
    match ggml_type {
        GGML_TYPE_F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        GGML_TYPE_F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| crate::serve::model::f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        GGML_TYPE_BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| crate::serve::model::bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        GGML_TYPE_Q8_0 => Ok(dequant_q8_0(raw, n)),
        // PQ2_0 is served as stored (serve::model::ternary_gemv); only the tests may dequantize it,
        // as the oracle for the parity check. A release build refuses by name.
        #[cfg(test)]
        GGML_TYPE_PQ2_0 => Ok(dequant_pq2_0(raw, n)),
        #[cfg(not(test))]
        GGML_TYPE_PQ2_0 => Err(format!(
            "{name}: PQ2_0 is served AS STORED; this build has no dequantizer for it"
        )),
        GGML_TYPE_IQ4_NL => Ok(dequant_iq4_nl(raw, n)),
        // IQ2_XXS / IQ2_XS / IQ1_S have no decoder in this crate in ANY build: refused by name,
        // never a fall-through "no dequantizer for ggml type N".
        GGML_TYPE_IQ2_XXS | GGML_TYPE_IQ2_XS | GGML_TYPE_IQ1_S => {
            Err(refused_as_stored_error(name, ggml_type))
        }
        // The refused super-block family (Orca item 700). In a serving build the dispatch refuses
        // each by name before any decoder can be reached; the tests and the `oracle` feature are
        // the only door (the parity oracle for the as-stored carriers), exactly as IQ4_XS below.
        #[cfg(not(any(test, feature = "oracle")))]
        t if is_refused_as_stored(t) => Err(refused_as_stored_error(name, t)),
        t if super_block_bytes(t).is_some() => Ok(dequant_super_block(t, raw, n)),
        other => Err(format!(
            "{name}: no dequantizer for ggml type {other} ({})",
            ggml_type_name(other)
        )),
    }
}

// ── PQ2_0 ───────────────────────────────────────────────────────────────────────────────────────

/// The fp16 scale of PQ2_0 block `b` in `raw`.
pub fn pq2_0_scale(raw: &[u8], b: usize) -> f32 {
    let o = b * PQ2_0_BLOCK_BYTES;
    crate::serve::model::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
}

/// The 2-bit codes of PQ2_0 block `b`, in `Q2_0` order: weight `4m + l` takes bits `2l..2l+2` of
/// byte `qs[m]`. Values are the raw `q`; the weight is `(q - 1) * scale`.
///
/// **MEASURED, not assumed.** This reader first took upstream `TQ2_0`'s PLANE order (`l*32 + m`),
/// and every statistic it reports is a bijection of the truth, so nothing in the reader could
/// see the difference. On the real 27B file the native path scored 20.09 bits per token of prose
/// (worse than a uniform model); on the reference runtime's own Q8_0 re-expression of the same
/// weights it scored 3.07. Voting each position against that ground truth over 20,000 blocks of
/// three tensors (`examples/pq2_perm`) returned one bijection, `4m + l`, at every one of the 128
/// positions — which is also what apeiron's own `dequant_pq2_0_row` reads. TQ2_0 (256 weights,
/// scale last) keeps the plane order; PQ2_0 does not.
pub fn pq2_0_codes(raw: &[u8], b: usize, out: &mut [u8; PQ2_0_QK]) {
    let o = b * PQ2_0_BLOCK_BYTES + 2;
    let qs = &raw[o..o + 32];
    for (m, &byte) in qs.iter().enumerate() {
        for l in 0..4 {
            out[m * 4 + l] = (byte >> (2 * l)) & 3;
        }
    }
}

/// **Q8_0 → f32.** `w = d · q`, one f16 scale per 32 int8 codes, scale first then codes. No
/// interleave and no codebook — which is exactly why a GGUF load path should be built on this type
/// first and extended to the i-quants afterwards.
pub fn dequant_q8_0(raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let nb = n.div_ceil(Q8_0_QK);
    for b in 0..nb {
        let o = b * Q8_0_BLOCK_BYTES;
        if o + Q8_0_BLOCK_BYTES > raw.len() {
            break;
        }
        let d = crate::serve::model::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
        for j in 0..Q8_0_QK {
            if out.len() == n {
                break;
            }
            out.push(d * (raw[o + 2 + j] as i8) as f32);
        }
    }
    out.resize(n, 0.0);
    out
}

/// Dequantize `n` PQ2_0 weights from `raw`: `w = (q - 1) * fp16_scale`, 128 weights per 34-byte
/// block, so the values land on `{-d, 0, +d}` — native ternary, no lookup table.
/// Test-only (Orca item 557): the reference `(q - 1) * d` for the parity oracle. The serving
/// path never calls this; it reads the codes directly.
#[cfg(test)]
pub fn dequant_pq2_0(raw: &[u8], n: usize) -> Vec<f32> {
    let nb = n.div_ceil(PQ2_0_QK);
    assert!(
        raw.len() >= nb * PQ2_0_BLOCK_BYTES,
        "PQ2_0: {} bytes for {n} weights, need {}",
        raw.len(),
        nb * PQ2_0_BLOCK_BYTES
    );
    let mut out = vec![0f32; n];
    let mut codes = [0u8; PQ2_0_QK];
    for b in 0..nb {
        let d = pq2_0_scale(raw, b);
        pq2_0_codes(raw, b, &mut codes);
        let base = b * PQ2_0_QK;
        let take = PQ2_0_QK.min(n - base);
        for (j, &q) in codes[..take].iter().enumerate() {
            out[base + j] = (f32::from(q) - 1.0) * d;
        }
    }
    out
}

// ── the k-quant / i-quant super-blocks ──────────────────────────────────────────────────────────
//
// Seven types, one shape: `blk` is ONE super-block's bytes, `out` receives its 256 weights in
// storage order. Every one of these is a transliteration of `dequantize_row_*` in
// `~/Workspace/llama.cpp/ggml/src/ggml-quants.c`, graded elementwise against that function's own
// output by `bedrock/examples/gguf_deq_check.rs` — the arithmetic is identical, so the target is
// bit-exactness, not agreement.

use super::gguf_tables::KVALUES_IQ4NL;
// REFUSED_AS_STORED's decoders are cfg(test)/oracle only: their tables are imported under the
// same door, so a serving build has neither the decoder nor its table (Orca item 700).
#[cfg(any(test, feature = "oracle"))]
use super::gguf_tables::{IQ1S_GRID, IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

/// Little-endian `f16` at `b[i..i+2]`.
#[inline]
fn f16le(b: &[u8], i: usize) -> f32 {
    crate::serve::model::f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Little-endian `u16` at `b[i..i+2]`.
#[inline]
// The gated decoders' byte and sign helpers (Orca item 700): no serving build calls them.
#[cfg(any(test, feature = "oracle"))]
fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// Little-endian `u32` at `b[i..i+4]`.
#[inline]
#[cfg(any(test, feature = "oracle"))]
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// `+1.0` / `-1.0` for the sign bit `mask` selects out of a packed sign byte.
#[inline]
#[cfg(any(test, feature = "oracle"))]
fn sign_of(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// **Q2_K → f32.** `w = d·(sc & 0xF)·q − dmin·(sc >> 4)`, sixteen 16-weight groups sharing one
/// packed `(scale, min)` byte each. The two `f16` fields are at the END of the block, after the
/// quants — the one field-order surprise in the k-quant family.
// REFUSED_AS_STORED (Orca item 700): the decoder exists only for the tests and the `oracle`
// feature; a serving build has no symbol for it (the lock of PR 84's form, at the decoder).
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_q2_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, QK_K / 16 + QK_K / 4);
    let dmin = f16le(blk, QK_K / 16 + QK_K / 4 + 2);
    let scales = &blk[..QK_K / 16];
    let mut is = 0usize;
    let mut y = 0usize;
    for half in 0..2 {
        let q = &blk[QK_K / 16 + half * 32..];
        let mut shift = 0u32;
        for _ in 0..4 {
            for lo in [0usize, 16] {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0xF);
                let ml = dmin * f32::from(sc >> 4);
                for l in 0..16 {
                    out[y] = dl * f32::from((q[l + lo] >> shift) & 3) - ml;
                    y += 1;
                }
            }
            shift += 2;
        }
    }
}

/// **Q3_K → f32.** `w = d·(sc − 32)·(q − 4·[hmask bit clear])`, the third bit of every quant living
/// in a separate 32-byte plane and the sixteen 6-bit scales packed across 12 bytes by the
/// `kmask1/kmask2` shuffle this reproduces exactly.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_q3_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let d_all = f16le(blk, QK_K / 8 + QK_K / 4 + 12);
    let hm = &blk[..QK_K / 8];
    let sc_raw = &blk[QK_K / 8 + QK_K / 4..QK_K / 8 + QK_K / 4 + 12];

    let mut aux = [0u32; 4];
    for (k, a) in aux.iter_mut().take(3).enumerate() {
        *a = u32le(sc_raw, 4 * k);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    // `const int8_t * scales = (const int8_t *) aux` — sixteen SIGNED bytes, little-endian.
    let mut scales = [0i8; 16];
    for (k, s) in scales.iter_mut().enumerate() {
        *s = (aux[k / 4] >> (8 * (k % 4))) as u8 as i8;
    }

    let mut m = 1u32;
    let mut is = 0usize;
    let mut y = 0usize;
    for half in 0..2 {
        let q = &blk[QK_K / 8 + half * 32..];
        let mut shift = 0u32;
        for _ in 0..4 {
            for lo in [0usize, 16] {
                let dl = d_all * (f32::from(scales[is]) - 32.0);
                is += 1;
                for l in 0..16 {
                    let hi: i32 = if u32::from(hm[l + lo]) & m != 0 { 0 } else { 4 };
                    out[y] = dl * (i32::from((q[l + lo] >> shift) & 3) - hi) as f32;
                    y += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// The `j`-th of the eight packed 6-bit `(scale, min)` pairs Q4_K and Q5_K share, ggml's
/// `get_scale_min_k4`: pairs 0..4 take two nibbled 6-bit fields each, pairs 4..8 reassemble across
/// the two leftover 2-bit crumbs of every scale byte.
pub(crate) fn q4k_scale_min(scales: &[u8; K_SCALE_SIZE], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// **Q4_K → f32.** `w = d·sc·q − dmin·m` over eight 32-weight groups sharing the twelve packed
/// scale bytes ([`q4k_scale_min`]); each 32-byte `qs` window serves one 64-weight group, low
/// nibbles with pair `2b` and high nibbles with pair `2b+1`. A transliteration of ggml's
/// `dequantize_row_q4_K`; graded bit-for-bit against apeiron's `dequant_q4_k_block` by
/// `tests/gguf_qwen4.rs` on the fixture bytes.
pub fn dequant_q4_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let dmin = f16le(blk, 2);
    let sc: [u8; K_SCALE_SIZE] = blk[4..4 + K_SCALE_SIZE].try_into().unwrap();
    for b in 0..QK_K / 64 {
        let (sl, ml) = q4k_scale_min(&sc, 2 * b);
        let d1 = d * f32::from(sl);
        let m1 = dmin * f32::from(ml);
        let (sh, mh) = q4k_scale_min(&sc, 2 * b + 1);
        let d2 = d * f32::from(sh);
        let m2 = dmin * f32::from(mh);
        for l in 0..32 {
            out[64 * b + l] = d1 * f32::from(blk[4 + K_SCALE_SIZE + 32 * b + l] & 0xF) - m1;
            out[64 * b + 32 + l] = d2 * f32::from(blk[4 + K_SCALE_SIZE + 32 * b + l] >> 4) - m2;
        }
    }
}

/// **Q5_K → f32.** Q4_K's unpack plus one high bit per weight. The `qh` plane is not walked per
/// group — group `b` reads bit `2b` of `qh[l]` for its low nibble at position `l` and bit `2b+1`
/// for its high nibble, so all four groups sweep one 32-byte `qh`. A transliteration of ggml's
/// `dequantize_row_q5_K` (whose `u1`/`u2` start at 1/2 and rotate `<< 2` per group — exactly this
/// bit plan); apeiron has no Q5_K, so the pin is the reference written out in
/// `tests/gguf_qwen4.rs::q5_k_matches_ggml_reference`.
pub fn dequant_q5_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let dmin = f16le(blk, 2);
    let sc: [u8; K_SCALE_SIZE] = blk[4..4 + K_SCALE_SIZE].try_into().unwrap();
    let qh = &blk[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
    for b in 0..QK_K / 64 {
        let (sl, ml) = q4k_scale_min(&sc, 2 * b);
        let d1 = d * f32::from(sl);
        let m1 = dmin * f32::from(ml);
        let (sh, mh) = q4k_scale_min(&sc, 2 * b + 1);
        let d2 = d * f32::from(sh);
        let m2 = dmin * f32::from(mh);
        let u1 = 1u32 << (2 * b); // group b's low-nibble high bit, ggml's rotating `u1`
        let u2 = 2u32 << (2 * b); // and high-nibble high bit, `u2`
        for l in 0..32 {
            let q = blk[4 + K_SCALE_SIZE + QK_K / 8 + 32 * b + l];
            let q1 = i32::from(q & 0xF) + i32::from(u32::from(qh[l]) & u1 != 0) * 16;
            let q2 = i32::from(q >> 4) + i32::from(u32::from(qh[l]) & u2 != 0) * 16;
            out[64 * b + l] = d1 * q1 as f32 - m1;
            out[64 * b + 32 + l] = d2 * q2 as f32 - m2;
        }
    }
}

/// **Q6_K → f32.** `w = d·sc·(q − 32)` with 16 signed 8-bit group scales and the `f16` scale LAST
/// in the block. Each 128-weight half packs its 6-bit codes as four interleaved nibble/bit planes:
/// `ql[l]` low nibble → `y[l]`, `ql[l+32]` low → `y[l+32]`, `ql[l]` high → `y[l+64]`, `ql[l+32]`
/// high → `y[l+96]`, with `qh[l]`'s two-bit fields on top. A transliteration of ggml's
/// `dequantize_row_q6_K`; graded bit-for-bit against apeiron's `dequant_q6_k_block` by
/// `tests/gguf_qwen4.rs` on the fixture bytes.
pub fn dequant_q6_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, QK_K / 2 + QK_K / 4 + QK_K / 16);
    let qh0 = QK_K / 2;
    let sc0 = QK_K / 2 + QK_K / 4;
    for n in 0..QK_K / 128 {
        let ql = &blk[n * 64..n * 64 + 64];
        let qh = &blk[qh0 + n * 32..qh0 + n * 32 + 32];
        let sc = &blk[sc0 + n * 8..sc0 + n * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = (i32::from(ql[l] & 0xF) | (i32::from(qh[l] & 3) << 4)) - 32;
            let q2 = (i32::from(ql[l + 32] & 0xF) | (i32::from((qh[l] >> 2) & 3) << 4)) - 32;
            let q3 = (i32::from(ql[l] >> 4) | (i32::from((qh[l] >> 4) & 3) << 4)) - 32;
            let q4 = (i32::from(ql[l + 32] >> 4) | (i32::from((qh[l] >> 6) & 3) << 4)) - 32;
            let y = n * 128 + l;
            out[y] = d * f32::from(sc[is] as i8) * q1 as f32;
            out[y + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
            out[y + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
            out[y + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
        }
    }
}

/// **IQ4_XS → f32.** `w = d·(ls − 32)·kvalues_iq4nl[nibble]`, eight groups of 32 whose 6-bit scales
/// are split across `scales_l` (low nibble) and `scales_h` (two high bits). The 16 nibbles of a byte
/// pair are 16 apart in the output, not adjacent.
///
/// Not compiled into a serving build (Orca item 523, the owner law at compile time): the tests and
/// the `oracle` feature are the only doors — the parity oracle for the as-stored carrier the basis
/// is building. A serving build carries no IQ4_XS decode symbol at all.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_iq4_xs_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let scales_h = u16le(blk, 2);
    let scales_l = &blk[4..4 + QK_K / 64];
    let qs = &blk[4 + QK_K / 64..];
    for ib in 0..QK_K / 32 {
        let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
            | ((i32::from(scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        let q = &qs[16 * ib..];
        for j in 0..16 {
            out[32 * ib + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0xf)]);
            out[32 * ib + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
        }
    }
}

/// **IQ4_NL → f32.** The 32-weight sibling of IQ4_XS with one f16 scale and no sub-scales:
/// `w = d·kvalues_iq4nl[nibble]`. ggml's `dequantize_row_iq4_nl`: the LOW nibble of byte `j` is
/// weight `j`, the HIGH nibble is weight `j + 16` — the same 16-apart pairing IQ4_XS uses, not
/// adjacent pairs. Whole 32-weight blocks only, as ggml asserts; `n` past the last whole block is
/// not produced.
pub fn dequant_iq4_nl(raw: &[u8], n: usize) -> Vec<f32> {
    let nb = n / IQ4_NL_QK;
    let mut out = vec![0f32; nb * IQ4_NL_QK];
    for b in 0..nb {
        let blk = &raw[b * IQ4_NL_BLOCK_BYTES..];
        let d = f16le(blk, 0);
        let qs = &blk[2..2 + IQ4_NL_QK / 2];
        let o = &mut out[b * IQ4_NL_QK..];
        for j in 0..IQ4_NL_QK / 2 {
            o[j] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0xf)]);
            o[j + IQ4_NL_QK / 2] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
        }
    }
    out
}

/// **IQ3_XXS → f32.** Eight groups of 32; each group's trailing `u32` carries a 4-bit scale in its
/// top nibble and four 7-bit sign codes below it, and each byte of `qs` indexes `iq3xxs_grid` for
/// four output weights.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_iq3_xxs_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let qs = &blk[2..2 + QK_K / 4];
    let sas = &blk[2 + QK_K / 4..];
    for ib32 in 0..QK_K / 32 {
        let aux32 = u32le(sas, 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])];
            let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])];
            let y = 32 * ib32 + 8 * l;
            for j in 0..4 {
                out[y + j] = db * ((g1 >> (8 * j)) & 0xff) as f32 * sign_of(signs, j);
                out[y + j + 4] = db * ((g2 >> (8 * j)) & 0xff) as f32 * sign_of(signs, j + 4);
            }
        }
    }
}

/// **IQ3_S → f32.** `iq3s_grid` is 512 entries, so every index takes a ninth bit out of `qh` — bit
/// `2l` for the even grid slot, bit `2l+1` for the odd, which is what the two different shift
/// expressions in ggml's loop encode. Signs are explicit bytes, not a code.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_iq3_s_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let qs = &blk[2..2 + QK_K / 4];
    let qh = &blk[2 + QK_K / 4..2 + QK_K / 4 + QK_K / 32];
    let signs = &blk[2 + QK_K / 4 + QK_K / 32..2 + QK_K / 4 + QK_K / 32 + QK_K / 8];
    let scales = &blk[2 + 13 * (QK_K / 32)..];

    let mut y = 0usize;
    let mut qo = 0usize;
    let mut so = 0usize;
    for ib32 in (0..QK_K / 32).step_by(2) {
        let db = [
            d * f32::from(1 + 2 * u16::from(scales[ib32 / 2] & 0xf)),
            d * f32::from(1 + 2 * u16::from(scales[ib32 / 2] >> 4)),
        ];
        for (h, dbh) in db.iter().enumerate() {
            let qhb = u32::from(qh[ib32 + h]);
            for l in 0..4 {
                let i1 = u32::from(qs[qo + 2 * l]) | ((qhb << (8 - 2 * l)) & 256);
                let i2 = u32::from(qs[qo + 2 * l + 1]) | ((qhb << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[i1 as usize];
                let g2 = IQ3S_GRID[i2 as usize];
                let s = signs[so + l];
                for j in 0..4 {
                    out[y + j] = dbh * ((g1 >> (8 * j)) & 0xff) as f32 * sign_of(s, j);
                    out[y + j + 4] = dbh * ((g2 >> (8 * j)) & 0xff) as f32 * sign_of(s, j + 4);
                }
                y += 8;
            }
            qo += 8;
            so += 4;
        }
    }
}

/// **IQ2_S → f32.** `iq2s_grid` is 1024 entries of eight UNSIGNED bytes, so each index takes two
/// extra bits from `qh` and each of its eight bytes takes a sign bit from a sign byte. Those sign
/// bytes are the second half of `qs` — the struct declares one 64-byte `qs` and the unpack reads it
/// as 32 bytes of grid index followed by 32 bytes of signs.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_iq2_s_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16le(blk, 0);
    let qs = &blk[2..2 + QK_K / 8];
    let signs = &blk[2 + QK_K / 8..2 + QK_K / 4];
    let qh = &blk[2 + QK_K / 4..2 + QK_K / 4 + QK_K / 32];
    let scales = &blk[2 + QK_K / 4 + QK_K / 32..];
    for ib32 in 0..QK_K / 32 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0xf)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx =
                usize::from(qs[4 * ib32 + l]) | ((usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300);
            let g = IQ2S_GRID[idx];
            let s = signs[4 * ib32 + l];
            let y = 32 * ib32 + 8 * l;
            for j in 0..8 {
                out[y + j] = dl * ((g >> (8 * j)) & 0xff) as f32 * sign_of(s, j);
            }
        }
    }
}

/// **IQ1_M → f32.** `w = dl·(grid_code + δ)`, `δ = ±0.125` per group of 8 and `grid_code ∈ {−1,0,1}`
/// out of `iq1s_grid` read as SIGNED bytes. There is no `f16` field: the super-block scale is
/// reassembled from the top nibble of each of the four `u16` words `scales[8]` is read as, and the
/// remaining 12 bits of each word hold four 3-bit group scales.
#[cfg(any(test, feature = "oracle"))]
pub fn dequant_iq1_m_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let qs = &blk[..QK_K / 8];
    let qh = &blk[QK_K / 8..QK_K / 8 + QK_K / 16];
    let scb = &blk[QK_K / 8 + QK_K / 16..];
    let sc = [u16le(scb, 0), u16le(scb, 2), u16le(scb, 4), u16le(scb, 6)];
    let d = crate::serve::model::f16_to_f32(
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000),
    );
    for ib in 0..QK_K / 32 {
        let w = sc[ib / 2];
        let dl = [
            d * f32::from(2 * ((w >> (6 * (ib % 2))) & 0x7) + 1),
            d * f32::from(2 * ((w >> (6 * (ib % 2) + 3)) & 0x7) + 1),
        ];
        let (h0, h1) = (usize::from(qh[2 * ib]), usize::from(qh[2 * ib + 1]));
        let idx = [
            usize::from(qs[4 * ib]) | ((h0 << 8) & 0x700),
            usize::from(qs[4 * ib + 1]) | ((h0 << 4) & 0x700),
            usize::from(qs[4 * ib + 2]) | ((h1 << 8) & 0x700),
            usize::from(qs[4 * ib + 3]) | ((h1 << 4) & 0x700),
        ];
        let delta = [
            if h0 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h0 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h1 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h1 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
        ];
        for l in 0..4 {
            let g = IQ1S_GRID[idx[l]];
            let s = dl[l / 2];
            let y = 32 * ib + 8 * l;
            for j in 0..8 {
                let code = ((g >> (8 * j)) & 0xff) as u8 as i8;
                out[y + j] = s * (f32::from(code) + delta[l]);
            }
        }
    }
}

/// Dequantize `n` weights of a 256-weight super-block type from `raw`. Dispatches to the ten
/// per-block unpacks above; a trailing partial super-block is truncated rather than dropped, which
/// is what [`dequant_q8_0`] does and what ggml itself refuses (it asserts `k % QK_K == 0`).
///
/// # Panics
/// If `t` is not a super-block type this reader implements, or `raw` is short for `n` weights —
/// and, in a serving build, for `IQ4_XS` by name: that decoder exists only under the tests and
/// the `oracle` feature (Orca item 523).
/// The by-name refusal at the dequantizer, in a serving build: the decoder arm above it is the
/// only decode and is not compiled here (Orca items 523, 700).
#[cfg(not(any(test, feature = "oracle")))]
fn refused_at_dequantizer(name: &str) -> ! {
    panic!(
        "{name} is served AS STORED or not at all: this build has no {name} decoder (Orca item 523)"
    )
}

pub fn dequant_super_block(t: u32, raw: &[u8], n: usize) -> Vec<f32> {
    let bb = super_block_bytes(t).unwrap_or_else(|| panic!("not a super-block ggml type: {t}"));
    let nb = n.div_ceil(QK_K);
    assert!(
        raw.len() >= nb * bb,
        "{}: {} bytes for {n} weights, need {}",
        ggml_type_name(t),
        raw.len(),
        nb * bb
    );
    // A super-block reads `raw[b·bb ..]` and writes `out[b·QK_K ..]` and nothing else, so the blocks
    // are ORDER-FREE and `par_chunks_mut` gives each thread a disjoint borrow with no unsafe. This
    // is the load's serial half: once the Q4 pack was parallelised (`q4_row_chart_direct`),
    // dequantisation was ~52% of a 63 s wall on Qwen3.8-27B while 28 of 32 cores idled.
    //
    // The last chunk is short when `n` is not a whole number of super-blocks — `dst.len()` carries
    // that, which is the same `take` the serial loop computed.
    let mut out = vec![0f32; n];
    out.par_chunks_mut(QK_K).enumerate().for_each(|(b, dst)| {
        let src = &raw[b * bb..(b + 1) * bb];
        let mut blk = [0f32; QK_K];
        match t {
            // The basis's exact as-stored face: always compiled.
            GGML_TYPE_Q4_K => dequant_q4_k_block(src, &mut blk),
            GGML_TYPE_Q5_K => dequant_q5_k_block(src, &mut blk),
            GGML_TYPE_Q6_K => dequant_q6_k_block(src, &mut blk),
            // REFUSED_AS_STORED (Orca item 700): no as-stored form on the basis. The decoder is
            // compiled for the tests and the `oracle` feature only; a serving build refuses by
            // name, exactly as IQ4_XS (the lock of PR 84's form, at the dequantizer).
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_Q2_K => dequant_q2_k_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_Q2_K => refused_at_dequantizer("Q2_K"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_Q3_K => dequant_q3_k_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_Q3_K => refused_at_dequantizer("Q3_K"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_IQ3_XXS => dequant_iq3_xxs_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_IQ3_XXS => refused_at_dequantizer("IQ3_XXS"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_IQ3_S => dequant_iq3_s_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_IQ3_S => refused_at_dequantizer("IQ3_S"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_IQ2_S => dequant_iq2_s_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_IQ2_S => refused_at_dequantizer("IQ2_S"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_IQ4_XS => dequant_iq4_xs_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_IQ4_XS => refused_at_dequantizer("IQ4_XS"),
            #[cfg(any(test, feature = "oracle"))]
            GGML_TYPE_IQ1_M => dequant_iq1_m_block(src, &mut blk),
            #[cfg(not(any(test, feature = "oracle")))]
            GGML_TYPE_IQ1_M => refused_at_dequantizer("IQ1_M"),
            _ => unreachable!(),
        }
        dst.copy_from_slice(&blk[..dst.len()]);
    });
    out
}

// ── the gate ────────────────────────────────────────────────────────────────────────────────────

/// `servefold gguf <file.gguf> [tensor]` — parse the file, dump the KV table, sample the tensor
/// directory, dequantize one PQ2_0 tensor and report the code distribution, the scales, and the
/// byte arithmetic. Numbers only; nothing here decides whether the model can be served.
pub fn gguf_main(args: &[String]) {
    let path = args.first().cloned().unwrap_or_else(|| {
        "/home/socol/models/ternary-bonsai-1.7b/Ternary-Bonsai-1.7B-PQ2_0.gguf".into()
    });
    let probe = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "blk.0.attn_q.weight".into());

    let t0 = std::time::Instant::now();
    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            println!("GGUF OPEN FAILED — {e}");
            std::process::exit(1);
        }
    };
    let open_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("═══ GGUF ═══ {path}");
    println!(
        "  v{} | {} tensors | {} kv | alignment {} | header ends {} → data0 {} | file {} B ({:.1} MB) | parsed in {open_ms:.1} ms",
        g.version,
        g.tensors.len(),
        g.kv.len(),
        g.alignment,
        g.header_end,
        g.data0,
        g.file_len,
        g.file_len as f64 / 1e6
    );

    // ── KV table ────────────────────────────────────────────────────────────────────────────────
    println!("\n── metadata ({} keys, arrays sampled) ──", g.kv.len());
    for (k, v) in &g.kv {
        println!("  {k:<44} = {}", v.brief(6));
    }

    // ── the shape a loader will need ────────────────────────────────────────────────────────────
    let arch = g.arch().to_string();
    println!("\n── {arch} shape ──");
    let gi = |s: &str| {
        g.arch_i64(s)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".into())
    };
    println!(
        "  blocks {} | d_model {} | ffn {} | heads {} / kv {} | key_len {} | val_len {} | ctx {}",
        gi("block_count"),
        gi("embedding_length"),
        gi("feed_forward_length"),
        gi("attention.head_count"),
        gi("attention.head_count_kv"),
        gi("attention.key_length"),
        gi("attention.value_length"),
        gi("context_length")
    );
    println!(
        "  rope freq_base {:?} | rope scaling type {:?} factor {:?} orig_ctx {:?} | rms_eps {:?}",
        g.arch_f64("rope.freq_base"),
        g.meta_str(&format!("{arch}.rope.scaling.type")),
        g.arch_f64("rope.scaling.factor"),
        g.arch_i64("rope.scaling.original_context_length"),
        g.arch_f64("attention.layer_norm_rms_epsilon")
    );
    let ntok = g
        .meta("tokenizer.ggml.tokens")
        .and_then(GVal::as_arr)
        .map(<[GVal]>::len)
        .unwrap_or(0);
    println!(
        "  tokenizer {:?}/{:?} | vocab {ntok} | BOS {:?} EOS {:?} PAD {:?} | add_bos {:?}",
        g.meta_str("tokenizer.ggml.model"),
        g.meta_str("tokenizer.ggml.pre"),
        g.meta_i64("tokenizer.ggml.bos_token_id"),
        g.meta_i64("tokenizer.ggml.eos_token_id"),
        g.meta_i64("tokenizer.ggml.padding_token_id"),
        g.meta("tokenizer.ggml.add_bos_token")
            .and_then(GVal::as_i64)
    );
    if let Some(toks) = g.meta("tokenizer.ggml.tokens").and_then(GVal::as_arr) {
        let sample: Vec<String> = [0usize, 1, 2, 100, 151643, 151645]
            .iter()
            .filter_map(|&i| toks.get(i).map(|t| format!("{i}:{}", t.brief(0))))
            .collect();
        println!("  vocab sample {}", sample.join("  "));
    }
    println!(
        "  general.file_type {:?} (mainline GGML_TYPE_COUNT = 42 — a fork-only id)",
        g.meta_i64("general.file_type")
    );

    // ── tensor directory ────────────────────────────────────────────────────────────────────────
    let mut by_type: Table<u32, i64> = Table::new();
    let mut bytes_by_type: Table<u32, i64> = Table::new();
    let mut elems_by_type: Table<u32, i64> = Table::new();
    let mut unsized_n = 0usize;
    for t in &g.tensors {
        by_type.add(t.ggml_type, 1);
        match t.n_bytes() {
            Some(b) => {
                bytes_by_type.add(t.ggml_type, b as i64);
                elems_by_type.add(t.ggml_type, t.n_elements() as i64);
            }
            None => unsized_n += 1,
        }
    }
    let mut types: Vec<u32> = by_type.iter().map(|(k, _)| *k).collect();
    types.sort_unstable();
    println!("\n── tensor directory ({} tensors) ──", g.tensors.len());
    for ty in &types {
        let (n, b, e) = (
            by_type.count(ty),
            bytes_by_type.count(ty),
            elems_by_type.count(ty),
        );
        println!(
            "  type {ty:>4} {:<6} : {n:>4} tensors | {e:>13} elements | {b:>12} B | {:.6} B/elem = {:.4} bits/weight",
            ggml_type_name(*ty),
            b as f64 / e.max(1) as f64,
            8.0 * b as f64 / e.max(1) as f64
        );
    }
    if unsized_n > 0 {
        println!("  {unsized_n} tensor(s) of a type this reader cannot size");
    }

    println!("\n  sample:");
    let names = [
        "token_embd.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_k_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.27.ffn_down.weight",
        "output_norm.weight",
    ];
    for n in &names {
        match g.tensor(n) {
            Some(t) => println!(
                "    {:<26} type {:>4} {:<6} dims {:?} = {:>10} elem | off {:>10} (file {:>10}) | {:>10} B",
                t.name,
                t.ggml_type,
                ggml_type_name(t.ggml_type),
                t.dims,
                t.n_elements(),
                t.offset,
                g.data0 + t.offset,
                t.n_bytes().map(|b| b.to_string()).unwrap_or_else(|| "?".into())
            ),
            None => println!("    {n:<26} ABSENT"),
        }
    }
    println!(
        "    {:<26} {}",
        "output.weight",
        if g.tensor("output.weight").is_some() {
            "PRESENT — an untied lm head"
        } else {
            "ABSENT — tied embeddings: the lm head must reuse token_embd"
        }
    );

    // ── byte arithmetic ─────────────────────────────────────────────────────────────────────────
    println!("\n── byte arithmetic ──");
    let mut mismatch = 0usize;
    let mut gaps: Vec<(String, i64)> = Vec::new();
    let mut end_prev = 0u64;
    for t in &g.tensors {
        let Some(b) = t.n_bytes() else { continue };
        if t.offset != end_prev.div_ceil(g.alignment) * g.alignment {
            gaps.push((t.name.clone(), t.offset as i64 - end_prev as i64));
        }
        end_prev = t.offset + b;
        if t.ggml_type == GGML_TYPE_PQ2_0 {
            // the identity under test: bytes == ceil(n/128) * 34
            let want = t.n_elements().div_ceil(PQ2_0_QK as u64) * PQ2_0_BLOCK_BYTES as u64;
            if want != b {
                mismatch += 1;
            }
        }
    }
    let last = g
        .tensors
        .iter()
        .filter_map(|t| t.n_bytes().map(|b| t.offset + b))
        .max()
        .unwrap_or(0);
    println!(
        "  bytes == ceil(n/128)*34 holds for {} / {} PQ2_0 tensors ({mismatch} mismatch)",
        by_type.count(&GGML_TYPE_PQ2_0) - mismatch as i64,
        by_type.count(&GGML_TYPE_PQ2_0)
    );
    println!(
        "  offsets contiguous (mod alignment {}) for {} / {} tensors — {} gap(s)",
        g.alignment,
        g.tensors.len() - gaps.len(),
        g.tensors.len(),
        gaps.len()
    );
    for (n, d) in gaps.iter().take(4) {
        println!("    gap at {n}: {d:+} B");
    }
    println!(
        "  data0 {} + last tensor end {} = {} vs file {} (Δ {:+})",
        g.data0,
        last,
        g.data0 + last,
        g.file_len,
        g.file_len as i64 - (g.data0 + last) as i64
    );
    let pq_b = bytes_by_type.count(&GGML_TYPE_PQ2_0);
    let pq_e = elems_by_type.count(&GGML_TYPE_PQ2_0);
    println!(
        "  PQ2_0 total: {pq_e} weights in {pq_b} B = {:.6} B/weight = {:.6} bits/weight (34*8/128 = {:.6})",
        pq_b as f64 / pq_e as f64,
        8.0 * pq_b as f64 / pq_e as f64,
        PQ2_0_BLOCK_BYTES as f64 * 8.0 / PQ2_0_QK as f64
    );
    let all_e: i64 = types.iter().map(|t| elems_by_type.count(t)).sum();
    let all_b: i64 = types.iter().map(|t| bytes_by_type.count(t)).sum();
    println!(
        "  whole model: {all_e} params in {all_b} B = {:.4} bits/param (incl. the {} F32 norms)",
        8.0 * all_b as f64 / all_e as f64,
        by_type.count(&GGML_TYPE_F32)
    );

    // ── dequantize ──────────────────────────────────────────────────────────────────────────────
    println!("\n── dequant {probe} ──");
    let Some(t) = g.tensor(&probe) else {
        println!("  ABSENT — nothing to dequantize");
        return;
    };
    let raw = match g.tensor_bytes(t) {
        Ok(r) => r,
        Err(e) => {
            println!("  READ FAILED — {e}");
            std::process::exit(1);
        }
    };
    let n = t.n_elements() as usize;
    println!(
        "  dims {:?} = {n} elements | data at file offset {} | {} B on disk | {:.6} B/elem",
        t.dims,
        g.data0 + t.offset,
        raw.len(),
        raw.len() as f64 / n as f64
    );

    if t.ggml_type != GGML_TYPE_PQ2_0 {
        println!(
            "  type is {} — the PQ2_0 checks below do not apply",
            ggml_type_name(t.ggml_type)
        );
        return;
    }

    let nb = n.div_ceil(PQ2_0_QK);
    let mut hist = [0u64; 4];
    let mut codes = [0u8; PQ2_0_QK];
    let (mut smin, mut smax, mut ssum) = (f32::INFINITY, f32::NEG_INFINITY, 0f64);
    let mut scales_head: Vec<f32> = Vec::new();
    for b in 0..nb {
        let d = pq2_0_scale(&raw, b);
        if b < 6 {
            scales_head.push(d);
        }
        smin = smin.min(d);
        smax = smax.max(d);
        ssum += f64::from(d);
        pq2_0_codes(&raw, b, &mut codes);
        for &q in &codes {
            hist[q as usize] += 1;
        }
    }
    let total: u64 = hist.iter().sum();
    let distinct: Vec<usize> = (0..4).filter(|&q| hist[q] > 0).collect();
    println!("  {nb} blocks x {PQ2_0_QK} = {total} codes");
    println!(
        "  code histogram: 0 → {} ({:.4}%)   1 → {} ({:.4}%)   2 → {} ({:.4}%)   3 → {} ({:.4}%)",
        hist[0],
        100.0 * hist[0] as f64 / total as f64,
        hist[1],
        100.0 * hist[1] as f64 / total as f64,
        hist[2],
        100.0 * hist[2] as f64 / total as f64,
        hist[3],
        100.0 * hist[3] as f64 / total as f64
    );
    println!(
        "  distinct codes present = {distinct:?}   (code 3 {})",
        if hist[3] == 0 {
            "ABSENT — the alphabet is ternary"
        } else {
            "PRESENT — NOT a clean ternary alphabet"
        }
    );
    println!(
        "  w = (q-1)*d ⇒ zeros (q=1) = {:.6}   negatives (q=0) = {:.6}   positives (q=2) = {:.6}",
        hist[1] as f64 / total as f64,
        hist[0] as f64 / total as f64,
        hist[2] as f64 / total as f64
    );
    println!(
        "  fp16 scales: first 6 = {:?} | min {smin:.6} max {smax:.6} mean {:.6}",
        scales_head
            .iter()
            .map(|s| format!("{s:.5}"))
            .collect::<Vec<_>>(),
        ssum / nb as f64
    );

    // Statistics streamed straight from the codes and scales, block by block: no dequantized copy
    // exists in this build (the dequantizer is test-only, Orca item 557).
    let (mut wmin, mut wmax, mut nz, mut absum) = (f32::INFINITY, f32::NEG_INFINITY, 0u64, 0f64);
    let mut first16: Vec<String> = Vec::new();
    let row0 = t.dims.first().map(|&d0| d0 as usize).unwrap_or(0);
    let mut row0_nz = 0usize;
    let mut codes = [0u8; PQ2_0_QK];
    for b in 0..n.div_ceil(PQ2_0_QK) {
        let d = pq2_0_scale(&raw, b);
        pq2_0_codes(&raw, b, &mut codes);
        for (j, &q) in codes.iter().enumerate() {
            let idx = b * PQ2_0_QK + j;
            if idx >= n {
                break;
            }
            let x = (i32::from(q) - 1) as f32 * d;
            wmin = wmin.min(x);
            wmax = wmax.max(x);
            if x != 0.0 {
                nz += 1;
                absum += f64::from(x.abs());
                if idx < row0 {
                    row0_nz += 1;
                }
            }
            if idx < 16 {
                first16.push(format!("{x:+.5}"));
            }
        }
    }
    println!(
        "  dequantized (streamed from codes): min {wmin:.6} max {wmax:.6} | nonzero {nz} ({:.4}%) | mean |w| over nonzero {:.6}",
        100.0 * nz as f64 / n as f64,
        absum / nz.max(1) as f64
    );
    println!("  first 16 weights: {first16:?}");
    if row0 > 0 {
        println!(
            "  row 0 ({row0} elems): {row0_nz} nonzero ({:.2}%)",
            100.0 * row0_nz as f64 / row0 as f64
        );
    }

    println!(
        "\n  SCOPE: this gates the READER — header, KV, directory, block arithmetic, dequant alphabet.\n  \
         It does NOT show the model runs: the code permutation inside a block is a bijection these\n  \
         statistics cannot see. That one was settled separately, by a vote against the reference\n  \
         runtime's own dequantization (see `pq2_0_codes`)."
    );
}

/// **The tokenizer for a model PATH, whichever of the two shapes that path is.**
///
/// A HuggingFace directory keeps its tokenizer in a sibling `tokenizer.json`; a `.gguf` is
/// self-contained and carries the same thing in metadata. Every caller used to spell the first case
/// inline as `crate::serve::gguf::tokenizer_for(dir)` — ten copies of one
/// assumption — so serving a `.gguf` panicked reading `<model>.gguf/tokenizer.json`, a path that
/// cannot exist. One function, so the next reader that learns a shape teaches all of them.
pub fn tokenizer_for(path: &str) -> crate::serve::Tokenizer {
    use crate::serve::Tokenizer;
    if !path.ends_with(".gguf") {
        return Tokenizer::from_file(&format!("{path}/tokenizer.json"));
    }
    let g = Gguf::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let arr = |k: &str| g.meta(k).and_then(GVal::as_arr);
    let strs = |k: &str| -> Vec<String> {
        arr(k)
            .map(|a| {
                a.iter()
                    .map(|v| v.as_str().unwrap_or_default().to_string())
                    .collect()
            })
            .unwrap_or_default()
    };
    let tokens = strs("tokenizer.ggml.tokens");
    assert!(
        !tokens.is_empty(),
        "{path}: no tokenizer.ggml.tokens — this GGUF carries no vocabulary, so nothing can be \
         tokenized against the model it holds"
    );
    let ttype: Vec<i32> = arr("tokenizer.ggml.token_type")
        .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect())
        .unwrap_or_default();
    Tokenizer::from_gguf_parts(
        g.meta_str("tokenizer.ggml.model").unwrap_or("gpt2"),
        g.meta_str("tokenizer.ggml.pre").unwrap_or(""),
        tokens,
        strs("tokenizer.ggml.merges"),
        &ttype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The PQ2_0 code order is `Q2_0`'s — weight `4m + l` takes bits `2l..2l+2` of byte `m` —
    /// pinned by measurement** against the reference runtime's own dequantization of the real 27B
    /// file (20,000 blocks of three tensors, one bijection at every position). The plane order this
    /// reader first took is TQ2_0's, a different block.
    #[test]
    fn pq2_0_codes_are_q2_0_ordered() {
        let mut raw = vec![0u8; PQ2_0_BLOCK_BYTES];
        raw[0..2].copy_from_slice(&crate::serve::model::f32_to_f16(1.0).to_le_bytes()); // 0x3C00
        raw[2] = 0b11_10_01_00; // weights 0..3 → codes 0, 1, 2, 3
        raw[2 + 31] = 0b01_00_11_10; // weights 124..127 → codes 2, 3, 0, 1
        let mut out = [0u8; PQ2_0_QK];
        pq2_0_codes(&raw, 0, &mut out);
        assert_eq!(&out[..4], &[0, 1, 2, 3]);
        assert_eq!(&out[124..128], &[2, 3, 0, 1]);
        assert_eq!(out[4..124].iter().filter(|&&c| c == 0).count(), 120);
        let w = dequant_pq2_0(&raw, PQ2_0_QK);
        let head: Vec<i32> = w[..4].iter().map(|v| *v as i32).collect();
        assert_eq!(head, vec![-1, 0, 1, 2]);
    }

    /// The block identity, on synthetic bytes: 34 B → 128 weights, `w = (q-1)*d`.
    #[test]
    fn pq2_0_block_is_ternary() {
        let d = 0.25f32;
        let mut raw = vec![0u8; PQ2_0_BLOCK_BYTES];
        raw[0..2].copy_from_slice(&crate::serve::model::f32_to_f16(d).to_le_bytes());
        // qs[0] = 0b11_10_01_00 → the four codes of byte 0 land on elements 0..3 in order
        raw[2] = 0b1110_0100;
        let w = dequant_pq2_0(&raw, PQ2_0_QK);
        assert_eq!(w.len(), PQ2_0_QK);
        assert_eq!(w[0], -d); // q = 0
        assert_eq!(w[1], 0.0); // q = 1
        assert_eq!(w[2], d); // q = 2
        assert_eq!(w[3], 2.0 * d); // q = 3 — never occurs in this checkpoint
        assert_eq!(w[4], -d); // qs[1] = 0 ⇒ q = 0
    }

    /// 34 bytes per 128 weights is exactly 2.125 bits/weight.
    #[test]
    fn pq2_0_bits_per_weight() {
        let t = GTensor {
            name: "t".into(),
            dims: vec![2048, 2048],
            ggml_type: GGML_TYPE_PQ2_0,
            offset: 0,
        };
        assert_eq!(t.n_elements(), 4_194_304);
        assert_eq!(t.n_bytes(), Some(1_114_112));
        assert_eq!(8.0 * 1_114_112.0 / 4_194_304.0, 2.125);
    }

    /// A non-GGUF byte string is rejected, not misread.
    #[test]
    fn rejects_non_gguf() {
        assert!(Gguf::parse("x", b"NOPE\x03\x00\x00\x00", 8).is_err());
    }

    // ── the advisory split rule (Orca item 710) ───────────────────────────────────────────────────

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// One extra KV the synthetic writer lays down: an integer or an array of integers.
    enum Kv<'a> {
        Int(&'a str, i64),
        Ints(&'a str, &'a [i64]),
    }

    fn put_kv(b: &mut Vec<u8>, kv: &Kv) {
        match kv {
            Kv::Int(k, v) => {
                put_str(b, k);
                b.extend(10u32.to_le_bytes()); // GGML type u64
                b.extend((*v as u64).to_le_bytes());
            }
            Kv::Ints(k, vs) => {
                put_str(b, k);
                b.extend(9u32.to_le_bytes()); // GGML type array
                b.extend(10u32.to_le_bytes()); // of u64
                b.extend((vs.len() as u64).to_le_bytes());
                for v in *vs {
                    b.extend((*v as u64).to_le_bytes());
                }
            }
        }
    }

    /// A tiny GGUF v3 writer: the three `split.*` KVs with `split.tensors.count` = `declared`
    /// (the WHOLE set's count, exactly as a publisher names it), the extra `kvs`, and every tensor
    /// a 1-D F32 vector `[0, 1, 2, …]`, data aligned to 32.
    fn write_gguf_with(
        path: &std::path::Path,
        no: u64,
        count: u64,
        declared: Option<u64>,
        tensors: &[(&str, u64)],
        kvs: &[Kv],
    ) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        let n_split_kvs = if declared.is_some() { 3 } else { 2 };
        b.extend(((n_split_kvs + kvs.len()) as u64).to_le_bytes());
        put_str(&mut b, "split.no");
        b.extend(10u32.to_le_bytes());
        b.extend(no.to_le_bytes());
        put_str(&mut b, "split.count");
        b.extend(10u32.to_le_bytes());
        b.extend(count.to_le_bytes());
        if let Some(d) = declared {
            put_str(&mut b, "split.tensors.count");
            b.extend(10u32.to_le_bytes());
            b.extend(d.to_le_bytes());
        }
        for kv in kvs {
            put_kv(&mut b, kv);
        }
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (_, n) in tensors {
            offs.push(off);
            off += n * 4;
        }
        for ((name, n), o) in tensors.iter().zip(&offs) {
            put_str(&mut b, name);
            b.extend(1u32.to_le_bytes());
            b.extend(n.to_le_bytes());
            b.extend(GGML_TYPE_F32.to_le_bytes());
            b.extend(o.to_le_bytes());
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for (_, n) in tensors {
            for i in 0..*n {
                b.extend((i as f32).to_le_bytes());
            }
        }
        std::fs::write(path, b).expect("write the synthetic GGUF");
    }

    /// [`write_gguf_with`] with no extra KVs and `split.tensors.count` exact for the file's own
    /// tensors (a whole model named as part one of two names nothing absent).
    fn write_gguf(path: &std::path::Path, no: u64, count: u64, tensors: &[(&str, u64)]) {
        write_gguf_with(path, no, count, Some(tensors.len() as u64), tensors, &[]);
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "peregrine-gguf-splits-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    /// **A WHOLE MODEL NAMED AS PART ONE OF TWO LOADS** (the GSQ-RCO IQ2_S shape): the file is
    /// named `-00001-of-00002`, its header says `split.count = 2`, part 2 is not on disk, and the
    /// tensor set is complete - the open succeeds, the missing part is RECORDED, the needed set
    /// passes, the tensors read back.
    #[test]
    fn a_split_named_file_with_a_complete_tensor_set_loads() {
        let dir = scratch("complete");
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        write_gguf(
            &p1,
            0,
            2,
            &[("a.weight", 4), ("b.weight", 8), ("c.bias", 2)],
        );
        let g = Gguf::open(&p1.to_string_lossy()).expect("the advisory split set opens");
        assert!(
            g.splits.is_empty(),
            "part 2 is not on disk, so nothing merged"
        );
        assert_eq!(
            g.missing_splits,
            vec![p2.to_string_lossy().into_owned()],
            "the missing part is recorded by path"
        );
        let needed: Vec<String> = ["a.weight", "b.weight", "c.bias"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        g.require_tensors(&needed)
            .expect("the complete set passes under a missing part");
        assert_eq!(
            g.dequant("b.weight").unwrap(),
            (0..8).map(|i| i as f32).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **THE SAME FILE, ONE NEEDED TENSOR ABSENT, REFUSES BY NAME**: the open still succeeds (the
    /// split KVs are advisory), the needed-tensor check refuses naming `c.bias` AND the missing
    /// path, and a lazy read of the absent tensor refuses with the same path. The nextn block is
    /// the caller's exception: a needed set without it passes.
    #[test]
    fn a_split_named_file_short_a_needed_tensor_refuses_by_name() {
        let dir = scratch("short");
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        write_gguf(&p1, 0, 2, &[("a.weight", 4), ("b.weight", 8)]);
        let g = Gguf::open(&p1.to_string_lossy()).expect("the open is advisory");
        assert_eq!(g.missing_splits.len(), 1);
        let p2s = p2.to_string_lossy();
        let needed: Vec<String> = ["a.weight", "b.weight", "c.bias"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let err = g
            .require_tensors(&needed)
            .expect_err("a needed tensor in no loaded part refuses");
        assert!(err.contains("c.bias"), "names the absent tensor: {err}");
        assert!(err.contains(p2s.as_ref()), "names the missing path: {err}");
        assert!(!err.contains("a.weight"), "lists only the absent: {err}");
        let lazy = g.dequant("c.bias").expect_err("a lazy read refuses too");
        assert!(
            lazy.contains("no tensor c.bias") && lazy.contains(p2s.as_ref()),
            "{lazy}"
        );
        // the loader's exception is the caller's: the set without the absent tensor passes
        let trunk: Vec<String> = ["a.weight", "b.weight"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        g.require_tensors(&trunk)
            .expect("a set that names nothing absent passes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **ADVISORY IS NOT SILENT ON A CORRUPT PART**: a sibling that IS on disk but is not a GGUF
    /// is a hard error naming it; a path the naming pattern cannot read (no split suffix) names no
    /// sibling and is not an error.
    #[test]
    fn a_present_but_corrupt_sibling_is_still_an_error() {
        let dir = scratch("corrupt");
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        write_gguf(&p1, 0, 2, &[("a.weight", 4)]);
        std::fs::write(&p2, b"NOPE").unwrap();
        let err = Gguf::open(&p1.to_string_lossy())
            .err()
            .expect("a corrupt sibling refuses");
        assert!(
            err.contains(p2.to_string_lossy().as_ref()),
            "names the part: {err}"
        );
        std::fs::remove_file(&p2).unwrap();
        let bare = dir.join("bare.gguf");
        write_gguf(&bare, 0, 2, &[("a.weight", 4)]);
        let g = Gguf::open(&bare.to_string_lossy()).expect("no suffix names no sibling");
        assert!(g.splits.is_empty() && g.missing_splits.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── the split pre-flight when a declared part is missing (Orca item 710, fix round 1) ───────

    /// A two-layer trunk shape as the pre-flight needs it: layer 0 recurrent, layer 1 an attention
    /// layer with the indexer and the PLE module (`ple.layers = [1]`), the shared expert declared,
    /// an untied head.
    fn shape_two_layer() -> crate::serve::model::Qwen4Shape {
        crate::serve::model::Qwen4Shape {
            layers: 2,
            ple_layers: vec![1],
            idx_heads: 4,
            tie_head: false,
            shared_declared: Some(true),
            recurrent: vec![true, false],
        }
    }

    /// Every tensor the two-layer shape's loader reads, optionally without the PLE module on layer
    /// 1 and without the PLE table (both then "in the missing part").
    fn trunk_two_layer(ple_module: bool, table: bool) -> Vec<(String, u64)> {
        let mut t: Vec<(String, u64)> = Vec::new();
        let mut push = |p: &str, s: &str| t.push((format!("{p}{s}"), 4u64));
        for l in 0..2 {
            let p = format!("blk.{l}.");
            for nm in ["hc_attn", "hc_ffn"] {
                for s in ["norm.weight", "up.weight", "down_inject.weight"] {
                    push(&p, &format!("{nm}_{s}"));
                }
            }
            if l == 0 {
                for s in [
                    "attn_qkv_gate.weight",
                    "ssm_beta_alpha.weight",
                    "ssm_out.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_norm.weight",
                ] {
                    push(&p, s);
                }
            } else {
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
                    push(&p, s);
                }
                if ple_module {
                    for s in [
                        "ple_key.weight",
                        "ple_value.weight",
                        "ple_norm_key.weight",
                        "ple_norm_query.weight",
                        "ple_norm_conv.weight",
                        "ple_conv1d.weight",
                    ] {
                        push(&p, s);
                    }
                }
            }
            for s in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                push(&p, s);
            }
        }
        for s in [
            "output_hc_norm.weight",
            "output_hc_up.weight",
            "output_hc_down.weight",
            "token_embd.weight",
            "output.weight",
        ] {
            push("", s);
        }
        if table {
            push("", "per_layer_token_embd.weight");
        }
        t
    }

    fn declared_kvs() -> Vec<Kv<'static>> {
        vec![
            Kv::Ints("qwen4exp.ple.layers", &[1]),
            Kv::Int("qwen4exp.attention.indexer.head_count", 4),
            Kv::Int("qwen4exp.expert_shared_feed_forward_length", 512),
        ]
    }

    fn two_part(
        dir: &std::path::Path,
        tag: &str,
        part1: &[(String, u64)],
        declared: u64,
        with_count: bool,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let p1 = dir.join(format!("{tag}-00001-of-00002.gguf"));
        let p2 = dir.join(format!("{tag}-00002-of-00002.gguf"));
        let refs: Vec<(&str, u64)> = part1.iter().map(|(n, k)| (n.as_str(), *k)).collect();
        let kvs = declared_kvs();
        write_gguf_with(&p1, 0, 2, with_count.then_some(declared), &refs, &kvs);
        (p1, p2)
    }

    /// **PART TWO HOLDS A PRESENCE-GATED MARKER (THE PLE TABLE): REFUSES BY NAME.** The header
    /// declares `ple.layers = [1]`; the module is in part 1 and the table "in part 2"; part 2 is
    /// not on disk. Before fix round 1 the pre-flight required the table only when a module marker
    /// was present AND the table's own marker... the marker-gated hole; now the header's
    /// declaration requires the table and its absence refuses, naming it and the missing path.
    #[test]
    fn a_missing_part_holding_the_ple_table_refuses_by_name() {
        let dir = scratch("ple-table");
        let part1 = trunk_two_layer(true, false);
        let (p1, p2) = two_part(&dir, "m", &part1, part1.len() as u64 + 1, true);
        let g = Gguf::open(&p1.to_string_lossy()).expect("the open is advisory");
        assert_eq!(g.missing_splits.len(), 1);
        let err = crate::serve::model::qwen4exp_split_preflight(&g, &shape_two_layer())
            .expect_err("the absent PLE table refuses");
        assert!(err.contains("per_layer_token_embd.weight"), "{err}");
        assert!(
            err.contains(p2.to_string_lossy().as_ref()),
            "names the missing path: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **A PRESENCE-GATED FAMILY'S MARKER IN THE MISSING PART REFUSES BY NAME** - the hole the
    /// round-2 review named: the PLE module's `ple_key` is in part 2, so the loaded parts read
    /// "no PLE module here" and the loader would have served the layer without PLE. Now the
    /// header's `ple.layers = [1]` requires the module on layer 1 and the refusal names its tensors.
    #[test]
    fn a_presence_gated_marker_in_the_missing_part_refuses_by_name() {
        let dir = scratch("ple-marker");
        let part1 = trunk_two_layer(false, false);
        let (p1, p2) = two_part(&dir, "m", &part1, part1.len() as u64 + 7, true);
        let g = Gguf::open(&p1.to_string_lossy()).expect("the open is advisory");
        let err = crate::serve::model::qwen4exp_split_preflight(&g, &shape_two_layer())
            .expect_err("the absent PLE module refuses");
        for needle in [
            "blk.1.ple_key.weight",
            "blk.1.ple_conv1d.weight",
            "per_layer_token_embd.weight",
        ] {
            assert!(err.contains(needle), "names {needle}: {err}");
        }
        assert!(
            err.contains(p2.to_string_lossy().as_ref()),
            "names the missing path: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **ONLY NEXTN TENSORS ABSENT LOADS** (the skip list): part 1 is complete and part 2 holds
    /// one tensor of the nextn/MTP block the loader never reads; the deficit of one is admitted
    /// under the skip list, and the pre-flight passes.
    #[test]
    fn a_missing_part_holding_only_nextn_tensors_loads() {
        let dir = scratch("nextn-only");
        let part1 = trunk_two_layer(true, true);
        let (p1, _p2) = two_part(&dir, "m", &part1, part1.len() as u64 + 1, true);
        let g = Gguf::open(&p1.to_string_lossy()).expect("the open is advisory");
        let account = g.split_account().expect("the header names the count");
        assert_eq!(account.absent, 1, "one tensor in no loaded part");
        assert!(split_skip_listed("blk.2.nextn.hnorm.weight"));
        crate::serve::model::qwen4exp_split_preflight(&g, &shape_two_layer())
            .expect("a deficit that is only the nextn block's is admitted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **THE SKIP LIST IS THE NEXTN/MTP BLOCK, BY NAME**: the GSQ-RCO shard's six nextn tensors
    /// and the toy fixture's three are on it; no trunk, head or PLE tensor is.
    #[test]
    fn the_skip_list_names_the_nextn_block_and_nothing_else() {
        for name in [
            "blk.40.nextn.eh_proj.weight",
            "blk.40.nextn.enorm.weight",
            "blk.40.nextn.hc_head_down.weight",
            "blk.40.nextn.hc_head_norm.weight",
            "blk.40.nextn.hc_head_up.weight",
            "blk.40.nextn.hnorm.weight",
            "blk.4.nextn.eh_proj.weight",
            "blk.4.nextn.enorm.weight",
            "blk.4.nextn.hnorm.weight",
        ] {
            assert!(split_skip_listed(name), "{name} is on the skip list");
        }
        for name in [
            "blk.40.attn_qkv_gate.weight",
            "blk.39.nextn_like.weight",
            "per_layer_token_embd.weight",
            "output.weight",
            "blk.1.ple_key.weight",
            "token_embd.weight",
        ] {
            assert!(!split_skip_listed(name), "{name} is not on the skip list");
        }
        assert_eq!(SPLIT_SKIP_LIST_INFIX, ".nextn.");
    }

    /// **A MISSING PART AND NO TENSOR COUNT IN THE HEADER REFUSES** - the absent tensors cannot
    /// be accounted for.
    #[test]
    fn a_missing_part_with_no_split_tensor_count_refuses() {
        let dir = scratch("no-count");
        let part1 = trunk_two_layer(true, true);
        let (p1, _p2) = two_part(&dir, "m", &part1, 0, false);
        let g = Gguf::open(&p1.to_string_lossy()).expect("the open is advisory");
        let err = g.split_account().expect_err("no count, a missing part");
        assert!(err.contains("split.tensors.count"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **A TENSOR IN TWO PARTS IS A CORRUPT SET, REFUSED BY NAME** (the round-2 review's N3):
    /// `owner` would have served the first silently.
    #[test]
    fn a_tensor_in_two_parts_refuses_by_name() {
        let dir = scratch("duplicate");
        let p1 = dir.join("d-00001-of-00002.gguf");
        let p2 = dir.join("d-00002-of-00002.gguf");
        write_gguf(&p1, 0, 2, &[("a.weight", 4), ("b.weight", 8)]);
        write_gguf(&p2, 1, 2, &[("b.weight", 8), ("c.bias", 2)]);
        let err = Gguf::open(&p1.to_string_lossy())
            .err()
            .expect("a duplicate refuses");
        assert!(
            err.contains("b.weight") && err.contains("is in both"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

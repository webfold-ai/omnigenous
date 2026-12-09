//! **ONE-PASS MULTI-FOLD SERVING PROFILE** — capture, mix/unfold, saliency tiering,
//! ridge layer-ahead heads, per-request prefill-to-decode re-plan, and GGUF sidecar (`.wfprof`),
//! for Qwen4-35B-A3B (arch `qwen4exp`; never a Qwen3.x checkpoint — the box script refuses those).
//!
//! One teacher-forced prefill pass emits per-corpus fold shards keyed by
//! `(weights_sha256, quant_tag, corpus_id)`. The **Abelian folds** live in a group over `ℤ` (exact
//! integer accumulators or fixed-point scaled integers), so `mix` (`Σ w_i · shard_i`) is
//! order-free and `unfold` (`combined − sub`) is bit-for-bit invertible without re-running
//! inference; `verify_abelian_equal` is that identity over every one of them:
//!
//! 1. **`T1`** — exact per-(layer, expert) selection counts (`i64`);
//! 2. **`REAP saliency`** — the exact `i128` accumulator `σ_e = Σ_t round_shift_32(ŵ_{e,t} ·
//!    isqrt(Σ_i ŷ_{e,t,i}²))`, gate sum `Σ ŵ` and count `n_e` ([`ReapAcc`]; the law below);
//! 3. **`act2`** — diagonal activation second moments (`Σ x²`, `n`), per-layer full `[hidden]` and
//!    per-(layer, expert) 64-channel block-grouped `[act_blocks]` (`Q24` in `i128`), feeding
//!    `apeiron::learn::code::lloyd::lloyd_fit` + `choose_expert_format` (`apeiron::engine::choose_format`);
//! 4. **`Gram shards`** — per-layer-pair `(l → l+1)` sufficient statistics (`n`, `Σx`, `Σy`,
//!    `XᵀX` upper triangle, `XᵀY`) over router logits of width `E` (`Q16` in `i128`), feeding the
//!    closed-form ridge solver for `SERVEFOLD_ROUTE_HEADS`;
//! 5. **`CountLM`** — per-layer exact additive routing-stream n-gram counts (`crate::countlm::CountLM`);
//! 6. **`Census edges`** — exact additive inter-layer `(e_l, e_{l+1})` and intra-layer
//!    `(min(e1,e2), max(e1,e2))` transition/co-activation counts in `apeiron::map::hashtrinity::Table`;
//! 9. **`QSA indexer`** — exact additive KV-indexer accounting per attention layer: pools visible and
//!    selected, top-k churn between consecutive steps, and block-64 / block-256 skip counts
//!    ([`QsaFold`]).
//!
//! Two **audit folds** are join-semilattices, stated as such rather than folded into the group:
//!
//!
//! 7. **`vmax`** — per-layer maxima `max |x|` of the MoE input, of the router logits and of the
//!    expert outputs on the Q32.32 grid ([`VmaxFold`]). `merge` is the pointwise max (exact and
//!    order-free); `unfold` leaves a valid UPPER BOUND of the remaining corpora's maxima, which is
//!    what a calibration absmax may legitimately be, and `vmax_dominates` states it;
//! 8. **`gate renormalisation`** — per layer, the max over routing events of
//!    `|Σ_j w_j − routed_scale|` in f64 ulps of `routed_scale` (a max), and the additive counts of
//!    events and of violations of the `k`-ulp bound ([`GateAudit`]).
//!
//! # The REAP law (exact, on the Q32.32 grid)
//!
//! For one routed observation — gate weight `w` (f64, from `route_topk`) and expert output
//! `y ∈ ℝ^d` (f64, the SwiGLU result) — [`ReapObservation::new`] encodes `ŵ = q32_word(w)` and
//! `ŷ_i = q32_word(y_i)`, the Q32.32 grid with round-to-nearest, ties up (`floor(x·2³² + ½)`), which
//! is apeiron's `round_shift_32` convention read on a real value; forms the exact integer energy
//! `Σ_i ŷ_i²` (Q64.64, `i128`); takes `isqrt` of it (floored, the root policy of
//! `apeiron::numeric::fixed_rsqrt`), which is `‖y‖₂` on the Q32.32 grid; and scores the
//! observation as ONE `i128` product and ONE `round_shift_32` (`(v + 2³¹) >> 32`, ties up) — the
//! same one-checked-product law as apeiron's value-path `mul_q32`. Every step after the two grid
//! encodings is integer arithmetic, so the shard sums are exactly associative and commutative,
//! and a fixed-point router (one that carries `fixed_exp`-softmaxed Q32.32 gate words) hands its
//! `ŵ` to the same accumulator unchanged. `apeiron` keeps `round_shift_32` and `isqrt`
//! crate-private, so the two kernels here are LOCAL COPIES, stated as such, each tested against
//! its published reference behaviour.

use super::deltanet::q32_word;
use super::moe::{choose_expert_format, RouteHeads, RouteHeadsPair};
use super::tensors::{f16_to_f32, f32_to_f16};
use super::tiers::{expert_plan_bytes, plan_expert_tiers};
use crate::countlm::CountLM;
use apeiron::crypto::sha256::sha256;
use apeiron::learn::code::lloyd::{lloyd_fit, sse};
use apeiron::map::hashtrinity::Table;
use modelfold::simt::Carrier;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Read as _;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;

/// Binary magic + version for `.wfshard`.
pub const WFSHARD_MAGIC: &[u8; 8] = b"WFSHRD01";
/// Current `.wfshard` binary format version (2: the exact REAP law, the routing/KV shape
/// header, folds 7–9).
pub const WFSHARD_VERSION: u32 = 2;

/// Binary magic + version for `.wfprof`.
pub const WFPROF_MAGIC: &[u8; 8] = b"WFPROF01";
/// Current `.wfprof` binary format version.
pub const WFPROF_VERSION: u32 = 1;

/// Default fixed-point bit shifts for exact integer accumulation across shards.
pub const DEFAULT_REAP_Q_SHIFT: u32 = 32;
pub const DEFAULT_ACT_Q_SHIFT: u32 = 24;
pub const DEFAULT_GRAM_Q_SHIFT: u32 = 16;
pub const DEFAULT_ACT_BLOCK_WIDTH: usize = 64;
pub const DEFAULT_COUNTLM_ORDER: usize = 4;

pub const FORMAT_CARRIER_NAMES: [&str; 5] = ["f16", "q8", "q4", "q2", "pruned"];

/// The KV block sizes the QSA fold accounts skip rates for.
pub const QSA_BLOCK_SIZES: [u32; 2] = [64, 256];

// ── EXACT FIXED-POINT KERNELS (LOCAL COPIES OF APEIRON'S CRATE-PRIVATE HELPERS) ─────────────────

/// Round-to-nearest `v / 2^32` for a signed `i128`, ties upward: apeiron's
/// `engine::num::value::round_shift_32`, `(v + (1 << 31)) >> 32`. A LOCAL COPY, byte-for-byte the
/// same expression — apeiron keeps it `pub(crate)`.
#[inline]
#[must_use]
pub const fn round_shift_32(v: i128) -> i128 {
    (v + (1_i128 << 31)) >> 32
}

/// Floor of the integer square root of a non-negative `i128`: Warren (*Hacker's Delight*, 2nd
/// ed., §11-1), the bit-by-bit restoring loop — the same algorithm as apeiron's
/// `numeric::fixed_rsqrt::isqrt`, which is `pub(crate)` there; a LOCAL COPY. `isqrt(negative)` is
/// `0`. O(64) iterations, exact.
#[must_use]
pub fn isqrt_i128(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut rem = n;
    let mut res: i128 = 0;
    let mut bit: i128 = 1_i128 << 126;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        let step = res + bit;
        if rem >= step {
            rem -= step;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// One routed `(expert, gate, output)` observation on the exact Q32.32 grid — what [`ReapAcc`]
/// folds and what every downstream rate (re-plan, held-out pruning) sums as integers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReapObservation {
    pub expert: usize,
    /// `ŵ = q32_word(w)`: the router gate weight on the Q32.32 grid (`1.0 = 2^32`).
    pub gate_q32: i64,
    /// The router's f64 gate weight exactly as `route_topk` produced it — what the gate
    /// renormalisation audit sums (a Q32.32 word is `2^20` f64 ulps coarse).
    pub gate_f64_bits: u64,
    /// `isqrt(Σ_i ŷ_i²)`: the expert output's L2 norm, floored, on the Q32.32 grid.
    pub norm_q32: i128,
    /// `Σ_i ŷ_i²` exactly (Q64.64): the output energy.
    pub y2_q64: i128,
    /// `max_i |ŷ_i|` on the Q32.32 grid (the `vmax` audit of the expert output).
    pub max_abs_y_q32: i64,
}

impl ReapObservation {
    /// Encode one observation: two grid encodings (`ŵ`, each `ŷ_i`), one exact energy sum, one
    /// integer root. `y` empty (a device pool that never produced the output on the host) gives
    /// `norm = 0`, `y2 = 0`: the gate and the count still fold, the saliency does not, and the
    /// capture CLI refuses to run with that pool on so no such row is ever recorded.
    pub fn new(expert: usize, gate: f64, y: &[f64]) -> Self {
        let mut o = Self::from_fixed_gate(expert, q32_word(gate), y);
        o.gate_f64_bits = gate.to_bits();
        o
    }

    /// An observation whose gate is ALREADY a Q32.32 word — what a fixed-point router hands
    /// over: apeiron's exact `engine::ops::moe::gate_weights` (`fixed_exp` softmax over the
    /// selected logits, the checked `i128` total, one round-to-nearest division per weight).
    /// The accumulator folds it unchanged; the f64 audit weight is the word read back on the
    /// grid. `y` is encoded exactly as in [`Self::new`].
    pub fn from_fixed_gate(expert: usize, gate_q32: i64, y: &[f64]) -> Self {
        let mut y2: i128 = 0;
        let mut max_abs: i64 = 0;
        for &v in y {
            let q = q32_word(v);
            let a = q.abs();
            y2 += i128::from(a) * i128::from(a);
            max_abs = max_abs.max(a);
        }
        let gate_f64 = (gate_q32 as f64) / 4294967296.0;
        Self {
            expert,
            gate_q32,
            gate_f64_bits: gate_f64.to_bits(),
            norm_q32: isqrt_i128(y2),
            y2_q64: y2,
            max_abs_y_q32: max_abs,
        }
    }

    /// An observation with every input already on the Q32.32 grid: the gate word and each `ŷ_i`.
    /// No encoding step at all — the pure integer law, for a fixed-point value path.
    pub fn from_fixed(expert: usize, gate_q32: i64, y_q32: &[i64]) -> Self {
        let mut y2: i128 = 0;
        let mut max_abs: i64 = 0;
        for &q in y_q32 {
            let a = q.abs();
            y2 += i128::from(a) * i128::from(a);
            max_abs = max_abs.max(a);
        }
        let gate_f64 = (gate_q32 as f64) / 4294967296.0;
        Self {
            expert,
            gate_q32,
            gate_f64_bits: gate_f64.to_bits(),
            norm_q32: isqrt_i128(y2),
            y2_q64: y2,
            max_abs_y_q32: max_abs,
        }
    }

    /// The router's f64 gate weight.
    #[inline]
    #[must_use]
    pub fn gate_f64_exact(&self) -> f64 {
        f64::from_bits(self.gate_f64_bits)
    }

    /// The observation's saliency `round_shift_32(ŵ · ‖y‖)`: one `i128` product, one rounding.
    #[inline]
    #[must_use]
    pub fn saliency_q32(&self) -> i128 {
        round_shift_32(i128::from(self.gate_q32) * self.norm_q32)
    }

    pub fn gate_f64(&self) -> f64 {
        (self.gate_q32 as f64) / 4294967296.0
    }

    pub fn norm_f64(&self) -> f64 {
        self.norm_q32 as f64 / 4294967296.0
    }

    pub fn saliency_f64(&self) -> f64 {
        self.saliency_q32() as f64 / 4294967296.0
    }
}

// ── STREAMING FIPS 180-4 SHA-256 (FOR 21+ GB GGUF FILES WITHOUT FULL-FILE RAM LOAD) ─────────────

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

#[inline]
fn sha256_compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, word) in w[..16].iter_mut().enumerate() {
        let o = i * 4;
        *word = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Streaming FIPS 180-4 SHA-256 hasher so multi-GB GGUF files are fingerprinted in constant RAM.
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                sha256_compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            sha256_compress_block(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let blk = self.buf;
            sha256_compress_block(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Stream-hash a checkpoint file in 4 MiB chunks.
pub fn compute_file_sha256(path: &str) -> Result<[u8; 32], String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {path}: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn hex_decode_32(hex: &str) -> Result<[u8; 32], String> {
    let h = hex.trim();
    if h.len() != 64 {
        return Err(format!("expected 64 hex chars, got {}", h.len()));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&h[2 * i..2 * i + 2], 16)
            .map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
    }
    Ok(out)
}

/// Extract a canonical quantization tag from a GGUF path / metadata.
pub fn detect_quant_tag(path: &str) -> String {
    let base = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    for tag in [
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q4_K_S",
        "UD-Q5_K_M",
        "UD-Q6_K",
        "UD-Q8_0",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q6_K",
        "Q8_0",
        "Q2_K",
        "F16",
        "BF16",
    ] {
        if base.contains(tag) {
            return tag.to_string();
        }
    }
    if let Ok(g) = crate::serve::gguf::Gguf::open(path) {
        if let Some(ft) = g.meta_i64("general.file_type") {
            return format!("gguf-ft-{ft}");
        }
    }
    "unknown".to_string()
}

// ── CHECKED BINARY SERIALIZATION HELPERS ────────────────────────────────────────────────────────

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i128(&mut self, v: i128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        self.u32(b.len() as u32);
        self.bytes(b);
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(format!(
                "truncated binary at offset {}: need {n} bytes, have {}",
                self.pos,
                self.remaining()
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i128(&mut self) -> Result<i128, String> {
        Ok(i128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn array32(&mut self) -> Result<[u8; 32], String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map(ToString::to_string)
            .map_err(|e| format!("invalid utf8 string: {e}"))
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ── THE SIX ADDITIVE FOLD TYPES ─────────────────────────────────────────────────────────────────

/// Exact fixed-point REAP saliency accumulator for one `(layer, expert)` pair — every field an
/// integer, so shards of it add in any order and subtract exactly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReapAcc {
    /// `Σ_t round_shift_32(ŵ_t · isqrt(Σ_i ŷ_{t,i}²))` — the saliency `σ_e` (Q32.32).
    pub saliency_q32: i128,
    /// `Σ_t ŵ_t` — the gate mass routed to the expert (Q32.32).
    pub gate_q32: i128,
    /// `n_e`: routed activations folded for this expert.
    pub count: i64,
    /// `Σ_t isqrt(Σ_i ŷ_{t,i}²)` — the unweighted output norms (Q32.32).
    pub norm_q32: i128,
    /// `Σ_t Σ_i ŷ_{t,i}²` — the output energy (Q64.64).
    pub y2_q64: i128,
}

impl ReapAcc {
    /// Fold one observation: five integer additions (the saliency through one product and one
    /// [`round_shift_32`]).
    pub fn observe(&mut self, o: &ReapObservation) {
        self.saliency_q32 += o.saliency_q32();
        self.gate_q32 += i128::from(o.gate_q32);
        self.norm_q32 += o.norm_q32;
        self.y2_q64 += o.y2_q64;
        self.count += 1;
    }

    pub fn total_saliency(&self, q_shift: u32) -> f64 {
        let inv_q = 1.0 / ((1u64 << q_shift) as f64);
        (self.saliency_q32 as f64) * inv_q
    }

    pub fn mean_saliency(&self, q_shift: u32) -> f64 {
        if self.count <= 0 {
            0.0
        } else {
            self.total_saliency(q_shift) / (self.count as f64)
        }
    }

    pub fn mean_gate(&self, q_shift: u32) -> f64 {
        if self.count <= 0 {
            0.0
        } else {
            let inv_q = 1.0 / ((1u64 << q_shift) as f64);
            ((self.gate_q32 as f64) * inv_q) / (self.count as f64)
        }
    }
}

/// Diagonal activation second moments (full channel per layer + 64-channel block per expert).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActSecondMoments {
    /// `[n_layers][hidden]`: `Σ_t round(x_{t,j}² · 2^act_q_shift)`
    pub layer_sum_x2_q24: Vec<Vec<i128>>,
    /// `[n_layers]`: observation count per layer.
    pub layer_n: Vec<i64>,
    /// `[n_layers][n_experts][act_blocks]`: `Σ_{t routed to e} Σ_{j in block} round(x_{t,j}² · 2^act_q_shift)`
    pub expert_block_x2_q24: Vec<Vec<Vec<i128>>>,
    /// `[n_layers][n_experts]`: activation count per expert.
    pub expert_n: Vec<Vec<i64>>,
}

impl ActSecondMoments {
    pub fn zeros(n_layers: usize, n_experts: usize, hidden: usize, act_blocks: usize) -> Self {
        Self {
            layer_sum_x2_q24: vec![vec![0i128; hidden]; n_layers],
            layer_n: vec![0i64; n_layers],
            expert_block_x2_q24: vec![vec![vec![0i128; act_blocks]; n_experts]; n_layers],
            expert_n: vec![vec![0i64; n_experts]; n_layers],
        }
    }

    pub fn layer_channel_rms(&self, layer: usize, act_q_shift: u32) -> Vec<f64> {
        let n = self.layer_n[layer].max(1) as f64;
        let inv_q = 1.0 / ((1u64 << act_q_shift) as f64);
        self.layer_sum_x2_q24[layer]
            .iter()
            .map(|&s| ((s.max(0) as f64) * inv_q / n).sqrt())
            .collect()
    }

    pub fn expert_input_rms(
        &self,
        layer: usize,
        expert: usize,
        hidden: usize,
        act_q_shift: u32,
    ) -> f64 {
        let n = self.expert_n[layer][expert];
        if n <= 0 || hidden == 0 {
            return 0.0;
        }
        let inv_q = 1.0 / ((1u64 << act_q_shift) as f64);
        let sum_all: i128 = self.expert_block_x2_q24[layer][expert].iter().sum();
        ((sum_all.max(0) as f64) * inv_q / (n as f64 * hidden as f64)).sqrt()
    }
}

/// Exact layer-pair `(l -> l+1)` Gram sufficient statistics over router logits of width `width`.
///
/// Router logits have width `E = 256` on Qwen4-35B-A3B (`SFHEAD01`'s exact ridge head width),
/// which stays full-rank for calibration windows `N >= ~500` tokens; by contrast, a full hidden
/// Gram (`d = 2048`) would be `64×` larger (`~2.0M` vs `32.9k` upper-triangle entries per pair)
/// and rank-deficient whenever `N < 2048`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GramPair {
    pub width: usize,
    pub n: i64,
    pub sum_x: Vec<i128>,
    pub sum_y: Vec<i128>,
    /// Upper triangle of `XᵀX` (`width * (width + 1) / 2`), row-major `i <= j`.
    pub xtx_tri: Vec<i128>,
    /// Full `XᵀY` (`width * width`), row-major `i * width + o`.
    pub xty: Vec<i128>,
}

impl GramPair {
    pub fn zeros(width: usize) -> Self {
        let tri_len = width * (width + 1) / 2;
        Self {
            width,
            n: 0,
            sum_x: vec![0i128; width],
            sum_y: vec![0i128; width],
            xtx_tri: vec![0i128; tri_len],
            xty: vec![0i128; width * width],
        }
    }

    #[inline]
    pub fn tri_index(width: usize, i: usize, j: usize) -> usize {
        debug_assert!(i <= j && j < width);
        i * width - (i * (i + 1)) / 2 + j
    }

    pub fn observe(&mut self, x: &[f64], y: &[f64], q_shift: u32) {
        let w = self.width;
        assert_eq!(x.len(), w, "GramPair::observe x len mismatch");
        assert_eq!(y.len(), w, "GramPair::observe y len mismatch");
        let scale = (1u64 << q_shift) as f64;
        let qx: Vec<i64> = x.iter().map(|&v| (v * scale).round() as i64).collect();
        let qy: Vec<i64> = y.iter().map(|&v| (v * scale).round() as i64).collect();
        self.n += 1;
        for (i, (&qx_i, &qy_i)) in qx.iter().zip(&qy).enumerate() {
            let xi = i128::from(qx_i);
            self.sum_x[i] += xi;
            self.sum_y[i] += i128::from(qy_i);
            let base_tri = i * w - (i * (i + 1)) / 2;
            for (j, &qx_j) in qx.iter().enumerate().skip(i) {
                self.xtx_tri[base_tri + j] += xi * i128::from(qx_j);
            }
            let base_xy = i * w;
            for (o, &qy_o) in qy.iter().enumerate() {
                self.xty[base_xy + o] += xi * i128::from(qy_o);
            }
        }
    }
}

/// Additive layer-to-layer transition counts and intra-layer co-activation counts.
#[derive(Clone)]
pub struct CensusEdges {
    /// `[n_layers - 1]`: `(e_l, e_{l+1}) -> count`
    pub inter_layer: Vec<Table<(u16, u16), i64>>,
    /// `[n_layers]`: `(min(e1, e2), max(e1, e2)) -> count` for `e1 != e2`
    pub intra_layer: Vec<Table<(u16, u16), i64>>,
}

impl CensusEdges {
    pub fn zeros(n_layers: usize) -> Self {
        Self {
            inter_layer: (0..n_layers.saturating_sub(1))
                .map(|_| Table::new())
                .collect(),
            intra_layer: (0..n_layers).map(|_| Table::new()).collect(),
        }
    }
}

fn sorted_nonzero_edges(t: &Table<(u16, u16), i64>) -> Vec<(u16, u16, i64)> {
    let mut out: Vec<(u16, u16, i64)> = t
        .iter()
        .filter_map(|(&(a, b), &c)| (c != 0).then_some((a, b, c)))
        .collect();
    out.sort_unstable_by_key(|&(a, b, _)| (a, b));
    out
}

// ── THE AUDIT FOLDS: A JOIN-SEMILATTICE (7), A MIXED MAX/COUNT (8), AN ABELIAN GROUP (9) ─────

/// Fold 7 (`vmax`): per-layer maxima on the Q32.32 grid. `merge` is the pointwise max — exact
/// and order-free, a join-semilattice, NOT a group: `unfold` keeps the removed corpus's maximum
/// where it was the largest, which is still an upper bound of what remains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmaxFold {
    /// `[n_layers]`: `max |x_j|` of the MoE input `h2` — the absmax a per-tensor activation
    /// quantiser scales by.
    pub h2_q32: Vec<i128>,
    /// `[n_layers]`: `max |router logit|`.
    pub logit_q32: Vec<i128>,
    /// `[n_layers]`: `max |y_i|` over every routed expert output.
    pub y_q32: Vec<i128>,
}

/// Fold 8 (gate renormalisation audit): the max deviation of the renormalised top-k gate from
/// unity in f64 ulps of `routed_scale`, plus the additive event and violation counts. `k`
/// divisions and `k − 1` additions each round by at most half an ulp, so a sum within `k` ulps
/// of unity is the bound the audit checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateAudit {
    /// `[n_layers]`: `max_events |Σ_j w_j − routed_scale| / (routed_scale · 2⁻⁵²)` in Q16.16.
    pub max_ulp_dev_q16: Vec<i128>,
    /// `[n_layers]`: events whose deviation exceeded `k` ulps (`k = top_k`).
    pub violations: Vec<i64>,
    /// `[n_layers]`: routing events audited (only when the config renormalises; else 0).
    pub events: Vec<i64>,
}

/// Fold 9 (`QSA indexer`): per attention layer, exact additive accounting of the sparse KV
/// selection — what the indexer chose, how much of it changed between consecutive steps, and
/// how many whole blocks of [`QSA_BLOCK_SIZES`] cells it left untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaFold {
    /// `[n_layers]`: selections observed (one per attended token at a QSA layer).
    pub selects: Vec<i64>,
    /// `[n_layers]`: `Σ` complete pools visible at selection time.
    pub visible_pools: Vec<i128>,
    /// `[n_layers]`: `Σ` pools the top-k kept.
    pub top_pools: Vec<i128>,
    /// `[n_layers]`: `Σ` cache cells visible (`pos + 1`).
    pub visible_cells: Vec<i128>,
    /// `[n_layers]`: `Σ |sel|` cells attended (kept pools' cells plus the tail).
    pub selected_cells: Vec<i128>,
    /// churn, `[n_layers]`: `Σ_t |P_t ∖ P_{t−1}|` — kept pools at `t` that were not kept at `t−1`.
    pub churn_replaced: Vec<i128>,
    /// churn, `[n_layers]`: `Σ_t |P_t ∪ P_{t−1}|`.
    pub churn_union: Vec<i128>,
    /// churn, `[n_layers]`: consecutive `(t−1, t)` pairs inside one trajectory.
    pub churn_pairs: Vec<i64>,
    /// churn, `[n_layers]`: `Σ_t |P_t|` over the steps that have a predecessor — the denominator
    /// of the replaced fraction (`churn_replaced / churn_top`).
    pub churn_top: Vec<i128>,
    /// `[blk][layer]`: blocks of `QSA_BLOCK_SIZES[blk]` cells visible over all selections.
    pub blocks_visible: Vec<Vec<i128>>,
    /// `[blk][layer]`: of those, the blocks holding at least one attended cell.
    pub blocks_touched: Vec<Vec<i128>>,
    /// `[n_layers]`: the LONGEST context a selection ran at (`pos + 1`, cells) — a max, so the
    /// one non-Abelian entry of fold 9; it sizes the block-summary byte accounting below.
    pub max_visible_cells: Vec<i128>,
}

/// Per-layer REAP saliency (`[layer][expert]`, Q32.32 integers), routed counts and the tier
/// traffic under one weight mode — the inputs of the pruning table.
pub type PruneInputs = (Vec<Vec<i128>>, Vec<Vec<i64>>, Vec<Vec<u64>>);

/// Per-layer carrier reconstruction errors in ppm and the byte size of one expert at each
/// carrier: `([layer][carrier], [carrier])`.
pub type CarrierTables = (Vec<Vec<i64>>, [u64; 4]);

/// One additive per-corpus fold shard carrying the folds above.
#[derive(Clone)]
pub struct FoldShard {
    pub weights_sha256: [u8; 32],
    pub quant_tag: String,
    pub corpus_id: String,
    /// Canonical sorted `(weight, corpus_id)` provenance recipe; satisfies Abelian cancellation on `unfold`.
    pub source_recipe: Vec<(i64, String)>,
    pub trajectory_count: i64,
    pub token_count: i64,
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub act_blocks: usize,
    pub countlm_order: usize,
    pub reap_q_shift: u32,
    pub act_q_shift: u32,
    pub gram_q_shift: u32,
    /// The routing law the gate audit renormalises against: `(norm_topk_prob, routed_scale)`.
    pub routing_norm: bool,
    /// `routed_scale` as its f32 bit pattern (exact through every serialization).
    pub routed_scale_bits: u32,
    /// The KV shape the QSA fold accounts bytes against: per-layer compress ratio (`kpool`,
    /// `0` = a dense or delta-net layer), the indexer budget, KV heads, head width and the bytes
    /// per KV element a server stores (`2` = f16; this reference keeps f64, stated where read).
    pub qsa_kpool: Vec<usize>,
    pub qsa_top_k: usize,
    pub kv_heads: usize,
    pub kv_head_dim: usize,
    pub kv_bytes_per_elem: u16,
    /// Fold 1 (`T1`): exact `[n_layers][n_experts]` expert selection counts.
    pub t1: Vec<Vec<i64>>,
    /// Fold 2 (`REAP saliency`): `[n_layers][n_experts]`.
    pub reap: Vec<Vec<ReapAcc>>,
    /// Fold 3 (`activation second moments`).
    pub act2: ActSecondMoments,
    /// Fold 4 (`Gram shards`): `[n_layers - 1]` pairs of router-logit Gram accumulators.
    pub gram: Vec<GramPair>,
    /// Fold 5 (`CountLM`): `[n_layers]` per-layer routing-stream n-gram models.
    pub countlm: Vec<CountLM>,
    /// Fold 6 (`census edges`).
    pub census: CensusEdges,
    /// Fold 7 (`vmax`, join-semilattice).
    pub vmax: VmaxFold,
    /// Fold 8 (`gate renormalisation audit`).
    pub gate: GateAudit,
    /// Fold 9 (`QSA indexer`).
    pub qsa: QsaFold,
}

impl FoldShard {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weights_sha256: [u8; 32],
        quant_tag: impl Into<String>,
        corpus_id: impl Into<String>,
        n_layers: usize,
        n_experts: usize,
        top_k: usize,
        hidden: usize,
        countlm_order: usize,
    ) -> Self {
        let cid = corpus_id.into();
        let act_blocks = hidden.div_ceil(DEFAULT_ACT_BLOCK_WIDTH).max(1);
        let order = countlm_order.clamp(1, 8);
        Self {
            weights_sha256,
            quant_tag: quant_tag.into(),
            source_recipe: vec![(1, cid.clone())],
            corpus_id: cid,
            trajectory_count: 0,
            token_count: 0,
            n_layers,
            n_experts,
            top_k,
            hidden,
            act_blocks,
            countlm_order: order,
            reap_q_shift: DEFAULT_REAP_Q_SHIFT,
            act_q_shift: DEFAULT_ACT_Q_SHIFT,
            gram_q_shift: DEFAULT_GRAM_Q_SHIFT,
            routing_norm: false,
            routed_scale_bits: 1.0f32.to_bits(),
            qsa_kpool: vec![0; n_layers],
            qsa_top_k: 0,
            kv_heads: 0,
            kv_head_dim: 0,
            kv_bytes_per_elem: 2,
            t1: vec![vec![0i64; n_experts]; n_layers],
            reap: vec![vec![ReapAcc::default(); n_experts]; n_layers],
            act2: ActSecondMoments::zeros(n_layers, n_experts, hidden, act_blocks),
            gram: (0..n_layers.saturating_sub(1))
                .map(|_| GramPair::zeros(n_experts))
                .collect(),
            countlm: (0..n_layers).map(|_| CountLM::new(order)).collect(),
            census: CensusEdges::zeros(n_layers),
            vmax: VmaxFold {
                h2_q32: vec![0; n_layers],
                logit_q32: vec![0; n_layers],
                y_q32: vec![0; n_layers],
            },
            gate: GateAudit {
                max_ulp_dev_q16: vec![0; n_layers],
                violations: vec![0; n_layers],
                events: vec![0; n_layers],
            },
            qsa: QsaFold {
                selects: vec![0; n_layers],
                visible_pools: vec![0; n_layers],
                top_pools: vec![0; n_layers],
                visible_cells: vec![0; n_layers],
                selected_cells: vec![0; n_layers],
                churn_replaced: vec![0; n_layers],
                churn_union: vec![0; n_layers],
                churn_top: vec![0; n_layers],
                churn_pairs: vec![0; n_layers],
                blocks_visible: vec![vec![0; n_layers]; QSA_BLOCK_SIZES.len()],
                blocks_touched: vec![vec![0; n_layers]; QSA_BLOCK_SIZES.len()],
                max_visible_cells: vec![0; n_layers],
            },
        }
    }

    /// Record the routing law the gate audit renormalises against. Call before
    /// [`begin_capture_session`].
    pub fn set_routing(&mut self, norm_topk_prob: bool, routed_scale: f32) {
        self.routing_norm = norm_topk_prob;
        self.routed_scale_bits = routed_scale.to_bits();
    }

    /// Record the KV shape the QSA fold accounts bytes against: the per-layer compress ratio
    /// (`kpool`), the indexer budget, KV heads, head width and the bytes per stored KV element.
    /// Call before [`begin_capture_session`].
    pub fn set_kv_shape(
        &mut self,
        kpool: &[usize],
        top_k: usize,
        kv_heads: usize,
        kv_head_dim: usize,
        kv_bytes_per_elem: u16,
    ) {
        assert_eq!(kpool.len(), self.n_layers, "one compress ratio per layer");
        self.qsa_kpool = kpool.to_vec();
        self.qsa_top_k = top_k;
        self.kv_heads = kv_heads;
        self.kv_head_dim = kv_head_dim;
        self.kv_bytes_per_elem = kv_bytes_per_elem.max(1);
    }

    pub fn routed_scale(&self) -> f32 {
        f32::from_bits(self.routed_scale_bits)
    }

    /// Per-attention-layer QSA cells-per-pool (`kpool`) of the layer, `0` for a dense layer.
    pub fn qsa_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.qsa_kpool
            .iter()
            .enumerate()
            .filter(|(_, &k)| k > 1)
            .map(|(l, _)| l)
    }

    fn zero_like(template: &FoldShard, corpus_id: impl Into<String>) -> Self {
        let mut s = Self::new(
            template.weights_sha256,
            template.quant_tag.clone(),
            corpus_id,
            template.n_layers,
            template.n_experts,
            template.top_k,
            template.hidden,
            template.countlm_order,
        );
        s.act_blocks = template.act_blocks;
        s.reap_q_shift = template.reap_q_shift;
        s.act_q_shift = template.act_q_shift;
        s.gram_q_shift = template.gram_q_shift;
        s.routing_norm = template.routing_norm;
        s.routed_scale_bits = template.routed_scale_bits;
        s.qsa_kpool = template.qsa_kpool.clone();
        s.qsa_top_k = template.qsa_top_k;
        s.kv_heads = template.kv_heads;
        s.kv_head_dim = template.kv_head_dim;
        s.kv_bytes_per_elem = template.kv_bytes_per_elem;
        s.source_recipe.clear();
        s
    }

    fn check_compatible(&self, other: &FoldShard) -> Result<(), String> {
        if self.weights_sha256 != other.weights_sha256 {
            return Err(format!(
                "weights_sha256 mismatch: {} vs {}",
                hex_encode(&self.weights_sha256),
                hex_encode(&other.weights_sha256)
            ));
        }
        if self.quant_tag != other.quant_tag {
            return Err(format!(
                "quant_tag mismatch: {:?} vs {:?}",
                self.quant_tag, other.quant_tag
            ));
        }
        if self.top_k != other.top_k
            || (
                self.n_layers,
                self.n_experts,
                self.hidden,
                self.act_blocks,
                self.countlm_order,
                self.reap_q_shift,
                self.act_q_shift,
                self.gram_q_shift,
                self.routing_norm,
                self.routed_scale_bits,
                self.qsa_top_k,
                self.kv_heads,
            ) != (
                other.n_layers,
                other.n_experts,
                other.hidden,
                other.act_blocks,
                other.countlm_order,
                other.reap_q_shift,
                other.act_q_shift,
                other.gram_q_shift,
                other.routing_norm,
                other.routed_scale_bits,
                other.qsa_top_k,
                other.kv_heads,
            )
            || self.kv_head_dim != other.kv_head_dim
            || self.kv_bytes_per_elem != other.kv_bytes_per_elem
            || self.qsa_kpool != other.qsa_kpool
        {
            return Err("shard geometry, routing law or fixed-point scale mismatch".to_string());
        }
        Ok(())
    }

    fn adjust_recipe(&mut self, other_recipe: &[(i64, String)], weight: i64) -> Result<(), String> {
        let mut map: BTreeMap<String, i64> = BTreeMap::new();
        for (w, id) in &self.source_recipe {
            *map.entry(id.clone()).or_insert(0) += *w;
        }
        for (w, id) in other_recipe {
            let scaled = w
                .checked_mul(weight)
                .ok_or_else(|| "source_recipe weight overflow".to_string())?;
            let entry = map.entry(id.clone()).or_insert(0);
            *entry = entry
                .checked_add(scaled)
                .ok_or_else(|| "source_recipe sum overflow".to_string())?;
        }
        self.source_recipe = map
            .into_iter()
            .filter_map(|(id, w)| (w != 0).then_some((w, id)))
            .collect();
        Ok(())
    }

    /// Integer-weighted exact merge (`weight > 0` for `mix`, `weight = -1` for `unfold`).
    pub fn merge_weighted(&mut self, other: &FoldShard, weight: i64) -> Result<(), String> {
        self.check_compatible(other)?;
        if weight == 0 {
            return Ok(());
        }
        let w128 = i128::from(weight);
        self.trajectory_count = self
            .trajectory_count
            .checked_add(
                other
                    .trajectory_count
                    .checked_mul(weight)
                    .ok_or("traj overflow")?,
            )
            .ok_or("traj sum overflow")?;
        self.token_count = self
            .token_count
            .checked_add(
                other
                    .token_count
                    .checked_mul(weight)
                    .ok_or("tok overflow")?,
            )
            .ok_or("tok sum overflow")?;
        self.adjust_recipe(&other.source_recipe, weight)?;

        for l in 0..self.n_layers {
            self.act2.layer_n[l] = self.act2.layer_n[l]
                .checked_add(
                    other.act2.layer_n[l]
                        .checked_mul(weight)
                        .ok_or("layer_n overflow")?,
                )
                .ok_or("layer_n sum overflow")?;
            for j in 0..self.hidden {
                self.act2.layer_sum_x2_q24[l][j] = self.act2.layer_sum_x2_q24[l][j]
                    .checked_add(
                        other.act2.layer_sum_x2_q24[l][j]
                            .checked_mul(w128)
                            .ok_or("layer_sum_x2 overflow")?,
                    )
                    .ok_or("layer_sum_x2 sum overflow")?;
            }
            for e in 0..self.n_experts {
                self.t1[l][e] = self.t1[l][e]
                    .checked_add(other.t1[l][e].checked_mul(weight).ok_or("t1 overflow")?)
                    .ok_or("t1 sum overflow")?;
                self.reap[l][e].saliency_q32 = self.reap[l][e]
                    .saliency_q32
                    .checked_add(
                        other.reap[l][e]
                            .saliency_q32
                            .checked_mul(w128)
                            .ok_or("reap saliency overflow")?,
                    )
                    .ok_or("reap saliency sum overflow")?;
                self.reap[l][e].gate_q32 = self.reap[l][e]
                    .gate_q32
                    .checked_add(
                        other.reap[l][e]
                            .gate_q32
                            .checked_mul(w128)
                            .ok_or("reap gate overflow")?,
                    )
                    .ok_or("reap gate sum overflow")?;
                self.reap[l][e].count = self.reap[l][e]
                    .count
                    .checked_add(
                        other.reap[l][e]
                            .count
                            .checked_mul(weight)
                            .ok_or("reap count overflow")?,
                    )
                    .ok_or("reap count sum overflow")?;
                self.reap[l][e].norm_q32 = self.reap[l][e]
                    .norm_q32
                    .checked_add(
                        other.reap[l][e]
                            .norm_q32
                            .checked_mul(w128)
                            .ok_or("reap norm overflow")?,
                    )
                    .ok_or("reap norm sum overflow")?;
                self.reap[l][e].y2_q64 = self.reap[l][e]
                    .y2_q64
                    .checked_add(
                        other.reap[l][e]
                            .y2_q64
                            .checked_mul(w128)
                            .ok_or("reap y2 overflow")?,
                    )
                    .ok_or("reap y2 sum overflow")?;
                self.act2.expert_n[l][e] = self.act2.expert_n[l][e]
                    .checked_add(
                        other.act2.expert_n[l][e]
                            .checked_mul(weight)
                            .ok_or("expert_n overflow")?,
                    )
                    .ok_or("expert_n sum overflow")?;
                for b in 0..self.act_blocks {
                    self.act2.expert_block_x2_q24[l][e][b] = self.act2.expert_block_x2_q24[l][e][b]
                        .checked_add(
                            other.act2.expert_block_x2_q24[l][e][b]
                                .checked_mul(w128)
                                .ok_or("expert_block_x2 overflow")?,
                        )
                        .ok_or("expert_block_x2 sum overflow")?;
                }
            }
            self.countlm[l].merge_weighted(&other.countlm[l], weight);
            for (&k, &c) in other.census.intra_layer[l].iter() {
                if c != 0 {
                    let sc = c.checked_mul(weight).ok_or("intra census overflow")?;
                    self.census.intra_layer[l].add(k, sc);
                }
            }
        }

        for p in 0..self.gram.len() {
            let ga = &mut self.gram[p];
            let gb = &other.gram[p];
            ga.n =
                ga.n.checked_add(gb.n.checked_mul(weight).ok_or("gram n overflow")?)
                    .ok_or("gram n sum overflow")?;
            for (dst, &src) in ga.sum_x.iter_mut().zip(&gb.sum_x) {
                *dst = dst
                    .checked_add(src.checked_mul(w128).ok_or("gram sum_x overflow")?)
                    .ok_or("gram sum_x sum overflow")?;
            }
            for (dst, &src) in ga.sum_y.iter_mut().zip(&gb.sum_y) {
                *dst = dst
                    .checked_add(src.checked_mul(w128).ok_or("gram sum_y overflow")?)
                    .ok_or("gram sum_y sum overflow")?;
            }
            for (dst, &src) in ga.xtx_tri.iter_mut().zip(&gb.xtx_tri) {
                *dst = dst
                    .checked_add(src.checked_mul(w128).ok_or("gram xtx overflow")?)
                    .ok_or("gram xtx sum overflow")?;
            }
            for (dst, &src) in ga.xty.iter_mut().zip(&gb.xty) {
                *dst = dst
                    .checked_add(src.checked_mul(w128).ok_or("gram xty overflow")?)
                    .ok_or("gram xty sum overflow")?;
            }
            for (&k, &c) in other.census.inter_layer[p].iter() {
                if c != 0 {
                    let sc = c.checked_mul(weight).ok_or("inter census overflow")?;
                    self.census.inter_layer[p].add(k, sc);
                }
            }
        }

        // Fold 7 and the max of fold 8: the pointwise maximum — a join-semilattice, exact and
        // order-free, independent of `weight`'s sign (a removed corpus cannot lower a maximum).
        for l in 0..self.n_layers {
            self.vmax.h2_q32[l] = self.vmax.h2_q32[l].max(other.vmax.h2_q32[l]);
            self.vmax.logit_q32[l] = self.vmax.logit_q32[l].max(other.vmax.logit_q32[l]);
            self.vmax.y_q32[l] = self.vmax.y_q32[l].max(other.vmax.y_q32[l]);
            self.gate.max_ulp_dev_q16[l] =
                self.gate.max_ulp_dev_q16[l].max(other.gate.max_ulp_dev_q16[l]);
        }

        // Fold 8's counts and fold 9: additive over ℤ.
        let add_i64 = |dst: &mut i64, src: i64, what: &str| -> Result<(), String> {
            *dst = dst
                .checked_add(
                    src.checked_mul(weight)
                        .ok_or_else(|| format!("{what} overflow"))?,
                )
                .ok_or_else(|| format!("{what} sum overflow"))?;
            Ok(())
        };
        let add_i128 = |dst: &mut i128, src: i128, what: &str| -> Result<(), String> {
            *dst = dst
                .checked_add(
                    src.checked_mul(w128)
                        .ok_or_else(|| format!("{what} overflow"))?,
                )
                .ok_or_else(|| format!("{what} sum overflow"))?;
            Ok(())
        };
        for l in 0..self.n_layers {
            add_i64(
                &mut self.gate.violations[l],
                other.gate.violations[l],
                "gate violations",
            )?;
            add_i64(
                &mut self.gate.events[l],
                other.gate.events[l],
                "gate events",
            )?;
            add_i64(
                &mut self.qsa.selects[l],
                other.qsa.selects[l],
                "qsa selects",
            )?;
            add_i64(
                &mut self.qsa.churn_pairs[l],
                other.qsa.churn_pairs[l],
                "qsa churn pairs",
            )?;
            add_i128(
                &mut self.qsa.visible_pools[l],
                other.qsa.visible_pools[l],
                "qsa visible pools",
            )?;
            add_i128(
                &mut self.qsa.top_pools[l],
                other.qsa.top_pools[l],
                "qsa top pools",
            )?;
            add_i128(
                &mut self.qsa.visible_cells[l],
                other.qsa.visible_cells[l],
                "qsa visible cells",
            )?;
            add_i128(
                &mut self.qsa.selected_cells[l],
                other.qsa.selected_cells[l],
                "qsa selected cells",
            )?;
            add_i128(
                &mut self.qsa.churn_replaced[l],
                other.qsa.churn_replaced[l],
                "qsa churn replaced",
            )?;
            add_i128(
                &mut self.qsa.churn_union[l],
                other.qsa.churn_union[l],
                "qsa churn union",
            )?;
            add_i128(
                &mut self.qsa.churn_top[l],
                other.qsa.churn_top[l],
                "qsa churn top",
            )?;
            for b in 0..QSA_BLOCK_SIZES.len() {
                add_i128(
                    &mut self.qsa.blocks_visible[b][l],
                    other.qsa.blocks_visible[b][l],
                    "qsa blocks visible",
                )?;
                add_i128(
                    &mut self.qsa.blocks_touched[b][l],
                    other.qsa.blocks_touched[b][l],
                    "qsa blocks touched",
                )?;
            }
            self.qsa.max_visible_cells[l] =
                self.qsa.max_visible_cells[l].max(other.qsa.max_visible_cells[l]);
        }
        Ok(())
    }

    /// Construct a mixed deployment profile from integer-weighted shards without re-running inference.
    pub fn mix(items: &[(i64, &FoldShard)], corpus_id: &str) -> Result<FoldShard, String> {
        if items.is_empty() {
            return Err("FoldShard::mix requires at least one shard".to_string());
        }
        let mut out = FoldShard::zero_like(items[0].1, corpus_id);
        for &(w, shard) in items {
            out.merge_weighted(shard, w)?;
        }
        Ok(out)
    }

    /// Exact subtraction of `other` (`unfold`), failing closed if any resulting count is negative.
    /// Every Abelian fold cancels bit-for-bit; the `vmax` maxima and the gate audit's max stay
    /// as upper bounds of the remaining corpora (see [`Self::vmax_dominates`]).
    pub fn unfold(&mut self, other: &FoldShard) -> Result<(), String> {
        self.merge_weighted(other, -1)?;
        self.validate_nonnegative()?;
        if self.source_recipe.len() == 1 && self.source_recipe[0].0 == 1 {
            self.corpus_id = self.source_recipe[0].1.clone();
        }
        Ok(())
    }

    /// Whether every `vmax` maximum and the gate audit's max in `self` is at least `other`'s —
    /// the upper-bound property `unfold` preserves.
    pub fn vmax_dominates(&self, other: &FoldShard) -> Result<(), String> {
        for l in 0..self.n_layers {
            for (name, a, b) in [
                ("h2", self.vmax.h2_q32[l], other.vmax.h2_q32[l]),
                ("logit", self.vmax.logit_q32[l], other.vmax.logit_q32[l]),
                ("y", self.vmax.y_q32[l], other.vmax.y_q32[l]),
                (
                    "gate ulp deviation",
                    self.gate.max_ulp_dev_q16[l],
                    other.gate.max_ulp_dev_q16[l],
                ),
            ] {
                if a < b {
                    return Err(format!(
                        "{name} maximum at layer {l} fell below the unfolded shard's: {a} < {b}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Fail-closed non-negativity invariant across every count and quadratic energy accumulator.
    pub fn validate_nonnegative(&self) -> Result<(), String> {
        if self.trajectory_count < 0 || self.token_count < 0 {
            return Err("negative trajectory_count or token_count after unfold".to_string());
        }
        for l in 0..self.n_layers {
            if self.act2.layer_n[l] < 0 {
                return Err(format!("negative layer_n at layer {l}"));
            }
            for (j, &sx2) in self.act2.layer_sum_x2_q24[l].iter().enumerate() {
                if sx2 < 0 {
                    return Err(format!("negative layer_sum_x2 at layer {l} col {j}"));
                }
            }
            for e in 0..self.n_experts {
                if self.t1[l][e] < 0 || self.reap[l][e].count < 0 || self.act2.expert_n[l][e] < 0 {
                    return Err(format!("negative expert count at layer {l} expert {e}"));
                }
                if self.reap[l][e].saliency_q32 < 0
                    || self.reap[l][e].gate_q32 < 0
                    || self.reap[l][e].norm_q32 < 0
                    || self.reap[l][e].y2_q64 < 0
                {
                    return Err(format!(
                        "negative REAP saliency/gate accumulator at layer {l} expert {e}"
                    ));
                }
                for (b, &ex2) in self.act2.expert_block_x2_q24[l][e].iter().enumerate() {
                    if ex2 < 0 {
                        return Err(format!(
                            "negative expert_block_x2 at layer {l} expert {e} block {b}"
                        ));
                    }
                }
            }
            for (&(a, b), &c) in self.census.intra_layer[l].iter() {
                if c < 0 {
                    return Err(format!(
                        "negative intra_layer edge ({a},{b}) at layer {l}: {c}"
                    ));
                }
            }
            for (_, _, _, c) in self.countlm[l].nonzero_entries_sorted() {
                if c < 0 {
                    return Err(format!("negative CountLM count at layer {l}: {c}"));
                }
            }
            if self.gate.violations[l] < 0
                || self.gate.events[l] < 0
                || self.gate.max_ulp_dev_q16[l] < 0
                || self.vmax.h2_q32[l] < 0
                || self.vmax.logit_q32[l] < 0
                || self.vmax.y_q32[l] < 0
            {
                return Err(format!("negative gate audit or vmax at layer {l}"));
            }
            if self.qsa.selects[l] < 0
                || self.qsa.churn_pairs[l] < 0
                || self.qsa.visible_pools[l] < 0
                || self.qsa.top_pools[l] < 0
                || self.qsa.visible_cells[l] < 0
                || self.qsa.selected_cells[l] < 0
                || self.qsa.churn_replaced[l] < 0
                || self.qsa.churn_union[l] < 0
                || self.qsa.churn_top[l] < 0
                || self.qsa.max_visible_cells[l] < 0
            {
                return Err(format!("negative QSA accumulator at layer {l}"));
            }
            for b in 0..QSA_BLOCK_SIZES.len() {
                if self.qsa.blocks_visible[b][l] < 0 || self.qsa.blocks_touched[b][l] < 0 {
                    return Err(format!("negative QSA block accounting at layer {l}"));
                }
            }
        }
        for p in 0..self.gram.len() {
            let g = &self.gram[p];
            if g.n < 0 {
                return Err(format!("negative gram.n at pair {p}"));
            }
            for i in 0..g.width {
                if g.xtx_tri[GramPair::tri_index(g.width, i, i)] < 0 {
                    return Err(format!("negative gram diagonal at pair {p} col {i}"));
                }
            }
            for (&(a, b), &c) in self.census.inter_layer[p].iter() {
                if c < 0 {
                    return Err(format!(
                        "negative inter_layer edge ({a},{b}) at pair {p}: {c}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Canonical binary serialization (residue-free, sorted sparse keys, trailing SHA-256 checksum).
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new();
        w.bytes(WFSHARD_MAGIC);
        w.u32(WFSHARD_VERSION);
        w.bytes(&self.weights_sha256);
        w.str(&self.quant_tag);
        w.str(&self.corpus_id);

        let mut recipe = self.source_recipe.clone();
        recipe.sort_by(|a, b| a.1.cmp(&b.1));
        w.u32(recipe.len() as u32);
        for (wt, id) in &recipe {
            w.i64(*wt);
            w.str(id);
        }

        w.i64(self.trajectory_count);
        w.i64(self.token_count);
        w.u32(self.n_layers as u32);
        w.u32(self.n_experts as u32);
        w.u32(self.top_k as u32);
        w.u32(self.hidden as u32);
        w.u32(self.act_blocks as u32);
        w.u32(self.countlm_order as u32);
        w.u32(self.reap_q_shift);
        w.u32(self.act_q_shift);
        w.u32(self.gram_q_shift);
        w.u8(u8::from(self.routing_norm));
        w.u32(self.routed_scale_bits);
        w.u32(self.qsa_top_k as u32);
        w.u32(self.kv_heads as u32);
        w.u32(self.kv_head_dim as u32);
        w.u16(self.kv_bytes_per_elem);
        for &k in &self.qsa_kpool {
            w.u32(k as u32);
        }

        // 1. T1
        for row in &self.t1 {
            for &c in row {
                w.i64(c);
            }
        }
        // 2. REAP
        for row in &self.reap {
            for r in row {
                w.i128(r.saliency_q32);
                w.i128(r.gate_q32);
                w.i64(r.count);
                w.i128(r.norm_q32);
                w.i128(r.y2_q64);
            }
        }
        // 3. Act second moments
        for l in 0..self.n_layers {
            w.i64(self.act2.layer_n[l]);
            for &v in &self.act2.layer_sum_x2_q24[l] {
                w.i128(v);
            }
            for e in 0..self.n_experts {
                w.i64(self.act2.expert_n[l][e]);
                for &v in &self.act2.expert_block_x2_q24[l][e] {
                    w.i128(v);
                }
            }
        }
        // 4. Gram pairs
        for g in &self.gram {
            w.u32(g.width as u32);
            w.i64(g.n);
            for &v in &g.sum_x {
                w.i128(v);
            }
            for &v in &g.sum_y {
                w.i128(v);
            }
            for &v in &g.xtx_tri {
                w.i128(v);
            }
            for &v in &g.xty {
                w.i128(v);
            }
        }
        // 5. CountLM (sorted non-zero entries)
        for lm in &self.countlm {
            let entries = lm.nonzero_entries_sorted();
            w.u64(entries.len() as u64);
            for (o, p, b, c) in entries {
                w.u8(o);
                w.u64(p);
                w.u16(b);
                w.i64(c);
            }
        }
        // 6. Census edges (sorted non-zero entries)
        for t in &self.census.inter_layer {
            let entries = sorted_nonzero_edges(t);
            w.u64(entries.len() as u64);
            for (a, b, c) in entries {
                w.u16(a);
                w.u16(b);
                w.i64(c);
            }
        }
        for t in &self.census.intra_layer {
            let entries = sorted_nonzero_edges(t);
            w.u64(entries.len() as u64);
            for (a, b, c) in entries {
                w.u16(a);
                w.u16(b);
                w.i64(c);
            }
        }
        // 7. vmax (join-semilattice maxima, Q32.32)
        for l in 0..self.n_layers {
            w.i128(self.vmax.h2_q32[l]);
            w.i128(self.vmax.logit_q32[l]);
            w.i128(self.vmax.y_q32[l]);
        }
        // 8. gate renormalisation audit (max in Q16.16, then two counts)
        for l in 0..self.n_layers {
            w.i128(self.gate.max_ulp_dev_q16[l]);
            w.i64(self.gate.violations[l]);
            w.i64(self.gate.events[l]);
        }
        // 9. QSA indexer accounting, then the block sizes and their per-layer counts
        for l in 0..self.n_layers {
            w.i64(self.qsa.selects[l]);
            w.i128(self.qsa.visible_pools[l]);
            w.i128(self.qsa.top_pools[l]);
            w.i128(self.qsa.visible_cells[l]);
            w.i128(self.qsa.selected_cells[l]);
            w.i128(self.qsa.churn_replaced[l]);
            w.i128(self.qsa.churn_union[l]);
            w.i128(self.qsa.churn_top[l]);
            w.i64(self.qsa.churn_pairs[l]);
        }
        w.u32(QSA_BLOCK_SIZES.len() as u32);
        for (b, &blk) in QSA_BLOCK_SIZES.iter().enumerate() {
            w.u32(blk);
            for l in 0..self.n_layers {
                w.i128(self.qsa.blocks_visible[b][l]);
                w.i128(self.qsa.blocks_touched[b][l]);
            }
        }
        for l in 0..self.n_layers {
            w.i128(self.qsa.max_visible_cells[l]);
        }

        let checksum = sha256(&w.buf);
        w.bytes(&checksum);
        w.buf
    }

    /// Checked binary parser with trailing SHA-256 verification.
    pub fn from_bytes(bytes: &[u8]) -> Result<FoldShard, String> {
        if bytes.len() < 44 {
            return Err(format!("short wfshard: {} bytes", bytes.len()));
        }
        let payload_len = bytes.len() - 32;
        let expected_sum = &bytes[payload_len..];
        let actual_sum = sha256(&bytes[..payload_len]);
        if actual_sum != expected_sum {
            return Err(format!(
                "wfshard checksum mismatch: expected {}, got {}",
                hex_encode(expected_sum),
                hex_encode(&actual_sum)
            ));
        }

        let mut r = BinReader::new(&bytes[..payload_len]);
        if r.take(8)? != WFSHARD_MAGIC {
            return Err("wrong wfshard magic (expected WFSHRD01)".to_string());
        }
        let version = r.u32()?;
        if version != WFSHARD_VERSION {
            return Err(format!("unsupported wfshard version {version}"));
        }
        let weights_sha256 = r.array32()?;
        let quant_tag = r.str()?;
        let corpus_id = r.str()?;
        let n_recipe = r.u32()? as usize;
        let mut source_recipe = Vec::with_capacity(n_recipe);
        for _ in 0..n_recipe {
            let wt = r.i64()?;
            let id = r.str()?;
            source_recipe.push((wt, id));
        }
        let trajectory_count = r.i64()?;
        let token_count = r.i64()?;
        let n_layers = r.u32()? as usize;
        let n_experts = r.u32()? as usize;
        let top_k = r.u32()? as usize;
        let hidden = r.u32()? as usize;
        let act_blocks = r.u32()? as usize;
        let countlm_order = r.u32()? as usize;
        let reap_q_shift = r.u32()?;
        let act_q_shift = r.u32()?;
        let gram_q_shift = r.u32()?;
        let routing_norm = r.u8()? != 0;
        let routed_scale_bits = r.u32()?;
        let qsa_top_k = r.u32()? as usize;
        let kv_heads = r.u32()? as usize;
        let kv_head_dim = r.u32()? as usize;
        let kv_bytes_per_elem = r.u16()?;
        let mut qsa_kpool = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            qsa_kpool.push(r.u32()? as usize);
        }

        if n_layers == 0 || n_experts == 0 || hidden == 0 || act_blocks == 0 {
            return Err("invalid zero dimension in wfshard header".to_string());
        }

        let mut t1 = vec![vec![0i64; n_experts]; n_layers];
        for row in &mut t1 {
            for c in row {
                *c = r.i64()?;
            }
        }
        let mut reap = vec![vec![ReapAcc::default(); n_experts]; n_layers];
        for row in &mut reap {
            for acc in row {
                acc.saliency_q32 = r.i128()?;
                acc.gate_q32 = r.i128()?;
                acc.count = r.i64()?;
                acc.norm_q32 = r.i128()?;
                acc.y2_q64 = r.i128()?;
            }
        }
        let mut act2 = ActSecondMoments::zeros(n_layers, n_experts, hidden, act_blocks);
        for l in 0..n_layers {
            act2.layer_n[l] = r.i64()?;
            for v in &mut act2.layer_sum_x2_q24[l] {
                *v = r.i128()?;
            }
            for e in 0..n_experts {
                act2.expert_n[l][e] = r.i64()?;
                for v in &mut act2.expert_block_x2_q24[l][e] {
                    *v = r.i128()?;
                }
            }
        }
        let n_pairs = n_layers.saturating_sub(1);
        let mut gram = Vec::with_capacity(n_pairs);
        for _ in 0..n_pairs {
            let width = r.u32()? as usize;
            if width != n_experts {
                return Err(format!("gram width {width} != n_experts {n_experts}"));
            }
            let mut g = GramPair::zeros(width);
            g.n = r.i64()?;
            for v in &mut g.sum_x {
                *v = r.i128()?;
            }
            for v in &mut g.sum_y {
                *v = r.i128()?;
            }
            for v in &mut g.xtx_tri {
                *v = r.i128()?;
            }
            for v in &mut g.xty {
                *v = r.i128()?;
            }
            gram.push(g);
        }
        let mut countlm = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let n = r.u64()? as usize;
            let mut entries = Vec::with_capacity(n);
            for _ in 0..n {
                let o = r.u8()?;
                let p = r.u64()?;
                let b = r.u16()?;
                let c = r.i64()?;
                entries.push((o, p, b, c));
            }
            let lm = CountLM::from_entries(countlm_order, &entries)
                .map_err(|e| format!("wfshard countlm parse: {e}"))?;
            countlm.push(lm);
        }
        let mut census = CensusEdges::zeros(n_layers);
        for p in 0..n_pairs {
            let n = r.u64()? as usize;
            for _ in 0..n {
                let a = r.u16()?;
                let b = r.u16()?;
                let c = r.i64()?;
                census.inter_layer[p].add((a, b), c);
            }
        }
        for l in 0..n_layers {
            let n = r.u64()? as usize;
            for _ in 0..n {
                let a = r.u16()?;
                let b = r.u16()?;
                let c = r.i64()?;
                census.intra_layer[l].add((a, b), c);
            }
        }
        let mut vmax = VmaxFold {
            h2_q32: Vec::with_capacity(n_layers),
            logit_q32: Vec::with_capacity(n_layers),
            y_q32: Vec::with_capacity(n_layers),
        };
        for _ in 0..n_layers {
            vmax.h2_q32.push(r.i128()?);
            vmax.logit_q32.push(r.i128()?);
            vmax.y_q32.push(r.i128()?);
        }
        let mut gate = GateAudit {
            max_ulp_dev_q16: Vec::with_capacity(n_layers),
            violations: Vec::with_capacity(n_layers),
            events: Vec::with_capacity(n_layers),
        };
        for _ in 0..n_layers {
            gate.max_ulp_dev_q16.push(r.i128()?);
            gate.violations.push(r.i64()?);
            gate.events.push(r.i64()?);
        }
        let mut qsa = QsaFold {
            selects: Vec::with_capacity(n_layers),
            visible_pools: Vec::with_capacity(n_layers),
            top_pools: Vec::with_capacity(n_layers),
            visible_cells: Vec::with_capacity(n_layers),
            selected_cells: Vec::with_capacity(n_layers),
            churn_replaced: Vec::with_capacity(n_layers),
            churn_union: Vec::with_capacity(n_layers),
            churn_top: Vec::with_capacity(n_layers),
            churn_pairs: Vec::with_capacity(n_layers),
            blocks_visible: Vec::new(),
            blocks_touched: Vec::new(),
            max_visible_cells: Vec::with_capacity(n_layers),
        };
        for _ in 0..n_layers {
            qsa.selects.push(r.i64()?);
            qsa.visible_pools.push(r.i128()?);
            qsa.top_pools.push(r.i128()?);
            qsa.visible_cells.push(r.i128()?);
            qsa.selected_cells.push(r.i128()?);
            qsa.churn_replaced.push(r.i128()?);
            qsa.churn_union.push(r.i128()?);
            qsa.churn_top.push(r.i128()?);
            qsa.churn_pairs.push(r.i64()?);
        }
        let n_blk = r.u32()? as usize;
        if n_blk != QSA_BLOCK_SIZES.len() {
            return Err(format!(
                "wfshard carries {n_blk} block sizes, this build accounts {}",
                QSA_BLOCK_SIZES.len()
            ));
        }
        for (b, &expected) in QSA_BLOCK_SIZES.iter().enumerate().take(n_blk) {
            let blk = r.u32()?;
            if blk != expected {
                return Err(format!(
                    "wfshard block size {blk} at {b}, this build accounts {expected}"
                ));
            }
            let mut vis = Vec::with_capacity(n_layers);
            let mut touched = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                vis.push(r.i128()?);
                touched.push(r.i128()?);
            }
            qsa.blocks_visible.push(vis);
            qsa.blocks_touched.push(touched);
        }
        for _ in 0..n_layers {
            qsa.max_visible_cells.push(r.i128()?);
        }
        if r.remaining() != 0 {
            return Err(format!("{} trailing bytes in wfshard", r.remaining()));
        }

        Ok(Self {
            weights_sha256,
            quant_tag,
            corpus_id,
            source_recipe,
            trajectory_count,
            token_count,
            n_layers,
            n_experts,
            top_k,
            hidden,
            act_blocks,
            countlm_order,
            reap_q_shift,
            act_q_shift,
            gram_q_shift,
            routing_norm,
            routed_scale_bits,
            qsa_kpool,
            qsa_top_k,
            kv_heads,
            kv_head_dim,
            kv_bytes_per_elem,
            t1,
            reap,
            act2,
            gram,
            countlm,
            census,
            vmax,
            gate,
            qsa,
        })
    }

    pub fn canonical_sha256(&self) -> [u8; 32] {
        sha256(&self.to_canonical_bytes())
    }
}

fn ratio(a: i128, b: i128) -> f64 {
    if b <= 0 {
        0.0
    } else {
        a as f64 / b as f64
    }
}

fn one_minus_ratio(a: i128, b: i128) -> f64 {
    if b <= 0 {
        0.0
    } else {
        1.0 - (a as f64) / (b as f64)
    }
}

/// The exact bytes of one i8 block-summary layout ([`FoldShard::block_summary_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSummaryBytes {
    pub block_cells: u32,
    pub n_cells: u64,
    pub n_blocks: u64,
    pub per_block_bytes: u64,
    pub summary_bytes: u64,
    pub kv_bytes: u64,
    pub overhead_pct: f64,
}

/// Read-out of fold 9 for one QSA layer: every rate a ratio of two summed integers.
#[derive(Clone, Debug)]
pub struct QsaLayerSummary {
    pub layer: usize,
    /// cells per pool (the layer's compress ratio).
    pub kpool: usize,
    pub selects: i64,
    /// mean complete pools visible per selection.
    pub mean_visible_pools: f64,
    /// mean pools kept per selection.
    pub mean_top_pools: f64,
    /// `Σ top_pools / Σ visible_pools` — the kept fraction of pools.
    pub pool_select_frac: f64,
    /// `Σ churn_replaced / Σ churn_union` — the mean Jaccard distance between the kept-pool
    /// sets of consecutive steps.
    pub churn_jaccard_dist: f64,
    /// `Σ churn_replaced / Σ churn_top` — the fraction of a step's kept pools that were not
    /// kept at the previous step (both sums over the steps that have a predecessor).
    pub churn_replaced_frac: f64,
    /// `1 − Σ blocks_touched / Σ blocks_visible` per block size, in [`QSA_BLOCK_SIZES`] order.
    pub block_skip_frac: Vec<f64>,
    /// the longest context a selection ran at, in cells.
    pub max_visible_cells: u64,
}

/// Read-out of fold 9: per QSA layer, and overall (the layer sums pooled).
#[derive(Clone, Debug)]
pub struct QsaSummary {
    pub layers: Vec<QsaLayerSummary>,
    /// `Σ churn_replaced / Σ churn_union` over every QSA layer.
    pub churn_jaccard_dist: f64,
    /// `Σ churn_replaced / Σ churn_top` over every QSA layer — the same number, since the
    /// sums are already per step.
    pub churn_replaced_frac_overall: f64,
    /// `1 − Σ blocks_touched / Σ blocks_visible` over every QSA layer, per block size.
    pub block_skip_frac: Vec<f64>,
    /// `Σ selected_cells / Σ visible_cells` over every QSA layer — the attended fraction.
    pub attended_frac: f64,
}

impl FoldShard {
    pub fn qsa_summary(&self) -> QsaSummary {
        let mut layers = Vec::new();
        let (mut cr, mut cu, mut ct) = (0i128, 0i128, 0i128);
        let (mut sel_cells, mut vis_cells) = (0i128, 0i128);
        let mut bv = vec![0i128; QSA_BLOCK_SIZES.len()];
        let mut bt = vec![0i128; QSA_BLOCK_SIZES.len()];
        for l in self.qsa_layers() {
            let q = &self.qsa;
            let n = q.selects[l].max(0) as f64;
            let mean_top = if n > 0.0 {
                q.top_pools[l] as f64 / n
            } else {
                0.0
            };
            let block_skip: Vec<f64> = (0..QSA_BLOCK_SIZES.len())
                .map(|b| one_minus_ratio(q.blocks_touched[b][l], q.blocks_visible[b][l]))
                .collect();
            for b in 0..QSA_BLOCK_SIZES.len() {
                bv[b] += q.blocks_visible[b][l];
                bt[b] += q.blocks_touched[b][l];
            }
            cr += q.churn_replaced[l];
            cu += q.churn_union[l];
            ct += q.churn_top[l];
            sel_cells += q.selected_cells[l];
            vis_cells += q.visible_cells[l];
            layers.push(QsaLayerSummary {
                layer: l,
                kpool: self.qsa_kpool[l],
                selects: q.selects[l],
                mean_visible_pools: if n > 0.0 {
                    q.visible_pools[l] as f64 / n
                } else {
                    0.0
                },
                mean_top_pools: mean_top,
                pool_select_frac: ratio(q.top_pools[l], q.visible_pools[l]),
                churn_jaccard_dist: ratio(q.churn_replaced[l], q.churn_union[l]),
                churn_replaced_frac: ratio(q.churn_replaced[l], q.churn_top[l]),
                block_skip_frac: block_skip,
                max_visible_cells: q.max_visible_cells[l].max(0) as u64,
            });
        }
        QsaSummary {
            layers,
            churn_jaccard_dist: ratio(cr, cu),
            churn_replaced_frac_overall: ratio(cr, ct),
            block_skip_frac: (0..QSA_BLOCK_SIZES.len())
                .map(|b| one_minus_ratio(bt[b], bv[b]))
                .collect(),
            attended_frac: ratio(sel_cells, vis_cells),
        }
    }

    /// The exact byte accounting of one i8 block-summary cache over `n_cells` cached cells:
    /// per block of `blk` cells, `kv_heads · kv_head_dim` i8 values (one summary vector per KV
    /// head — a mean, or a min and a max when `min_max`, doubling it), plus `2` bytes of f16
    /// scale per block when `scaled`; against the KV cache's
    /// `n_cells · 2 (K and V) · kv_heads · kv_head_dim · kv_bytes_per_elem`.
    pub fn block_summary_bytes(
        &self,
        blk: u32,
        n_cells: u64,
        min_max: bool,
        scaled: bool,
    ) -> BlockSummaryBytes {
        let per_block = (self.kv_heads as u64)
            * (self.kv_head_dim as u64)
            * u64::from(if min_max { 2 } else { 1 })
            + u64::from(scaled) * 2;
        let n_blocks = n_cells.div_ceil(u64::from(blk));
        let kv_bytes = n_cells.saturating_mul(
            2 * (self.kv_heads as u64)
                * (self.kv_head_dim as u64)
                * u64::from(self.kv_bytes_per_elem),
        );
        let summary_bytes = n_blocks * per_block;
        BlockSummaryBytes {
            block_cells: blk,
            n_cells,
            n_blocks,
            per_block_bytes: per_block,
            summary_bytes,
            kv_bytes,
            overhead_pct: if kv_bytes == 0 {
                0.0
            } else {
                100.0 * summary_bytes as f64 / kv_bytes as f64
            },
        }
    }

    /// Per-layer `vmax` read-outs on the Q32.32 grid, as f64.
    pub fn vmax_f64(&self, layer: usize) -> (f64, f64, f64) {
        let s = 1.0 / 4294967296.0;
        (
            self.vmax.h2_q32[layer] as f64 * s,
            self.vmax.logit_q32[layer] as f64 * s,
            self.vmax.y_q32[layer] as f64 * s,
        )
    }

    /// The gate audit's worst deviation from unity, in f64 ulps of `routed_scale`, over every
    /// layer: `(layer, ulps)`, or `None` when the config does not renormalise.
    pub fn gate_worst_ulp(&self) -> Option<(usize, f64)> {
        if !self.routing_norm {
            return None;
        }
        let mut worst = (0usize, 0.0f64);
        for l in 0..self.n_layers {
            let u = self.gate.max_ulp_dev_q16[l] as f64 / 65536.0;
            if u > worst.1 {
                worst = (l, u);
            }
        }
        Some(worst)
    }

    /// Total events and violations of the `k`-ulp gate bound over every layer.
    pub fn gate_violations(&self) -> (i64, i64) {
        (
            self.gate.events.iter().sum(),
            self.gate.violations.iter().sum(),
        )
    }

    pub fn manifest_json(&self, shard_bytes: usize, shard_sha256: &[u8; 32]) -> String {
        let total_t1: i64 = self.t1.iter().flat_map(|r| r.iter()).sum();
        let total_reap: f64 = self
            .reap
            .iter()
            .flat_map(|r| r.iter())
            .map(|a| a.total_saliency(self.reap_q_shift))
            .sum();
        let total_clm_entries: usize = self
            .countlm
            .iter()
            .map(|lm| lm.nonzero_entries_sorted().len())
            .sum();
        let total_inter_edges: usize = self
            .census
            .inter_layer
            .iter()
            .map(|t| sorted_nonzero_edges(t).len())
            .sum();
        let total_intra_edges: usize = self
            .census
            .intra_layer
            .iter()
            .map(|t| sorted_nonzero_edges(t).len())
            .sum();
        let qsa = self.qsa_summary();
        let (gate_events, gate_viol) = self.gate_violations();
        let gate_worst = self
            .gate_worst_ulp()
            .map_or(String::from("null"), |(l, u)| {
                format!("{{\"layer\":{l},\"ulps\":{u:.4}}}")
            });
        let vmax_json: Vec<String> = (0..self.n_layers)
            .map(|l| {
                let (h, lg, y) = self.vmax_f64(l);
                format!("{{\"layer\":{l},\"h2\":{h:.6},\"logit\":{lg:.6},\"y\":{y:.6}}}")
            })
            .collect();
        let block_skip_json: Vec<String> = qsa
            .block_skip_frac
            .iter()
            .zip(QSA_BLOCK_SIZES)
            .map(|(&s, b)| format!("{{\"block\":{b},\"skip_frac\":{s:.6}}}"))
            .collect();
        let qsa_layers_json: Vec<String> = qsa
            .layers
            .iter()
            .map(|l| {
                let skip: Vec<String> = l
                    .block_skip_frac
                    .iter()
                    .zip(QSA_BLOCK_SIZES)
                    .map(|(&s, b)| format!("{{\"block\":{b},\"skip_frac\":{s:.6}}}"))
                    .collect();
                format!(
                    "{{\"layer\":{},\"kpool\":{},\"selects\":{},\"mean_visible_pools\":{:.3},\"mean_top_pools\":{:.3},\"pool_select_frac\":{:.6},\"churn_jaccard_dist\":{:.6},\"churn_replaced_frac\":{:.6},\"max_visible_cells\":{},\"block_skip\":[{}]}}",
                    l.layer, l.kpool, l.selects, l.mean_visible_pools, l.mean_top_pools, l.pool_select_frac, l.churn_jaccard_dist, l.churn_replaced_frac, l.max_visible_cells, skip.join(", ")
                )
            })
            .collect();
        let mut recipe = self.source_recipe.clone();
        recipe.sort_by(|a, b| a.1.cmp(&b.1));
        let recipe_json: Vec<String> = recipe
            .iter()
            .map(|(w, id)| format!("{{\"weight\":{w},\"corpus_id\":{}}}", json_escape(id)))
            .collect();

        format!(
            "{{\n  \"format\": \"WFSHRD01\",\n  \"version\": {},\n  \"weights_sha256\": {},\n  \"quant_tag\": {},\n  \"corpus_id\": {},\n  \"source_recipe\": [{}],\n  \"trajectory_count\": {},\n  \"token_count\": {},\n  \"n_layers\": {},\n  \"n_experts\": {},\n  \"top_k\": {},\n  \"hidden\": {},\n  \"act_blocks\": {},\n  \"countlm_order\": {},\n  \"routing_norm\": {},\n  \"routed_scale\": {},\n  \"kv\": {{\"heads\": {},\"head_dim\": {},\"bytes_per_elem\": {},\"indexer_top_k\": {}}},\n  \"shard_bytes\": {},\n  \"shard_sha256\": {},\n  \"summary\": {{\n    \"t1_selections\": {},\n    \"reap_total_saliency\": {:.6},\n    \"gram_pairs\": {},\n    \"countlm_entries\": {},\n    \"census_inter_edges\": {},\n    \"census_intra_edges\": {},\n    \"gate_audit\": {{\"events\": {},\"violations_k_ulp\": {},\"worst\": {}}},\n    \"vmax_per_layer\": [{}],\n    \"qsa\": {{\"churn_jaccard_dist\": {:.6},\"churn_replaced_frac\": {:.6},\"attended_frac\": {:.6},\"block_skip\":[{}],\"layers\":[{}]}}\n  }}\n}}\n",
            WFSHARD_VERSION,
            json_escape(&hex_encode(&self.weights_sha256)),
            json_escape(&self.quant_tag),
            json_escape(&self.corpus_id),
            recipe_json.join(", "),
            self.trajectory_count,
            self.token_count,
            self.n_layers,
            self.n_experts,
            self.top_k,
            self.hidden,
            self.act_blocks,
            self.countlm_order,
            self.routing_norm,
            self.routed_scale(),
            self.kv_heads,
            self.kv_head_dim,
            self.kv_bytes_per_elem,
            self.qsa_top_k,
            shard_bytes,
            json_escape(&hex_encode(shard_sha256)),
            total_t1,
            total_reap,
            self.gram.len(),
            total_clm_entries,
            total_inter_edges,
            total_intra_edges,
            gate_events,
            gate_viol,
            gate_worst,
            vmax_json.join(", "),
            qsa.churn_jaccard_dist,
            qsa.churn_replaced_frac_overall,
            qsa.attended_frac,
            block_skip_json.join(", "),
            qsa_layers_json.join(", "),
        )
    }

    pub fn save(&self, path: &str) -> Result<(usize, [u8; 32]), String> {
        let bytes = self.to_canonical_bytes();
        let sum = sha256(&bytes);
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create parent for {path}: {e}"))?;
            }
        }
        std::fs::write(path, &bytes).map_err(|e| format!("write {path}: {e}"))?;
        let manifest_path = format!("{path}.json");
        let json = self.manifest_json(bytes.len(), &sum);
        std::fs::write(&manifest_path, json).map_err(|e| format!("write {manifest_path}: {e}"))?;
        Ok((bytes.len(), sum))
    }

    pub fn load(path: &str) -> Result<FoldShard, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(&bytes)
    }

    /// Strict identity: every field of every fold, then the canonical bytes.
    pub fn verify_equal(a: &FoldShard, b: &FoldShard) -> Result<(), String> {
        a.check_compatible(b)?;
        if a.trajectory_count != b.trajectory_count || a.token_count != b.token_count {
            return Err(format!(
                "count mismatch: ({},{}) vs ({},{})",
                a.trajectory_count, a.token_count, b.trajectory_count, b.token_count
            ));
        }
        if a.corpus_id != b.corpus_id || a.source_recipe != b.source_recipe {
            return Err(format!(
                "provenance mismatch: {:?}/{:?} vs {:?}/{:?}",
                a.corpus_id, a.source_recipe, b.corpus_id, b.source_recipe
            ));
        }
        if a.t1 != b.t1 {
            return Err("Fold 1 (T1) mismatch".to_string());
        }
        if a.reap != b.reap {
            return Err("Fold 2 (REAP) mismatch".to_string());
        }
        if a.act2 != b.act2 {
            return Err("Fold 3 (ActSecondMoments) mismatch".to_string());
        }
        if a.gram != b.gram {
            return Err("Fold 4 (Gram) mismatch".to_string());
        }
        if a.vmax != b.vmax {
            return Err("Fold 7 (vmax) mismatch".to_string());
        }
        if a.gate != b.gate {
            return Err("Fold 8 (gate audit) mismatch".to_string());
        }
        if a.qsa != b.qsa {
            return Err("Fold 9 (QSA) mismatch".to_string());
        }
        Self::verify_abelian_equal(a, b)?;
        let ha = a.canonical_sha256();
        let hb = b.canonical_sha256();
        if ha != hb {
            return Err(format!(
                "canonical SHA-256 mismatch: {} vs {}",
                hex_encode(&ha),
                hex_encode(&hb)
            ));
        }
        Ok(())
    }

    /// The group identity: every ABELIAN fold (1–6, the counts of 8, every additive entry of 9)
    /// and the trajectory/token counts equal, whatever the provenance, the maxima or the
    /// canonical bytes (which encode both). This is what `mix` then `unfold` must leave
    /// bit-for-bit identical to the shard that never took part.
    pub fn verify_abelian_equal(a: &FoldShard, b: &FoldShard) -> Result<(), String> {
        a.check_compatible(b)?;
        if a.trajectory_count != b.trajectory_count || a.token_count != b.token_count {
            return Err(format!(
                "count mismatch: ({},{}) vs ({},{})",
                a.trajectory_count, a.token_count, b.trajectory_count, b.token_count
            ));
        }
        if a.t1 != b.t1 {
            return Err("Fold 1 (T1) mismatch".to_string());
        }
        if a.reap != b.reap {
            return Err("Fold 2 (REAP) mismatch".to_string());
        }
        if a.act2 != b.act2 {
            return Err("Fold 3 (ActSecondMoments) mismatch".to_string());
        }
        if a.gram != b.gram {
            return Err("Fold 4 (Gram) mismatch".to_string());
        }
        for l in 0..a.n_layers {
            if a.countlm[l].nonzero_entries_sorted() != b.countlm[l].nonzero_entries_sorted() {
                return Err(format!("Fold 5 (CountLM) mismatch at layer {l}"));
            }
            if sorted_nonzero_edges(&a.census.intra_layer[l])
                != sorted_nonzero_edges(&b.census.intra_layer[l])
            {
                return Err(format!("Fold 6 (intra census) mismatch at layer {l}"));
            }
        }
        for p in 0..a.gram.len() {
            if sorted_nonzero_edges(&a.census.inter_layer[p])
                != sorted_nonzero_edges(&b.census.inter_layer[p])
            {
                return Err(format!("Fold 6 (inter census) mismatch at pair {p}"));
            }
        }
        // fold 8's additive counts and fold 9's additive entries (never its context maximum)
        for l in 0..a.n_layers {
            if a.gate.events[l] != b.gate.events[l] || a.gate.violations[l] != b.gate.violations[l]
            {
                return Err(format!("Fold 8 (gate audit counts) mismatch at layer {l}"));
            }
            let qa = &a.qsa;
            let qb = &b.qsa;
            if (
                qa.selects[l],
                qa.visible_pools[l],
                qa.top_pools[l],
                qa.visible_cells[l],
                qa.selected_cells[l],
                qa.churn_replaced[l],
                qa.churn_union[l],
                qa.churn_pairs[l],
                qa.churn_top[l],
            ) != (
                qb.selects[l],
                qb.visible_pools[l],
                qb.top_pools[l],
                qb.visible_cells[l],
                qb.selected_cells[l],
                qb.churn_replaced[l],
                qb.churn_union[l],
                qb.churn_pairs[l],
                qb.churn_top[l],
            ) {
                return Err(format!("Fold 9 (QSA) additive mismatch at layer {l}"));
            }
            for blk in 0..QSA_BLOCK_SIZES.len() {
                if qa.blocks_visible[blk][l] != qb.blocks_visible[blk][l]
                    || qa.blocks_touched[blk][l] != qb.blocks_touched[blk][l]
                {
                    return Err(format!(
                        "Fold 9 (QSA block accounting) mismatch at layer {l}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Convert T1 / REAP saliency accumulators into integer planner traffic `[n_layers][n_experts]`
    /// for `apeiron::engine::plan_tiers`.
    pub fn tier_traffic(&self, mode: TierWeightMode) -> Vec<Vec<u64>> {
        let mut out = Vec::with_capacity(self.n_layers);
        for l in 0..self.n_layers {
            let mut row = Vec::with_capacity(self.n_experts);
            for e in 0..self.n_experts {
                let c = self.t1[l][e].max(0) as u64;
                let s = if c == 0 {
                    0u64
                } else {
                    let q16 = (self.reap[l][e].saliency_q32.max(0) >> 16) as u64;
                    q16.max(1)
                };
                let val = match mode {
                    TierWeightMode::Count => c,
                    TierWeightMode::ReapSaliency => s,
                    TierWeightMode::Hybrid { saliency_pct } => {
                        let sp = u64::from(saliency_pct.min(100));
                        let cp = 100 - sp;
                        // Scale counts into matching integer range (~2^16 per count) so pct blends cleanly.
                        let c_scaled = c.saturating_mul(65_536);
                        (s.saturating_mul(sp) + c_scaled.saturating_mul(cp)) / 100
                    }
                };
                row.push(if c > 0 { val.max(1) } else { 0 });
            }
            out.push(row);
        }
        out
    }

    /// The pruning inputs of one calibration shard: per layer the exact REAP saliency `σ_e`
    /// (Q32.32 integers), the routed counts `n_e` (fold 1 — law T over the calibration window),
    /// and the tier traffic under `mode`.
    pub fn prune_inputs(&self, mode: TierWeightMode) -> PruneInputs {
        let saliency: Vec<Vec<i128>> = self
            .reap
            .iter()
            .map(|row| row.iter().map(|r| r.saliency_q32).collect())
            .collect();
        (saliency, self.t1.clone(), self.tier_traffic(mode))
    }

    /// The per-layer carrier table for the format plan: `[f16, q8, q4, q2]` reconstruction
    /// errors in ppm (the Lloyd distortion of the layer's channel RMS; `0` for f16) and the byte
    /// size of ONE expert at each carrier with an EMPTY keep list (every chart at the carrier).
    pub fn carrier_tables(&self, moe_dff: usize, cold_bound: i64) -> Result<CarrierTables, String> {
        let cold = self.lloyd_cold_analysis(moe_dff, cold_bound)?;
        let err: Vec<Vec<i64>> = cold
            .iter()
            .map(|lc| vec![0, lc.lloyd_q8_ppm, lc.lloyd_q4_ppm, lc.lloyd_q2_ppm])
            .collect();
        let bytes = [Carrier::F16, Carrier::Q8, Carrier::Q4, Carrier::Q2]
            .map(|c| expert_plan_bytes(c, &[], self.hidden, moe_dff));
        Ok((err, bytes))
    }

    /// Run `apeiron::learn::code::lloyd::lloyd_fit` on `act2` channel RMS and
    /// `choose_expert_format` (`apeiron::engine::choose_format`, law C) weighted by REAP saliency.
    pub fn lloyd_cold_analysis(
        &self,
        moe_dff: usize,
        bound: i64,
    ) -> Result<Vec<LayerColdAnalysis>, String> {
        let mut out = Vec::with_capacity(self.n_layers);
        for l in 0..self.n_layers {
            let rms = self.act2.layer_channel_rms(l, self.act_q_shift);
            let max_r = rms.iter().cloned().fold(0.0f64, f64::max).max(1e-9);
            let scaled: Vec<i64> = rms
                .iter()
                .map(|&v| ((v / max_r) * 16_384.0).round().clamp(0.0, 16_384.0) as i64)
                .collect();
            let energy: i128 = scaled
                .iter()
                .map(|&v| i128::from(v) * i128::from(v))
                .sum::<i128>()
                .max(1);

            let rel_err = |bits: u32| -> Result<i64, String> {
                let fit = lloyd_fit(&scaled, bits, 16)
                    .map_err(|e| format!("lloyd_fit(layer {l}, bits {bits}): {e:?}"))?;
                let err2 = sse(&scaled, &fit.codebook, &fit.codes)
                    .map_err(|e| format!("lloyd sse(layer {l}, bits {bits}): {e:?}"))?;
                let ppm = ((err2 * 100_000) / energy).clamp(1, 100_000) as i64;
                Ok(ppm)
            };

            let lloyd_q8_ppm = rel_err(8)?;
            let lloyd_q4_ppm = rel_err(4)?;
            let lloyd_q2_ppm = rel_err(2)?;
            let layer_mean_rms = rms.iter().sum::<f64>() / (rms.len().max(1) as f64);

            let mut expert_carriers = Vec::with_capacity(self.n_experts);
            let mut prune_order: Vec<(usize, f64)> = Vec::with_capacity(self.n_experts);
            for e in 0..self.n_experts {
                let mean_sal = self.reap[l][e].mean_saliency(self.reap_q_shift);
                let exp_rms = self
                    .act2
                    .expert_input_rms(l, e, self.hidden, self.act_q_shift);
                let rms_ratio = if layer_mean_rms > 1e-12 && exp_rms > 0.0 {
                    (exp_rms / layer_mean_rms).clamp(0.25, 4.0)
                } else {
                    1.0
                };
                // Weight Lloyd distortion by REAP saliency and relative activation RMS.
                let weight = (mean_sal * rms_ratio * 100.0).round().max(1.0) as i64;
                let err_table = [
                    0i64,
                    (weight.saturating_mul(lloyd_q8_ppm)) / 10_000,
                    (weight.saturating_mul(lloyd_q4_ppm)) / 10_000,
                    (weight.saturating_mul(lloyd_q2_ppm)) / 10_000,
                ];
                let carrier_idx =
                    match choose_expert_format(&err_table, 2 * moe_dff, self.hidden, bound) {
                        Ok((idx, _)) => idx as u8,
                        Err(_) => 0u8, // NoAdmissibleFormat within bound -> keep widest F16
                    };
                expert_carriers.push(carrier_idx);
                prune_order.push((e, mean_sal));
            }
            // Ascending REAP mean saliency = prune lowest-impact experts first.
            prune_order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            out.push(LayerColdAnalysis {
                layer: l,
                lloyd_q8_ppm,
                lloyd_q4_ppm,
                lloyd_q2_ppm,
                expert_carriers,
                prune_order,
            });
        }
        Ok(out)
    }

    /// Top `k` co-activation neighbors per `(layer, expert)` from Fold 6 (`intra_layer`),
    /// normalized relative to the maximum co-activation weight in that layer.
    pub fn coact_top_neighbors(&self, top_n: usize) -> Vec<Vec<Vec<(u16, u32)>>> {
        let mut out = vec![vec![Vec::new(); self.n_experts]; self.n_layers];
        for (l, out_layer) in out.iter_mut().enumerate() {
            let mut adj: Vec<Vec<(u16, i64)>> = vec![Vec::new(); self.n_experts];
            let mut max_c = 1i64;
            for (&(a, b), &c) in self.census.intra_layer[l].iter() {
                if c > 0 && (a as usize) < self.n_experts && (b as usize) < self.n_experts {
                    adj[a as usize].push((b, c));
                    adj[b as usize].push((a, c));
                    if c > max_c {
                        max_c = c;
                    }
                }
            }
            for (slot, nbrs) in out_layer.iter_mut().zip(&mut adj) {
                nbrs.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
                nbrs.truncate(top_n);
                *slot = nbrs
                    .iter()
                    .map(|&(nb, c)| {
                        let w = ((c as f64 / max_c as f64) * 65_535.0)
                            .round()
                            .clamp(1.0, 65_535.0) as u32;
                        (nb, w)
                    })
                    .collect();
            }
        }
        out
    }

    /// Extract per-layer [`CountLM`] readers for routing-stream evaluation.
    pub fn countlm_readers(&self) -> Vec<crate::countlm::Reader> {
        self.countlm.iter().map(CountLM::reader).collect()
    }
}

/// How [`FoldShard::tier_traffic`] weights experts for `apeiron::engine::plan_tiers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierWeightMode {
    /// Raw selection frequency `T1`.
    Count,
    /// REAP router-gate-weighted activation norm (`Σ g_{e,t} ||y_{e,t}||_2`).
    ReapSaliency,
    /// Convex integer blend `saliency_pct %` REAP saliency + `(100 - saliency_pct) %` T1 count.
    Hybrid { saliency_pct: u32 },
}

impl TierWeightMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "count" | "t1" => Ok(Self::Count),
            "saliency" | "reap" => Ok(Self::ReapSaliency),
            _ if t.starts_with("hybrid:") => {
                let pct: u32 = t["hybrid:".len()..]
                    .parse()
                    .map_err(|_| format!("invalid hybrid weight pct: {s:?}"))?;
                if pct > 100 {
                    return Err(format!("hybrid pct {pct} > 100"));
                }
                Ok(Self::Hybrid { saliency_pct: pct })
            }
            _ => Err(format!(
                "unknown tier weight mode {s:?} (expected saliency|count|hybrid:<0..100>)"
            )),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Count => "count".to_string(),
            Self::ReapSaliency => "saliency".to_string(),
            Self::Hybrid { saliency_pct } => format!("hybrid:{saliency_pct}"),
        }
    }
}

/// Output of [`FoldShard::lloyd_cold_analysis`] for one layer.
#[derive(Clone, Debug)]
pub struct LayerColdAnalysis {
    pub layer: usize,
    pub lloyd_q8_ppm: i64,
    pub lloyd_q4_ppm: i64,
    pub lloyd_q2_ppm: i64,
    /// Recommended carrier index in `[0=f16, 1=q8, 2=q4, 3=q2]` per expert.
    pub expert_carriers: Vec<u8>,
    /// `(expert_id, mean_reap_saliency)` sorted ascending (prune weakest first).
    pub prune_order: Vec<(usize, f64)>,
}

impl LayerColdAnalysis {
    pub fn carrier_histogram(&self) -> [usize; 4] {
        let mut h = [0usize; 4];
        for &c in &self.expert_carriers {
            h[(c as usize).min(3)] += 1;
        }
        h
    }
}

// ── RIDGE LAYER-AHEAD SOLVER (CHOLESKY + EFFECTIVE RANK DIAGNOSTICS) ───────────────────────────

#[derive(Clone, Debug)]
pub struct PairFitStats {
    pub layer: usize,
    pub n: i64,
    pub nonzero_var_experts: usize,
    pub eff_rank_df: f64,
    pub min_pivot: f64,
    pub max_pivot: f64,
    pub cond_proxy: f64,
    pub max_solve_residual: f64,
}

#[derive(Clone, Debug)]
pub struct RidgeFitReport {
    pub lambda: f64,
    pub pairs: Vec<PairFitStats>,
    pub mean_eff_rank_df: f64,
    pub mean_nonzero_var: f64,
}

/// Cholesky `A = L L^T` in-place (lower triangle stored row-major in `l`) + forward/back solves.
fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(format!("cholesky non-SPD pivot at diag {i}: {sum}"));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `L L^T X = B` where `B` is `[n, k]` row-major; returns `X` `[n, k]` row-major.
fn cholesky_solve_multi(l: &[f64], b: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; n * k];
    // Forward: L y = b
    for i in 0..n {
        let diag = l[i * n + i];
        for col in 0..k {
            let mut acc = b[i * k + col];
            for j in 0..i {
                acc -= l[i * n + j] * y[j * k + col];
            }
            y[i * k + col] = acc / diag;
        }
    }
    // Backward: L^T x = y
    let mut x = vec![0.0f64; n * k];
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        for col in 0..k {
            let mut acc = y[i * k + col];
            for j in (i + 1)..n {
                acc -= l[j * n + i] * x[j * k + col];
            }
            x[i * k + col] = acc / diag;
        }
    }
    x
}

/// Effective degrees of freedom `df(λ) = tr(C (C + λI)^-1) = n - λ · tr((C + λI)^-1)`
/// computed directly from `L` via `tr(A^-1) = ||L^-1||_F^2`.
fn cholesky_effective_rank(l: &[f64], n: usize, lam: f64) -> f64 {
    let mut trace_inv = 0.0f64;
    let mut col = vec![0.0f64; n];
    for c in 0..n {
        col.fill(0.0);
        col[c] = 1.0 / l[c * n + c];
        for i in (c + 1)..n {
            let mut acc = 0.0f64;
            for k in c..i {
                acc -= l[i * n + k] * col[k];
            }
            col[i] = acc / l[i * n + i];
        }
        for &v in &col[c..] {
            trace_inv += v * v;
        }
    }
    (n as f64 - lam * trace_inv).clamp(0.0, n as f64)
}

/// Fit all `L - 1` layer-ahead ridge heads from `FoldShard::gram` in parallel using exact
/// standardized normal equations `(C_xx_std + λ I) W = C_xy_std`.
pub fn fit_route_heads(
    shard: &FoldShard,
    lambda: f64,
) -> Result<(RouteHeads, RidgeFitReport), String> {
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(format!("ridge lambda must be finite and > 0, got {lambda}"));
    }
    if shard.gram.is_empty() {
        return Err("cannot fit route heads: shard has 0 layer pairs".to_string());
    }
    let inv_q = 1.0 / ((1u64 << shard.gram_q_shift) as f64);
    let inv_q2 = inv_q * inv_q;
    let width = shard.n_experts;

    let fitted: Vec<Result<(RouteHeadsPair, PairFitStats), String>> = shard
        .gram
        .par_iter()
        .enumerate()
        .map(|(layer, g)| {
            if g.n <= 0 {
                return Err(format!("gram pair {layer} has n = {}", g.n));
            }
            let nf = g.n as f64;
            let mut mean = vec![0.0f64; width];
            let mut bias = vec![0.0f64; width];
            for i in 0..width {
                mean[i] = (g.sum_x[i] as f64) * inv_q / nf;
                bias[i] = (g.sum_y[i] as f64) * inv_q / nf;
            }

            let mut cov_xx = vec![0.0f64; width * width];
            let mut scale = vec![1e-8f64; width];
            let mut nonzero_var = 0usize;
            for i in 0..width {
                for j in i..width {
                    let raw = (g.xtx_tri[GramPair::tri_index(width, i, j)] as f64) * inv_q2;
                    let c = raw - nf * mean[i] * mean[j];
                    cov_xx[i * width + j] = c;
                    cov_xx[j * width + i] = c;
                }
                let var = (cov_xx[i * width + i] / nf).max(0.0);
                if var > 1e-12 {
                    nonzero_var += 1;
                }
                scale[i] = var.sqrt().max(1e-8);
            }

            // Standardize X columns: A[i,j] = cov_xx[i,j]/(scale[i]*scale[j]) + λ δ_ij
            let mut a_mat = vec![0.0f64; width * width];
            let mut b_mat = vec![0.0f64; width * width];
            for i in 0..width {
                for j in 0..width {
                    let mut v = cov_xx[i * width + j] / (scale[i] * scale[j]);
                    if i == j {
                        v += lambda;
                    }
                    a_mat[i * width + j] = v;
                }
                for o in 0..width {
                    let raw_xy = (g.xty[i * width + o] as f64) * inv_q2;
                    let cov_xy = raw_xy - nf * mean[i] * bias[o];
                    b_mat[i * width + o] = cov_xy / scale[i];
                }
            }

            let chol = cholesky_factor(&a_mat, width)?;
            let w_mat = cholesky_solve_multi(&chol, &b_mat, width, width);
            let eff_rank_df = cholesky_effective_rank(&chol, width, lambda);

            // Check normal-equation residual max|A W - B|
            let mut max_res = 0.0f64;
            for i in 0..width {
                for o in 0..width {
                    let mut acc = 0.0f64;
                    for k in 0..width {
                        acc += a_mat[i * width + k] * w_mat[k * width + o];
                    }
                    let res = (acc - b_mat[i * width + o]).abs();
                    if res > max_res {
                        max_res = res;
                    }
                }
            }

            let mut min_piv = f64::INFINITY;
            let mut max_piv = 0.0f64;
            for i in 0..width {
                let d = chol[i * width + i];
                let d2 = d * d;
                min_piv = min_piv.min(d2);
                max_piv = max_piv.max(d2);
            }
            let cond_proxy = if min_piv > 0.0 {
                max_piv / min_piv
            } else {
                f64::INFINITY
            };

            // Transpose W (in, out) -> row-major w[o * width + i] matching SFHEAD01 / moe.rs.
            let mut w_f32 = vec![0.0f32; width * width];
            for o in 0..width {
                for i in 0..width {
                    w_f32[o * width + i] = w_mat[i * width + o] as f32;
                }
            }

            let pair = RouteHeadsPair {
                layer,
                mean: mean.iter().map(|&v| v as f32).collect(),
                scale: scale.iter().map(|&v| v as f32).collect(),
                bias: bias.iter().map(|&v| v as f32).collect(),
                w: w_f32,
            };
            let stats = PairFitStats {
                layer,
                n: g.n,
                nonzero_var_experts: nonzero_var,
                eff_rank_df,
                min_pivot: min_piv,
                max_pivot: max_piv,
                cond_proxy,
                max_solve_residual: max_res,
            };
            Ok((pair, stats))
        })
        .collect();

    let mut pairs = Vec::with_capacity(shard.gram.len());
    let mut stats = Vec::with_capacity(shard.gram.len());
    for item in fitted {
        let (p, s) = item?;
        pairs.push(p);
        stats.push(s);
    }
    let mean_eff_rank_df =
        stats.iter().map(|s| s.eff_rank_df).sum::<f64>() / (stats.len().max(1) as f64);
    let mean_nonzero_var = stats
        .iter()
        .map(|s| s.nonzero_var_experts as f64)
        .sum::<f64>()
        / (stats.len().max(1) as f64);
    Ok((
        RouteHeads { n: width, pairs },
        RidgeFitReport {
            lambda,
            pairs: stats,
            mean_eff_rank_df,
            mean_nonzero_var,
        },
    ))
}

/// Export [`RouteHeads`] to the legacy `SFHEAD01` binary layout (`SERVEFOLD_ROUTE_HEADS`).
pub fn route_heads_to_sfhead01(heads: &RouteHeads) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.bytes(b"SFHEAD01");
    w.u32(heads.pairs.len() as u32);
    w.u32(heads.n as u32);
    for p in &heads.pairs {
        w.u32(p.layer as u32);
        for &v in &p.mean {
            w.f32(v);
        }
        for &v in &p.scale {
            w.f32(v);
        }
        for &v in &p.bias {
            w.f32(v);
        }
        for &v in &p.w {
            w.f32(v);
        }
    }
    w.buf
}

// ── COMPACT WEIGHTS-HASH-KEYED GGUF SIDECAR (.wfprof) ──────────────────────────────────────────

/// Per-layer metadata retained in [`TierTable`] for `O(E^2 + E*T)` prefill-to-decode re-planning.
#[derive(Clone, Debug)]
pub struct LayerProfileState {
    pub prior_traffic: Vec<u64>,
    pub t1_counts: Vec<u64>,
    pub reap_total: Vec<f32>,
    pub reap_mean: Vec<f32>,
    pub coact_top8: Vec<Vec<(u16, u32)>>,
}

/// Weights-hash-keyed GGUF serving sidecar (`WFPROF01`).
pub struct WfProfile {
    pub weights_sha256: [u8; 32],
    pub quant_tag: String,
    pub corpus_id: String,
    pub trajectory_count: u64,
    pub token_count: u64,
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub weight_mode: TierWeightMode,
    pub ridge_lambda: f32,
    pub heads_f16: bool,
    pub t1_counts: Vec<Vec<u64>>,
    pub reap_total: Vec<Vec<f32>>,
    pub reap_mean: Vec<Vec<f32>>,
    pub cold_carrier: Vec<Vec<u8>>,
    pub coact_top8: Vec<Vec<Vec<(u16, u32)>>>,
    pub heads: RouteHeads,
}

impl WfProfile {
    /// Construct a compact serving sidecar from a calibration [`FoldShard`].
    pub fn from_shard(
        shard: &FoldShard,
        mode: TierWeightMode,
        lambda: f64,
        heads_f16: bool,
        moe_dff: usize,
        cold_bound: i64,
    ) -> Result<(Self, RidgeFitReport, Vec<LayerColdAnalysis>), String> {
        let (mut heads, ridge_report) = fit_route_heads(shard, lambda)?;
        if heads_f16 {
            // Quantize weights through IEEE f16 round-trip at emit time so load matches predict.
            for pair in &mut heads.pairs {
                for w in &mut pair.w {
                    *w = f16_to_f32(f32_to_f16(*w));
                }
            }
        }
        let cold = shard.lloyd_cold_analysis(moe_dff.max(1), cold_bound)?;
        let coact_top8 = shard.coact_top_neighbors(8);

        let mut t1_counts = Vec::with_capacity(shard.n_layers);
        let mut reap_total = Vec::with_capacity(shard.n_layers);
        let mut reap_mean = Vec::with_capacity(shard.n_layers);
        let mut cold_carrier = Vec::with_capacity(shard.n_layers);
        for (l, lc) in cold.iter().enumerate() {
            t1_counts.push(shard.t1[l].iter().map(|&c| c.max(0) as u64).collect());
            reap_total.push(
                shard.reap[l]
                    .iter()
                    .map(|r| r.total_saliency(shard.reap_q_shift) as f32)
                    .collect(),
            );
            reap_mean.push(
                shard.reap[l]
                    .iter()
                    .map(|r| r.mean_saliency(shard.reap_q_shift) as f32)
                    .collect(),
            );
            cold_carrier.push(lc.expert_carriers.clone());
        }

        let prof = Self {
            weights_sha256: shard.weights_sha256,
            quant_tag: shard.quant_tag.clone(),
            corpus_id: shard.corpus_id.clone(),
            trajectory_count: shard.trajectory_count.max(0) as u64,
            token_count: shard.token_count.max(0) as u64,
            n_layers: shard.n_layers,
            n_experts: shard.n_experts,
            top_k: shard.top_k,
            weight_mode: mode,
            ridge_lambda: lambda as f32,
            heads_f16,
            t1_counts,
            reap_total,
            reap_mean,
            cold_carrier,
            coact_top8,
            heads,
        };
        Ok((prof, ridge_report, cold))
    }

    pub fn tier_traffic(&self, mode_override: Option<TierWeightMode>) -> Vec<Vec<u64>> {
        let mode = mode_override.unwrap_or(self.weight_mode);
        let mut out = Vec::with_capacity(self.n_layers);
        for l in 0..self.n_layers {
            let mut row = Vec::with_capacity(self.n_experts);
            for e in 0..self.n_experts {
                let c = self.t1_counts[l][e];
                if c == 0 {
                    row.push(0);
                    continue;
                }
                let s =
                    (((self.reap_total[l][e] as f64).max(0.0) * 65_536.0).round() as u64).max(1);
                let v = match mode {
                    TierWeightMode::Count => c,
                    TierWeightMode::ReapSaliency => s,
                    TierWeightMode::Hybrid { saliency_pct } => {
                        let sp = u64::from(saliency_pct.min(100));
                        let cp = 100 - sp;
                        (s.saturating_mul(sp) + c.saturating_mul(65_536).saturating_mul(cp)) / 100
                    }
                };
                row.push(v.max(1));
            }
            out.push(row);
        }
        out
    }

    pub fn layer_profile_state(
        &self,
        layer: usize,
        mode_override: Option<TierWeightMode>,
    ) -> LayerProfileState {
        let traffic = self.tier_traffic(mode_override);
        LayerProfileState {
            prior_traffic: traffic[layer].clone(),
            t1_counts: self.t1_counts[layer].clone(),
            reap_total: self.reap_total[layer].clone(),
            reap_mean: self.reap_mean[layer].clone(),
            coact_top8: self.coact_top8[layer].clone(),
        }
    }

    /// Fail-closed weights SHA-256 verification against the GGUF file on disk.
    pub fn verify_weights(&self, model_path: &str) -> Result<[u8; 32], String> {
        let actual = compute_file_sha256(model_path)?;
        if actual != self.weights_sha256 {
            return Err(format!(
                "wfprof weights_sha256 mismatch for {model_path}: sidecar expects {}, file is {} \
                 (refusing fail-closed)",
                hex_encode(&self.weights_sha256),
                hex_encode(&actual)
            ));
        }
        Ok(actual)
    }

    pub fn verify_shape(&self, layers: usize, n_experts: usize) -> Result<(), String> {
        if self.n_layers != layers || self.n_experts != n_experts {
            return Err(format!(
                "wfprof shape mismatch: sidecar is {} layers x {} experts, model is {} x {}",
                self.n_layers, self.n_experts, layers, n_experts
            ));
        }
        if self.heads.pairs.len() + 1 != layers || self.heads.n != n_experts {
            return Err(format!(
                "wfprof heads mismatch: {} pairs of {} experts vs {} layers of {}",
                self.heads.pairs.len(),
                self.heads.n,
                layers,
                n_experts
            ));
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new();
        w.bytes(WFPROF_MAGIC);
        w.u32(WFPROF_VERSION);
        w.bytes(&self.weights_sha256);
        w.str(&self.quant_tag);
        w.str(&self.corpus_id);
        w.u64(self.trajectory_count);
        w.u64(self.token_count);
        w.u32(self.n_layers as u32);
        w.u32(self.n_experts as u32);
        w.u32(self.top_k as u32);
        w.str(&self.weight_mode.label());
        w.f32(self.ridge_lambda);
        w.u8(u8::from(self.heads_f16));

        for l in 0..self.n_layers {
            for e in 0..self.n_experts {
                w.u64(self.t1_counts[l][e]);
                w.f32(self.reap_total[l][e]);
                w.f32(self.reap_mean[l][e]);
                w.u8(self.cold_carrier[l][e]);
                let nbrs = &self.coact_top8[l][e];
                w.u8(nbrs.len().min(8) as u8);
                for &(nb, wt) in nbrs.iter().take(8) {
                    w.u16(nb);
                    w.u32(wt);
                }
            }
        }

        w.u32(self.heads.pairs.len() as u32);
        w.u32(self.heads.n as u32);
        for p in &self.heads.pairs {
            w.u32(p.layer as u32);
            for &v in &p.mean {
                w.f32(v);
            }
            for &v in &p.scale {
                w.f32(v);
            }
            for &v in &p.bias {
                w.f32(v);
            }
            if self.heads_f16 {
                for &v in &p.w {
                    w.u16(f32_to_f16(v));
                }
            } else {
                for &v in &p.w {
                    w.f32(v);
                }
            }
        }

        let sum = sha256(&w.buf);
        w.bytes(&sum);
        w.buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 44 {
            return Err(format!("short wfprof: {} bytes", bytes.len()));
        }
        let payload_len = bytes.len() - 32;
        let expected_sum = &bytes[payload_len..];
        let actual_sum = sha256(&bytes[..payload_len]);
        if actual_sum != expected_sum {
            return Err(format!(
                "wfprof checksum mismatch: expected {}, got {}",
                hex_encode(expected_sum),
                hex_encode(&actual_sum)
            ));
        }
        let mut r = BinReader::new(&bytes[..payload_len]);
        if r.take(8)? != WFPROF_MAGIC {
            return Err("wrong wfprof magic (expected WFPROF01)".to_string());
        }
        let version = r.u32()?;
        if version != WFPROF_VERSION {
            return Err(format!("unsupported wfprof version {version}"));
        }
        let weights_sha256 = r.array32()?;
        let quant_tag = r.str()?;
        let corpus_id = r.str()?;
        let trajectory_count = r.u64()?;
        let token_count = r.u64()?;
        let n_layers = r.u32()? as usize;
        let n_experts = r.u32()? as usize;
        let top_k = r.u32()? as usize;
        let weight_mode = TierWeightMode::parse(&r.str()?)?;
        let ridge_lambda = r.f32()?;
        let heads_f16 = r.u8()? != 0;

        let mut t1_counts = vec![vec![0u64; n_experts]; n_layers];
        let mut reap_total = vec![vec![0f32; n_experts]; n_layers];
        let mut reap_mean = vec![vec![0f32; n_experts]; n_layers];
        let mut cold_carrier = vec![vec![0u8; n_experts]; n_layers];
        let mut coact_top8 = vec![vec![Vec::new(); n_experts]; n_layers];

        for l in 0..n_layers {
            for e in 0..n_experts {
                t1_counts[l][e] = r.u64()?;
                reap_total[l][e] = r.f32()?;
                reap_mean[l][e] = r.f32()?;
                cold_carrier[l][e] = r.u8()?;
                let n_nbrs = r.u8()? as usize;
                let mut nbrs = Vec::with_capacity(n_nbrs);
                for _ in 0..n_nbrs {
                    let nb = r.u16()?;
                    let wt = r.u32()?;
                    nbrs.push((nb, wt));
                }
                coact_top8[l][e] = nbrs;
            }
        }

        let n_heads = r.u32()? as usize;
        let head_n = r.u32()? as usize;
        if head_n != n_experts {
            return Err(format!("wfprof heads n {head_n} != n_experts {n_experts}"));
        }
        let mut pairs = Vec::with_capacity(n_heads);
        for i in 0..n_heads {
            let layer = r.u32()? as usize;
            if layer != i {
                return Err(format!("wfprof pair {i} names layer {layer}"));
            }
            let mut mean = Vec::with_capacity(head_n);
            let mut scale = Vec::with_capacity(head_n);
            let mut bias = Vec::with_capacity(head_n);
            for _ in 0..head_n {
                mean.push(r.f32()?);
            }
            for _ in 0..head_n {
                scale.push(r.f32()?);
            }
            for _ in 0..head_n {
                bias.push(r.f32()?);
            }
            let mut w_vec = Vec::with_capacity(head_n * head_n);
            if heads_f16 {
                for _ in 0..(head_n * head_n) {
                    w_vec.push(f16_to_f32(r.u16()?));
                }
            } else {
                for _ in 0..(head_n * head_n) {
                    w_vec.push(r.f32()?);
                }
            }
            pairs.push(RouteHeadsPair {
                layer,
                mean,
                scale,
                bias,
                w: w_vec,
            });
        }
        if r.remaining() != 0 {
            return Err(format!("{} trailing bytes in wfprof", r.remaining()));
        }

        Ok(Self {
            weights_sha256,
            quant_tag,
            corpus_id,
            trajectory_count,
            token_count,
            n_layers,
            n_experts,
            top_k,
            weight_mode,
            ridge_lambda,
            heads_f16,
            t1_counts,
            reap_total,
            reap_mean,
            cold_carrier,
            coact_top8,
            heads: RouteHeads { n: head_n, pairs },
        })
    }

    pub fn save(&self, path: &str) -> Result<usize, String> {
        let bytes = self.to_bytes();
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create parent for {path}: {e}"))?;
            }
        }
        std::fs::write(path, &bytes).map_err(|e| format!("write {path}: {e}"))?;
        Ok(bytes.len())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(&bytes)
    }
}

// ── PER-REQUEST PREFILL-TO-DECODE RE-PLANNER (O(E^2 + E*T)) ─────────────────────────────────────

/// Per-request prompt routing tally accumulated during a single prefill pass.
#[derive(Clone, Debug)]
pub struct PrefillRequestTally {
    pub n_layers: usize,
    pub n_experts: usize,
    pub counts: Vec<Vec<u64>>,
    pub saliency: Vec<Vec<f64>>,
}

impl PrefillRequestTally {
    pub fn new(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            counts: vec![vec![0u64; n_experts]; n_layers],
            saliency: vec![vec![0.0f64; n_experts]; n_layers],
        }
    }

    pub fn observe(&mut self, layer: usize, sel: &[ReapObservation]) {
        if layer >= self.n_layers {
            return;
        }
        for o in sel {
            if o.expert < self.n_experts {
                self.counts[layer][o.expert] += 1;
                self.saliency[layer][o.expert] += o.saliency_f64();
            }
        }
    }
}

/// Result of running [`replan_all_layers`] after prefill finishes on a prompt.
#[derive(Clone, Debug)]
pub struct ReplanResult {
    pub elapsed_us: u64,
    pub plans: Vec<Vec<u32>>,
    pub priorities: Vec<Vec<u64>>,
}

/// Re-plan one layer's hot/cold tiers & decode priority from prior profile + prompt tally
/// using `O(E^2)` co-activation affinity propagation + `apeiron::engine::plan_tiers` (`O(E log E + E*T)`).
pub fn replan_layer(
    prior_traffic: &[u64],
    prompt_counts: &[u64],
    prompt_saliency: &[f64],
    coact_top8: &[Vec<(u16, u32)>],
    bytes: &[u64],
    caps: &[u64],
    alpha: f64,
) -> Result<(Vec<u32>, Vec<u64>), String> {
    let n = prior_traffic.len();
    if prompt_counts.len() != n || bytes.len() != n {
        return Err("replan_layer length mismatch".to_string());
    }
    // Build dense O(E^2) co-activation affinity kernel over the E experts for this layer and
    // run exact O(E^2) prompt affinity propagation, keeping runtime bounded and predictable.
    let mut coact = vec![0.0f64; n * n];
    for (e, nbrs) in coact_top8.iter().enumerate().take(n) {
        coact[e * n + e] = 1.0;
        for &(nb, wt) in nbrs {
            let j = nb as usize;
            if j < n {
                coact[e * n + j] = (wt as f64) / 65_535.0;
            }
        }
    }

    let prior_sum = prior_traffic.iter().sum::<u64>().max(1) as f64;
    let prompt_sig: Vec<f64> = (0..n)
        .map(|e| {
            let sal = prompt_saliency.get(e).copied().unwrap_or(0.0);
            if sal > 0.0 {
                sal
            } else {
                prompt_counts[e] as f64
            }
        })
        .collect();
    let prompt_sum = prompt_sig.iter().sum::<f64>().max(1e-9);

    // O(E^2) affinity propagation over prompt signal
    let mut prop = vec![0.0f64; n];
    for i in 0..n {
        let pi = prompt_sig[i] / prompt_sum;
        if pi == 0.0 {
            continue;
        }
        let row = &coact[i * n..(i + 1) * n];
        for j in 0..n {
            prop[j] += pi * row[j];
        }
    }
    let prop_sum = prop.iter().sum::<f64>().max(1e-9);

    let a = alpha.clamp(0.0, 1.0);
    let mut blended = Vec::with_capacity(n);
    for e in 0..n {
        let p_prior = (prior_traffic[e] as f64) / prior_sum;
        let p_prompt = prop[e] / prop_sum;
        let score = (1.0 - a) * p_prior + a * p_prompt;
        let scaled = (score * 1_000_000.0).round() as u64;
        blended.push(scaled.max(u64::from(prior_traffic[e] > 0 || prompt_counts[e] > 0)));
    }
    let plan = plan_expert_tiers(&blended, bytes, caps)
        .map_err(|e| format!("replan plan_tiers refused: {e:?}"))?;
    Ok((plan, blended))
}

/// Re-plan all `L` layers of a model right after prefill completes (`O(L · (E^2 + E·T))`).
pub fn replan_all_layers(
    layer_states: &[Option<&LayerProfileState>],
    tally: &PrefillRequestTally,
    bytes_per_layer: &[&[u64]],
    caps_per_layer: &[[u64; 3]],
    alpha: f64,
) -> Result<ReplanResult, String> {
    let t0 = std::time::Instant::now();
    let l_count = tally.n_layers;
    let mut plans = Vec::with_capacity(l_count);
    let mut priorities = Vec::with_capacity(l_count);
    for l in 0..l_count {
        let empty_coact: Vec<Vec<(u16, u32)>> = vec![Vec::new(); tally.n_experts];
        let uniform_prior: Vec<u64> = vec![1; tally.n_experts];
        let (prior, coact) = match layer_states.get(l).and_then(|s| *s) {
            Some(st) => (st.prior_traffic.as_slice(), st.coact_top8.as_slice()),
            None => (uniform_prior.as_slice(), empty_coact.as_slice()),
        };
        let (plan, prio) = replan_layer(
            prior,
            &tally.counts[l],
            &tally.saliency[l],
            coact,
            bytes_per_layer[l],
            &caps_per_layer[l],
            alpha,
        )?;
        plans.push(plan);
        priorities.push(prio);
    }
    Ok(ReplanResult {
        elapsed_us: t0.elapsed().as_micros() as u64,
        plans,
        priorities,
    })
}

// ── GLOBAL CAPTURE, TRACE & RE-PLAN HOOKS (ZERO OVERHEAD WHEN UNARMED) ─────────────────────────

static CAPTURE_ARMED: AtomicBool = AtomicBool::new(false);
static REPLAN_TALLY_ARMED: AtomicBool = AtomicBool::new(false);
static TRACE_REC_ARMED: AtomicBool = AtomicBool::new(false);

/// Single routed token/layer observation recorded during `eval` in one real pass.
#[derive(Clone, Debug)]
pub struct EvalRouteRecord {
    pub traj_idx: usize,
    pub tok_in_traj: usize,
    pub is_decode_region: bool,
    pub layer: usize,
    /// The routed observations `(expert, gate, output norm)` of this token at this layer.
    pub sel: Vec<ReapObservation>,
    pub logits: Vec<f32>,
}

/// The previous layer's router logits and routed ids per row, for the layer-pair folds.
type PrevLayer = (usize, Vec<Vec<f64>>, Vec<Vec<usize>>);

struct CaptureSession {
    shard: FoldShard,
    prev_layer: Option<PrevLayer>,
    traj_top1_hist: Vec<Vec<u8>>,
    /// Per layer, the kept-pool set of the previous QSA selection in the current trajectory.
    qsa_prev: Vec<Option<Vec<usize>>>,
}

struct TraceRecSession {
    records: Vec<EvalRouteRecord>,
    cur_traj: usize,
    chunk_tok_base: usize,
    next_tok_base: usize,
    prompt_len: usize,
}

static CAPTURE_SINK: Mutex<Option<CaptureSession>> = Mutex::new(None);
static REPLAN_SINK: Mutex<Option<PrefillRequestTally>> = Mutex::new(None);
static TRACE_REC_SINK: Mutex<Option<TraceRecSession>> = Mutex::new(None);

#[inline]
pub fn capture_armed() -> bool {
    CAPTURE_ARMED.load(Relaxed)
}

#[inline]
pub fn replan_tally_armed() -> bool {
    REPLAN_TALLY_ARMED.load(Relaxed)
}

#[inline]
pub fn any_fold_hook_armed() -> bool {
    CAPTURE_ARMED.load(Relaxed) || REPLAN_TALLY_ARMED.load(Relaxed) || TRACE_REC_ARMED.load(Relaxed)
}

/// Begin capturing one-pass statistics into `shard`.
pub fn begin_capture_session(shard: FoldShard) {
    let n_layers = shard.n_layers;
    let mut g = CAPTURE_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *g = Some(CaptureSession {
        shard,
        prev_layer: None,
        traj_top1_hist: vec![Vec::new(); n_layers],
        qsa_prev: vec![None; n_layers],
    });
    CAPTURE_ARMED.store(true, Relaxed);
}

/// Mark the start of a new whole trajectory (resets cross-trajectory `CountLM` history, the
/// layer pair and the QSA churn window).
pub fn capture_begin_trajectory(token_len: usize) {
    let mut g = CAPTURE_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(sess) = g.as_mut() {
        sess.shard.trajectory_count += 1;
        sess.shard.token_count += token_len as i64;
        sess.prev_layer = None;
        for h in &mut sess.traj_top1_hist {
            h.clear();
        }
        for p in &mut sess.qsa_prev {
            *p = None;
        }
    }
}

/// Finish capture and return the populated [`FoldShard`].
pub fn finish_capture_session() -> Option<FoldShard> {
    CAPTURE_ARMED.store(false, Relaxed);
    let mut g = CAPTURE_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.take().map(|s| s.shard)
}

/// Arm per-request prefill routing tally before prefill starts.
pub fn begin_prefill_replan_tally(n_layers: usize, n_experts: usize) {
    let mut g = REPLAN_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *g = Some(PrefillRequestTally::new(n_layers, n_experts));
    REPLAN_TALLY_ARMED.store(true, Relaxed);
}

/// Finish prefill routing tally and return it right before decode begins.
pub fn finish_prefill_replan_tally() -> Option<PrefillRequestTally> {
    REPLAN_TALLY_ARMED.store(false, Relaxed);
    let mut g = REPLAN_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.take()
}

/// Arm lightweight held-out trajectory trace capture (used by `fold-profile eval`).
pub fn begin_trace_capture() {
    let mut g = TRACE_REC_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *g = Some(TraceRecSession {
        records: Vec::new(),
        cur_traj: 0,
        chunk_tok_base: 0,
        next_tok_base: 0,
        prompt_len: 0,
    });
    TRACE_REC_ARMED.store(true, Relaxed);
}

pub fn trace_capture_begin_trajectory(traj_idx: usize, prompt_len: usize) {
    let mut g = TRACE_REC_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(s) = g.as_mut() {
        s.cur_traj = traj_idx;
        s.chunk_tok_base = 0;
        s.next_tok_base = 0;
        s.prompt_len = prompt_len;
    }
}

pub fn finish_trace_capture() -> Vec<EvalRouteRecord> {
    TRACE_REC_ARMED.store(false, Relaxed);
    let mut g = TRACE_REC_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.take().map(|s| s.records).unwrap_or_default()
}

/// Called from `cpu_ffn_next` and `cpu_ffn_rows` once per layer step (or super-chunk).
/// `sels[row]` carries the routed [`ReapObservation`]s of that row at this layer.
pub(crate) fn record_moe_step(
    layer: usize,
    rows: &[&[f64]],
    logits: &[&[f64]],
    sels: &[&[ReapObservation]],
) {
    if !any_fold_hook_armed() {
        return;
    }

    if REPLAN_TALLY_ARMED.load(Relaxed) {
        let mut g = REPLAN_SINK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tally) = g.as_mut() {
            for sel in sels {
                tally.observe(layer, sel);
            }
        }
    }

    if TRACE_REC_ARMED.load(Relaxed) {
        let mut g = TRACE_REC_SINK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(s) = g.as_mut() {
            if layer == 0 {
                s.chunk_tok_base = s.next_tok_base;
                s.next_tok_base += sels.len();
            }
            for (row_idx, (lgt, sel)) in logits.iter().zip(sels).enumerate() {
                let tok_in_traj = s.chunk_tok_base + row_idx;
                let is_decode_region = tok_in_traj >= s.prompt_len;
                s.records.push(EvalRouteRecord {
                    traj_idx: s.cur_traj,
                    tok_in_traj,
                    is_decode_region,
                    layer,
                    sel: sel.to_vec(),
                    logits: lgt.iter().map(|&v| v as f32).collect(),
                });
            }
        }
    }

    if CAPTURE_ARMED.load(Relaxed) {
        let mut g = CAPTURE_SINK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sess) = g.as_mut() else {
            return;
        };
        let CaptureSession {
            shard,
            prev_layer,
            traj_top1_hist,
            ..
        } = sess;
        if layer >= shard.n_layers {
            return;
        }
        let act_scale = (1u64 << shard.act_q_shift) as f64;
        let n_rows = rows.len();
        // fold 8: the router's f64 gate sum against the renormalisation target
        let routed_scale = shard.routed_scale() as f64;
        let ulp_unit = routed_scale.abs() * f64::EPSILON;

        let mut cur_logits: Vec<Vec<f64>> = Vec::with_capacity(n_rows);
        let mut cur_ids: Vec<Vec<usize>> = Vec::with_capacity(n_rows);

        for ((h2, lgt), sel) in rows.iter().zip(logits).zip(sels) {
            // Fold 3: layer activation second moments; Fold 7: vmax of the MoE input
            shard.act2.layer_n[layer] += 1;
            let mut block_sums = vec![0i128; shard.act_blocks];
            let mut vmax_h2: i64 = 0;
            {
                let layer_acc = &mut shard.act2.layer_sum_x2_q24[layer];
                for (j, &xv) in h2.iter().take(shard.hidden).enumerate() {
                    let q = ((xv * xv) * act_scale).round() as i128;
                    layer_acc[j] += q;
                    let b = j / DEFAULT_ACT_BLOCK_WIDTH;
                    if b < block_sums.len() {
                        block_sums[b] += q;
                    }
                    let aq = q32_word(xv.abs());
                    if aq > vmax_h2 {
                        vmax_h2 = aq;
                    }
                }
            }
            if i128::from(vmax_h2) > shard.vmax.h2_q32[layer] {
                shard.vmax.h2_q32[layer] = i128::from(vmax_h2);
            }
            let mut vmax_lg: i64 = 0;
            for &lv in lgt.iter().take(shard.n_experts) {
                let aq = q32_word(lv.abs());
                if aq > vmax_lg {
                    vmax_lg = aq;
                }
            }
            if i128::from(vmax_lg) > shard.vmax.logit_q32[layer] {
                shard.vmax.logit_q32[layer] = i128::from(vmax_lg);
            }

            // Fold 8: |Σ_j w_j − routed_scale| in f64 ulps of routed_scale (Q16.16), the
            // renormalised top-k's deviation from unity — only when the config renormalises
            if shard.routing_norm {
                let sum_w: f64 = sel.iter().map(|o| o.gate_f64_exact()).sum();
                let ulps = if ulp_unit > 0.0 {
                    (sum_w - routed_scale).abs() / ulp_unit
                } else {
                    0.0
                };
                let q16 = (ulps * 65_536.0).round().max(0.0) as i128;
                shard.gate.events[layer] += 1;
                if q16 > shard.gate.max_ulp_dev_q16[layer] {
                    shard.gate.max_ulp_dev_q16[layer] = q16;
                }
                if ulps > shard.top_k as f64 {
                    shard.gate.violations[layer] += 1;
                }
            }

            // Fold 1 (T1), Fold 2 (REAP), Fold 3 (per-expert blocks), Fold 5 (CountLM),
            // Fold 6 (intra), Fold 7 (vmax of the expert outputs)
            for o in *sel {
                let e = o.expert;
                if e < shard.n_experts {
                    shard.t1[layer][e] += 1;
                    shard.reap[layer][e].observe(o);
                    if i128::from(o.max_abs_y_q32) > shard.vmax.y_q32[layer] {
                        shard.vmax.y_q32[layer] = i128::from(o.max_abs_y_q32);
                    }

                    shard.act2.expert_n[layer][e] += 1;
                    let eblk = &mut shard.act2.expert_block_x2_q24[layer][e];
                    for (b, &bs) in block_sums.iter().enumerate() {
                        eblk[b] += bs;
                    }
                    if e < 256 {
                        shard.countlm[layer].observe(&traj_top1_hist[layer], e as u8);
                    }
                }
            }

            if let Some(top1) = sel.first() {
                if top1.expert < 256 {
                    let h = &mut traj_top1_hist[layer];
                    h.push(top1.expert as u8);
                    if h.len() > shard.countlm_order {
                        h.remove(0);
                    }
                }
            }

            // Fold 6: intra-layer unordered co-activation pairs (a < b)
            for i in 0..sel.len() {
                let a = sel[i].expert;
                for j in (i + 1)..sel.len() {
                    let b = sel[j].expert;
                    if a != b {
                        let pair = if a < b {
                            (a as u16, b as u16)
                        } else {
                            (b as u16, a as u16)
                        };
                        shard.census.intra_layer[layer].add(pair, 1);
                    }
                }
            }

            cur_logits.push(lgt.to_vec());
            cur_ids.push(sel.iter().map(|o| o.expert).collect());
        }

        // Pair with layer - 1 for Fold 4 (Gram) and Fold 6 (inter-layer census)
        if layer > 0 {
            if let Some((prev_l, prev_logits, prev_ids)) = prev_layer.take() {
                if prev_l + 1 == layer && prev_logits.len() == n_rows {
                    let pair_idx = layer - 1;
                    for r in 0..n_rows {
                        shard.gram[pair_idx].observe(
                            &prev_logits[r],
                            &cur_logits[r],
                            shard.gram_q_shift,
                        );
                        for &ea in &prev_ids[r] {
                            for &eb in &cur_ids[r] {
                                shard.census.inter_layer[pair_idx].add((ea as u16, eb as u16), 1);
                            }
                        }
                    }
                }
            }
        }
        if layer + 1 < shard.n_layers {
            *prev_layer = Some((layer, cur_logits, cur_ids));
        } else {
            *prev_layer = None;
        }
    }
}

/// Called from the QSA selection sites with the kept POOLS (indices of the complete pools the
/// top-k kept) of attention `layer` at cache position `pos` (`pos + 1` cells visible), `kpool`
/// cells per pool. Folds 9: what was kept, the churn against the previous step of the same
/// trajectory, and the block-64 / block-256 accounting of the attended cells. A no-op unless
/// a capture session is armed.
pub(crate) fn record_qsa_select(layer: usize, pos: usize, kpool: usize, kept_pools: &[usize]) {
    if !CAPTURE_ARMED.load(Relaxed) {
        return;
    }
    let mut g = CAPTURE_SINK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sess) = g.as_mut() else {
        return;
    };
    if layer >= sess.shard.n_layers || kpool == 0 {
        return;
    }
    let n = pos + 1;
    let n_pool = n / kpool;
    let q = &mut sess.shard.qsa;
    q.selects[layer] += 1;
    q.visible_pools[layer] += i128::from(n_pool as u64);
    q.top_pools[layer] += i128::from(kept_pools.len() as u64);
    q.visible_cells[layer] += i128::from(n as u64);
    q.selected_cells[layer] += i128::from((kept_pools.len() * kpool + (n - n_pool * kpool)) as u64);
    if i128::from(n as u64) > q.max_visible_cells[layer] {
        q.max_visible_cells[layer] = i128::from(n as u64);
    }

    // churn against the previous selection of this layer in this trajectory
    let mut kept: Vec<usize> = kept_pools.to_vec();
    kept.sort_unstable();
    kept.dedup();
    if let Some(prev) = sess.qsa_prev[layer].take() {
        let (mut replaced, mut union) = (0usize, 0usize);
        let (mut i, mut j) = (0usize, 0usize);
        while i < prev.len() || j < kept.len() {
            match (prev.get(i), kept.get(j)) {
                (Some(&a), Some(&b)) if a == b => {
                    union += 1;
                    i += 1;
                    j += 1;
                }
                (Some(&a), Some(&b)) if a < b => {
                    union += 1;
                    i += 1;
                }
                (Some(_), Some(_)) => {
                    union += 1;
                    replaced += 1;
                    j += 1;
                }
                (Some(_), None) => {
                    union += 1;
                    i += 1;
                }
                (None, Some(_)) => {
                    union += 1;
                    replaced += 1;
                    j += 1;
                }
                (None, None) => break,
            }
        }
        q.churn_replaced[layer] += i128::from(replaced as u64);
        q.churn_union[layer] += i128::from(union as u64);
        q.churn_top[layer] += i128::from(kept.len() as u64);
        q.churn_pairs[layer] += 1;
    }
    sess.qsa_prev[layer] = Some(kept);

    // block accounting: a block of B cells is touched when any attended cell lies in it
    for (b, &blk) in QSA_BLOCK_SIZES.iter().enumerate() {
        let blk = blk as usize;
        let n_blocks = n.div_ceil(blk);
        let mut touched = vec![false; n_blocks];
        let mut mark = |cell: usize| {
            if let Some(t) = touched.get_mut(cell / blk) {
                *t = true;
            }
        };
        for &p in kept_pools {
            for cell in p * kpool..(p + 1) * kpool {
                mark(cell);
            }
        }
        for cell in n_pool * kpool..n {
            mark(cell);
        }
        q.blocks_visible[b][layer] += i128::from(n_blocks as u64);
        q.blocks_touched[b][layer] += i128::from(touched.iter().filter(|&&t| t).count() as u64);
    }
}

/// Env helpers for serving integration.
pub fn profile_path_from_env() -> Option<String> {
    let v = std::env::var("SERVEFOLD_PROFILE").ok()?;
    let t = v.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

pub fn tier_weight_mode_from_env() -> Option<TierWeightMode> {
    let v = std::env::var("SERVEFOLD_TIER_WEIGHT").ok()?;
    let t = v.trim();
    if t.is_empty() {
        None
    } else {
        Some(TierWeightMode::parse(t).unwrap_or_else(|e| panic!("SERVEFOLD_TIER_WEIGHT={v}: {e}")))
    }
}

pub fn replan_enabled_from_env() -> bool {
    std::env::var("SERVEFOLD_REPLAN").is_ok_and(|v| v.trim() == "1")
}

pub fn replan_alpha_from_env() -> f64 {
    match std::env::var("SERVEFOLD_REPLAN_ALPHA") {
        Err(_) => 0.5,
        Ok(v) if v.trim().is_empty() => 0.5,
        Ok(v) => v
            .trim()
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("SERVEFOLD_REPLAN_ALPHA={v}: not a float"))
            .clamp(0.0, 1.0),
    }
}

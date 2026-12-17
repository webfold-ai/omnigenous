//! **THE QSA SUMMARY-FIELD HARNESS** — a measuring instrument for the Qwen4 sparse-attention
//! (QSA) layers, not part of the serving path.
//!
//! It captures, per QSA layer and position, the query (pre- and post-RoPE), the key (pre- and
//! post-RoPE), the value, the attention output and the native indexer query/keys, then scores
//! three bounded readouts against the exact softmax:
//!
//! * `full`   — softmax over every captured key (the ground truth);
//! * `field`  — an exact window plus mass-weighted centroid wells built pre-RoPE, each attended
//!              with the additive bias `log M` and rotated to one fixed frame position, plus
//!              indexer-retrieved exact spill pairs for the tokens a gate flags;
//! * `linear` — the exact window plus a decayed linear state readout `S_t q_t`,
//!              `S_t = sum_i gamma^(t-i) v_i k_i^T`, injected with the mass term `log sum gamma^(t-i)`.
//!
//! Nothing here is trained, merged or served. The hook is one relaxed atomic load when the
//! harness is off, so the serving path is unchanged.

use super::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

// ── the capture hooks ─────────────────────────────────────────────────────────────────────────

static CAPTURE_ON: AtomicBool = AtomicBool::new(false);

/// True while a capture is open. One relaxed load per attention layer when off.
#[inline]
pub fn capture_on() -> bool {
    CAPTURE_ON.load(Ordering::Relaxed)
}

/// One attention layer's per-position record.
#[derive(Clone, Debug)]
pub struct AttnObs {
    pub layer: usize,
    pub pos: usize,
    /// `nh * hd`, pre-RoPE (after the per-head q norm).
    pub q_pre: Vec<f64>,
    /// `nh * hd`, post-RoPE as the model sees it.
    pub q: Vec<f64>,
    /// `nkv * hd`, pre-RoPE (after the per-head k norm).
    pub k_pre: Vec<f64>,
    /// `nkv * hd`, post-RoPE.
    pub k: Vec<f64>,
    /// `nkv * hd`.
    pub v: Vec<f64>,
    /// `nh * hd`, the raw output-gate logits (empty when the model has no attention gate).
    pub gate: Vec<f64>,
    /// `nh * hd`, the attention readout BEFORE the output gate and BEFORE `o_proj`.
    pub out: Vec<f64>,
    /// The native indexer's selected cache positions, ascending (`None` for a dense layer).
    pub sel: Option<Vec<usize>>,
}

/// The native indexer's own query and raw keys at one position.
#[derive(Clone, Debug)]
pub struct IdxObs {
    pub layer: usize,
    pub pos: usize,
    /// `idx_heads * idx_dim`, post-RoPE.
    pub q: Vec<f64>,
    /// `(pos + 1) * idx_dim`, the raw key cache INCLUDING this token.
    pub k_raw: Vec<f64>,
    pub kept_pools: Vec<usize>,
    pub sel: Vec<usize>,
}

thread_local! {
    static ATTN: RefCell<Vec<AttnObs>> = const { RefCell::new(Vec::new()) };
    static IDX: RefCell<Vec<IdxObs>> = const { RefCell::new(Vec::new()) };
}

/// Start collecting this decode step's records.
pub fn begin_capture() {
    ATTN.with(|v| v.borrow_mut().clear());
    IDX.with(|v| v.borrow_mut().clear());
    CAPTURE_ON.store(true, Ordering::Relaxed);
}

/// Stop collecting and return this step's records.
pub fn end_capture() -> (Vec<AttnObs>, Vec<IdxObs>) {
    CAPTURE_ON.store(false, Ordering::Relaxed);
    (
        ATTN.with(|v| std::mem::take(&mut *v.borrow_mut())),
        IDX.with(|v| std::mem::take(&mut *v.borrow_mut())),
    )
}

/// Called by [`attn_step`] after the attention readout, before the output gate and `o_proj`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_attn(
    layer: usize,
    pos: usize,
    q_pre: &[f64],
    q: &[f64],
    k_pre: &[f64],
    k: &[f64],
    v: &[f64],
    gate: &[f64],
    out: &[f64],
    sel: Option<&[usize]>,
) {
    if !capture_on() {
        return;
    }
    ATTN.with(|c| {
        c.borrow_mut().push(AttnObs {
            layer,
            pos,
            q_pre: q_pre.to_vec(),
            q: q.to_vec(),
            k_pre: k_pre.to_vec(),
            k: k.to_vec(),
            v: v.to_vec(),
            gate: gate.to_vec(),
            out: out.to_vec(),
            sel: sel.map(|s| s.to_vec()),
        })
    });
}

/// Called by the qwen4 forward after the indexer selection: the indexer query is recomputed from
/// the same block input with the same walk [`qsa_select_pools`] uses (documented mirror).
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_idx(
    layer: usize,
    pos: usize,
    mixed: &[f64],
    idx_k: &[f64],
    ix: &IdxW,
    c: &Config,
    kept_pools: &[usize],
    sel: &[usize],
) {
    if !capture_on() {
        return;
    }
    let d = ix.k_norm.len();
    let mut q = super::matvec::cpu_matvec(&ix.q, mixed);
    for qh in q.chunks_mut(d) {
        let ss: f64 = qh.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / d as f64 + c.eps as f64).sqrt();
        for (v, g) in qh.iter_mut().zip(&ix.q_norm) {
            *v *= inv * *g as f64;
        }
        super::hybrid::rope_partial(qh, c.rope_dims, c.theta, pos);
    }
    IDX.with(|v| {
        v.borrow_mut().push(IdxObs {
            layer,
            pos,
            q,
            k_raw: idx_k.to_vec(),
            kept_pools: kept_pools.to_vec(),
            sel: sel.to_vec(),
        })
    });
}

// ── the manifest ─────────────────────────────────────────────────────────────────────────────

fn d_window() -> usize {
    2048
}
fn d_budgets() -> Vec<usize> {
    vec![64, 256]
}
fn d_gammas() -> Vec<f64> {
    vec![1.0, 0.999]
}
fn d_gates() -> Vec<String> {
    vec![
        "none".into(),
        "residual".into(),
        "surprisal".into(),
        "random".into(),
    ]
}
fn d_seed() -> u64 {
    0x5157_0000_0000_0001
}
fn d_depths() -> Vec<f64> {
    vec![0.15, 0.35, 0.55, 0.75, 0.9]
}
fn d_needles() -> usize {
    3
}
fn d_stride() -> usize {
    64
}
fn d_spill() -> f64 {
    0.01
}
fn d_rank() -> usize {
    64
}
fn d_len() -> Vec<usize> {
    vec![8192, 16384, 32768]
}
fn d_carrier() -> String {
    "f32".into()
}
fn d_corpus_bytes() -> usize {
    1 << 20
}
fn d_gate_span() -> usize {
    4096
}

/// The frozen experiment definition. Every field that changes a number is hashed into the
/// manifest digest written beside the rows.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    /// The Qwen4 GGUF to read.
    pub model: String,
    /// The weight chart to load: `f32` (small models only) or `q4` (the packed row chart).
    #[serde(default = "d_carrier")]
    pub carrier: String,
    /// Expected byte size of each checkpoint shard, in shard order. Empty = no size check.
    #[serde(default)]
    pub model_bytes: Vec<u64>,
    /// Expected sha256 of each checkpoint shard, in shard order. Empty = no checkpoint check;
    /// the run refuses on any mismatch.
    #[serde(default)]
    pub model_sha256: Vec<String>,
    /// A UTF-8 corpus slice. `None` builds a synthetic token stream (the QSA fixture smoke run).
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default = "d_len")]
    pub lengths: Vec<usize>,
    #[serde(default = "d_window")]
    pub window: usize,
    #[serde(default = "d_budgets")]
    pub well_budgets: Vec<usize>,
    #[serde(default = "d_gammas")]
    pub gammas: Vec<f64>,
    #[serde(default = "d_gates")]
    pub spill_gates: Vec<String>,
    #[serde(default = "d_seed")]
    pub seed: u64,
    #[serde(default = "d_depths")]
    pub depths: Vec<f64>,
    #[serde(default = "d_needles")]
    pub needles_per_class: usize,
    /// Measure every `measure_stride` positions (plus the last).
    #[serde(default = "d_stride")]
    pub measure_stride: usize,
    /// Fraction of the pre-window positions a spill gate flags.
    #[serde(default = "d_spill")]
    pub spill_rate: f64,
    /// Rank of the residual gate's truncated key second-moment projector.
    #[serde(default = "d_rank")]
    pub residual_rank: usize,
    /// Byte offset and length of the held-out corpus slice (frozen in the manifest digest).
    #[serde(default)]
    pub corpus_offset: u64,
    #[serde(default = "d_corpus_bytes")]
    pub corpus_bytes: usize,
    /// The most recent pre-window tokens the spill gates score (a bounded gate span).
    #[serde(default = "d_gate_span")]
    pub gate_span: usize,
    /// Run the end-to-end needle/aggregation questions (needs a tokenizer-bearing checkpoint).
    #[serde(default)]
    pub end_to_end: bool,
    /// Prefill the document in chunks of this width instead of one decode step per token.
    /// Surprisal needs per-token logits, which the chunked path returns only for its last row,
    /// so the surprisal gate falls back to zero at prefilled positions.
    #[serde(default)]
    pub prefill_chunk: Option<usize>,
    /// Run the model on its dense attention path. The `full` arm is then the model's own readout
    /// and `full_vs_model` is the capture-precision check; on the QSA path it measures the
    /// sparse-vs-dense gap instead.
    #[serde(default)]
    pub dense_attn: bool,
    /// Cap on decoded tokens (the smoke run).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub label: Option<String>,
}

// ── deterministic RNG and hashing ────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_tokens(t: &[usize]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in t {
        for b in (x as u64).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The canonical digest: every field that changes a number, EXCEPT the model and corpus paths
/// (a path is where the file is, not part of the experiment) and the label. `manifest.example.json`
/// with placeholders therefore hashes the same as a real run's manifest.
fn digest_manifest(mf: &Manifest, token_hashes: &[(usize, u64)]) -> u64 {
    let bits = |xs: &[f64]| {
        xs.iter()
            .map(|x| format!("{:016x}", x.to_bits()))
            .collect::<Vec<_>>()
            .join(",")
    };
    let nums = |xs: &[usize]| {
        xs.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut s = String::from("qsa-field-v1");
    s.push_str(&format!(";carrier={}", mf.carrier));
    s.push_str(&format!(";lengths={}", nums(&mf.lengths)));
    s.push_str(&format!(";window={}", mf.window));
    s.push_str(&format!(";budgets={}", nums(&mf.well_budgets)));
    s.push_str(&format!(";gammas={}", bits(&mf.gammas)));
    s.push_str(&format!(";gates={}", mf.spill_gates.join(",")));
    s.push_str(&format!(";seed={}", mf.seed));
    s.push_str(&format!(";depths={}", bits(&mf.depths)));
    s.push_str(&format!(";needles={}", mf.needles_per_class));
    s.push_str(&format!(";stride={}", mf.measure_stride));
    s.push_str(&format!(";spill_rate={:016x}", mf.spill_rate.to_bits()));
    s.push_str(&format!(";rank={}", mf.residual_rank));
    s.push_str(&format!(";corpus_offset={}", mf.corpus_offset));
    s.push_str(&format!(";corpus_bytes={}", mf.corpus_bytes));
    s.push_str(&format!(";gate_span={}", mf.gate_span));
    s.push_str(&format!(";end_to_end={}", mf.end_to_end));
    s.push_str(&format!(";dense_attn={}", mf.dense_attn));
    s.push_str(&format!(
        ";prefill_chunk={}",
        mf.prefill_chunk
            .map(|x| x.to_string())
            .unwrap_or_else(|| "-".into())
    ));
    s.push_str(&format!(
        ";max_tokens={}",
        mf.max_tokens
            .map(|x| x.to_string())
            .unwrap_or_else(|| "-".into())
    ));
    s.push_str(&format!(
        ";model_bytes={}",
        mf.model_bytes
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    ));
    s.push_str(&format!(";model_sha256={}", mf.model_sha256.join(",")));
    fnv1a(s.as_bytes()) ^ token_hashes.iter().fold(0u64, |a, (_, h)| a ^ h)
}

// ── SHA-256, for the checkpoint check ──────────────────────────────────────────────────────

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buflen: usize,
    len: u64,
}

impl Sha256 {
    fn new() -> Sha256 {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buflen: 0,
            len: 0,
        }
    }

    fn compress(&mut self, block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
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
        for (slot, x) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(x);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.buflen > 0 {
            let take = (64 - self.buflen).min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if self.buflen == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buflen = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            self.compress(block);
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buflen = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.len.wrapping_mul(8);
        let mut pad = vec![0x80u8];
        while (self.buflen + pad.len()) % 64 != 56 {
            pad.push(0);
        }
        pad.extend_from_slice(&bits.to_be_bytes());
        self.update(&pad);
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn sha256_file(path: &std::path::Path) -> Result<[u8; 32], String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

/// The shard paths of a split GGUF named by its first shard
/// (`...-00001-of-00002.gguf`); a single file is its own one shard.
fn checkpoint_shards(model: &str) -> Vec<std::path::PathBuf> {
    let p = std::path::Path::new(model);
    let name = match p.file_name().and_then(|s| s.to_str()) {
        Some(s) => s,
        None => return vec![p.to_path_buf()],
    };
    if let Some(i) = name.find("-00001-of-") {
        let prefix = &name[..i];
        let rest = &name[i + "-00001-of-".len()..];
        if let Some(total) = rest.split('.').next().and_then(|t| t.parse::<usize>().ok()) {
            let dir = p.parent().unwrap_or(std::path::Path::new("."));
            return (1..=total)
                .map(|s| dir.join(format!("{prefix}-{s:05}-of-{total:05}.gguf")))
                .collect();
        }
    }
    vec![p.to_path_buf()]
}

/// Verify every checkpoint shard against the manifest before any work. A byte-flipped
/// checkpoint is refused, not run to completion.
fn verify_checkpoint(mf: &Manifest) -> Result<(), String> {
    if mf.model_sha256.is_empty() {
        eprintln!(
            "[qsa-field] no checkpoint hashes in the manifest; skipping the checkpoint check"
        );
        return Ok(());
    }
    let shards = checkpoint_shards(&mf.model);
    if shards.len() != mf.model_sha256.len() {
        return Err(format!(
            "manifest lists {} checkpoint hashes but the file name names {} shards",
            mf.model_sha256.len(),
            shards.len()
        ));
    }
    for (i, path) in shards.iter().enumerate() {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("checkpoint shard {}: {e}", path.display()))?;
        if let Some(&want) = mf.model_bytes.get(i) {
            if meta.len() != want {
                return Err(format!(
                    "checkpoint shard {}: {} bytes, manifest says {want}",
                    path.display(),
                    meta.len()
                ));
            }
        }
        let got = sha256_file(path)?;
        let hex: String = got.iter().map(|b| format!("{b:02x}")).collect();
        if !hex.eq_ignore_ascii_case(&mf.model_sha256[i]) {
            return Err(format!(
                "checkpoint shard {}: sha256 {hex}, manifest says {}",
                path.display(),
                mf.model_sha256[i]
            ));
        }
        eprintln!(
            "[qsa-field] checkpoint shard {} verified: {} bytes, sha256 {hex}",
            i + 1,
            meta.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod sha_tests {
    use super::Sha256;
    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }
    #[test]
    fn manifest_digest_is_path_free_and_matches_the_frozen_rule() {
        let mf = super::Manifest {
            model: "/one/place.gguf".into(),
            carrier: "q4".into(),
            model_bytes: vec![23664328800, 11520258240],
            model_sha256: vec![
                "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433".into(),
                "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4".into(),
            ],
            corpus: Some("/some/corpus.txt".into()),
            lengths: vec![8192],
            window: 2048,
            well_budgets: vec![64, 256],
            gammas: vec![1.0, 0.999],
            spill_gates: vec!["none".into(), "residual".into(), "surprisal".into(), "random".into()],
            seed: 5945630047515602945,
            depths: vec![0.15, 0.35, 0.55, 0.75, 0.9],
            needles_per_class: 3,
            measure_stride: 1024,
            spill_rate: 0.01,
            residual_rank: 64,
            corpus_offset: 200000000,
            corpus_bytes: 1048576,
            gate_span: 4096,
            end_to_end: true,
            dense_attn: false,
            prefill_chunk: Some(64),
            max_tokens: None,
            label: Some("a label".into()),
        };
        let tok = [(8192usize, 782347376349191723u64)];
        let d = super::digest_manifest(&mf, &tok);
        let mut moved = mf.clone();
        moved.model = "/another/place.gguf".into();
        moved.corpus = None;
        moved.label = None;
        assert_eq!(d, super::digest_manifest(&moved, &tok), "a path is not part of the experiment");
        assert_eq!(d, 985514948261620671, "the frozen canonical digest");
    }

    #[test]
    fn sha256_known_vectors() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex(h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(Sha256::new().finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}

// ── small dense math ────────────────────────────────────────────────────────────────────────

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let mut mx = f64::NEG_INFINITY;
    for &x in logits {
        if x > mx {
            mx = x;
        }
    }
    let mut e: Vec<f64> = logits.iter().map(|x| (x - mx).exp()).collect();
    let z: f64 = e.iter().sum();
    if z > 0.0 {
        for x in e.iter_mut() {
            *x /= z;
        }
    }
    e
}

fn log_softmax_at(logits: &[f64], t: usize) -> f64 {
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = logits.iter().map(|x| (x - mx).exp()).sum();
    logits[t] - mx - z.ln()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return if aa == bb { 1.0 } else { 0.0 };
    }
    ab / (aa.sqrt() * bb.sqrt())
}

fn rms_diff(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64).sqrt()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Symmetric Jacobi eigen-decomposition. Returns `(eigenvalues, eigenvectors)` with the
/// eigenvectors as columns. Small `n` (the head width) only.
fn sym_eig(input: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = input.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                let phi = 0.5 * (aqq - app) / apq;
                let t = if phi >= 0.0 {
                    1.0 / (phi + (1.0 + phi * phi).sqrt())
                } else {
                    -1.0 / (-phi + (1.0 + phi * phi).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let vals = (0..n).map(|i| a[i * n + i]).collect();
    let vecs = (0..n)
        .map(|j| (0..n).map(|i| v[i * n + j]).collect())
        .collect();
    (vals, vecs)
}

// ── the per-layer history ───────────────────────────────────────────────────────────────────

#[derive(Default)]
struct Hist {
    /// post-RoPE keys, `[pos][nkv * hd]`
    k: Vec<Vec<f64>>,
    /// pre-RoPE keys, `[pos][nkv * hd]`
    kp: Vec<Vec<f64>>,
    /// values, `[pos][nkv * hd]`
    v: Vec<Vec<f64>>,
}

/// One output row. Every length is its own row; nothing is averaged across needle classes.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Row {
    pub length: usize,
    pub layer: usize,
    pub arm: String,
    pub wells: usize,
    pub gate: String,
    pub gamma: f64,
    pub positions: usize,
    /// Mean over measured positions and query heads of `1 - cos(arm, full)`.
    pub cos_div: f64,
    /// Mean over measured positions and query heads of the RMS difference.
    pub rms_div: f64,
    /// Max |full - the model's own readout| over the same set (the ground-truth check).
    pub full_vs_model: f64,
    pub window_bytes: u64,
    pub well_bytes: u64,
    pub state_bytes: u64,
    /// The spill store, counted separately and never folded into the resident bytes.
    pub spill_bytes: u64,
}

struct Acc {
    cos: f64,
    rms: f64,
    n: usize,
    full_model: f64,
    spill: u64,
}

impl Acc {
    fn new() -> Acc {
        Acc {
            cos: 0.0,
            rms: 0.0,
            n: 0,
            full_model: 0.0,
            spill: 0,
        }
    }
    fn add(&mut self, a: &[f64], b: &[f64], model: &[f64]) {
        self.cos += 1.0 - cosine(a, b);
        self.rms += rms_diff(a, b);
        self.full_model = self.full_model.max(max_abs_diff(b, model));
        self.n += 1;
    }
    fn row(
        &self,
        length: usize,
        layer: usize,
        arm: &str,
        wells: usize,
        gate: &str,
        gamma: f64,
        mem: (u64, u64, u64),
    ) -> Row {
        let n = self.n.max(1) as f64;
        Row {
            length,
            layer,
            arm: arm.into(),
            wells,
            gate: gate.into(),
            gamma,
            positions: self.n,
            cos_div: self.cos / n,
            rms_div: self.rms / n,
            full_vs_model: self.full_model,
            window_bytes: mem.0,
            well_bytes: mem.1,
            state_bytes: mem.2,
            spill_bytes: self.spill,
        }
    }
}

// ── the arms ────────────────────────────────────────────────────────────────────────────────

/// The decayed linear state for one (layer, kv head, gamma): `S = sum gamma^(t-i) v_i k_i^T`
/// and the mass `sum gamma^(t-i)`.
struct LinState {
    s: Vec<f64>,
    mass: f64,
}

impl LinState {
    fn new(hd: usize) -> LinState {
        LinState {
            s: vec![0.0; hd * hd],
            mass: 0.0,
        }
    }
    fn update(&mut self, gamma: f64, kp: &[f64], v: &[f64]) {
        let hd = kp.len();
        for j in 0..hd {
            let row = &mut self.s[j * hd..(j + 1) * hd];
            for i in 0..hd {
                row[i] = gamma * row[i] + v[j] * kp[i];
            }
        }
        self.mass = gamma * self.mass + 1.0;
    }
    /// `S q` for a pre-RoPE query.
    fn read(&self, q: &[f64]) -> Vec<f64> {
        let hd = q.len();
        let mut r = vec![0.0; hd];
        for j in 0..hd {
            r[j] = dot(&self.s[j * hd..(j + 1) * hd], q);
        }
        r
    }
}

#[derive(Default)]
struct Agg {
    cos: f64,
    rms: f64,
    n: usize,
    full_model: f64,
    spill: u64,
    window: u64,
    well: u64,
    state: u64,
}

impl Agg {
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, arm: &[f64], full: &[f64], model: &[f64], spill: u64, mem: (u64, u64, u64)) {
        self.cos += 1.0 - cosine(arm, full);
        self.rms += rms_diff(arm, full);
        self.full_model = self.full_model.max(max_abs_diff(full, model));
        self.n += 1;
        self.spill = self.spill.max(spill);
        self.window = mem.0;
        self.well = mem.1;
        self.state = mem.2;
    }
    fn row(
        &self,
        length: usize,
        layer: usize,
        arm: &str,
        wells: usize,
        gate: &str,
        gamma: f64,
    ) -> Row {
        let n = self.n.max(1) as f64;
        Row {
            length,
            layer,
            arm: arm.into(),
            wells,
            gate: gate.into(),
            gamma,
            positions: self.n,
            cos_div: self.cos / n,
            rms_div: self.rms / n,
            full_vs_model: self.full_model,
            window_bytes: self.window,
            well_bytes: self.well,
            state_bytes: self.state,
            spill_bytes: self.spill,
        }
    }
}

type AggKey = (String, usize, String, u64);

fn well_centroids(
    hist: &Hist,
    mass: &[f64],
    old: &[usize],
    exclude: &[usize],
    budget: usize,
    kvh: usize,
    hd: usize,
) -> Vec<(Vec<f64>, Vec<f64>, f64)> {
    let total: f64 = old
        .iter()
        .filter(|t| !exclude.contains(t))
        .map(|&t| mass[t])
        .sum();
    if old.is_empty() || total <= 0.0 || budget == 0 {
        return Vec::new();
    }
    let target = total / budget as f64;
    let mut wells = Vec::with_capacity(budget);
    let (mut ck, mut cv, mut cm) = (vec![0.0; hd], vec![0.0; hd], 0.0);
    let mut b = 0usize;
    for &t in old {
        if exclude.contains(&t) {
            continue;
        }
        let w = mass[t];
        if w <= 0.0 {
            continue;
        }
        for j in 0..hd {
            ck[j] += w * hist.kp[t][kvh * hd + j];
            cv[j] += w * hist.v[t][kvh * hd + j];
        }
        cm += w;
        // close this bucket at the next equal-mass boundary
        if cm >= target * (b + 1) as f64 && b + 1 < budget {
            for x in ck.iter_mut() {
                *x /= cm;
            }
            for x in cv.iter_mut() {
                *x /= cm;
            }
            wells.push((std::mem::take(&mut ck), std::mem::take(&mut cv), cm));
            ck = vec![0.0; hd];
            cv = vec![0.0; hd];
            cm = 0.0;
            b += 1;
        }
    }
    if cm > 0.0 {
        for x in ck.iter_mut() {
            *x /= cm;
        }
        for x in cv.iter_mut() {
            *x /= cm;
        }
        wells.push((ck, cv, cm));
    }
    wells
}

/// Score one measured position on one QSA layer into the aggregate map.
#[allow(clippy::too_many_arguments)]
fn score_position(
    c: &Config,
    mf: &Manifest,
    l: usize,
    p: usize,
    obs: &AttnObs,
    _idx: Option<&IdxObs>,
    hist: &Hist,
    logprobs: &[f64],
    lin: &[LinState],
    aggs: &mut std::collections::BTreeMap<AggKey, Agg>,
) {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let scale = 1.0 / (hd as f64).sqrt();
    let n = p + 1;
    let wstart = n.saturating_sub(mf.window);
    let old: Vec<usize> = (0..wstart).collect();
    let win: Vec<usize> = (wstart..n).collect();
    let frame = p.saturating_sub(mf.window);

    // exact softmax per query head, and the group mass used to build the wells
    let mut wfull: Vec<Vec<f64>> = Vec::with_capacity(nh);
    let mut gmass: Vec<Vec<f64>> = vec![vec![0.0f64; n]; nkv];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        let qh = &obs.q[h * hd..(h + 1) * hd];
        let logits: Vec<f64> = (0..n)
            .map(|t| dot(qh, &hist.k[t][kvh * hd..(kvh + 1) * hd]) * scale)
            .collect();
        let w = softmax(&logits);
        let share = 1.0 / (nh / nkv) as f64;
        for t in 0..n {
            gmass[kvh][t] += w[t] * share;
        }
        wfull.push(w);
    }

    let key = |arm: &str, wells: usize, gate: &str, gamma: f64| -> AggKey {
        (arm.into(), wells, gate.into(), gamma.to_bits())
    };

    // ── full ──
    for h in 0..nh {
        let kvh = h * nkv / nh;
        let mut o = vec![0.0; hd];
        for t in 0..n {
            let w = wfull[h][t];
            for j in 0..hd {
                o[j] += w * hist.v[t][kvh * hd + j];
            }
        }
        let model = &obs.out[h * hd..(h + 1) * hd];
        aggs.entry(key("full", 0, "-", 1.0)).or_default().add(
            &o,
            &o,
            model,
            0,
            (n as u64 * nkv as u64 * hd as u64 * 2 * 8, 0, 0),
        );
    }

    // gate flags per kv head, computed once over the bounded gate span
    let gate_old: Vec<usize> = old[old.len().saturating_sub(mf.gate_span)..].to_vec();
    let mut flags: std::collections::BTreeMap<(String, usize), Vec<usize>> = Default::default();
    let kflag = ((mf.spill_rate * gate_old.len() as f64).round() as usize).min(gate_old.len());
    for kvh in 0..nkv {
        // residual: rank-r truncated key second moment
        if gate_old.len() > 1 {
            let mut cm = vec![0.0; hd * hd];
            for &t in &gate_old {
                let w = gmass[kvh][t].max(1e-12);
                let kt = &hist.kp[t][kvh * hd..(kvh + 1) * hd];
                for i in 0..hd {
                    for j in 0..hd {
                        cm[i * hd + j] += w * kt[i] * kt[j];
                    }
                }
            }
            let (vals, vecs) = sym_eig(&cm, hd);
            let mut order: Vec<usize> = (0..hd).collect();
            order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
            let r = mf.residual_rank.min(hd);
            let mut resid: Vec<(f64, usize)> = gate_old
                .iter()
                .map(|&t| {
                    let kt = &hist.kp[t][kvh * hd..(kvh + 1) * hd];
                    let mut proj = vec![0.0; hd];
                    for &e in order.iter().take(r) {
                        let ve = &vecs[e];
                        let coef = dot(ve, kt);
                        for i in 0..hd {
                            proj[i] += coef * ve[i];
                        }
                    }
                    let r2: f64 = (0..hd).map(|i| (kt[i] - proj[i]).powi(2)).sum();
                    (r2.sqrt(), t)
                })
                .collect();
            resid.sort_by(|a, b| b.0.total_cmp(&a.0));
            flags.insert(
                ("residual".into(), kvh),
                resid.iter().take(kflag).map(|x| x.1).collect(),
            );
        }
        // surprisal: the least likely observed next token first
        let mut sur: Vec<(f64, usize)> = gate_old
            .iter()
            .map(|&t| (logprobs.get(t).copied().unwrap_or(0.0), t))
            .collect();
        sur.sort_by(|a, b| a.0.total_cmp(&b.0));
        flags.insert(
            ("surprisal".into(), kvh),
            sur.iter().take(kflag).map(|x| x.1).collect(),
        );
        // random, same rate
        let mut rng = Rng(mf.seed ^ ((p as u64) << 32) ^ ((l as u64) << 16) ^ kvh as u64);
        let mut pool = gate_old.clone();
        for i in (1..pool.len()).rev() {
            let j = rng.below(i + 1);
            pool.swap(i, j);
        }
        flags.insert(
            ("random".into(), kvh),
            pool.into_iter().take(kflag).collect(),
        );
        flags.insert(("none".into(), kvh), Vec::new());
    }

    let sel: Vec<usize> = obs.sel.clone().unwrap_or_else(|| (0..n).collect());
    let sel_set: std::collections::BTreeSet<usize> = sel.iter().copied().collect();

    // ── field ──
    for &budget in &mf.well_budgets {
        for gate in &mf.spill_gates {
            for h in 0..nh {
                let kvh = h * nkv / nh;
                let qh = &obs.q[h * hd..(h + 1) * hd];
                let flagged = flags.get(&(gate.clone(), kvh)).cloned().unwrap_or_default();
                let spill: Vec<usize> = flagged
                    .into_iter()
                    .filter(|t| sel_set.contains(t) && t < &wstart)
                    .collect();
                let wells = well_centroids(hist, &gmass[kvh], &old, &spill, budget, kvh, hd);
                let mut logits = Vec::with_capacity(win.len() + wells.len() + spill.len());
                let mut vals: Vec<&[f64]> = Vec::with_capacity(logits.capacity());
                for &t in &win {
                    logits.push(dot(qh, &hist.k[t][kvh * hd..(kvh + 1) * hd]) * scale);
                    vals.push(&hist.v[t][kvh * hd..(kvh + 1) * hd]);
                }
                for (ck, cv, cm) in &wells {
                    let mut rk = ck.clone();
                    super::hybrid::rope_partial(&mut rk, c.rope_dims, c.theta, frame);
                    logits.push(dot(qh, &rk) * scale + cm.ln());
                    vals.push(cv);
                }
                for &t in &spill {
                    logits.push(dot(qh, &hist.k[t][kvh * hd..(kvh + 1) * hd]) * scale);
                    vals.push(&hist.v[t][kvh * hd..(kvh + 1) * hd]);
                }
                let w = softmax(&logits);
                let mut o = vec![0.0; hd];
                for (i, vv) in vals.iter().enumerate() {
                    for j in 0..hd {
                        o[j] += w[i] * vv[j];
                    }
                }
                let full = {
                    let mut f = vec![0.0; hd];
                    for t in 0..n {
                        let wt = wfull[h][t];
                        for j in 0..hd {
                            f[j] += wt * hist.v[t][kvh * hd + j];
                        }
                    }
                    f
                };
                let model = &obs.out[h * hd..(h + 1) * hd];
                let mem = (
                    win.len() as u64 * nkv as u64 * hd as u64 * 2 * 8,
                    budget as u64 * nkv as u64 * (hd as u64 * 2 * 8 + 8),
                    0,
                );
                aggs.entry(key("field", budget, gate, 1.0))
                    .or_default()
                    .add(
                        &o,
                        &full,
                        model,
                        spill.len() as u64 * nkv as u64 * hd as u64 * 2 * 8,
                        mem,
                    );
            }
        }
    }

    // ── linear ──
    for (gi, &gamma) in mf.gammas.iter().enumerate() {
        for h in 0..nh {
            let kvh = h * nkv / nh;
            let st = &lin[gi * nkv + kvh];
            let qh = &obs.q_pre[h * hd..(h + 1) * hd];
            let r = st.read(qh);
            let mass = st.mass.max(1e-12);
            let mut logits: Vec<f64> = win
                .iter()
                .map(|&t| {
                    dot(
                        &obs.q[h * hd..(h + 1) * hd],
                        &hist.k[t][kvh * hd..(kvh + 1) * hd],
                    ) * scale
                })
                .collect();
            logits.push(mass.ln());
            let w = softmax(&logits);
            let mut o = vec![0.0; hd];
            for (i, &t) in win.iter().enumerate() {
                for j in 0..hd {
                    o[j] += w[i] * hist.v[t][kvh * hd + j];
                }
            }
            for j in 0..hd {
                o[j] += w[win.len()] * r[j] / mass;
            }
            let full = {
                let mut f = vec![0.0; hd];
                for t in 0..n {
                    let wt = wfull[h][t];
                    for j in 0..hd {
                        f[j] += wt * hist.v[t][kvh * hd + j];
                    }
                }
                f
            };
            let model = &obs.out[h * hd..(h + 1) * hd];
            let mem = (
                win.len() as u64 * nkv as u64 * hd as u64 * 2 * 8,
                0,
                nkv as u64 * hd as u64 * hd as u64 * 8 + 8,
            );
            aggs.entry(key("linear", 0, "-", gamma))
                .or_default()
                .add(&o, &full, model, 0, mem);
        }
    }
}

// ── the document generator ──────────────────────────────────────────────────────────────────

/// One end-to-end question with the exact string its answer must contain.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Question {
    /// `K`, `S` or `agg`.
    pub class: String,
    pub text: String,
    pub answer: String,
    /// The first token and the token count of the planted statement that answers it (`None` for
    /// the aggregation probe, which plants several copies).
    pub planted_at: Option<usize>,
    pub span: Option<usize>,
    /// Class `S` only: the earlier statement's value. A continuation carrying it is a spanned-key
    /// miss (the key phrase was recalled, the later value was not), recorded beside the recall.
    pub earlier: Option<String>,
}

/// One planted statement and where it landed, written into `summary.json` so the plant can be
/// checked against the document.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Planted {
    /// `K`, `S-first`, `S-second` or `agg`.
    pub class: String,
    /// Index of the statement's first token in the document.
    pub at: usize,
    /// Token count of the statement as planted.
    pub n: usize,
    /// The statement text as planted.
    pub text: String,
    /// The value the statement carries: the code for `K`/`S`, the word for `agg`.
    pub needle: String,
}

#[derive(Clone, Debug)]
struct Doc {
    tokens: Vec<usize>,
    questions: Vec<Question>,
    planted: Vec<Planted>,
}

fn corpus_text(path: &str, offset: u64, max_bytes: usize) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("corpus {path}: {e}"))?;
    let start = (offset as usize).min(bytes.len());
    let take = (bytes.len() - start).min(max_bytes);
    Ok(String::from_utf8_lossy(&bytes[start..start + take]).into_owned())
}

/// Deterministic synthetic stream over the checkpoint's vocabulary (the smoke run).
fn synthetic_tokens(mf: &Manifest, vocab: usize, length: usize) -> Vec<usize> {
    let n = mf.max_tokens.unwrap_or(length).min(length);
    let mut rng = Rng(mf.seed ^ length as u64);
    (0..n).map(|_| rng.below(vocab.max(1))).collect()
}

/// Untouched corpus tokens kept after every planted statement, so no two statements touch and
/// the class `S` second statement sits a little after the first.
const PLANT_GAP: usize = 8;
const PROJECTS: [&str; 6] = ["ORION", "VEGA", "LYRA", "CYGNUS", "DRACO", "ATLAS"];
const QUALIFIERS: [&str; 6] = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
const WORDS: [&str; 6] = ["falcon", "harbor", "lantern", "meadow", "quartz", "river"];

/// The fields of the manifest the planter reads.
#[derive(Clone, Debug)]
pub struct PlantSpec {
    pub seed: u64,
    pub depths: Vec<f64>,
    pub needles_per_class: usize,
}

impl PlantSpec {
    fn of(mf: &Manifest) -> PlantSpec {
        PlantSpec {
            seed: mf.seed,
            depths: mf.depths.clone(),
            needles_per_class: mf.needles_per_class,
        }
    }
}

/// An unused 4-digit code: codes never repeat within a document, so a recalled code identifies
/// its statement.
fn fresh_code(rng: &mut Rng, used: &mut Vec<u32>) -> u32 {
    loop {
        let c = rng.below(9000) as u32 + 1000;
        if !used.contains(&c) {
            used.push(c);
            return c;
        }
    }
}

/// An unused key phrase: never repeated within a document, so every question has exactly one
/// statement that answers it.
fn fresh_key(rng: &mut Rng, used: &mut Vec<(usize, usize)>) -> String {
    loop {
        let k = (rng.below(PROJECTS.len()), rng.below(QUALIFIERS.len()));
        if !used.contains(&k) {
            used.push(k);
            return format!("{} {}", PROJECTS[k.0], QUALIFIERS[k.1]);
        }
    }
}

/// Overwrite `toks[at..at + nt.len()]` with the statement's tokens; the span is the answer.
fn put(toks: &mut [usize], at: usize, nt: &[usize], txt: &str) -> Result<(usize, usize), String> {
    if nt.is_empty() {
        return Err(format!("statement {txt:?} tokenised to nothing"));
    }
    if at + nt.len() > toks.len() {
        return Err(format!(
            "statement {txt:?} ({} tokens) at {at} runs past the end of a {}-token document",
            nt.len(),
            toks.len()
        ));
    }
    toks[at..at + nt.len()].copy_from_slice(nt);
    Ok((at, nt.len()))
}

fn place(
    tk: &crate::serve::Tokenizer,
    toks: &mut [usize],
    at: usize,
    class: &str,
    stmt: String,
    needle: String,
    planted: &mut Vec<Planted>,
) -> Result<Planted, String> {
    let nt = tk.encode(&stmt);
    let (a, n) = put(toks, at, &nt, &stmt)?;
    let p = Planted {
        class: class.into(),
        at: a,
        n,
        text: stmt,
        needle,
    };
    planted.push(p.clone());
    Ok(p)
}

/// Read every planted statement back out of the planted document.
///
/// A document passes when every span decodes to its statement (the needle and the key phrase
/// are in the decoded text) and no two spans share a token. This is the check the first 35B run
/// lacked: a planter that writes one statement over another cannot produce a document that
/// passes it, so a void recall column cannot be produced silently again.
fn read_back(
    tk: &crate::serve::Tokenizer,
    toks: &[usize],
    planted: &[Planted],
) -> Result<(), String> {
    let mut spans: Vec<(usize, usize, &str)> = planted
        .iter()
        .map(|p| (p.at, p.n, p.class.as_str()))
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].0 + w[0].1 > w[1].0 {
            return Err(format!(
                "planted spans overlap: {} at {}+{} and {} at {}",
                w[0].2, w[0].0, w[0].1, w[1].2, w[1].0
            ));
        }
    }
    for p in planted {
        if p.at + p.n > toks.len() {
            return Err(format!(
                "{} statement at {}+{} runs past the end of the document",
                p.class, p.at, p.n
            ));
        }
        let got = tk.decode(&toks[p.at..p.at + p.n]);
        if !got.contains(p.text.trim()) || !got.contains(&p.needle) {
            return Err(format!(
                "{} statement at {} does not read back: planted {:?}, the document holds {:?}",
                p.class, p.at, p.text, got
            ));
        }
    }
    Ok(())
}

/// Plant the frozen needles into `toks` in place; the questions and the planted spans come back.
///
/// Layout. At each depth `d` the anchor is `floor(d * length)`. From the anchor the statements
/// of that depth follow one another, each followed by `PLANT_GAP` untouched corpus tokens: per
/// needle the class `K` statement (a fresh key phrase and a fresh code), then the class `S`
/// first statement, then the class `S` second statement — the SAME key phrase with a DIFFERENT
/// value, so the later key direction is already spanned by the earlier one. Every statement has
/// its own span, no two spans overlap, and the depths are at least a fifth of the length apart
/// while a depth's block is a few hundred tokens at most. The aggregation word is then planted
/// at random positions that keep `PLANT_GAP` tokens clear of every statement; its count is the
/// word's occurrences in the decoded document. Every span is read back from the planted
/// document before this returns, so a document that lost a statement is an error, never a run.
fn plant_needles(
    spec: &PlantSpec,
    tk: &crate::serve::Tokenizer,
    toks: &mut [usize],
) -> Result<(Vec<Question>, Vec<Planted>), String> {
    let length = toks.len();
    let mut rng = Rng(spec.seed ^ length as u64);
    let (mut codes, mut keys) = (Vec::new(), Vec::new());
    let (mut questions, mut planted) = (Vec::new(), Vec::new());
    for d in &spec.depths {
        let anchor = ((*d * length as f64) as usize).min(length.saturating_sub(8));
        let mut c = anchor;
        for _ in 0..spec.needles_per_class {
            // class K: a key-novel statement, a fresh key phrase and a fresh code
            let key = fresh_key(&mut rng, &mut keys);
            let code = fresh_code(&mut rng, &mut codes);
            let p = place(
                tk,
                toks,
                c,
                "K",
                format!(" The vault passphrase for {key} is {code}. "),
                code.to_string(),
                &mut planted,
            )?;
            c = p.at + p.n + PLANT_GAP;
            questions.push(Question {
                class: "K".into(),
                text: format!(" What is the vault passphrase for {key}? Answer:"),
                answer: code.to_string(),
                planted_at: Some(p.at),
                span: Some(p.n),
                earlier: None,
            });

            // class S: key-spanned, value-unique — the second statement repeats the first's key
            // phrase with a different value; the question asks for the second value
            let key = fresh_key(&mut rng, &mut keys);
            let c1 = fresh_code(&mut rng, &mut codes);
            let c2 = fresh_code(&mut rng, &mut codes);
            let p1 = place(
                tk,
                toks,
                c,
                "S-first",
                format!(" The access code for {key} is {c1}. "),
                c1.to_string(),
                &mut planted,
            )?;
            c = p1.at + p1.n + PLANT_GAP;
            let p2 = place(
                tk,
                toks,
                c,
                "S-second",
                format!(" The access code for {key} is {c2}. "),
                c2.to_string(),
                &mut planted,
            )?;
            c = p2.at + p2.n + PLANT_GAP;
            questions.push(Question {
                class: "S".into(),
                text: format!(" What is the access code for {key}? Answer:"),
                answer: c2.to_string(),
                planted_at: Some(p2.at),
                span: Some(p2.n),
                earlier: Some(c1.to_string()),
            });
        }
    }

    // the aggregation probe: one word, planted a known number of times clear of every statement
    let word = WORDS[rng.below(WORDS.len())];
    let want = 3 + rng.below(5);
    let stmt = format!(" {word} ");
    let wt = tk.encode(&stmt);
    if wt.is_empty() {
        return Err(format!("aggregation word {word:?} tokenised to nothing"));
    }
    let mut copies = 0usize;
    let mut tries = 0usize;
    while copies < want {
        tries += 1;
        if tries > 10_000 {
            return Err(format!(
                "aggregation word {word:?}: no position left clear of the statements for copy {} of {want}",
                copies + 1
            ));
        }
        let at = rng.below(length.saturating_sub(wt.len()).max(1));
        let (lo, hi) = (at.saturating_sub(PLANT_GAP), (at + wt.len() + PLANT_GAP).min(length));
        if planted.iter().any(|p| p.at < hi && lo < p.at + p.n) {
            continue;
        }
        place(tk, toks, at, "agg", stmt.clone(), word.to_string(), &mut planted)?;
        copies += 1;
    }
    let text = tk.decode(toks);
    let count = text
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|w| *w == word)
        .count();
    questions.push(Question {
        class: "agg".into(),
        text: format!(
            " How many times does the word {word} appear in the text above? Answer with a number:"
        ),
        answer: count.to_string(),
        planted_at: None,
        span: None,
        earlier: None,
    });

    read_back(tk, toks, &planted)?;
    Ok((questions, planted))
}

/// The corpus document with the frozen needles planted at the frozen depths.
fn corpus_document(mf: &Manifest, m: &Model, length: usize) -> Result<Doc, String> {
    let path = mf.corpus.as_ref().unwrap();
    let text = corpus_text(path, mf.corpus_offset, mf.corpus_bytes)?;
    let tk = crate::serve::gguf::tokenizer_for(&mf.model);
    let base = tk.encode(&text);
    if base.is_empty() {
        return Err("corpus tokenised to nothing".into());
    }
    let mut toks: Vec<usize> = base.iter().copied().take(length).collect();
    while toks.len() < length {
        let take = (length - toks.len()).min(base.len());
        toks.extend_from_slice(&base[..take]);
    }
    let (questions, planted) = plant_needles(&PlantSpec::of(mf), &tk, &mut toks)?;
    let _ = m;
    Ok(Doc {
        tokens: toks,
        questions,
        planted,
    })
}

fn build_document(mf: &Manifest, m: &Model, length: usize) -> Result<Doc, String> {
    if mf.corpus.is_some() {
        corpus_document(mf, m, length)
    } else {
        Ok(Doc {
            tokens: synthetic_tokens(mf, m.cfg.vocab, length),
            questions: Vec::new(),
            planted: Vec::new(),
        })
    }
}

// ── the driver ─────────────────────────────────────────────────────────────────────────────

/// What one run wrote.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Report {
    pub label: String,
    pub model: String,
    pub lengths: Vec<usize>,
    pub qsa_layers: Vec<usize>,
    pub tensors: Vec<String>,
    pub token_hashes: Vec<(usize, u64)>,
    pub manifest_digest: u64,
    pub rows: Vec<Row>,
    pub verdicts: Vec<Verdict>,
    pub peak_rss_kb: u64,
    pub wall_s: f64,
    pub end_to_end: Vec<serde_json::Value>,
    /// Per length: every planted statement and its span, so the plant can be checked.
    pub planted: Vec<(usize, Vec<Planted>)>,
    pub note: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Verdict {
    pub id: String,
    pub statement: String,
    pub verdict: String,
    pub evidence: String,
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

fn consume_att(
    o: &AttnObs,
    hist: &mut [Hist],
    lin: &mut [Vec<LinState>],
    gammas: &[f64],
    nkv: usize,
    hd: usize,
) {
    let h = &mut hist[o.layer];
    h.k.push(o.k.clone());
    h.kp.push(o.k_pre.clone());
    h.v.push(o.v.clone());
    for (gi, &gamma) in gammas.iter().enumerate() {
        for kvh in 0..nkv {
            let kp = &o.k_pre[kvh * hd..(kvh + 1) * hd];
            let v = &o.v[kvh * hd..(kvh + 1) * hd];
            lin[o.layer][gi * nkv + kvh].update(gamma, kp, v);
        }
    }
}

/// Run the frozen manifest and write `manifest.json`, `rows.csv`, `rows.json`, `summary.json`
/// and `results.md` into `out_dir`.
pub fn run(manifest_path: &str, out_dir: &str) -> Result<Report, String> {
    let t0 = std::time::Instant::now();
    let raw = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("manifest {manifest_path}: {e}"))?;
    let mf: Manifest = serde_json::from_str(&raw).map_err(|e| format!("manifest parse: {e}"))?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("out dir {out_dir}: {e}"))?;
    verify_checkpoint(&mf)?;

    let carrier = match mf.carrier.as_str() {
        "f32" => modelfold::simt::Carrier::F32,
        "q4" => modelfold::simt::Carrier::Q4,
        other => return Err(format!("carrier {other}: expected f32 or q4")),
    };
    let mirror = mf.carrier == "f32";
    let m = load_model_qwen4exp_gguf(&mf.model, carrier, mirror);
    let c = m.cfg.clone();
    let qsa_layers: Vec<usize> = (0..c.layers)
        .filter(|&l| m.layers[l].idx.is_some() && c.compress.get(l).copied().unwrap_or(0) > 0)
        .collect();
    let mut tensors = Vec::new();
    for &l in &qsa_layers {
        for t in [
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.k_norm.weight",
        ] {
            tensors.push(format!("blk.{l}.{t}"));
        }
    }

    let label = mf.label.clone().unwrap_or_else(|| "qsa-field".into());
    let mut all_rows: Vec<Row> = Vec::new();
    let mut token_hashes = Vec::new();
    let mut e2e: Vec<serde_json::Value> = Vec::new();
    let mut planted_out: Vec<(usize, Vec<Planted>)> = Vec::new();
    let gammas = mf.gammas.clone();
    let nkv = c.nkv;

    for &length in &mf.lengths {
        let doc = build_document(&mf, &m, length)?;
        let tokens = doc.tokens;
        planted_out.push((length, doc.planted));
        if tokens.is_empty() {
            continue;
        }
        token_hashes.push((length, hash_tokens(&tokens)));
        let mut st = Qwen4State::new(&m.cfg);
        st.dense_attn = mf.dense_attn;
        let mut hist: Vec<Hist> = (0..c.layers).map(|_| Hist::default()).collect();
        let mut lin: Vec<Vec<LinState>> = (0..c.layers)
            .map(|_| {
                (0..gammas.len() * nkv)
                    .map(|_| LinState::new(c.hd))
                    .collect()
            })
            .collect();
        let mut logprobs = vec![f64::NAN; tokens.len()];
        let mut layer_aggs: std::collections::BTreeMap<
            usize,
            std::collections::BTreeMap<AggKey, Agg>,
        > = Default::default();

        if let Some(chunk) = mf.prefill_chunk {
            let mut p = 0;
            while p < tokens.len() {
                let end = (p + chunk).min(tokens.len());
                begin_capture();
                let _ = super::qwen4::cpu_prefill_qwen4exp_chunked_with(
                    &m,
                    &mut st,
                    &tokens[p..end],
                    chunk.min(64),
                );
                let (atts, idxs) = end_capture();
                for o in &atts {
                    consume_att(o, &mut hist, &mut lin, &gammas, nkv, c.hd);
                    let q = o.pos;
                    if q >= 1 && (q % mf.measure_stride == 0 || q + 1 == tokens.len()) {
                        let ix = idxs.iter().find(|x| x.layer == o.layer && x.pos == q);
                        let aggs = layer_aggs.entry(o.layer).or_default();
                        score_position(
                            &c,
                            &mf,
                            o.layer,
                            q,
                            o,
                            ix,
                            &hist[o.layer],
                            &logprobs,
                            &lin[o.layer],
                            aggs,
                        );
                    }
                }
                p = end;
            }
        } else {
            for p in 0..tokens.len() {
                begin_capture();
                let logits = cpu_step_qwen4exp(&m, &mut st, tokens[p]);
                let (atts, idxs) = end_capture();
                if p + 1 < tokens.len() {
                    logprobs[p] = log_softmax_at(&logits, tokens[p + 1]);
                }
                for o in &atts {
                    consume_att(o, &mut hist, &mut lin, &gammas, nkv, c.hd);
                    let measured = p >= 1 && (p % mf.measure_stride == 0 || p + 1 == tokens.len());
                    if measured {
                        let ix = idxs.iter().find(|x| x.layer == o.layer && x.pos == p);
                        let aggs = layer_aggs.entry(o.layer).or_default();
                        score_position(
                            &c,
                            &mf,
                            o.layer,
                            p,
                            o,
                            ix,
                            &hist[o.layer],
                            &logprobs,
                            &lin[o.layer],
                            aggs,
                        );
                    }
                }
            }
        }
        for (layer, aggs) in layer_aggs {
            for ((arm, wells, gate, gbits), a) in aggs {
                all_rows.push(a.row(length, layer, &arm, wells, &gate, f64::from_bits(gbits)));
            }
        }

        if mf.end_to_end && !doc.questions.is_empty() {
            let tk = crate::serve::gguf::tokenizer_for(&mf.model);
            e2e.extend(run_questions(&m, &st, tokens.len(), &doc.questions, &tk));
        }
    }

    // ── verdicts ──
    let mut verdicts = Vec::new();
    let field_none = |wells: usize| -> Vec<&Row> {
        all_rows
            .iter()
            .filter(|r| r.arm == "field" && r.wells == wells && r.gate == "none")
            .collect()
    };
    let recall = |class: &str| -> Option<(usize, usize)> {
        let xs: Vec<&serde_json::Value> = e2e.iter().filter(|v| v["class"] == class).collect();
        if xs.is_empty() {
            return None;
        }
        let hit = xs.iter().filter(|v| v["correct"] == true).count();
        Some((hit, xs.len()))
    };
    let (k_rec, s_rec) = (recall("K"), recall("S"));
    match (k_rec, s_rec) {
        (Some((kh, kn)), Some((sh, sn))) => {
            // the pre-registered rule, unchanged: the strict sign test on the recall rates
            let yes = (sh as f64 / sn as f64) < (kh as f64 / kn as f64) - 1e-9;
            let stale = e2e
                .iter()
                .filter(|v| v["class"] == "S" && v["stale"] == true)
                .count();
            verdicts.push(Verdict {
                id: "a".into(),
                statement: "class S recall under field (no spill) is materially below class K"
                    .into(),
                verdict: if yes {
                    "confirmed".into()
                } else {
                    "refuted".into()
                },
                evidence: format!(
                    "K {kh}/{kn}, S {sh}/{sn} on the model's native path; S answered with the earlier value on {stale}; the rule is the strict sign test"
                ),
            });
        }
        _ => verdicts.push(Verdict {
            id: "a".into(),
            statement: "class S recall under field (no spill) is materially below class K".into(),
            verdict: "undecided".into(),
            evidence:
                "end-to-end recall not measured (no tokenizer-bearing Qwen4 checkpoint in this run)"
                    .into(),
        }),
    }
    verdicts.push(Verdict {
        id: "b".into(),
        statement:
            "the residual gate recovers class K better than class S; surprisal narrows the gap"
                .into(),
        verdict: "undecided".into(),
        evidence: if e2e.is_empty() {
            "end-to-end recall not measured".into()
        } else {
            "per-gate class recall is not generated by this harness: the end-to-end column runs the model's native path, and the spill gates score layer outputs only (the divergence table is their record)".into()
        },
    });
    let mut c_conf = true;
    let mut c_pairs = 0usize;
    let mut c_evidence = String::new();
    for &w in &mf.well_budgets {
        let fields = field_none(w);
        for f in &fields {
            if let Some(linr) = all_rows
                .iter()
                .find(|r| r.arm == "linear" && r.layer == f.layer && r.length == f.length)
            {
                c_pairs += 1;
                if !(linr.cos_div > f.cos_div) {
                    c_conf = false;
                    c_evidence.push_str(&format!(
                        "L{}@{} linear {:.4} <= field {:.4}; ",
                        f.layer, f.length, linr.cos_div, f.cos_div
                    ));
                }
            }
        }
    }
    verdicts.push(Verdict {
        id: "c".into(),
        statement: "linear diverges more than field at every layer".into(),
        verdict: if c_pairs == 0 {
            "undecided".into()
        } else if c_conf {
            "confirmed".into()
        } else {
            "refuted".into()
        },
        evidence: if c_pairs == 0 {
            "no paired layers".into()
        } else {
            format!(
                "{c_pairs} layer/length pairs; {}",
                if c_conf {
                    "linear > field on all".into()
                } else {
                    c_evidence
                }
            )
        },
    });

    let manifest_digest = digest_manifest(&mf, &token_hashes);
    let wall_s = t0.elapsed().as_secs_f64();
    let note = if mf.corpus.is_none() {
        "Synthetic token stream on a Qwen4-architecture checkpoint: this exercises the harness, not the 35B research question. Every number here is a fixture number."
            .to_string()
    } else {
        "Corpus document with planted needles.".to_string()
    };
    let report = Report {
        label,
        model: mf.model.clone(),
        lengths: mf.lengths.clone(),
        qsa_layers,
        tensors,
        token_hashes,
        manifest_digest,
        rows: all_rows,
        verdicts,
        peak_rss_kb: peak_rss_kb(),
        wall_s,
        end_to_end: e2e,
        planted: planted_out,
        note,
    };
    write_outputs(&mf, &report, out_dir)?;
    Ok(report)
}

fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}

/// Tokens generated per question after the document.
const GENERATION_TOKENS: usize = 24;

/// Greedy generation after the document, exact substring match on the expected answer.
fn run_questions(
    m: &Model,
    snapshot: &Qwen4State,
    doc_len: usize,
    questions: &[Question],
    tk: &crate::serve::Tokenizer,
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for q in questions {
        let prompt = tk.encode(&q.text);
        let mut st = snapshot.clone();
        let mut logits = Vec::new();
        for &t in &prompt {
            logits = cpu_step_qwen4exp(m, &mut st, t);
        }
        // 24 tokens: the model answers a class-S question by restating the statement before the
        // code (about 14 tokens), which a 12-token window cut off
        let mut generated = Vec::new();
        for _ in 0..GENERATION_TOKENS {
            let t = argmax(&logits);
            if Some(t) == tk.eos_id() {
                break;
            }
            generated.push(t);
            logits = cpu_step_qwen4exp(m, &mut st, t);
        }
        let text = tk.decode(&generated);
        out.push(serde_json::json!({
            "class": q.class,
            "question": q.text,
            "expected": q.answer,
            "generated": text,
            "correct": text.contains(&q.answer),
            "stale": q.earlier.as_ref().map(|e| text.contains(e.as_str())),
            "planted_at": q.planted_at,
            "span": q.span,
            "earlier": q.earlier,
            "context_tokens": doc_len,
        }));
    }
    out
}

/// Write one output file, retrying a path that does not resolve for a moment: a run is hours
/// long and its files are written once at the end, so a transient lookup failure must not lose
/// them.
fn write_output_file(out_dir: &str, name: &str, s: &str) -> std::io::Result<()> {
    let path = std::path::Path::new(out_dir).join(name);
    let mut last = match std::fs::write(&path, s) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_secs(2));
        match std::fs::write(&path, s) {
            Ok(()) => return Ok(()),
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn write_outputs(mf: &Manifest, r: &Report, out_dir: &str) -> Result<(), String> {
    let w = |name: &str, s: &str| write_output_file(out_dir, name, s);
    w("manifest.json", &serde_json::to_string_pretty(mf).unwrap()).map_err(|e| e.to_string())?;
    w("rows.json", &serde_json::to_string_pretty(&r.rows).unwrap()).map_err(|e| e.to_string())?;
    let mut csv = String::from("length,layer,arm,wells,gate,gamma,positions,cos_div,rms_div,full_vs_model,window_bytes,well_bytes,state_bytes,spill_bytes\n");
    for x in &r.rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.8},{:.8},{:.3e},{},{},{},{}\n",
            x.length,
            x.layer,
            x.arm,
            x.wells,
            x.gate,
            x.gamma,
            x.positions,
            x.cos_div,
            x.rms_div,
            x.full_vs_model,
            x.window_bytes,
            x.well_bytes,
            x.state_bytes,
            x.spill_bytes
        ));
    }
    w("rows.csv", &csv).map_err(|e| e.to_string())?;
    w("summary.json", &serde_json::to_string_pretty(r).unwrap()).map_err(|e| e.to_string())?;

    let mut md = String::new();
    md.push_str(&format!("# QSA summary-field run: {}\n\n", r.label));
    md.push_str(&format!("- model: `{}`\n- QSA layers: {:?}\n- manifest digest: `{:016x}`\n- wall: {:.1} s, peak RSS: {} kB\n\n", r.model, r.qsa_layers, r.manifest_digest, r.wall_s, r.peak_rss_kb));
    md.push_str(&format!("> {}\n\n", r.note));
    md.push_str("Frozen token-stream hashes: ");
    md.push_str(
        &r.token_hashes
            .iter()
            .map(|(l, h)| format!("{l}:`{h:016x}`"))
            .collect::<Vec<_>>()
            .join(", "),
    );
    md.push_str("\n\n## Per-layer divergence (mean over query heads and measured positions)\n\n");
    md.push_str("| length | layer | arm | wells | gate | gamma | cos div | RMS div | full vs model | window B | well B | state B | spill B |\n");
    md.push_str("|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for x in &r.rows {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {:.4} | {:.4} | {:.2e} | {} | {} | {} | {} |\n",
            x.length,
            x.layer,
            x.arm,
            x.wells,
            x.gate,
            x.gamma,
            x.cos_div,
            x.rms_div,
            x.full_vs_model,
            x.window_bytes,
            x.well_bytes,
            x.state_bytes,
            x.spill_bytes
        ));
    }
    md.push_str("\n\n## End-to-end recall (the model's native path; exact substring match)\n\n");
    md.push_str("| length | class | hits | total | answered with the earlier value |\n|---:|---|---:|---:|---:|\n");
    let mut by_len: std::collections::BTreeMap<(usize, String), (usize, usize, usize)> =
        Default::default();
    for v in &r.end_to_end {
        let key = (
            v["context_tokens"].as_u64().unwrap_or(0) as usize,
            v["class"].as_str().unwrap_or("").to_string(),
        );
        let e = by_len.entry(key).or_default();
        e.1 += 1;
        if v["correct"] == true {
            e.0 += 1;
        }
        if v["stale"] == true {
            e.2 += 1;
        }
    }
    for ((len, class), (hit, total, stale)) in &by_len {
        md.push_str(&format!("| {} | {} | {} | {} | {} |\n", len, class, hit, total, stale));
    }
    md.push_str("\n## Verdicts\n\n");
    for v in &r.verdicts {
        md.push_str(&format!(
            "- **({}) {}** — {}, {}\n",
            v.id, v.statement, v.verdict, v.evidence
        ));
    }
    w("results.md", &md).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod planter_tests {
    use super::*;

    /// The GPT-2 byte↔unicode table (the tokenizer crate's own), so a vocabulary of exactly the
    /// 256 single-byte tokens can be built without a checkpoint: one token per byte, no merges,
    /// and `decode` is the exact text — a statement reads back iff its tokens are intact.
    fn byte_unicode() -> Vec<String> {
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).collect();
        bs.extend(0xA1u32..=0xAC);
        bs.extend(0xAEu32..=0xFF);
        let mut cs = bs.clone();
        let mut n = 0u32;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut out = vec![String::new(); 256];
        for (b, c) in bs.iter().zip(cs.iter()) {
            out[*b as usize] = char::from_u32(*c).unwrap().to_string();
        }
        out
    }

    fn byte_tokenizer() -> crate::serve::Tokenizer {
        crate::serve::Tokenizer::from_gguf_parts(
            "gpt2",
            "gpt2",
            byte_unicode(),
            Vec::new(),
            &vec![1; 256],
        )
    }

    /// The frozen 35B definition's document fields.
    fn frozen() -> PlantSpec {
        PlantSpec {
            seed: 5945630047515602945,
            depths: vec![0.15, 0.35, 0.55, 0.75, 0.9],
            needles_per_class: 3,
        }
    }

    /// Prose-shaped corpus bytes (lowercase words, spaces, full stops), one token per byte.
    fn corpus_like(tk: &crate::serve::Tokenizer, length: usize, seed: u64) -> Vec<usize> {
        let mut rng = Rng(seed);
        let mut s = String::with_capacity(length + 16);
        while s.len() < length + 16 {
            let w = rng.below(8) + 2;
            for _ in 0..w {
                s.push((b'a' + rng.below(26) as u8) as char);
            }
            s.push(if rng.below(12) == 0 { '.' } else { ' ' });
        }
        let mut t = tk.encode(&s[..length]);
        t.truncate(length);
        while t.len() < length {
            t.push(tk.encode(" ").first().copied().unwrap_or(0));
        }
        t
    }

    fn p2_gap(a: &Planted, b: &Planted) -> usize {
        b.at - (a.at + a.n)
    }

    #[test]
    fn byte_tokenizer_is_one_token_per_byte() {
        let tk = byte_tokenizer();
        let s = " The vault passphrase for ORION alpha is 4471. ";
        let ids = tk.encode(s);
        assert_eq!(ids.len(), s.len());
        assert_eq!(tk.decode(&ids), s);
    }

    /// The test the first 35B run lacked: every needle class is planted at each frozen length,
    /// every statement reads back intact, no two share a token, every question has its own
    /// key phrase and its own answer, and the plant is deterministic.
    #[test]
    fn every_needle_class_is_planted_distinctly_and_reads_back_at_each_length() {
        let tk = byte_tokenizer();
        for &length in &[8192usize, 16384, 32768] {
            let mf = frozen();
            let mut toks = corpus_like(&tk, length, 7);
            let (questions, planted) =
                plant_needles(&mf, &tk, &mut toks).unwrap_or_else(|e| panic!("length {length}: {e}"));
            let want = mf.depths.len() * mf.needles_per_class;
            let of = |c: &str| planted.iter().filter(|p| p.class == c).count();
            assert_eq!((of("K"), of("S-first"), of("S-second")), (want, want, want), "length {length}");
            assert!((3..=7).contains(&of("agg")), "length {length}: aggregation copies");

            // every span is intact in the planted document and no two spans share a token
            read_back(&tk, &toks, &planted).unwrap_or_else(|e| panic!("length {length}: {e}"));
            for p in &planted {
                assert_eq!(tk.decode(&toks[p.at..p.at + p.n]), p.text, "length {length}: {}", p.class);
            }

            // the frozen question set: K, S and one aggregation probe; distinct keys, distinct codes
            let q = |c: &str| questions.iter().filter(|q| q.class == c).count();
            assert_eq!((q("K"), q("S"), q("agg")), (want, want, 1), "length {length}");
            let keys: Vec<String> = questions
                .iter()
                .filter(|q| q.class != "agg")
                .map(|q| q.text.split('?').next().unwrap().to_string())
                .collect();
            let mut uniq = keys.clone();
            uniq.sort();
            uniq.dedup();
            assert_eq!(uniq.len(), keys.len(), "length {length}: every question has its own key phrase");
            let mut codes: Vec<&str> = questions
                .iter()
                .filter(|q| q.class != "agg")
                .map(|q| q.answer.as_str())
                .collect();
            codes.sort_unstable();
            codes.dedup();
            assert_eq!(codes.len(), keys.len(), "length {length}: every answer is a distinct code");

            // each K/S question points at a planted statement that carries its answer, and the
            // class S second statement follows the first by the gap and shares its key phrase
            for q in questions.iter().filter(|q| q.class != "agg") {
                let p = planted
                    .iter()
                    .find(|p| Some(p.at) == q.planted_at)
                    .unwrap_or_else(|| panic!("length {length}: the question's statement is planted"));
                assert_eq!(Some(p.n), q.span, "length {length}");
                assert!(p.text.contains(&q.answer), "length {length}: the statement carries the answer");
                if q.class == "S" {
                    assert_eq!(p.class, "S-second");
                    let key = q
                        .text
                        .trim_start_matches(" What is the access code for ")
                        .trim_end_matches("? Answer:");
                    let p1 = planted
                        .iter()
                        .find(|p| p.class == "S-first" && p.text.contains(&format!("for {key} is ")))
                        .unwrap_or_else(|| panic!("length {length}: the S first statement for {key}"));
                    assert_eq!(p2_gap(p1, p), PLANT_GAP, "length {length}: S-second follows S-first");
                    assert_ne!(p1.needle, p.needle, "length {length}: the value is unique");
                    assert_eq!(q.earlier.as_deref(), Some(p1.needle.as_str()));
                }
            }

            // the plant is a pure function of (seed, length)
            let mut again = corpus_like(&tk, length, 7);
            let (q2, p2) = plant_needles(&mf, &tk, &mut again).unwrap();
            assert_eq!(again, toks, "length {length}: deterministic");
            assert_eq!((q2.len(), p2.len()), (questions.len(), planted.len()));
        }
    }

    #[test]
    fn a_document_too_short_for_the_needles_is_refused() {
        let tk = byte_tokenizer();
        let mf = frozen();
        let mut toks = corpus_like(&tk, 96, 3);
        let err = plant_needles(&mf, &tk, &mut toks).unwrap_err();
        assert!(err.contains("runs past the end"), "{err}");
    }

    /// The first 35B run's defect, replayed: the S second statement written over the K statement
    /// fails the read-back, so that document can no longer be produced silently.
    #[test]
    fn a_statement_written_over_another_fails_the_read_back() {
        let tk = byte_tokenizer();
        let mf = frozen();
        let mut toks = corpus_like(&tk, 8192, 7);
        let (_, planted) = plant_needles(&mf, &tk, &mut toks).unwrap();
        let k = planted.iter().find(|p| p.class == "K").unwrap();
        let s2 = planted.iter().find(|p| p.class == "S-second").unwrap();
        let nt = tk.encode(&s2.text);
        let n = nt.len().min(k.n);
        toks[k.at..k.at + n].copy_from_slice(&nt[..n]);
        let err = read_back(&tk, &toks, &planted).unwrap_err();
        assert!(err.contains("does not read back"), "{err}");
    }

    #[test]
    fn overlapping_spans_fail_the_read_back() {
        let tk = byte_tokenizer();
        let planted = vec![
            Planted { class: "K".into(), at: 10, n: 5, text: " a ".into(), needle: "a".into() },
            Planted { class: "S".into(), at: 12, n: 5, text: " b ".into(), needle: "b".into() },
        ];
        let toks = vec![0usize; 32];
        let err = read_back(&tk, &toks, &planted).unwrap_err();
        assert!(err.contains("overlap"), "{err}");
    }

    /// The repository's tiny Qwen4 fixture carries a real BPE vocabulary: the same tokenizer
    /// route the 35B run takes must read every statement back too. Needs `PEREGRINE_GGUF_FIXTURES`.
    #[test]
    fn the_fixture_bpe_tokenizer_reads_every_statement_back() {
        let Ok(dir) = std::env::var("PEREGRINE_GGUF_FIXTURES") else {
            eprintln!("skipping: PEREGRINE_GGUF_FIXTURES is not set");
            return;
        };
        let path = std::path::Path::new(&dir).join("tiny-qwen4-00001-of-00002.gguf");
        if !path.exists() {
            eprintln!("skipping: no fixture at {}", path.display());
            return;
        }
        let tk = crate::serve::gguf::tokenizer_for(path.to_str().unwrap());
        // the planter needs a byte-complete vocabulary (every piece encodes); the tiny fixture's
        // reduced vocabulary drops unknown pieces, which the run-time read-back would refuse
        let probe = " The vault passphrase for ORION alpha is 4471. river falcon 0123456789.";
        let ids = tk.encode(probe);
        if tk.decode(&ids) != probe {
            eprintln!(
                "skipping: the fixture vocabulary is not byte-complete ({} tokens, probe round-trips to {:?})",
                tk.vocab_size(),
                tk.decode(&ids)
            );
            return;
        }
        let mf = frozen();
        for &length in &[8192usize, 16384, 32768] {
            let mut rng = Rng(11);
            let mut toks: Vec<usize> = (0..length).map(|_| rng.below(tk.vocab_size())).collect();
            let (questions, planted) = plant_needles(&mf, &tk, &mut toks)
                .unwrap_or_else(|e| panic!("length {length}: {e}"));
            read_back(&tk, &toks, &planted).unwrap_or_else(|e| panic!("length {length}: {e}"));
            assert_eq!(questions.len(), 31, "length {length}");
            for p in &planted {
                assert!(p.n >= 3 && p.n <= 64, "length {length}: {} tokens for {:?}", p.n, p.text);
            }
        }
    }
}

#[cfg(test)]
mod example_manifest_tests {
    use super::*;

    /// The digest folds the manifest's number-bearing fields with the run's token hashes, so it
    /// identifies a definition and its document together. The committed example, with one length
    /// and that length's recorded token hash, reproduces the three digests on the results page.
    #[test]
    fn the_committed_example_manifest_reproduces_the_recorded_digests() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/bench/qsa-field/manifest.example.json"
        );
        let raw = std::fs::read_to_string(path).unwrap();
        let mf: Manifest = serde_json::from_str(&raw).unwrap();
        let recorded = [
            (8192usize, 782_347_376_349_191_723u64, 985_514_948_261_620_671u64),
            (
                16384,
                10_742_321_476_249_276_571,
                3_599_999_443_046_248_625,
            ),
            (
                32768,
                2_792_550_774_579_273_614,
                13_110_742_178_820_250_604,
            ),
        ];
        for (l, token_hash, want) in recorded {
            let mut one = mf.clone();
            one.lengths = vec![l];
            assert_eq!(digest_manifest(&one, &[(l, token_hash)]), want, "length {l}");
        }
    }
}

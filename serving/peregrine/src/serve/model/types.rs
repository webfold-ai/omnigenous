//! The model on the host: `Config`, the per-carrier `Proj` (every chart stream it can hold),
//! `LayerW` and `Model`.

use super::deltanet::{DeltaNetCfg, DeltaNetW};
use super::moe::MoeScoring;
use super::ternary_gemv::Pq2AsStored;
use super::tiers::TierTable;
use std::sync::Arc;

// ── the model on the host ───────────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub dff: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
    pub has_bias: bool,
    pub has_qk_norm: bool,
    /// MLA latent dimensions (zero = standard attention, no MLA). Merged from Clay's GLM/MLA lane;
    /// every loader on this side sets `q_lora: 0`, so `is_mla()` is false and these are inert on
    /// the existing decode path.
    pub q_lora: usize,
    /// KV latent width for MLA; 0 when not MLA.
    pub kv_lora: usize,
    /// Rotary sub-dimension of the QK head for MLA; 0 when not MLA.
    pub qk_rope: usize,
    /// Per-head V width for MLA; only read on the MLA path.
    pub v_head: usize,
    /// **MoE: total experts per layer** (0 = dense, the only value every pre-existing loader sets).
    /// The router picks `n_experts_used` of these per token per layer; the rest are not read, which
    /// is the whole reason `results/moe-route-locality.md` measures a cache over them.
    pub n_experts: usize,
    /// MoE: experts the router selects per token (top-k). 0 when dense.
    pub n_experts_used: usize,
    /// MoE: the per-EXPERT ffn width, which is not `dff` — Qwen3-30B-A3B is 768 against a dense
    /// 6144, and reading `dff` here would size every expert 8x too wide.
    pub moe_dff: usize,
    /// MoE: renormalise the top-k router weights to sum to 1 (`norm_topk_prob`). When false the
    /// raw softmax mass of the selected experts is used and the output is scaled by it.
    pub norm_topk_prob: bool,
    /// MoE: how the router turns logits into weights — softmax (Mixtral/Qwen) or sigmoid
    /// (DeepSeek-V3/GLM-4.5). Detected, never switched on an architecture string.
    pub scoring: MoeScoring,
    /// MoE: the always-on shared expert's ffn width; 0 when the model has none.
    pub shared_dff: usize,
    /// MoE: `routed_scaling_factor` — DeepSeek multiplies the routed mixture by this after
    /// renormalisation. 1.0 everywhere else.
    pub routed_scale: f32,
    /// **HYBRID: the gated-delta-net shape**, `None` on a pure-attention model. When set, a layer
    /// is recurrent unless `(il + 1) % full_attn_interval == 0` — but the loader decides that by
    /// TENSOR PRESENCE, so this only carries the dims.
    pub dn: Option<DeltaNetCfg>,
    /// `full_attention_interval`; 0 when the model is not hybrid. Recorded for reporting — the
    /// per-layer kind is read off the checkpoint, not computed from this.
    pub full_attn_interval: usize,
    /// **`attn_output_gate`** — `q_proj` emits `[q(hd), gate(hd)]` interleaved per head and the
    /// attention output is multiplied by `sigmoid(gate)` BEFORE `o_proj`. Qwen3.5/3.8.
    pub attn_gate: bool,
    /// Rotary dims actually rotated (`rope.dimension_count`), which is `partial_rotary_factor · hd`
    /// — 64 of 256 on Qwen3.8. 0 = rotate the whole head.
    pub rope_dims: usize,
    /// **HYPER-CONNECTIONS stream count** (`hyper_connection.count`), 0 = none. Qwen4 (`qwen4exp`)
    /// keeps `hc` parallel residual streams where a llama keeps one, with two learned mix modules
    /// per block (attn, ffn) and one at the head; the per-layer norms are GONE — the hc norm inside
    /// each module replaces them. The forward reads this to pick [`cpu_step_qwen4exp`] over
    /// [`cpu_step_qwen35`].
    pub hc: usize,
    /// Hyper-connections LOW RANK (`hyper_connection.low_rank`, Qwen4: 256): the hc mix's
    /// down projection feeds a `hc_lr`-wide bottleneck before `hc_up`. DeepSeek-V4 omits the key
    /// and runs full rank; Qwen4 does not.
    pub hc_low_rank: usize,
    /// Sparse-indexer heads per attention layer (`attention.indexer.head_count`, Qwen4: 4).
    /// 0 = no indexer tensors were loaded, so attention is dense.
    pub idx_heads: usize,
    /// Sparse-indexer head width (`attention.indexer.key_length`, Qwen4: 128).
    pub idx_dim: usize,
    /// Sparse-indexer budget (`attention.indexer.top_k`, Qwen4: 2048): cells attended per token,
    /// taken as top `top_k / compress[l]` POOLS plus the incomplete tail.
    pub idx_top_k: usize,
    /// Per-layer QSA compress ratio (`attention.compress_ratios`, Qwen4: 4 at every attention
    /// layer, 0 elsewhere): the indexer keys of `r` consecutive cells are pooled into ONE key,
    /// and selection picks whole pools. Length `layers`; `0` = dense attention at that layer.
    pub compress: Vec<usize>,
    /// **PLE (n-gram hash embedding) config** — `Some` only when the GGUF carries the `ple.*`
    /// key group. Qwen4 puts one PLE module on one block (a linear-attention block: its conv
    /// history lives in that layer's recurrent row).
    pub ple: Option<PleCfg>,
}

/// The PLE n-gram hash embedding's shape constants, read straight off the GGUF metadata keys.
#[derive(Clone, Debug)]
pub struct PleCfg {
    /// `ple.ngram_size` (3): the biggest n-gram the hash mixes.
    pub ngram_size: usize,
    /// `ple.heads_per_ngram` (8): hash tables per n-gram; the rest are bigger n-grams of the same
    /// tokens, so `heads = (ngram_size − 1) · heads_per_ngram`.
    pub heads_per_ngram: usize,
    /// `ple.conv_kernel` (4): the depthwise conv that runs after the gated mix.
    pub conv_kernel: usize,
    /// `ple.eos_token_id`: an EOS (or a missing predecessor) in the window resets the n-gram.
    pub eos_token: usize,
    /// `ple.image_token_id`: what an embedding batch hashes as (falls back to `eos_token`).
    pub image_token: usize,
    /// `embedding_length_per_layer_input` (128): one table row's width.
    pub head_dim: usize,
    /// `ple.layer_multipliers` — one u64 per n-gram position, XORed into the hash.
    pub multipliers: Vec<u64>,
    /// `ple.head_offsets` — head `h`'s rows start here in the shared table.
    pub head_offsets: Vec<u64>,
    /// `ple.head_vocab_sizes` — head `h`'s row count; `row = hash % vocab + offset`.
    pub head_vocab_sizes: Vec<u64>,
}

impl PleCfg {
    /// Total hash heads: one per (n-gram width, table) pair.
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
}

impl Config {
    /// True when the checkpoint is an MLA (GLM-style) model — the only condition under which the
    /// MLA fields and the `*_glm` forwards are read.
    pub fn is_mla(&self) -> bool {
        self.q_lora > 0
    }
    /// The non-rotary part of the QK head.
    pub fn qk_nope(&self) -> usize {
        self.hd - self.qk_rope
    }
    /// The full QK head width.
    pub fn qk_head(&self) -> usize {
        self.hd
    }
}

/// One projection prepared for the GPU (f16 col-major words, or the q4/q2 DP4A k-packed chart +
/// f16-packed (d, lo)), and optionally the CPU f32 dequant the f64 reference runs on.
#[derive(Clone)]
pub struct Proj {
    pub words: Vec<u32>,
    pub dm: Vec<u32>, // chart carriers: f16-packed (d, lo) word per (block, row); empty for f16
    /// The dm chart decoded to f32 pairs `(d, lo)` at pack time — the CPU hot loop reads THESE
    /// (the software f16 decode per (block, row) was ~31M scalar bit-twiddles per token).
    /// +2 bits/weight of memory. Empty iff `dm` is empty.
    pub dmf: Vec<f32>,
    /// ROW-major CPU repack of a Q4 chart, llama.cpp's byte-plane layout: per row, per 32-block,
    /// 16 bytes with low nibble = w[j], high nibble = w[j+16] — what the AVX2 maddubs kernel
    /// streams (their kernel: ~0.16 instr/MAC; the col-major words force ~0.75). Built only for
    /// 4-bit charts; empty otherwise (the portable col-major path runs instead).
    pub rowq: Vec<u8>,
    /// 2-BIT row chart (lever B): codes `{0..3}` packed 4/byte — 8 bytes per 32-block, `m*k/4` total,
    /// HALF the `rowq` stream. Exact for ternary (3 levels fit 2 bits). Empty unless the 2-bit packer
    /// built it; when present the `row_dot_q2_avx2` kernel streams it instead of `rowq`.
    pub rowq2: Vec<u8>,
    /// **SUPERBLOCK 2-bit ternary chart** — the same `m·k/4` bytes of codes as `rowq2`, but ONE f16
    /// scale per **256** weights (`dsb`) instead of the affine `(d, lo)` pair per 32. The format
    /// llama.cpp calls `block_tq2_0`. Scale metadata drops from 1.0000 to 0.0625 bits/weight (2.0625
    /// bpw total vs 3.0000), and the kernel's per-32 scale broadcast + `lo·Σx` epilogue collapse into
    /// one broadcast and one integer offset per 256. Empty unless a `q2sb` packer built it; when
    /// present it takes priority over `rowq2` in the matvec/matmat dispatch.
    ///
    /// LAYOUT (chosen to match `ggml_vec_dot_tq2_0_q8_K`'s unpack, which is one `srli`+`and` per
    /// plane instead of the `srlv_epi64` broadcast `rowq2` needs): the row is a run of 128-weight
    /// UNITS of 32 bytes. Byte `i` of a unit holds, at bit offset `2p`, the code of weight
    /// `unit·128 + 32p + i` — four 32-wide planes per unit. A superblock is TWO units; when
    /// `(k/128)` is odd the last superblock is a single unit (`k = 896` ⇒ 7 units ⇒ 4 scales).
    pub rowq2s: Vec<u8>,
    /// Row-major **f16** superblock scale for `rowq2s`: `q2sb_scales_per_row(k)` per row. The chart is
    /// SYMMETRIC ternary — `w = s·(code − 1)`, `code ∈ {0,1,2}` — so there is no second (`lo`) stream;
    /// the `−s·Σx` term is an INTEGER `Σq` subtraction inside the kernel, not a float epilogue.
    pub dsb: Vec<u16>,
    /// ROW-major **f16** CPU chart (`m*k` half bits): the first-class serving carrier for a
    /// FULL-PRECISION tensor (e.g. Bonsai's bf16 lm_head). The AVX2/F16C kernel streams it
    /// (`cvtph_ps` + FMA, half the f32 mirror's bandwidth); a scalar walk is the portable face.
    /// bf16→f16 is exact for every value in f16's normal range (f16 carries MORE mantissa).
    /// Empty unless built by [`f16_row_proj`]. The f32 `cpu` mirror stays a REFERENCE face —
    /// serving never dispatches on it when `rowh` is present.
    pub rowh: Vec<u16>,
    /// **The FILE'S OWN BLOCKS — the native face.** The tensor's GGML storage bytes kept
    /// VERBATIM (the Q5_K / Q6_K / Q8_0 analogue of the Q4_K passthrough's 1:1 repack into
    /// `rowq`): zero added weight error at the file's own bits per weight (5.5 / 6.6 / 8.5)
    /// instead of `rowh`'s 16. The point is the experts' `ffn_down_exps` slab — 8.42 GB of Q5_K
    /// that f16 holds at 31.8 GB and the old chart quantized at ~+8% weight RMS. The row dot
    /// goes through [`crate::serve::model::matvec::native_row_dot`], which hands the row's
    /// blocks to apeiron's exported `q8act_*_row_fast` kernels — the same int8-per-32
    /// activation plan the Q4_K chart already feeds `row_dot_q4_avx2`, now with the file's own
    /// super-block scales decoded inside the kernel. Rows are `k/qk` whole blocks; `rown_ty` is
    /// the ggml type id (`Q5_K` = 13, `Q6_K` = 14, `Q8_0` = 8).
    pub rown: Vec<u8>,
    /// The GGML type id of [`Proj::rown`] (0 when the native face is absent).
    pub rown_ty: u32,
    /// **Lloyd CODEBOOK carrier** — the codebook as `2^bits` Q32.32 `i64` words (apeiron
    /// `learn::code::lloyd`, laws L1–L7) and, beside it, the packed codes and the per-(row,
    /// block) scales. Filled ONLY at load by `codebook::apply_codebook_fit`, behind
    /// `SERVEFOLD_CODEBOOK_BITS` (2..=8; unset = off; `SERVEFOLD_CODEBOOK_ITERS`,
    /// `SERVEFOLD_CODEBOOK_BLOCK`) — and the fit releases every chart face it replaces, so a
    /// non-empty `cb` is the projection's whole serving face. The row kernels stream
    /// `w = cb[code]·2^-32·s`: a table word per weight, scaled by the weight block's absmax.
    pub cb: Vec<i64>,
    /// The codebook face's codes, ROW MAJOR and PACKED ([`cb_row_bytes`]): [`cb_code_at`]
    /// decodes byte `j` — two nibbles per byte at bits ≤ 4, four codes per three bytes at 6,
    /// one byte per code at 5/7/8. Row `r` sits at `cbc[r · cb_row_bytes(k, bits) ..]`.
    pub cbc: Vec<u8>,
    /// The codebook face's per-(row, weight-block) scales, ROW MAJOR as f16 bits:
    /// `cbs[r·blocks + b]` scales the `SERVEFOLD_CODEBOOK_BLOCK` weights (default 128) of row
    /// `r` inside block `b`. The fit divided by exactly this scale, so serve reconstructs
    /// `w = cb[code]·2^-32·s` against the values the fit optimised. Empty when the f32 arm
    /// below is filled — exactly one of the two arms is the face's scale stream.
    pub cbs: Vec<u16>,
    /// The same scales stored f32 (`+32/block` bits/weight instead of `+16/block`): the arm a
    /// load takes when the f16 rounding of the absmax measurably costs error. The slice
    /// measurement picks the default; this field is the fallback the measurement reads.
    pub cbs32: Vec<f32>,
    /// Row-major per-(row, block) scales `d` / offset `lo` (the col-major dmf strides `m` per
    /// block in a row-streaming kernel — these are its cache-friendly twins).
    /// Row-major per-(row, block) scale `d` / offset `lo`, stored as **f16 bits** (the chart's scales
    /// are already f16-rounded at pack time, so this is bit-exact for the q4/tern3 carrier and halves
    /// the per-token scale STREAM: 2 f16 per 32-block = 1 bit/weight vs the old f32's 2). The AVX2
    /// kernel widens f16→f32 per block (2 converts/block, negligible vs the 16 maddubs).
    pub dfr: Vec<u16>,
    pub lofr: Vec<u16>,
    /// **The TWO-LEVEL scale face** — 8-bit sub-scales against a per-ROW f16 super-pair, replacing
    /// the two f16 in `dfr`/`lofr`. Interleaved `(d8, lo8)` per (row, block): `qsub[(r·blocks + b)·2]`
    /// is `d`'s u8 magnitude, `+1` is `lo`'s i8 (stored as u8), both against `qsup`.
    ///
    /// **This is the 0.5 bits/weight that made a "4-bit" chart stream 5.0.** Two f16 per 32-block is
    /// 4 bytes = 1.0 bit/weight; `block_q4_K` spends 16 bytes per 256 where we spent 32, and lands at
    /// 4.5 where we landed at 5.0. The codes were never the difference.
    ///
    /// **8 bits per sub-scale where `block_q4_K` affords 6**, and that is the point rather than a
    /// coincidence: their super-block is 256 weights, so the scale stream must pay for a super-pair
    /// every 256; a per-ROW super-pair amortises to 4 bytes against k/2 code bytes — nothing at
    /// k = 5120 — so the same 4.5 bits/weight buys two more bits of sub-scale precision.
    pub qsub: Vec<u8>,
    /// `(d_super, lo_super)` as f16 bits, TWO per row — the level the `qsub` bytes are quantised
    /// against. Empty unless `qsub` is.
    pub qsup: Vec<u16>,
    pub cpu: Vec<f32>,
    pub m: usize,
    pub k: usize,
    /// 3-trit basis: three Q2 plane charts `(words, dm)` at place values {1,3,9}. Empty otherwise;
    /// the GPU matmul runs these three ternary gemvs and sums (`dot_plane_sum`).
    pub planes: Vec<(Vec<u32>, Vec<u32>)>,
    /// **PQ2_0 AS STORED — the rotated-basis face** (Orca item 523; [`Pq2AsStored`]). A PrismML
    /// GGUF's folded ternary tensor held as its own 34-byte blocks, with the fold's contract: the
    /// dispatch applies the fold to the ACTIVATION and runs apeiron's chart fold over the
    /// stored blocks ([`Pq2AsStored::chart_fold_matvec`]; PR #84's per-weight kernel behind it is
    /// `cfg(test)`). Nothing dequantized, requantized or un-rotated; every other face of such a
    /// `Proj` is empty, and the release build has no dequantizer that could fill one. `None` on
    /// every other carrier.
    pub pq2: Option<Box<Pq2AsStored>>,
}

impl Proj {
    /// **Release the CPU-ONLY weight mirrors, keeping what the device chart needs.**
    ///
    /// A `Proj` carries several representations of the same weights: `words`/`dm` (what the GPU
    /// uploads), and `dmf`/`rowq`/`rowq2`/`qsub`/`qsup`/`cpu` (what the CPU kernels stream). After
    /// `GpuDecode::new` has uploaded, the second group is read by nothing on the device path — but
    /// nothing dropped it, so it stayed resident for the process's life.
    ///
    /// MEASURED 2026-08-18: Qwen3.5-0.8B held **3.7 GiB** of non-KV resident set for a ~0.5 GB
    /// packed model, and Qwen3.8-27B held **~15.2 GiB** beside its 8.12 GiB of KV — which is the
    /// difference between a 256K context and a much longer one, since both compete for the same
    /// ~25 GB of spendable RAM.
    ///
    /// `words`, `dm` and `planes` are KEPT: `carrier_of` inspects their lengths to decide a
    /// projection's carrier, and re-deriving that would be a second opinion on a question the pack
    /// already answered.
    ///
    /// `cb`/`cbc`/`cbs`/`cbs32` join `rowq` in the dropped group: all are CPU faces with no
    /// device chart, so under `SERVEFOLD_GPU_ONLY` a codebook-carried projection — which has
    /// nothing else — is left with no face at all. That is the flag's documented trade ("makes
    /// the CPU decode paths unable to run") taken one step further, and it is stated here rather
    /// than discovered.
    pub fn release_cpu_mirrors(&mut self) -> usize {
        let freed = self.dmf.capacity() * 4
            + self.rowq.capacity()
            + self.rowq2.capacity()
            + self.rown.capacity()
            + self.cb.capacity() * 8
            + self.cbc.capacity()
            + self.cbs.capacity() * 2
            + self.cbs32.capacity() * 4
            + self.qsub.capacity()
            + self.qsup.capacity() * 2
            + self.cpu.capacity() * 4;
        self.dmf = Vec::new();
        self.rowq = Vec::new();
        self.rowq2 = Vec::new();
        self.rown = Vec::new();
        self.cb = Vec::new();
        self.cbc = Vec::new();
        self.cbs = Vec::new();
        self.cbs32 = Vec::new();
        self.qsub = Vec::new();
        self.qsup = Vec::new();
        self.cpu = Vec::new();
        freed
    }

    /// An all-empty projection — no chart, no mirror. The MLA slots on a non-MLA model.
    pub fn empty() -> Proj {
        Proj {
            words: vec![],
            dm: vec![],
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            cb: vec![],
            cbc: vec![],
            cbs: vec![],
            cbs32: vec![],
            dfr: vec![],
            lofr: vec![],
            cpu: vec![],
            m: 0,
            k: 0,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    }

    /// A projection whose ONLY face is a folded PQ2_0 tensor as stored: `m` rows of `k` weights
    /// read off the file's blocks, the fold applied to the activation by the dispatch.
    pub fn pq2_as_stored(face: Pq2AsStored) -> Proj {
        let mut p = Proj::empty();
        p.m = face.m;
        p.k = face.k;
        p.pq2 = Some(Box::new(face));
        p
    }

    /// **Which stream `cpu_matvec_f32` will actually walk** — the dispatch order at
    /// [`cpu_matvec_f32_with`], named, so a harness can print it instead of guessing.
    ///
    /// `"f32-mirror"` means NO packed kernel reads this chart: the forward dequantizes through
    /// `Proj.cpu` at 32 bits/weight and every number the run prints is a measurement of `cpu`.
    ///
    /// **Whether that is the design or a defect is not a property of this function — it is
    /// [`declared_cpu_face`], and only that table answers it.** The rule this doc used to state
    /// ("F16 is the design, a CHART carrier is a defect") reads the wrong predicate:
    /// `Carrier::is_chart()` (`apeiron::gpu::simt:447`) is `Q8 | Q4 | Q2` and is about the **DEVICE**
    /// DP4A chart, which `Carrier::Q8` genuinely has and genuinely serves on — `gpu.rs:403`,
    /// *"tern3 now IS a Q8 chart … run it through the normal Q8 path"*. On the CPU there are exactly
    /// two row kernels, `row_dot_q4_avx2` and `row_dot_q2_avx2`, so the old rule classed `Q8` as a
    /// defect for a chart it does not have on this side of the machine.
    ///
    /// **`"codebook"`** — the Lloyd codebook face (`Proj::cb`/`Proj::cbc`, fit at load behind
    /// `SERVEFOLD_CODEBOOK_BITS`) — sits FIRST: the fit releases every chart face it replaces,
    /// so a non-empty `cb` is the whole serving face and no chart can compete with it.
    pub fn cpu_face(&self) -> &'static str {
        if self.pq2.is_some() {
            "pq2-as-stored"
        } else if !self.cb.is_empty() {
            "codebook"
        } else if !self.rowh.is_empty() {
            "rowh"
        } else if !self.rowq2s.is_empty() {
            "rowq2s"
        } else if !self.rown.is_empty() {
            "native"
        } else if !self.rowq2.is_empty() {
            "rowq2"
        } else if !self.rowq.is_empty() {
            "rowq"
        } else {
            "f32-mirror"
        }
    }

    /// [`Proj::cpu_face`] **with the streams that face reads required non-empty** — the same
    /// dispatch chain, asked whether it can actually serve. `None` means every chart the CPU
    /// dispatch reads is empty: a GPU-only or dead-face-shed `Proj` (a reference-carrier load
    /// without its mirror, a face the shed released). The tier fetch refuses such an expert
    /// with this name in the error, and the matvec refuses it instead of indexing an empty
    /// stream — the failure names the face kind at the boundary, never inside a worker.
    pub fn served_cpu_face(&self) -> Option<&'static str> {
        if let Some(pq) = &self.pq2 {
            return (!pq.raw.is_empty()).then_some("pq2-as-stored");
        }
        if !self.cb.is_empty() {
            (!self.cbc.is_empty() && (!self.cbs.is_empty() || !self.cbs32.is_empty()))
                .then_some("codebook")
        } else if !self.rowh.is_empty() {
            Some("rowh")
        } else if !self.rowq2s.is_empty() {
            (!self.dsb.is_empty()).then_some("rowq2s")
        } else if !self.rown.is_empty() {
            // The NATIVE face — the file's own block bytes; the dispatch serves it through
            // apeiron's q8act row kernels, and the bytes are the whole payload, so a non-empty
            // `rown` of a served family always serves.
            Some("native")
        } else if !self.rowq2.is_empty() {
            ((!self.dfr.is_empty() && !self.lofr.is_empty()) || !self.qsub.is_empty())
                .then_some("rowq2")
        } else if !self.rowq.is_empty() {
            ((!self.dfr.is_empty() && !self.lofr.is_empty()) || !self.qsub.is_empty())
                .then_some("rowq")
        } else {
            (!self.cpu.is_empty()).then_some("f32-mirror")
        }
    }

    /// Resident heap bytes of this projection, per FACE — the accounting unit for the resident-memory
    /// budget (`ROADMAP`'s 4–6 GB beside a game). Every `Vec` in the struct is named exactly once, so
    /// the sum is the whole `Proj`; a new carrier field that is not added here shows up as a gap
    /// between this total and RSS rather than being silently uncounted.
    pub fn face_bytes(&self) -> [(&'static str, usize); 18] {
        let sz = |n: usize, w: usize| n * w;
        [
            ("words", sz(self.words.len(), 4)),
            ("dm", sz(self.dm.len(), 4)),
            ("dmf", sz(self.dmf.len(), 4)),
            ("rowq", self.rowq.len()),
            ("rowq2", self.rowq2.len()),
            ("rowq2s", self.rowq2s.len()),
            ("dsb", sz(self.dsb.len(), 2)),
            ("rowh", sz(self.rowh.len(), 2)),
            ("rown", self.rown.len()),
            ("cb", sz(self.cb.len(), 8)),
            ("cbc", self.cbc.len()),
            ("cbs", sz(self.cbs.len(), 2)),
            ("cbs32", sz(self.cbs32.len(), 4)),
            ("dfr", sz(self.dfr.len(), 2)),
            ("lofr", sz(self.lofr.len(), 2)),
            ("cpu-f32-mirror", sz(self.cpu.len(), 4)),
            (
                "planes",
                self.planes
                    .iter()
                    .map(|(w, d)| (w.len() + d.len()) * 4)
                    .sum(),
            ),
            (
                "pq2-as-stored",
                self.pq2.as_ref().map_or(0, |p| p.raw.len()),
            ),
        ]
    }
}
pub struct LayerW {
    pub qkv: Proj,
    pub qkv_bias: Option<Vec<f32>>,
    pub o: Proj,
    pub gateup: Proj,
    pub down: Proj,
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// MLA Q down-projection (empty = standard attention). Merged from Clay's GLM/MLA lane.
    pub qa: Proj,
    /// MLA Q up-projection; empty when not MLA.
    pub qb: Proj,
    /// MLA KV down-projection; empty when not MLA.
    pub kva: Proj,
    /// MLA KV up-projection; empty when not MLA.
    pub kvb: Proj,
    /// MLA Q-latent norm; empty when not MLA.
    pub qa_ln: Vec<f32>,
    /// MLA KV-latent norm; empty when not MLA.
    pub kva_ln: Vec<f32>,
    /// Per-layer FFN intermediate dimension (dense vs MoE dff differ). Read only on the MLA
    /// forwards; the standard forward uses `cfg.dff`.
    pub dff: usize,
    /// **MoE router** — `[n_experts, hidden]`, the logits the top-k selection reads. Empty when
    /// dense.
    pub router: Proj,
    /// **MoE experts**, one slot per expert, index-stable with the router's output: a resident
    /// slot holds the expert's own packed `gateup`/`down` (deliberately per-expert and contiguous
    /// — not one fused `[n_experts * moe_dff, hidden]` chart, whose word layout
    /// `words[(kk/pack)*m + rr]` would stride each expert's bytes across the whole tensor, while
    /// `results/moe-route-locality.md` prices a cache whose whole premise is that ONE expert is
    /// ONE contiguous 1.5 MB transfer, measured at 96% of bulk PCIe bandwidth). A non-resident
    /// slot — only behind `SERVEFOLD_MOE_TIERS` — holds the file location instead and costs zero
    /// resident bytes until it is fetched.
    pub experts: Vec<ExpertSlot>,
    /// **The MoE tier table** (`SERVEFOLD_MOE_TIERS=<bytes>`): one tier id per expert beside the
    /// list above (0 = device budget, 1 = CPU-resident budget, 2 = disk), the per-expert plan
    /// bytes the plan was priced at, and the fetch path (checkpoint reader + per-layer LRU).
    /// `None` = the gate is off: every slot above is [`ExpertSlot::Resident`] and the model is
    /// byte-for-byte the pre-tiers one. An `Arc` so the layer-ahead prefetch
    /// (`SERVEFOLD_ROUTE_HEADS`) can hand the table to its background fetch threads, which
    /// outlive the routed call that issued them.
    pub tiers: Option<Arc<TierTable>>,
    /// **The always-on shared expert**, run for every token outside the top-k. `None` when the
    /// model has none (Mixtral) — present on Qwen2/3-MoE, DeepSeek, GLM.
    pub shared: Option<ExpertW>,
    /// The shared expert's own sigmoid gate (Qwen2-MoE `shared_expert_gate`), `[1, hidden]`.
    /// Empty when the shared expert is added unscaled.
    pub shared_gate: Proj,
    /// **Router bias** — DeepSeek-V3 / GLM-4.5 `e_score_correction_bias`, `[n_experts]`. It steers
    /// SELECTION only; the mixture weight is the unbiased score.
    pub router_bias: Option<Vec<f32>>,
    /// **This layer is a gated delta-net layer** — `Some` replaces `qkv`/`o` entirely.
    pub dn: Option<DeltaNetW>,
    /// **Hyper-connection mix modules** (Qwen4 `qwen4exp`) — `Some` replaces `ln1`/`ln2`, which
    /// stay empty: the hc norm inside each module IS this block's norm. One module before the
    /// token mixer, one before the FFN.
    pub hc: Option<LayerHc>,
    /// **The sparse indexer** (QSA) on an attention layer — `Some` adds the projections the
    /// selection scores with. The attention q/k/v/o weights are unchanged.
    pub idx: Option<IdxW>,
    /// **The PLE n-gram hash module** — `Some` on its one block only.
    pub ple: Option<PleW>,
}

/// One hyper-connection mix module: grouped norm gain `[n_embd · hc]`, a low-rank gate
/// `up [hc_lr, hc_dim]`, and the MERGED `down_inject [hc_dim, hc_lr + hc]` — the down rows that
/// feed the bottleneck and the inject rows that scatter the block output back onto the streams,
/// one tensor because both read the same normed input.
#[derive(Clone)]
pub struct HcMod {
    /// `[n_embd · hc]` grouped-norm gain, already carrying the converter's folded `+1`.
    pub norm: Vec<f32>,
    /// `[hc_lr, hc_dim]` — the gate's up projection.
    pub up: Proj,
    /// `[hc_dim, hc_lr + hc]` — down rows `[..hc_lr]`, inject rows `[hc_lr..]`.
    pub down_inject: Proj,
}

/// A block's two hc modules.
#[derive(Clone)]
pub struct LayerHc {
    pub attn: HcMod,
    pub ffn: HcMod,
}

/// The sparse indexer's projections on one attention layer.
#[derive(Clone)]
pub struct IdxW {
    /// `[idx_heads · idx_dim, n_embd]` — one query per head.
    pub q: Proj,
    /// `[idx_dim, n_embd]` — the raw key written to the indexer cache.
    pub k: Proj,
    /// `[idx_dim]` — RMS gain on q (per head) and on each pooled key.
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// The PLE module's weights on its one block.
#[derive(Clone)]
pub struct PleW {
    /// `[hc_dim, n_embd]` — the key projection over the gathered hash rows.
    pub key: Proj,
    /// `[n_embd, n_embd]` — the gated value projection.
    pub value: Proj,
    /// `[n_embd · hc]` grouped-norm gains (key, query, post-mix), `+1` folded.
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[hc_dim][conv_kernel]` channel-major taps, dilated by the n-gram size in the forward.
    pub conv1d: Vec<f32>,
}

/// **The PLE n-gram hash table, still ON DISK.** Qwen4's ships as 160 M rows × 128 dims
/// (IQ4_NL, 11.5 GB — its own GGUF split), and a token gathers ≤ 16 of those rows: holding the
/// table resident is 11.5 GB for four reads' worth of bytes. So this keeps the file handle and
/// seeks, exactly what [`crate::serve::gguf::Gguf::tensor_bytes_prefix`] does per tensor —
/// streaming at ROW granularity instead. A row is 4 whole 32-blocks (128 dims), so a gather
/// never splits a block.
pub struct PleTable {
    pub path: String,
    /// Data-section offset of the table tensor in `path`.
    pub at: u64,
    pub ggml_type: u32,
    /// Row width in elements (`ple.head_dim`).
    pub dim: usize,
    /// Rows in the table (the converter pads past the largest head range).
    pub rows: usize,
    file: std::sync::Mutex<std::fs::File>,
}

impl PleTable {
    pub fn open(
        path: &str,
        at: u64,
        ggml_type: u32,
        dim: usize,
        rows: usize,
    ) -> std::io::Result<PleTable> {
        Ok(PleTable {
            path: path.to_string(),
            at,
            ggml_type,
            dim,
            rows,
            file: std::sync::Mutex::new(std::fs::File::open(path)?),
        })
    }

    /// Bytes of one row's storage, or `None` for a type this gather cannot stream.
    fn row_bytes(&self) -> Option<usize> {
        let (qk, bb) = crate::serve::gguf::block_geom(self.ggml_type)?;
        self.dim.is_multiple_of(qk).then(|| self.dim / qk * bb)
    }

    /// Gather `ids` rows into `out` (row-major, `ids.len() × dim` f32), reading one row at a time
    /// through the shared handle. Out-of-range ids read as zeros — a caller bug, not a padding
    /// rule, so it panics first.
    pub fn gather(&self, ids: &[usize], out: &mut [f32]) -> Result<(), String> {
        use std::io::{Read, Seek};
        let rb = self
            .row_bytes()
            .ok_or_else(|| format!("ple table: cannot stream ggml type {}", self.ggml_type))?;
        let mut f = self.file.lock().unwrap();
        let mut raw = vec![0u8; rb];
        let mut i = 0usize;
        for &id in ids.iter() {
            assert!(
                id < self.rows,
                "ple row {id} past the table's {} rows",
                self.rows
            );
            f.seek(std::io::SeekFrom::Start(self.at + id as u64 * rb as u64))
                .map_err(|e| e.to_string())?;
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let row = crate::serve::gguf::dequant_iq4_nl(&raw, self.dim);
            out[i..i + self.dim].copy_from_slice(&row);
            i += self.dim;
        }
        Ok(())
    }
}

/// **A quantized ROW table held in its RAW checkpoint bytes, dequantized a row at a time.**
/// Qwen4's `token_embd` is IQ4_NL (4.5 bpw): packing it would hold BOTH a 2 GB f32 mirror (the
/// gather reads `Proj.cpu`) and the chart, and dequantizing it to f32 for the packer is a 2 GB
/// transient. 286 MB of raw bytes with a per-row dequant is the whole cost — the same arithmetic
/// [`PleTable::gather`] does across a file handle, here against resident memory.
pub struct RawRows {
    /// The checkpoint bytes of the whole tensor, in storage order.
    pub raw: Vec<u8>,
    pub ggml_type: u32,
    /// Row width in elements.
    pub dim: usize,
    pub rows: usize,
}

impl RawRows {
    /// Dequantize row `id` into `out` (`out.len() == dim`). The row must be a whole number of
    /// storage blocks — an IQ4_NL row of 128 dims is 4 whole blocks, which is why this works.
    pub fn row_into(&self, id: usize, out: &mut [f32]) {
        assert!(id < self.rows, "raw row {id} past {} rows", self.rows);
        let (qk, bb) = crate::serve::gguf::block_geom(self.ggml_type).expect("raw row type");
        assert!(
            self.dim.is_multiple_of(qk),
            "raw row width {} is not whole {qk}-blocks — a gather would split a block",
            self.dim
        );
        let b0 = id * (self.dim / qk);
        let raw = &self.raw[b0 * bb..(b0 + self.dim / qk) * bb];
        let r = crate::serve::gguf::dequant_raw("raw row", self.ggml_type, raw, self.dim)
            .expect("raw row dequant");
        out.copy_from_slice(&r);
    }
}

/// One MoE expert's FFN pair. Layout note in [`LayerW::experts`]: kept per-expert and contiguous
/// so that a cache fill is a single copy.
#[derive(Clone)]
pub struct ExpertW {
    pub gateup: Proj,
    pub down: Proj,
}

/// A GGUF expert's slab of its layer's three FUSED tensors (`ffn_{gate,up,down}_exps.weight`):
/// element offsets and lengths of expert e's contiguous slab in each. GGUF stores a layer's
/// experts along the LAST dimension with the per-expert slab contiguous, so slab `e` starts at
/// `e·hidden·moe_dff` (gate/up) and `e·moe_dff·hidden` (down); the count is a whole number of the
/// tensor's storage blocks, which is what makes a slice dequantizable at all. The safetensors
/// path has one whole tensor per expert and carries `None`.
#[derive(Clone, Debug)]
pub struct ExpertSlab {
    pub gate_off: u64,
    pub gate_len: u64,
    pub up_off: u64,
    pub up_len: u64,
    pub down_off: u64,
    pub down_len: u64,
}

/// Where a NON-resident expert's weights live: the checkpoint directory the loader read it from,
/// its index in its layer, and the three tensor names — everything a fetch needs to re-read and
/// re-pack the expert exactly as the load loop did. For a GGUF checkpoint the three names are the
/// layer's fused expert tensors and [`ExpertLoc::slab`] names the expert's slab inside each.
#[derive(Clone, Debug)]
pub struct ExpertLoc {
    pub dir: String,
    pub layer: usize,
    pub expert: usize,
    pub gate: String,
    pub up: String,
    pub down: String,
    /// the expert's slab of each fused tensor, on the GGUF path
    pub slab: Option<ExpertSlab>,
}

/// One expert slot on [`LayerW`]: resident ([`ExpertW`], packed, per-expert contiguous) or a file
/// location ([`ExpertLoc`], boxed — the cold variant — fetched on demand behind
/// `SERVEFOLD_MOE_TIERS`).
#[allow(
    clippy::large_enum_variant,
    reason = "the resident slot IS the payload: `ExpertW` stays inline so one expert's packed \
              charts stay one contiguous block (the premise `results/moe-route-locality.md` \
              prices), and boxing it would put a pointer hop on the FFN hot path. `ExpertLoc` \
              is already boxed; the size difference is the tiered slice's whole point."
)]
pub enum ExpertSlot {
    Resident(ExpertW),
    OnDisk(Box<ExpertLoc>),
}

impl ExpertSlot {
    /// The packed weights, when this slot is resident.
    pub fn resident(&self) -> Option<&ExpertW> {
        match self {
            ExpertSlot::Resident(w) => Some(w),
            ExpertSlot::OnDisk(_) => None,
        }
    }
    /// Mutable variant, for the load-time face sheds.
    pub fn resident_mut(&mut self) -> Option<&mut ExpertW> {
        match self {
            ExpertSlot::Resident(w) => Some(w),
            ExpertSlot::OnDisk(_) => None,
        }
    }
    /// The file location, when this slot is non-resident.
    pub fn loc(&self) -> Option<&ExpertLoc> {
        match self {
            ExpertSlot::Resident(_) => None,
            ExpertSlot::OnDisk(loc) => Some(loc),
        }
    }
}

impl LayerW {
    /// The resident experts, in expert order — what the byte walkers and the device upload read.
    /// A non-resident slot holds no packed weights and contributes nothing.
    pub fn resident_experts(&self) -> Vec<&ExpertW> {
        self.experts.iter().filter_map(|s| s.resident()).collect()
    }
    /// True when some expert of this layer is a file location.
    pub fn has_on_disk_experts(&self) -> bool {
        self.experts.iter().any(|s| s.loc().is_some())
    }
}

impl Model {
    /// **Release every CPU-only weight mirror across the whole model** — see
    /// [`Proj::release_cpu_mirrors`]. Returns the bytes freed.
    ///
    /// Called after the device context has uploaded, under `SERVEFOLD_GPU_ONLY`, because it makes
    /// the CPU decode paths (`cold`, `spinor`, the f64 reference) unable to run: those stream
    /// exactly the representations this drops. The flag's job is to say that out loud rather than
    /// let a later request find out.
    pub fn release_cpu_mirrors(&mut self) -> usize {
        let mut freed = self.embed.release_cpu_mirrors();
        if let Some(lm) = self.lm.as_mut() {
            freed += lm.release_cpu_mirrors();
        }
        for l in &mut self.layers {
            for p in [
                &mut l.qkv,
                &mut l.o,
                &mut l.gateup,
                &mut l.down,
                &mut l.qa,
                &mut l.qb,
                &mut l.kva,
                &mut l.kvb,
                &mut l.router,
            ] {
                freed += p.release_cpu_mirrors();
            }
            for e in &mut l.experts {
                if let Some(w) = e.resident_mut() {
                    freed += w.gateup.release_cpu_mirrors();
                    freed += w.down.release_cpu_mirrors();
                }
            }
            if let Some(d) = l.dn.as_mut() {
                for p in [&mut d.qkv, &mut d.z, &mut d.beta, &mut d.alpha, &mut d.out] {
                    freed += p.release_cpu_mirrors();
                }
            }
            if let Some(hc) = l.hc.as_mut() {
                for m in [&mut hc.attn, &mut hc.ffn] {
                    freed += m.up.release_cpu_mirrors();
                    freed += m.down_inject.release_cpu_mirrors();
                }
            }
            if let Some(ix) = l.idx.as_mut() {
                freed += ix.q.release_cpu_mirrors();
                freed += ix.k.release_cpu_mirrors();
            }
            if let Some(pl) = l.ple.as_mut() {
                freed += pl.key.release_cpu_mirrors();
                freed += pl.value.release_cpu_mirrors();
            }
        }
        freed
    }
}

pub struct Model {
    pub cfg: Config,
    pub layers: Vec<LayerW>,
    pub embed: Proj,
    pub lm: Option<Proj>,
    pub final_norm: Vec<f32>,
    /// The head's hyper-connection mixer (Qwen4 `output_hc_*`) — there is NO `output_norm`:
    /// this module is the final norm, and `final_norm` stays empty on a qwen4exp load.
    pub head_hc: Option<HcMod>,
    /// The PLE hash table, still on disk — see [`PleTable`]. `None` when the GGUF has no `ple.*`
    /// key group.
    pub ple_table: Option<std::sync::Arc<PleTable>>,
    /// The token embedding as RAW checkpoint rows ([`RawRows`]) — the qwen4exp form of `embed`.
    /// `None` on every other loader, which pack `embed` as a `Proj`.
    pub embed_raw: Option<std::sync::Arc<RawRows>>,
}

impl Proj {
    /// **The bytes a SERVED token streams from this projection** — the narrow face where one exists,
    /// NOT everything the loader happens to hold.
    ///
    /// The f32 mirror is excluded whenever a row chart is present, because no kernel reads it there:
    /// counting it makes every carrier look like 32 bits/weight, which is how a sweep once reported
    /// Q4 at 37 bits/weight — *wider than F32*, the tell that the wrong thing was being measured.
    pub fn served_bytes(&self) -> usize {
        if let Some(pq) = &self.pq2 {
            // the as-stored face: the file's own blocks ARE the whole face (2.125 bits/weight)
            return pq.raw.len();
        }
        if !self.cb.is_empty() {
            // the codebook face: `2^bits` Q32.32 words + the packed codes + one scale per
            // (row, weight block) — f16 (2 B) or f32 (4 B), exactly one arm filled. The fit
            // released every chart it replaced, so this IS the narrow face a token streams,
            // and per weight it reads `bits + 16/block` (`+32/block` on the f32 arm) up to
            // the codebook's own bytes.
            return self.cb.len() * 8 + self.cbc.len() + self.cbs.len() * 2 + self.cbs32.len() * 4;
        }
        if !self.rowq.is_empty() || !self.rowq2.is_empty() || !self.rowq2s.is_empty() {
            self.rowq.len()
                + self.rowq2.len()
                + self.rowq2s.len()
                + self.dsb.len() * 2
                + self.dfr.len() * 2
                + self.lofr.len() * 2
                // the two-level face: one byte per sub-scale, two f16 per ROW (which is why it
                // costs 0.5 bits/weight against the f16 pair's 1.0)
                + self.qsub.len()
                + self.qsup.len() * 2
        } else if !self.rowh.is_empty() {
            self.rowh.len() * 2
        } else if !self.rown.is_empty() {
            // the native face: the file's own block bytes ARE the whole face — the kernel
            // decodes the scales out of them, so there is no side stream
            self.rown.len()
        } else if !self.words.is_empty() {
            self.words.len() * 4
        } else {
            self.cpu.len() * 4
        }
    }
}

impl Model {
    /// **The looked-up embedding row of `tok`, as the model stores it.** The plain path gathers
    /// `embed.cpu`; the as-stored path (a PrismML GGUF whose `token_embd` is PQ2_0 in the rotated
    /// basis) reads the token's blocks and applies the fold's inverse AFTER the lookup — the signed
    /// fold of [`super::hadamard::HadamardFold::inverse_lookup_stored`], no weight value formed — and the qwen4exp
    /// path dequantizes one raw row ([`RawRows::row_into`]). One function, so no forward has to
    /// know which; `out.len() == cfg.hidden`.
    pub fn embed_row(&self, tok: usize) -> Vec<f64> {
        let h = self.cfg.hidden;
        if let Some(pq) = &self.embed.pq2 {
            let rb = pq.row_bytes();
            assert!(tok < pq.m, "token {tok} past the embedding's {} rows", pq.m);
            let mut e = vec![0f32; h];
            pq.fold
                .inverse_lookup_stored(&pq.names[0], h, &pq.raw[tok * rb..(tok + 1) * rb], &mut e)
                .unwrap_or_else(|err| panic!("{}: {err}", pq.names[0]));
            return e.into_iter().map(f64::from).collect();
        }
        if let Some(raw) = &self.embed_raw {
            let mut e = vec![0f32; h];
            raw.row_into(tok, &mut e);
            return e.into_iter().map(f64::from).collect();
        }
        (0..h).map(|i| self.embed.cpu[tok * h + i] as f64).collect()
    }

    /// `(served bytes, weight count)` over every projection — the numerator and denominator of
    /// bits/weight, and the numerator of `tok/s ≈ mem_bw ÷ model_bytes`.
    ///
    /// **MoE experts are counted TOTAL, not active.** The two numbers answer different questions and
    /// conflating them is how a MoE gets called small: total is what must be RESIDENT (the VRAM
    /// question), active is what is STREAMED per token (the bandwidth question). This returns total;
    /// [`Model::active_bytes`] returns the other.
    pub fn served_bytes(&self) -> (usize, usize) {
        let mut b = self.embed.served_bytes() + self.lm.as_ref().map_or(0, Proj::served_bytes);
        let mut n = self.embed.m * self.embed.k + self.lm.as_ref().map_or(0, |p| p.m * p.k);
        let mut add = |p: &Proj| {
            b += p.served_bytes();
            n += p.m * p.k;
        };
        for l in &self.layers {
            for p in [&l.qkv, &l.o, &l.gateup, &l.down, &l.router, &l.shared_gate] {
                add(p);
            }
            for e in &l.experts {
                if let Some(w) = e.resident() {
                    add(&w.gateup);
                    add(&w.down);
                }
            }
            if let Some(sh) = &l.shared {
                add(&sh.gateup);
                add(&sh.down);
            }
            if let Some(d) = &l.dn {
                for p in [&d.qkv, &d.z, &d.beta, &d.alpha, &d.out] {
                    add(p);
                }
            }
            if let Some(hc) = &l.hc {
                for m in [&hc.attn, &hc.ffn] {
                    add(&m.up);
                    add(&m.down_inject);
                }
            }
            if let Some(ix) = &l.idx {
                add(&ix.q);
                add(&ix.k);
            }
            if let Some(pl) = &l.ple {
                add(&pl.key);
                add(&pl.value);
            }
        }
        (b, n)
    }

    /// The bytes ONE token actually streams: dense projections in full, plus only
    /// `n_experts_used` of each MoE layer's experts. This is the number the bandwidth law divides
    /// into — for a dense model it equals [`Model::served_bytes`], and for a sparse one it is the
    /// whole reason the architecture exists.
    pub fn active_bytes(&self) -> usize {
        let mut b = self.embed.served_bytes() + self.lm.as_ref().map_or(0, Proj::served_bytes);
        for l in &self.layers {
            for p in [&l.qkv, &l.o, &l.gateup, &l.down, &l.router, &l.shared_gate] {
                b += p.served_bytes();
            }
            if let Some(sh) = &l.shared {
                b += sh.gateup.served_bytes() + sh.down.served_bytes();
            }
            if let Some(d) = &l.dn {
                for p in [&d.qkv, &d.z, &d.beta, &d.alpha, &d.out] {
                    b += p.served_bytes();
                }
            }
            if let Some(hc) = &l.hc {
                for m in [&hc.attn, &hc.ffn] {
                    b += m.up.served_bytes() + m.down_inject.served_bytes();
                }
            }
            if let Some(ix) = &l.idx {
                b += ix.q.served_bytes() + ix.k.served_bytes();
            }
            if let Some(pl) = &l.ple {
                b += pl.key.served_bytes() + pl.value.served_bytes();
            }
            // the routed half: `n_experts_used` of them, averaged over which ones (they are
            // uniform in shape, so any `used` experts stream the same bytes). The estimate reads
            // the packed resident face; a non-resident expert is a file location until its first
            // fetch prices its bytes into the tier report instead.
            if !l.experts.is_empty() {
                let per = l
                    .experts
                    .iter()
                    .find_map(|s| s.resident())
                    .map_or(0, |w| w.gateup.served_bytes() + w.down.served_bytes());
                b += per * self.cfg.n_experts_used.min(l.experts.len());
            }
        }
        b
    }
}

// The host machinery ported from `servefold` (safetensors mmap, libc, the Vulkan FFI in
// `gpu`) uses `unsafe`, and bedrock's crate-level `[lints.rust] unsafe_code = "deny"`
// forbids it. PR #6 already carried this allow on the stale copy of this module for the
// same reason. Lint attributes propagate to child modules, so this covers all of `serve`.
#![allow(unsafe_code)]
//! servefold — **generation as the B/U streaming fold**: each token folds context into a fixed O(1)
//! fast-weight state; the boundary (the next token) reads off the accumulator; batching is the same
//! fold across requests. The KV cache, where a softmax checkpoint still needs one, is a usage of
//! `hashtrinity`'s dedup/cache face (`FreqMap`/`CoordMap`) — never a bespoke paged/radix allocator.
//! That is the whole differentiator from vLLM/SGLang: the recurrence removes the object they spend
//! their complexity managing.
//!
//! The inference application over the two substrate crates — `hashtrinity` (the Web) and `modelfold`
//! (emit·carrier·fold). Load a checkpoint at any precision, run the forward or the O(1) recurrence,
//! read logits/features. The host machinery (safetensors load, per-carrier quantize, the CPU forward
//! and the fast-weight recurrence) lives in [`model`]; [`Engine`] is the stable API over it that a
//! CLI, a benchmark, or an HTTP server all drive the same way — no env-vars, no example-local glue.

// Dense ported host machinery (safetensors reader, the f64 reference forward); its many pub fields
// are self-describing — exempt from the crate's missing_docs lint, as hashtrinity does for `runtime`.
/// The GGUF reader + the PQ2_0 ternary dequantizer (the fork-only ggml type 142).
/// Serving a fold-trained byte count model (`countlm.seed`) through the OpenAI-shaped routes.
pub mod countlm_serve;
/// Pure-Rust closed-form non-causal decider readout over `apeiron` (`syrk_fold`, `chol_solve`,
/// `top_eigh`) and `CountLM`, serving `/health`, `/decide`, and `/search`.
pub mod decider;
#[cfg(test)]
mod decider_image_tests;
pub mod gguf;
/// ggml's i-quant codebooks, GENERATED from `ggml-common.h` by `scripts/gen-ggml-tables.py`.
pub mod gguf_tables;
/// The GPU decode primitives (recorded dispatch machinery). Feature-gated: the host forward and the
/// CPU decode need no Vulkan. Shared by `examples/simt_decode` and the served GPU branch.
#[cfg(feature = "gpu")]
pub mod gpu;
/// The chunked prefill on the qwen4exp device chain (Orca item 578): apeiron's batched
/// kernels composed with the chain's own per-row kernels, the state carried chunk to chunk.
#[cfg(feature = "gpu")]
pub mod gpu_chunk;
/// The VRAM hot-expert pool's device half (`SERVEFOLD_VRAM_POOL=1`, feature `gpu`): buffers, the
/// per-expert gemvs, the per-layer chain. The GPU-free policy and accounting is
/// [`crate::serve::model::vram_pool`].
#[cfg(feature = "gpu")]
pub mod gpu_pool;
/// The native Q6_K projection's exact device path (feature `gpu`): the per-16 chart the
/// pool's admission converts a Q6_K face into, and the per-16 gemv that unfolds it. Kept
/// apart from [`gpu`] so the dense decode chain's file carries none of the routed-expert
/// chart work.
#[cfg(feature = "gpu")]
pub mod gpu_q6;
pub mod merge;
#[allow(missing_docs)]
pub mod model;
/// The walker's position key + the constructed column track.
pub mod poskey;
pub mod server;

/// The byte-level BPE tokenizer, re-exported from [`modelfold::tokenizer`] — it lives one layer down
/// (a model primitive every token stream passes through, not a serving concern), so `modelfold`'s own
/// examples can tokenize without a dependency cycle back through this crate. Path unchanged for
/// callers: `bedrock::serve::tokenizer::…` / `bedrock::serve::Tokenizer` still resolve.
pub use modelfold::tokenizer;

pub use countlm_serve::{serve_countlm, Backend, CountLmModel};
pub use merge::{fold_merge, MergeReport, Stage};
pub use model::*;
pub use poskey::{PosKey, Track};
pub use server::serve;
pub use tokenizer::Tokenizer;

use modelfold::ColdStore;

// ── THE SPLIT (2026-08-05) ───────────────────────────────────────────────────────────────────
// This file was 5,703 lines holding the `Engine`, the `Session`, the walker, every retrieval read
// and every measuring instrument at once — which is a direct cause of the accretion `INDEX.md`
// exists for: NINE reads accumulated for one job, invisible to each other inside one file. The
// submodules below are a MOVE, not a redesign — every doc comment, body and public path is
// unchanged, `pub use` keeps `bedrock::serve::*` exactly as it was, and the TYPES stay in this
// file because their private fields are read by several submodules (a child module sees its
// ancestors' private items; a sibling does not).
mod beta;
mod decode;
mod engine;
mod generate;
mod look;
mod probe;
mod recall;
mod ridge;
mod session;
mod spinor;
mod stats;
mod tokclass;
mod walker;

pub use beta::*;
pub use engine::*;
pub use look::*;
pub use probe::*;
pub use recall::*;
pub use ridge::*;
pub use session::*;
pub use spinor::*;
pub use stats::*;
pub use tokclass::*;
pub use walker::*;

/// The weight precision a model is served at. `Tern3` is the 3-trit ternary basis (int4 storage, a
/// multiply-free matmul); `Gptq(n)` is GPTQ error-feedback quantization calibrated on `n` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 16-bit float weights (the reference; the quality floor).
    F16,
    /// 8-bit affine carrier.
    Q8,
    /// 4-bit DP4A carrier.
    Q4,
    /// 2-bit DP4A carrier.
    Q2,
    /// 3-trit ternary basis (int4 storage, multiply-free matmul).
    Tern3,
    /// Pre-quantized ternary safetensors (packed 2-bit codes + per-tensor scale, no requant).
    Ternary,
    /// GPTQ error-feedback quantization calibrated on `n` tokens.
    Gptq(usize),
    /// **A PrismML-folded GGUF served AS STORED** (Orca item 523): the ternary PQ2_0 blocks in
    /// the rotated basis, the fold applied to the activation — no carrier is built, the file's
    /// bytes are the weights. Valid only for a folded `qwen35` GGUF (`prism.hadamard.*`).
    AsStored,
}

impl Precision {
    /// Parse a `--carrier`-style string (`f16|q8|q4|q2|tern3|ternary|gptq[:N]`). Unknown → `None`.
    pub fn parse(s: &str) -> Option<Precision> {
        Some(match s {
            "f16" => Precision::F16,
            "q8" => Precision::Q8,
            "q4" => Precision::Q4,
            "q2" => Precision::Q2,
            "tern3" => Precision::Tern3,
            "ternary" => Precision::Ternary,
            "as-stored" | "pq2" => Precision::AsStored,
            _ if s.starts_with("gptq") => Precision::Gptq(match s.strip_prefix("gptq:") {
                None => 64,
                Some(n) => n.parse().unwrap_or_else(|_| {
                    panic!(
                        "gptq group size {n:?} is not a number — refusing rather than serving 64"
                    )
                }),
            }),
            _ => return None,
        })
    }

    /// [`Precision::parse`], but an unknown string is a REFUSAL, not a default.
    ///
    /// Every caller of `parse` in this tree wrote `.unwrap_or(Precision::Tern3)`, which turns a
    /// typo'd `--carrier` into a silent request for a completely different quantisation: ask for
    /// `q2`, get ternary, and every number downstream describes a model nobody asked to measure.
    /// The carrier is the single biggest lever on both bytes and quality, so it is the last thing
    /// that should be guessed.
    pub fn require(s: &str) -> Precision {
        Precision::parse(s).unwrap_or_else(|| {
            panic!(
                "unknown carrier {s:?} — valid: f16, q8, q4, q2, as-stored, tern3, ternary, gptq[:N]. \
Refusing rather than falling back to tern3 and reporting it as {s:?}."
            )
        })
    }
}

/// A loaded model ready to serve. Wraps the host [`Model`] with a precision-agnostic API: `load` once,
/// then drive `forward`/`hidden`/`bits_per_token` per token or per sequence. The GPU decode loop is a
/// separate carrier-specific driver; this is the substrate every driver shares.
pub struct Engine {
    /// The loaded model (weights + config + the f64 reference forward).
    pub model: Model,
    /// The precision the weights are served at.
    pub precision: Precision,
    /// The shared distributional key space — `SpectralEmbed` over a corpus, built ONCE at load and
    /// shared by every session. This is the proven far-conditioning key: meaning is the ANGLE between
    /// pooled embeddings (`CosineRecall`, "Meaning Is An Angle, Not An Axis"), recovered by
    /// random-hyperplane SimHash with a multi-table vote (`LSHRecall.clean_recall`). Built from a
    /// CORPUS, not from a conversation — spectral modes over a few thousand tokens are noise; the
    /// corpus measured this on 8 MB of enwik8 (king/queen cos +0.96 → 27/48 agree, war/peace +0.16 →
    /// 4/48, matching Charikar's `1 − θ/π`).
    pub spectral: Option<std::sync::Arc<modelfold::SpectralEmbed>>,
    /// The fold's closed-form WEIGHT-side finetune, if one is attached — `RidgeFold`'s `ΔW` read as
    /// a per-token logit delta. `None` = the base model, unchanged.
    pub adapter: Option<RidgeAdapter>,
    /// The SHARED GPU decode context, uploaded ONCE. It must live on the engine, not the session:
    /// the weights are 6.6 GB at 8B, so a context per session exhausted a 16 GB card at the second
    /// one (measured: `VK_ERROR_OUT_OF_DEVICE_MEMORY` building the 4-mode `attn` comparison).
    ///
    /// ⚠ Sharing it makes the GPU path SINGLE-SESSION-AT-A-TIME. Sequential sessions are correct
    /// without a reset — each starts at pos 0 and attention reads only `0..=pos`, all of which the
    /// session itself has written, so stale tail entries are never read (the same argument that lets
    /// `DecodeState::Kv` reuse a `CpuState`). CONCURRENT sessions are NOT correct: they would
    /// interleave writes into one KV. The mutex serializes them but does not make them right — the
    /// next step is shared weights + per-session KV buffers.
    #[cfg(feature = "gpu")]
    pub gpu: Option<std::sync::Mutex<crate::serve::gpu::GpuDecode>>,
    /// The as-stored Bonsai DEVICE chain (`SERVEFOLD_GPU` on the `as-stored` carrier), built at
    /// load from the file's own PQ2_0 blocks. Mutually exclusive with [`Engine::gpu`]: both are a
    /// ~6.5 GiB chart of the same 27B on one 8 GiB card, and the chain is the only one of the two
    /// that can serve this carrier (the generic device decode has no PQ2_0 gemv, no inverse-embed
    /// kernel and no f32 GDN projections). One lock for one turn, like `gpu`.
    #[cfg(feature = "gpu")]
    pub bonsai: Option<std::sync::Mutex<crate::serve::model::bonsai::gpu::DeviceChain>>,
    /// The SHARED GPU PREFILL context (`SERVEFOLD_PREFILL_GPU`), built lazily on the first batched
    /// prefill and uploaded ONCE — the same single-context argument as `gpu` above, for the same
    /// reason (the chart is 313 MB at 0.5B and would be per-session otherwise). `None` inside the
    /// `OnceLock` = the dial is off, or Vulkan/the GPU face is unavailable and the CPU arm runs.
    #[cfg(feature = "gpu")]
    pub prefill_gpu: std::sync::OnceLock<Option<std::sync::Mutex<crate::serve::gpu::GpuPrefill>>>,
    /// The GPU-RESIDENT prefill context (`SERVEFOLD_PREFILL_STACK`) — the whole layer stack on the
    /// device, one submit per chunk. Supersedes `prefill_gpu` when armed: `prefill_gpu` offloads the
    /// projections only, so every layer round-trips the activation through the host, which
    /// `[PREFILL-GPU]` measured at 73 % of the wired chunk.
    #[cfg(feature = "gpu")]
    pub prefill_stack:
        std::sync::OnceLock<Option<std::sync::Mutex<crate::serve::gpu::GpuPrefillStack>>>,
}

/// Sampling + stop controls for [`Engine::generate`]. `temperature == 0` is greedy; `spinor` selects
/// the O(1) fast-weight fold (fixed memory) over the growing KV state (softmax parity).
#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    /// Maximum continuation tokens to produce.
    pub max_tokens: usize,
    /// Softmax temperature; `0.0` = greedy (argmax).
    pub temperature: f64,
    /// Nucleus (top-p) mass; `1.0` = off.
    pub top_p: f64,
    /// **Repetition penalty** over the last [`GenParams::rep_window`] emitted tokens; `1.0` = off.
    ///
    /// Not a sampler nicety — a REQUIRED coherence fix: on an unmoved field greedy selection re-picks,
    /// so the loop re-emits its own last utterance forever. (`select_is_two_paths_past_the_monad` is
    /// the SHAPE read onto that — `selectStep : ℕ → ℕ → ℕ`, not an argmax over a logit vector —
    /// **Interpreted (bridge)**; the measurements below are what establish it.)
    /// `[[multiturn-flat-recall-loop-8b]]` measured that the multi-turn loop needs
    /// this to stay coherent at all. Without it a carried session collapses into a fixed refusal and
    /// every memory arm reads as a memory failure when it is a DECODER failure — measured directly in
    /// `[WALK-2]`, where retrieval succeeded and the model still answered "I'm sorry, I'm not able to
    /// assist" on every probe.
    pub rep_pen: f32,
    /// How many recent emitted tokens [`GenParams::rep_pen`] applies to. Default 96.
    pub rep_window: usize,
    /// RNG seed — a fixed seed makes sampling reproducible.
    pub seed: u64,
    /// Stop token, if the tokenizer has one.
    pub eos: Option<usize>,
    /// `true` = the query-dependent SPARSE spinor read — attend to the `budget` heaviest keys
    /// (+ sinks + recent window) per query. Exact on the heavy support **under the theorem's
    /// hypothesis**: `AttentionSpinor.sparse_exact_on_support` gives `Σ_{s∈T} sc·v = Σ_s sc·v`
    /// from `hsupp : ∀ s ∉ T, sc s = 0`, and off-support weights here are SMALL, not zero — so
    /// exactness is **Interpreted (bridge)**, and the honest column is the measured argmax
    /// agreement, not the certificate (`STATE.md`: *"a sufficient condition that never fires is
    /// not a quality column"*). It retrieves at any depth (the needle is heavy for its OWN
    /// query → NIAH ✓), where query-independent eviction drops it. Full KV kept (retrieval
    /// needs it); the READ is bounded. `false` = full softmax. (Flat VRAM is the KV-compression
    /// rung on top — the read here already kills NIAH.)
    pub spinor: bool,
    /// Top-`budget` heaviest keys the sparse read attends to (when `spinor`); ~8–32 retrieves + stays
    /// coherent (`+0.045` bits vs full at top-8).
    pub budget: usize,
    /// `true` = the flat-VRAM BOUNDED-STORE read (`cpu_step_spine`): keep only `budget` retained slots
    /// (sinks + recent window + heaviest-mass), evicting the rest — so resident KV is **O(budget),
    /// context-independent** (the true flat-VRAM path, not just a bounded read over a full store).
    /// Query-INDEPENDENT eviction, so verify retrieval on NIAH before trusting it at depth. Requires
    /// `spinor = true`; ignored otherwise. `false` = `spinor` selects the bounded READ over full KV.
    pub flat_store: bool,
    /// `true` = the production COLD-STORE walking decode (`cpu_step_cold_live`): full int8 KV stays in a
    /// cold tier, a write-time-amortized ball index gathers the `budget` heaviest `block`-position blocks
    /// per query (+ sink + window), EXACT softmax over the survivors. Retrieves at any depth (NIAH ✓) at
    /// O(context/block) ranking per step and O(index) hot footprint — the flat-VRAM, infinite-context
    /// read. Takes precedence over `spinor`/`flat_store`. `budget` = keep_blocks here (default 8, not 32).
    pub cold: bool,
    /// Positions per ball for the cold read (`cold = true`). Default 64.
    pub block: usize,
    /// **Blocks kept per query by the cold gather, stated EXPLICITLY.** `None` = the legacy
    /// resolution in [`GenParams::keep_blocks`]; `Some(k)` = exactly `k`, always.
    ///
    /// ⚠ **This field exists because the legacy resolution has a hole that silently rewrote a
    /// requested budget.** It read `if p.budget == GenParams::default().budget { 8 } else { p.budget }`
    /// — and the default `budget` **is 32**, so an experiment that explicitly asked for **keep = 32**
    /// got **keep = 8** and a table row four times sparser than the one it was labelled with. The
    /// sentinel could not distinguish "unset" from "set to the default value", which is the whole
    /// job `Option` does. Every keep value in `1..` is now requestable, and `None` reproduces the
    /// old behaviour bit-for-bit for callers that never set it (D3's standing null-control rule).
    pub cold_keep: Option<usize>,
    /// `true` = attach the walker's **lossless SUBSTRATE** (`modelfold::ColdStore`) to the session: every
    /// token the session sees is folded into an unbounded content-addressed store (~10 B/tok, off-VRAM,
    /// COMPLETE recall on the KEYED read — `FinderRecall.cold_store_is_lossless_at_one_slot_per_token`,
    /// **Proved (riding)** for that read and for the one-slot-per-token cost; that its `ctx : ℕ → K`
    /// position index IS this store over surface tokens is **Interpreted (bridge)**, `STATE.md`
    /// failure mode 6), and at each step
    /// the exact continuations of the current `recall_order`-token suffix are ROUTED into the logits.
    /// This is the far-recall faculty the compressed decode state (window / spine / carry) structurally
    /// lacks, and it is DECODE-AGNOSTIC: it touches only the token stream and the logits, so it composes
    /// with any of the states above (and with a GPU decode). Absorbed history need never pass through the
    /// model at all ([`Session::absorb`]) — the walker reads a 1M-token substrate with a small window.
    pub recall: bool,
    /// Suffix length (tokens) the substrate keys on — the exact context a retrieval must match. Longer =
    /// more specific (fewer, more certain hits). Default 8.
    pub recall_order: usize,
    /// Vote strength: a retrieved continuation with count `c` adds `λ·ln(1+c)` to its logit (shallow
    /// fusion of the exact-recall vote). Default 3.0.
    pub recall_lambda: f32,
    /// Route the vote in only where the model is UNCERTAIN — when its top-1/top-2 logit margin is below
    /// this (`CountLMFloor` §3 `routing_dominates`: far recall helps exactly where the local model is
    /// unsure, and is net-negative when applied uniformly — `GenerationCoherenceLaws` law 1). Default 4.0.
    pub recall_gate: f32,
    /// Order of the separate KEY index used to LOCATE a yank (`Session::rarest_key`). Short on
    /// purpose: the key must match the rare part of a question against the differently-phrased
    /// statement that answers it, which an `recall_order`-length exact context cannot do. 0 or
    /// `== recall_order` ⇒ no separate index (the substrate itself is used). Default 3.
    pub recall_key_order: usize,
    /// **Walker dials** (`Engine::walk_prefill`). `walk_window` = the biggest active window the model
    /// is allowed; a prompt longer than this is absorbed instead of prefilled. `walk_query` = how many
    /// trailing tokens are treated as the question. `walk_back`/`walk_ahead` = the span yanked around
    /// each match. `walk_keys` = how many distinct facts to yank (a question asking for three needs
    /// three). Defaults: 1024 / 192 / 32 / 64 / 4.
    pub walk_window: usize,
    /// Trailing tokens treated as the question — see [`GenParams::walk_window`].
    pub walk_query: usize,
    /// Tokens yanked BEFORE each match — see [`GenParams::walk_window`].
    pub walk_back: usize,
    /// Tokens yanked AFTER each match — see [`GenParams::walk_window`].
    pub walk_ahead: usize,
    /// How many distinct facts to yank — see [`GenParams::walk_window`].
    pub walk_keys: usize,
    /// **PIN the prompt's leading system turn into the active window**, up to this many tokens.
    /// `0` = off, and off is what every recorded number was taken under.
    ///
    /// ⚠ **The walker DROPS the system turn, and this is a product fact rather than a harness one.**
    /// [`Engine::walk_prefill`] splits the prompt at `walk_query` and puts everything before it into
    /// `head`, which is ABSORBED into the store; the active window it returns is
    /// `evidence-frame ++ evidence ++ close ++ query`. So a character card — the persona, the format
    /// contract, the standing constraints — survives only if the gather RETRIEVES it, competing
    /// against the whole transcript, every turn.
    ///
    /// Measured 2026-08-08, `RP_STYLE=rp` at 8B, 20 turns: the walking arm emitted the card's
    /// required state block on **1/20** turns and no bracket at all on **18/20**, against the
    /// conventional arm's **2/20 missing** — Fisher **p = 5.3e-07**. The conventional arm slides a
    /// raw window that still contains the card early and its own earlier blocks later; the walker
    /// has neither.
    ///
    /// **The product this serves does not do it our way.** SillyTavern's default prompt order
    /// (`public/scripts/PromptManager.js`, `promptManagerDefaultPromptOrder`) is 12 slots with
    /// `chatHistory` at 11 and `jailbreak` — the card's `post_history_instructions` — at **12**, i.e.
    /// the card's standing instructions are re-injected AFTER the history, adjacent to the generation
    /// point, on every single turn. The real cards use it: `Raccoon City First Day` carries 266
    /// characters there and `Nora` 2 738.
    ///
    /// ⇒ pinning is not a harness trick to make a number look better; it is the arrangement the
    /// surface already ships. Whether the walker should PIN a contract or RETRIEVE it is the open
    /// question, and this dial is what makes the two comparable.
    pub walk_pin: usize,
    /// **Test-time learning** — fold `(hidden, next)` from the text the walker READS into a
    /// per-session ridge adapter, rolled forward processively. Off by default: it changes the model's
    /// output, so it must be asked for.
    /// Gather over the CONSTRUCTED column partition (`ColumnField`) instead of exact n-gram keys.
    /// This is the derived path: span width from column membership, gather width from the
    /// participation ratio, assignment from a scale-free contrast — no `walk_keys`/`walk_back`/
    /// `walk_ahead`. It is also `κ ≠ id` (whitened embedding keys), the only lane Law 1 permits to
    /// fire on a context never seen verbatim.
    pub walk_columns: bool,
    /// Retrieve through the proven SimHash-over-cosine lane (`SpectralLane`) instead of exact n-grams
    /// or my column gather. Requires `SERVEFOLD_SPECTRAL` to have built the key space at load.
    pub walk_lane: bool,
    /// **The `κ ≠ id` VOTE lane** — `route_recall`'s twin with the key swapped, and the one cell of the
    /// arm cross-product that had never been built.
    ///
    /// `recall`'s substrate is exact (`cold_retrieve_exact_complete`) under `κ = id`, and Law 1
    /// (`literal_retrieval_is_inert_on_novel_context`) proves `κ = id` returns the EMPTY bucket on a
    /// context never seen verbatim — which is what generation emits. So the exact lane is silent
    /// exactly where the far axis is measured, at any capacity. The fuzzy lane is the only one Law 1
    /// permits to fire there.
    ///
    /// `walk_lane` already runs that fuzzy key, but as a SPAN producer feeding a paste — and every
    /// paste arm loses (five variants, all below the no-paste carried arm, each carrying the
    /// degeneration signature it lacks). `NULLCELL-DERIVATION` §7 says why: a span paste is a
    /// projection, projections are on the null cone, and the cone is absorbing. So this lane reads the
    /// same key as a VOTE — a distribution mixed into the logits, never a span, never an argmax.
    pub vote_lane: bool,
    /// Vote strength for [`GenParams::vote_lane`]: `λ·ln(1+agree)`, the same shallow fusion
    /// `recall_lambda` applies to the exact vote. Default 3.0.
    pub vote_lambda: f32,
    /// **The COVERAGE gate**, and the reason this lane is not another confidence proxy. A token votes
    /// only if at least this many of the lane's independent tables place it in the query's bucket.
    /// `LSHRecall.clean_recall` proves recall ⟺ `agree ≥ 1`, and `needle_beats_iff` makes the margin
    /// `agree − max distractor vote` an exact integer bounded by the table count — so this asks "does
    /// the ledger hold evidence bearing on THIS input", not "is some predictor confident". Nothing to
    /// tune beyond the table count itself. Default 2 of 8.
    pub vote_agree: u32,
    pub ttl: bool,
    /// Ridge floor for the per-session adapter (how strongly the frozen base is trusted). Default 1.0.
    pub ttl_lam: f32,
    /// Ledger-side gain kept for the batch `RidgeFold` path. The per-session READ gain is now
    /// DERIVED from the dispersion ratio (see `SessionRidge::apply_scaled`) and this does not set it.
    pub ttl_beta: f32,
    /// Top1−top2 margin above which the per-session fold is NOT applied — the `routing_dominates`
    /// gate. Where the base model is already certain, the fold stays quiet. Default 4.0, matching
    /// `recall_gate`.
    pub ttl_gate: f32,
    /// Divisor on the surprisal weight, in bits — an observation this surprising is folded once.
    /// Below it, less; above it, more. Default 4.0 bits.
    pub ttl_surprise: f32,
    /// Per-generated-token decay on the fold's gain — **recall then release**. A cue delivers its item
    /// and fades; it does not drive the rest of the utterance. Without this the fold keeps matching
    /// the stored continuation and recites the sentence the fact arrived in ("Barnaby and he is a
    /// lurcher") instead of answering. `1.0` = no decay, the sustained override. Default 0.35.
    pub ttl_decay: f32,
}

impl GenParams {
    /// **The cold gather's block budget, resolved in ONE place.** Two call sites
    /// (`fresh_decode_state` and `router_probe`) each carried their own copy of the sentinel rule,
    /// so a fix to one would have left the other reporting a different `keep` for the same params.
    ///
    /// `cold_keep = Some(k)` ⇒ `k`, with no reinterpretation: this is the path an experiment should
    /// use, because it is the only one where the number in the log is the number that ran. `None`
    /// falls back to the legacy sentinel — kept, not deleted, so unset callers (the HTTP surface,
    /// every recorded run) are unchanged — ⚠ and that fallback **cannot express keep = 32**, since
    /// 32 is `budget`'s default and reads as "unset". Ask for 32 through `cold_keep`.
    pub fn keep_blocks(&self) -> usize {
        self.cold_keep
            .unwrap_or(if self.budget == GenParams::default().budget {
                8
            } else {
                self.budget
            })
            .max(1)
    }
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            rep_pen: 1.0,
            rep_window: 96,
            seed: 0x9E37_79B9_7F4A_7C15,
            eos: None,
            spinor: false,
            budget: 32,
            flat_store: false,
            cold: false,
            block: 64,
            cold_keep: None,
            recall: false,
            recall_order: 8,
            recall_lambda: 3.0,
            recall_gate: 4.0,
            recall_key_order: 3,
            walk_window: 1024,
            walk_query: 192,
            walk_back: 32,
            walk_ahead: 64,
            walk_keys: 4,
            walk_pin: 0, // OFF: every recorded number was taken without it (D3)
            walk_columns: false,
            walk_lane: false,
            vote_lane: false,
            vote_lambda: 3.0,
            vote_agree: 2,
            ttl: false,
            ttl_lam: 1.0,
            ttl_beta: 1.0,
            ttl_gate: 4.0,
            ttl_surprise: 4.0,
            ttl_decay: 1.0,
        }
    }
}

/// The decode accumulator — the state the streaming fold threads. `Kv` is full softmax (O(context)).
/// `Spinor` is the query-dependent SPARSE read (`cpu_step_topk`, top-`budget` heaviest keys + sinks +
/// window): exact on the heavy support (`AttentionSpinor.sparse_exact_on_support`) AND — because the
/// needle is a heavy key FOR ITS OWN QUERY — it retrieves at any depth (NIAH ✓), where the
/// query-INDEPENDENT heavy-hitter eviction (`cpu_step_spine`) drops the needle. The full KV is kept
/// (retrieval needs it); the READ is bounded. (Flat VRAM is the KV-compression rung on top.)
#[allow(clippy::large_enum_variant)] // Kv/Spinor carry the full CpuState KV cache by design;
                                     // boxing it would put an indirection on every decode step.
pub(crate) enum DecodeState {
    Kv(CpuState),
    /// The gated-delta-net HYBRID decode (`cpu_step_qwen35`): 3 recurrent blocks to every 1 full
    /// attention. Its state is two different objects at once — a FIXED-SIZE recurrent carry on the
    /// delta-net layers (151 MB total at Qwen3.8-27B, and **constant in context**) beside a growing
    /// KV on the attention quarter — which is the whole reason this architecture is interesting
    /// here: a tier only has to serve 16 of 64 blocks.
    Hybrid(Box<crate::serve::model::HybridState>),
    /// The hybrid decode with its KV in the COLD TIER — the 1M-context form. Only the attention
    /// quarter has anything that grows, and this is the state that bounds it: full int8 KV in the
    /// tier, a block-bound ball index, EXACT softmax over the gathered survivors. The recurrent
    /// three quarters are flat in context either way.
    HybridCold(Box<crate::serve::model::HybridCold>),
    Spinor(CpuState, usize),
    /// The flat-VRAM bounded-STORE decode: resident KV is O(budget), context-independent
    /// (`cpu_step_spine`). The only decode state whose memory does not grow with the sequence.
    Spine(SpineState),
    /// The production COLD-STORE walking decode (`cpu_step_cold_live`): full int8 KV in a cold tier +
    /// a write-time-amortized ball index; gathers only the heavy blocks, EXACT softmax over survivors,
    /// retrieves at any depth. Hot footprint is the index (O(context/block)·(hd+1) f32), not the KV.
    Cold(ColdDecode),
    /// The qwen4exp DECODE (`cpu_step_qwen4exp`): the qwen3.5 hybrid carry (delta-net states +
    /// attention KV) riding on `hc` hyper-connection residual streams — `Config::hc > 1` selects
    /// it ahead of every dial, exactly as `cfg.dn` selects `Hybrid`. The hc streams themselves do
    /// not grow with context (`[hidden · hc]` for the CURRENT token, [`Qwen4State::hc`]); the
    /// only growing half is the attention KV, same as `Hybrid`. No cold/spinor/GPU form yet: the
    /// state's reads all run on the CPU reference forward.
    Qwen4(Box<crate::serve::model::Qwen4State>),
    /// The SERVED GPU decode (`gpu::GpuDecode`) — the device-resident chain with its logits handed
    /// back to the host, so a session/cold tier/substrate can ride it. `[STACK-SPLIT]`'s missing half:
    /// before this, attaching any of them forced the whole run onto the CPU path, where a real 8B
    /// session is not runnable at all — which is what blocks `AC-PRODUCT`.
    ///
    /// **The `CpuState` is the KV MIRROR for the batched-prefill bridge** (`SERVEFOLD_GPU_PREFILL=1`,
    /// closing `INDEX.md` trap row "`SERVEFOLD_GPU` + `SERVEFOLD_PREFILL_STACK` MUTUALLY EXCLUSIVE"
    /// and `[GPU-EXCLUSIVE]`'s missing bridge): the prefill stack folds the window's KV into it
    /// batched, and `GpuDecode::seed_kv` uploads that into the device caches, so the window no longer
    /// folds one token at a time through `GpuDecode::step` at the full per-token decode cost
    /// (measured 8.46 ms/token at 8B — a ~420-token window was ~3.5 s/turn of pure prefill).
    /// The `usize` is the mirror's coverage watermark: positions `0..n` of the mirror are valid.
    /// Flag off, the mirror stays at watermark 0 and every path is byte-identical to the pre-bridge
    /// code (D3 null: the seed can only fire when the watermark covers the position).
    #[cfg(feature = "gpu")]
    Gpu(Box<CpuState>, usize),
    /// **The qwen4 hc DEVICE decode** (`gpu::GpuDecode::step_qwen4`) — the dense parts (attention
    /// qkv/o, the DeltaNet projections, the shared expert pair, the lm head) on the device; the
    /// hyper-connection mixes, the per-layer embedding and the routed experts (tier fetch, VRAM
    /// pool) as host seams between per-stage device segments. The host state — the `hc` streams,
    /// the PLE conv history and hash window, the position — lives in
    /// [`crate::serve::gpu::Qwen4Host`]; the delta-net carries and the attention KV live in the
    /// device's per-layer buffers, so the carry is advanced by the call and cannot rewind (the
    /// same destructiveness the `Hybrid` family states). No KV mirror and no batched-prefill
    /// bridge: prefill walks this state per token, exactly as `Gpu` does with the bridge off.
    #[cfg(feature = "gpu")]
    Gpu4(Box<crate::serve::gpu::Qwen4Host>),
    /// **The as-stored Bonsai 2.5-27B DEVICE decode** (`bonsai::gpu::DeviceChain`) — every kernel
    /// apeiron's over the file's own PQ2_0 blocks: the chart is `pq2_0_chart_layout` of the stored
    /// bytes (a pure permutation; no weight value is formed), the activation fold runs on the host
    /// through apeiron's `fwht_fixed`, and the GDN's two small f32 projections run on the host. Its
    /// carry is destructive (the delta-net state and the KV advance in place), so it rewinds no
    /// more than `Hybrid` does.
    #[cfg(feature = "gpu")]
    Bonsai,
}

impl DecodeState {
    /// **Does batched prefill apply to this state?** EXHAUSTIVE on purpose: there is no `_` arm, so a
    /// new variant is a COMPILE ERROR here rather than a silent `false`.
    ///
    /// It used to be a `matches!(Kv | Spinor)` written inline at the one call site
    /// (`session_generate_stream`), while three other faces of this enum (`rewind_floor`, `advance_h`,
    /// `fresh_decode_state`) were total `match`es. One partial face out of four is how `Cold`, `Spine`
    /// and `Gpu` — i.e. arms (j), (k), (l), (m), the entire bounded family — came to prefill ONE TOKEN
    /// AT A TIME while (a1) and (b) batched. The product table then reported that scheduling
    /// difference in its tok/s column as if it were a design difference. Nothing discharged a proof
    /// obligation, and the behaviour was indistinguishable from a decision.
    /// The variant's name, for diagnostics that must say WHICH state diverged rather than assert
    /// that none can. Added with the `Spine` batched-prefill arm: the fallback there used to be
    /// `unreachable!("guarded by the matches! above")` and was reached, because the guard it named
    /// ([`DecodeState::batches`]) and the match it guarded were only tied together by that comment.
    pub fn kind(&self) -> &'static str {
        match self {
            DecodeState::Kv(_) => "Kv",
            DecodeState::Hybrid(_) => "Hybrid",
            DecodeState::HybridCold(_) => "HybridCold",
            DecodeState::Qwen4(_) => "Qwen4",
            DecodeState::Spinor(_, _) => "Spinor",
            DecodeState::Spine(_) => "Spine",
            DecodeState::Cold(_) => "Cold",
            #[cfg(feature = "gpu")]
            DecodeState::Gpu(_, _) => "Gpu",
            #[cfg(feature = "gpu")]
            DecodeState::Gpu4(_) => "Gpu4",
            #[cfg(feature = "gpu")]
            DecodeState::Bonsai => "Bonsai",
        }
    }

    fn batches(&self) -> bool {
        match self {
            DecodeState::Kv(_) | DecodeState::Spinor(_, _) => true,
            // ❌ HYBRID DOES NOT BATCH — its recurrent state every token decays, corrects by a
            // rank-1 update and reads back, plus a causal conv whose history shifts by one per
            // token, so token `t+1`'s state is a function of token `t`'s POST-update state.
            // ✅ HYBRID BATCHES UNDER THE DIAL (`SERVEFOLD_CHUNKED_PREFILL=<1..=64>`): apeiron's
            // composed kernel `delta_head_chunk` is exactly the "different kernel" this argument
            // said would be needed. It composes up to 64 steps of one head (exact at C = 1,
            // within its stated bound B(C) above), so the delta-net quarter composes per chunk
            // (`cpu_prefill_qwen35_chunked`) while conv and the four projections stay per token.
            // The dial OFF leaves both faces on the one-token-at-a-time loop below, byte-identical
            // to before — pinned by `chunk_prefill_tests::gate_off_prefill_is_the_committed_
            // sequential_path`. The consumer of this arm lives in the batched block of
            // `generate.rs` (and `Engine::prefill`); those two must be changed together — the
            // Spine defect below is the record of what happens when they are not.
            DecodeState::Hybrid(_) | DecodeState::HybridCold(_) => {
                crate::serve::model::chunked_prefill_chunk() > 0
            }
            // ❌ QWEN4 IS NOT ADMITTED TO THE SESSION LOOP — the chunk-level read exists
            // (`cpu_prefill_qwen4exp_chunked_with`, pinned by `qwen4_prefill_tests`) and
            // `Engine::prefill` routes the tool path through it under the dial, but this loop's
            // batched block needs PER-POSITION logits: the beta fold reads `sess.last_logits` at
            // every position, the ridge learn runs per position, and `sess.toks` grows per
            // position — while the qwen4exp chunk computes the head for the LAST row only
            // (prefill needs the boundary read, not a vocab-wide matvec per prompt token).
            // Admitting the arm without those logits would leave the session's token bookkeeping
            // at the chunk's last position only — the Spine defect below is the record of exactly
            // that failure shape (a guard and the match it guards disagreeing). So `batches()`
            // stays false and the session folds one token at a time, byte-identical to before;
            // the hc/PLE per-row walks and the composed delta-net chunk are the same code the
            // sequential step runs.
            DecodeState::Qwen4(_) => false,
            // ✅ SPINE BATCHES (2026-08-05, `fb8b25f`). The line below used to read that Spine's
            // eviction "is genuinely per-step, so it does not batch without a different argument."
            // The argument was found and it is narrower than the claim: **eviction binds the
            // ATTENTION READ only — the four projections do not depend on it.** `cpu_prefill_spine`
            // batches the projections and leaves append/attend/mass/evict strictly sequential.
            //
            // Gated, not assumed, and gated on the part that could hide a bug: bit-exact against
            // `n` sequential `cpu_step_spine` calls on `to_bits()` over the logits AND over the
            // SURVIVING CARRY — position, mass, key and value of every retained slot — with the
            // budget set below the token count so eviction actually fires. A batching bug that
            // evicted out of order would leave the hiddens plausible and only the carry wrong,
            // which is exactly what a logits-only gate would have passed.
            //
            // ✅ COLD BATCHES (2026-08-02). `cpu_prefill_batched_cold` runs the SAME kernel with
            // the cold gather per (position, head) and the seal once per completed block; the two
            // borrows are disjoint via `ColdDecode::split`. Gated, not assumed:
            // `PREFILL_COLD=1 servefold prefill <model> 640` reports **hidden != 0, gathered != 0,
            // 3.38x** — same arithmetic AND the same gathered support.
            DecodeState::Cold(_) => true,
            DecodeState::Spine(_) => true,
            // The device chain HAS a `CpuState` mirror now (the batched-prefill bridge). It batches
            // only under its own dial: off, the arm below must stay the pre-bridge sequential loop
            // byte-for-byte, which is this lane's D3 null control.
            #[cfg(feature = "gpu")]
            DecodeState::Gpu(_, _) => crate::serve::gpu::gpu_prefill_on(),
            // ✅ THE QWEN4 HC CHAIN BATCHES UNDER THE DIAL (Orca item 578): the chunk step
            // (`gpu_chunk::GpuDecode::step_qwen4_chunk`) carries the chunk's rows through
            // apeiron's batched projections with the recurrent kernels replayed per row, the
            // state carried chunk to chunk; `Engine::prefill`'s chunked block drives it (the hc
            // streams and the PLE conv history stay host state, advanced per row inside the
            // chunk exactly as the per-token step advances them). The dial OFF leaves this arm on
            // the per-token loop below, byte-identical to before — the pre-578 behaviour, when
            // the chain had no batched form at all.
            #[cfg(feature = "gpu")]
            DecodeState::Gpu4(_) => crate::serve::model::chunked_prefill_chunk() > 0,
            // The as-stored device chain batches under the same dial (Orca item 709): the chunk
            // graph over the PQ2_0 chart with dynamic-offset row bindings. Off (and `auto`, which
            // has no Bonsai rule yet), the per-token `step` loop is unchanged.
            #[cfg(feature = "gpu")]
            DecodeState::Bonsai => crate::serve::model::bonsai::chunk() > 0,
        }
    }
}

/// A carried decode session — the multi-turn form of the streaming fold. The state (KV / spine /
/// cold index) persists across `Engine::session_generate_stream` calls, so turn N+1 prefills only
/// the DELTA past the already-folded prefix instead of re-walking the whole history (O(new tokens)
/// per turn, not O(conversation)). `toks` is the folded token stream (prompt + generated), the
/// prefix the next request is matched against.
pub struct Session {
    st: DecodeState,
    pos: usize,
    /// Every token folded into the state so far, in order — the reuse key.
    pub toks: Vec<usize>,
    /// **The last call's prefill split** — `(carried, folded)`, written by
    /// [`Engine::session_generate_stream`] and read by the server's `[serve]` line. See
    /// [`reuse_split`] for why the caller is not allowed to derive it.
    pub carried: usize,
    /// Tokens actually re-folded on the last call — see [`Session::carried`].
    pub folded: usize,
    /// Logits after the last folded token (the boundary read; carried so a zero-delta request can
    /// still sample).
    last_logits: Vec<f32>,
    /// The walker's lossless SUBSTRATE (`GenParams::recall`): the whole token history, content-addressed
    /// at ~10 B/tok with COMPLETE exact recall on the KEYED read — the two conjuncts of
    /// `FinderRecall.cold_store_is_lossless_at_one_slot_per_token` (complete ∧ sound for a query `q`;
    /// `Σ_r length = zs.length`). ⚠ It says nothing about an arbitrary `[lo, hi)` span read
    /// ([`Session::span_at`]) or about absorb SPEED; see those sites.
    /// Absorbed history lives here and NOT in the decode state, so resident VRAM is the active window's,
    /// independent of how much has been read. NOTE: it is append-only — a non-prefix divergence that forces
    /// a fresh decode state also drops the substrate, so re-[`Session::absorb`] the history if that happens.
    sub: Option<ColdStore>,
    key: Option<ColdStore>,
    /// **THE ADDRESS** — `GatedResonance.Store (E Sym)` with `E` the whitened hidden state and
    /// `Sym` a position in [`Self::history`], i.e. the same index space the lane and track gathers
    /// already read spans at ([`Self::history_span`]).
    ///
    /// This is the piece `STATE.md` `AC2` names `⛔ MISSING`: the substrate holds every position
    /// exactly and the yank is exact at the destination, but nothing turned a PARAPHRASE into the
    /// position to yank — *"What was my boat's registration number?"* shares **0 3-grams and 0
    /// 8-grams** with *"The registration came through as PD-4471"*, so `κ = id` cannot fire (Law 1)
    /// and the walker confabulated while the lossless store held the answer.
    ///
    /// `None` under the null control (`SERVEFOLD_LOOK=off`) or without `GenParams::recall`.
    pub sem: Option<modelfold::runtime::semantic::SemStore>,
    /// One past the end of the FIRST chat turn — the system card — in [`Self::history`]. Positions
    /// below it never bind: see [`Engine::sem_absorb`].
    sem_sys: usize,
    /// **The address encoder's OWN carried state, and the reason the incremental absorb is not an
    /// approximation.** See [`Engine::sem_absorb`]. `None` until the first absorb.
    sem_st: Option<Box<CpuState>>,
    /// Last hidden of the previous delta — it grades the next delta's first token, so the
    /// incremental path bins exactly the positions one continuous pass would.
    sem_carry: Option<Vec<f64>>,
    /// The CONSTRUCTED column track — the relational web the walker gathers over. `None` until
    /// `walk_columns` is on.
    pub track: Option<poskey::Track>,
    /// **The proven retrieval lane**: `tables` independent SimHash codes of each pooled window,
    /// payload = the window's stream position, recall by the multi-table vote
    /// (`LSHRecall.clean_recall`, `CosineRecall.cosine_near_twin_recall`). This is `κ ≠ id` done the
    /// way the corpus proves and the metal measured, rather than the way I guessed.
    pub lane: Option<modelfold::SpectralLane>,
    /// **The vote lane** (`GenParams::vote_lane`) — the same `SpectralLane` machinery as [`Self::lane`]
    /// and the same key space, folded with a DIFFERENT PAYLOAD: the observed next TOKEN rather than the
    /// window's stream position. That one difference is what turns a span producer into a distribution
    /// producer, i.e. a boost rather than a projection. Kept as a second lane so `gather_lane`'s span
    /// path survives unchanged as a control arm.
    pub vlane: Option<modelfold::SpectralLane>,
    /// **The sampler's RNG, CARRIED ACROSS TURNS.**
    ///
    /// `session_generate_stream` used to open with `let mut rng = p.seed | 1`, re-seeding to the same
    /// constant on EVERY call. A conversation turn is one call, so every turn replayed the identical
    /// random sequence — and since consecutive turns of a roleplay produce similar logits, the model
    /// emitted the SAME STRING over and over.
    ///
    /// The stream must advance ACROSS calls, so it lives on the session, seeded once at creation.
    ///
    /// ⚠ **THIS LINE WAS NOT THE COLLAPSE, AND THE CLAIM THAT IT WAS IS RETRACTED (measured
    /// 2026-07-31).** The reseed was real and is fixed; `[RP-3]`'s "one sentence on 38 of 40 turns"
    /// SURVIVED it. Re-run at HEAD, 40 turns × 3 personas × 2 seeds: `walk-Halloran-s1` emits one
    /// 60-char head on **36 of 40 turns**, the walk arm's turn echo is **56.4 %** and it self-copies
    /// **128** times. The RNG advances correctly and the draws are still identical because **33.2 %
    /// of decode steps have a singleton `top_p` nucleus** — the sampler is not sampling, so no amount
    /// of carried randomness can move it. The asymmetry that was missing is [`penalty_support`]'s.
    rng: u64,
    /// **What this session has ITSELF emitted, carried across turns** — read as the support of the
    /// `λR` term in `F = D + λR`, and as the state `select_flaw_is_the_NB_break`'s `b > 0` is a
    /// function of (both **Interpreted (bridge)**: neither theorem's object is a token history). It
    /// is NOT the prompt and never becomes the prompt; see [`penalty_support`] for why the
    /// distinction is load-bearing.
    said: Vec<usize>,
    /// **Emissions not yet located in the absorbed head** — the provenance queue behind
    /// [`Session::absorb`]'s fold-time marking.
    ///
    /// A turn's reply is emitted, then re-arrives one or more turns later inside the client's
    /// re-rendered transcript, which is what `absorb` folds. The session is the only place that
    /// knows which of those tokens it WROTE, so it keeps each emission until it finds it verbatim in
    /// the incoming head, marks exactly those positions, and pops it. Emissions arrive in order and
    /// the head extends forward, so the queue is FIFO and the match is exact — no threshold, no
    /// similarity, no role-tag parsing. An emission still inside the un-absorbed query tail simply
    /// stays queued.
    emits: Vec<Vec<usize>>,
    /// The per-session weight fold (test-time learning), when `GenParams::ttl` is on.
    pub ridge: Option<SessionRidge>,
    /// **The RESONANCE index** — the shape of `GatedResonance`'s store: one pooled, whitened key per
    /// strided position, with its CSLS self-similarity `r(k)` precomputed. This is Law 1's prescribed
    /// escape (`ResonanceRecall`: `κ ≠ id` recalls what was never seen word-for-word, where
    /// `literal_misses` proves `κ = id` cannot). ⚠ **The read over it is NOT the read
    /// `GatedResonance` proves correct-or-silent** — that theorem's gate is on the raw `⟪q, e.1⟫`
    /// and [`Engine::resonance_span`] gates on CSLS, which reorders. See that function's warrant
    /// block. `(unit key, stream position, r(k))`.
    pub res: Vec<(Vec<f32>, usize, f32)>,
    /// The HIDDEN-valued spinor store: `(unit key, unit hidden value, r(k))`. One token of
    /// continuation could not carry a fact (measured 2/12); a vector can.
    pub resv: Vec<(Vec<f32>, Vec<f32>, f32)>,
    /// **THE BOOST, CARRIED INTO THE EMISSION PATH** — this turn's superposed read
    /// ([`Engine::spinor_read`]), as `(continuation, mass)`, staged on the session so
    /// [`Engine::session_generate_stream`] can mix it without a second decode loop.
    ///
    /// It is a FIELD rather than a `GenParams` dial because the read is a function of the whole
    /// transcript and the session's own resonance index, neither of which the engine sees at the
    /// decode site: the caller folds `res` over the full history, reads it, and stages the answer
    /// here. Empty is the default and the null control — an empty read is never mixed, and the
    /// lane is additionally gated on `SERVEFOLD_SPINOR_BIAS` (see [`spinor_bias`]).
    ///
    /// **Why staged instead of decoded separately.** `Engine::generate_spinor` decodes the same read
    /// through its own loop, and that loop holds no `Session` — so it has no [`Session::said`], hence
    /// no support for [`apply_rep_pen`], hence none of the carried `λR` asymmetry the measured fix
    /// runs on (`034ef69`; `select_is_two_paths_past_the_monad` is that fix's bridge, not its proof).
    /// Arms (h)/(i) were measured through
    /// it (`STATE.md`: *"(h)/(i)'s 18.5% self-rep is a sampler confound"*). This field is the
    /// subtraction: one emission path for every arm, and the boost rides it.
    pub spin: Vec<(usize, f32)>,
    /// The last few tokens laid onto the track, kept independently of the substrate's stream so the
    /// junction check cannot drift as generation folds into the same store.
    absorbed_tail: Vec<usize>,
    /// **The walker's own history** — exactly the tokens laid onto the track, in order.
    ///
    /// Span extraction MUST index this and not the substrate's stream. `ColdStore` is written by two
    /// authors: `absorb` lays the prompt head, and `route_recall` folds every token the decode loop
    /// touches (active window and generated alike). They interleave, so a position recorded while
    /// laying track does not index the same token in the stream — and reading spans at those offsets
    /// returns text spliced from unrelated regions. That is exactly what it did: a needle sentence cut
    /// off one token after the name, and "the harbour at dawn is quiet except for steady rain", which
    /// is two different sentences welded together. The junction check had the same bug and was fixed;
    /// the extraction path was not.
    history: Vec<usize>,
    /// The hidden state of the last folded token — the left half of the next `(hidden, next)` pair.
    last_hidden: Option<Vec<f64>>,
    /// How many prompt tokens have already been folded into the track. A carried session EXTENDS
    /// its microtubule across turns; without this watermark every turn would re-absorb the whole
    /// conversation, which is both O(n) per turn and duplicates every count in the store.
    absorbed: usize,
    /// **The DERIVED inverse temperature** — settled from the READ stream, never set (see
    /// [`BetaFold`]). Folded only at teacher-forced positions, i.e. tokens the session observed
    /// rather than wrote.
    pub beta: BetaFold,
}

#[cfg(test)]
mod tests {
    use super::GenParams;

    #[test]
    fn defaults_are_greedy() {
        let p = GenParams::default();
        assert_eq!(p.temperature, 0.0);
        assert!(!p.spinor);
    }

    /// The vote lane changes the model's output on EVERY token, so like `ttl` it must be asked for.
    /// And its gate must default ABOVE the bare recall threshold: `LSHRecall.clean_recall` fires at
    /// `agree >= 1`, but `realizable_gate_helps_iff` says a gate only helps if it is right on average
    /// over its own firing set — and the served gate that fires most freely is the one measured at
    /// +14.18 nats/token. Shrinking the firing set is the only direction that can lower that sum.
    #[test]
    fn vote_lane_is_off_by_default_and_its_gate_is_not_the_bare_threshold() {
        let p = GenParams::default();
        assert!(!p.vote_lane, "a read that fires every token must be opt-in");
        assert!(
            p.vote_agree > 1,
            "agree >= 1 is mere recall, not coverage; got {}",
            p.vote_agree
        );
    }
}

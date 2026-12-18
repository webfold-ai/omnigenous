//! Host-side model machinery shared by `simt_decode` (the runner) and `simt_profile` (the
//! per-kernel profile): the safetensors reader, the carrier pack, the model struct, and the
//! CPU f64 reference. No Vulkan here — this is pure host prep.
//!
//! The tensor lookups are hashtrinity's OWN `Table` (the whole point of the crate): a
//! `Table<String, TRec>` per shard and a `Table<String, String>` shard map — one probe per
//! name, exact key, no linear `.find` scan per tensor per layer. (`FromIterator` collects the
//! parse straight into the map face; `.get` is the one-probe read.)

#![allow(dead_code)]

// The split: one module per seam. Every `pub use` below is a RE-EXPORT — `serve/mod.rs` does
// `pub use model::*`, so `bedrock::serve::<item>` resolves exactly as it did when this was one
// 8131-line file. Nothing here is a redesign; the module bodies are verbatim slices.

mod attn;
mod batch;
mod calib;
mod codebook;
mod cold;
mod cold_diag;
mod deltanet;
mod expert_cache;
mod fold_profile;
mod fold_prune;
mod forward;
mod instrument;
pub mod kv_tier;
pub mod kvpool;
mod loaders;
mod matvec;
mod mem;
mod moe;
mod pack;
mod q1;
mod quant;
mod qwen4;
#[cfg(feature = "bench")]
pub mod qsa_field;
mod qsa_hook;
mod rowdot;
mod shards;
mod spine;
mod state;
mod stress;
mod tensors;
mod tier;
mod tiers;
mod tiers_gguf;
mod types;
mod vram_pool;

/// ZAYA1 (`ZayaForCausalLM`) served in its own graph over the shared Q4 chart: see the module.
pub mod hadamard;
pub mod ternary_gemv;
pub mod zaya;

// ══════════════════════════════════════════════════════════════════════════════════════════════
// MERGED FROM github/main (Clay's lane) — vision encoders, GLM/MLA forwards, tern3 (de)serialization.
//
// These are ADDITIVE: every symbol below is new on that side (absent from the merge base AND from
// this side), so nothing here overrides the walker/GPU/quantisation work above. Their `Proj`
// literals were widened from Clay's 6-field form to this side's 14-field `Proj` with the eight
// extra chart streams left EMPTY — which is exactly what Clay's code meant (no row/2-bit/f16
// chart built), and what every kernel here dispatches on.
//
// The MLA forwards (`cpu_hidden_glm`, `cpu_step_fw_glm`) are reachable only when
// `Config::is_mla()` — i.e. `q_lora > 0` — which no loader on this side ever sets.
// ══════════════════════════════════════════════════════════════════════════════════════════════

mod chart;
pub mod chunk_auto;
mod fastweight;
mod glm;
mod hybrid;
mod tern3_io;
mod vision;

pub use attn::*;
pub use batch::*;
pub use calib::*;
pub use chart::*;
pub use chunk_auto::{
    attention_layers, auto_chunk, auto_chunk_now, chunk_working_set_bytes, free_device_bytes,
    free_host_bytes, resident_row_bytes, AutoChunk, CHUNK_AUTO, DEV_FLOOR_BYTES, HOST_FLOOR_BYTES,
    PIN_PROMPT_CHUNKS,
};
pub use codebook::*;
pub use cold::*;
pub use cold_diag::*;
pub use deltanet::*;
pub use expert_cache::*;
pub use fastweight::*;
pub use fold_profile::*;
pub use fold_prune::*;
pub use forward::*;
pub use glm::*;
pub use hadamard::*;
pub use hybrid::*;
pub use instrument::*;
pub use kv_tier::*;
pub use loaders::*;
pub use matvec::*;
pub use mem::*;
pub use moe::*;
pub use pack::*;
pub use q1::*;
pub use quant::*;
pub use qwen4::*;
pub(crate) use rowdot::*; // every row kernel is pub(crate) — nothing to re-export publicly
pub use shards::*;
pub use spine::*;
pub use state::*;
pub use stress::*;
pub use tensors::*;
pub use tern3_io::*;
pub use tier::*;
pub use tiers::*;
pub use tiers_gguf::*;
pub use types::*;
pub use vision::*;
pub use vram_pool::*;

#[cfg(all(test, feature = "gpu"))]
mod asstored_device_tests;
#[cfg(test)]
mod asstored_tests;
/// The as-stored Bonsai 2.5-27B DEVICE path (Orca item 523): [`bonsai::chart`] lays a PrismML
/// PQ2_0 tensor out for apeiron's DP4A chart gemv straight off the file's bytes, [`bonsai::stored`]
/// reads everything else, [`bonsai::gpu`] (feature `gpu`) is the chain. The CPU as-stored path is
/// the qwen35 forward itself (`Proj::pq2`, `ternary_gemv`, `hadamard`).
#[cfg(feature = "gpu")]
pub mod bonsai;
#[cfg(all(test, not(feature = "gpu")))]
mod chunk_prefill_tests;
#[cfg(test)]
mod expert_cache_tests;
#[cfg(all(test, not(feature = "gpu")))]
mod fold_profile_tests;
#[cfg(test)]
mod prefetch_tests;
#[cfg(test)]
mod qwen4_load_tests;
#[cfg(test)]
mod qwen4_prefill_tests;
#[cfg(test)]
mod qwen4_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tiers_gguf_tests;
#[cfg(test)]
mod tiers_tests;

#[cfg(all(test, not(feature = "gpu")))]
mod chunk_transient_tests;

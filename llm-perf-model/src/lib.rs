// SPDX-License-Identifier: Apache-2.0
//! llm-perf-model: an analytical performance model for transformer training, a Rust port (modified) of Calculon
//! (github.com/calculon-ai/calculon, Isaev, McDonald, Dennison, Vuduc, SC '23, doi 10.1145/3581784.3607102), plus the parts
//! Calculon does not model: vocabulary/embedding/LM-head/loss terms, grouped-query attention, SwiGLU, RMSNorm, RoPE,
//! FlashAttention, wide-area synchronisation policies (local SGD, DisTrO-style), a pruned parallel search and calibration
//! against measured steps. See NOTICE and `docs/research/calculon.md`.
//!
//! Pure and deterministic: no I/O in the library (the binary reads files), no clock, no randomness.

// `u64::is_multiple_of` needs Rust 1.88; the declared MSRV is 1.87.
#![allow(clippy::manual_is_multiple_of)]

pub mod assemble;
pub mod block;
pub mod json;
pub mod layers;
pub mod model;
pub mod plan;
pub mod strategy;
pub mod sync_policy;
pub mod system;
pub mod validation;

pub use assemble::{evaluate, Stats};
pub use model::{LlamaShape, Mlp, ModelSpec, Norm};
pub use plan::{calibrate, estimator, search};
pub use strategy::{PerfError, Recompute, Strategy, SyncPolicy};
pub use system::{Dtype, NetTier, SystemSpec};

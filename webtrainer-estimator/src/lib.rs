//! webtrainer-estimator: a Rust absorption of the ICICLE distributed-training time estimator (Zhang et al.,
//! arXiv:2509.22832; code ICICLE-ai/distributed_training_estimator_of_LLM, MIT) as a [`cost_estimate::Estimator`].
//!
//! What is taken from upstream (see NOTICE, and the per-file headers): the operator decomposition of a transformer
//! block and its shape-to-feature maps ([`ops`]), per-operator and per-collective learned regressors (RandomForest /
//! gradient-boosted trees, [`tree`], [`regress`]), the NCCL group-placement heuristics and the bucketed ZeRO-1 gradient
//! all-reduce / parameter all-gather ([`comm`]), the pipeline stage partition and the Eq. 7 timeline ([`timeline`]).
//!
//! What upstream does not have and this crate adds: an analytic roofline + alpha-beta prior for GPUs and fabrics with
//! no samples ([`compute`], [`comm`]), a memory model ([`memory`]), p10/p50/p90 bands and the [`cost_estimate::Estimate`]
//! output contract ([`estimator`]), a calibration loop over measured run records ([`calibrate`]) and reconciliation
//! with a second estimator ([`reconcile`]). Fixes to upstream defects are listed in `timeline` and tested.
//!
//! Pure and offline: no GPU, no network, no clock. Parallelism, where used, is `std::thread::scope`.

#![allow(unknown_lints)]
#![allow(clippy::manual_is_multiple_of)]

pub mod calibrate;
pub mod comm;
pub mod compute;
pub mod estimator;
pub mod memory;
pub mod model;
pub mod ops;
pub mod reconcile;
pub mod regress;
pub mod timeline;
pub mod tree;

pub use cost_estimate::Res;

//! zeus-opt: the NSDI'23 Zeus algorithms in std-only Rust.
//!
//! Paper: Jie You, Jae-Won Chung, Mosharaf Chowdhury, "Zeus: Understanding and Optimizing GPU Energy Consumption of DNN
//! Training" (arXiv:2208.06102). Code: github.com/ml-energy/zeus (Apache-2.0), `zeus.optimizer.power_limit`,
//! `zeus.optimizer.batch_size`, `zeus.utils.metric`. See NOTICE and docs/research/zeus.md section 6.6.
//!
//! - [`cost`]: `C(b, p; eta) = eta * ETA + (1 - eta) * MAXPOWER * TTA` (Equation 2).
//! - [`power_limit`]: just-in-time profiling of power limits and the selectors (section 4.2).
//! - [`pruning`], [`bandit`], [`batch_size`]: pruning exploration, Gaussian Thompson sampling, early stopping at
//!   `beta * min cost`, a window for data drift (sections 4.3 and 4.4, Algorithm 3).
//! - [`job`]: the recurring-job state machine joining the two levels (section 4.1).
//! - [`bridge`]: `cost_estimate::EnergyRecord` in, `Estimate` out.
//! - [`rng`]: SplitMix64 and xoshiro256++, so every decision is reproducible from a seed.
//!
//! Everything is sans-IO and deterministic: no clocks, no GPU, no network.

pub mod bandit;
pub mod batch_size;
pub mod bridge;
pub mod cost;
pub mod job;
pub mod power_limit;
pub mod pruning;
pub mod rng;
pub mod trial;

pub use batch_size::{BatchSizeOptimizer, JobParams, ReportResponse, Stage, TrainingResult};
pub use cost::{zeus_cost, Res, DEFAULT_ETA};
pub use job::{Decision, EpochReport, Plan, PowerPlan, RecurringJob};
pub use power_limit::{Config as PowerLimitConfig, PowerLimitMeasurement, PowerLimitOptimizer, ProfilerIo, Selector};
pub use rng::Xoshiro256pp;
pub use trial::{Trial, TrialId, TrialKind, TrialStatus};

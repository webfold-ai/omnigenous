//! The `training.perf` block: a job that gives tokens and a model instead of a typed `sec_per_step`.
//!
//! * [`parse`] reads and validates the block (strict: unknown keys are rejected, like the rest of the spec).
//! * [`resolve`] runs at `plan` time. It calls `llm-perf-model` (Calculon port) and, when the block carries a `dte`
//!   sub-block, `webtrainer-estimator` (ICICLE port), reconciles the two with webtrainer-estimator's rules (docs/research/
//!   calculon.md 4.8: `max/min > 1.5` on `step_s.p50` warns and takes the larger `hi`), and derives the harness's own
//!   `Training { total_steps, sec_per_step }` from the result (calculon.md 4.6). The `Estimate` it returns is the time
//!   estimate the substrate model then prices, so its band reaches the cost band and the guard.
//! * [`render`] prints the plan table, with the confidence (Uncalibrated, Calibrated, Measured) beside every estimate.
//!
//! A hand-typed `training: {total_steps, sec_per_step}` or `est_seconds` never touches this module.

pub mod parse;
pub mod render;
pub mod resolve;

pub use parse::{DteSpec, PerfSpec, StrategyMode};
pub use resolve::{resolve, PerfPlan};

//! energy-sched: the energy scheduling and accounting algorithms of four papers, as pure deterministic functions.
//!
//! - Perseus (SOSP 2024, arXiv:2312.06902): [`maxflow`], [`dag`], [`profile`], [`pd`], [`pipeline`]. The time-energy
//!   Pareto frontier of one pipeline-parallel training iteration by iterated minimum cuts on the critical-path DAG, and the
//!   choice of a GPU-frequency plan for a target iteration time (intrinsic and extrinsic energy bloat).
//! - Chase (ICLR workshop 2023, arXiv:2303.02508): [`carbon`]. Carbon-intensity forecasting for the next window and the
//!   controller that trades training time for carbon by choosing a GPU power limit.
//! - The ML.ENERGY Benchmark (NeurIPS 2025 D&B, arXiv:2505.06371) and "Where Do the Joules Go?" (arXiv:2601.22076):
//!   [`inference`] (energy per request / token, steady-state accounting, throughput per watt, the time-energy Pareto
//!   recommendation) and [`diagnose`] (the latent-metric framework: fit a configuration sweep, say what limits it).
//! - [`bridge`]: results as `cost_estimate::{Energy, EnergyRecord, Band}`. [`input`]: the JSON the CLI reads.
//!
//! Everything is std plus the sibling `cost-estimate` crate: no I/O, no clock, no randomness, no threads, no hash maps in
//! any ordering that reaches a result. The same input gives the same bytes.

pub mod bridge;
pub mod carbon;
pub mod cli;
pub mod dag;
pub mod diagnose;
pub mod inference;
pub mod input;
pub mod maxflow;
pub mod pd;
pub mod pipeline;
pub mod profile;

/// Error type for the whole crate: a message that names what is wrong and where.
pub type Res<T> = Result<T, String>;

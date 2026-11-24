// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A deterministic, GPU-free simulation of LLM serving engines behind a router.
//!
//! * [`Engine`]: one engine, a vLLM-style continuous-batching scheduler over a paged KV block pool with prefix caching
//!   and LRU eviction, and a polynomial forward-pass timing model.
//! * [`Cluster`]: several engines plus a routing [`Policy`] (round robin, least loaded, or KV-aware using the
//!   `pgn-kv-score` cost function), driven by a discrete-event loop over a request stream.
//! * [`SimReport`]: per-request TTFT, inter-token latency, finish time and cached tokens, plus aggregates.
//!
//! No threads, clocks, randomness (except a seeded generator for tie-breaking you choose) or async runtime: the same
//! input always gives the same output. Times are in milliseconds of simulated time.
//!
//! This is the core algorithm of upstream's mocker rewritten compactly, not a line-by-line copy; see `UPSTREAM.md`.

#![deny(missing_docs)]

mod cluster;
mod engine;
mod pool;
mod timing;
mod workload;

pub use cluster::{Cluster, Policy, RequestResult, SimReport, Summary};
pub use engine::{Engine, EngineConfig, EngineError, PassOutcome, SimRequest};
pub use timing::{Timing, polynomial_decode_ms, polynomial_prefill_ms};
pub use workload::{chain_hash, prefix_group_hashes};

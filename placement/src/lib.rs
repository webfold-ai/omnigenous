//! placement: SkyPilot-style task placement over the compute catalog.
//!
//! A Rust port, modified, of ideas and constants from SkyPilot (https://github.com/skypilot-org/skypilot, Apache-2.0,
//! commit f73b735cb1c062f2d95531d9327803362a5ca084, read 2026-10-23); see NOTICE. Nothing here is a wrapper or a
//! binding: no Python, no network, no clock, no I/O in the library.
//!
//! * [`task`] and [`dag`]: the typed task spec (resources, num_nodes, file_mounts, setup, run), its strict YAML
//!   reader, and a DAG of tasks.
//! * [`candidates`]: per-task candidate resources from `compute_catalog`, priced through an injected
//!   [`candidates::TimeEstimator`] that returns a `cost_estimate::Estimate`.
//! * [`egress`]: egress cost and time between clouds.
//! * [`optimizer`]: the chain dynamic program and an exact branch and bound for general DAGs, tested against
//!   exhaustive search; cost or time objective.
//! * [`recovery`] and [`monitor`]: managed-job recovery strategies (FAILOVER, EAGER_NEXT_REGION), the expected restart
//!   factor folded into `total_s`, the job status machine and preemption detection.
//! * [`autostop`]: autostop and autodown idle policy and the idle timer.
//! * [`refresh`]: price-catalog refresh records (source, as_of), staleness audit and drift.
//! * [`plan`]: DAG to plan to report.

pub mod autostop;
pub mod candidates;
pub mod dag;
pub mod egress;
pub mod monitor;
pub mod optimizer;
pub mod plan;
pub mod recovery;
pub mod refresh;
pub mod task;

//! webtrain-harness: price a run before it starts, meter it after, compare arms at matched quality.
//!
//! A job is a YAML file with two or more arms, usually one `fold` arm and one `gradient` arm, that run the
//! same task. Each arm is priced on a substrate (serverless, rental, VM, owned or CPU) by [`costmodel`], through
//! the shared `cost_estimate::Estimate` and the rows of [`pricing`]; [`costmodel::check_budget_with`] refuses a job whose
//! worst-case bound could exceed the budget, whose rates are weak or stale, or which has an unpriced arm. [`runner`]
//! executes each arm after the prediction has been written to disk, and [`record`] writes one content-addressed result per
//! run with that prediction inside its sealed body. [`calibrate`] sets prediction against measurement with tcofold's rule,
//! [`usage`] shapes a finished run as usage events, [`laws`] reads the records back through Amdahl, Gustafson, the USL, Jevons,
//! Hofstadter, Parkinson and the critical path, and [`provider`] is the boundary a live provider client would
//! implement. [`costmodel::compare`] reports dollars and quality per arm, and reports a ratio only when the fold arm
//! matched the best baseline's quality.
//! [`monitor`] runs ten lifecycle alarms over the same records and exports them as Prometheus text, OTLP JSON and usage events.
//! [`promote`] advances a checkpoint through release stages only when gates declared before the evidence was read pass.
//! [`dataset`] pins the data a job reads (a hub ref at a commit, checked against the `sources.json` corpusforge resolved) and seals it into each record.
//!
//! Built on hashtrinity: `Table` for every map, its YAML and JSON surfaces over one term ([`term`]), its
//! sha256 and hmac ([`hash`]). [`saga`] signs the job as a saga envelope in the wire contract of
//! Tasmanian-Cloud/saga (crates/saga-envelope), checked against a vector from an independent producer.
//! Nothing here posts money, writes a balance or sends a meter: see docs/substrates.md, "Money stack integration".

pub mod calibrate;
pub mod costmodel;
pub mod dataset;
pub mod energy;
pub mod hash;
pub mod laws;
pub mod mlflow;
pub mod monitor;
pub mod pricing;
pub mod promote;
pub mod provider;
pub mod providers;
pub mod record;
pub mod runner;
pub mod saga;
pub mod spec;
pub mod term;
pub mod transport;
pub mod usage;

/// Error type for the whole crate: a message that names what is wrong and where.
pub type Res<T> = Result<T, String>;

/// 3: per-item table digest, string labels, a list of git repositories, an env map, a nullable seed. 2: dollars as integer
/// minor units with an asset, a frozen prediction, an operation id. Schema 1 and 2 records still load and verify.
pub const SCHEMA_VERSION: i64 = 3;

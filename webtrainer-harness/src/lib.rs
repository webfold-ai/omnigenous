//! webtrain-harness: price a run before it starts, meter it after, compare arms at matched quality.
//!
//! A job is a YAML file with two or more arms, usually one `fold` arm and one `gradient` arm, that run the
//! same task. [`costmodel::check_budget`] refuses a job whose estimate could exceed the budget. [`runner`]
//! executes each arm and [`record`] writes one content-addressed result per run. [`costmodel::compare`] then
//! reports dollars and quality per arm, and reports a ratio only when the fold arm matched the best
//! baseline's quality.
//!
//! Built on hashtrinity: `Table` for every map, its YAML and JSON surfaces over one term ([`term`]), its
//! sha256 and hmac ([`hash`]). [`saga`] signs the job as a saga envelope in the wire contract of
//! Tasmanian-Cloud/saga (crates/saga-envelope), checked against a vector from an independent producer.

pub mod calibrate;
pub mod costmodel;
pub mod hash;
pub mod pricing;
pub mod provider;
pub mod record;
pub mod runner;
pub mod saga;
pub mod spec;
pub mod term;
pub mod usage;

/// Error type for the whole crate: a message that names what is wrong and where.
pub type Res<T> = Result<T, String>;

/// 2: dollars as integer minor units with an asset, a frozen prediction, an operation id. Schema 1 records still load.
pub const SCHEMA_VERSION: i64 = 2;

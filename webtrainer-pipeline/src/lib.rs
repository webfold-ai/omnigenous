//! webtrainer-pipeline: a pipeline is data, every step is a record, the gate is declared.
//!
//! Three ideas, one crate, each taken as a shape from a named incumbent and written natively:
//!
//! * **the asset graph** ([`pipeline`]) -- Dagster's software-defined assets: a step declares the
//!   assets it takes and makes by name, and the graph is *derived* from those names. A cycle is a
//!   validation error, not a runtime one.
//! * **the dev-environment submission surface** ([`devenv`], [`submit`]) -- velda's idea: a job is
//!   derived from the environment the developer already has (the lockfile, the toolchain, the
//!   composed config) and handed to roadrunner with no hand-written manifest.
//! * **the record as the cache** ([`record`], [`run`]) -- iotadb's experiment record is the only
//!   store: a step is a `run`, a retry an `attempt`, a pipeline-run slice a `shard`, an output an
//!   `artifact`, a number a `metric`, and `already_ran` on the Fingerprint is the cache.
//!
//! On top of those, [`mlgate`] is CML's idea in caretaker's hands (a declared `webfold-ml.yaml`,
//! a base-vs-head metrics comment, a regression as a finding) and [`modelkit`] is KitOps' shape on
//! freighter (one OCI artefact per model version, named by the Fingerprint).
//!
//! [`operator`] is DataFlow's shape over the same document: an operator declares the storage key
//! it reads and the key it writes in one shared store, and the pipeline names its verb
//! (generate, evaluate, filter, refine). The store is shared by the whole run -- an operator holds
//! no rows of its own -- and the store's read counter is what proves it.
//!
//! The crate is a library first; `webtrainer-pipeline` is the thin CLI.

pub mod devenv;
pub mod digest;
pub mod mlgate;
pub mod modelkit;
pub mod operator;
pub mod pipeline;
pub mod record;
pub mod run;
pub mod submit;

pub use devenv::DevEnvironment;
pub use mlgate::{compare, Comparison, MetricSet, MlGate};
pub use modelkit::{ModelKit, OciLayout};
pub use operator::{Operator, OperatorError, OperatorPipeline, SharedStorage, Verb};
pub use pipeline::{Pipeline, PipelineError};
pub use record::{IotadbSink, RecordSink, StepOutcome};
pub use run::{run_pipeline, Executor, RunReport};
pub use submit::{JobRequest, RunSpec, Source, Submitter};

//! cost-estimate: the one result type every estimator and every pricing stage in this repo speaks.
//!
//! An [`Estimate`] says how long a run takes, what it costs, how much energy it draws and whether it fits, each as a
//! [`Band`] or an `Option` (unknown stays `None`, never zero), and carries its own [`Provenance`]: who produced it,
//! how far to trust it ([`Confidence`]), which versioned rates priced it ([`RateRef`]) and what was assumed.
//!
//! Money is integer minor units with an explicit [`Asset`] ([`Minor`], [`CostBand`]), the same semantics as
//! `payments_amount::Cents` (see `docs/substrates.md`, "Money stack integration"). Floats exist only inside the time,
//! energy and rate-derivation arithmetic, and become money through one explicit rounding ([`Minor::from_f64_half_even`]).
//!
//! The canonical encoding ([`Estimate::canonical_json`]) is deterministic, so its sha256 ([`Estimate::digest`]) can be
//! frozen into a sealed record before a run starts. Nothing here does I/O, posts to a ledger or emits a meter.
//!
//! Built on hashtrinity only: [`wire`] holds the term helpers over its YAML and JSON surfaces.

pub mod band;
pub mod energy;
pub mod estimate;
pub mod estimator;
pub mod money;
pub mod rate;
pub mod usage;
pub mod wire;

pub use band::Band;
pub use energy::EnergyRecord;
pub use estimate::{
    Confidence, Energy, EnergyBasis, Estimate, Feasibility, MemComponent, MemEstimate, MemTier, Method, Phase, PhaseTime, Provenance,
    Subject, ESTIMATE_SCHEMA,
};
pub use estimator::{Declared, Estimator, FixedEstimator, Query};
pub use money::{parse_decimal_minor, Asset, CostBand, CostLine, Minor, Money};
pub use rate::{RateConfidence, RateRef};
pub use usage::{billable_key, Meter, UsageEvent, UsageRecord};

/// Error type for the whole crate: a message that names what is wrong and where.
pub type Res<T> = Result<T, String>;

/// sha256 as lowercase hex, from hashtrinity's crypto fold.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hashtrinity::hex::encode(hashtrinity::crypto::sha256(bytes))
}

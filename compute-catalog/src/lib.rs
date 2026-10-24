//! compute-catalog: what a run costs on each kind of substrate, and which candidate is cheapest.
//!
//! * [`row`]: a [`row::PriceRow`] is keyed `(substrate, provider, sku)` and carries integer minor-unit rates, a versioned
//!   `rate_id`, a `source`, an `as_of` date and a confidence. A rate that is not known is `None`.
//! * [`substrate`]: five cost models, pure functions from (a time [`cost_estimate::Estimate`], a [`substrate::Shape`], a
//!   row) to a priced [`cost_estimate::Estimate`]: serverless per-second, hourly rental (on-demand and spot), VM or
//!   droplet, owned hardware, plain CPU.
//! * [`gate`]: the staleness and confidence gate the budget guard and the ranker apply.
//! * [`rank`]: given a request, rank candidate rows by expected cost with bounds and say why the others were excluded.
//! * [`load`]: the strict YAML form of a price entry, so another provider is a price-book entry, not code.
//!
//! No I/O. Nothing here posts money, reads a balance or emits a meter; see `docs/substrates.md`.

pub mod catalog;
pub mod gate;
pub mod load;
pub mod provider;
pub mod rank;
pub mod row;
pub mod seed;
pub mod substrate;

pub use catalog::Catalog;
pub use cost_estimate::Res;
pub use gate::{days_between, Gate};
pub use provider::{Provider, Subprocessor};
pub use rank::{rank, worst_case_bound, Excluded, Ranked, Ranking, Request, Residency, SpotPolicy};
pub use row::{CpuTerms, NodeTco, OwnedBasis, OwnedTerms, PriceRow, RentalTerms, ServerlessTerms, Substrate, Terms, Unit, VmTerms};
pub use substrate::{price, Shape, SpotAssumption};

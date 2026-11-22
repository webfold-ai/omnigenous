//! Helpers over hashtrinity's one term: builders, readers, the canonical JSON form. They live in `cost-estimate`
//! (`wire`) so the estimate, the price rows and the records all encode through one implementation; this module keeps
//! the harness's old import path working.

pub use cost_estimate::wire::*;

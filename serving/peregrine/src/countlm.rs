//! `CountLM` — re-exported from `modelfold::countlm`, the canonical copy.
//!
//! This file used to be an older fork (1895 lines) of it: modelfold's has seven more public
//! functions (`from_seed_bytes_checked`, `load_checked`, `into_reader`, `into_reader_with`,
//! `p_true`, `p_true_all`, `size_bytes`) and 22 tests against this fork's 19; this fork had no public
//! item modelfold lacks. One home.
pub use modelfold::countlm::*;

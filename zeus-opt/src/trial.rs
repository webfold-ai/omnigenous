//! Trials: one run of a recurring job at one batch size.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialStatus {
    /// Handed out, no final result yet.
    Dispatched,
    Succeeded,
    /// Ended without a report (`end_trial` on a dispatched trial). Ignored by exploration and by the bandit.
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialKind {
    /// Pruning stage.
    Exploration,
    /// Thompson-sampling stage.
    Mab,
    /// Handed out while an exploration was still running: the best-known batch size (section 4.4).
    Concurrent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trial {
    /// Starts at 1.
    pub number: u64,
    pub batch_size: u32,
    pub kind: TrialKind,
    pub status: TrialStatus,
    /// Final time (s) and energy (J) of the whole run, set when it succeeds.
    pub time_s: Option<f64>,
    pub energy_j: Option<f64>,
    pub converged: Option<bool>,
}

/// Identifies a trial to the optimiser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialId {
    pub batch_size: u32,
    pub number: u64,
}

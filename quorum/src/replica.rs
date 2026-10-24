//! The replica-side state machine: healthy, healing, failed.
//!
//! This mirrors the shape of torchft's manager (`compute_quorum_results`: a replica whose step is below the quorum's
//! maximum step must heal from a max-step replica; a crash loses the replica's state) without any transport: the
//! "weights" are a single `u64` that is a deterministic function of the step count, so copying them from a source
//! replica is a plain assignment and a wrong source is detectable.

use crate::{heal_source, ReplicaId, Step};

const WEIGHTS_INIT: u64 = 0x9E37_79B9_7F4A_7C15;

fn mix(w: u64, step: Step) -> u64 {
    let mut z = w ^ step.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The weights of any replica that has committed exactly `step` steps from the initial state.
#[must_use]
pub fn weights_at(step: Step) -> u64 {
    (1..=step).fold(WEIGHTS_INIT, mix)
}

/// Replica state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplicaState {
    /// In sync with the quorum's maximum step; may report ready and commit.
    Healthy,
    /// Behind the quorum: must copy step and weights from `src` (whose step was `target`) before it may be ready.
    Healing {
        /// The chosen heal source.
        src: ReplicaId,
        /// The step the source had when the quorum formed.
        target: Step,
    },
    /// Crashed. All state is lost.
    Failed,
}

/// Why a heal attempt did not complete. The replica stays in `Healing` and must rejoin (abort and retry with the
/// next quorum, the PCCL idea).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HealError {
    /// The replica is not healing.
    NotHealing,
    /// The supplied source replica is not the one named by the quorum.
    WrongSource,
    /// The source is failed, not healthy, in another generation, or no longer at the target step.
    SourceUnavailable,
}

/// One replica.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replica {
    /// Replica id.
    pub id: ReplicaId,
    /// State.
    pub state: ReplicaState,
    /// Committed steps (or the step copied from a heal source).
    pub step: Step,
    /// Stand-in for the weights; always `weights_at(step)` for a correct replica.
    pub weights: u64,
    /// The (generation, members) of the last quorum this replica received. Cleared by a crash.
    pub view: Option<(u64, Vec<ReplicaId>)>,
}

impl Replica {
    /// A fresh healthy replica at step 0.
    #[must_use]
    pub fn new(id: ReplicaId) -> Replica {
        Replica {
            id,
            state: ReplicaState::Healthy,
            step: 0,
            weights: WEIGHTS_INIT,
            view: None,
        }
    }

    /// True unless failed.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.state != ReplicaState::Failed
    }

    /// Crash: all state is lost (no checkpoint is modelled).
    pub fn crash(&mut self) {
        self.state = ReplicaState::Failed;
        self.step = 0;
        self.weights = WEIGHTS_INIT;
        self.view = None;
    }

    /// Restart a failed replica: fresh state at step 0 (it will heal once it is in a quorum whose maximum step is
    /// higher). Returns false if the replica was not failed.
    pub fn restart(&mut self) -> bool {
        if self.state != ReplicaState::Failed {
            return false;
        }
        *self = Replica::new(self.id);
        true
    }

    /// Receive a formed quorum with the (replica, step) pairs of its members. A failed replica ignores it and
    /// returns false. Otherwise it stores the view and becomes `Healthy` if its step equals the maximum, `Healing`
    /// from [`heal_source`] if it is behind.
    pub fn on_quorum(
        &mut self,
        gen: u64,
        members: &[ReplicaId],
        steps: &[(ReplicaId, Step)],
    ) -> bool {
        if !self.is_live() {
            return false;
        }
        self.view = Some((gen, members.to_vec()));
        self.state = match heal_source(steps) {
            Some((src, max)) if self.step < max => ReplicaState::Healing { src, target: max },
            _ => ReplicaState::Healthy,
        };
        true
    }

    /// True if this replica is healthy and holds the view of generation `gen`.
    #[must_use]
    pub fn is_ready_candidate(&self, gen: u64) -> bool {
        self.state == ReplicaState::Healthy && matches!(&self.view, Some((g, _)) if *g == gen)
    }

    /// Copy step and weights from `src` and become healthy.
    ///
    /// # Errors
    /// See [`HealError`]; on error nothing changes.
    pub fn heal_from(&mut self, src: &Replica) -> Result<(), HealError> {
        let ReplicaState::Healing { src: want, target } = self.state else {
            return Err(HealError::NotHealing);
        };
        if want != src.id {
            return Err(HealError::WrongSource);
        }
        let my_gen = self.view.as_ref().map(|v| v.0);
        let src_gen = src.view.as_ref().map(|v| v.0);
        if src.state != ReplicaState::Healthy
            || src.step != target
            || my_gen.is_none()
            || my_gen != src_gen
        {
            return Err(HealError::SourceUnavailable);
        }
        self.step = src.step;
        self.weights = src.weights;
        self.state = ReplicaState::Healthy;
        Ok(())
    }

    /// A committed step on a healthy replica.
    pub fn local_commit(&mut self) {
        if self.state == ReplicaState::Healthy {
            self.step += 1;
            self.weights = mix(self.weights, self.step);
        }
    }
}

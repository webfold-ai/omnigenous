//! A torchft-style training-group quorum, written to match the Lean model in `proof/Quorum.lean`.
//!
//! * [`Quorum`] is the lighthouse-side state (`St` in the Lean file) and [`Quorum::apply`] / [`Quorum::step`] are
//!   `step`. [`Event`] is `Ev`. [`form_quorum`], [`heal_source`] and [`Quorum::can_commit`] are `formQuorum`,
//!   `healSource` and `canCommit`. List order and duplicate handling follow the Lean definitions (a join or a ready
//!   report is PREPENDED, `formQuorum` keeps the first occurrence of each id).
//! * [`should_commit`] is the manager-side vote gate of torchft (`should_commit` in `src/manager.rs`).
//! * [`Options`] switches on the three places where the Lean header says the model differs from upstream
//!   `quorum_compute`: the fast-quorum shortcut, the join timeout and the half-of-healthy check. With
//!   [`Options::MODEL`] (the default) none is on and the behaviour is exactly the Lean model.
//! * [`replica::Replica`] is the replica-side state machine (healthy, healing, failed), and [`sim::Sim`] is a
//!   deterministic in-memory simulator driven by a seeded RNG.
//!
//! Not implemented: any network transport, heartbeats as messages, the training loop, checkpoint bytes.
//! Std only, no std collections: lists are `Vec`s and the few keyed lookups use sorted vectors.

pub mod replica;
pub mod sim;

/// A replica id (the Lean model uses `Nat`).
pub type ReplicaId = u32;
/// A training step counter.
pub type Step = u64;

/// One event of the model (`Ev` in Lean).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Replica `r` asks to be part of the next quorum.
    Join(ReplicaId),
    /// Replica `r` is removed from the pending list and from the ready list. It stays in `members` until the next
    /// successful formation, as in the Lean model.
    Leave(ReplicaId),
    /// Replica `r` reports that it is ready to commit the next step.
    Ready(ReplicaId),
    /// Try to commit a step: succeeds only if the gate ([`Quorum::can_commit`]) holds.
    Commit,
    /// Try to form a quorum from the pending list.
    Form,
}

/// What an applied event did. The state change is the same as the Lean `step`; this only reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `Join`, `Leave` or `Ready` was applied.
    Applied,
    /// A `Form` succeeded and the generation is now this value.
    Formed(u64),
    /// A `Form` found no quorum; the state is unchanged.
    FormRejected,
    /// A `Commit` succeeded.
    Committed,
    /// A `Commit` gate failed; the state is unchanged.
    CommitRejected,
}

/// Divergences from the Lean model that follow upstream torchft's `quorum_compute`. All three default to off.
///
/// When any of them is on, the participants of a formation are also restricted to the replicas in the healthy set
/// ([`Quorum::set_healthy`]), as upstream does. With all three off the healthy set is ignored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Upstream "fast quorum": if every member of the previous quorum is still a healthy participant, form
    /// immediately and SKIP the minimum-size check, so the new quorum can be smaller than `min_replicas`. The Lean
    /// model has no such shortcut (it applies the gate to every formation).
    pub fast_quorum: bool,
    /// Upstream join timeout: when not every healthy replica is a participant, wait until the earliest participant
    /// has been waiting at least this many milliseconds. `None` forms without waiting (the Lean model).
    pub join_timeout_ms: Option<u64>,
    /// Upstream split-brain guard: refuse to form unless the participants are MORE than half of the healthy
    /// replicas (upstream rejects `participants <= healthy / 2`, integer division).
    pub half_healthy_check: bool,
}

impl Options {
    /// The Lean model: none of the upstream divergences.
    pub const MODEL: Options = Options {
        fast_quorum: false,
        join_timeout_ms: None,
        half_healthy_check: false,
    };

    /// All three upstream behaviours on, with the given join timeout.
    #[must_use]
    pub fn upstream(join_timeout_ms: u64) -> Options {
        Options {
            fast_quorum: true,
            join_timeout_ms: Some(join_timeout_ms),
            half_healthy_check: true,
        }
    }

    /// True if any divergence from the Lean model is on.
    #[must_use]
    pub fn any(&self) -> bool {
        self.fast_quorum || self.join_timeout_ms.is_some() || self.half_healthy_check
    }
}

impl Default for Options {
    fn default() -> Self {
        Options::MODEL
    }
}

/// `formQuorum`: a quorum from the participant list, duplicates removed (first occurrence kept), if it has at least
/// `min_replicas` distinct members; `None` otherwise.
#[must_use]
pub fn form_quorum(min_replicas: usize, participants: &[ReplicaId]) -> Option<Vec<ReplicaId>> {
    let d = dedup(participants);
    if min_replicas <= d.len() {
        Some(d)
    } else {
        None
    }
}

/// `List.eraseDups`: keep the first occurrence of each element.
#[must_use]
pub fn dedup(xs: &[ReplicaId]) -> Vec<ReplicaId> {
    let mut out: Vec<ReplicaId> = Vec::with_capacity(xs.len());
    for &x in xs {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out
}

/// `healSource`: from (replica, step) pairs pick a pair with the maximum step; ties keep the earlier pair.
/// `None` exactly when the list is empty.
#[must_use]
pub fn heal_source(pairs: &[(ReplicaId, Step)]) -> Option<(ReplicaId, Step)> {
    let (first, rest) = pairs.split_first()?;
    let mut acc = *first;
    for &q in rest {
        if acc.1 < q.1 {
            acc = q;
        }
    }
    Some(acc)
}

/// The manager-side commit decision (torchft `should_commit`): `votes` are (rank, vote) pairs. Once every one of
/// `world_size` distinct ranks has voted, the decision is `Some(true)` iff no vote was `false`. Before that it is
/// `None` (the real manager blocks). A later vote from the same rank replaces the earlier one.
#[must_use]
pub fn should_commit(world_size: usize, votes: &[(u32, bool)]) -> Option<bool> {
    let mut latest: Vec<(u32, bool)> = Vec::with_capacity(votes.len());
    for &(rank, v) in votes {
        match latest.binary_search_by_key(&rank, |p| p.0) {
            Ok(i) => latest[i].1 = v,
            Err(i) => latest.insert(i, (rank, v)),
        }
    }
    if latest.len() == world_size {
        Some(latest.iter().all(|p| p.1))
    } else {
        None
    }
}

/// The lighthouse-side state (`St` in Lean) plus the inputs the optional upstream behaviours need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quorum {
    /// The minimum number of distinct participants (`minR`).
    pub min_replicas: usize,
    /// Which upstream divergences are on.
    pub opts: Options,
    /// The current generation (quorum id).
    pub gen: u64,
    /// Members of the current quorum.
    pub members: Vec<ReplicaId>,
    /// Replicas waiting for the next quorum (newest first, may contain duplicates).
    pub pending: Vec<ReplicaId>,
    /// Replicas that joined since the last formation (includes `pending`).
    pub joiners: Vec<ReplicaId>,
    /// Replicas that reported ready for the next step.
    pub ready: Vec<ReplicaId>,
    /// Number of committed steps.
    pub committed: u64,
    /// Every quorum formed so far, with its generation.
    pub formed: Vec<(u64, Vec<ReplicaId>)>,
    healthy: Vec<ReplicaId>,
    now_ms: u64,
    join_times: Vec<(ReplicaId, u64)>,
}

impl Quorum {
    /// The Lean `start` state with the model options.
    #[must_use]
    pub fn new(min_replicas: usize) -> Quorum {
        Quorum::with_options(min_replicas, Options::MODEL)
    }

    /// The `start` state with explicit options.
    #[must_use]
    pub fn with_options(min_replicas: usize, opts: Options) -> Quorum {
        Quorum {
            min_replicas,
            opts,
            gen: 0,
            members: Vec::new(),
            pending: Vec::new(),
            joiners: Vec::new(),
            ready: Vec::new(),
            committed: 0,
            formed: Vec::new(),
            healthy: Vec::new(),
            now_ms: 0,
            join_times: Vec::new(),
        }
    }

    /// Set the healthy set (replicas with a fresh heartbeat). Only used when an [`Options`] flag is on.
    pub fn set_healthy(&mut self, healthy: &[ReplicaId]) {
        let mut h = dedup(healthy);
        h.sort_unstable();
        self.healthy = h;
    }

    /// The healthy set, sorted.
    #[must_use]
    pub fn healthy(&self) -> &[ReplicaId] {
        &self.healthy
    }

    /// Set the clock in milliseconds (the caller supplies time; there is no clock in this crate).
    pub fn set_now(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
    }

    /// The commit gate (`canCommit`): a non-empty quorum whose every member has reported ready.
    #[must_use]
    pub fn can_commit(&self) -> bool {
        !self.members.is_empty() && self.members.iter().all(|m| self.ready.contains(m))
    }

    /// One event, returning the new state and leaving `self` untouched (the shape of the Lean `step`).
    #[must_use]
    pub fn step(&self, ev: Event) -> Quorum {
        let mut s = self.clone();
        s.apply(ev);
        s
    }

    /// Apply a sequence of events (`run`).
    #[must_use]
    pub fn run(&self, evs: &[Event]) -> Quorum {
        let mut s = self.clone();
        for &e in evs {
            s.apply(e);
        }
        s
    }

    /// One event, in place. With [`Options::MODEL`] this is the Lean `step`.
    pub fn apply(&mut self, ev: Event) -> Outcome {
        match ev {
            Event::Join(r) => {
                self.pending.insert(0, r);
                self.joiners.insert(0, r);
                if !self.join_times.iter().any(|p| p.0 == r) {
                    self.join_times.push((r, self.now_ms));
                }
                Outcome::Applied
            }
            Event::Leave(r) => {
                self.pending.retain(|&x| x != r);
                self.ready.retain(|&x| x != r);
                self.join_times.retain(|p| p.0 != r);
                Outcome::Applied
            }
            Event::Ready(r) => {
                self.ready.insert(0, r);
                Outcome::Applied
            }
            Event::Commit => {
                if self.can_commit() {
                    self.ready.clear();
                    self.committed += 1;
                    Outcome::Committed
                } else {
                    Outcome::CommitRejected
                }
            }
            Event::Form => match self.candidate() {
                None => Outcome::FormRejected,
                Some(q) => {
                    self.gen += 1;
                    self.members = q.clone();
                    self.pending.clear();
                    self.joiners.clear();
                    self.ready.clear();
                    self.join_times.clear();
                    self.formed.push((self.gen, q));
                    Outcome::Formed(self.gen)
                }
            },
        }
    }

    /// The quorum a `Form` would produce now, or `None`. With all options off this is `form_quorum` on `pending`;
    /// otherwise it follows upstream `quorum_compute` in this order: healthy participants, fast quorum, minimum
    /// size, half of healthy, join timeout.
    #[must_use]
    pub fn candidate(&self) -> Option<Vec<ReplicaId>> {
        if !self.opts.any() {
            return form_quorum(self.min_replicas, &self.pending);
        }
        let parts: Vec<ReplicaId> = dedup(&self.pending)
            .into_iter()
            .filter(|r| self.healthy.binary_search(r).is_ok())
            .collect();
        if self.opts.fast_quorum
            && !self.members.is_empty()
            && self.members.iter().all(|m| parts.contains(m))
        {
            return Some(parts);
        }
        if parts.len() < self.min_replicas {
            return None;
        }
        if self.opts.half_healthy_check && parts.len() <= self.healthy.len() / 2 {
            return None;
        }
        if let Some(timeout) = self.opts.join_timeout_ms {
            let all_joined = parts.len() == self.healthy.len();
            let first = self
                .join_times
                .iter()
                .filter(|p| parts.contains(&p.0))
                .map(|p| p.1)
                .min()
                .unwrap_or(self.now_ms);
            if !all_joined && self.now_ms.saturating_sub(first) < timeout {
                return None;
            }
        }
        Some(parts)
    }
}

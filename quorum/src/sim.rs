//! A deterministic in-memory simulator: N replicas, one [`Quorum`] (the lighthouse), a seeded RNG that picks the
//! next action. No threads, no network, no clock. The same seed gives the same run.
//!
//! After every action [`Sim::check`] verifies the invariants the tests rely on; a violation is returned as an `Err`
//! string that names what broke. The simulator has ONE lighthouse, so "split brain" here means: the (generation,
//! members) views that replicas hold never disagree with each other or with the lighthouse's record for a
//! generation. It does not model two lighthouses or a partition.

use crate::replica::{weights_at, HealError, Replica, ReplicaState};
use crate::{should_commit, Event, Options, Outcome, Quorum, ReplicaId, Step};

/// A small deterministic RNG (splitmix64).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator from a seed.
    #[must_use]
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..n` (`n > 0`; modulo bias is irrelevant here).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Counters of what a run did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Actions taken.
    pub actions: u64,
    /// Crashes.
    pub crashes: u64,
    /// Restarts.
    pub restarts: u64,
    /// Successful formations.
    pub forms: u64,
    /// Formations rejected (below minimum).
    pub form_rejected: u64,
    /// Heals completed.
    pub heals: u64,
    /// Heal attempts that failed because the source was gone.
    pub heal_failures: u64,
    /// Committed steps.
    pub commits: u64,
    /// Commit attempts the gate refused.
    pub commit_rejected: u64,
}

/// The simulator.
#[derive(Clone, Debug)]
pub struct Sim {
    /// The lighthouse state.
    pub q: Quorum,
    /// The replicas, `replicas[i].id == i`.
    pub replicas: Vec<Replica>,
    /// What has happened.
    pub stats: Stats,
    rng: Rng,
    /// The step each replica last reported when it joined (used for a failed member, whose live step is gone).
    join_step: Vec<Step>,
    /// Sorted (generation, members) record of every view any replica was handed.
    seen_views: Vec<(u64, Vec<ReplicaId>)>,
    last_gen: u64,
}

impl Sim {
    /// `n` replicas (ids `0..n`), minimum quorum size `min_replicas`, seeded RNG, model options.
    #[must_use]
    pub fn new(n: usize, min_replicas: usize, seed: u64) -> Sim {
        Sim::with_options(n, min_replicas, seed, Options::MODEL)
    }

    /// As [`Sim::new`] with explicit options. When any option is on the healthy set is kept equal to the live
    /// replicas and the clock advances by one millisecond per action.
    #[must_use]
    pub fn with_options(n: usize, min_replicas: usize, seed: u64, opts: Options) -> Sim {
        let mut s = Sim {
            q: Quorum::with_options(min_replicas, opts),
            replicas: (0..n as u32).map(Replica::new).collect(),
            stats: Stats::default(),
            rng: Rng::new(seed),
            join_step: vec![0; n],
            seen_views: Vec::new(),
            last_gen: 0,
        };
        s.sync_health();
        s
    }

    fn sync_health(&mut self) {
        let live: Vec<ReplicaId> = self
            .replicas
            .iter()
            .filter(|r| r.is_live())
            .map(|r| r.id)
            .collect();
        self.q.set_healthy(&live);
    }

    fn live_ids(&self) -> Vec<usize> {
        (0..self.replicas.len())
            .filter(|&i| self.replicas[i].is_live())
            .collect()
    }

    fn pick(&mut self, ids: &[usize]) -> Option<usize> {
        if ids.is_empty() {
            None
        } else {
            Some(ids[self.rng.below(ids.len())])
        }
    }

    fn crash(&mut self, i: usize) {
        self.replicas[i].crash();
        self.stats.crashes += 1;
        self.sync_health();
    }

    fn restart(&mut self, i: usize) {
        if self.replicas[i].restart() {
            self.stats.restarts += 1;
            self.sync_health();
        }
    }

    fn join(&mut self, i: usize) {
        self.join_step[i] = self.replicas[i].step;
        self.q.apply(Event::Join(i as u32));
    }

    /// The failure detector: every failed replica is removed from `pending` and `ready`.
    fn detect(&mut self) {
        for i in 0..self.replicas.len() {
            if !self.replicas[i].is_live() {
                self.q.apply(Event::Leave(i as u32));
            }
        }
    }

    fn form(&mut self) -> Result<(), String> {
        match self.q.apply(Event::Form) {
            Outcome::Formed(g) => {
                self.stats.forms += 1;
                let members = self.q.members.clone();
                let steps: Vec<(ReplicaId, Step)> = members
                    .iter()
                    .map(|&m| {
                        let r = &self.replicas[m as usize];
                        (
                            m,
                            if r.is_live() {
                                r.step
                            } else {
                                self.join_step[m as usize]
                            },
                        )
                    })
                    .collect();
                for &m in &members {
                    self.replicas[m as usize].on_quorum(g, &members, &steps);
                }
                Ok(())
            }
            Outcome::FormRejected => {
                self.stats.form_rejected += 1;
                Ok(())
            }
            o => Err(format!("Form returned {o:?}")),
        }
    }

    /// Try to heal replica `i` from its named source. Checks the heal-source property when the source is usable.
    fn heal(&mut self, i: usize) -> Result<(), String> {
        let ReplicaState::Healing { src, target } = self.replicas[i].state else {
            return Ok(());
        };
        let source = self.replicas[src as usize].clone();
        // The source named by the quorum must have the maximum step reported by the quorum's members, and no
        // member may be above it.
        if let Some((g, members)) = &self.replicas[i].view {
            if *g == self.q.gen {
                if !members.contains(&src) {
                    return Err(format!(
                        "heal source {src} is not a member of generation {g}"
                    ));
                }
                let max = members
                    .iter()
                    .map(|&m| {
                        let r = &self.replicas[m as usize];
                        if r.is_live() && r.state == ReplicaState::Healthy {
                            r.step
                        } else {
                            0
                        }
                    })
                    .max()
                    .unwrap_or(0);
                if source.is_ready_candidate(*g) && source.step != target {
                    return Err(format!(
                        "source {src} step {} != target {target}",
                        source.step
                    ));
                }
                if source.is_ready_candidate(*g) && max > source.step {
                    return Err(format!(
                        "source {src} step {} below member max {max}",
                        source.step
                    ));
                }
            }
        }
        let mut me = self.replicas[i].clone();
        match me.heal_from(&source) {
            Ok(()) => {
                if me.step != target || me.weights != weights_at(me.step) {
                    return Err(format!("replica {i} healed to a wrong state"));
                }
                self.replicas[i] = me;
                self.stats.heals += 1;
                Ok(())
            }
            Err(HealError::SourceUnavailable) => {
                self.stats.heal_failures += 1;
                Ok(())
            }
            Err(e) => Err(format!("heal of {i} failed with {e:?}")),
        }
    }

    fn ready(&mut self, i: usize) {
        self.q.apply(Event::Ready(i as u32));
    }

    /// Commit. With `vote_gate` the replicas vote first (a member that is not healthy in the current generation
    /// votes false) and the `Commit` event is sent only if [`should_commit`] says yes; without it the event is
    /// sent blindly, which is what the quorum's own gate must withstand.
    fn commit(&mut self, vote_gate: bool) -> Result<(), String> {
        if vote_gate {
            let votes: Vec<(u32, bool)> = self
                .q
                .members
                .iter()
                .map(|&m| (m, self.replicas[m as usize].is_ready_candidate(self.q.gen)))
                .collect();
            if should_commit(self.q.members.len(), &votes) != Some(true) {
                return Ok(());
            }
        }
        let gate =
            !self.q.members.is_empty() && self.q.members.iter().all(|m| self.q.ready.contains(m));
        let before = self.q.committed;
        let o = self.q.apply(Event::Commit);
        let after = self.q.committed;
        match (gate, o) {
            (true, Outcome::Committed) if after == before + 1 => {}
            (false, Outcome::CommitRejected) if after == before => {}
            _ => {
                return Err(format!(
                    "commit gate {gate} but outcome {o:?} ({before} -> {after})"
                ))
            }
        }
        if o == Outcome::Committed {
            self.stats.commits += 1;
            for &m in &self.q.members.clone() {
                self.replicas[m as usize].local_commit();
            }
        } else {
            self.stats.commit_rejected += 1;
        }
        Ok(())
    }

    /// One random action followed by [`Sim::check`].
    ///
    /// # Errors
    /// The first violated invariant.
    pub fn tick(&mut self) -> Result<(), String> {
        self.stats.actions += 1;
        if self.q.opts.any() {
            let now = self.stats.actions;
            self.q.set_now(now);
        }
        let n = self.replicas.len();
        let all: Vec<usize> = (0..n).collect();
        let live = self.live_ids();
        let roll = self.rng.below(100);
        match roll {
            0..=6 => {
                if let Some(i) = self.pick(&live) {
                    self.crash(i);
                }
            }
            7..=17 => {
                let failed: Vec<usize> = all
                    .iter()
                    .copied()
                    .filter(|i| !self.replicas[*i].is_live())
                    .collect();
                if let Some(i) = self.pick(&failed) {
                    self.restart(i);
                }
            }
            18..=37 => {
                if let Some(i) = self.pick(&live) {
                    self.join(i);
                }
            }
            38..=45 => self.detect(),
            46..=57 => self.form()?,
            58..=71 => {
                let healing: Vec<usize> = live
                    .iter()
                    .copied()
                    .filter(|i| matches!(self.replicas[*i].state, ReplicaState::Healing { .. }))
                    .collect();
                if let Some(i) = self.pick(&healing) {
                    self.heal(i)?;
                }
            }
            72..=89 => {
                let gen = self.q.gen;
                let cands: Vec<usize> = live
                    .iter()
                    .copied()
                    .filter(|&i| {
                        self.replicas[i].is_ready_candidate(gen)
                            && self.q.members.contains(&(i as u32))
                    })
                    .collect();
                if let Some(i) = self.pick(&cands) {
                    self.ready(i);
                }
            }
            90..=97 => self.commit(true)?,
            _ => self.commit(false)?,
        }
        self.check()
    }

    /// Run `n` random actions.
    ///
    /// # Errors
    /// The first violated invariant, with the action index.
    pub fn run(&mut self, n: usize) -> Result<(), String> {
        for k in 0..n {
            self.tick().map_err(|e| format!("action {k}: {e}"))?;
        }
        Ok(())
    }

    /// The invariants checked after every action:
    /// the generation never decreases; the lighthouse's record has one member list per generation; every view any
    /// replica holds equals the lighthouse's record for that generation and equals every other replica's view of it;
    /// every live replica's weights are `weights_at(step)`; all healthy replicas holding the current view have the
    /// same step; no member list is below `min_replicas` (model options only).
    ///
    /// # Errors
    /// A description of the first violation.
    pub fn check(&mut self) -> Result<(), String> {
        if self.q.gen < self.last_gen {
            return Err(format!(
                "generation went {} -> {}",
                self.last_gen, self.q.gen
            ));
        }
        self.last_gen = self.q.gen;
        for (i, (g, m)) in self.q.formed.iter().enumerate() {
            if *g != i as u64 + 1 {
                return Err(format!("formed[{i}] has generation {g}"));
            }
            if !self.q.opts.any() && m.len() < self.q.min_replicas {
                return Err(format!("generation {g} formed with {} < min", m.len()));
            }
        }
        for r in &self.replicas {
            if let Some((g, m)) = &r.view {
                let rec = self.q.formed.iter().find(|f| f.0 == *g);
                if rec.map(|f| &f.1) != Some(m) {
                    return Err(format!(
                        "replica {} holds a view of generation {g} that differs from the record",
                        r.id
                    ));
                }
                match self.seen_views.binary_search_by_key(g, |p| p.0) {
                    Ok(k) if &self.seen_views[k].1 != m => {
                        return Err(format!("split brain: two member lists for generation {g}"))
                    }
                    Ok(_) => {}
                    Err(k) => self.seen_views.insert(k, (*g, m.clone())),
                }
            }
            if r.is_live() && r.weights != weights_at(r.step) {
                return Err(format!(
                    "replica {} weights do not match step {}",
                    r.id, r.step
                ));
            }
        }
        let gen = self.q.gen;
        let mut steps = self
            .replicas
            .iter()
            .filter(|r| r.is_ready_candidate(gen) && self.q.members.contains(&r.id))
            .map(|r| r.step);
        if let Some(first) = steps.next() {
            if steps.any(|s| s != first) {
                return Err(
                    "healthy members of the current quorum disagree on the step".to_string()
                );
            }
        }
        Ok(())
    }

    /// The quiet phase that shows recovery: no more crashes. Restart every failed replica, remove everyone from the
    /// lighthouse's lists, have every replica join, form, heal every healing replica, and then run `commits` rounds
    /// of (everyone ready, commit). Returns the number of steps committed.
    ///
    /// # Errors
    /// If the formation is rejected, a heal fails, a commit does not happen, or an invariant breaks.
    pub fn settle(&mut self, commits: usize) -> Result<usize, String> {
        let n = self.replicas.len();
        for i in 0..n {
            self.restart(i);
        }
        for i in 0..n {
            self.q.apply(Event::Leave(i as u32));
        }
        if self.q.opts.any() {
            let now = self.stats.actions + 1_000_000;
            self.q.set_now(now);
        }
        for i in 0..n {
            self.join(i);
        }
        self.form()?;
        let g = self.q.gen;
        if self.q.formed.last().map(|f| f.0) != Some(g) || self.q.members.len() != n {
            return Err("settle: the full group did not form".to_string());
        }
        let max = self.replicas.iter().map(|r| r.step).max().unwrap_or(0);
        for i in 0..n {
            if matches!(self.replicas[i].state, ReplicaState::Healing { .. }) {
                let heals = self.stats.heals;
                self.heal(i)?;
                if self.stats.heals != heals + 1 {
                    return Err(format!("settle: replica {i} did not heal"));
                }
            }
        }
        for r in &self.replicas {
            if r.state != ReplicaState::Healthy || r.step != max {
                return Err(format!(
                    "settle: replica {} is {:?} at step {} (max {max})",
                    r.id, r.state, r.step
                ));
            }
        }
        self.check()?;
        let c0 = self.q.committed;
        for _ in 0..commits {
            for i in 0..n {
                self.ready(i);
            }
            self.commit(true)?;
            self.check()?;
        }
        let done = (self.q.committed - c0) as usize;
        if done != commits {
            return Err(format!("settle: {done} of {commits} commits happened"));
        }
        for r in &self.replicas {
            if r.step != max + commits as u64 {
                return Err(format!(
                    "settle: replica {} at step {} after commits, want {}",
                    r.id,
                    r.step,
                    max + commits as u64
                ));
            }
        }
        Ok(done)
    }
}

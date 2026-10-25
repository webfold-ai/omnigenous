//! Managed-jobs recovery strategies (FAILOVER, EAGER_NEXT_REGION), restart budget, retry backoff, and the expected
//! restart factor folded into `total_s`.
//!
//! Adapted from SkyPilot (Apache-2.0), commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23):
//! `sky/jobs/recovery_strategy.py` (`StrategyExecutor.make`, `should_restart_on_failure`, `FailoverStrategyExecutor`,
//! `EagerFailoverStrategyExecutor`, `RETRY_INIT_GAP_SECONDS = 60`, `_MAX_RETRY_CNT = 240`, `_launch(max_retry=3)`) and
//! `sky/utils/common_utils.py` (`Backoff`). Rust port, modified: no asyncio, no cluster, no randomness (the jitter
//! sample is an argument); the strategies are expressed as expected latencies, not as a launch loop.
//!
//! Expected-restart factor (docs/research/calculon.md 4.9: "Spot preemption enters as an expected-restart factor in
//! `total_s`, not in `step_s`"): with preemptions arriving at rate `l` over the whole wall time and a cost `C` seconds
//! per preemption (restart latency plus redone work), `K = l*r / (1 - l*C)` preemptions and `wall = r / (1 - l*C)`.
//! This is `compute_catalog::SpotAssumption::expected_preemptions`, reused here, not re-derived.

use compute_catalog::SpotAssumption;
use cost_estimate::wire::{only, TermExt, T};
use cost_estimate::{Band, Estimate, Phase, PhaseTime, Res};

pub const RETRY_INIT_GAP_S: f64 = 60.0;
pub const MAX_RETRY_CNT: u32 = 240;
/// `_launch(max_retry=3)`: the default used for the one same-region attempt in FAILOVER.
pub const DEFAULT_LAUNCH_MAX_RETRY: u32 = 3;
pub const BACKOFF_JITTER: f64 = 0.4;
pub const BACKOFF_MULTIPLIER: f64 = 1.6;
pub const BACKOFF_MAX_FACTOR: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Retry the same region first; give up on it after the launch retries, then try anywhere.
    Failover,
    /// Terminate and relaunch in a different region at once. SkyPilot's default (`default=True` in the registry).
    EagerNextRegion,
}

impl Strategy {
    pub const DEFAULT: Strategy = Strategy::EagerNextRegion;

    pub fn name(self) -> &'static str {
        match self {
            Strategy::Failover => "FAILOVER",
            Strategy::EagerNextRegion => "EAGER_NEXT_REGION",
        }
    }

    pub fn parse(x: &str) -> Res<Strategy> {
        [Strategy::Failover, Strategy::EagerNextRegion]
            .into_iter()
            .find(|s| s.name().eq_ignore_ascii_case(x))
            .ok_or_else(|| format!("job_recovery strategy '{x}' is not one of FAILOVER, EAGER_NEXT_REGION"))
    }
}

/// The `job_recovery` field of a resources block: a strategy name, or a mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobRecovery {
    pub strategy: Strategy,
    pub max_restarts_on_errors: u32,
    pub recover_on_exit_codes: Vec<u8>,
}

impl Default for JobRecovery {
    fn default() -> Self {
        JobRecovery { strategy: Strategy::DEFAULT, max_restarts_on_errors: 0, recover_on_exit_codes: vec![] }
    }
}

fn exit_code(v: &T, w: &str) -> Res<u8> {
    v.as_num_text().and_then(|n| n.parse::<u8>().ok()).ok_or(format!("{w}: exit codes are whole numbers 0 to 255"))
}

impl JobRecovery {
    pub fn from_term(t: &T, w: &str) -> Res<JobRecovery> {
        if let Some(s) = t.as_str() {
            return Ok(JobRecovery { strategy: Strategy::parse(s).map_err(|e| format!("{w}: {e}"))?, ..JobRecovery::default() });
        }
        only(t, &["strategy", "max_restarts_on_errors", "recover_on_exit_codes"], w)?;
        let strategy = match t.get("strategy") {
            None | Some(T::Nb) => Strategy::DEFAULT,
            Some(v) => Strategy::parse(v.as_str().ok_or(format!("{w}.strategy: expected text"))?).map_err(|e| format!("{w}: {e}"))?,
        };
        let max_restarts_on_errors = match t.get("max_restarts_on_errors") {
            None => 0,
            Some(v) => {
                v.as_num_text().and_then(|n| n.parse().ok()).ok_or(format!("{w}.max_restarts_on_errors: expected a whole number >= 0"))?
            }
        };
        let recover_on_exit_codes = match t.get("recover_on_exit_codes") {
            None => vec![],
            Some(v) => match v.as_arr() {
                Some(items) => items.iter().map(|i| exit_code(i, w)).collect::<Res<Vec<_>>>()?,
                None => vec![exit_code(v, w)?],
            },
        };
        Ok(JobRecovery { strategy, max_restarts_on_errors, recover_on_exit_codes })
    }
}

/// `StrategyExecutor.should_restart_on_failure`: the counter of user-program failures already retried.
#[derive(Clone, Debug, Default)]
pub struct RestartBudget {
    pub restarts: u32,
}

impl RestartBudget {
    /// An exit code in `recover_on_exit_codes` restarts without using the budget; otherwise one restart is counted and
    /// allowed while the count is within `max_restarts_on_errors`.
    pub fn should_restart(&mut self, cfg: &JobRecovery, exit_codes: &[i32]) -> bool {
        if exit_codes.iter().any(|c| u8::try_from(*c).is_ok_and(|c| cfg.recover_on_exit_codes.contains(&c))) {
            return true;
        }
        self.restarts += 1;
        self.restarts <= cfg.max_restarts_on_errors
    }
}

/// `common_utils.Backoff`: exponential with jitter. Port note: upstream draws `random.uniform(-J*b, J*b)` and ADDS it
/// to the stored backoff, so noise accumulates in the state; that is kept. The sample is the `noise` argument in
/// `[-1, 1]` (0 gives the nominal sequence), so the type stays pure.
#[derive(Clone, Debug)]
pub struct Backoff {
    initial: bool,
    current: f64,
    initial_backoff: f64,
    max_backoff: f64,
    multiplier: f64,
}

impl Backoff {
    pub fn new(initial_backoff: f64, max_backoff_factor: u32) -> Backoff {
        Backoff {
            initial: true,
            current: 0.0,
            initial_backoff,
            max_backoff: f64::from(max_backoff_factor) * initial_backoff,
            multiplier: BACKOFF_MULTIPLIER,
        }
    }

    /// The launch retry gap: `Backoff(RETRY_INIT_GAP_SECONDS)`.
    pub fn launch() -> Backoff {
        Backoff::new(RETRY_INIT_GAP_S, BACKOFF_MAX_FACTOR)
    }

    pub fn next(&mut self, noise: f64) -> f64 {
        let noise = noise.clamp(-1.0, 1.0);
        if self.initial {
            self.initial = false;
            self.current = self.initial_backoff.min(self.max_backoff);
        } else {
            self.current = (self.current * self.multiplier).min(self.max_backoff);
        }
        self.current += noise * BACKOFF_JITTER * self.current;
        self.current
    }
}

/// Assumed facts about the spot market and the job that the strategies need. Nothing in this repo measures them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryModel {
    pub preempt_per_h: f64,
    /// Checkpoint interval; on average half of it is redone after a preemption.
    pub checkpoint_interval_s: f64,
    /// Seconds from "launch" to the job running again in a region with capacity (provision, image, reload).
    pub launch_s: f64,
    /// Probability the preempted region can launch again right away.
    pub p_same_region_ok: f64,
}

impl RecoveryModel {
    /// ASSUMPTIONS, not sourced: the same 0.1 preemptions/h as `SpotAssumption::LABELLED_DEFAULT`, a 10 minute
    /// checkpoint interval, a 2 minute launch, and an even chance the same region has capacity again.
    pub const LABELLED_DEFAULT: RecoveryModel =
        RecoveryModel { preempt_per_h: 0.1, checkpoint_interval_s: 600.0, launch_s: 120.0, p_same_region_ok: 0.5 };

    pub fn validate(&self) -> Res<()> {
        let ok = self.preempt_per_h.is_finite()
            && self.preempt_per_h >= 0.0
            && self.checkpoint_interval_s.is_finite()
            && self.checkpoint_interval_s >= 0.0
            && self.launch_s.is_finite()
            && self.launch_s >= 0.0
            && (0.0..=1.0).contains(&self.p_same_region_ok);
        if ok {
            Ok(())
        } else {
            Err("recovery model: rates and times must be finite and >= 0, p_same_region_ok in [0, 1]".into())
        }
    }

    /// Time wasted by FAILOVER's one same-region attempt when it fails: `_launch(max_retry=3)` sleeps a backoff after
    /// each failed attempt but the last, so the nominal gaps are 60 s and 96 s.
    pub fn same_region_failure_wait_s() -> f64 {
        let mut b = Backoff::launch();
        (0..DEFAULT_LAUNCH_MAX_RETRY - 1).map(|_| b.next(0.0)).sum()
    }

    /// Expected seconds from preemption to the job running again.
    ///
    /// * FAILOVER: with probability `p` the same region launches (`launch_s`); otherwise the same-region attempts fail
    ///   (`same_region_failure_wait_s`), the cluster is cleaned up and a launch anywhere follows (`launch_s`).
    /// * EAGER_NEXT_REGION: terminate and launch elsewhere at once, `launch_s`.
    ///
    /// Not modelled: a launch that finds no capacity anywhere (upstream retries every 60 s, up to 240 times), a price
    /// difference between regions, and a higher repeat-preemption rate in the same region (the stated rationale for
    /// EAGER_NEXT_REGION). Those are UNVERIFIED and left out rather than invented.
    pub fn expected_restart_s(&self, s: Strategy) -> f64 {
        match s {
            Strategy::Failover => self.launch_s + (1.0 - self.p_same_region_ok) * Self::same_region_failure_wait_s(),
            Strategy::EagerNextRegion => self.launch_s,
        }
    }

    /// The spot assumption the catalog prices with, for this strategy.
    pub fn spot_assumption(&self, s: Strategy) -> SpotAssumption {
        SpotAssumption {
            preempt_per_h: self.preempt_per_h,
            restart_s: self.expected_restart_s(s),
            lost_work_s: self.checkpoint_interval_s / 2.0,
        }
    }
}

/// `wall / productive` for a spot run, or `None` when preemptions outpace progress (`l*C >= 1`). It does not depend on
/// the run length: `1 / (1 - l*C)`.
pub fn expected_restart_factor(a: &SpotAssumption) -> Option<f64> {
    let k_per_s = a.expected_preemptions(1.0)?;
    Some(1.0 + k_per_s * (a.restart_s + a.lost_work_s))
}

/// Folds the expected restarts into a time estimate's `total_s` (band: no preemption, expected, mean + 3 sd + 1) and
/// records them as a `restart` phase and an assumption. The input is productive time; the output is wall time.
pub fn fold_restarts(time: &Estimate, a: &SpotAssumption) -> Res<Estimate> {
    a.validate()?;
    let run = time.total_s.ok_or("fold_restarts: the time estimate has no total_s")?;
    let c = a.restart_s + a.lost_work_s;
    let at = |r: f64, hi: bool| -> Res<f64> {
        let k = a
            .expected_preemptions(r)
            .ok_or("preemptions outpace progress (preempt rate x cost per preemption >= 1): the run does not finish in expectation")?;
        Ok(r + if hi { SpotAssumption::pessimistic_preemptions(k) } else { k } * c)
    };
    let band = Band::new(run.lo, at(run.p50, false)?, at(run.hi, true)?)?;
    let mut e = time.clone();
    e.phases.push(PhaseTime { phase: Phase::Restart, seconds: band.p50 - run.p50 });
    e.total_s = Some(band);
    e.provenance.assumptions.push(format!(
        "expected restarts folded into total_s: {:.3} preemptions/h, {:.0} s restart + {:.0} s redone per preemption (calculon.md 4.9)",
        a.preempt_per_h, a.restart_s, a.lost_work_s
    ));
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_estimate::wire::parse_yaml_text;
    use cost_estimate::{Declared, Estimator, Query};

    fn jr(src: &str) -> Res<JobRecovery> {
        JobRecovery::from_term(&parse_yaml_text(src)?, "job_recovery")
    }

    #[test]
    fn strategy_names_and_default() {
        assert_eq!(Strategy::parse("failover").unwrap(), Strategy::Failover);
        assert_eq!(Strategy::parse("EAGER_NEXT_REGION").unwrap(), Strategy::EagerNextRegion);
        assert!(Strategy::parse("eager").is_err());
        assert_eq!(JobRecovery::default().strategy, Strategy::EagerNextRegion);
        assert_eq!(jr("FAILOVER").unwrap().strategy, Strategy::Failover);
        let m = jr("strategy: failover\nmax_restarts_on_errors: 2\nrecover_on_exit_codes: [33, 34]\n").unwrap();
        assert_eq!((m.strategy, m.max_restarts_on_errors, m.recover_on_exit_codes), (Strategy::Failover, 2, vec![33, 34]));
        assert_eq!(jr("recover_on_exit_codes: 7\n").unwrap().recover_on_exit_codes, vec![7], "a single integer is normalised to a list");
        assert!(jr("recover_on_exit_codes: 300\n").is_err());
        assert!(jr("bogus: 1\n").is_err());
    }

    #[test]
    fn restart_budget_matches_should_restart_on_failure() {
        let cfg = JobRecovery { max_restarts_on_errors: 2, recover_on_exit_codes: vec![33], ..JobRecovery::default() };
        let mut b = RestartBudget::default();
        assert!(b.should_restart(&cfg, &[1]) && b.should_restart(&cfg, &[1]));
        assert!(!b.should_restart(&cfg, &[1]), "third failure exceeds max_restarts_on_errors = 2");
        assert!(b.should_restart(&cfg, &[33]), "a matching exit code recovers regardless of the budget");
        assert_eq!(b.restarts, 3, "and does not count against it");
        assert!(!RestartBudget::default().should_restart(&JobRecovery::default(), &[1]), "default budget is zero restarts");
    }

    #[test]
    fn backoff_follows_the_upstream_sequence() {
        // Nominal (no jitter): 60, 96, 153.6, 245.76, then capped at 5 x 60 = 300.
        let mut b = Backoff::launch();
        let seq: Vec<f64> = (0..6).map(|_| b.next(0.0)).collect();
        for (got, want) in seq.iter().zip([60.0, 96.0, 153.6, 245.76, 300.0, 300.0]) {
            assert!((got - want).abs() < 1e-9, "{seq:?}");
        }
        // Jitter is +-40 percent and is added into the state, as upstream.
        let mut j = Backoff::launch();
        assert!((j.next(1.0) - 84.0).abs() < 1e-9 && (j.next(-1.0) - 84.0 * 1.6 * 0.6).abs() < 1e-9);
        assert!((RecoveryModel::same_region_failure_wait_s() - 156.0).abs() < 1e-9);
    }

    #[test]
    fn eager_next_region_never_waits_and_failover_waits_when_the_region_is_full() {
        let m = RecoveryModel::LABELLED_DEFAULT;
        assert_eq!(m.expected_restart_s(Strategy::EagerNextRegion), 120.0);
        assert!((m.expected_restart_s(Strategy::Failover) - (120.0 + 0.5 * 156.0)).abs() < 1e-9);
        let sure = RecoveryModel { p_same_region_ok: 1.0, ..m };
        assert_eq!(sure.expected_restart_s(Strategy::Failover), sure.expected_restart_s(Strategy::EagerNextRegion));
        let full = RecoveryModel { p_same_region_ok: 0.0, ..m };
        assert!(full.expected_restart_s(Strategy::Failover) > full.expected_restart_s(Strategy::EagerNextRegion));
        assert!(RecoveryModel { p_same_region_ok: 1.5, ..m }.validate().is_err());
        assert_eq!(m.spot_assumption(Strategy::EagerNextRegion).lost_work_s, 300.0);
    }

    #[test]
    fn restart_factor_is_one_over_one_minus_l_c_and_never_below_one() {
        let a = SpotAssumption { preempt_per_h: 0.36, restart_s: 100.0, lost_work_s: 400.0 };
        // l = 1e-4 per s, C = 500 s, l*C = 0.05.
        assert!((expected_restart_factor(&a).unwrap() - 1.0 / 0.95).abs() < 1e-12);
        assert_eq!(expected_restart_factor(&SpotAssumption { preempt_per_h: 0.0, ..a }), Some(1.0));
        assert_eq!(expected_restart_factor(&SpotAssumption { preempt_per_h: 7.2, ..a }), None, "l*C = 1");
    }

    #[test]
    fn fold_restarts_scales_total_s_and_matches_the_factor() {
        let t = Declared.estimate(&Query { est_seconds: Some(7200.0), ..Query::default() }).unwrap();
        let a = SpotAssumption { preempt_per_h: 0.36, restart_s: 100.0, lost_work_s: 400.0 };
        let e = fold_restarts(&t, &a).unwrap();
        let b = e.total_s.unwrap();
        assert!((b.p50 - 7200.0 / 0.95).abs() < 1e-6);
        assert_eq!(b.lo, 7200.0, "the low end assumes no preemption");
        assert!(b.hi > b.p50);
        assert!(e.phases.iter().any(|p| p.phase == Phase::Restart && (p.seconds - (b.p50 - 7200.0)).abs() < 1e-9));
        assert!(fold_restarts(&Declared.estimate(&Query::default()).unwrap(), &a).is_err(), "no duration, no fold");
        assert!(fold_restarts(&t, &SpotAssumption { preempt_per_h: 7.2, ..a }).is_err());
    }

    #[test]
    fn closed_form_agrees_with_a_branching_process_simulation() {
        // Preemptions arrive Poisson(l) over all wall time; each adds C seconds of wall (and of exposure). Simulated with a
        // fixed LCG, so the test is deterministic. Mean wall must be within 2 percent of r / (1 - l*C).
        let (l, c, r) = (1.0 / 3600.0 * 0.5, 600.0_f64, 10_800.0_f64);
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut unit = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let runs = 4000;
        let mean: f64 = (0..runs)
            .map(|_| {
                // Walk the exposure window: events in [0, window); each event extends the window by c.
                let (mut window, mut t) = (r, 0.0_f64);
                loop {
                    t += -unit().ln() / l;
                    if t >= window {
                        break window;
                    }
                    window += c;
                }
            })
            .sum::<f64>()
            / f64::from(runs);
        let want = r / (1.0 - l * c);
        assert!((mean - want).abs() / want < 0.02, "simulated {mean}, closed form {want}");
    }
}

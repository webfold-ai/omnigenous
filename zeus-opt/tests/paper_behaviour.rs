//! Behaviours the paper describes, checked on a SYNTHETIC workload (a made-up convex batch-size cost curve with noise)
//! and, where possible, on the real JIT profiles Zeus publishes. The workload numbers are invented to have a known
//! optimum; nothing here is a published measurement except the two embedded profiles, and no test asserts a paper
//! percentage (the paper's 15.3% to 75.8% energy savings are about real GPUs and cannot be reproduced offline).

use zeus_opt::job::{Decision, EpochReport, PowerPlan, RecurringJob};
use zeus_opt::power_limit::{parse_zeus_profile_csv, Config, PowerLimitMeasurement, PowerLimitOptimizer, ProfilerIo, Selector, State};
use zeus_opt::{JobParams, Res, Xoshiro256pp};

const A40: &str = include_str!("data/A40+resnet18+gpu0.csv");
const V100_2: &str = include_str!("data/V100+resnet18+gpu0,1.csv");

const GPU_MAX_W: f64 = 250.0;
const AVG_POWER_W: f64 = 200.0;

/// SYNTHETIC: epochs to reach the target at a batch size, before noise. `None` = never reaches the target.
fn epochs_to_target(bs: u32, phase: u32) -> Option<f64> {
    match (phase, bs) {
        (_, 8) => None,
        (0, 16) => Some(14.0),
        (0, 32) => Some(10.0),
        (0, 64) => Some(9.0),
        (0, 128) => Some(16.0),
        (0, 256) => Some(25.0),
        // after data drift the larger batch size becomes best
        (_, 16) => Some(14.0),
        (_, 32) => Some(12.0),
        (_, 64) => Some(14.0),
        (_, 128) => Some(7.0),
        (_, 256) => Some(25.0),
        _ => None,
    }
}

/// SYNTHETIC: seconds per epoch; bigger batches are faster per epoch.
fn epoch_time(bs: u32) -> f64 {
    60.0 * (8.0 / bs as f64).powf(0.3)
}

fn params(default_bs: u32, beta: Option<f64>, window: usize, seed: u64) -> JobParams {
    let mut p = JobParams::new("sim", &[8, 16, 32, 64, 128, 256], default_bs).unwrap();
    p.beta_knob = beta;
    p.window_size = window;
    p.max_epochs = 30;
    p.seed = seed;
    p
}

/// Run one recurrence to its end and return its cost (None if it was never reported).
fn run_recurrence(job: &mut RecurringJob, noise: &mut Xoshiro256pp, phase: u32) -> (u32, f64, bool) {
    let plan = job.begin_recurrence().unwrap();
    let bs = plan.trial.batch_size;
    if plan.power == PowerPlan::ProfileFirstEpoch {
        job.set_profile(vec![PowerLimitMeasurement::new(250, 100.0, 1.0).unwrap(), PowerLimitMeasurement::new(150, 70.0, 1.2).unwrap()])
            .unwrap();
    }
    let need = epochs_to_target(bs, phase).map(|e| (e * (0.9 + 0.2 * noise.next_f64())).ceil() as u32);
    let mut epoch = 0;
    loop {
        epoch += 1;
        let t = epoch_time(bs);
        let metric = match need {
            Some(n) if epoch >= n => 0.6,
            _ => 0.3,
        };
        match job.epoch_done(EpochReport { time_s: t, energy_j: t * AVG_POWER_W, metric }).unwrap() {
            Decision::Continue => {}
            Decision::Stop(r) => {
                let o = job.outcomes.last().unwrap();
                return (bs, o.cost, r.converged);
            }
        }
    }
}

fn simulate(job_params: JobParams, n: usize, drift_at: Option<usize>, noise_seed: u64) -> Vec<(u32, f64, bool)> {
    let mut job = RecurringJob::new(job_params, GPU_MAX_W, 1).unwrap();
    let mut noise = Xoshiro256pp::from_seed(noise_seed);
    (0..n).map(|i| run_recurrence(&mut job, &mut noise, if drift_at.is_some_and(|d| i >= d) { 1 } else { 0 })).collect()
}

#[test]
fn the_bandit_concentrates_on_the_cheapest_batch_size() {
    // Section 4.3 / Figure 4: after pruning, Thompson sampling converges to the batch size with the lowest cost.
    let mut hits = 0;
    let mut total = 0;
    for seed in 0..8u64 {
        let runs = simulate(params(32, Some(2.0), 0, seed), 60, None, 1000 + seed);
        for r in &runs[40..] {
            total += 1;
            if r.0 == 64 {
                hits += 1;
            }
        }
    }
    let frac = hits as f64 / total as f64;
    assert!(frac > 0.8, "best batch size (64) chosen in only {:.0}% of the last 20 recurrences over 8 seeds", frac * 100.0);
}

#[test]
fn pruning_drops_batch_sizes_that_never_reach_the_target() {
    let mut job = RecurringJob::new(params(32, Some(2.0), 0, 1), GPU_MAX_W, 1).unwrap();
    let mut noise = Xoshiro256pp::from_seed(5);
    for _ in 0..25 {
        run_recurrence(&mut job, &mut noise, 0);
    }
    let arms: Vec<u32> = job.optimizer().arms().iter().map(|a| a.batch_size).collect();
    assert!(!arms.is_empty());
    assert!(!arms.contains(&8), "batch size 8 never converges and must be pruned: {arms:?}");
    assert!(arms.contains(&64));
}

#[test]
fn early_stopping_cuts_the_cost_of_exploring_bad_batch_sizes() {
    // Section 4.4 "Handling stragglers": a run whose cost exceeds beta * min cost is stopped. Without it the
    // non-converging batch size burns max_epochs; with it the run ends once it costs more than twice the best.
    let (mut with, mut without) = (0.0, 0.0);
    for seed in 0..6u64 {
        let cost = |beta| simulate(params(64, beta, 0, seed), 30, None, 77 + seed).iter().map(|r| r.1).sum::<f64>();
        let (w, wo) = (cost(Some(2.0)), cost(None));
        assert!(w < wo, "seed {seed}: early stopping must not cost more ({w:.0} vs {wo:.0})");
        with += w;
        without += wo;
    }
    // Measured on this synthetic workload: about 16% lower total cost over the first 30 recurrences.
    assert!(with < 0.9 * without, "expected at least 10% saving: {with:.0} vs {without:.0}");
}

#[test]
fn a_window_lets_the_bandit_follow_data_drift() {
    // Section 4.4 "Handling data drift": with a window of N recent observations the belief tracks a non-stationary cost.
    let (mut windowed, mut unwindowed) = (0usize, 0usize);
    for seed in 0..8u64 {
        let w = simulate(params(32, Some(2.0), 10, seed), 120, Some(50), 500 + seed);
        let u = simulate(params(32, Some(2.0), 0, seed), 120, Some(50), 500 + seed);
        windowed += w[90..].iter().filter(|r| r.0 == 128).count();
        unwindowed += u[90..].iter().filter(|r| r.0 == 128).count();
    }
    assert!(windowed > unwindowed, "windowed picked the new best {windowed} times, unwindowed {unwindowed}");
    assert!(windowed as f64 > 0.5 * 8.0 * 30.0, "windowed bandit should mostly follow the drift: {windowed}/240");
}

#[test]
fn runs_are_reproducible_from_the_seeds() {
    let a = simulate(params(32, Some(2.0), 10, 3), 90, Some(30), 9);
    let b = simulate(params(32, Some(2.0), 10, 3), 90, Some(30), 9);
    assert_eq!(a, b);
    // A different bandit seed changes the Thompson draws (the pruning phase is deterministic by construction).
    let c = simulate(params(32, Some(2.0), 10, 4), 90, Some(30), 9);
    assert_ne!(a.iter().map(|r| r.0).collect::<Vec<_>>(), c.iter().map(|r| r.0).collect::<Vec<_>>());
}

// ---- power limit ---------------------------------------------------------------------------------------------

/// Larger eta weighs energy more, so the chosen limit can only move toward lower energy and higher time.
fn monotone_in_eta(profile: &[PowerLimitMeasurement], world_size: u32) {
    let mut last: Option<(f64, f64)> = None;
    for i in 0..=20 {
        let eta = i as f64 / 20.0;
        let pl = Selector::ZeusCost { eta, world_size }.select(profile).unwrap();
        let m = profile.iter().find(|m| m.power_limit_w == pl).unwrap();
        if let Some((e0, t0)) = last {
            assert!(m.energy_j <= e0 + 1e-9, "energy rose with eta at eta={eta}");
            assert!(m.time_s >= t0 - 1e-9, "time fell with eta at eta={eta}");
        }
        last = Some((m.energy_j, m.time_s));
    }
}

#[test]
fn raising_eta_trades_time_for_energy_on_the_published_profiles() {
    // Section 3.2: eta = 0 optimises time only, eta = 1 energy only; in between is the Pareto tradeoff (section 2.3).
    monotone_in_eta(&parse_zeus_profile_csv(A40).unwrap(), 1);
    monotone_in_eta(&parse_zeus_profile_csv(V100_2).unwrap(), 2);
    let v = parse_zeus_profile_csv(V100_2).unwrap();
    assert_eq!(Selector::ZeusCost { eta: 0.0, world_size: 2 }.select(&v).unwrap(), Selector::Time.select(&v).unwrap());
    assert_eq!(Selector::ZeusCost { eta: 1.0, world_size: 2 }.select(&v).unwrap(), Selector::Energy.select(&v).unwrap());
}

/// A hardware model: step time and power as functions of the limit, driving the real state machine through ProfilerIo.
struct HwModel {
    limit_w: f64,
    window: Option<(f64, f64)>,
    t: f64,
    e: f64,
}

impl HwModel {
    // SYNTHETIC: the GPU draws its limit; power above an 80 W static floor scales as frequency cubed, and step time is
    // inversely proportional to frequency. Energy per step is then proportional to p / cbrt(p - 80), which has its
    // minimum at p = 120 W (d/dp ln: 1/p = 1/(3 (p - 80))), strictly inside the 100..300 W sweep.
    fn freq(&self) -> f64 {
        ((self.limit_w - 80.0) / 220.0).cbrt()
    }
    fn step_time(&self) -> f64 {
        0.1 / self.freq()
    }
    fn power(&self) -> f64 {
        self.limit_w
    }
    fn run_step(&mut self) {
        let t = self.step_time();
        self.t += t;
        self.e += t * self.power();
    }
}

impl ProfilerIo for HwModel {
    fn set_power_limit_mw(&mut self, mw: u32) -> Res<()> {
        self.limit_w = mw as f64 / 1000.0;
        Ok(())
    }
    fn begin_window(&mut self, _key: &str) -> Res<()> {
        self.window = Some((self.t, self.e));
        Ok(())
    }
    fn end_window(&mut self, _key: &str, cancel: bool) -> Res<Option<(f64, f64)>> {
        let (t0, e0) = self.window.take().ok_or("no open window")?;
        Ok(if cancel { None } else { Some((self.e - e0, self.t - t0)) })
    }
}

fn jit(selector: Selector) -> (u32, usize, PowerLimitOptimizer) {
    let mut hw = HwModel { limit_w: 0.0, window: None, t: 0.0, e: 0.0 };
    let cfg = Config { selector, ..Config::default() };
    let mut o = PowerLimitOptimizer::new(&mut hw, (100_000, 300_000), cfg).unwrap();
    let mut steps = 0;
    while o.optimal_w().is_none() {
        o.on_step_begin(&mut hw).unwrap();
        hw.run_step();
        steps += 1;
        assert!(steps < 100_000);
    }
    (o.optimal_w().unwrap(), steps, o)
}

#[test]
fn jit_profiling_uses_the_documented_default_step_budget() {
    // Defaults: wait 1, warmup 10, profile 40, step 25 W over 100..300 W = 9 limits.
    // Steps needed = (wait + 1) + 9 * (warmup + profile) = 2 + 450.
    let (_, steps, o) = jit(Selector::Energy);
    assert_eq!(o.power_limits_mw().len(), 9);
    assert_eq!(steps, 2 + 9 * (10 + 40));
    assert_eq!(o.measurements.len(), 9);
    assert_eq!(o.measurements[0].power_limit_w, 300);
    assert_eq!(o.measurements[8].power_limit_w, 100);
}

#[test]
fn jit_finds_the_optimum_the_model_implies_for_each_selector() {
    let (w_time, _, _) = jit(Selector::Time);
    assert_eq!(w_time, 300, "the model is strictly faster at higher limits");
    let (w_energy, _, o) = jit(Selector::Energy);
    // brute-force the model on the same grid
    let best = (100..=300).step_by(25).min_by(|a, b| energy_per_step(*a as f64).partial_cmp(&energy_per_step(*b as f64)).unwrap()).unwrap();
    assert_eq!(w_energy, best);
    assert!(matches!(o.state(), State::Done { .. }));
    // not at either end of the range: an interior energy optimum, the paper's central observation (section 2.2)
    assert!(w_energy > 100 && w_energy < 300, "{w_energy}");
    let (w_cost, _, _) = jit(Selector::ZeusCost { eta: 0.5, world_size: 1 });
    assert!(w_cost <= 300 && w_cost >= w_energy);
}

fn energy_per_step(limit: f64) -> f64 {
    let hw = HwModel { limit_w: limit, window: None, t: 0.0, e: 0.0 };
    hw.step_time() * hw.power()
}

#[test]
fn the_energy_optimal_limit_saves_energy_against_the_maximum_limit() {
    // Section 2.2's shape on the real A40 profile: the default (maximum 300 W) is not the energy optimum.
    let p = parse_zeus_profile_csv(A40).unwrap();
    let max = p.iter().find(|m| m.power_limit_w == 300).unwrap();
    let opt = p.iter().find(|m| m.power_limit_w == Selector::Energy.select(&p).unwrap()).unwrap();
    assert!(opt.energy_j < max.energy_j);
    let saving = 1.0 - opt.energy_j / max.energy_j;
    // computed from the published profile, not quoted from the paper: 1 - 1535.358 / 2053.679
    assert!((saving - (1.0 - 1535.358 / 2053.679)).abs() < 1e-3, "{saving}");
}

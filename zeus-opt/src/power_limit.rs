//! Just-in-time power-limit optimisation (paper section 4.2) and the selectors that pick the optimum.
//!
//! Rust port, modified, of `zeus/optimizer/power_limit.py` (Apache-2.0, ml-energy/zeus): the selectors `Energy`, `Time`,
//! `ZeusCost`, `MaxSlowdownConstraint`, and the `GlobalPowerLimitOptimizer` state machine
//! `Ready -> Warmup -> Profiling -> Done`. Paper: "[the JIT profiler] profiles AvgPower(b, p) and Throughput(b, p) for all
//! possible power limits p during the first epoch of the job by partitioning the epoch into slices at iteration
//! boundaries and dynamically changing the GPU power limit for each slice ... The rest of the epochs are executed with
//! the optimal power limit" (section 4.2), solving Equation 7.
//!
//! Changes: sans-IO. The state machine talks to the GPU and the energy meter through [`ProfilerIo`] (set limit, begin
//! window, end window), so it is tested with a replay of measured profiles and runs unchanged on `energy-meter`. Energy
//! is already summed over GPUs and time is already the max over ranks when it reaches [`ProfilerIo::end_window`]
//! (the Python all-reduce). `warmup_steps` must be at least 1: the Python pydantic model (`PositiveInt`) rejects 0 at the
//! first transition even though its constructor check allows it, which looks like a latent upstream bug.
//!
//! Defaults from the repo: `wait_steps = 1`, `warmup_steps = 10`, `profile_steps = 40`, `pl_step = 25` W, selector
//! `ZeusCost(eta = 0.5, world_size = number of monitored GPUs)`. The paper reports that "five seconds of profiling for
//! each power limit is enough to yield stable results" (section 5) and that profiling costs 0.01% energy and 0.03% time
//! on DeepSpeech2 (section 6.5).

use crate::cost::{check_eta, zeus_cost, Res, DEFAULT_ETA};

pub const DEFAULT_WAIT_STEPS: u32 = 1;
pub const DEFAULT_WARMUP_STEPS: u32 = 10;
pub const DEFAULT_PROFILE_STEPS: u32 = 40;
pub const DEFAULT_PL_STEP_W: u32 = 25;

/// Energy (J, summed over GPUs) and time (s, max over ranks) of one profiling window at one power limit (W).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerLimitMeasurement {
    pub power_limit_w: u32,
    pub energy_j: f64,
    pub time_s: f64,
}

impl PowerLimitMeasurement {
    /// Python `PositiveInt` / `PositiveFloat`: all three must be strictly positive. A zero-energy window (shorter than
    /// the counter update period) is rejected here instead of silently winning the argmin.
    pub fn new(power_limit_w: u32, energy_j: f64, time_s: f64) -> Res<PowerLimitMeasurement> {
        if power_limit_w == 0 || !(energy_j.is_finite() && energy_j > 0.0) || !(time_s.is_finite() && time_s > 0.0) {
            return Err(format!("measurement at {power_limit_w} W needs positive finite energy ({energy_j}) and time ({time_s})"));
        }
        Ok(PowerLimitMeasurement { power_limit_w, energy_j, time_s })
    }
}

/// How the optimum power limit is chosen among measurements. Ties go to the earliest measurement, like Python `min`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Selector {
    /// Minimise energy.
    Energy,
    /// Minimise time. Zeus keeps the noisy argmin on purpose: nearly-equal times at high limits are fine, the lower
    /// limit then wins on power.
    Time,
    /// Minimise `eta * E + (1 - eta) * MaxPower * T` with `MaxPower = max limit seen * world_size` (Equation 2).
    ZeusCost { eta: f64, world_size: u32 },
    /// Lowest limit whose time is at most `factor` times the time at the maximum limit (`factor >= 1`).
    MaxSlowdown { factor: f64 },
}

impl Default for Selector {
    fn default() -> Self {
        Selector::ZeusCost { eta: DEFAULT_ETA, world_size: 1 }
    }
}

impl Selector {
    pub fn validate(&self) -> Res<()> {
        match *self {
            Selector::ZeusCost { eta, world_size } => {
                check_eta(eta)?;
                if world_size < 1 {
                    return Err("world_size must be greater than or equal to 1".into());
                }
                Ok(())
            }
            Selector::MaxSlowdown { factor } if !(factor.is_finite() && factor >= 1.0) => {
                Err(format!("max_slowdown_factor must be greater than or equal to 1.0. Got {factor}."))
            }
            _ => Ok(()),
        }
    }

    /// The optimal power limit in watts.
    pub fn select(&self, m: &[PowerLimitMeasurement]) -> Res<u32> {
        self.validate()?;
        if m.is_empty() {
            return Err("no measurements to select from".into());
        }
        let argmin = |key: &dyn Fn(&PowerLimitMeasurement) -> f64| {
            let mut best = &m[0];
            for x in &m[1..] {
                if key(x) < key(best) {
                    best = x;
                }
            }
            best.power_limit_w
        };
        Ok(match *self {
            Selector::Energy => argmin(&|x| x.energy_j),
            Selector::Time => argmin(&|x| x.time_s),
            Selector::ZeusCost { eta, world_size } => {
                let max_power = m.iter().map(|x| x.power_limit_w).max().unwrap() as f64 * world_size as f64;
                argmin(&|x| zeus_cost(x.energy_j, x.time_s, eta, max_power))
            }
            Selector::MaxSlowdown { factor } => {
                let max_pl = m.iter().map(|x| x.power_limit_w).max().unwrap();
                let shortest = m.iter().find(|x| x.power_limit_w == max_pl).unwrap().time_s;
                m.iter().filter(|x| x.time_s <= factor * shortest).map(|x| x.power_limit_w).min().unwrap()
            }
        })
    }
}

/// The limits to profile, from the maximum down to the minimum in steps of `pl_step_w`, in milliwatts
/// (`range(max, min - 1, -step)` in Python).
pub fn power_limit_sweep_mw(min_mw: u32, max_mw: u32, pl_step_w: u32) -> Res<Vec<u32>> {
    if pl_step_w == 0 {
        return Err("pl_step must be positive".into());
    }
    if min_mw == 0 || min_mw > max_mw {
        return Err(format!("invalid power limit constraints ({min_mw}, {max_mw}) mW"));
    }
    let step = pl_step_w * 1000;
    let mut v = Vec::new();
    let mut p = max_mw as i64;
    while p >= min_mw as i64 {
        v.push(p as u32);
        p -= step as i64;
    }
    Ok(v)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub wait_steps: u32,
    pub warmup_steps: u32,
    pub profile_steps: u32,
    pub pl_step_w: u32,
    pub selector: Selector,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            wait_steps: DEFAULT_WAIT_STEPS,
            warmup_steps: DEFAULT_WARMUP_STEPS,
            profile_steps: DEFAULT_PROFILE_STEPS,
            pl_step_w: DEFAULT_PL_STEP_W,
            selector: Selector::default(),
        }
    }
}

/// The side effects the optimiser needs: the GPU power limit and the energy meter.
pub trait ProfilerIo {
    fn set_power_limit_mw(&mut self, mw: u32) -> Res<()>;
    fn begin_window(&mut self, key: &str) -> Res<()>;
    /// Returns `(energy_j summed over GPUs, time_s max over ranks)`; `cancel` returns `None` and discards the window.
    fn end_window(&mut self, key: &str, cancel: bool) -> Res<Option<(f64, f64)>>;
}

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// Ready to start measuring `next_power_limit_mw`; `steps` step-begins to go.
    Ready {
        next_power_limit_mw: u32,
        steps: u32,
    },
    Warmup {
        current_power_limit_mw: u32,
        steps: u32,
    },
    Profiling {
        current_power_limit_mw: u32,
        steps: u32,
    },
    Done {
        optimal_power_limit_mw: u32,
    },
}

fn window_key(mw: u32) -> String {
    format!("__GlobalPowerLimitOptimizer_{}", mw / 1000)
}

pub struct PowerLimitOptimizer {
    cfg: Config,
    power_limits_mw: Vec<u32>,
    pub measurements: Vec<PowerLimitMeasurement>,
    state: State,
    current_mw: u32,
}

impl PowerLimitOptimizer {
    /// Start JIT profiling at the GPU's maximum limit. `constraints_mw` is `(min, max)` from the device.
    pub fn new(io: &mut dyn ProfilerIo, constraints_mw: (u32, u32), cfg: Config) -> Res<PowerLimitOptimizer> {
        cfg.selector.validate()?;
        if cfg.warmup_steps == 0 || cfg.profile_steps == 0 {
            return Err("warmup_steps and profile_steps must be positive (see module docs on warmup_steps = 0)".into());
        }
        let limits = power_limit_sweep_mw(constraints_mw.0, constraints_mw.1, cfg.pl_step_w)?;
        let mut o = PowerLimitOptimizer {
            state: State::Ready { next_power_limit_mw: limits[0], steps: cfg.wait_steps + 1 },
            cfg,
            power_limits_mw: limits,
            measurements: vec![],
            current_mw: 0,
        };
        let max = o.max_mw();
        o.set_limit(io, max)?;
        Ok(o)
    }

    /// Skip profiling: a previous profile is given, so go straight to `Done` (Python `profile_path` exists branch).
    pub fn from_profile(
        io: &mut dyn ProfilerIo,
        constraints_mw: (u32, u32),
        cfg: Config,
        profile: Vec<PowerLimitMeasurement>,
    ) -> Res<PowerLimitOptimizer> {
        cfg.selector.validate()?;
        let limits = power_limit_sweep_mw(constraints_mw.0, constraints_mw.1, cfg.pl_step_w)?;
        let opt = cfg.selector.select(&profile)? * 1000;
        let mut o = PowerLimitOptimizer {
            state: State::Done { optimal_power_limit_mw: opt },
            cfg,
            power_limits_mw: limits,
            measurements: profile,
            current_mw: 0,
        };
        o.set_limit(io, opt)?;
        Ok(o)
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn power_limits_mw(&self) -> &[u32] {
        &self.power_limits_mw
    }

    /// The chosen limit in watts once `Done`.
    pub fn optimal_w(&self) -> Option<u32> {
        match self.state {
            State::Done { optimal_power_limit_mw } => Some(optimal_power_limit_mw / 1000),
            _ => None,
        }
    }

    fn max_mw(&self) -> u32 {
        *self.power_limits_mw.iter().max().unwrap()
    }

    fn set_limit(&mut self, io: &mut dyn ProfilerIo, mw: u32) -> Res<()> {
        if self.current_mw == mw {
            return Ok(());
        }
        io.set_power_limit_mw(mw)?;
        self.current_mw = mw;
        Ok(())
    }

    /// Restore the maximum limit (Python registers this with `atexit`). Call when training ends.
    pub fn finish(&mut self, io: &mut dyn ProfilerIo) -> Res<()> {
        let max = self.max_mw();
        self.set_limit(io, max)
    }

    pub fn on_epoch_end(&mut self, io: &mut dyn ProfilerIo) -> Res<()> {
        match self.state.clone() {
            State::Warmup { current_power_limit_mw: c, .. } | State::Profiling { current_power_limit_mw: c, .. } => {
                if matches!(self.state, State::Profiling { .. }) {
                    io.end_window(&window_key(c), true)?;
                }
                // Interrupted: retry this limit from the next epoch, at the maximum limit meanwhile.
                self.state = State::Ready { next_power_limit_mw: c, steps: 1 };
                let max = self.max_mw();
                self.set_limit(io, max)
            }
            State::Ready { .. } | State::Done { .. } => Ok(()),
        }
    }

    pub fn on_step_begin(&mut self, io: &mut dyn ProfilerIo) -> Res<()> {
        match self.state.clone() {
            State::Ready { next_power_limit_mw, steps } => {
                if steps == 1 {
                    self.set_limit(io, next_power_limit_mw)?;
                    self.state = State::Warmup { current_power_limit_mw: next_power_limit_mw, steps: self.cfg.warmup_steps };
                } else {
                    self.state = State::Ready { next_power_limit_mw, steps: steps - 1 };
                }
            }
            State::Warmup { current_power_limit_mw, steps } => {
                if steps == 1 {
                    self.state = State::Profiling { current_power_limit_mw, steps: self.cfg.profile_steps };
                    io.begin_window(&window_key(current_power_limit_mw))?;
                } else {
                    self.state = State::Warmup { current_power_limit_mw, steps: steps - 1 };
                }
            }
            State::Profiling { current_power_limit_mw, steps } => {
                if steps > 1 {
                    self.state = State::Profiling { current_power_limit_mw, steps: steps - 1 };
                    return Ok(());
                }
                let (energy, time) = io
                    .end_window(&window_key(current_power_limit_mw), false)?
                    .ok_or("end_window returned no measurement for a non-cancelled window")?;
                self.measurements.push(PowerLimitMeasurement::new(current_power_limit_mw / 1000, energy, time)?);
                let idx = self.power_limits_mw.iter().position(|&p| p == current_power_limit_mw).ok_or("current limit not in the sweep")?;
                if idx == self.power_limits_mw.len() - 1 {
                    let opt = self.cfg.selector.select(&self.measurements)? * 1000;
                    self.state = State::Done { optimal_power_limit_mw: opt };
                    self.set_limit(io, opt)?;
                } else {
                    let next = self.power_limits_mw[idx + 1];
                    self.set_limit(io, next)?;
                    self.state = State::Warmup { current_power_limit_mw: next, steps: self.cfg.warmup_steps };
                }
            }
            State::Done { .. } => {}
        }
        Ok(())
    }
}

/// Parse a Zeus JIT-profiling log (`tests/profile_data/*.csv` in the Zeus repo): header
/// `start_time,window_name,elapsed_time,gpu0_energy[,gpu1_energy...]`, window names ending in `_<watts>`. Energy is
/// summed over the GPU columns, as `ReplayLog` does.
pub fn parse_zeus_profile_csv(text: &str) -> Res<Vec<PowerLimitMeasurement>> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().ok_or("empty profile")?.split(',').map(str::trim).collect();
    let col = |n: &str| header.iter().position(|h| *h == n).ok_or_else(|| format!("profile has no '{n}' column"));
    let (wi, ti) = (col("window_name")?, col("elapsed_time")?);
    let gpu_cols: Vec<usize> =
        header.iter().enumerate().filter(|(_, h)| h.starts_with("gpu") && h.ends_with("_energy")).map(|(i, _)| i).collect();
    if gpu_cols.is_empty() {
        return Err("profile has no gpu*_energy columns".into());
    }
    let mut out = Vec::new();
    for (n, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let get = |i: usize| f.get(i).copied().ok_or_else(|| format!("row {}: missing column {i}", n + 1));
        let pl: u32 =
            get(wi)?.rsplit('_').next().unwrap().parse().map_err(|_| format!("row {}: window name has no power limit suffix", n + 1))?;
        let time: f64 = get(ti)?.parse().map_err(|_| format!("row {}: bad elapsed_time", n + 1))?;
        let mut energy = 0.0;
        for &c in &gpu_cols {
            energy += get(c)?.parse::<f64>().map_err(|_| format!("row {}: bad energy", n + 1))?;
        }
        out.push(PowerLimitMeasurement::new(pl, energy, time)?);
    }
    Ok(out)
}

/// Our own plain text form of a profile: `power_limit_w,energy_j,time_s` per line (round-trips exactly).
pub fn profile_to_text(m: &[PowerLimitMeasurement]) -> String {
    m.iter().map(|x| format!("{},{},{}\n", x.power_limit_w, x.energy_j, x.time_s)).collect()
}

pub fn profile_from_text(text: &str) -> Res<Vec<PowerLimitMeasurement>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            if f.len() != 3 {
                return Err(format!("bad profile line '{l}'"));
            }
            PowerLimitMeasurement::new(
                f[0].trim().parse().map_err(|_| format!("bad power limit in '{l}'"))?,
                f[1].trim().parse().map_err(|_| format!("bad energy in '{l}'"))?,
                f[2].trim().parse().map_err(|_| format!("bad time in '{l}'"))?,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Provenance: Zeus repo tests/profile_data (Apache-2.0), JIT profiles measured by the Zeus authors.
    const A40_RESNET18: &str = include_str!("../tests/data/A40+resnet18+gpu0.csv");
    const V100_RESNET18_2GPU: &str = include_str!("../tests/data/V100+resnet18+gpu0,1.csv");

    fn m(p: u32, e: f64, t: f64) -> PowerLimitMeasurement {
        PowerLimitMeasurement::new(p, e, t).unwrap()
    }

    #[test]
    fn parses_zeus_profiles_and_sums_gpu_energy() {
        let a = parse_zeus_profile_csv(A40_RESNET18).unwrap();
        assert_eq!(a.len(), 9);
        assert_eq!((a[0].power_limit_w, a[8].power_limit_w), (300, 100));
        assert!((a[0].energy_j - 2053.679000005126).abs() < 1e-9);
        let v = parse_zeus_profile_csv(V100_RESNET18_2GPU).unwrap();
        assert_eq!(v.len(), 7);
        assert!((v[0].energy_j - (1361.4429999999993 + 1402.245)).abs() < 1e-9);
        assert!(parse_zeus_profile_csv("a,b\n1,2\n").is_err());
    }

    // Expected optima below were computed by an independent re-computation (a short script written for this crate,
    // not the Zeus code) of the formulas in Zeus's tests/optimizer/test_power_limit_optimizer.py::ReplayLog
    // (argmin energy, argmin time, argmin zeus_cost with max_power = max limit * n GPUs, lowest limit with time <=
    // factor * time at max limit) over these two published profiles.
    #[test]
    fn a40_resnet18_single_gpu_optima() {
        let p = parse_zeus_profile_csv(A40_RESNET18).unwrap();
        assert_eq!(Selector::Energy.select(&p).unwrap(), 175);
        assert_eq!(Selector::Time.select(&p).unwrap(), 175);
        for eta in [0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(Selector::ZeusCost { eta, world_size: 1 }.select(&p).unwrap(), 175, "eta {eta}");
        }
        for (f, want) in [(1.0, 175), (1.05, 175), (1.1, 175), (1.5, 150), (2.0, 125)] {
            assert_eq!(Selector::MaxSlowdown { factor: f }.select(&p).unwrap(), want, "factor {f}");
        }
    }

    #[test]
    fn v100_resnet18_two_gpu_optima_exercise_world_size() {
        let p = parse_zeus_profile_csv(V100_RESNET18_2GPU).unwrap();
        assert_eq!(Selector::Energy.select(&p).unwrap(), 100);
        assert_eq!(Selector::Time.select(&p).unwrap(), 250);
        assert_eq!(Selector::ZeusCost { eta: 0.0, world_size: 2 }.select(&p).unwrap(), 250);
        for eta in [0.25, 0.5, 0.75, 1.0] {
            assert_eq!(Selector::ZeusCost { eta, world_size: 2 }.select(&p).unwrap(), 100, "eta {eta}");
        }
        assert_eq!(Selector::MaxSlowdown { factor: 1.0 }.select(&p).unwrap(), 250);
        assert_eq!(Selector::MaxSlowdown { factor: 1.05 }.select(&p).unwrap(), 100);
        // world_size changes MaxPower: with world_size 1 the time term is half as heavy, so eta = 0.25 flips the answer.
        let one = Selector::ZeusCost { eta: 0.25, world_size: 1 }.select(&p).unwrap();
        assert_eq!(one, 100);
    }

    #[test]
    fn selector_validation_and_ties() {
        assert!(Selector::ZeusCost { eta: 1.5, world_size: 1 }.select(&[m(100, 1.0, 1.0)]).is_err());
        assert!(Selector::ZeusCost { eta: 0.5, world_size: 0 }.validate().is_err());
        assert!(Selector::MaxSlowdown { factor: 0.9 }.validate().is_err());
        assert!(Selector::Energy.select(&[]).is_err());
        // ties: first measurement wins
        assert_eq!(Selector::Energy.select(&[m(200, 5.0, 1.0), m(100, 5.0, 2.0)]).unwrap(), 200);
        assert!(PowerLimitMeasurement::new(100, 0.0, 1.0).is_err());
        assert!(PowerLimitMeasurement::new(0, 1.0, 1.0).is_err());
    }

    #[test]
    fn sweep_descends_from_max_in_steps_and_includes_min_only_if_reached() {
        assert_eq!(power_limit_sweep_mw(100_000, 300_000, 25).unwrap(), (0..9).map(|i| 300_000 - i * 25_000).collect::<Vec<_>>());
        // 250 W max, 100 W min, 25 W step: 250,225,...,100 (7 limits, the V100 profile above)
        assert_eq!(power_limit_sweep_mw(100_000, 250_000, 25).unwrap().len(), 7);
        // min not on the grid: stops above it
        assert_eq!(power_limit_sweep_mw(110_000, 250_000, 50).unwrap(), vec![250_000, 200_000, 150_000]);
        assert!(power_limit_sweep_mw(100_000, 250_000, 0).is_err());
        assert!(power_limit_sweep_mw(300_000, 250_000, 25).is_err());
    }

    /// Replays a recorded profile: each begin/end window reports the measurement of the limit currently set.
    struct Replay {
        profile: Vec<PowerLimitMeasurement>,
        limit_mw: u32,
        calls: Vec<String>,
    }

    impl ProfilerIo for Replay {
        fn set_power_limit_mw(&mut self, mw: u32) -> Res<()> {
            self.limit_mw = mw;
            self.calls.push(format!("set {}", mw / 1000));
            Ok(())
        }
        fn begin_window(&mut self, key: &str) -> Res<()> {
            self.calls.push(format!("begin {key}"));
            Ok(())
        }
        fn end_window(&mut self, key: &str, cancel: bool) -> Res<Option<(f64, f64)>> {
            self.calls.push(format!("end {key} cancel={cancel}"));
            if cancel {
                return Ok(None);
            }
            let m = self.profile.iter().find(|x| x.power_limit_w == self.limit_mw / 1000).ok_or("no data for limit")?;
            Ok(Some((m.energy_j, m.time_s)))
        }
    }

    fn train(o: &mut PowerLimitOptimizer, io: &mut Replay, epochs: u32, steps_per_epoch: u32, interrupt_each_epoch: bool) {
        for _ in 0..epochs {
            for _ in 0..steps_per_epoch {
                o.on_step_begin(io).unwrap();
            }
            if interrupt_each_epoch {
                o.on_epoch_end(io).unwrap();
            }
        }
    }

    #[test]
    fn state_machine_profiles_every_limit_then_holds_the_optimum() {
        let profile = parse_zeus_profile_csv(V100_RESNET18_2GPU).unwrap();
        let mut io = Replay { profile: profile.clone(), limit_mw: 0, calls: vec![] };
        let cfg = Config {
            wait_steps: 1,
            warmup_steps: 2,
            profile_steps: 3,
            pl_step_w: 25,
            selector: Selector::ZeusCost { eta: 0.5, world_size: 2 },
        };
        let mut o = PowerLimitOptimizer::new(&mut io, (100_000, 250_000), cfg).unwrap();
        assert_eq!(io.limit_mw, 250_000, "starts at the maximum limit");
        // wait_steps + 1 steps to leave Ready, then 7 limits x (2 warmup + 3 profile); one long epoch.
        for _ in 0..(2 + 7 * (2 + 3)) {
            o.on_step_begin(&mut io).unwrap();
        }
        assert_eq!(o.optimal_w(), Some(100));
        assert_eq!(o.measurements, profile, "descending 250..100, one measurement each");
        assert_eq!(io.limit_mw, 100_000);
        // further steps do nothing
        let n = io.calls.len();
        o.on_step_begin(&mut io).unwrap();
        o.on_epoch_end(&mut io).unwrap();
        assert_eq!(io.calls.len(), n);
        o.finish(&mut io).unwrap();
        assert_eq!(io.limit_mw, 250_000);
    }

    #[test]
    fn epoch_end_mid_profile_cancels_the_window_and_retries_the_same_limit() {
        let profile = parse_zeus_profile_csv(V100_RESNET18_2GPU).unwrap();
        let mut io = Replay { profile, limit_mw: 0, calls: vec![] };
        let cfg = Config { wait_steps: 0, warmup_steps: 1, profile_steps: 4, pl_step_w: 25, selector: Selector::Energy };
        let mut o = PowerLimitOptimizer::new(&mut io, (100_000, 250_000), cfg).unwrap();
        // step 1: Ready -> Warmup(250); step 2: Warmup -> Profiling + begin window; step 3: one profiling step done.
        for _ in 0..3 {
            o.on_step_begin(&mut io).unwrap();
        }
        assert!(matches!(o.state(), State::Profiling { current_power_limit_mw: 250_000, steps: 3 }));
        o.on_epoch_end(&mut io).unwrap();
        assert!(io.calls.iter().any(|c| c.ends_with("cancel=true")));
        assert_eq!(*o.state(), State::Ready { next_power_limit_mw: 250_000, steps: 1 });
        assert!(o.measurements.is_empty());
        assert_eq!(io.limit_mw, 250_000);
        // It then completes: 7 limits x (1 + 4) steps + 1 to leave Ready.
        for _ in 0..(1 + 7 * 5) {
            o.on_step_begin(&mut io).unwrap();
        }
        assert_eq!(o.optimal_w(), Some(100));
        assert_eq!(o.measurements.len(), 7);
    }

    #[test]
    fn interrupting_every_epoch_still_converges_when_epochs_are_long_enough() {
        // Python test_power_limit_optimizer runs num_interrupts in {0,1,2,"every time"}; the optimum is the same.
        let profile = parse_zeus_profile_csv(A40_RESNET18).unwrap();
        let mut io = Replay { profile, limit_mw: 0, calls: vec![] };
        let cfg = Config { wait_steps: 0, warmup_steps: 2, profile_steps: 3, pl_step_w: 25, selector: Selector::default() };
        let mut o = PowerLimitOptimizer::new(&mut io, (100_000, 300_000), cfg).unwrap();
        // epochs of 6 steps: each limit needs 1 (Ready) + 2 warmup + 3 profile = 6 steps for the first, then 5 each
        train(&mut o, &mut io, 12, 6, true);
        assert_eq!(o.optimal_w(), Some(175));
    }

    #[test]
    fn from_profile_skips_profiling() {
        let profile = parse_zeus_profile_csv(A40_RESNET18).unwrap();
        let mut io = Replay { profile: vec![], limit_mw: 0, calls: vec![] };
        let o = PowerLimitOptimizer::from_profile(&mut io, (100_000, 300_000), Config::default(), profile).unwrap();
        assert_eq!(o.optimal_w(), Some(175));
        assert_eq!(io.limit_mw, 175_000);
        assert_eq!(io.calls, ["set 175"]);
    }

    #[test]
    fn invalid_configs_and_zero_energy_windows_are_errors() {
        let mut io = Replay { profile: vec![], limit_mw: 0, calls: vec![] };
        let bad = |c: Config| {
            PowerLimitOptimizer::new(&mut Replay { profile: vec![], limit_mw: 0, calls: vec![] }, (100_000, 250_000), c).is_err()
        };
        assert!(bad(Config { warmup_steps: 0, ..Config::default() }));
        assert!(bad(Config { profile_steps: 0, ..Config::default() }));
        assert!(bad(Config { pl_step_w: 0, ..Config::default() }));
        // A window that measured zero energy cannot become a measurement.
        let mut zero =
            Replay { profile: vec![PowerLimitMeasurement { power_limit_w: 250, energy_j: 0.0, time_s: 1.0 }], limit_mw: 0, calls: vec![] };
        let cfg = Config { wait_steps: 0, warmup_steps: 1, profile_steps: 1, pl_step_w: 25, selector: Selector::Energy };
        let mut o = PowerLimitOptimizer::new(&mut zero, (100_000, 250_000), cfg).unwrap();
        o.on_step_begin(&mut zero).unwrap();
        o.on_step_begin(&mut zero).unwrap();
        assert!(o.on_step_begin(&mut zero).is_err());
        let _ = &mut io;
    }

    #[test]
    fn profile_text_round_trips_exactly() {
        let p = parse_zeus_profile_csv(V100_RESNET18_2GPU).unwrap();
        assert_eq!(profile_from_text(&profile_to_text(&p)).unwrap(), p);
        assert!(profile_from_text("1,2\n").is_err());
    }
}

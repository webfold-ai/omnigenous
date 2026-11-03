// SPDX-License-Identifier: Apache-2.0
//
// NEW WORK, not from Calculon (report row 23 and section 4.7). Calculon's accuracy rests on hand-set efficiency tables
// tuned for A100/Selene; this module fits them to measured steps instead.
//
//! Calibration of a `SystemSpec` against measured step times.
//!
//! - Level 0: one scalar `k = median(measured / predicted)`, closed form, needs one run. It multiplies the predicted step.
//!   With a single run the held-out error is unknowable, so the estimate stays `Uncalibrated` (the band remains an
//!   assumption); with two or more, leave-one-out error is reported.
//! - Level 1: multipliers on the matrix-engine efficiency, vector-engine efficiency, HBM bandwidth efficiency and each
//!   network tier that some observation actually uses, fitted by bounded coordinate descent on the sum of squared log
//!   ratios. It needs about three times as many observations as free parameters, and it is ACCEPTED ONLY IF its
//!   leave-one-out error beats Level 0's; otherwise Level 0 is returned and says why.
//!
//! Definitions: `mape` = mean |measured - predicted| / measured; `bias` = mean (measured / predicted - 1), positive when the
//! model runs low. Both are held-out (leave-one-out) numbers whenever there are at least two observations.

use crate::assemble::evaluate;
use crate::model::ModelSpec;
use crate::strategy::{Strategy, SyncPolicy};
use crate::system::SystemSpec;
use cost_estimate::wire::{arr, canonical, f, i, obj, parse_json, s, TermExt};
use cost_estimate::{sha256_hex, Fidelity};

#[derive(Clone, Debug)]
pub struct Observation {
    /// Content id of the measured record (`RunRecord.id`), kept for provenance.
    pub id: String,
    pub model: ModelSpec,
    pub strategy: Strategy,
    /// Median measured seconds per global batch, warm-up already dropped by the caller.
    pub measured_step_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Zero,
    One,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    pub level: Level,
    pub system_sha: String,
    /// Level 0: multiplies the predicted step time. Level 1: 1.0.
    pub scale: f64,
    pub matrix: f64,
    pub vector: f64,
    pub mem1: f64,
    /// One per network tier of the system (1.0 where unused).
    pub net: Vec<f64>,
    pub n: u32,
    pub mape: Option<f64>,
    pub bias: Option<f64>,
    pub record_ids: Vec<String>,
    pub note: String,
    pub id: String,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    /// Observations required per free Level-1 parameter.
    pub obs_per_param: usize,
    pub sweeps: usize,
    pub iters: usize,
    pub lo: f64,
    pub hi: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { obs_per_param: 3, sweeps: 4, iters: 22, lo: 0.2, hi: 3.0 }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

impl Calibration {
    pub fn identity(sys: &SystemSpec) -> Calibration {
        let mut c = Calibration {
            level: Level::Zero,
            system_sha: sys.source_sha.clone(),
            scale: 1.0,
            matrix: 1.0,
            vector: 1.0,
            mem1: 1.0,
            net: vec![1.0; sys.num_networks()],
            n: 0,
            mape: None,
            bias: None,
            record_ids: vec![],
            note: "identity".into(),
            id: String::new(),
        };
        c.id = c.compute_id();
        c
    }

    /// The system with this calibration's efficiency multipliers applied.
    pub fn apply(&self, sys: &SystemSpec) -> SystemSpec {
        sys.with_multipliers(self.matrix, self.vector, self.mem1, &self.net)
    }

    /// Calibrated prediction of one observation's step time on `sys`.
    pub fn predict(&self, sys: &SystemSpec, m: &ModelSpec, st: &Strategy) -> Result<f64, String> {
        Ok(evaluate(m, &self.apply(sys), st).map_err(|e| e.to_string())?.total_time * self.scale)
    }

    /// Fidelity for the `Estimate`: calibrated only when a held-out error exists.
    pub fn fidelity(&self) -> Fidelity {
        match (self.mape, self.bias) {
            (Some(mape), Some(bias)) => Fidelity::Calibrated { n: self.n, mape, bias },
            _ => Fidelity::Uncalibrated,
        }
    }

    fn to_term(&self, with_id: bool) -> cost_estimate::wire::T {
        let opt = |x: Option<f64>| x.map_or(cost_estimate::wire::T::Nb, f);
        let mut t = obj()
            .with("level", i(if self.level == Level::Zero { 0 } else { 1 }))
            .with("system_sha", s(&self.system_sha))
            .with("scale", f(self.scale))
            .with("matrix", f(self.matrix))
            .with("vector", f(self.vector))
            .with("mem1", f(self.mem1))
            .with("net", arr(self.net.iter().map(|x| f(*x)).collect()))
            .with("n", i(i64::from(self.n)))
            .with("mape", opt(self.mape))
            .with("bias", opt(self.bias))
            .with("record_ids", arr(self.record_ids.iter().map(s).collect()))
            .with("note", s(&self.note));
        if with_id {
            t = t.with("id", s(&self.id));
        }
        t
    }

    fn compute_id(&self) -> String {
        sha256_hex(canonical(&self.to_term(false)).as_bytes())[..16].to_string()
    }

    /// `calibration/<system>.<sha>.json` content.
    pub fn to_json(&self) -> String {
        canonical(&self.to_term(true))
    }

    pub fn from_json(text: &str) -> Result<Calibration, String> {
        let t = parse_json(text)?;
        let num = |k: &str| t.get(k).and_then(|v| v.as_f64()).ok_or(format!("calibration: bad '{k}'"));
        let opt = |k: &str| match t.get(k) {
            Some(cost_estimate::wire::T::Nb) | None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or(format!("calibration: bad '{k}'")),
        };
        let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("calibration: bad '{k}'"));
        let c = Calibration {
            level: match num("level")? as i64 {
                0 => Level::Zero,
                1 => Level::One,
                o => return Err(format!("calibration: level {o}")),
            },
            system_sha: st("system_sha")?,
            scale: num("scale")?,
            matrix: num("matrix")?,
            vector: num("vector")?,
            mem1: num("mem1")?,
            net: t
                .get("net")
                .and_then(|v| v.as_arr())
                .ok_or("calibration: bad 'net'")?
                .iter()
                .map(|v| v.as_f64().ok_or("calibration: bad net entry"))
                .collect::<Result<_, _>>()?,
            n: num("n")? as u32,
            mape: opt("mape")?,
            bias: opt("bias")?,
            record_ids: t
                .get("record_ids")
                .and_then(|v| v.as_arr())
                .ok_or("calibration: bad 'record_ids'")?
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or("calibration: bad record id"))
                .collect::<Result<_, _>>()?,
            note: st("note")?,
            id: st("id")?,
        };
        if c.id != c.compute_id() {
            return Err("calibration: id does not match content".into());
        }
        Ok(c)
    }
}

fn predict_raw(sys: &SystemSpec, o: &Observation) -> Result<f64, String> {
    Ok(evaluate(&o.model, sys, &o.strategy).map_err(|e| e.to_string())?.total_time)
}

fn check_obs(obs: &[Observation]) -> Result<(), String> {
    if obs.is_empty() {
        return Err("calibrate: no observations".into());
    }
    for o in obs {
        if !(o.measured_step_s.is_finite() && o.measured_step_s > 0.0) {
            return Err(format!("calibrate: observation {} has a non-positive measured step", o.id));
        }
    }
    Ok(())
}

fn errors(pred: &[f64], obs: &[Observation]) -> (f64, f64) {
    let n = obs.len() as f64;
    let mape = pred.iter().zip(obs).map(|(p, o)| (o.measured_step_s - p).abs() / o.measured_step_s).sum::<f64>() / n;
    let bias = pred.iter().zip(obs).map(|(p, o)| o.measured_step_s / p - 1.0).sum::<f64>() / n;
    (mape, bias)
}

fn scale0(sys: &SystemSpec, obs: &[Observation]) -> Result<f64, String> {
    let mut r: Vec<f64> = obs.iter().map(|o| predict_raw(sys, o).map(|p| o.measured_step_s / p)).collect::<Result<_, _>>()?;
    Ok(median(&mut r))
}

/// Level 0.
pub fn fit_level0(sys: &SystemSpec, obs: &[Observation]) -> Result<Calibration, String> {
    check_obs(obs)?;
    let k = scale0(sys, obs)?;
    let mut c = Calibration::identity(sys);
    c.scale = k;
    c.n = obs.len() as u32;
    c.record_ids = obs.iter().map(|o| o.id.clone()).collect();
    if obs.len() >= 2 {
        let (mut pred, mut sel) = (Vec::new(), Vec::new());
        for idx in 0..obs.len() {
            let rest: Vec<Observation> = obs.iter().enumerate().filter(|(j, _)| *j != idx).map(|(_, o)| o.clone()).collect();
            let kk = scale0(sys, &rest)?;
            pred.push(predict_raw(sys, &obs[idx])? * kk);
            sel.push(obs[idx].clone());
        }
        let (mape, bias) = errors(&pred, &sel);
        c.mape = Some(mape);
        c.bias = Some(bias);
        c.note = format!("level 0 scalar from {} runs; mape and bias are leave-one-out", obs.len());
    } else {
        c.note = "level 0 scalar from 1 run: no held-out error exists, so the estimate stays uncalibrated".into();
    }
    c.id = c.compute_id();
    Ok(c)
}

fn uses_tier(o: &Observation, j: usize) -> bool {
    let s = &o.strategy;
    (s.tp > 1 && s.tp_net == j) || (s.pp > 1 && s.pp_net == j) || (s.dp > 1 && s.sync == SyncPolicy::Sync && s.dp_net == j)
}

struct Theta {
    names: Vec<String>,
    tier: Vec<Option<usize>>, // None for matrix/vector/mem1
    v: Vec<f64>,
}

fn theta0(sys: &SystemSpec, obs: &[Observation]) -> Theta {
    let mut names = vec!["matrix".to_string(), "vector".to_string(), "mem1".to_string()];
    let mut tier = vec![None, None, None];
    for j in 0..sys.num_networks() {
        if !sys.nets[j].wan && obs.iter().any(|o| uses_tier(o, j)) {
            names.push(format!("net{j}"));
            tier.push(Some(j));
        }
    }
    let v = vec![1.0; names.len()];
    Theta { names, tier, v }
}

fn system_for(sys: &SystemSpec, t: &Theta) -> SystemSpec {
    let mut net = vec![1.0; sys.num_networks()];
    for (k, tj) in t.tier.iter().enumerate() {
        if let Some(j) = tj {
            net[*j] = t.v[k];
        }
    }
    sys.with_multipliers(t.v[0], t.v[1], t.v[2], &net)
}

fn loss(sys: &SystemSpec, t: &Theta, obs: &[Observation]) -> f64 {
    let s = system_for(sys, t);
    let mut acc = 0.0;
    for o in obs {
        match predict_raw(&s, o) {
            Ok(p) => acc += (o.measured_step_s.ln() - p.ln()).powi(2),
            Err(_) => return f64::INFINITY,
        }
    }
    acc
}

fn descend(sys: &SystemSpec, t: &mut Theta, obs: &[Observation], opt: &FitOptions) {
    for _ in 0..opt.sweeps {
        for k in 0..t.v.len() {
            let (mut a, mut b) = (opt.lo.ln(), opt.hi.ln());
            let g = 0.381_966_011_250_105_1; // 1 - 1/phi
            let at = |t: &mut Theta, x: f64| {
                let old = t.v[k];
                t.v[k] = x.exp();
                let l = loss(sys, t, obs);
                t.v[k] = old;
                l
            };
            let (mut c, mut d) = (a + g * (b - a), b - g * (b - a));
            let (mut fc, mut fd) = (at(t, c), at(t, d));
            for _ in 0..opt.iters {
                if fc < fd {
                    b = d;
                    d = c;
                    fd = fc;
                    c = a + g * (b - a);
                    fc = at(t, c);
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    d = b - g * (b - a);
                    fd = at(t, d);
                }
            }
            let best = ((a + b) / 2.0).exp();
            let old = t.v[k];
            t.v[k] = best;
            if loss(sys, t, obs) > loss_with(sys, t, k, old, obs) {
                t.v[k] = old;
            }
        }
    }
}

fn loss_with(sys: &SystemSpec, t: &mut Theta, k: usize, val: f64, obs: &[Observation]) -> f64 {
    let keep = t.v[k];
    t.v[k] = val;
    let l = loss(sys, t, obs);
    t.v[k] = keep;
    l
}

fn fit_theta(sys: &SystemSpec, obs: &[Observation], opt: &FitOptions) -> Theta {
    let mut t = theta0(sys, obs);
    descend(sys, &mut t, obs, opt);
    t
}

/// Level 1 with leave-one-out validation against Level 0. Returns Level 0 (with the reason in `note`) when Level 1 is
/// under-determined or does not beat it on held-out runs.
pub fn fit_level1(sys: &SystemSpec, obs: &[Observation], opt: &FitOptions) -> Result<Calibration, String> {
    check_obs(obs)?;
    let l0 = fit_level0(sys, obs)?;
    let t = theta0(sys, obs);
    let need = opt.obs_per_param * t.names.len();
    if obs.len() < need {
        let mut c = l0;
        c.note = format!(
            "{}; level 1 not attempted: {} runs for {} free parameters ({}), need {need}",
            c.note,
            obs.len(),
            t.names.len(),
            t.names.join(",")
        );
        c.id = c.compute_id();
        return Ok(c);
    }
    let l0_loo = l0.mape.unwrap_or(f64::INFINITY);
    let (mut pred, mut sel) = (Vec::new(), Vec::new());
    for idx in 0..obs.len() {
        let rest: Vec<Observation> = obs.iter().enumerate().filter(|(j, _)| *j != idx).map(|(_, o)| o.clone()).collect();
        let tt = fit_theta(sys, &rest, opt);
        pred.push(predict_raw(&system_for(sys, &tt), &obs[idx])?);
        sel.push(obs[idx].clone());
    }
    let (mape1, bias1) = errors(&pred, &sel);
    if mape1 >= l0_loo || mape1.is_nan() {
        let mut c = l0;
        c.note =
            format!("{}; level 1 rejected: held-out mape {:.1}% does not beat level 0's {:.1}%", c.note, mape1 * 100.0, l0_loo * 100.0);
        c.id = c.compute_id();
        return Ok(c);
    }
    let tt = fit_theta(sys, obs, opt);
    let mut net = vec![1.0; sys.num_networks()];
    for (k, tj) in tt.tier.iter().enumerate() {
        if let Some(j) = tj {
            net[*j] = tt.v[k];
        }
    }
    let mut c = Calibration::identity(sys);
    c.level = Level::One;
    c.matrix = tt.v[0];
    c.vector = tt.v[1];
    c.mem1 = tt.v[2];
    c.net = net;
    c.n = obs.len() as u32;
    c.mape = Some(mape1);
    c.bias = Some(bias1);
    c.record_ids = obs.iter().map(|o| o.id.clone()).collect();
    c.note = format!("level 1 over {}; held-out mape {:.1}% beats level 0's {:.1}%", tt.names.join(","), mape1 * 100.0, l0_loo * 100.0);
    c.id = c.compute_id();
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{Overlap, Recompute, TpComm};
    use crate::system::Dtype;

    fn base() -> SystemSpec {
        SystemSpec::from_json(include_str!("../../upstream/systems/a100_80g.json"), "a100").unwrap()
    }
    fn model() -> ModelSpec {
        ModelSpec::from_calculon_json(include_str!("../../upstream/models/megatron-5B.json"), "5B").unwrap()
    }
    /// Distinct strategies on 8 GPUs that exercise compute, memory traffic and the NVLink tier differently.
    fn strategies() -> Vec<Strategy> {
        let mut v = Vec::new();
        for (tp, dp, mbs, rc) in [
            (1, 8, 1, Recompute::Full),
            (1, 8, 2, Recompute::Full),
            (2, 4, 2, Recompute::AttnOnly),
            (4, 2, 1, Recompute::None),
            (8, 1, 4, Recompute::Full),
            (2, 4, 1, Recompute::None),
            (4, 2, 2, Recompute::AttnOnly),
            (8, 1, 2, Recompute::None),
            (1, 8, 1, Recompute::AttnOnly),
            (2, 4, 4, Recompute::Full),
        ] {
            let mut s = Strategy::simple(dp, dp * 8, mbs, Dtype::Float16, rc);
            s.tp = tp;
            s.num_procs = tp * dp;
            s.tp_comm = TpComm::Ar;
            s.tp_overlap = Overlap::None;
            s.dp_net = 1;
            s.pp_net = 1;
            v.push(s);
        }
        v
    }
    fn synth(truth: &SystemSpec, noise: f64) -> Vec<Observation> {
        strategies()
            .into_iter()
            .enumerate()
            .map(|(i, st)| {
                let m = model();
                let t = evaluate(&m, truth, &st).unwrap_or_else(|e| panic!("{e} {}", st.summary())).total_time;
                // deterministic pseudo-noise, alternating sign
                let wiggle = 1.0 + noise * if i % 2 == 0 { 1.0 } else { -1.0 } * ((i % 3) as f64 + 1.0) / 3.0;
                Observation { id: format!("rec{i}"), model: m, strategy: st, measured_step_s: t * wiggle }
            })
            .collect()
    }

    #[test]
    fn level0_recovers_a_pure_scale_and_reports_loo_error() {
        let s = base();
        let obs: Vec<Observation> = synth(&s, 0.0)
            .into_iter()
            .map(|mut o| {
                o.measured_step_s *= 1.37;
                o
            })
            .collect();
        let c = fit_level0(&s, &obs).unwrap();
        assert!((c.scale - 1.37).abs() < 1e-9);
        assert!(c.mape.unwrap() < 1e-9 && c.bias.unwrap().abs() < 1e-9);
        assert!(matches!(c.fidelity(), Fidelity::Calibrated { n: 10, .. }));
        let one = fit_level0(&s, &obs[..1]).unwrap();
        assert_eq!(one.fidelity(), Fidelity::Uncalibrated, "one run has no held-out error");
        assert!((one.scale - 1.37).abs() < 1e-9);
    }

    #[test]
    fn level1_beats_level0_when_the_hardware_differs_in_kind_not_just_scale() {
        let s = base();
        // The "real" machine: matrix engine 25% less efficient, NVLink 40% slower, HBM unchanged.
        let truth = s.with_multipliers(0.75, 1.0, 1.0, &[0.6, 1.0]);
        let obs = synth(&truth, 0.0);
        let opt = FitOptions { obs_per_param: 2, ..FitOptions::default() };
        let c = fit_level1(&s, &obs, &opt).unwrap();
        assert_eq!(c.level, Level::One, "{}", c.note);
        let l0 = fit_level0(&s, &obs).unwrap();
        assert!(c.mape.unwrap() < l0.mape.unwrap(), "{} vs {}", c.mape.unwrap(), l0.mape.unwrap());
        assert!(c.mape.unwrap() < 0.02, "held-out mape {}", c.mape.unwrap());
        assert!(c.matrix < 0.95 && c.net[0] < 0.8, "matrix {} net0 {}", c.matrix, c.net[0]);
    }

    #[test]
    fn level1_refuses_when_underdetermined() {
        let s = base();
        let obs = synth(&s, 0.0);
        let c = fit_level1(&s, &obs[..4], &FitOptions::default()).unwrap();
        assert_eq!(c.level, Level::Zero);
        assert!(c.note.contains("not attempted"));
    }

    #[test]
    fn calibration_json_round_trips_and_detects_tampering() {
        let s = base();
        let c = fit_level0(&s, &synth(&s, 0.05)).unwrap();
        let back = Calibration::from_json(&c.to_json()).unwrap();
        assert_eq!(back, c);
        let tampered = c.to_json().replace("\"scale\":", "\"scale\":9");
        assert!(Calibration::from_json(&tampered).is_err());
        assert!(fit_level0(&s, &[]).is_err());
    }
}

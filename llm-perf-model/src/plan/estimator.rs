// SPDX-License-Identifier: Apache-2.0
//! `PerfEstimator`: the analytic model behind `cost_estimate::Estimator`. It returns time, memory, MFU and provenance and
//! never sees money; pricing is a separate stage that fills `cost`.

use super::calibrate::Calibration;
use super::search::{search, SearchSpace};
use crate::assemble::{evaluate, Stats};
use crate::model::ModelSpec;
use crate::strategy::{PerfError, Strategy};
use crate::system::SystemSpec;
use cost_estimate::{
    sha256_hex, Band, Estimate, Estimator, Feasibility, Fidelity, MemComponent, MemEstimate, MemTier, Method, Phase, PhaseTime, Query,
    Subject,
};

pub const ESTIMATOR_NAME: &str = "llm-perf-model@0.1.0";
/// The report's stated assumption for an uncalibrated analytic band: `hi = 2 * p50`. A placeholder until a measured bias replaces it.
pub const UNCALIBRATED_HI_FACTOR: f64 = 2.0;

#[derive(Clone, Debug)]
pub enum StrategyChoice {
    Fixed(Box<Strategy>),
    /// The best strategy for the system, found by `search` (hardware fixed, strategy varies).
    Search(Box<SearchSpace>),
}

#[derive(Clone, Debug)]
pub struct PerfEstimator {
    pub model: ModelSpec,
    pub system: SystemSpec,
    pub choice: StrategyChoice,
    pub calibration: Option<Calibration>,
}

/// The step band for a given analytic p50 and fidelity.
pub fn band_for(p50: f64, fid: &Fidelity) -> Result<Band, String> {
    match fid {
        Fidelity::Calibrated { mape, bias, .. } => Band::new((p50 * (1.0 - mape)).max(0.0), p50, p50 * (1.0 + mape + bias.max(0.0))),
        _ => Band::new(p50, p50, p50 * UNCALIBRATED_HI_FACTOR),
    }
}

fn gib_bytes(x: f64) -> u64 {
    x.max(0.0).round() as u64
}

impl PerfEstimator {
    fn resolve(&self, sys: &SystemSpec) -> Result<Result<(Strategy, Stats), String>, String> {
        match &self.choice {
            StrategyChoice::Fixed(st) => match evaluate(&self.model, sys, st) {
                Ok(s) => Ok(Ok(((**st).clone(), s))),
                Err(PerfError::Infeasible(why)) => Ok(Err(why)),
                Err(e) => Err(e.to_string()),
            },
            StrategyChoice::Search(space) => {
                let out = search(&self.model, sys, space, Some(1))?;
                match out.results.into_iter().next() {
                    Some(r) => Ok(Ok((r.item.strategy, r.item.stats))),
                    None => Ok(Err(format!("no feasible strategy among {} considered ({} bad)", out.counts.considered, out.counts.bad))),
                }
            }
        }
    }

    fn subject(&self, q: &Query, count: u64) -> Subject {
        q.subject.clone().unwrap_or(Subject {
            substrate: None,
            provider: String::new(),
            sku: String::new(),
            hardware: self.system.name.clone(),
            count: count as u32,
        })
    }
}

impl Estimator for PerfEstimator {
    fn name(&self) -> &str {
        ESTIMATOR_NAME
    }

    fn estimate(&self, q: &Query) -> Result<Estimate, String> {
        let sys = self.calibration.as_ref().map_or_else(|| self.system.clone(), |c| c.apply(&self.system));
        let scale = self.calibration.as_ref().map_or(1.0, |c| c.scale);
        let fid = self.calibration.as_ref().map_or(Fidelity::Uncalibrated, |c| c.fidelity());
        let resolved = self.resolve(&sys)?;
        let count = match &self.choice {
            StrategyChoice::Fixed(st) => st.num_procs,
            StrategyChoice::Search(sp) => sp.num_procs,
        };
        let mut e = Estimate::empty(self.subject(q, count), ESTIMATOR_NAME, Method::Analytic);
        e.provenance.fidelity = fid.clone();
        e.provenance.calibration_id = self.calibration.as_ref().map(|c| c.id.clone());
        let (st, stats) = match resolved {
            Ok(x) => x,
            Err(why) => {
                e.feasibility = Feasibility::Infeasible(why);
                e.provenance.assumptions.push("no feasible strategy: no step time is claimed".into());
                return Ok(e);
            }
        };
        e.feasibility = Feasibility::Feasible;
        let p50 = stats.total_time * scale;
        let step = band_for(p50, &fid)?;
        e.step_s = Some(step);
        let tokens_step = stats.tokens_per_step;
        e.tokens_per_s = Some(Band::new(tokens_step / step.hi, tokens_step / step.p50, tokens_step / step.lo)?);
        e.mfu = Some((stats.total_efficiency / scale).clamp(0.0, 1.0));
        let steps = match (q.total_steps, q.tokens) {
            (Some(n), _) => Some(n as f64),
            (None, Some(t)) => Some((t as f64 / tokens_step).ceil()),
            _ => None,
        };
        if let Some(n) = steps {
            e.total_s = Some(step.scale(n)?);
        }
        let comm = stats.recomm_exposed + stats.tp_exposed + stats.pp_exposed + stats.dp_exposed + stats.sync_exposed;
        let mut phases = vec![
            (Phase::Fw, stats.fw_time),
            (Phase::Bw, stats.bw_time),
            (Phase::Optim, stats.optim_time),
            (Phase::Comm, comm),
            (Phase::Bubble, stats.bubble),
            (Phase::Other("recompute".into()), stats.recompute_time),
            (Phase::Other("offload".into()), stats.fw_offload_overhead + stats.bw_offload_overhead),
            (Phase::Other("vocab".into()), stats.vocab_time),
        ];
        phases.retain(|(_, s)| *s > 0.0);
        e.phases = phases.into_iter().map(|(phase, s)| PhaseTime { phase, seconds: s * scale }).collect();
        let hbm: Vec<MemComponent> = [
            ("weights", stats.weight_space),
            ("weight_grads", stats.weight_grad_space),
            ("optimizer", stats.optimizer_space),
            ("activations", stats.act_space),
            ("act_checkpoints", stats.act_checkpoint),
            ("act_grads", stats.act_grad_space),
            ("vocab_terms", stats.vocab_mem),
            ("sync_state", stats.sync_mem),
        ]
        .into_iter()
        .filter(|(_, b)| *b > 0.0)
        .map(|(n, b)| MemComponent { name: n.into(), bytes: gib_bytes(b) })
        .collect();
        let mut tiers = vec![MemTier { tier: "hbm".into(), capacity_bytes: Some(gib_bytes(stats.tier1_cap.min(1.8e19))), components: hbm }];
        if stats.tier2_req > 0.0 {
            tiers.push(MemTier {
                tier: "host".into(),
                capacity_bytes: Some(gib_bytes(stats.tier2_cap)),
                components: vec![MemComponent { name: "offloaded".into(), bytes: gib_bytes(stats.tier2_req) }],
            });
        }
        e.mem = Some(MemEstimate { tiers });
        let a = &mut e.provenance.assumptions;
        a.push(format!("strategy: {}", st.summary()));
        a.push(format!("binding resource: {}", stats.binding()));
        if matches!(fid, Fidelity::Uncalibrated) {
            a.push(format!(
                "uncalibrated analytic band: lo = p50, hi = {UNCALIBRATED_HI_FACTOR} * p50 (a stated assumption, not a measured bias)"
            ));
        }
        a.push("analytic times are lower bounds: no dataloader stall, checkpoint writes, evaluation, startup, stragglers, failures or restarts".into());
        a.push(
            "efficiency tables are the system file's (upstream's are hand-set for A100 on Selene) unless a calibration is attached".into(),
        );
        a.push("mfu is useful FLOPs (forward, backward, optimizer; not recompute) over the matrix-engine peak, per rank".into());
        if self.model.vocab > 0 {
            a.push("embedding, LM head, final norm and fp32 cross-entropy modelled with this crate's own constants (not Calculon's); tied-embedding gradient sync across pipeline stages is not modelled".into());
        } else {
            a.push("model has no vocabulary: embedding, LM head and loss are not modelled (Calculon's convention)".into());
        }
        if st.sync != crate::strategy::SyncPolicy::Sync {
            a.push(format!("sync policy {} priced by this crate's WAN model, UNVERIFIED against a real run", st.sync.label()));
        }
        e.provenance.inputs_sha =
            Some(sha256_hex(format!("{}|{}|{}|{:?}", self.system.source_sha, self.model.name, st.summary(), self.model).as_bytes()));
        e.validate()?;
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::Recompute;
    use crate::system::Dtype;

    fn est(choice: StrategyChoice, cal: Option<Calibration>) -> PerfEstimator {
        let json = r#"{"name":"x","hidden":768,"feedforward":3072,"seq_size":1024,"attn_heads":12,"attn_size":64,"num_blocks":12}"#;
        let _ = json;
        let mut model = ModelSpec::from_calculon_json(include_str!("../../upstream/models/megatron-126M.json"), "126M").unwrap();
        model.seq = 1024;
        PerfEstimator {
            model,
            system: SystemSpec::from_json(include_str!("../../upstream/systems/a100_80g.json"), "a100").unwrap(),
            choice,
            calibration: cal,
        }
    }
    fn fixed() -> StrategyChoice {
        StrategyChoice::Fixed(Box::new(Strategy::simple(1, 8, 4, Dtype::Float16, Recompute::None)))
    }

    #[test]
    fn uncalibrated_band_is_p50_to_twice_p50_and_phases_sum_to_the_step() {
        let e = est(fixed(), None).estimate(&Query { total_steps: Some(100), ..Query::default() }).unwrap();
        let step = e.step_s.unwrap();
        assert_eq!(step.lo, step.p50);
        assert_eq!(step.hi, 2.0 * step.p50);
        assert_eq!(e.provenance.method, Method::Analytic);
        assert_eq!(e.provenance.fidelity, Fidelity::Uncalibrated);
        let sum: f64 = e.phases.iter().map(|p| p.seconds).sum();
        assert!((sum - step.p50).abs() < 1e-9 * step.p50, "{sum} vs {}", step.p50);
        assert_eq!(e.total_s.unwrap().hi, step.hi * 100.0);
        assert!(e.mfu.unwrap() > 0.0 && e.mfu.unwrap() <= 1.0);
        assert_eq!(e.feasibility, Feasibility::Feasible);
        assert!(e.mem.as_ref().unwrap().fits().unwrap());
        // canonical encoding works, so the digest can be frozen
        assert_eq!(e.digest().unwrap().len(), 64);
        let t = e.tokens_per_s.unwrap();
        assert!((t.hi * step.p50 - 8.0 * 1024.0).abs() < 1e-6);
    }

    #[test]
    fn tokens_convert_to_steps_by_ceiling() {
        let e = est(fixed(), None).estimate(&Query { tokens: Some(8 * 1024 * 10 + 1), ..Query::default() }).unwrap();
        let step = e.step_s.unwrap();
        assert!((e.total_s.unwrap().p50 - 11.0 * step.p50).abs() < 1e-9);
        assert!(est(fixed(), None).estimate(&Query::default()).unwrap().total_s.is_none(), "no steps given: no total claimed");
    }

    #[test]
    fn calibration_changes_the_band_and_the_fidelity() {
        let base = est(fixed(), None);
        let st = Strategy::simple(1, 8, 4, Dtype::Float16, Recompute::None);
        let pred = evaluate(&base.model, &base.system, &st).unwrap().total_time;
        let obs: Vec<_> = [1.0, 1.1, 0.95]
            .iter()
            .enumerate()
            .map(|(i, k)| crate::calibrate::Observation {
                id: format!("r{i}"),
                model: base.model.clone(),
                strategy: st.clone(),
                measured_step_s: pred * 1.5 * k,
            })
            .collect();
        let cal = crate::calibrate::fit_level0(&base.system, &obs).unwrap();
        let e = est(fixed(), Some(cal.clone())).estimate(&Query::default()).unwrap();
        assert!(matches!(e.provenance.fidelity, Fidelity::Calibrated { n: 3, .. }));
        assert_eq!(e.provenance.calibration_id.as_deref(), Some(cal.id.as_str()));
        let s = e.step_s.unwrap();
        assert!((s.p50 - pred * 1.5).abs() < 1e-9 * pred && s.lo < s.p50 && s.hi > s.p50);
    }

    #[test]
    fn infeasible_strategies_claim_no_time() {
        let mut model = est(fixed(), None).model;
        model.hidden = 8192 * 4;
        model.ffn = model.hidden * 4;
        model.heads = 64;
        model.layers = 64;
        let mut p = est(fixed(), None);
        p.model = model;
        let e = p.estimate(&Query::default()).unwrap();
        assert!(matches!(e.feasibility, Feasibility::Infeasible(_)));
        assert!(e.step_s.is_none() && e.mem.is_none());
    }

    #[test]
    fn search_choice_returns_a_feasible_best_strategy() {
        let mut sp = SearchSpace::new(8, 64, Dtype::Float16);
        sp.threads = 2;
        let e = est(StrategyChoice::Search(Box::new(sp)), None).estimate(&Query::default()).unwrap();
        assert_eq!(e.feasibility, Feasibility::Feasible);
        assert!(e.provenance.assumptions.iter().any(|a| a.starts_with("strategy: tp")));
        assert_eq!(e.subject.count, 8);
    }
}

//! The boundary later phases plug into: anything that can turn a [`Query`] into an [`Estimate`] is an [`Estimator`].
//! Phase 1 ships [`Declared`] (a person typed the time) and [`FixedEstimator`] (a deterministic test double). The
//! performance model, the DTE-style estimator and the energy meter are later phases and implement this trait.
//!
//! An estimator never sees money: it returns time, memory and energy. Pricing is a separate stage that fills `cost`.

use crate::band::Band;
use crate::estimate::{Confidence, Estimate, Feasibility, Method, Phase, PhaseTime, Subject};
use crate::Res;

/// What is asked. Only what the caller knows is `Some`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Query {
    pub subject: Option<Subject>,
    pub total_steps: Option<u64>,
    pub sec_per_step: Option<f64>,
    pub est_seconds: Option<f64>,
    pub tokens: Option<u64>,
}

pub trait Estimator {
    fn name(&self) -> &str;
    fn estimate(&self, q: &Query) -> Res<Estimate>;
}

fn subject_of(q: &Query) -> Subject {
    q.subject.clone().unwrap_or(Subject { substrate: None, provider: String::new(), sku: String::new(), hardware: "cpu".into(), count: 1 })
}

/// A hand-typed duration: `est_seconds`, or `total_steps x sec_per_step`. The band has no spread because no spread is
/// known; `Confidence::Uncalibrated` tells the guard to add its safety factor. No time given means no time claimed.
pub struct Declared;

impl Estimator for Declared {
    fn name(&self) -> &str {
        "declared@0.1.0"
    }

    fn estimate(&self, q: &Query) -> Res<Estimate> {
        let mut e = Estimate::empty(subject_of(q), self.name(), Method::Declared);
        let (run, why) = match (q.est_seconds, q.total_steps, q.sec_per_step) {
            (Some(s), _, _) => (Some(s), format!("duration est_seconds={s} was typed in the job spec")),
            (None, Some(n), Some(sps)) => (Some(n as f64 * sps), format!("duration {n} steps x {sps} s/step was typed in the job spec")),
            _ => (None, "no duration given".to_string()),
        };
        e.provenance.assumptions.push(why);
        if let Some(r) = run {
            e.total_s = Some(Band::point(r)?);
            e.phases = vec![PhaseTime { phase: Phase::Run, seconds: r }];
            if let (Some(n), Some(sps)) = (q.total_steps, q.sec_per_step) {
                e.step_s = Some(Band::point(sps)?);
                if n == 0 {
                    return Err("total_steps is 0".into());
                }
            }
        }
        Ok(e)
    }
}

/// Test double: always answers with a fixed step time, so a pipeline can be tested without a model.
pub struct FixedEstimator {
    pub name: String,
    pub step_s: Band,
    pub mfu: Option<f64>,
    pub feasible: bool,
}

impl Estimator for FixedEstimator {
    fn name(&self) -> &str {
        &self.name
    }

    fn estimate(&self, q: &Query) -> Res<Estimate> {
        let mut e = Estimate::empty(subject_of(q), &self.name, Method::Heuristic);
        e.provenance.confidence = Confidence::Uncalibrated;
        e.provenance.assumptions.push("fixed test double: step time is a constant, not a model".into());
        e.mfu = self.mfu;
        if !self.feasible {
            e.feasibility = Feasibility::Infeasible("test double says it does not fit".into());
            return Ok(e);
        }
        e.feasibility = Feasibility::Feasible;
        e.step_s = Some(self.step_s);
        if let Some(n) = q.total_steps {
            let total = self.step_s.scale(n as f64)?;
            e.phases = vec![PhaseTime { phase: Phase::Run, seconds: total.p50 }];
            e.total_s = Some(total);
        }
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_prices_seconds_or_steps_and_says_unknown_otherwise() {
        let a = Declared.estimate(&Query { est_seconds: Some(300.0), ..Query::default() }).unwrap();
        assert_eq!(a.total_s, Some(Band::point(300.0).unwrap()));
        assert_eq!(a.provenance.method, Method::Declared);
        assert_eq!(a.provenance.confidence, Confidence::Uncalibrated);
        let b = Declared.estimate(&Query { total_steps: Some(500), sec_per_step: Some(2.0), ..Query::default() }).unwrap();
        assert_eq!(b.total_s.unwrap().p50, 1000.0);
        assert_eq!(b.step_s.unwrap().p50, 2.0);
        let c = Declared.estimate(&Query::default()).unwrap();
        assert!(c.total_s.is_none() && c.cost.is_none(), "no duration means no claim, not zero seconds");
        assert_eq!(c.feasibility, Feasibility::Unknown);
    }

    #[test]
    fn the_test_double_scales_with_steps_and_reports_infeasible() {
        let d = FixedEstimator { name: "fixed".into(), step_s: Band::new(0.4, 0.5, 0.9).unwrap(), mfu: Some(0.3), feasible: true };
        let e = d.estimate(&Query { total_steps: Some(100), ..Query::default() }).unwrap();
        assert_eq!(e.total_s.unwrap().hi, 90.0);
        assert_eq!(e.feasibility, Feasibility::Feasible);
        let no = FixedEstimator { feasible: false, ..d };
        let e = no.estimate(&Query::default()).unwrap();
        assert!(matches!(e.feasibility, Feasibility::Infeasible(_)) && e.step_s.is_none());
        // Usable as a trait object, which is the whole point of the boundary.
        let boxed: Box<dyn Estimator> = Box::new(Declared);
        assert_eq!(boxed.name(), "declared@0.1.0");
    }
}

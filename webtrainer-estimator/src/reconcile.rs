//! Reconciling two (or more) estimators over the same job: disagreement detection and the conservative merge.
//!
//! Rule from docs/research/calculon.md 4.8 (Composition with the DTE-style estimator): run every registered estimator;
//! if `max/min > 1.5` on `step_s.p50`, warn and take the larger `hi`; when both are calibrated the lower-MAPE one is
//! primary; measured records override both. No dependency on the other estimator crate: it works on [`Estimate`]s.

use cost_estimate::{Band, Estimate, Fidelity, Method};

use crate::Res;

/// Threshold from calculon.md 4.8.
pub const DISAGREEMENT_RATIO: f64 = 1.5;

#[derive(Clone, Debug, PartialEq)]
pub struct Reconciled {
    /// The estimate to use: the primary, with the larger `hi` where they disagree.
    pub estimate: Estimate,
    /// `max/min` of `step_s.p50` across estimators that report one; `None` when fewer than two do.
    pub ratio: Option<f64>,
    pub disagreement: bool,
    pub warning: Option<String>,
    /// Name (`provenance.estimator`) of the estimator chosen as primary.
    pub primary: String,
}

fn mape(e: &Estimate) -> Option<f64> {
    match &e.provenance.fidelity {
        Fidelity::Calibrated { mape, .. } => Some(*mape),
        _ => None,
    }
}

/// Which estimate leads: a measurement beats everything; then the lower-MAPE calibrated one; else the first given.
fn pick_primary(es: &[Estimate]) -> usize {
    if let Some(i) = es.iter().position(|e| e.provenance.method == Method::Measured) {
        return i;
    }
    let mut best: Option<(usize, f64)> = None;
    for (i, e) in es.iter().enumerate() {
        if let Some(m) = mape(e) {
            if best.is_none_or(|b| m < b.1) {
                best = Some((i, m));
            }
        }
    }
    best.map_or(0, |b| b.0)
}

fn widen(b: Option<Band>, others: impl Iterator<Item = Option<Band>>) -> Res<Option<Band>> {
    let Some(mut b) = b else { return Ok(None) };
    for o in others.flatten() {
        if o.hi > b.hi {
            b = Band::new(b.lo, b.p50, o.hi)?;
        }
    }
    Ok(Some(b))
}

pub fn reconcile_all(es: &[Estimate]) -> Res<Reconciled> {
    if es.is_empty() {
        return Err("reconcile: no estimates".into());
    }
    for e in es {
        e.validate()?;
    }
    let pi = pick_primary(es);
    let mut out = es[pi].clone();
    let primary = out.provenance.estimator.clone();
    if out.provenance.method == Method::Measured {
        out.provenance.assumptions.push(format!("reconcile: a measured estimate overrides {} other estimator(s)", es.len() - 1));
        return Ok(Reconciled { estimate: out, ratio: None, disagreement: false, warning: None, primary });
    }
    let p50s: Vec<f64> = es.iter().filter_map(|e| e.step_s.map(|b| b.p50)).collect();
    let mut ratio = None;
    let mut warning = None;
    if p50s.len() >= 2 {
        let (mx, mn) = (p50s.iter().copied().fold(f64::MIN, f64::max), p50s.iter().copied().fold(f64::MAX, f64::min));
        if mn > 0.0 {
            ratio = Some(mx / mn);
        } else {
            // A zero step time against a positive one is infinite disagreement, not a division by zero.
            ratio = Some(f64::INFINITY);
        }
    } else {
        out.provenance.assumptions.push(format!(
            "reconcile: only {} of {} estimators gave a step time, nothing to compare",
            p50s.len(),
            es.len()
        ));
    }
    let disagreement = ratio.is_some_and(|r| r > DISAGREEMENT_RATIO);
    if disagreement {
        let names: Vec<String> = es.iter().map(|e| format!("{} p50={:?}", e.provenance.estimator, e.step_s.map(|b| b.p50))).collect();
        let w = format!(
            "estimators disagree on step_s.p50 by {:.2}x (> {DISAGREEMENT_RATIO}): {}; taking the larger hi",
            ratio.unwrap_or(f64::NAN),
            names.join(" vs ")
        );
        out.provenance.assumptions.push(format!("reconcile: {w}"));
        warning = Some(w);
        let others = |f: fn(&Estimate) -> Option<Band>| {
            es.iter().enumerate().filter(move |(i, _)| *i != pi).map(move |(_, e)| f(e)).collect::<Vec<_>>()
        };
        out.step_s = widen(out.step_s, others(|e| e.step_s).into_iter())?;
        out.total_s = widen(out.total_s, others(|e| e.total_s).into_iter())?;
        out.tokens_per_s = match (
            out.tokens_per_s,
            es.iter().filter_map(|e| e.tokens_per_s).map(|b| b.lo).fold(None, |a: Option<f64>, x| Some(a.map_or(x, |y| y.min(x)))),
        ) {
            // Throughput is the reciprocal: the conservative bound is the smaller `lo`.
            (Some(b), Some(lo)) if lo < b.lo => Some(Band::new(lo, b.p50, b.hi)?),
            (b, _) => b,
        };
    }
    // Infeasible if any estimator says so (never read an unknown as feasible).
    if let Some(r) =
        es.iter().find_map(|e| if let cost_estimate::Feasibility::Infeasible(r) = &e.feasibility { Some(r.clone()) } else { None })
    {
        out.feasibility = cost_estimate::Feasibility::Infeasible(format!("{r} (reported by one of {} estimators)", es.len()));
    }
    out.validate()?;
    Ok(Reconciled { estimate: out, ratio, disagreement, warning, primary })
}

/// Two-estimator form of [`reconcile_all`].
pub fn reconcile(a: &Estimate, b: &Estimate) -> Res<Reconciled> {
    reconcile_all(&[a.clone(), b.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_estimate::{Estimator, FixedEstimator, Query};

    fn est(name: &str, lo: f64, p50: f64, hi: f64) -> Estimate {
        FixedEstimator { name: name.into(), step_s: Band::new(lo, p50, hi).unwrap(), mfu: None, feasible: true }
            .estimate(&Query { total_steps: Some(10), ..Query::default() })
            .unwrap()
    }

    #[test]
    fn agreement_within_1_5x_keeps_the_primary_unchanged() {
        let r = reconcile(&est("a", 0.9, 1.0, 1.2), &est("b", 1.1, 1.4, 1.9)).unwrap();
        assert!(!r.disagreement && r.warning.is_none());
        assert!((r.ratio.unwrap() - 1.4).abs() < 1e-12);
        assert_eq!(r.estimate.step_s.unwrap().hi, 1.2);
        assert_eq!(r.primary, "a");
    }

    #[test]
    fn disagreement_above_1_5x_warns_and_takes_the_larger_hi() {
        let r = reconcile(&est("a", 0.9, 1.0, 1.2), &est("b", 1.4, 1.6, 2.5)).unwrap();
        assert!(r.disagreement && r.warning.is_some());
        let s = r.estimate.step_s.unwrap();
        assert_eq!((s.lo, s.p50, s.hi), (0.9, 1.0, 2.5));
        assert_eq!(r.estimate.total_s.unwrap().hi, 25.0, "total_s widens with it");
        assert!(r.estimate.provenance.assumptions.iter().any(|a| a.contains("disagree")));
        // exactly 1.5 is not a disagreement (rule is strictly greater)
        assert!(!reconcile(&est("a", 1.0, 1.0, 1.0), &est("b", 1.5, 1.5, 1.5)).unwrap().disagreement);
    }

    #[test]
    fn order_of_arguments_does_not_change_the_widened_hi() {
        let (a, b) = (est("a", 0.9, 1.0, 1.2), est("b", 1.4, 1.6, 2.5));
        let x = reconcile(&a, &b).unwrap().estimate.step_s.unwrap().hi;
        let y = reconcile(&b, &a).unwrap().estimate.step_s.unwrap().hi;
        assert_eq!(x, y);
    }

    #[test]
    fn calibrated_lower_mape_leads_and_measured_overrides() {
        let mut a = est("a", 0.9, 1.0, 1.2);
        let mut b = est("b", 1.0, 1.1, 1.3);
        a.provenance.fidelity = Fidelity::Calibrated { n: 20, mape: 0.12, bias: 0.0 };
        b.provenance.fidelity = Fidelity::Calibrated { n: 20, mape: 0.05, bias: 0.0 };
        assert_eq!(reconcile(&a, &b).unwrap().primary, "b");
        let mut m = est("m", 1.0, 1.0, 1.0);
        m.provenance.method = Method::Measured;
        let r = reconcile_all(&[a, b, m]).unwrap();
        assert_eq!(r.primary, "m");
        assert!(!r.disagreement);
    }

    #[test]
    fn missing_step_time_is_stated_and_infeasible_wins() {
        let none = FixedEstimator { name: "n".into(), step_s: Band::point(1.0).unwrap(), mfu: None, feasible: false }
            .estimate(&Query::default())
            .unwrap();
        let r = reconcile(&est("a", 1.0, 1.0, 1.0), &none).unwrap();
        assert!(r.ratio.is_none());
        assert!(matches!(r.estimate.feasibility, cost_estimate::Feasibility::Infeasible(_)));
        assert!(r.estimate.provenance.assumptions.iter().any(|a| a.contains("nothing to compare")));
        assert!(reconcile_all(&[]).is_err());
    }
}

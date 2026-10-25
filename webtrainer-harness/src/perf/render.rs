//! What `plan` prints. Every estimate carries its confidence beside it: Uncalibrated (an analytic or declared figure
//! nobody has checked against a meter), Calibrated (fitted to metered runs, with the held-out error that earned the
//! band), or Measured (a meter or a clock produced it). The label is never dropped to make a table narrower.

use crate::costmodel::{self, GuardPolicy, SAFETY_FACTOR};
use crate::pricing::PriceBook;
use crate::spec::Job;
use cost_estimate::{Fidelity, Minor};

/// `Uncalibrated`, `Calibrated (n=25, mape=12.0%, bias=-3.0%)` or `Measured`.
pub fn confidence(f: &Fidelity) -> String {
    match f {
        Fidelity::Uncalibrated => "Uncalibrated".into(),
        Fidelity::Calibrated { n, mape, bias } => format!("Calibrated (n={n}, mape={:.1}%, bias={:+.1}%)", mape * 100.0, bias * 100.0),
        Fidelity::Measured => "Measured".into(),
    }
}

fn dollars(m: Option<Minor>, asset: &cost_estimate::Asset) -> String {
    m.map_or("unpriced".to_string(), |x| format!("{:.4}", x.to_f64_lossy() / asset.unit_f64()))
}

/// The whole `plan` output and its exit code (0 startable, 2 not). Pure: the clock is in `policy.gate.today`.
pub fn plan_text(job: &Job, prices: &PriceBook, policy: &GuardPolicy, already: Minor, explain: bool) -> (String, i32) {
    let est = costmodel::estimate_job(job, prices);
    let asset = &job.budget.asset;
    let mut out = format!(
        "job: {}   budget: {:.2} {}   fallback safety factor: {SAFETY_FACTOR}   prices checked {} (limit {} days)\n",
        job.name,
        job.budget_units(),
        asset.label(),
        policy.gate.today.as_deref().unwrap_or("?"),
        policy.gate.max_age_days
    );
    out.push_str(&format!(
        "{:<18}{:<10}{:<11}{:>5}{:>9}{:>10}{:>10}{:>10}{:>11}  confidence\n",
        "arm", "kind", "substrate", "runs", "wall s", "$/run", "lo", "hi", "bound all"
    ));
    for e in &est.arms {
        let arm = job.arms.iter().find(|x| x.name == e.arm);
        let c = e.estimate.cost.as_ref();
        let bound = costmodel::arm_bound(e, policy.safety_milli);
        out.push_str(&format!(
            "{:<18}{:<10}{:<11}{:>5}{:>9.1}{:>10}{:>10}{:>10}{:>11}  {}{}\n",
            e.arm,
            arm.map_or("", |x| x.kind.name()),
            e.estimate.subject.substrate.as_deref().unwrap_or("-"),
            e.runs,
            e.billed_seconds,
            dollars(c.map(|c| c.p50), asset),
            dollars(c.map(|c| c.lo), asset),
            dollars(c.map(|c| c.hi), asset),
            dollars(bound, asset),
            confidence(&e.estimate.provenance.fidelity),
            if e.estimate.tainted() { "  SYNTHETIC" } else { "" }
        ));
        if let (Some(a), Some(s)) = (arm, e.estimate.step_s) {
            if let Some(p) = &a.perf {
                out.push_str(&format!(
                    "    step time: p50 {:.6} s [lo {:.6}, hi {:.6}] by {}; {} tokens requested; {}\n",
                    s.p50,
                    s.lo,
                    s.hi,
                    e.estimate.provenance.estimator.split('+').next().unwrap_or(""),
                    p.tokens,
                    confidence(&e.estimate.provenance.fidelity)
                ));
            }
        }
        for n in &e.notes {
            out.push_str(&format!("    - {n}\n"));
        }
    }
    for arm in &job.arms {
        let sections = costmodel::compare_substrates(arm, job, prices, policy);
        out.push_str(&costmodel::render_comparison(&sections, job, explain));
    }
    match costmodel::check_budget_with(job, prices, already, policy) {
        Ok(e) => {
            out.push_str(&format!(
                "\nestimate {} {}; worst case within budget after the bound\n",
                dollars(e.cost_total.as_ref().map(|c| c.p50), asset),
                asset.code()
            ));
            (out, 0)
        }
        Err(e) => {
            out.push_str(&format!("\nNOT STARTABLE: {e}\n"));
            (out, 2)
        }
    }
}

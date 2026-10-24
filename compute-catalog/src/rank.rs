//! The ranker: given what a job needs and the price book, order the candidate rows by expected cost with bounds, and
//! say why each other row was excluded. Pure: the same request and catalog always give the same ranking.
//!
//! Rules, in the spirit of the unknown-cost rule in intent-core (unknown is never scored as zero, and unknown must not
//! help a candidate): a row whose cost is unknown is EXCLUDED with the reason, never ranked at zero and never placed
//! ahead of a priced row. Ranking is by the cost's central value, ties broken by the worst-case bound, then by name.

use crate::catalog::Catalog;
use crate::gate::Gate;
use crate::row::{PriceRow, Substrate, Unit};
use crate::substrate::{price, Shape, SpotAssumption};
use cost_estimate::{Asset, Estimate, Feasibility, Minor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotPolicy {
    No,
    Yes,
    /// Consider both on-demand and spot where a spot price exists.
    Either,
}

/// A residency rule as an INPUT filter. The platform decides residency (deny by default, an `au-*` region allow-list, no
/// GPU-cloud entries yet) and placement (`placement.rs`: no scheduler, a refusal is never overridden); this ranker runs
/// after those hard filters and can only narrow what they allowed. It never admits a row they refused.
#[derive(Clone, Debug)]
pub struct Residency {
    /// A row's region must start with one of these (`au-`). A row with no stated region is denied.
    pub region_prefixes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Request {
    /// A time estimate whose `total_s` is the productive seconds of one run.
    pub time: Estimate,
    pub shape: Shape,
    /// The accelerator class needed, or `None` for a CPU-only job.
    pub gpu: Option<String>,
    pub asset: Asset,
    /// Runs (seeds) the money must cover. At least 1.
    pub runs: u64,
    /// Wall-clock limit for one run; compared with the estimate's upper bound.
    pub deadline_s: Option<f64>,
    /// Money available for all runs, compared with the worst-case bound.
    pub budget: Option<Minor>,
    /// Empty means any.
    pub allowed_substrates: Vec<Substrate>,
    /// Empty means any.
    pub allowed_providers: Vec<String>,
    /// `Some` = residency is required: only self-operated or approved subprocessors in an allowed region qualify.
    pub residency: Option<Residency>,
    pub spot: SpotPolicy,
    pub spot_assumption: SpotAssumption,
    pub gate: Gate,
    /// Thousandths: 1500 is the 1.5x fallback applied to an uncalibrated estimate.
    pub safety_milli: i128,
}

#[derive(Clone, Debug)]
pub struct Ranked {
    pub label: String,
    pub substrate: Substrate,
    pub provider: String,
    pub sku: String,
    pub spot: bool,
    /// One run, priced.
    pub estimate: Estimate,
    /// Worst-case money for all runs (see [`worst_case_bound`]).
    pub bound: Minor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Excluded {
    pub label: String,
    pub spot: bool,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct Ranking {
    pub ranked: Vec<Ranked>,
    pub excluded: Vec<Excluded>,
}

/// The money a guard should reserve for one run of this estimate, or `None` when the cost is unknown.
///
/// An earned bound (calibrated, or measured) is the band's upper end. An uncalibrated estimate has not earned its band,
/// so the bound is the larger of the upper end and the central value times the safety factor (the 1.5x of the original
/// guard), rounded up.
pub fn worst_case_bound(e: &Estimate, safety_milli: i128) -> Option<Minor> {
    let c = e.cost.as_ref()?;
    if e.provenance.fidelity.bound_is_earned() {
        return Some(c.hi);
    }
    let scaled = c.p50.minor().checked_mul(safety_milli)?;
    let up = scaled.checked_add(999)?.checked_div(1000)?;
    Some(Minor::new(up.max(c.hi.minor())))
}

fn unknown_reason(e: &Estimate) -> String {
    match &e.feasibility {
        Feasibility::Infeasible(why) => format!("infeasible: {why}"),
        _ => e
            .provenance
            .assumptions
            .iter()
            .rev()
            .find_map(|a| a.strip_prefix("COST UNKNOWN: "))
            .map_or_else(|| "cost unknown".to_string(), |w| format!("cost unknown: {w}")),
    }
}

fn hardware_mismatch(row: &PriceRow, req: &Request) -> Option<String> {
    match (&req.gpu, &row.gpu) {
        (Some(want), Some(have)) if want != have => Some(format!("serves {have}, the job needs {want}")),
        (Some(want), None) => Some(format!("cpu-only row, the job needs {want}")),
        (None, Some(have)) => Some(format!("has an accelerator ({have}), the job is cpu-only")),
        (Some(_), Some(_)) => (row.unit == Unit::Instance && row.gpus < req.shape.gpus)
            .then(|| format!("offers {} GPU(s) per instance, the job needs {}", row.gpus, req.shape.gpus)),
        (None, None) => match (row.vcpus, req.shape.vcpus) {
            (Some(have), Some(want)) if have < want => Some(format!("offers {have} vCPUs, the job needs {want}")),
            _ => None,
        },
    }
}

pub fn rank(req: &Request, catalog: &Catalog) -> Ranking {
    let mut excluded: Vec<Excluded> = Vec::new();
    let mut ranked: Vec<Ranked> = Vec::new();
    let runs = req.runs.max(1);
    for row in catalog.rows() {
        let label = row.label();
        let mut exclude = |spot: bool, reason: String| excluded.push(Excluded { label: label.clone(), spot, reason });
        if !req.allowed_substrates.is_empty() && !req.allowed_substrates.contains(&row.substrate()) {
            exclude(false, format!("substrate {} is not allowed for this request", row.substrate().name()));
            continue;
        }
        if !req.allowed_providers.is_empty() && !req.allowed_providers.contains(&row.provider) {
            exclude(false, format!("provider {} is not allowed for this request", row.provider));
            continue;
        }
        if let Some(res) = &req.residency {
            if !row.subprocessor.may_hold_data() {
                exclude(
                    false,
                    format!("residency: provider {} is {} as a subprocessor (deny by default)", row.provider, row.subprocessor.label()),
                );
                continue;
            }
            match &row.region {
                None => {
                    exclude(false, "residency: the row states no region (deny by default)".into());
                    continue;
                }
                Some(r) if !res.region_prefixes.iter().any(|p| r.starts_with(p.as_str())) => {
                    exclude(false, format!("residency: region {r} is outside the allowed regions {:?}", res.region_prefixes));
                    continue;
                }
                Some(_) => {}
            }
        }
        if row.asset != req.asset {
            exclude(false, format!("priced in {}, the request is in {} (no FX conversion here)", row.asset.label(), req.asset.label()));
            continue;
        }
        if let Some(why) = hardware_mismatch(row, req) {
            exclude(false, why);
            continue;
        }
        if let Err(why) = req.gate.check(&row.rate) {
            exclude(false, why);
            continue;
        }
        let variants: &[bool] = match req.spot {
            SpotPolicy::No => &[false],
            SpotPolicy::Yes => &[true],
            SpotPolicy::Either => &[false, true],
        };
        for &spot in variants {
            if spot && row.substrate() != Substrate::Rental {
                if req.spot == SpotPolicy::Yes {
                    exclude(true, format!("no spot market on substrate {}", row.substrate().name()));
                }
                continue;
            }
            let mut shape = req.shape.clone();
            shape.spot = spot.then_some(req.spot_assumption);
            let est = price(row, &req.time, &shape);
            let Some(bound_one) = worst_case_bound(&est, req.safety_milli) else {
                exclude(spot, unknown_reason(&est));
                continue;
            };
            let (Some(_), Some(bound)) =
                (est.cost.as_ref().and_then(|c| c.times(runs).ok()), bound_one.checked_mul_count(i128::from(runs)))
            else {
                exclude(spot, "cost overflow".into());
                continue;
            };
            if let (Some(deadline), Some(t)) = (req.deadline_s, est.total_s) {
                if t.hi > deadline {
                    exclude(spot, format!("deadline: upper bound {:.0} s exceeds {deadline:.0} s", t.hi));
                    continue;
                }
            }
            if let Some(budget) = req.budget {
                if bound > budget {
                    exclude(
                        spot,
                        format!(
                            "worst case {} exceeds the budget {} (minor units of {})",
                            bound.minor(),
                            budget.minor(),
                            req.asset.label()
                        ),
                    );
                    continue;
                }
            }
            ranked.push(Ranked {
                label: label.clone(),
                substrate: row.substrate(),
                provider: row.provider.clone(),
                sku: row.sku.clone(),
                spot,
                estimate: est,
                bound,
            });
        }
    }
    ranked.sort_by(|a, b| {
        let key = |r: &Ranked| (r.estimate.cost.as_ref().map(|c| c.p50), r.bound, r.label.clone(), r.spot);
        key(a).cmp(&key(b))
    });
    Ranking { ranked, excluded }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::{CpuTerms, RentalTerms, ServerlessTerms, Terms, VmTerms};
    use crate::substrate::tests::{declared, rate, rental_terms, row};
    use cost_estimate::{Fidelity, RateConfidence};

    fn catalog() -> Catalog {
        let mut c = Catalog::new();
        // 1000/s = 3.6M/h serverless, with a 30 s cold start.
        c.insert(row(
            "alpha",
            Some("H100"),
            Unit::Gpu,
            Terms::Serverless(ServerlessTerms {
                per_h: Some(Minor::new(1000 * 3600)),
                cold_start_s: Some(30.0),
                idle_tail_s: 0.0,
                increment_s: 1.0,
                min_billed_s: 0.0,
            }),
        ));
        // Rental at 3.0M/h on-demand and 1.5M/h spot.
        c.insert(row("beta", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(3_000_000), Some(1_500_000)))));
        // Rental with no price for the H100 at all.
        c.insert(row("delta", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(None, None))));
        // A weak-confidence row that would win if it were allowed.
        let mut cheap = row("epsilon", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(100_000), None)));
        cheap.rate = rate(RateConfidence::Unverified);
        c.insert(cheap);
        // A different accelerator, a CPU box, and an AUD row.
        c.insert(row("zeta", Some("L4"), Unit::Gpu, Terms::Rental(rental_terms(Some(500_000), None))));
        c.insert(row("eta", None, Unit::Vcpu, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(20_000)), node: None })));
        let mut aud = row("theta", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(10), None)));
        aud.asset = Asset::new("AUD", 6).unwrap();
        c.insert(aud);
        c.insert(row(
            "iota",
            None,
            Unit::Instance,
            Terms::Vm(VmTerms {
                per_h: Some(Minor::new(60_000)),
                provision_s: Some(60.0),
                increment_s: 1.0,
                min_billed_s: 60.0,
                min_charge: None,
                egress_per_gib: None,
                free_egress_gib: 0.0,
            }),
        ));
        c
    }

    fn request(gpu: Option<&str>) -> Request {
        let mut time = declared(3600.0);
        time.provenance.fidelity = Fidelity::Uncalibrated;
        Request {
            time,
            shape: if gpu.is_some() { Shape::gpus(1) } else { Shape::cpu(Some(4)) },
            gpu: gpu.map(str::to_string),
            asset: Asset::usd_micro(),
            runs: 1,
            deadline_s: None,
            budget: None,
            allowed_substrates: vec![],
            allowed_providers: vec![],
            residency: None,
            spot: SpotPolicy::Either,
            spot_assumption: SpotAssumption { preempt_per_h: 0.0, restart_s: 0.0, lost_work_s: 0.0 },
            gate: Gate::default(),
            safety_milli: 1500,
        }
    }

    fn names(r: &Ranking) -> Vec<String> {
        r.ranked.iter().map(|x| format!("{}{}", x.label, if x.spot { ":spot" } else { "" })).collect()
    }

    fn reason<'a>(r: &'a Ranking, label: &str) -> &'a str {
        &r.excluded.iter().find(|e| e.label == label).unwrap_or_else(|| panic!("{label} not excluded: {:?}", r.excluded)).reason
    }

    #[test]
    fn golden_ranking_for_an_h100_job() {
        let r = rank(&request(Some("H100")), &catalog());
        // spot 1.5M/h * 1 h = 1,500,000; on-demand 3,000,000; serverless 3600+30 s * 1000 = 3,630,000.
        assert_eq!(names(&r), ["rental/beta/H100:spot", "rental/beta/H100", "serverless/alpha/H100"]);
        let costs: Vec<i128> = r.ranked.iter().map(|x| x.estimate.cost.as_ref().unwrap().p50.minor()).collect();
        assert_eq!(costs, [1_500_000, 3_000_000, 3_630_000]);
        // Uncalibrated: the bound is the central value times 1.5.
        assert_eq!(r.ranked[0].bound.minor(), 2_250_000);
        assert_eq!(r.ranked[2].bound.minor(), 5_445_000);
    }

    #[test]
    fn golden_exclusions_say_why() {
        let r = rank(&request(Some("H100")), &catalog());
        assert!(reason(&r, "rental/delta/H100").starts_with("cost unknown: no on-demand price"), "{}", reason(&r, "rental/delta/H100"));
        assert!(reason(&r, "rental/epsilon/H100").contains("--allow-unverified"));
        assert_eq!(reason(&r, "rental/zeta/L4"), "serves L4, the job needs H100");
        assert_eq!(reason(&r, "cpu/eta/cpu"), "cpu-only row, the job needs H100");
        assert!(reason(&r, "rental/theta/H100").contains("no FX"));
        assert_eq!(reason(&r, "vm/iota/cpu"), "cpu-only row, the job needs H100");
        // The spot variant of a row with no spot price is excluded on its own.
        assert!(r.excluded.iter().any(|e| e.label == "rental/delta/H100" && e.spot));
    }

    #[test]
    fn unknown_cost_is_excluded_never_ranked_first_at_zero() {
        let r = rank(&request(Some("H100")), &catalog());
        assert!(!names(&r).iter().any(|n| n.contains("delta")));
        let mut open = request(Some("H100"));
        open.gate.allow_unverified = true;
        let r = rank(&open, &catalog());
        assert_eq!(r.ranked[0].label, "rental/epsilon/H100", "allowing unverified rates lets the cheap row win");
        assert!(!names(&r).iter().any(|n| n.contains("delta")), "an unknown cost still never wins");
    }

    #[test]
    fn filters_for_substrate_provider_deadline_and_budget() {
        let mut q = request(Some("H100"));
        q.allowed_substrates = vec![Substrate::Serverless];
        let r = rank(&q, &catalog());
        assert_eq!(names(&r), ["serverless/alpha/H100"]);
        assert!(reason(&r, "rental/beta/H100").contains("substrate rental is not allowed"));
        let mut q = request(Some("H100"));
        q.allowed_providers = vec!["beta".into()];
        assert_eq!(names(&rank(&q, &catalog())), ["rental/beta/H100:spot", "rental/beta/H100"]);
        // Deadline: serverless wall is 3630 s; a 3600 s limit excludes it by the upper bound.
        let mut q = request(Some("H100"));
        q.deadline_s = Some(3600.0);
        let r = rank(&q, &catalog());
        assert!(reason(&r, "serverless/alpha/H100").starts_with("deadline: upper bound 3630 s exceeds 3600 s"));
        assert_eq!(names(&r).len(), 2);
        // Budget compares the worst-case bound (2,250,000 for the spot row), not the central value.
        let mut q = request(Some("H100"));
        q.budget = Some(Minor::new(2_000_000));
        let r = rank(&q, &catalog());
        assert!(names(&r).is_empty(), "{:?}", names(&r));
        assert!(reason(&r, "rental/beta/H100").contains("exceeds the budget"));
        q.budget = Some(Minor::new(2_250_000));
        assert_eq!(names(&rank(&q, &catalog())), ["rental/beta/H100:spot"]);
        // Runs multiply the bound.
        q.runs = 2;
        assert!(names(&rank(&q, &catalog())).is_empty());
    }

    #[test]
    fn residency_is_deny_by_default_and_only_narrows() {
        let mut c = catalog();
        let mut home = row("lab", Some("H100"), Unit::Instance, Terms::Rental(rental_terms(Some(9_000_000), None)));
        home.gpus = 1;
        home.region = Some("au-tas".into());
        home.subprocessor = crate::provider::Subprocessor::SelfOperated;
        c.insert(home);
        let mut q = request(Some("H100"));
        q.residency = Some(Residency { region_prefixes: vec!["au-".into()] });
        let r = rank(&q, &c);
        assert_eq!(names(&r), ["rental/lab/H100"]);
        assert!(reason(&r, "rental/beta/H100").starts_with("residency: provider beta is unknown as a subprocessor"));
        // A GPU cloud that is not yet approved is denied even in an allowed region.
        let mut modal_like = row("modal", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(1_000_000), None)));
        modal_like.region = Some("au-syd".into());
        modal_like.subprocessor = crate::provider::Provider::Modal.default_subprocessor();
        c.insert(modal_like);
        assert!(reason(&rank(&q, &c), "rental/modal/H100").contains("not-yet-approved"));
        // An approved subprocessor with no stated region is denied; with a wrong region too.
        let mut a = row("approved-co", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(1_000_000), None)));
        a.subprocessor = crate::provider::Subprocessor::Approved;
        c.insert(a.clone());
        assert!(reason(&rank(&q, &c), "rental/approved-co/H100").contains("states no region"));
        a.region = Some("us-east".into());
        c.insert(a);
        assert!(reason(&rank(&q, &c), "rental/approved-co/H100").contains("outside the allowed regions"));
        // Without a residency rule the same rows are ranked.
        assert!(rank(&request(Some("H100")), &c).ranked.iter().any(|x| x.label == "rental/approved-co/H100"));
    }

    #[test]
    fn spot_policy_controls_the_variants() {
        let mut q = request(Some("H100"));
        q.spot = SpotPolicy::No;
        assert_eq!(names(&rank(&q, &catalog())), ["rental/beta/H100", "serverless/alpha/H100"]);
        q.spot = SpotPolicy::Yes;
        let r = rank(&q, &catalog());
        assert_eq!(names(&r), ["rental/beta/H100:spot"]);
        assert_eq!(reason(&r, "serverless/alpha/H100"), "no spot market on substrate serverless");
    }

    #[test]
    fn a_calibrated_estimate_uses_its_own_upper_bound() {
        let mut q = request(Some("H100"));
        q.time.provenance.fidelity = Fidelity::Calibrated { n: 30, mape: 0.1, bias: 0.0 };
        q.time.total_s = Some(cost_estimate::Band::new(3000.0, 3600.0, 3960.0).unwrap());
        let r = rank(&q, &catalog());
        let b = r.ranked.iter().find(|x| x.label == "rental/beta/H100" && !x.spot).unwrap();
        assert_eq!(b.bound.minor(), 3_300_000, "hi = 3960 s * 3.0M/h");
    }

    #[test]
    fn cpu_jobs_match_cpu_rows_and_respect_vcpus() {
        let r = rank(&request(None), &catalog());
        // eta: 4 vcpus * 1 h * 20000 = 80,000. iota: (60 + 3600) s * 60000/3600 = 61,000.
        assert_eq!(names(&r), ["vm/iota/cpu", "cpu/eta/cpu"]);
        assert_eq!(reason(&r, "rental/beta/H100"), "has an accelerator (H100), the job is cpu-only");
        let mut c = catalog();
        let mut small = row("kappa", None, Unit::Instance, Terms::Cpu(CpuTerms { per_h: Some(Minor::new(1)), node: None }));
        small.vcpus = Some(2);
        c.insert(small);
        assert_eq!(reason(&rank(&request(None), &c), "cpu/kappa/cpu"), "offers 2 vCPUs, the job needs 4");
    }

    #[test]
    fn instance_rows_must_offer_enough_gpus() {
        let mut c = Catalog::new();
        let mut box1 = row("lambda-like", Some("H100"), Unit::Instance, Terms::Rental(rental_terms(Some(2_000_000), None)));
        box1.gpus = 1;
        c.insert(box1);
        let mut q = request(Some("H100"));
        q.shape.gpus = 2;
        q.spot = SpotPolicy::No;
        assert_eq!(reason(&rank(&q, &c), "rental/lambda-like/H100"), "offers 1 GPU(s) per instance, the job needs 2");
    }

    #[test]
    fn ranking_is_deterministic_and_ties_break_by_name() {
        let mut c = Catalog::new();
        for p in ["b", "a", "c"] {
            c.insert(row(p, Some("H100"), Unit::Gpu, Terms::Rental(RentalTerms { ..rental_terms(Some(1_000_000), None) })));
        }
        let mut q = request(Some("H100"));
        q.spot = SpotPolicy::No;
        let first = names(&rank(&q, &c));
        assert_eq!(first, ["rental/a/H100", "rental/b/H100", "rental/c/H100"]);
        assert_eq!(first, names(&rank(&q, &c)));
    }

    #[test]
    fn worst_case_bound_rules() {
        let mut e = declared(3600.0);
        assert_eq!(worst_case_bound(&e, 1500), None, "no cost, no bound");
        let r = row("x", Some("H100"), Unit::Gpu, Terms::Rental(rental_terms(Some(1_000_001), None)));
        let mut e2 = price(&r, &e, &Shape::gpus(1));
        assert_eq!(worst_case_bound(&e2, 1500).unwrap().minor(), 1_500_002, "1,000,001 * 1.5 = 1,500,001.5 rounds UP");
        e2.provenance.fidelity = Fidelity::Measured;
        assert_eq!(worst_case_bound(&e2, 1500).unwrap().minor(), 1_000_001, "an earned bound is the band's upper end");
        e.cost = None;
        assert_eq!(worst_case_bound(&e, 1500), None);
    }
}

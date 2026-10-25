//! The `training.perf` block end to end, offline: spec -> performance models -> reconciled estimate -> substrate price ->
//! guard -> `plan` text. The example is `examples/perf/`; every test that needs a different shape edits a copy of its text.

use cost_estimate::{Estimator, Fidelity, Minor, Query};
use std::path::{Path, PathBuf};
use webtrain_harness::costmodel::{self, arm_bound, check_budget_with, safety_milli, GuardPolicy, SAFETY_FACTOR};
use webtrain_harness::perf::{self, render::plan_text};
use webtrain_harness::pricing::PriceBook;
use webtrain_harness::spec::{load_job, parse_job, Job};

const TODAY: &str = "2026-10-24";

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/perf")
}

fn job_text() -> String {
    std::fs::read_to_string(example().join("job.yaml")).unwrap()
}

fn prices() -> PriceBook {
    let src = std::fs::read_to_string(example().join("prices.yaml")).unwrap();
    // Pinned date: the built-in local rate is stamped with `as_of`, and the gate's clock is pinned to the same day.
    PriceBook::from_yaml_as_of(&src, TODAY).unwrap()
}

fn policy() -> GuardPolicy {
    GuardPolicy {
        safety_milli: safety_milli(SAFETY_FACTOR),
        gate: compute_catalog::Gate { allow_unverified: false, today: Some(TODAY.into()), max_age_days: 60 },
    }
}

/// A copy of the example directory with its job text replaced, so relative model and system paths still resolve.
fn variant(tag: &str, text: &str) -> (PathBuf, Job) {
    let d = std::env::temp_dir().join(format!("webtrain-perf-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    for sub in ["models", "systems", "strategies"] {
        std::fs::create_dir_all(d.join(sub)).unwrap();
        for e in std::fs::read_dir(example().join(sub)).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), d.join(sub).join(e.file_name())).unwrap();
        }
    }
    let p = d.join("job.yaml");
    std::fs::write(&p, text).unwrap();
    let job = load_job(p.to_str().unwrap()).unwrap();
    (d, job)
}

fn estimate_of(job: &Job) -> costmodel::ArmEstimate {
    costmodel::estimate_arm_in(&job.arms[0], &prices(), &job.budget.asset)
}

// ---- spec -----------------------------------------------------------------------------------------------------

#[test]
fn the_example_parses_into_a_perf_block_with_its_directory_and_no_typed_training() {
    let j = load_job(example().join("job.yaml").to_str().unwrap()).unwrap();
    let a = &j.arms[0];
    let p = a.perf.as_ref().expect("perf block");
    assert!(a.training.is_none() && a.est_seconds.is_none(), "the duration is an output of perf, not typed");
    assert_eq!(p.tokens, 1_600_000_000, "1.6e9 is read as a whole number");
    assert_eq!((p.model.as_str(), p.system.as_str(), p.dtype.as_str()), ("models/llemma-7b-shape.json", "h100_sxm", "bfloat16"));
    assert_eq!(p.strategy, perf::StrategyMode::Auto { global_batch: 32 });
    assert!(p.base_dir.ends_with("examples/perf"), "relative paths are read from the job file's directory: {}", p.base_dir);
    assert_eq!(p.dte.as_ref().map(|d| (d.arch.as_str(), d.dp)), Some(("llemma-7b", 8)));
}

#[test]
fn the_perf_block_is_parsed_strictly() {
    let base = job_text();
    let bad = |from: &str, to: &str| parse_job(&base.replace(from, to)).unwrap_err();
    assert!(bad("        dtype: bfloat16", "        dtype: bfloat16\n        typo: 1").contains("unknown key 'typo'"));
    assert!(bad("      tokens: 1.6e9", "      tokens: 1.6e9\n      total_steps: 5").contains("do not type them"));
    assert!(bad("      tokens: 1.6e9", "      tokens: 1.6e9\n      sec_per_step: 1").contains("do not type them"));
    assert!(bad("        global_batch: 32\n", "").contains("needs 'global_batch'"));
    assert!(bad("strategy: auto", "strategy: explicit").contains("needs 'strategy_file'"));
    assert!(bad("strategy: auto", "strategy: fastest").contains("not one of auto, explicit"));
    assert!(bad("dtype: bfloat16", "dtype: int4").contains("dtype"));
    assert!(bad("tokens: 1.6e9", "tokens: 1.5").contains("whole number"));
    assert!(bad("tokens: 1.6e9", "tokens: 0").contains("> 0"));
    assert!(bad("tokens: 1.6e9", "tokens: -3").contains("whole number"));
    assert!(bad("      tokens: 1.6e9\n", "").contains("missing required key 'tokens'"));
    assert!(bad("arch: llemma-7b", "arch: gpt-7").contains("not known"));
    assert!(bad("gpu: h100-sxm", "gpu: h200").contains("not known"));
    assert!(bad("fabric: nvlink-ib", "fabric: tin-can").contains("not known"));
    assert!(bad("    seeds: [0]\n", "    seeds: [0]\n    est_seconds: 60\n").contains("both give the duration"));
    // perf needs a model and a system
    assert!(bad("        model: models/llemma-7b-shape.json\n", "").contains("missing required key 'model'"));
    assert!(bad("        system: h100_sxm\n", "").contains("missing required key 'system'"));
    // explicit takes its batch from the file
    let explicit = base.replace("strategy: auto", "strategy: explicit\n        strategy_file: strategies/dp8-zero1.json");
    assert!(parse_job(&explicit).unwrap_err().contains("not from 'global_batch'"));
    assert!(parse_job(&explicit.replace("        global_batch: 32\n", "")).is_ok());
    // a candidate cannot carry a perf block: its training stays the hand-typed shape
    let cand = base.replace("    command:", "    candidates:\n      - name: c\n        training: {tokens: 1e9, perf: {}}\n    command:");
    assert!(parse_job(&cand).is_err());
}

#[test]
fn a_hand_typed_training_block_is_unchanged_and_never_touches_the_models() {
    let j = parse_job(
        "name: t\nbudget_usd: 50\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: gradient\n    provider: ssh\n    host: h\n    cloud: verda\n    hardware: {profile: cuda, gpu: H100}\n    training: {total_steps: 500, sec_per_step: 2}\n    command: [x]\n",
    )
    .unwrap();
    assert!(j.arms[0].perf.is_none());
    assert_eq!(j.arms[0].training.as_ref().map(|t| (t.total_steps, t.sec_per_step)), Some((500, 2.0)));
    let e = costmodel::estimate_arm_in(&j.arms[0], &prices(), &j.budget.asset);
    assert_eq!(e.run_seconds, 1000.0);
    assert!(e.estimate.provenance.fidelity == Fidelity::Uncalibrated && !e.notes.iter().any(|n| n.contains("perf")), "{:?}", e.notes);
    assert_eq!(e.estimate.step_s.map(|b| (b.lo, b.hi)), Some((2.0, 2.0)), "a typed duration has no band");
}

// ---- resolve --------------------------------------------------------------------------------------------------

fn plan_of(job: &Job) -> perf::PerfPlan {
    let a = &job.arms[0];
    let subject =
        cost_estimate::Subject { substrate: None, provider: "verda".into(), sku: "H100".into(), hardware: "H100".into(), count: 8 };
    perf::resolve(a.perf.as_ref().unwrap(), &a.hardware, subject).unwrap()
}

#[test]
fn steps_are_tokens_over_global_batch_times_seq_rounded_up_and_sec_per_step_is_the_p50() {
    let (_, j) = variant("steps", &job_text());
    let p = plan_of(&j);
    // 1.6e9 / (32 * 4096) = 12207.03...
    assert_eq!(p.training.total_steps, 12_208);
    let step = p.estimate.step_s.unwrap();
    assert_eq!(p.training.sec_per_step, step.p50);
    assert_eq!(p.estimate.total_s.unwrap().p50, step.p50 * 12_208.0, "the total is the derived steps times the p50 step");
    // The boundary: exactly divisible tokens do not gain a step; one token more does.
    let exact = job_text().replace("tokens: 1.6e9", "tokens: 13107200"); // 100 * 131072
    assert_eq!(plan_of(&variant("exact", &exact).1).training.total_steps, 100);
    assert_eq!(plan_of(&variant("plus1", &exact.replace("13107200", "13107201")).1).training.total_steps, 101);
}

#[test]
fn the_reconciled_estimate_is_exactly_what_webtrainer_estimators_reconcile_gives() {
    let (_, j) = variant("reconcile", &job_text());
    let p = plan_of(&j);
    // Independent construction of both estimators, then the crate's own reconcile.
    let perf_spec = j.arms[0].perf.as_ref().unwrap();
    let model =
        llm_perf_model::ModelSpec::from_calculon_json(&std::fs::read_to_string(example().join(&perf_spec.model)).unwrap(), "x").unwrap();
    let sys = llm_perf_model::SystemSpec::from_json(&std::fs::read_to_string(example().join("systems/h100_sxm.json")).unwrap(), "h100_sxm")
        .unwrap();
    let mut space = llm_perf_model::search::SearchSpace::new(8, 32, llm_perf_model::Dtype::Bfloat16);
    space.fixed_batch = Some(32);
    let q = Query { total_steps: Some(12_208), ..Query::default() };
    let a = llm_perf_model::estimator::PerfEstimator {
        model,
        system: sys,
        choice: llm_perf_model::estimator::StrategyChoice::Search(Box::new(space)),
        calibration: None,
    }
    .estimate(&q)
    .unwrap();
    let cfg = webtrainer_estimator::estimator::Config::new(
        webtrainer_estimator::model::Arch::llemma_7b(),
        1,
        1,
        8,
        1,
        4,
        webtrainer_estimator::compute::Gpu::preset("h100-sxm").unwrap(),
        webtrainer_estimator::comm::Fabric::preset("nvlink-ib").unwrap(),
    );
    let b = webtrainer_estimator::estimator::DteEstimator::new(cfg).unwrap().estimate(&q).unwrap();
    let r = webtrainer_estimator::reconcile::reconcile(&a, &b).unwrap();
    assert_eq!(p.ratio, r.ratio);
    assert_eq!(p.warning.is_some(), r.disagreement);
    assert_eq!(p.estimate.step_s, r.estimate.step_s);
    assert_eq!(p.estimate.total_s, r.estimate.total_s);
    assert!(p.estimate.provenance.assumptions.iter().any(|x| x.contains("cross-checked against webtrainer-estimator-dte")));
    // Agreement within 1.5x is the shipped example's honest state: neither estimator is calibrated.
    assert!(p.ratio.unwrap() > 1.0 && p.ratio.unwrap() <= 1.5, "ratio {:?}", p.ratio);
}

#[test]
fn estimators_that_disagree_by_more_than_1_5x_warn_and_the_larger_hi_survives() {
    // The same step priced for an A100 by the ICICLE port against the H100 system file: the estimators must disagree.
    let (_, j) =
        variant("disagree", &job_text().replace("gpu: h100-sxm", "gpu: a100-80gb").replace("fabric: nvlink-ib", "fabric: ethernet-25g"));
    let p = plan_of(&j);
    let ratio = p.ratio.expect("two estimators ran");
    assert!(ratio > 1.5, "the fixture is meant to disagree, got {ratio}");
    let w = p.warning.as_ref().expect("a warning");
    assert!(w.contains("disagree") && w.contains("larger hi"), "{w}");
    assert!(p.estimate.provenance.assumptions.iter().any(|a| a.contains("reconcile:") && a.contains("disagree")));
    // The surviving hi is at least the second estimator's hi, strictly above the primary's own 2 x p50 band when they differ.
    let step = p.estimate.step_s.unwrap();
    assert!(step.hi >= 2.0 * step.p50, "hi {} p50 {}", step.hi, step.p50);
    assert_eq!(step.lo, step.p50, "an uncalibrated primary keeps lo = p50");
}

#[test]
fn without_a_dte_block_a_single_estimator_runs_and_says_nothing_was_cross_checked() {
    let no_dte: String = job_text().lines().filter(|l| !l.trim_start().starts_with("dte:")).collect::<Vec<_>>().join("\n") + "\n";
    let (_, j) = variant("nodte", &no_dte);
    let p = plan_of(&j);
    assert_eq!(p.ratio, None);
    assert!(p.warning.is_none());
    assert!(p.estimate.provenance.assumptions.iter().any(|a| a.contains("nothing cross-checked")));
}

#[test]
fn an_explicit_strategy_file_is_used_and_its_process_count_must_match_the_hardware() {
    let explicit = job_text()
        .replace("strategy: auto", "strategy: explicit\n        strategy_file: strategies/dp8-zero1.json")
        .replace("        global_batch: 32\n", "");
    let (_, j) = variant("explicit", &explicit);
    let p = plan_of(&j);
    assert_eq!(p.training.total_steps, 12_208, "the batch (32) comes from the strategy file");
    assert!(
        p.estimate.provenance.assumptions.iter().any(|a| a.contains("strategy: dp8") || a.contains("dp8")),
        "{:?}",
        p.estimate.provenance.assumptions
    );
    let wrong = explicit.replace("count: 8", "count: 4").replace("dp: 8", "dp: 4");
    let (_, j) = variant("explicit-bad", &wrong);
    let a = &j.arms[0];
    let subject =
        cost_estimate::Subject { substrate: None, provider: "verda".into(), sku: "H100".into(), hardware: "H100".into(), count: 4 };
    let e = perf::resolve(a.perf.as_ref().unwrap(), &a.hardware, subject).unwrap_err();
    assert!(e.contains("8 processes") && e.contains("hardware.count is 4"), "{e}");
}

#[test]
fn the_two_estimators_must_price_the_same_step_and_the_same_gpu_count() {
    let subject =
        || cost_estimate::Subject { substrate: None, provider: "verda".into(), sku: "H100".into(), hardware: "H100".into(), count: 8 };
    let run = |text: &str, tag: &str| {
        let (_, j) = variant(tag, text);
        perf::resolve(j.arms[0].perf.as_ref().unwrap(), &j.arms[0].hardware, subject()).unwrap_err()
    };
    let e = run(&job_text().replace("micro_batches: 4", "micro_batches: 8"), "mb");
    assert!(e.contains("one update consumes 262144 tokens") && e.contains("131072"), "{e}");
    let e = run(&job_text().replace("dp: 8,", "dp: 4,"), "world");
    assert!(e.contains("pp x mp x dp = 4") && e.contains("count is 8"), "{e}");
}

#[test]
fn a_perf_block_that_cannot_answer_prices_to_unknown_and_the_guard_refuses_it_with_the_reason() {
    for (tag, text, needle) in [
        ("nomodel", job_text().replace("llemma-7b-shape.json", "absent.json"), "absent.json"),
        ("nosys", job_text().replace("system: h100_sxm", "system: h900"), "h900.json"),
        ("nocal", job_text().replace("dtype: bfloat16", "dtype: bfloat16\n        calibration: nope.json"), "nope.json"),
    ] {
        let (_, j) = variant(tag, &text);
        let e = estimate_of(&j);
        assert!(e.cost_total.is_none() && e.usd_total.is_none(), "{tag}: an unanswerable perf block is not free");
        let err = check_budget_with(&j, &prices(), Minor::ZERO, &policy()).unwrap_err();
        assert!(err.contains("cannot price") && err.contains("perf block") && err.contains(needle), "{tag}: {err}");
    }
}

#[test]
fn a_model_that_fits_no_strategy_claims_no_time_and_is_refused_by_name() {
    // A GPT-3-class shape (96 blocks, hidden 12288) on one 80 GB GPU: weights alone are ~350 GB.
    let text = job_text().replace("count: 8", "count: 1").replace("global_batch: 32", "global_batch: 1");
    let text: String = text.lines().filter(|l| !l.trim_start().starts_with("dte:")).collect::<Vec<_>>().join("\n") + "\n";
    let (dir, _) = variant("nofit", &text);
    std::fs::write(
        dir.join("models/llemma-7b-shape.json"),
        r#"{"hidden":12288,"feedforward":49152,"seq_size":2048,"attn_heads":96,"attn_size":128,"num_blocks":96}"#,
    )
    .unwrap();
    let j = load_job(dir.join("job.yaml").to_str().unwrap()).unwrap();
    let e = estimate_of(&j);
    assert!(e.cost_total.is_none() && e.estimate.total_s.is_none(), "an infeasible run has no duration and no price");
    let err = check_budget_with(&j, &prices(), Minor::ZERO, &policy()).unwrap_err();
    assert!(err.contains("cannot price") && err.contains("no feasible strategy"), "{err}");
}

// ---- price, band and guard ------------------------------------------------------------------------------------

#[test]
fn the_estimates_band_reaches_the_cost_band_and_the_guard_bounds_a_run_by_its_hi() {
    let (_, j) = variant("guard", &job_text());
    let e = estimate_of(&j);
    let c = e.estimate.cost.clone().expect("priced");
    assert!(c.lo == c.p50 && c.hi.minor() > c.p50.minor(), "uncalibrated: lo = p50, hi above");
    let ratio = c.hi.minor() as f64 / c.p50.minor() as f64;
    assert!((ratio - 2.0).abs() < 1e-3, "hi/p50 follows the 2x uncalibrated step band, got {ratio}");
    let bound = arm_bound(&e, safety_milli(SAFETY_FACTOR)).unwrap();
    assert_eq!(bound, c.hi, "one seed: the bound is usd.hi");
    assert!(bound.minor() > c.p50.minor() * 3 / 2, "usd.hi beats the flat 1.5 fallback here");
    // And the guard really uses it: a budget between 1.5 x p50 and hi is refused, one just above hi is accepted.
    let mut tight = j.clone();
    tight.budget.amount = Minor::new(c.hi.minor() - 1);
    assert!(check_budget_with(&tight, &prices(), Minor::ZERO, &policy()).unwrap_err().contains("exceeds"));
    tight.budget.amount = c.hi;
    assert!(check_budget_with(&tight, &prices(), Minor::ZERO, &policy()).is_ok());
}

#[test]
fn a_hand_typed_duration_still_falls_back_to_the_flat_safety_factor() {
    let typed =
        job_text().replace("    training:\n      tokens: 1.6e9\n", "    est_seconds: 20931.8\n    xtraining:\n      tokens: 1.6e9\n");
    // Strip the perf block entirely: a declared duration has a point band, so hi == p50 and 1.5 x p50 is the bound.
    let head: String = typed.lines().take_while(|l| !l.contains("xtraining")).collect::<Vec<_>>().join("\n");
    let j = parse_job(&format!("{head}\n    command: [x]\n")).unwrap();
    let e = costmodel::estimate_arm_in(&j.arms[0], &prices(), &j.budget.asset);
    let c = e.estimate.cost.clone().unwrap();
    assert_eq!(c.lo, c.hi, "no spread was declared");
    assert_eq!(arm_bound(&e, 1500).unwrap().minor(), (c.p50.minor() * 3 + 1) / 2);
}

#[test]
fn a_calibrated_perf_estimate_carries_its_confidence_and_the_guard_trusts_its_earned_hi() {
    let (dir, _) = variant("cal", &job_text());
    // A level-0 calibration fitted to three measured steps, 1.5x the model's own prediction.
    let model =
        llm_perf_model::ModelSpec::from_calculon_json(&std::fs::read_to_string(dir.join("models/llemma-7b-shape.json")).unwrap(), "m")
            .unwrap();
    let sys =
        llm_perf_model::SystemSpec::from_json(&std::fs::read_to_string(dir.join("systems/h100_sxm.json")).unwrap(), "h100_sxm").unwrap();
    let st = llm_perf_model::Strategy::from_json(&std::fs::read_to_string(dir.join("strategies/dp8-zero1.json")).unwrap()).unwrap();
    let pred = llm_perf_model::evaluate(&model, &sys, &st).unwrap().total_time;
    let obs: Vec<_> = [1.0, 1.08, 0.95]
        .iter()
        .enumerate()
        .map(|(i, k)| llm_perf_model::calibrate::Observation {
            id: format!("r{i}"),
            model: model.clone(),
            strategy: st.clone(),
            measured_step_s: pred * 1.5 * k,
        })
        .collect();
    let cal = llm_perf_model::calibrate::fit_level0(&sys, &obs).unwrap();
    std::fs::write(dir.join("cal.json"), cal.to_json()).unwrap();
    let text = job_text().replace("        dtype: bfloat16", "        dtype: bfloat16\n        calibration: cal.json");
    std::fs::write(dir.join("job.yaml"), &text).unwrap();
    let j = load_job(dir.join("job.yaml").to_str().unwrap()).unwrap();
    let e = estimate_of(&j);
    let f = e.estimate.provenance.fidelity.clone();
    assert!(matches!(f, Fidelity::Calibrated { n: 3, .. }), "{f:?}");
    assert!(perf::render::confidence(&f).starts_with("Calibrated (n=3, mape="));
    let c = e.estimate.cost.clone().unwrap();
    assert!(c.lo.minor() < c.p50.minor() && c.hi.minor() > c.p50.minor(), "a calibrated band is two-sided");
    assert_eq!(arm_bound(&e, 1500).unwrap(), c.hi, "an earned band is believed as it is");
    let (text, code) = plan_text(&j, &prices(), &policy(), Minor::ZERO, false);
    assert_eq!(code, 0);
    assert!(text.contains("Calibrated (n=3") && !text.contains("  Uncalibrated"), "{text}");
}

// ---- plan -----------------------------------------------------------------------------------------------------

#[test]
fn golden_plan_over_the_perf_example() {
    let j = load_job(example().join("job.yaml").to_str().unwrap()).unwrap();
    // The relative base dir is part of the printed notes only through file names, never through an absolute path.
    let (text, code) = plan_text(&j, &prices(), &policy(), Minor::ZERO, true);
    assert_eq!(code, 0, "{text}");
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/perf-plan.golden");
    if std::env::var("BLESS_GOLDEN").is_ok() {
        std::fs::write(&golden, &text).unwrap();
    }
    let want =
        std::fs::read_to_string(&golden).expect("tests/fixtures/perf-plan.golden (regenerate with BLESS_GOLDEN=1 after reading the diff)");
    assert_eq!(text, want, "the plan text changed; if intended, rerun with BLESS_GOLDEN=1 and review the diff");
}

#[test]
fn every_estimate_in_the_plan_names_its_confidence() {
    let j = load_job(example().join("job.yaml").to_str().unwrap()).unwrap();
    let (text, _) = plan_text(&j, &prices(), &policy(), Minor::ZERO, false);
    let table: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("gradient-8xh100") || l.chars().next().is_some_and(|c| c.is_ascii_digit()) && l.contains(" | "))
        .collect();
    assert!(table.len() >= 4, "{text}");
    for l in table {
        assert!(l.contains("Uncalibrated") || l.contains("Calibrated (") || l.contains("Measured"), "no confidence on: {l}");
    }
    assert!(text.contains("  confidence\n") && text.contains("confidence | rate"));
    // The estimate is the same whichever way it is asked for.
    let e = estimate_of(&j);
    assert!(e.estimate.digest().unwrap().len() == 64);
    assert_eq!(e.estimate.digest().unwrap(), estimate_of(&j).estimate.digest().unwrap(), "plan is deterministic: same bytes twice");
}

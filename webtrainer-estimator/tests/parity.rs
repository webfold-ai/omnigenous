//! End-to-end parity against numbers published by upstream and its paper. No GPU, no network.
//!
//! Provenance of every constant:
//! * 9_465_235.013464015 us: `all_F_all_B_max_optimizer` row of upstream `Estimator/results/llemma_7b_4_2_2_P.csv`
//!   (ICICLE-ai/distributed_training_estimator_of_LLM @712a46f), reproduced exactly by `timeline::tests`.
//! * 9.57 s: paper arXiv:2509.22832 Table VIII, Llemma-7B (4-2-2) on Perlmutter, "Minimum" training batch (8 micro-batches).
//! * +1.30%: paper Table IX "Overall" error for the same cell (sign convention unverified, see the research report 2.7).

use std::path::PathBuf;
use std::sync::Arc;

use cost_estimate::{Estimator, Fidelity, Method, Query};
use webtrainer_estimator::comm::Fabric;
use webtrainer_estimator::compute::Gpu;
use webtrainer_estimator::estimator::{Config, DteEstimator};
use webtrainer_estimator::model::Arch;
use webtrainer_estimator::reconcile::reconcile;
use webtrainer_estimator::regress::DataSet;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dte")
}

fn llemma(data: bool) -> Config {
    let mut c = Config::new(Arch::llemma_7b(), 4, 2, 2, 4, 8, Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
    if data {
        let d = fixtures();
        c.data = Some(Arc::new(DataSet::open(&d.join("operator"), &d.join("nccl"), "NVIDIAA100-SXM4-80GB", 100).unwrap()));
    }
    c
}

#[test]
fn regression_estimate_lands_on_upstream_and_on_the_papers_measurement() {
    let e = DteEstimator::new(llemma(true)).unwrap().estimate(&Query { total_steps: Some(10), ..Query::default() }).unwrap();
    let s = e.step_s.unwrap().p50;
    // Our learners are re-implementations, so we allow 3% to upstream's own output and 5% to the paper's measured minimum.
    assert!((s / 9.465_235_013_464_015 - 1.0).abs() < 0.03, "step {s} s vs upstream 9.465 s");
    assert!((s / 9.57 - 1.0).abs() < 0.05, "step {s} s vs paper measured minimum 9.57 s");
    assert_eq!(e.provenance.method, Method::Regression, "every operator and collective came from a regressor");
    assert_eq!(e.provenance.fidelity, Fidelity::Uncalibrated);
    assert!(!e.tainted(), "no analytic-prior placeholder was used");
    let b = e.step_s.unwrap();
    assert!(b.lo < b.p50 && b.p50 < b.hi);
}

#[test]
fn without_data_the_analytic_prior_is_labelled_and_in_the_same_range() {
    let e = DteEstimator::new(llemma(false)).unwrap().estimate(&Query::default()).unwrap();
    assert_eq!(e.provenance.method, Method::Heuristic);
    assert!(e.tainted());
    // The prior was fitted by eye to the same A100 rows, so it must land near them; it carries no accuracy claim.
    let s = e.step_s.unwrap().p50;
    assert!((0.7..1.4).contains(&(s / 9.465)), "analytic step {s} s");
}

#[test]
fn reconciling_regression_with_the_prior_reports_their_ratio() {
    let a = DteEstimator::new(llemma(true)).unwrap().estimate(&Query::default()).unwrap();
    let b = DteEstimator::new(llemma(false)).unwrap().estimate(&Query::default()).unwrap();
    let r = reconcile(&a, &b).unwrap();
    let ratio = r.ratio.unwrap();
    assert!((1.0..1.5).contains(&ratio), "{ratio}");
    assert!(!r.disagreement);
    // An estimator that is 3x off triggers the warning and the larger hi.
    let mut slow = Config::new(Arch::llemma_7b(), 4, 2, 2, 4, 8, Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
    slow.fabric.intra.gbps /= 40.0;
    slow.fabric.inter.gbps /= 40.0;
    let c = DteEstimator::new(slow).unwrap().estimate(&Query::default()).unwrap();
    let r = reconcile(&a, &c).unwrap();
    assert!(r.disagreement && r.warning.is_some(), "ratio {:?}", r.ratio);
    assert!(r.estimate.step_s.unwrap().hi >= c.step_s.unwrap().hi);
}

#[test]
fn a_gpu_with_no_samples_falls_back_per_operator_and_says_which() {
    // The A100 fixtures carry no (mp=4, 1 node) collective files and the nvlink-ib fabric groups differ, so some
    // collectives have no samples: those come from the analytic prior and the estimate must name them.
    let mut c = llemma(true);
    c.mp = 4;
    c.dp = 1;
    c.pp = 2;
    c.fabric = Fabric::nvlink_ib();
    let e = DteEstimator::new(c).unwrap().estimate(&Query::default()).unwrap();
    assert_eq!(e.provenance.method, Method::Heuristic);
    assert!(e.provenance.assumptions.iter().any(|a| a.starts_with("analytic prior used for")), "{:?}", e.provenance.assumptions);
}

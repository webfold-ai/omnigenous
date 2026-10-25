//! Numbers published in the papers and repositories, each with its provenance, checked against the public API.
//! Nothing here is invented: where a figure is rounded in the source the tolerance says so.

use energy_sched::carbon::paper;
use energy_sched::diagnose::fit_batch_energy;
use energy_sched::inference::{energy_per_request, steady_window};
use energy_sched::pipeline::{stage_instructions, InstKind, ScheduleKind};

fn order(kind: ScheduleKind, n: usize, m: usize, s: usize) -> String {
    stage_instructions(kind, n, m, s)
        .iter()
        .map(|x| format!("{}{}", if x.kind == InstKind::Forward { 'F' } else { 'B' }, x.micro_batch + 1))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Perseus (arXiv:2312.06902v3) Figure 6 (page 7), panel 1: 2 stages, 3 microbatches, drawn as F1 F2 B1 F3 B2 B3 on stage 1
/// and F1 B1 F2 B2 F3 B3 on stage 2.
#[test]
fn perseus_figure_6_schedule() {
    assert_eq!(order(ScheduleKind::Sync1F1B, 2, 3, 0), "F1 F2 B1 F3 B2 B3");
    assert_eq!(order(ScheduleKind::Sync1F1B, 2, 3, 1), "F1 B1 F2 B2 F3 B3");
}

/// Perseus Figure 1a (page 2): 4 stages, 6 microbatches; the stage rows begin with 4, 3, 2 and 1 forward computations.
#[test]
fn perseus_figure_1_warmup_depths() {
    for (stage, lead) in [(0, 4), (1, 3), (2, 2), (3, 1)] {
        let v = stage_instructions(ScheduleKind::Sync1F1B, 4, 6, stage);
        assert_eq!(v.iter().take_while(|x| x.kind == InstKind::Forward).count(), lead);
    }
}

/// "Where Do the Joules Go?" (arXiv:2601.22076v2) Table 1 (page 2), Qwen 3 32B on 1x B200, and Observation 1 (page 2).
#[test]
fn joules_table_1_and_observation_1() {
    let conv = energy_per_request(0.151, 627); // paper: 95 J
    let solving = energy_per_request(0.312, 7035); // paper: 2,192 J
    assert!((conv - 95.0).abs() < 0.5, "{conv}");
    assert!((solving - 2192.0).abs() < 6.0, "{solving}");
    assert!((solving / conv - 23.0).abs() < 0.5, "paper: 23x per response");
    assert!((7035.0f64 / 627.0 - 11.0).abs() < 0.3, "paper: 11x output tokens");
    assert!((0.312f64 / 0.151 - 2.1).abs() < 0.05, "paper: 2.1x energy per token at max batch size");
    assert!((0.312f64 / 0.209 - 1.5).abs() < 0.05, "paper: 1.5x energy per token at batch size 128");
    assert!((4625.0f64 / 184.0 - 25.0).abs() < 0.2, "paper: 25x mean energy per response");
    // Table 1's two Text Conversation points feed the batch-size fit exactly.
    let f = fit_batch_energy(&[(128.0, 0.209), (512.0, 0.151)]).unwrap();
    assert!((f.predict(512.0) - 0.151).abs() < 1e-12);
}

/// Chase (arXiv:2303.02508v2) Section 4: constants and Table 1.
#[test]
fn chase_published_constants() {
    assert_eq!((paper::A40_MAX_POWER_W, paper::MAX_CARBON_INTENSITY_G_PER_KWH), (300.0, 750.0));
    assert_eq!(paper::STEPS_PER_DAY, 48, "30-minute steps, one day of history");
    let mapes: Vec<f64> = paper::TABLE_1_MAPE_PERCENT.iter().map(|x| x.1).collect();
    assert_eq!(mapes, vec![0.94, 1.57, 2.23, 2.51, 1.76]);
    assert_eq!((paper::REPORTED_CARBON_REDUCTION_PERCENT, paper::REPORTED_TIME_INCREASE_PERCENT), (13.6, 2.5));
}

/// ml-energy/benchmark `RequestTracker` (benchmark.py, commit c1d6557): the steady state starts when `max_num_seqs` requests
/// have returned a first token and ends when `num_requests - max_num_seqs - 1` have finished.
#[test]
fn benchmark_request_tracker_rule() {
    let first: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let fin: Vec<f64> = (0..20).map(|i| 30.0 + i as f64).collect();
    let w = steady_window(&first, &fin, 4, 20).unwrap();
    assert_eq!(w.start_s, 3.0, "4th first token");
    assert_eq!(w.end_s, 30.0 + 14.0, "(20 - 4 - 1) = 15th finish");
}

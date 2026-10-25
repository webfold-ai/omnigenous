// SPDX-License-Identifier: Apache-2.0
//! Golden tests against the numbers published in Korthikanti et al., arXiv 2205.05198 (Figure 1, Figure 7, Table 5), as
//! transcribed by upstream Calculon's `calculon/llm/validation.py` (commit caa4b11f8fe1fee3ba57adaacb7590d7deabd053).
//!
//! HONESTY NOTE. Upstream Calculon was never executed for this port and ships no expected-output file, so there is nothing
//! to compare our output to except the paper. The tolerances below are the percent error we MEASURED against the paper on
//! 2026-10-25 plus a small margin, NOT parity with upstream and NOT a claim of agreement within 10 percent everywhere. They
//! guard against regressions; the measured errors are in the table printed by `llm-perf validate`.
//!
//! Measured signed error (computed - published) / published, percent:
//!   Table 5 batch time:   22B full -1.72  seqsel +3.33 | 175B -0.56 -0.81 | 530B +1.72 -8.87 | 1T -4.60 -7.62  (mean abs 3.65, max 8.87)
//!   Figure 1 activations: none +0.14..+0.32; seqsel +8.74 +2.75 +2.12 +2.30          (max 8.74)
//!   Figure 1 params+opt:  -10.84 -10.17 -7.40 -5.55 (both modes)                      (max 10.84; we do NOT reproduce this well)
//!   Figure 7 relative activations: seq within 0.2; seqsel +8.13 +2.54 +1.82 +1.99; sel -12.66 -14.52 -14.91 -14.86;
//!                                   full +30.41 +10.55 +10.04 +10.81

use llm_perf_model::validation::{self, summary, Row};

fn rows(suite: &str) -> Vec<Row> {
    validation::run_all().unwrap().into_iter().filter(|r| r.suite == suite).collect()
}

fn find<'a>(rows: &'a [Row], model: &str, mode: &str, metric: &str) -> &'a Row {
    rows.iter().find(|r| r.model == model && r.mode == mode && r.metric == metric).unwrap_or_else(|| panic!("{model} {mode} {metric}"))
}

#[test]
fn table5_batch_times_are_within_the_measured_error_of_the_paper() {
    let t = rows("tab5");
    assert_eq!(t.len(), 8);
    let (mean, max) = summary(&t);
    assert!(mean < 4.5, "mean abs error {mean:.2}% (measured 3.65%)");
    assert!(max < 10.0, "max abs error {max:.2}% (measured 8.87%)");
    // The four published full-recompute times and four sequence-parallel+selective times, by model.
    for (model, full, seqsel) in
        [("megatron-22B", 1.42, 1.10), ("gpt3-175B", 18.13, 13.75), ("turing-530B", 49.05, 37.83), ("megatron-1T", 94.42, 71.49)]
    {
        let f = find(&t, model, "full", "batch_time_s");
        let s = find(&t, model, "seqsel", "batch_time_s");
        assert_eq!((f.published, s.published), (full, seqsel), "transcription of Table 5");
        assert!(s.computed < f.computed, "{model}: sequence parallelism + selective recompute must be faster than full recompute");
        assert!(f.err_pct.abs() < 5.0, "{model} full {:+.2}%", f.err_pct);
        assert!(s.err_pct.abs() < 9.5, "{model} seqsel {:+.2}%", s.err_pct);
    }
}

#[test]
fn table5_speedup_ratio_is_close_to_the_published_ratio() {
    // The paper's headline is the full -> seqsel speedup (about 1.29x at 22B, 1.32x at 175B, 1.30x at 530B, 1.32x at 1T).
    let t = rows("tab5");
    for model in ["megatron-22B", "gpt3-175B", "turing-530B", "megatron-1T"] {
        let f = find(&t, model, "full", "batch_time_s");
        let s = find(&t, model, "seqsel", "batch_time_s");
        let published = f.published / s.published;
        let ours = f.computed / s.computed;
        assert!((ours / published - 1.0).abs() < 0.12, "{model}: published {published:.3}x, ours {ours:.3}x");
    }
}

#[test]
fn table5_memory_requirement_fits_an_80gib_gpu() {
    for r in rows("tab5") {
        let gib = r.mem_gib.unwrap();
        assert!(gib > 20.0 && gib < 80.0, "{} {} needs {gib:.1} GiB", r.model, r.mode);
    }
}

#[test]
fn figure1_activation_memory() {
    let f = rows("fig1");
    let acts: Vec<&Row> = f.iter().filter(|r| r.metric == "act_gib").collect();
    assert_eq!(acts.len(), 8);
    for r in &acts {
        let bound = if r.mode == "none" { 0.5 } else { 9.5 };
        assert!(r.err_pct.abs() < bound, "{} {} {:+.2}% (bound {bound}%)", r.model, r.mode, r.err_pct);
    }
    // The paper's headline: sequence parallelism + selective recompute cut activations by 5x or more.
    for model in ["megatron-22B", "gpt3-175B", "turing-530B", "megatron-1T"] {
        let none = find(&f, model, "none", "act_gib").computed;
        let sel = find(&f, model, "seqsel", "act_gib").computed;
        assert!(none / sel > 4.5, "{model}: {:.2}x", none / sel);
    }
}

#[test]
fn figure1_parameters_and_optimizer_are_reproduced_only_to_about_eleven_percent() {
    // We do not reproduce the paper's profiled parameter+optimizer bytes well: all four models come out 5-11 percent low
    // (the profile presumably includes buffers Calculon does not model). Recorded here as a known gap, not hidden.
    let f = rows("fig1");
    let po: Vec<&Row> = f.iter().filter(|r| r.metric == "par_opt_gib").collect();
    assert_eq!(po.len(), 8);
    for r in po {
        assert!(r.err_pct < 0.0 && r.err_pct.abs() < 11.5, "{} {} {:+.2}%", r.model, r.mode, r.err_pct);
    }
}

#[test]
fn figure7_relative_activation_memory_by_mode() {
    let f = rows("fig7");
    assert_eq!(f.len(), 20);
    for r in &f {
        let bound = match r.mode {
            "none" => 1e-9,
            "seq" => 0.5,
            "seqsel" => 9.0,
            "sel" => 15.5,
            "full" => 31.0,
            _ => unreachable!(),
        };
        assert!(r.err_pct.abs() < bound, "{} {} {:+.2}% (bound {bound}%)", r.model, r.mode, r.err_pct);
    }
    // Ordering the paper shows: none > seq, sel > seqsel > full.
    for model in ["megatron-22B", "gpt3-175B", "turing-530B", "megatron-1T"] {
        let g = |m: &str| find(&f, model, m, "act_rel_pct").computed;
        assert!(
            g("none") > g("seq") && g("none") > g("sel") && g("seq") > g("seqsel") && g("sel") > g("seqsel") && g("seqsel") > g("full"),
            "{model}"
        );
    }
}

/// Regression pins on the current output (NOT paper parity): any change to the port that moves these must be deliberate.
#[test]
fn regression_pins_on_the_current_port() {
    let t = rows("tab5");
    for (model, mode, pinned) in [
        ("megatron-22B", "full", 1.3956),
        ("gpt3-175B", "full", 18.0288),
        ("turing-530B", "seqsel", 34.4728),
        ("megatron-1T", "seqsel", 66.0407),
    ] {
        let r = find(&t, model, mode, "batch_time_s");
        assert!((r.computed - pinned).abs() < 5e-4, "{model} {mode}: {} vs pinned {pinned}", r.computed);
    }
}

#[test]
fn published_targets_are_transcribed_as_in_upstream() {
    assert_eq!(validation::TAB5[0], ("megatron-22B", "full", 1.42));
    assert_eq!(validation::TAB5[7], ("megatron-1T", "seqsel", 71.49));
    assert_eq!(validation::FIG1[0], ("megatron-22B", "none", 45.5625, 59.25));
    assert_eq!(validation::FIG7[4], ("megatron-22B", "full", 7.64));
}

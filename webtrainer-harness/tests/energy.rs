//! `PTYK_ENERGY {json}` from an arm's output into the sealed record, and from there into pricing, usage and the report.
//! The producer under test is the real `energy_meter::EnergyReport::to_line`, not a hand-written copy of its format.

use cost_estimate::{EnergyBasis, Meter};
use energy_meter::device::{DeviceKind, Method, Scope, Sharing};
use energy_meter::{DeviceEnergy, EnergyReport, Measurement};
use std::path::PathBuf;
use std::process::{Command, Output};
use webtrain_harness::costmodel::meter_arm;
use webtrain_harness::pricing::PriceBook;
use webtrain_harness::record::{self, parse_energy, RunRecord, ENERGY_PREFIX};
use webtrain_harness::spec::parse_job;

fn dev(id: &str, scope: Scope, method: Option<Method>, joules: Option<f64>, sharing: Sharing) -> DeviceEnergy {
    DeviceEnergy {
        id: id.into(),
        name: format!("dev {id}"),
        kind: DeviceKind::Gpu,
        scope,
        sharing,
        method,
        joules,
        raw_start: Some(1),
        raw_end: Some(2),
        wraps: 0,
        counter_reset: false,
        counter_trusted: true,
        update_period_ms: Some(100),
        power_coverage: None,
        flags: vec![],
    }
}

fn report(devs: Vec<DeviceEnergy>) -> EnergyReport {
    EnergyReport::new(Measurement { start_unix_ns: 10, end_unix_ns: 20, wall_s: 2.5, devices: devs })
}

fn measured_line() -> String {
    report(vec![
        dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(1800.0), Sharing::Exclusive),
        dev("rapl:0", Scope::Package, Some(Method::RaplEnergyUj), Some(180.0), Sharing::Exclusive),
    ])
    .to_line()
}

#[test]
fn the_prefix_is_the_meter_crates_prefix() {
    assert_eq!(ENERGY_PREFIX, energy_meter::ENERGY_LINE_PREFIX);
}

#[test]
fn a_line_from_the_real_producer_becomes_the_same_energy_record_it_would_have_made() {
    let rep = report(vec![
        dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(1800.0), Sharing::Exclusive),
        dev("rapl:0", Scope::Package, Some(Method::RaplEnergyUj), Some(180.0), Sharing::Exclusive),
    ]);
    let stdout = format!("starting\nPTYK_METRICS {{\"loss\": 1.5}}\n{}\n", rep.to_line());
    let got = parse_energy(&stdout).unwrap().expect("a line");
    assert_eq!(got.record, rep.to_record().unwrap(), "method, coverage, wall_s and joules carried exactly");
    assert_eq!(
        (got.record.method.as_str(), got.record.coverage.clone()),
        ("nvml_total_energy+rapl_energy_uj", vec!["gpu".into(), "cpu_package".into()])
    );
    assert!(got.record.is_measured() && got.caveats.is_empty());
    assert_eq!(got.attribution.as_deref(), Some("exclusive_device"));
    assert!((got.record.kwh() - 1980.0 / 3.6e6).abs() < 1e-18);
    assert_eq!(parse_energy("no energy here\nPTYK_METRICS {}\n").unwrap(), None);
}

#[test]
fn the_last_line_wins_and_a_shared_device_is_a_caveat_not_a_clean_reading() {
    let first = measured_line();
    let shared = report(vec![dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(50.0), Sharing::TimeSliced)]).to_line();
    let got = parse_energy(&format!("{first}\n{shared}\n")).unwrap().unwrap();
    assert_eq!(got.record.total_joules, 50.0);
    assert_eq!(got.attribution.as_deref(), Some("shared_unattributed"));
    assert!(got.caveats.iter().any(|c| c.contains("shared")), "{:?}", got.caveats);
    assert!(got.record.is_measured(), "still the meter's number; the caveat says whose energy it is");
}

#[test]
fn a_model_or_none_record_is_kept_but_never_counts_as_measured() {
    for m in ["model", "none"] {
        let line = format!("PTYK_ENERGY {{\"method\":\"{m}\",\"coverage\":[],\"window\":{{\"wall_s\":10}},\"total_joules\":36000,\"attribution\":\"exclusive_device\"}}");
        let got = parse_energy(&line).unwrap().unwrap();
        assert_eq!(got.record.method, m, "the label is carried, not upgraded");
        assert!(!got.record.is_measured(), "{m} is not a reading");
        assert!(got.caveats.iter().any(|c| c.contains("does not count as measured")));
        // Pricing ignores it: no measured energy appears on the metered estimate.
        let job = parse_job("name: j\nbudget_usd: 5\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: gradient\n    provider: ssh\n    host: h\n    cloud: verda\n    hardware: {profile: cuda, gpu: H100}\n    est_seconds: 3600\n    command: [x]\n").unwrap();
        let with = meter_arm(&job.arms[0], &PriceBook::default(), 3600.0, Some(&got.record));
        let without = meter_arm(&job.arms[0], &PriceBook::default(), 3600.0, None);
        assert!(with.energy.is_none(), "a {m} record produced energy on the metered estimate");
        assert_eq!(with.cost, without.cost);
        // Usage: no energy meter event from a model figure.
        let mut r = RunRecord::v2("j", "a", "gradient", 0);
        r.gpu = Some("H100".into());
        r.operation_id = Some(record::operation_id("j", "a", 0, Some("x")));
        r.energy = Some(got.record.clone());
        let u = webtrain_harness::usage::usage_for(&r.seal("l"), "t", None, None, Some(0.4)).unwrap();
        assert!(!u.events.iter().any(|e| e.meter == Meter::EnergyKwhMilli), "{m} must not become a kWh usage event");
    }
}

#[test]
fn a_measured_line_prices_into_the_metered_estimate_as_measured_energy() {
    let got = parse_energy(&measured_line()).unwrap().unwrap();
    let job = parse_job("name: j\nbudget_usd: 5\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: gradient\n    provider: ssh\n    host: h\n    cloud: verda\n    hardware: {profile: cuda, gpu: H100}\n    est_seconds: 3600\n    command: [x]\n").unwrap();
    let m = meter_arm(&job.arms[0], &PriceBook::default(), 3600.0, Some(&got.record));
    let e = m.energy.expect("measured energy on the estimate");
    assert_eq!(e.basis, EnergyBasis::Measured);
    assert!((e.kwh.p50 - got.record.kwh()).abs() < 1e-18);
    let mut r = RunRecord::v2("j", "a", "gradient", 0);
    r.gpu = Some("H100".into());
    r.operation_id = Some(record::operation_id("j", "a", 0, Some("x")));
    r.energy = Some(got.record.clone());
    let u = webtrain_harness::usage::usage_for(&r.seal("l"), "t", None, None, None).unwrap();
    assert!(u.events.iter().any(|e| e.meter == Meter::EnergyKwhMilli));
}

#[test]
fn lines_that_overclaim_or_are_malformed_are_errors_and_never_readings() {
    let ok = |method: &str, cov: &str, extra: &str| {
        format!("PTYK_ENERGY {{\"method\":\"{method}\",\"coverage\":{cov},\"window\":{{\"wall_s\":5}},\"total_joules\":100{extra}}}")
    };
    // unknown method names cannot be made up to look measured; the meter crate's test double is not a meter here
    for m in ["magic_meter", "fake_device", "", "nvml_total_energy+made_up"] {
        let e = parse_energy(&ok(m, "[\"gpu\"]", "")).unwrap_err();
        assert!(e.contains("not a known meter"), "{m}: {e}");
    }
    // a measured reading must say what it covered
    assert!(parse_energy(&ok("nvml_total_energy", "[]", "")).unwrap_err().contains("coverage is empty"));
    // numbers
    assert!(parse_energy(&ok("nvml_total_energy", "[\"gpu\"]", "").replace("\"total_joules\":100", "\"total_joules\":-1")).is_err());
    assert!(parse_energy("PTYK_ENERGY {not json").unwrap_err().contains("not JSON"));
    assert!(parse_energy("PTYK_ENERGY {\"coverage\":[]}").unwrap_err().contains("missing string 'method'"));
    assert!(parse_energy(&ok("model", "[]", "").replace("\"window\":{\"wall_s\":5},", "")).unwrap_err().contains("window.wall_s"));
    assert!(parse_energy(&ok("rapl_energy_uj", "[\"cpu_package\",3]", "")).is_err(), "coverage items are strings");
    // and a good one passes
    assert!(parse_energy(&ok("rapl_energy_uj", "[\"cpu_package\"]", "")).unwrap().unwrap().record.is_measured());
}

// ---- the binary -----------------------------------------------------------------------------------------------

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_webtrain-harness"))
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("webtrain-energy-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_job(tag: &str, printed: &str) -> (PathBuf, String, String) {
    let d = scratch(tag);
    let script = format!("echo PTYK_METRICS '{{\"loss\": 1.0}}'; echo '{}'", printed.replace('\'', "'\\''"));
    let job = format!(
        "name: e\nbudget_usd: 1\nquality: {{metric: loss, direction: lower}}\narms:\n  - name: a\n    kind: gradient\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [sh, -c, {script:?}]\n"
    );
    let jp = d.join("job.yaml");
    std::fs::write(&jp, job).unwrap();
    let out = d.join("out");
    let r = bin().args(["run", jp.to_str().unwrap(), "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(r.status.success(), "{}", text(&r));
    let rep = bin().args(["report", jp.to_str().unwrap(), "--out", out.to_str().unwrap()]).output().unwrap();
    (out, text(&r), text(&rep))
}

#[test]
fn run_attaches_a_measured_energy_record_to_the_sealed_run_and_report_calls_it_measured() {
    let (out, run_text, report) = run_job("measured", &measured_line());
    let recs = record::load_records(&out).unwrap();
    assert_eq!(recs.len(), 1);
    let e = recs[0].energy.as_ref().expect("energy attached");
    assert_eq!((e.method.as_str(), e.total_joules), ("nvml_total_energy+rapl_energy_uj", 1980.0));
    assert!(recs[0].verify(), "the energy is inside the sealed body");
    assert_eq!(recs[0].energy_pue, Some(1.0), "no facility factor was applied by the cpu substrate");
    assert!(!run_text.contains("ignoring the energy line"), "{run_text}");
    assert!(report.contains("actuals: Measured (clock for time; meter nvml_total_energy+rapl_energy_uj covering"), "{report}");
    assert!(report.contains("confidence Uncalibrated") && report.contains("residual (metered - estimate)"), "{report}");
    assert!(report.contains("Measured (clock, n=1)"), "{report}");
    let _ = std::fs::remove_dir_all(out.parent().unwrap());
}

#[test]
fn run_keeps_a_model_energy_line_but_reports_that_energy_stayed_unmeasured() {
    let line = "PTYK_ENERGY {\"method\":\"model\",\"coverage\":[],\"window\":{\"wall_s\":1},\"total_joules\":999}";
    let (out, run_text, report) = run_job("model", line);
    let recs = record::load_records(&out).unwrap();
    let e = recs[0].energy.as_ref().expect("the arm's own claim is recorded as it was made");
    assert!(!e.is_measured() && e.method == "model");
    assert_eq!(recs[0].energy_pue, None, "a model figure has no PUE to compare");
    assert!(run_text.contains("does not count as measured"), "{run_text}");
    assert!(report.contains("'model', which is not a meter reading"), "{report}");
    assert!(!report.contains("actuals: Measured (clock for time; meter"), "{report}");
    let _ = std::fs::remove_dir_all(out.parent().unwrap());
}

#[test]
fn run_drops_a_malformed_energy_line_with_a_message_and_still_records_the_run() {
    let (out, run_text, report) =
        run_job("bad", "PTYK_ENERGY {\"method\":\"magic_meter\",\"coverage\":[\"gpu\"],\"window\":{\"wall_s\":1},\"total_joules\":5}");
    let recs = record::load_records(&out).unwrap();
    assert_eq!(recs.len(), 1);
    assert!(recs[0].energy.is_none());
    assert!(run_text.contains("ignoring the energy line") && run_text.contains("not a known meter"), "{run_text}");
    assert!(report.contains("no energy meter reading"), "{report}");
    let _ = std::fs::remove_dir_all(out.parent().unwrap());
}

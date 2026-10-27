//! `monitor` end to end through the binary, offline: records are written with the library, the CLI reads them back.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use webtrain_harness::laws::amdahl_speedup;
use webtrain_harness::record::{write_record, RunRecord};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_webtrain-harness"))
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("webtrain-monitor-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// Amdahl runs of serial fraction `s` on 1..32 workers, three replicates each with a small spread.
fn write_runs(dir: &Path, s: f64) {
    let mut n = 0;
    for (k, w) in [1u32, 2, 4, 8, 16, 32].into_iter().enumerate() {
        for rep in 0..3 {
            let t = 100.0 / amdahl_speedup(s, f64::from(w)) * (1.0 + 0.02 * (rep as f64 - 1.0) * if k % 2 == 0 { 1.0 } else { -1.0 });
            let mut r = RunRecord::v2("j", "fold", "fold", n);
            r.profile = "cpu".into();
            r.started_at = format!("2026-10-24T00:00:{:02}.000000Z", n);
            r.in_container_s = t;
            r.operation_id = Some(webtrain_harness::record::operation_id("j", "fold", n, None));
            r.labels.push(("workers".into(), w.to_string()));
            write_record(dir, &r.seal("log"), "log").unwrap();
            n += 1;
        }
    }
}

#[test]
fn baseline_then_check_exits_quiet_fired_strict_and_unreadable() {
    let d = scratch("e2e");
    let (good, bad, base) = (d.join("good"), d.join("bad"), d.join("base.json"));
    write_runs(&good, 0.1);
    write_runs(&bad, 0.6);
    let o = bin().args(["monitor", "baseline", "--records", good.to_str().unwrap(), "--out", base.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success() && text(&o).contains("scaling fits 1"), "{}", text(&o));
    let again = bin().args(["monitor", "baseline", "--records", good.to_str().unwrap(), "--out", base.to_str().unwrap()]).output().unwrap();
    assert_eq!(again.status.code(), Some(1), "{}", text(&again));
    assert!(text(&again).contains("never overwritten"));

    let (g, b, bs) = (good.to_str().unwrap(), bad.to_str().unwrap(), base.to_str().unwrap());
    let quiet = bin().args(["monitor", "check", "--records", g, "--baseline", bs]).output().unwrap();
    let t = text(&quiet);
    assert_eq!(quiet.status.code(), Some(0), "{t}");
    assert!(t.contains("alarm  1 scaling regression: quiet") && t.contains("could not evaluate:") && t.contains("seed or timing"), "{t}");
    let strict = bin().args(["monitor", "check", "--records", g, "--baseline", bs, "--strict"]).output().unwrap();
    assert_eq!(strict.status.code(), Some(3), "insufficient evidence under --strict: {}", text(&strict));

    let out = d.join("out");
    let fired = bin().args(["monitor", "check", "--records", b, "--baseline", bs, "--out", out.to_str().unwrap()]).output().unwrap();
    let t = text(&fired);
    assert_eq!(fired.status.code(), Some(2), "{t}");
    assert!(t.contains("alarm  1 scaling regression: FIRED") && t.contains("above the baseline interval"), "{t}");
    for f in ["monitor-report.txt", "monitor-alarms.json", "monitor-alarms.prom"] {
        assert!(out.join(f).exists(), "{f}");
    }
    assert!(std::fs::read_to_string(out.join("monitor-alarms.prom"))
        .unwrap()
        .contains("webtrain_monitor_alarm_fired{alarm=\"1\",name=\"scaling_regression\"} 1"));

    let missing = bin().args(["monitor", "check", "--records", d.join("nope").to_str().unwrap()]).output().unwrap();
    assert_eq!(missing.status.code(), Some(1), "an unreadable input is not 'an alarm fired': {}", text(&missing));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn router_trace_promotions_and_manifest_reach_their_alarms() {
    let d = scratch("inputs");
    let recs = d.join("recs");
    write_runs(&recs, 0.1);
    let mut trace = String::new();
    for k in 0..20 {
        let w = if k < 16 { "w0" } else { ["w1", "w2", "w3", "w1"][k - 16] };
        trace.push_str(&format!("{{\"kind\":\"decision\",\"ts\":{k},\"worker\":\"{w}\",\"router_us\":5,\"worker_us\":95}}\n"));
    }
    let (tp, pp, mp) = (d.join("trace.ndjson"), d.join("promo.ndjson"), d.join("manifest.yaml"));
    std::fs::write(&tp, trace).unwrap();
    std::fs::write(&pp, "{\"subject\":\"arm:a\",\"from_level\":\"easy\",\"to_level\":\"hard\"}\n").unwrap();
    std::fs::write(&mp, "capabilities:\n  - capability: search\n").unwrap();
    let o = bin()
        .args(["monitor", "check", "--records", recs.to_str().unwrap(), "--router-trace", tp.to_str().unwrap(), "--max-share", "0.5"])
        .args(["--coordinator-share", "0.1", "--promotions", pp.to_str().unwrap(), "--manifest", mp.to_str().unwrap()])
        .output()
        .unwrap();
    let t = text(&o);
    assert_eq!(o.status.code(), Some(2), "{t}");
    assert!(t.contains("alarm  7 load concentration: FIRED") && t.contains("worker 'w0' holds 80.0%"), "{t}");
    assert!(t.contains("alarm  8 coordinator overhead: quiet") && t.contains("alarm  9 unearned promotion: FIRED"), "{t}");
    assert!(t.contains("alarm 10 capability creep: INSUFFICIENT EVIDENCE"), "{t}");
    let bad_band = bin().args(["monitor", "check", "--records", recs.to_str().unwrap(), "--max-share", "1.5"]).output().unwrap();
    assert_eq!(bad_band.status.code(), Some(1), "{}", text(&bad_band));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn export_writes_prometheus_otlp_and_usage_text_and_sends_nothing() {
    let d = scratch("export");
    write_runs(&d.join("recs"), 0.1);
    let r = d.join("recs");
    let r = r.to_str().unwrap();
    let prom = bin().args(["monitor", "export", "--records", r, "--format", "prometheus"]).output().unwrap();
    let t = text(&prom);
    assert!(
        prom.status.success()
            && t.contains("# TYPE webtrain_run_in_container_seconds gauge")
            && t.contains("# TYPE webtrain_runs_total counter"),
        "{t}"
    );
    assert!(
        t.lines()
            .filter(|l| !l.starts_with('#'))
            .all(|l| l.starts_with("webtrain_") && l.rsplit(' ').next().unwrap().parse::<f64>().is_ok()),
        "{t}"
    );
    let otlp = bin().args(["monitor", "export", "--records", r, "--format", "otlp-json"]).output().unwrap();
    assert!(otlp.status.success() && text(&otlp).starts_with("{\"resourceMetrics\":["), "{}", text(&otlp));
    let usage = bin().args(["monitor", "export", "--records", r, "--format", "usage"]).output().unwrap();
    assert_eq!(usage.status.code(), Some(1), "usage needs --tenant: {}", text(&usage));
    let usage = bin().args(["monitor", "export", "--records", r, "--format", "usage", "--tenant", "t1", "--vcpus", "4"]).output().unwrap();
    assert!(
        usage.status.success() && text(&usage).lines().count() == 18 && text(&usage).contains("compute.cpu_seconds"),
        "{}",
        text(&usage)
    );
    let nofmt = bin().args(["monitor", "export", "--records", r, "--format", "csv"]).output().unwrap();
    assert_eq!(nofmt.status.code(), Some(1));
    let _ = std::fs::remove_dir_all(&d);
}

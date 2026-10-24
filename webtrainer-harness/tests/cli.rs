//! The binary end to end, offline: no GPU, no network, no credentials. Each test works in its own temp directory.

use std::path::PathBuf;
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_webtrain-harness"))
}

fn root() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("webtrain-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

#[test]
fn run_freezes_a_prediction_before_the_run_and_report_and_calibrate_read_it_back() {
    let out = scratch("run");
    let o = bin().args(["run", &format!("{}/jobs/smoke.yaml", root()), "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    assert_eq!(names.iter().filter(|n| n.ends_with(".pred")).count(), 4, "one prediction file per run: {names:?}");
    assert_eq!(names.iter().filter(|n| n.ends_with(".json")).count(), 4);
    let r = bin().args(["report", &format!("{}/jobs/smoke.yaml", root()), "--out", out.to_str().unwrap()]).output().unwrap();
    let t = text(&r);
    assert!(r.status.success() && t.contains("frozen before the run") && t.contains("pred file matches") && t.contains("error "), "{t}");
    let c = bin().args(["calibrate", out.to_str().unwrap()]).output().unwrap();
    let t = text(&c);
    assert!(c.status.success() && t.contains("insufficient evidence (n=4)"), "{t}");
    assert!(!t.contains("mape ") || !t.contains('%'), "no accuracy claim from 4 runs: {t}");
    // A stricter or laxer minimum: laxer than the platform's rule is refused.
    let lax = bin().args(["calibrate", out.to_str().unwrap(), "--min-n", "3"]).output().unwrap();
    assert!(!lax.status.success() && text(&lax).contains("MIN_SAMPLE"), "{}", text(&lax));
    let _ = std::fs::remove_dir_all(&out);
}

const MATILDHA_JOB: &str = "\
name: ext
budget_usd: 50
quality: {metric: m, direction: lower}
arms:
  - name: a
    kind: gradient
    provider: ssh
    host: h
    cloud: matildha
    hardware: {profile: cuda, gpu: H100}
    est_seconds: 3600
    command: [x]
";

#[test]
fn plan_refuses_unverified_rates_unless_allowed_and_run_never_starts_on_them() {
    let d = scratch("gate");
    let job = d.join("job.yaml");
    std::fs::write(&job, MATILDHA_JOB).unwrap();
    let prices = format!("{}/jobs/prices.example.yaml", root());
    let strict = bin().args(["plan", job.to_str().unwrap(), "--prices", &prices]).output().unwrap();
    let t = text(&strict);
    assert_eq!(strict.status.code(), Some(2), "{t}");
    assert!(t.contains("NOT STARTABLE") && t.contains("example/matildha-H100") && t.contains("--allow-unverified"), "{t}");
    let open = bin().args(["plan", job.to_str().unwrap(), "--prices", &prices, "--allow-unverified"]).output().unwrap();
    assert_eq!(open.status.code(), Some(0), "{}", text(&open));
    // run refuses without the flag even with --yes, and writes nothing.
    let out = d.join("out");
    let run = bin().args(["run", job.to_str().unwrap(), "--out", out.to_str().unwrap(), "--prices", &prices, "--yes"]).output().unwrap();
    assert_eq!(run.status.code(), Some(2));
    assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_stale_price_is_refused_and_the_age_limit_can_be_raised() {
    let d = scratch("stale");
    let job = d.join("job.yaml");
    std::fs::write(&job, MATILDHA_JOB).unwrap();
    let prices = d.join("p.yaml");
    std::fs::write(
        &prices,
        "providers:\n  - name: matildha\n    substrate: rental\n    sku: H100\n    gpu: H100\n    rate_id: m/1\n    source: https://example.test\n    as_of: 2026-01-01\n    confidence: high\n    per_hour: 2\n",
    )
    .unwrap();
    let p = prices.to_str().unwrap();
    let strict = bin().args(["plan", job.to_str().unwrap(), "--prices", p]).output().unwrap();
    assert_eq!(strict.status.code(), Some(2), "{}", text(&strict));
    assert!(text(&strict).contains("days old"));
    let raised = bin().args(["plan", job.to_str().unwrap(), "--prices", p, "--max-price-age-days", "100000"]).output().unwrap();
    assert_eq!(raised.status.code(), Some(0), "{}", text(&raised));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn plan_prints_a_comparison_across_substrates_with_reasons() {
    let o = bin()
        .args([
            "plan",
            &format!("{}/jobs/substrates.yaml", root()),
            "--prices",
            &format!("{}/prices/fetched-2026-10-24.yaml", root()),
            "--prices",
            &format!("{}/jobs/prices.example.yaml", root()),
            "--allow-unverified",
            "--explain",
        ])
        .output()
        .unwrap();
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    for want in [
        "serverless/modal/H100",
        "rental/verda/H100",
        "vm/digitalocean/gpu-h100x1",
        "cpu/ssh-box/cpu",
        "excluded:",
        "serves L4, the job needs H100",
        "SYNTHETIC",
    ] {
        assert!(t.contains(want), "missing {want}:\n{t}");
    }
    // The owned Proxmox example serves an A100, so the H100 job says so rather than silently dropping it.
    assert!(t.contains("owned/proxmox-lab/node") && t.contains("serves A100-80GB, the job needs H100"), "{t}");
}

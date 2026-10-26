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

const ABC_SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

fn heldout_job(d: &std::path::Path, sha: &str) -> PathBuf {
    let data = d.join("heldout.txt");
    std::fs::write(&data, "abc").unwrap();
    let job = d.join("job.yaml");
    std::fs::write(
        &job,
        format!(
            "name: h\nbudget_usd: 1\nquality: {{metric: m, direction: lower, tolerance: 0.5, heldout: {{file: {}, bytes_from_end: 2, sha256: \"{sha}\"}}}}\narms:\n  - name: g\n    kind: gradient\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [sh, -c, \"echo PTYK_METRICS '{{\\\"m\\\": 2.0}}'\", x, {}]\n  - name: f\n    kind: fold\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [sh, -c, \"echo PTYK_METRICS '{{\\\"m\\\": 2.0}}'\"]\n",
            data.display(),
            data.display()
        ),
    )
    .unwrap();
    job
}

#[test]
fn run_records_schema_3_env_and_the_heldout_contract_and_refuses_a_wrong_heldout_file() {
    let d = scratch("heldout");
    let job = heldout_job(&d, ABC_SHA);
    let out = d.join("out");
    let o = bin().args(["run", job.to_str().unwrap(), "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let json: Vec<PathBuf> =
        std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    assert_eq!(json.len(), 2);
    for p in &json {
        let t = std::fs::read_to_string(p).unwrap();
        assert!(t.contains("\"schema\":3") && t.contains("\"heldout.sha256\":\"ba7816bf"), "{t}");
        assert!(t.contains("\"harness.version\"") && t.contains("\"seed\":0"), "{t}");
        if p.file_name().unwrap().to_string_lossy().starts_with("g.") {
            assert!(
                t.contains(&format!("\"input.sha256:{}/heldout.txt\":\"{ABC_SHA}\"", d.display())),
                "an input file named in argv is digested: {t}"
            );
        }
    }
    let r = bin().args(["report", job.to_str().unwrap(), "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(r.status.success() && text(&r).contains("matches"), "{}", text(&r));
    // A job whose sha256 does not match the file on disk never starts.
    let bad = heldout_job(&d, &"0".repeat(64));
    let out2 = d.join("out2");
    let o = bin().args(["run", bad.to_str().unwrap(), "--out", out2.to_str().unwrap()]).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("heldout.file") && text(&o).contains("sha256 is"), "{}", text(&o));
    assert!(!out2.exists() || std::fs::read_dir(&out2).unwrap().all(|e| !e.unwrap().path().to_string_lossy().ends_with(".json")));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn export_mlflow_reports_a_refused_connection_and_a_missing_flag() {
    let d = scratch("mlflow");
    let out = d.join("out");
    let run = bin().args(["run", &format!("{}/jobs/smoke.yaml", root()), "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(run.status.success(), "{}", text(&run));
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let o = bin()
        .args(["export-mlflow", "--out", out.to_str().unwrap(), "--tracking-uri", &format!("http://127.0.0.1:{port}")])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("connect"), "{}", text(&o));
    let o = bin().args(["export-mlflow", "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(text(&o).contains("--tracking-uri is required"), "{}", text(&o));
    let o = bin()
        .args([
            "export-mlflow",
            "--out",
            out.to_str().unwrap(),
            "--tracking-uri",
            "http://127.0.0.1:1",
            "--token-env",
            "WEBTRAIN_NO_SUCH_VAR",
        ])
        .output()
        .unwrap();
    assert!(text(&o).contains("WEBTRAIN_NO_SUCH_VAR"), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn laws_path_reads_needs_and_scaling_refuses_three_points_and_fits_six() {
    let d = scratch("laws");
    let job = d.join("dag.yaml");
    let arm = |n: &str, s: u32, needs: &str| {
        format!(
            "  - name: {n}\n    kind: fold\n    hardware: {{profile: cpu, count: 1}}\n    est_seconds: {s}\n    command: [./x]\n{needs}"
        )
    };
    let spec = format!(
        "name: dag\nbudget_usd: 5\nquality: {{metric: bpb, direction: lower}}\narms:\n{}{}{}{}",
        arm("a", 3, ""),
        arm("b", 2, "    needs: [a]\n"),
        arm("c", 4, "    needs: [a]\n"),
        arm("d", 1, "    needs: [b, c]\n")
    );
    std::fs::write(&job, &spec).unwrap();
    let o = bin().args(["laws", "path", job.to_str().unwrap(), "--workers", "2"]).output().unwrap();
    let t = text(&o);
    assert!(
        o.status.success()
            && t.contains("a -> c -> d")
            && t.contains("serial fraction of the DAG s = L / W = 0.8000")
            && t.contains("= 9.0 s (Graham)"),
        "{t}"
    );
    std::fs::write(&job, spec.replace("needs: [a]\n  - name: c", "needs: [d]\n  - name: c")).unwrap();
    let o = bin().args(["laws", "path", job.to_str().unwrap()]).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("cycle") || text(&o).contains("listed after"), "{}", text(&o));
    let o = bin().args(["laws", "scaling", "--points", "1:100,2:55,4:32"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("need at least 4") && !text(&o).contains("serial fraction s ="), "{}", text(&o));
    let o = bin().args(["laws", "scaling", "--points", "1:100,2:55,4:32.5,8:21,16:15.6,32:12.4", "--serial", "0.1"]).output().unwrap();
    let t = text(&o);
    assert!(
        o.status.success() && t.contains("amdahl: serial fraction s = ") && t.contains("gustafson with the stated serial fraction"),
        "{t}"
    );
    let o = bin().args(["laws", "energy", "--points", "1:100,2:55,4:32.5,8:21,16:15.6,32:12.4"]).output().unwrap();
    assert!(text(&o).contains("no money column") && text(&o).contains("no joules column"), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&d);
}

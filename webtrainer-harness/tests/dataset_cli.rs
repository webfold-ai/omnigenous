//! Datasets end to end through the binary, offline: `datasets show|verify`, the pin refusal in `run` against the warning in `plan`,
//! the checks against a `sources.json`, the provenance sealed into the records, and `report` refusing to compare arms that read
//! different revisions. The fixture is a hand-written schema-1 record (tests/fixtures/sources-climbmix.json), not a live resolve.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use webtrain_harness::hash::{hex, sha256};
use webtrain_harness::record::load_records;

const REV: &str = "15905979e830dc1a9dc91ce2587a9c2b8fa62424";
const FIXTURE: &str = include_str!("fixtures/sources-climbmix.json");
const TOKEN_VAR: &str = "WEBTRAIN_TEST_HF_TOKEN_NAME_ONLY";

fn bin(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_webtrain-harness"));
    c.args(args).env_remove(TOKEN_VAR);
    c
}

fn fixture_path() -> String {
    format!("{}/tests/fixtures/sources-climbmix.json", env!("CARGO_MANIFEST_DIR"))
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("webtrain-dataset-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// Two local arms that each print one metrics line; `dataset` is the job-level block text (may be empty).
fn job(dataset: &str, arm_extra: &str) -> String {
    format!(
        "name: ds\nbudget_usd: 1\nquality: {{metric: bits_per_byte, direction: lower, tolerance: 0.5}}\n{dataset}arms:\n  - name: grad\n    kind: gradient\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [sh, -c, \"echo PTYK_METRICS '{{\\\"bits_per_byte\\\": 2.2}}'\"]\n{arm_extra}  - name: fold\n    kind: fold\n    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [sh, -c, \"echo PTYK_METRICS '{{\\\"bits_per_byte\\\": 2.3}}'\"]\n"
    )
}

fn pinned_block(sources: &str, extra: &str) -> String {
    format!("dataset: {{ref: \"hf:gvlassis/ClimbMix\", revision: \"{REV}\", sources: \"{sources}\", max_age_days: 36500{extra}}}\n")
}

fn write(dir: &Path, name: &str, body: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p.to_string_lossy().to_string()
}

#[test]
fn show_summarises_the_record_and_verify_rehashes_local_files() {
    let o = bin(&["datasets", "show", &fixture_path()]).output().unwrap();
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    for want in [
        "hf:gvlassis/ClimbMix   [dataset on huggingface]",
        &format!("revision   {REV}"),
        "licence    odc-by -> ODC-By-1.0 (open)",
        "gated=false auth_required=false",
        &format!("\"sources_sha256\":\"{}\"", hex(&sha256(FIXTURE.as_bytes()))),
    ] {
        assert!(t.contains(want), "missing {want}\n{t}");
    }
    let d = scratch("verify");
    std::fs::create_dir_all(d.join("data")).unwrap();
    std::fs::write(d.join("README.md"), "# ClimbMix fixture\n").unwrap();
    std::fs::write(d.join("data/shard_00.txt"), "alpha shard\n").unwrap();
    let ok = bin(&["datasets", "verify", &fixture_path(), "--data-dir", d.to_str().unwrap()]).output().unwrap();
    assert_eq!(ok.status.code(), Some(0), "{}", text(&ok));
    assert!(text(&ok).contains("2 ok, 0 wrong or missing, 1 unverifiable of 3 files"), "{}", text(&ok));
    std::fs::write(d.join("README.md"), "edited\n").unwrap();
    std::fs::remove_file(d.join("data/shard_00.txt")).unwrap();
    let bad = bin(&["datasets", "verify", &fixture_path(), "--data-dir", d.to_str().unwrap()]).output().unwrap();
    let t = text(&bad);
    assert_eq!(bad.status.code(), Some(2), "{t}");
    assert!(t.contains("MISMATCH    README.md") && t.contains("MISSING     data/shard_00.txt"), "{t}");
    // Refused input is exit 1: no --data-dir, an unreadable file, a record of another schema, an unknown subcommand.
    assert_eq!(bin(&["datasets", "verify", &fixture_path()]).output().unwrap().status.code(), Some(1));
    assert_eq!(bin(&["datasets", "show", "/no/such/sources.json"]).output().unwrap().status.code(), Some(1));
    let v2 = write(&d, "v2.json", &FIXTURE.replace("\"schema\": 1", "\"schema\": 2"));
    let o = bin(&["datasets", "show", &v2]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).contains("'schema' must be 1"), "{}", text(&o));
    assert_eq!(bin(&["datasets", "frob", &fixture_path()]).output().unwrap().status.code(), Some(1));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_unpinned_ref_is_a_loud_warning_in_plan_and_a_refusal_in_run_that_writes_nothing() {
    let d = scratch("unpinned");
    let j = write(&d, "job.yaml", &job("dataset: {ref: \"hf:gvlassis/ClimbMix\"}\n", ""));
    let plan = bin(&["plan", &j]).output().unwrap();
    let t = text(&plan);
    assert_eq!(plan.status.code(), Some(0), "{t}");
    assert!(t.contains("dataset hf:gvlassis/ClimbMix@UNPINNED") && t.contains("WARNING: hf:gvlassis/ClimbMix: no 'revision' pin"), "{t}");
    let out = d.join("out");
    let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    let t = text(&run);
    assert_eq!(run.status.code(), Some(2), "{t}");
    assert!(t.contains("REFUSED: hf:gvlassis/ClimbMix: no 'revision' pin") && t.contains("refusing to start"), "{t}");
    assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none(), "a refused run writes nothing");
    // A branch is not a pin: the spec refuses it at load, for plan as well.
    let b = write(&d, "branch.yaml", &job("dataset: {ref: \"hf:gvlassis/ClimbMix\", revision: main}\n", ""));
    let o = bin(&["plan", &b]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("not a 40-hex commit sha"), "{}", text(&o));
    // A job with no dataset block prints no dataset line at all.
    let none = write(&d, "none.yaml", &job("", ""));
    let o = bin(&["plan", &none]).output().unwrap();
    assert!(o.status.success() && !text(&o).contains("dataset "), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_verified_pin_runs_and_the_provenance_is_sealed_into_every_record() {
    let d = scratch("sealed");
    let readme = "{path: README.md, sha256: 7d8d8a31a033ef01763985a7b0538b1db1332e66f07fc028cfe01f503b6b67bd, size: 19}";
    let j = write(&d, "job.yaml", &job(&pinned_block(&fixture_path(), &format!(", files: [{readme}, data/shard_00.txt]")), ""));
    let plan = bin(&["plan", &j]).output().unwrap();
    assert_eq!(plan.status.code(), Some(0), "{}", text(&plan));
    assert!(text(&plan).contains(&format!("dataset hf:gvlassis/ClimbMix@{} for arm(s) grad, fold", &REV[..12])), "{}", text(&plan));
    let out = d.join("out");
    let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    assert_eq!(run.status.code(), Some(0), "{}", text(&run));
    let recs = load_records(&out).unwrap();
    assert_eq!(recs.len(), 2);
    for r in &recs {
        let p = r.dataset.as_ref().expect("the record names its dataset");
        assert_eq!((p.id.as_str(), p.revision.as_str(), p.source.as_deref()), ("hf:gvlassis/ClimbMix", REV, Some("huggingface")));
        assert_eq!(p.licence, Some(("odc-by".to_string(), "open".to_string())));
        assert_eq!(p.access.as_deref(), Some("gated=false auth_required=false"));
        assert_eq!(p.sources_sha256, Some(hex(&sha256(FIXTURE.as_bytes()))));
        assert_eq!(p.retrieved_at.as_deref(), Some("2026-10-28T12:00:00.000000Z"));
        assert_eq!(p.files_sha256.as_ref().map(String::len), Some(64));
        assert!(r.verify());
    }
    // Same dataset on both arms: report gives a ratio instead of a refusal.
    let rep = bin(&["report", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    assert!(rep.status.success() && !text(&rep).contains("different dataset revisions"), "{}", text(&rep));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_pin_that_contradicts_the_resolved_record_is_refused_by_plan_and_run() {
    let d = scratch("mismatch");
    let other = "c".repeat(40);
    let cases = [
        (
            format!("dataset: {{ref: \"hf:gvlassis/ClimbMix\", revision: \"{other}\", sources: \"{}\"}}\n", fixture_path()),
            "revision mismatch",
        ),
        (
            pinned_block(&fixture_path(), &format!(", files: [{{path: README.md, sha256: \"{}\"}}]", "0".repeat(64))),
            "sha256 mismatch for 'README.md'",
        ),
        (pinned_block(&fixture_path(), ", files: [{path: README.md, size: 99}]"), "size mismatch for 'README.md'"),
        (pinned_block(&fixture_path(), ", files: [missing.parquet]"), "'missing.parquet' is not in the resolved record"),
        (pinned_block("/no/such/sources.json", ""), "sources file /no/such/sources.json is unreadable"),
    ];
    for (n, (block, want)) in cases.iter().enumerate() {
        let j = write(&d, &format!("job{n}.yaml"), &job(block, ""));
        let out = d.join(format!("out{n}"));
        let plan = bin(&["plan", &j]).output().unwrap();
        assert_eq!(plan.status.code(), Some(2), "plan {want}: {}", text(&plan));
        assert!(text(&plan).contains(want), "{want}: {}", text(&plan));
        let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
        assert_eq!(run.status.code(), Some(2), "run {want}: {}", text(&run));
        assert!(text(&run).contains("REFUSED") && text(&run).contains(want), "{want}: {}", text(&run));
        assert!(!out.exists(), "nothing is written by a refused run");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_gated_dataset_needs_a_declared_token_name_that_is_set_and_the_value_never_appears() {
    let d = scratch("gated");
    let gated = write(&d, "gated.json", &FIXTURE.replace("\"gated\": false", "\"gated\": \"manual\""));
    let secret = "hf_SECRET_VALUE_MUST_NOT_APPEAR";
    // No token_env declared: refused outright.
    let j = write(&d, "a.yaml", &job(&pinned_block(&gated, ""), ""));
    let o = bin(&["plan", &j]).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("declares no 'token_env'"), "{}", text(&o));
    // Declared, unset: plan warns and exits 0, run refuses.
    let j = write(&d, "b.yaml", &job(&pinned_block(&gated, &format!(", token_env: {TOKEN_VAR}")), ""));
    let plan = bin(&["plan", &j]).output().unwrap();
    assert_eq!(plan.status.code(), Some(0), "{}", text(&plan));
    assert!(
        text(&plan)
            .contains(&format!("WARNING: hf:gvlassis/ClimbMix: access is gated=manual and the variable {TOKEN_VAR} is not set here")),
        "{}",
        text(&plan)
    );
    let out = d.join("out");
    let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    assert_eq!(run.status.code(), Some(2), "{}", text(&run));
    assert!(text(&run).contains("REFUSED") && !out.exists());
    // Declared and set: runs, and the value is in no output and no record.
    let ok = bin(&["run", &j, "--out", out.to_str().unwrap()]).env(TOKEN_VAR, secret).output().unwrap();
    assert_eq!(ok.status.code(), Some(0), "{}", text(&ok));
    assert!(!text(&ok).contains(secret));
    for e in std::fs::read_dir(&out).unwrap() {
        let body = std::fs::read(e.unwrap().path()).unwrap();
        assert!(!String::from_utf8_lossy(&body).contains(secret));
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_stale_record_warns_in_plan_and_run_and_never_refuses() {
    let d = scratch("stale");
    let old = write(&d, "old.json", &FIXTURE.replace("2026-10-28T12:00:00.000000Z", "2025-01-02T03:04:05.000000Z"));
    let block = format!("dataset: {{ref: \"hf:gvlassis/ClimbMix\", revision: \"{REV}\", sources: \"{old}\"}}\n");
    let j = write(&d, "job.yaml", &job(&block, ""));
    let plan = bin(&["plan", &j]).output().unwrap();
    assert_eq!(plan.status.code(), Some(0), "{}", text(&plan));
    assert!(text(&plan).contains("WARNING") && text(&plan).contains("days ago (limit 30 days)"), "{}", text(&plan));
    let out = d.join("out");
    let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    assert_eq!(run.status.code(), Some(0), "{}", text(&run));
    assert!(text(&run).contains("days ago (limit 30 days)"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn report_refuses_a_ratio_between_arms_that_read_different_revisions() {
    let d = scratch("compare");
    let other = format!("hf:gvlassis/ClimbMix\", revision: \"{}", "d".repeat(40));
    // Arm-level blocks: grad keeps the job's pin, fold names another revision (no sources file, so nothing contradicts it).
    let arm = format!("    dataset: {{ref: \"{other}\"}}\n");
    let j = write(
        &d,
        "job.yaml",
        &job(&pinned_block(&fixture_path(), ""), "")
            .replace("  - name: fold\n    kind: fold\n", &format!("  - name: fold\n    kind: fold\n{arm}")),
    );
    let out = d.join("out");
    let run = bin(&["run", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    assert_eq!(run.status.code(), Some(0), "{}", text(&run));
    let rep = bin(&["report", &j, "--out", out.to_str().unwrap()]).output().unwrap();
    let t = text(&rep);
    assert!(rep.status.success(), "{t}");
    assert!(t.contains("REFUSED") && t.contains("arms read different dataset revisions") && t.contains("no ratio reported"), "{t}");
    assert!(t.contains(&format!("@{}", "d".repeat(40))) && t.contains(&format!("@{REV}")), "both are printed: {t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_local_dataset_is_rehashed_by_run_and_refused_on_a_mismatch() {
    let d = scratch("local");
    let file = write(&d, "data.bin", "abc");
    let sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let good = write(&d, "good.yaml", &job(&format!("dataset: {{local: {{file: {file}, sha256: \"{sha}\"}}}}\n"), ""));
    let out = d.join("out");
    let ok = bin(&["run", &good, "--out", out.to_str().unwrap()]).output().unwrap();
    assert_eq!(ok.status.code(), Some(0), "{}", text(&ok));
    let recs = load_records(&out).unwrap();
    let p = recs[0].dataset.as_ref().unwrap();
    assert_eq!((p.id.clone(), p.revision.as_str(), p.source.as_deref()), (format!("local:{file}"), sha, Some("local")));
    let bad = write(&d, "bad.yaml", &job(&format!("dataset: {{local: {{file: {file}, sha256: \"{}\"}}}}\n", "0".repeat(64)), ""));
    let out2 = d.join("out2");
    let o = bin(&["run", &bad, "--out", out2.to_str().unwrap()]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("REFUSED") && text(&o).contains(&format!("sha256 is {sha}")), "{}", text(&o));
    // plan does not hash the file, so it does not refuse; a file that is not here is only noted by run.
    assert_eq!(bin(&["plan", &bad]).output().unwrap().status.code(), Some(0));
    let gone = write(&d, "gone.yaml", &job(&format!("dataset: {{local: {{file: {}/missing.bin, sha256: \"{sha}\"}}}}\n", d.display()), ""));
    let o = bin(&["run", &gone, "--out", d.join("out3").to_str().unwrap()]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("is not readable here"), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&d);
}

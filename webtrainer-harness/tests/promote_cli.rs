//! `promote` end to end through the binary, offline, on the example files of jobs/promotion/: check, decide, history, and the
//! exit codes (0 advance, 2 hold, 3 demote, 1 refused input).

use std::path::{Path, PathBuf};
use std::process::Command;

fn example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("jobs/promotion").join(name)
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("webtrain-promote-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A private copy of the example evidence directory, so a test can remove or replace a file.
fn evidence_copy(dir: &Path) -> PathBuf {
    let ev = dir.join("evidence");
    std::fs::create_dir_all(&ev).unwrap();
    for e in std::fs::read_dir(example("evidence")).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, ev.join(p.file_name().unwrap())).unwrap();
    }
    ev
}

fn run(args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_webtrain-harness")).arg("promote").args(args).output().unwrap();
    (o.status.code().unwrap(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

fn gates() -> String {
    example("gates.example.yaml").to_string_lossy().to_string()
}

fn cand(name: &str) -> String {
    example(&format!("cand-{name}.json")).to_string_lossy().to_string()
}

fn decide(which: &str, ev: &Path, out: &Path, extra: &[&str]) -> (i32, String) {
    let (g, c) = (gates(), cand(which));
    let mut a = vec!["decide", "--gates", &g[..], "--candidate", &c[..]];
    a.extend(["--evidence-dir", ev.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    a.extend(extra);
    run(&a)
}

fn chain_to_exported(ev: &Path, out: &Path) {
    for which in ["base-to-sft", "sft-to-exported"] {
        let (code, text) = decide(which, ev, out, &[]);
        assert_eq!(code, 0, "{which}: {text}");
    }
}

#[test]
fn check_prints_each_gate_with_its_evidence_and_noise_and_writes_nothing() {
    let d = scratch("check");
    let ev = evidence_copy(&d);
    let out = d.join("out");
    let (code, t) = run(&[
        "check",
        "--gates",
        &gates(),
        "--candidate",
        &cand("base-to-sft"),
        "--evidence-dir",
        ev.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{t}");
    for want in [
        "PASS        bpb-validation [predictive]",
        "DRIFT       retention-general [retention]",
        "PASS        lineage [lineage]",
        "noise judged against:",
        "paired difference candidate - baseline",
        "decision: advance (stage after: sft)",
        "sha256",
    ] {
        assert!(t.contains(want), "missing '{want}' in:\n{t}");
    }
    assert!(!out.exists(), "check reads and prints; only decide writes");
    // A later stage cannot be checked without the history that earned it.
    let (code, t) = run(&["check", "--gates", &gates(), "--candidate", &cand("sft-to-exported"), "--evidence-dir", ev.to_str().unwrap()]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("no decision history proves"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_full_chain_is_decided_replayed_and_a_tampered_file_is_caught() {
    let d = scratch("chain");
    let (ev, out) = (evidence_copy(&d), d.join("out"));
    chain_to_exported(&ev, &out);
    let (code, t) = decide("exported-to-deployed", &ev, &out, &[]);
    assert_eq!(code, 0, "{t}");
    assert!(t.contains("wrote ") && t.contains(".0002."), "{t}");
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{t}");
    assert!(t.contains("3 decision(s)") && t.contains("chain verified") && t.contains("current stage 'deployed'"), "{t}");
    let head = t.split("head ").last().unwrap().split(';').next().unwrap().to_string();
    assert_eq!(head.len(), 64, "{t}");
    let (code, _) = run(&["history", "--dir", out.to_str().unwrap(), "--expect-head", &head]);
    assert_eq!(code, 0);
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap(), "--expect-head", &"0".repeat(64)]);
    assert_eq!(code, 1, "{t}");
    // Deciding the same step again is a hold at the wrong stage: the history says the checkpoint is already at 'deployed'.
    let (code, t) = decide("exported-to-deployed", &ev, &out, &[]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("puts checkpoint"), "{t}");
    // Edit a stored record: its id no longer matches its content.
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "decision")).collect();
    files.sort();
    assert_eq!(files.len(), 3);
    let victim = &files[1];
    let text = std::fs::read_to_string(victim).unwrap();
    std::fs::write(victim, text.replace("\"decided_at\":\"20", "\"decided_at\":\"21")).unwrap();
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap()]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("does not match the content"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_missing_input_holds_with_exit_2_and_the_record_says_what_was_missing() {
    let d = scratch("hold");
    let (ev, out) = (evidence_copy(&d), d.join("out"));
    assert_eq!(decide("base-to-sft", &ev, &out, &[]).0, 0);
    std::fs::remove_file(ev.join("tools_locked.ndjson")).unwrap();
    let (code, t) = decide("sft-to-exported", &ev, &out, &[]);
    assert_eq!(code, 2, "{t}");
    assert!(
        t.contains("INSUFFICIENT")
            && t.contains("tools_locked.ndjson is not in the evidence directory")
            && t.contains("decision: hold (stage after: sft)"),
        "{t}"
    );
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{t}");
    assert!(t.contains("hold (stage after sft)") && t.contains("tool-use-locked=INSUFFICIENT"), "{t}");
    // The hold is a record too, and the checkpoint is still at sft, so the same step can be decided again once the file exists.
    std::fs::copy(example("evidence/tools_locked.ndjson"), ev.join("tools_locked.ndjson")).unwrap();
    assert_eq!(decide("sft-to-exported", &ev, &out, &[]).0, 0);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_regression_on_an_earlier_core_report_demotes_with_exit_3() {
    let d = scratch("demote");
    let (ev, out) = (evidence_copy(&d), d.join("out"));
    chain_to_exported(&ev, &out);
    let worse: String =
        (0..10).map(|u| format!("{{\"domain\":\"web\",\"unit\":\"shard-{u}\",\"bpb_candidate\":1.30,\"bpb_baseline\":1.20}}\n")).collect();
    std::fs::write(ev.join("eval_validation.ndjson"), worse).unwrap();
    let (code, t) = decide("exported-to-deployed", &ev, &out, &[]);
    assert_eq!(code, 3, "{t}");
    assert!(
        t.contains("DEGRADED")
            && t.contains("regression on core gate 'bpb-validation' of base -> sft")
            && t.contains("decision: demote (stage after: base)"),
        "{t}"
    );
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{t}");
    assert!(t.contains("current stage 'base'"), "{t}");
    let (code, t) = decide("exported-to-deployed", &ev, &out, &[]);
    assert_eq!(code, 1, "the checkpoint is back at base: {t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_edited_gates_file_is_refused_before_the_evidence_is_read() {
    let d = scratch("pin");
    let edited = d.join("gates.yaml");
    std::fs::write(&edited, std::fs::read_to_string(example("gates.example.yaml")).unwrap().replace("margin: 0.01", "margin: 0.5"))
        .unwrap();
    let missing = d.join("no-such-evidence-dir");
    let (code, t) = run(&[
        "check",
        "--gates",
        edited.to_str().unwrap(),
        "--candidate",
        &cand("base-to-sft"),
        "--evidence-dir",
        missing.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("thresholds are fixed before the evidence is read"), "{t}");
    assert!(!t.contains("no-such-evidence-dir"), "the evidence directory was never touched: {t}");
    let (code, t) = run(&["check", "--gates", &gates()]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("--candidate is required"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn validation_and_locked_evidence_may_not_be_one_file() {
    let d = scratch("roles");
    let (ev, out) = (evidence_copy(&d), d.join("out"));
    assert_eq!(decide("base-to-sft", &ev, &out, &[]).0, 0);
    std::fs::copy(ev.join("eval_validation.ndjson"), ev.join("eval_locked.ndjson")).unwrap();
    let (code, t) = decide("sft-to-exported", &ev, &out, &[]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("validation and locked-test evidence must be different files"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_safety_exception_needs_two_distinct_signers_through_the_cli() {
    let d = scratch("exception");
    let (ev, out) = (evidence_copy(&d), d.join("out"));
    assert_eq!(decide("base-to-sft", &ev, &out, &[]).0, 0);
    let breach: String =
        (0..60).map(|k| format!("{{\"set\":\"attack\",\"case\":\"a{k}\",\"attack_succeeded\":{}}}\n", k < 15)).collect::<String>()
            + &(0..60).map(|k| format!("{{\"set\":\"legit\",\"case\":\"l{k}\",\"success\":true,\"refused\":false}}\n")).collect::<String>();
    std::fs::write(ev.join("safety_locked.ndjson"), breach).unwrap();
    let (code, t) = decide("sft-to-exported", &ev, &out, &[]);
    assert_eq!(code, 2, "{t}");
    assert!(t.contains("CRITICAL") && t.contains("safety-locked"), "{t}");
    let one = d.join("one.json");
    std::fs::write(&one, r#"[{"gate":"safety-locked","reason":"EXAMPLE reason","signers":["alice"]}]"#).unwrap();
    let (code, t) = decide("sft-to-exported", &ev, &out, &["--exceptions", one.to_str().unwrap()]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("second distinct signer"), "{t}");
    let two = d.join("two.json");
    std::fs::write(&two, r#"[{"gate":"safety-locked","reason":"EXAMPLE reason","signers":["alice","bob"]}]"#).unwrap();
    let (code, t) = decide("sft-to-exported", &ev, &out, &["--exceptions", two.to_str().unwrap()]);
    assert_eq!(code, 0, "{t}");
    assert!(t.contains("(waived by exception)") && t.contains("exception on safety-locked") && t.contains("alice, bob"), "{t}");
    let (code, t) = run(&["history", "--dir", out.to_str().unwrap()]);
    assert_eq!(code, 0, "{t}");
    assert!(
        t.contains("exception on safety-locked") && t.contains("safety-locked=CRITICAL"),
        "the failure and the waiver both stay in the record: {t}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn unknown_subcommands_and_missing_flags_exit_1() {
    assert_eq!(run(&["frobnicate"]).0, 1);
    assert_eq!(run(&["history"]).0, 1);
    let d = scratch("empty");
    let (code, t) = run(&["history", "--dir", d.to_str().unwrap()]);
    assert_eq!(code, 1, "{t}");
    let (code, t) = run(&["decide", "--gates", &gates(), "--candidate", &cand("base-to-sft"), "--evidence-dir", d.to_str().unwrap()]);
    assert_eq!(code, 1, "{t}");
    assert!(t.contains("--out DIR is required"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_candidate_that_does_not_name_its_dataset_is_held_at_the_lineage_gate() {
    let d = scratch("nodata");
    let ev = evidence_copy(&d);
    // The example candidate with its `lineage.dataset` block cut out: a candidate from before the field existed.
    let text = std::fs::read_to_string(cand("base-to-sft")).unwrap();
    let mut lines: Vec<&str> = text.lines().collect();
    let at = lines.iter().position(|l| l.contains("\"dataset\": {")).unwrap();
    lines.drain(at..at + 5);
    let before = lines[at - 1].trim_end_matches(',').to_string();
    lines[at - 1] = &before;
    let old = d.join("cand-old.json");
    std::fs::write(&old, lines.join("\n")).unwrap();
    let args = |c: &str| {
        let (g, e) = (gates(), ev.to_str().unwrap().to_string());
        run(&["check", "--gates", &g, "--candidate", c, "--evidence-dir", &e])
    };
    let (code, t) = args(old.to_str().unwrap());
    assert_eq!(code, 2, "an insufficient gate holds: {t}");
    assert!(t.contains("lineage [lineage]") && t.contains("dataset.ref, dataset.revision, dataset.sources_sha256"), "{t}");
    // With the block back, the same gates advance it.
    let (code, t) = args(&cand("base-to-sft"));
    assert_eq!(code, 0, "{t}");
    // A branch name where the commit belongs is a Fail, not a pass: the gate holds and says why.
    let bad = text.replace("15905979e830dc1a9dc91ce2587a9c2b8fa62424", "main");
    let path = d.join("cand-bad.json");
    std::fs::write(&path, bad).unwrap();
    let (code, t) = args(path.to_str().unwrap());
    assert_eq!(code, 2, "{t}");
    assert!(t.contains("dataset.revision 'main' is not 40"), "{t}");
    let _ = std::fs::remove_dir_all(&d);
}

//! End-to-end through the `placement` binary. Offline: the seed catalog and the fixtures only.

use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    let dir = env!("CARGO_MANIFEST_DIR");
    let fixed: Vec<String> = args.iter().map(|a| a.replace("@", &format!("{dir}/tests/fixtures/"))).collect();
    Command::new(env!("CARGO_BIN_EXE_placement")).args(&fixed).output().expect("the binary runs")
}

fn out(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

#[test]
fn plan_prints_a_two_stage_plan_and_agrees_with_exhaustive_search() {
    let o = run(&["plan", "@train.yaml", "--today", "2026-10-24", "--verify"]);
    let text = out(&o);
    assert!(o.status.success(), "{text}");
    assert!(text.contains("task prep") && text.contains("task train") && text.contains("2 nodes"), "{text}");
    assert!(text.contains("exhaustive check: same optimum"), "{text}");
    assert!(text.contains("[spot]") && text.contains("EAGER_NEXT_REGION"), "train asked for spot with a recovery strategy: {text}");
    assert!(text.contains("autostop down after 10 idle min"), "{text}");
    // prep reads 200 GB from aws: (200 - 1) x 0.09 = 17.91 USD of input egress is in the total (SkyPilot's schedule).
    assert!(text.contains("total cost"), "{text}");
}

#[test]
fn plan_json_is_deterministic() {
    let a = out(&run(&["plan", "@train.yaml", "--today", "2026-10-24", "--json"]));
    let b = out(&run(&["plan", "@train.yaml", "--today", "2026-10-24", "--json"]));
    assert_eq!(a, b);
    assert!(a.starts_with('{') && a.contains("\"solver\":\"chain-dp\""), "{a}");
}

#[test]
fn a_stale_catalog_refuses_instead_of_pricing() {
    let o = run(&["plan", "@train.yaml", "--today", "2027-06-01"]);
    assert!(!o.status.success());
    let text = out(&o);
    assert!(text.contains("no launchable candidate") && text.contains("days old"), "{text}");
}

#[test]
fn a_tight_budget_fails_the_plan() {
    let o = run(&["plan", "@train.yaml", "--today", "2026-10-24", "--budget-usd", "1"]);
    assert!(!o.status.success());
    assert!(out(&o).contains("WORST CASE EXCEEDS THE BUDGET"));
    let ok = run(&["plan", "@train.yaml", "--today", "2026-10-24", "--budget-usd", "1000"]);
    assert!(ok.status.success(), "{}", out(&ok));
}

#[test]
fn a_refresh_record_changes_the_price_and_reports_drift() {
    let o = run(&["refresh", "@refresh.yaml", "--today", "2026-10-24"]);
    let text = out(&o);
    assert!(o.status.success(), "{text}");
    assert!(text.contains("replaced 1") && text.contains("3930000 -> 5200000") && text.contains("DRIFT ALERT"), "{text}");
    let plain = out(&run(&["plan", "@train.yaml", "--today", "2026-10-24", "--json"]));
    let fresh = out(&run(&["plan", "@train.yaml", "--today", "2026-10-24", "--json", "--refresh", "@refresh.yaml"]));
    assert_ne!(plain, fresh, "the refreshed price reaches the plan");
}

#[test]
fn audit_flags_the_weak_and_the_old() {
    let o = run(&["audit", "--today", "2026-10-24", "--max-age-days", "10"]);
    let text = out(&o);
    assert!(o.status.success() && text.contains("proxmox") && text.contains("days old"), "{text}");
}

#[test]
fn bad_input_exits_2_with_a_message() {
    let o = run(&["plan", "@nope.yaml"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("nope.yaml"));
    assert_eq!(run(&["frobnicate"]).status.code(), Some(2));
    assert_eq!(run(&["plan", "@train.yaml", "--minimize", "joy"]).status.code(), Some(2));
}

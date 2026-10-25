//! End-to-end: the energy-bracket binary runs a command, passes its exit code through and prints one PTYK_ENERGY line.

use cost_estimate::wire::{parse_json, TermExt};
use std::process::Command;

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_energy-bracket")).args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn prints_a_parseable_energy_line_and_passes_exit_code_through() {
    let (code, out) = run(&["--", "sh", "-c", "echo PTYK_METRICS {}; exit 3"]);
    assert_eq!(code, 3);
    let last = out.lines().last().unwrap();
    assert!(out.lines().next().unwrap().starts_with("PTYK_METRICS"));
    let json = last.strip_prefix("PTYK_ENERGY ").expect("last line is the energy line");
    let t = parse_json(json).unwrap();
    assert_eq!(t.get("schema").and_then(|v| v.as_f64()), Some(1.0));
    let method = t.get("method").and_then(|v| v.as_str()).unwrap();
    // Hardware-optional: with no readable device the method is "none" and the reasons are in notes.
    if method == "none" {
        assert!(!t.get("notes").and_then(|v| v.as_arr()).unwrap().is_empty());
        assert_eq!(t.get("coverage").and_then(|v| v.as_arr()).unwrap().len(), 0);
    }
    assert!(t.get("window").and_then(|w| w.get("wall_s")).and_then(|v| v.as_f64()).unwrap() >= 0.0);
}

#[test]
fn json_flag_drops_the_prefix_and_bad_usage_exits_2() {
    let (code, out) = run(&["--json", "--", "true"]);
    assert_eq!(code, 0);
    assert!(out.trim().starts_with('{'));
    assert_eq!(run(&[]).0, 2);
    assert_eq!(run(&["--poll-ms", "0", "--", "true"]).0, 2);
    assert_eq!(run(&["--", "definitely-not-a-command-xyz"]).0, 127);
}

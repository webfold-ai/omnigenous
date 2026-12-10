//! The thin CLI over the library: validate a pipeline, derive a step's job, run it, gate a PR.
//!
//! ```text
//! webtrainer-pipeline validate <pipeline.yaml>
//! webtrainer-pipeline spec <pipeline.yaml> --step <name> [--root DIR] [--commit SHA] [--repo-url URL]
//! webtrainer-pipeline run <pipeline.yaml> --record DIR [--root DIR] [--commit SHA]
//! webtrainer-pipeline gate <webfold-ml.yaml> <base.json> <head.json>
//! ```
//!
//! `run` uses the local process executor (the command runs on this host) and the iotadb-backed
//! record; a real deployment submits to roadrunner instead. `gate` prints the PR comment and exits
//! with the gate's verdict (1 when a blocking eval regressed).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use webtrainer_pipeline::mlgate::{compare, render_comment, MetricSet, MlGate};
use webtrainer_pipeline::pipeline::Pipeline;
use webtrainer_pipeline::record::{fingerprints, IotadbSink};
use webtrainer_pipeline::run::{run_pipeline, ProcessExecutor};
use webtrainer_pipeline::submit::{RunSpec, Source, TrustClass};
use webtrainer_pipeline::DevEnvironment;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("validate") => validate(args.get(1).map(String::as_str)),
        Some("spec") => spec(&args),
        Some("run") => run(&args),
        Some("gate") => gate(&args),
        Some("--help" | "-h" | "help") | None => {
            println!("{}", std::fs::read_to_string("webtrainer-pipeline/README.md").unwrap_or_else(|_| usage().to_string()));
            0
        }
        Some(other) => {
            eprintln!("webtrainer-pipeline: unknown command '{other}'\n{}", usage());
            2
        }
    };
    std::process::exit(code);
}

fn usage() -> &'static str {
    "usage: webtrainer-pipeline <validate|spec|run|gate> ..."
}

fn fail(message: impl std::fmt::Display) -> i32 {
    eprintln!("webtrainer-pipeline: {message}");
    1
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The first positional after the subcommand, skipping flag values.
fn positional(args: &[String], n: usize) -> Option<&str> {
    let mut seen = 0usize;
    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        if a.starts_with("--") {
            i += 2;
            continue;
        }
        if seen == n {
            return Some(a);
        }
        seen += 1;
        i += 1;
    }
    None
}

fn load_pipeline(path: &str) -> Result<Pipeline, i32> {
    Pipeline::from_path(Path::new(path)).map_err(fail)
}

fn validate(path: Option<&str>) -> i32 {
    let Some(path) = path else { return fail("validate: missing <pipeline.yaml>") };
    match load_pipeline(path) {
        Ok(p) => {
            println!("pipeline: {} ({})", p.name, p.digest());
            println!("steps: {}", p.steps.len());
            for &i in &p.order {
                println!("  {} ({})", p.steps[i].name, p.steps[i].image);
            }
            for (kind, name, digest) in p.external_inputs() {
                println!("  input {}:{} {}", kind.as_str(), name, digest);
            }
            0
        }
        Err(code) => code,
    }
}

fn environment(root: &str, commit: Option<&str>) -> Result<DevEnvironment, i32> {
    DevEnvironment::discover_at(Path::new(root), commit.map(str::to_string)).map_err(fail)
}

fn spec(args: &[String]) -> i32 {
    let Some(path) = positional(args, 0) else { return fail("spec: missing <pipeline.yaml>") };
    let Some(step_name) = flag(args, "--step") else { return fail("spec: missing --step <name>") };
    let root = flag(args, "--root").unwrap_or(".");
    let commit = flag(args, "--commit");
    let repo_url = flag(args, "--repo-url");
    let p = match load_pipeline(path) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let Some(step) = p.step(step_name) else { return fail(format!("spec: no step '{step_name}'")) };
    let env = match environment(root, commit) {
        Ok(e) => e,
        Err(code) => return code,
    };
    let fps = fingerprints(&p, &env);
    let source = repo_url.map(|url| Source::new(url, commit.unwrap_or_default()));
    let run = RunSpec::derive(&p, step, &env, &fps, source, TrustClass::Trusted);
    match run.job.to_json() {
        Ok(json) => {
            println!("{json}");
            0
        }
        Err(e) => fail(e),
    }
}

fn run(args: &[String]) -> i32 {
    let Some(path) = positional(args, 0) else { return fail("run: missing <pipeline.yaml>") };
    let Some(record_dir) = flag(args, "--record") else { return fail("run: missing --record <dir>") };
    let root = flag(args, "--root").unwrap_or(".");
    let commit = flag(args, "--commit");
    let p = match load_pipeline(path) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let env = match environment(root, commit) {
        Ok(e) => e,
        Err(code) => return code,
    };
    let mut sink = match IotadbSink::open(Path::new(record_dir)) {
        Ok(s) => s,
        Err(e) => return fail(format!("run: record: {e}")),
    };
    let executor = ProcessExecutor { cwd: PathBuf::from(root) };
    match run_pipeline(&p, &env, None, &executor, &mut sink) {
        Ok(report) => {
            println!("pipeline {} {}: {} executed, {} skipped", report.pipeline, report.digest, report.executed, report.skipped);
            for s in &report.steps {
                println!("  {} {} {:?}", s.step, &s.fingerprint[..s.fingerprint.len().min(12)], s.status);
            }
            if let Err(e) = sink.seal() {
                return fail(format!("run: seal: {e}"));
            }
            0
        }
        Err(e) => fail(e),
    }
}

/// Read a metric set from a JSON file: `{"fingerprint": "...", "metrics": {"name": 1.0}}`.
fn read_metric_set(path: &Path) -> Result<MetricSet, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let fingerprint = value.get("fingerprint").and_then(|v| v.as_str()).map(str::to_string);
    let map = value.get("metrics").and_then(|v| v.as_object()).ok_or_else(|| format!("{}: missing 'metrics' object", path.display()))?;
    let mut metrics = BTreeMap::new();
    for (k, v) in map {
        let n = v.as_f64().ok_or_else(|| format!("{}: metric '{k}' is not a number", path.display()))?;
        metrics.insert(k.clone(), n);
    }
    Ok(MetricSet { values: metrics, fingerprint })
}

fn gate(args: &[String]) -> i32 {
    let (Some(gate_path), Some(base_path), Some(head_path)) = (positional(args, 0), positional(args, 1), positional(args, 2)) else {
        return fail("gate: usage: gate <webfold-ml.yaml> <base.json> <head.json>");
    };
    let gate = match MlGate::from_path(Path::new(gate_path)) {
        Ok(g) => g,
        Err(e) => return fail(e),
    };
    let base = match read_metric_set(Path::new(base_path)) {
        Ok(b) => b,
        Err(e) => return fail(e),
    };
    let head = match read_metric_set(Path::new(head_path)) {
        Ok(h) => h,
        Err(e) => return fail(e),
    };
    let comparison = compare(&gate, &base, &head);
    println!("{}", render_comment(&gate, &base, &head, &comparison));
    comparison.exit_code()
}

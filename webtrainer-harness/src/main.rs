//! webtrain-harness: plan, run, report, envelope.
//!
//!   webtrain-harness plan     JOB.yaml [--prices FILE] [--out DIR]
//!   webtrain-harness run      JOB.yaml --out DIR [--prices FILE] [--arm NAME]... [--yes]
//!   webtrain-harness report   JOB.yaml --out DIR
//!   webtrain-harness envelope JOB.yaml --tenant T --deployment-ref R --destination NAME --endpoint URL
//!                             --credentials-ref REF        (signs when PTYK_SAGA_KEY is set)
//!
//! Exit codes: 0 ok, 2 refused or invalid input, 3 needs --yes to spend on a paid cloud, 4 budget exhausted mid-run.

use std::path::Path;
use std::time::SystemTime;
use webtrain_harness::costmodel::{self, SAFETY_FACTOR};
use webtrain_harness::hash::{hex, sha256};
use webtrain_harness::pricing::PriceBook;
use webtrain_harness::record::{self, rfc3339_micros, RunRecord};
use webtrain_harness::saga::{self, Destination};
use webtrain_harness::spec::{load_job, Job};
use webtrain_harness::term::{canonical, TermExt};
use webtrain_harness::{runner, Res};

struct Args {
    pos: Vec<String>,
    flags: Vec<(String, String)>,
    switches: Vec<String>,
}

impl Args {
    fn parse(raw: &[String], switch_names: &[&str]) -> Res<Args> {
        let (mut pos, mut flags, mut switches) = (Vec::new(), Vec::new(), Vec::new());
        let mut it = raw.iter();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                if switch_names.contains(&name) {
                    switches.push(name.to_string());
                } else {
                    let v = it.next().ok_or(format!("--{name} needs a value"))?;
                    flags.push((name.to_string(), v.clone()));
                }
            } else {
                pos.push(a.clone());
            }
        }
        Ok(Args { pos, flags, switches })
    }
    fn one(&self, name: &str) -> Option<&str> {
        self.flags.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    fn all(&self, name: &str) -> Vec<&str> {
        self.flags.iter().filter(|(k, _)| k == name).map(|(_, v)| v.as_str()).collect()
    }
    fn need(&self, name: &str) -> Res<&str> {
        self.one(name).ok_or(format!("--{name} is required"))
    }
    fn has(&self, name: &str) -> bool {
        self.switches.iter().any(|s| s == name)
    }
    fn spec(&self) -> Res<&str> {
        self.pos.first().map(String::as_str).ok_or_else(|| "a job file is required".to_string())
    }
}

fn spent(out: &Path) -> Res<f64> {
    if !out.exists() {
        return Ok(0.0);
    }
    Ok(record::load_records(out)?.iter().filter_map(|r| r.usd_metered).sum())
}

fn cmd_plan(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let prices = PriceBook::from_file(a.one("prices"))?;
    let est = costmodel::estimate_job(&job, &prices);
    println!("job: {}   budget: ${:.2}   safety factor: {SAFETY_FACTOR}", job.name, job.budget_usd);
    println!("{:<18}{:<10}{:>5}{:>10}{:>10}{:>10}{:>10}", "arm", "kind", "runs", "sec/run", "billed s", "$/run", "$ total");
    for e in &est.arms {
        let kind = job.arms.iter().find(|x| x.name == e.arm).map_or("", |x| x.kind.name());
        let f = |v: Option<f64>| v.map_or("unpriced".to_string(), |x| format!("{x:.4}"));
        println!("{:<18}{:<10}{:>5}{:>10.1}{:>10.1}{:>10}{:>10}", e.arm, kind, e.runs, e.run_seconds, e.billed_seconds, f(e.usd_per_run), f(e.usd_total));
        for n in &e.notes {
            println!("    - {n}");
        }
    }
    let already = a.one("out").map_or(Ok(0.0), |o| spent(Path::new(o)))?;
    match costmodel::check_budget(&job, &prices, already, SAFETY_FACTOR) {
        Ok(e) => {
            println!("\nestimate ${:.2}; within budget after the safety factor", e.usd_total.unwrap_or(0.0));
            Ok(0)
        }
        Err(e) => {
            println!("\nNOT STARTABLE: {e}");
            Ok(2)
        }
    }
}

fn execute(job: &Job, arm_name: &str, seed: i64, prices: &PriceBook, cwd: &Path) -> Res<(RunRecord, String)> {
    let arm = job.arms.iter().find(|x| x.name == arm_name).ok_or("unknown arm")?;
    let started_at = rfc3339_micros(SystemTime::now());
    let res = runner::run(arm, seed, cwd)?;
    let rate = costmodel::arm_rate(arm, prices);
    let (git_sha, git_dirty) = record::git_info(cwd);
    let log = format!("{}\n--- stderr ---\n{}", res.stdout, res.stderr);
    let rec = RunRecord {
        job: job.name.clone(),
        arm: arm.name.clone(),
        kind: arm.kind.name().to_string(),
        seed,
        provider: arm.provider.name().to_string(),
        cloud: arm.cloud.clone(),
        profile: arm.hardware.profile.name().to_string(),
        gpu: arm.hardware.gpu.clone(),
        gpu_count: i64::from(arm.hardware.count),
        command: res.argv.clone(),
        git_sha,
        git_dirty,
        started_at,
        exit_code: res.exit_code,
        in_container_s: res.seconds,
        client_elapsed_s: res.seconds,
        usd_metered: costmodel::metered_usd(&rate, res.seconds),
        usd_per_s: rate.usd_per_s,
        startup_s: rate.startup_s,
        idle_s: rate.idle_s,
        rate_source: rate.source.clone(),
        metrics: record::parse_metrics(&res.stdout),
        log_sha256: String::new(),
        id: String::new(),
    }
    .seal(&log);
    Ok((rec, log))
}

fn cmd_run(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let prices = PriceBook::from_file(a.one("prices"))?;
    let out = Path::new(a.need("out")?);
    let chosen = a.all("arm");
    let arms: Vec<_> = job.arms.iter().filter(|x| chosen.is_empty() || chosen.contains(&x.name.as_str())).cloned().collect();
    if arms.is_empty() {
        return Err(format!("no arm matches {chosen:?}"));
    }
    let sub = Job { arms, ..job.clone() };
    let est = match costmodel::check_budget(&sub, &prices, spent(out)?, SAFETY_FACTOR) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("refusing to start: {e}");
            return Ok(2);
        }
    };
    let paid: Vec<&str> = sub.arms.iter().filter(|x| x.cloud != "local").map(|x| x.name.as_str()).collect();
    if !paid.is_empty() && !a.has("yes") {
        println!("arm(s) {paid:?} run on a paid cloud; estimate ${:.2}. Re-run with --yes to spend it.", est.usd_total.unwrap_or(0.0));
        return Ok(3);
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    for arm in &sub.arms {
        for &seed in &arm.seeds {
            if spent(out)? >= job.budget_usd {
                eprintln!("budget exhausted; stopping");
                return Ok(4);
            }
            let (rec, log) = execute(&job, &arm.name, seed, &prices, &cwd)?;
            let path = record::write_record(out, &rec, &log)?;
            println!(
                "{} seed {seed}: exit {}  {:.1}s  ${}  -> {}",
                arm.name,
                rec.exit_code,
                rec.in_container_s,
                rec.usd_metered.map_or("n/a".to_string(), |u| format!("{u:.4}")),
                path.file_name().and_then(|n| n.to_str()).unwrap_or("")
            );
            if rec.exit_code != 0 {
                eprintln!("  arm failed; see the .log beside the record");
            }
        }
    }
    Ok(0)
}

fn cmd_report(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let recs = record::load_records(Path::new(a.need("out")?))?;
    print!("{}", costmodel::render_report(&job, &costmodel::compare(&job, &recs)));
    Ok(0)
}

fn cmd_envelope(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let now = rfc3339_micros(SystemTime::now());
    let saga_id = format!("ptyk-{}", &hex(&sha256(format!("{}{now}", job.name).as_bytes()))[..16]);
    let dest = Destination { name: a.need("destination")?, endpoint: a.need("endpoint")?, credentials_ref: a.need("credentials-ref")? };
    let wire = saga::to_saga_wire(&job, &saga_id, a.need("tenant")?, a.need("deployment-ref")?, &dest);
    match std::env::var("PTYK_SAGA_KEY") {
        Ok(k) if !k.is_empty() => println!("{}", canonical(&saga::sign_envelope(k.as_bytes(), wire)?)),
        _ => println!("{}", canonical(&webtrain_harness::term::obj().with("unsigned", webtrain_harness::term::b(true)).with("saga", wire))),
    }
    Ok(0)
}

fn real_main(raw: Vec<String>) -> Res<i32> {
    let (cmd, rest) = raw.split_first().ok_or("usage: webtrain-harness plan|run|report|envelope JOB.yaml [flags]; see the doc comment in src/main.rs")?;
    let a = Args::parse(rest, &["yes"])?;
    match cmd.as_str() {
        "plan" => cmd_plan(&a),
        "run" => cmd_run(&a),
        "report" => cmd_report(&a),
        "envelope" => cmd_envelope(&a),
        other => Err(format!("unknown command '{other}'")),
    }
}

fn main() {
    let code = match real_main(std::env::args().skip(1).collect()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    };
    std::process::exit(code);
}

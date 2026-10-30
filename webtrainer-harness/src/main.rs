//! webtrain-harness: plan, run, report, calibrate|laws|energy|monitor|promote|datasets|envelope|export-mlflow JOB, laws, energy, monitor, envelope.
//!
//!   webtrain-harness plan      JOB.yaml [--prices FILE]... [--out DIR] [--allow-unverified] [--max-price-age-days N] [--explain]
//!   webtrain-harness run       JOB.yaml --out DIR [--prices FILE]... [--arm NAME]... [--yes] [--allow-unverified]
//!                              [--max-price-age-days N]
//!   webtrain-harness report    JOB.yaml --out DIR
//!   webtrain-harness calibrate DIR [--min-n N]
//!   webtrain-harness laws      scaling|energy (--points W:S,... | --log FILE | --records DIR [--job NAME]) [--serial S] [--watts-per-worker W]
//!                              [--base-watts W] [--pue X] [--usd-per-worker-hour D] [--fixed-usd-per-hour D] [--extend W,...]
//!   webtrain-harness laws      jevons DIR [--period day|month] [--per-metric NAME]
//!   webtrain-harness laws      planning DIR [--spec JOB.yaml]
//!   webtrain-harness laws      path JOB.yaml [--workers P]
//!   webtrain-harness energy    probe          (which energy sources work on this host; local and ssh arms are bracketed by them on their own)
//!   webtrain-harness monitor   check --records DIR [--baseline FILE] [--router-trace FILE] [--spec JOB.yaml] [--manifest FILE]
//!                              [--promotions FILE] [--max-share X] [--max-gini X] [--coordinator-share X] [--out DIR] [--strict]
//!   webtrain-harness monitor   baseline --records DIR --out FILE [--manifest FILE] [--spec JOB.yaml]
//!   webtrain-harness monitor   export --records DIR --format prometheus|otlp-json|usage [--tenant T]
//!   webtrain-harness promote   check|decide --gates gates.yaml --candidate cand.json --evidence-dir DIR [--out DIR] [--exceptions FILE]
//!   webtrain-harness promote   history --dir DIR [--checkpoint NAME] [--expect-head ID]
//!   webtrain-harness datasets  show SOURCES.json
//!   webtrain-harness datasets  verify SOURCES.json --data-dir DIR     (local only: re-hashes the files the record names)
//!   webtrain-harness export-mlflow --out DIR --tracking-uri http://HOST:PORT [--experiment NAME] [--token-env VAR]
//!   webtrain-harness envelope  JOB.yaml --tenant T --deployment-ref R --destination NAME --endpoint URL
//!                              --credentials-ref REF        (signs when PTYK_SAGA_KEY is set)
//!                              [--customer-id UUID] [--service-plan-id UUID] [--provider-account-id UUID]
//!                              [--authz-decision-id ID [--authz-obligations JSON_ARRAY]]
//!
//! Exit codes: 0 ok, 2 refused or invalid input, 3 needs --yes to spend on a paid cloud, 4 budget exhausted mid-run.
//! `monitor` has its own (docs/MONITOR.md): check exits 0 quiet, 2 an alarm fired, 3 only insufficient evidence under --strict, 1 unreadable input.
//! `promote` has its own (docs/PROMOTION.md): check and decide exit 0 advance, 2 hold, 3 demote, 1 refused input.
//! `datasets` the same (docs/DATASETS.md): verify exits 0 all files match, 2 a file is missing or wrong, 1 refused input. `plan` exits 2 when a dataset pin contradicts its sources.json; `run` also refuses an unpinned ref.

use compute_catalog::Gate;
use cost_estimate::{Minor, Money};
use std::path::Path;
use std::time::SystemTime;
use webtrain_harness::calibrate;
use webtrain_harness::costmodel::{self, safety_milli, GuardPolicy, SAFETY_FACTOR};
use webtrain_harness::dataset::{self, DatasetProv};
use webtrain_harness::hash::{hex, sha256};
use webtrain_harness::laws;
use webtrain_harness::mlflow;
use webtrain_harness::monitor;
use webtrain_harness::pricing::{today_utc, PriceBook};
use webtrain_harness::promote;
use webtrain_harness::record::{self, operation_id, rfc3339_micros, GitRef, Prediction, RunRecord};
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

fn prices_from(a: &Args) -> Res<PriceBook> {
    let files = a.all("prices");
    if files.is_empty() {
        Ok(PriceBook::default())
    } else {
        PriceBook::from_files(&files)
    }
}

fn policy_from(a: &Args) -> Res<GuardPolicy> {
    let max_age = match a.one("max-price-age-days") {
        Some(v) => v.parse::<i64>().ok().filter(|d| *d >= 0).ok_or("--max-price-age-days: expected a whole number of days >= 0")?,
        None => compute_catalog::gate::DEFAULT_MAX_AGE_DAYS,
    };
    Ok(GuardPolicy {
        safety_milli: safety_milli(SAFETY_FACTOR),
        gate: Gate { allow_unverified: a.has("allow-unverified"), today: Some(today_utc()), max_age_days: max_age },
    })
}

/// Money already spent in this output directory, in the job's asset. Records in another asset are not added (no FX).
fn spent(out: &Path, job: &Job) -> Res<Minor> {
    if !out.exists() {
        return Ok(Minor::ZERO);
    }
    let mut total = Minor::ZERO;
    for r in record::load_records(out)? {
        if let Some(m) = r.metered_money().filter(|m| m.asset == job.budget.asset) {
            total = total.checked_add(m.amount).ok_or("spend overflow")?;
        }
    }
    Ok(total)
}

fn dollars(m: Option<Minor>, asset: &cost_estimate::Asset) -> String {
    m.map_or("unpriced".to_string(), |x| format!("{:.4}", x.to_f64_lossy() / asset.unit_f64()))
}

fn cmd_plan(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let prices = prices_from(a)?;
    let policy = policy_from(a)?;
    let est = costmodel::estimate_job(&job, &prices);
    let asset = &job.budget.asset;
    let data = dataset::check_job(&job, false);
    println!(
        "job: {}   budget: {:.2} {}   fallback safety factor: {SAFETY_FACTOR}   prices checked {} (limit {} days)",
        job.name,
        job.budget_units(),
        asset.label(),
        policy.gate.today.as_deref().unwrap_or("?"),
        policy.gate.max_age_days
    );
    for l in &data.lines {
        println!("{l}");
    }
    println!(
        "{:<18}{:<10}{:<11}{:>5}{:>9}{:>10}{:>10}{:>10}{:>11}  fidelity",
        "arm", "kind", "substrate", "runs", "wall s", "$/run", "lo", "hi", "bound all"
    );
    for e in &est.arms {
        let kind = job.arms.iter().find(|x| x.name == e.arm).map_or("", |x| x.kind.name());
        let c = e.estimate.cost.as_ref();
        let bound = costmodel::arm_bound(e, policy.safety_milli);
        println!(
            "{:<18}{:<10}{:<11}{:>5}{:>9.1}{:>10}{:>10}{:>10}{:>11}  {}{}",
            e.arm,
            kind,
            e.estimate.subject.substrate.as_deref().unwrap_or("-"),
            e.runs,
            e.billed_seconds,
            dollars(c.map(|c| c.p50), asset),
            dollars(c.map(|c| c.lo), asset),
            dollars(c.map(|c| c.hi), asset),
            dollars(bound, asset),
            e.estimate.provenance.fidelity.label(),
            if e.estimate.tainted() { "  SYNTHETIC" } else { "" }
        );
        for n in &e.notes {
            println!("    - {n}");
        }
    }
    let already = a.one("out").map_or(Ok(Minor::ZERO), |o| spent(Path::new(o), &job))?;
    for arm in &job.arms {
        let sections = costmodel::compare_substrates(arm, &job, &prices, &policy);
        print!("{}", costmodel::render_comparison(&sections, &job, a.has("explain")));
    }
    match costmodel::check_budget_with(&job, &prices, already, &policy) {
        Ok(e) => {
            println!(
                "\nestimate {} {}; worst case within budget after the bound",
                dollars(e.cost_total.as_ref().map(|c| c.p50), asset),
                asset.code()
            );
            Ok(if data.refused { 2 } else { 0 })
        }
        Err(e) => {
            println!("\nNOT STARTABLE: {e}");
            Ok(2)
        }
    }
}

fn execute(
    job: &Job,
    arm_name: &str,
    seed: i64,
    prices: &PriceBook,
    cwd: &Path,
    out: &Path,
    prediction_est: &cost_estimate::Estimate,
    dataset: Option<&DatasetProv>,
) -> Res<(RunRecord, String)> {
    let arm = job.arms.iter().find(|x| x.name == arm_name).ok_or("unknown arm")?;
    let (git_sha, git_dirty) = record::git_info(cwd);
    let expanded = runner::expand(&arm.command, seed, &|k| std::env::var(k).ok());
    // Captured before the run, so an input digest is of the file the run was given.
    let env = record::capture_env(&expanded);
    let op = operation_id(&job.name, &arm.name, seed, git_sha.as_deref());
    // Freeze the prediction BEFORE the arm starts: written to disk first, then embedded in the sealed record.
    let prediction = Prediction { estimate: prediction_est.clone(), frozen_at: rfc3339_micros(SystemTime::now()) };
    record::write_prediction(out, &arm.name, seed, &op, &prediction)?;
    let started_at = rfc3339_micros(SystemTime::now());
    let (res, energy) = runner::run_metered(arm, seed, cwd)?;
    for n in &energy.notes {
        eprintln!("energy: {n}");
    }
    let metered = costmodel::meter_arm(arm, prices, res.seconds, energy.record.as_ref());
    let phase = |p: cost_estimate::Phase| metered.phases.iter().find(|x| x.phase == p).map_or(0.0, |x| x.seconds);
    let log = format!("{}\n--- stderr ---\n{}", res.stdout, res.stderr);
    let mut rec = RunRecord::v2(&job.name, &arm.name, arm.kind.name(), seed);
    for (k, v) in env {
        rec.set_env(&k, v);
    }
    if let Some(h) = &job.quality.heldout {
        for (k, v) in h.env_pairs() {
            rec.set_env(&k, v);
        }
    }
    rec.provider = arm.provider.name().to_string();
    rec.cloud = arm.cloud.clone();
    rec.profile = arm.hardware.profile.name().to_string();
    rec.gpu = arm.hardware.gpu.clone();
    rec.gpu_count = i64::from(arm.hardware.count);
    rec.command = res.argv.clone();
    if git_sha.is_some() || git_dirty.is_some() {
        rec.git = vec![GitRef { repo: ".".into(), sha: git_sha, dirty: git_dirty }];
    }
    rec.started_at = started_at;
    rec.exit_code = res.exit_code;
    rec.in_container_s = res.seconds;
    rec.client_elapsed_s = res.seconds;
    rec.startup_s = phase(cost_estimate::Phase::Startup);
    rec.idle_s = phase(cost_estimate::Phase::Idle);
    rec.rate_source = metered.provenance.rates.iter().map(|r| r.source.clone()).collect::<Vec<_>>().join("; ");
    rec.rate_ids = metered.provenance.rates.iter().map(|r| r.rate_id.clone()).collect();
    rec.metrics = record::parse_metrics(&res.stdout);
    rec.operation_id = Some(op);
    rec.substrate = metered.subject.substrate.clone();
    rec.prediction = Some(prediction);
    rec.dataset = dataset.cloned();
    rec.energy = energy.record;
    if let Some(k) = energy.kind {
        rec.set_env("energy_kind", k);
    }
    let asset = metered.cost.as_ref().map(|c| c.asset.clone());
    rec.set_metered(metered.cost.as_ref().zip(asset).map(|(c, asset)| Money { asset, amount: c.p50 }));
    Ok((rec.seal(&log), log))
}

fn cmd_run(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let prices = prices_from(a)?;
    let policy = policy_from(a)?;
    let out = Path::new(a.need("out")?);
    let chosen = a.all("arm");
    let arms: Vec<_> = job.arms.iter().filter(|x| chosen.is_empty() || chosen.contains(&x.name.as_str())).cloned().collect();
    if arms.is_empty() {
        return Err(format!("no arm matches {chosen:?}"));
    }
    let sub = Job { arms, ..job.clone() };
    // Before anything is priced or written: a dataset that is not pinned, or does not match its sources.json, stops the run.
    let data = dataset::check_job(&sub, true);
    for l in &data.lines {
        eprintln!("{l}");
    }
    if data.refused {
        eprintln!("refusing to start: a dataset is unpinned or does not verify (docs/DATASETS.md)");
        return Ok(2);
    }
    let est = match costmodel::check_budget_with(&sub, &prices, spent(out, &job)?, &policy) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("refusing to start: {e}");
            return Ok(2);
        }
    };
    let paid: Vec<&str> = sub.arms.iter().filter(|x| x.cloud != "local").map(|x| x.name.as_str()).collect();
    if !paid.is_empty() && !a.has("yes") {
        println!(
            "arm(s) {paid:?} run on a paid cloud; estimate {} {}. Re-run with --yes to spend it.",
            dollars(est.cost_total.as_ref().map(|c| c.p50), &job.budget.asset),
            job.budget.asset.code()
        );
        return Ok(3);
    }
    check_heldout(&job)?;
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    for arm in &sub.arms {
        let planned = est.arms.iter().find(|e| e.arm == arm.name).ok_or("arm lost between plan and run")?;
        for &seed in &arm.seeds {
            if spent(out, &job)? >= job.budget.amount {
                eprintln!("budget exhausted; stopping");
                return Ok(4);
            }
            let prov = data.provs.iter().find(|(a, _)| *a == arm.name).map(|(_, p)| p);
            let (rec, log) = execute(&job, &arm.name, seed, &prices, &cwd, out, &planned.estimate, prov)?;
            let path = record::write_record(out, &rec, &log)?;
            println!(
                "{} seed {seed}: exit {}  {:.1}s  {}  -> {}",
                arm.name,
                rec.exit_code,
                rec.in_container_s,
                rec.metered.as_ref().map_or("n/a".to_string(), |m| format!(
                    "{:.4} {}",
                    m.amount.to_f64_lossy() / m.asset.unit_f64(),
                    m.asset.code()
                )),
                path.file_name().and_then(|n| n.to_str()).unwrap_or("")
            );
            if rec.exit_code != 0 {
                eprintln!("  arm failed; see the .log beside the record");
            }
        }
    }
    Ok(0)
}

fn cmd_energy(a: &Args) -> Res<i32> {
    match a.pos.first().map(String::as_str) {
        Some("probe") => {
            print!("{}", webtrain_harness::energy::render_probe(webtrain_harness::energy::local_groups()));
            Ok(0)
        }
        _ => Err("energy needs a subcommand: probe".into()),
    }
}

fn cmd_report(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let out = Path::new(a.need("out")?);
    let recs = record::load_records(out)?;
    print!("{}", costmodel::render_report(&job, &costmodel::compare(&job, &recs)));
    println!("\nprediction versus measurement (error = predicted - measured; positive means the prediction was too high)");
    print!("{}", calibrate::render_prediction_report(&recs, &record::load_prediction_digests(out)?));
    Ok(0)
}

fn cmd_calibrate(a: &Args) -> Res<i32> {
    let dir = a.pos.first().ok_or("a directory of records is required")?;
    let min_n = match a.one("min-n") {
        Some(v) => v.parse::<usize>().map_err(|_| "--min-n: expected a whole number")?,
        None => tcofold::calibration::MIN_SAMPLE,
    };
    let recs = record::load_records(Path::new(dir))?;
    let cells = calibrate::calibrate(&recs, min_n)?;
    print!("{}", calibrate::render_calibration(&cells, recs.len(), min_n));
    Ok(0)
}

fn flag_f64(a: &Args, name: &str) -> Res<Option<f64>> {
    a.one(name)
        .map(|v| v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).ok_or(format!("--{name}: expected a number >= 0, got '{v}'")))
        .transpose()
}

/// The (workers, seconds) points of one job, from `--points 1:100,2:55`, `--log FILE` (the `### workers=K` scaling log), or
/// `--records DIR` (successful runs that carry a `workers` label or a GPU count); and the records, when that is the source.
fn scaling_points(a: &Args) -> Res<(Vec<(u32, f64)>, Vec<RunRecord>)> {
    match (a.one("points"), a.one("log"), a.one("records")) {
        (Some(p), None, None) => {
            let pts = p
                .split(',')
                .map(|x| {
                    let (w, s) = x.split_once(':').ok_or(format!("--points: '{x}' is not WORKERS:SECONDS"))?;
                    Ok((
                        w.trim().parse::<u32>().map_err(|_| format!("--points: '{w}' is not a worker count"))?,
                        s.trim().parse::<f64>().map_err(|_| format!("--points: '{s}' is not seconds"))?,
                    ))
                })
                .collect::<Res<Vec<_>>>()?;
            Ok((pts, vec![]))
        }
        (None, Some(f), None) => {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
            Ok((laws::parse_scaling_log(&text, a.one("seconds-key").unwrap_or("train_seconds"))?, vec![]))
        }
        (None, None, Some(d)) => {
            let recs = record::load_records(Path::new(d))?;
            Ok((laws::points_from_records(&recs, a.one("job")), recs))
        }
        _ => Err("give exactly one of --points W:S,W:S,..., --log FILE or --records DIR".into()),
    }
}

fn cmd_laws(a: &Args) -> Res<i32> {
    let what = a.pos.first().map(String::as_str).ok_or("laws needs one of: scaling, energy, jevons, planning, path")?;
    let dir = || a.pos.get(1).map(Path::new).ok_or("a directory of records is required");
    match what {
        "scaling" => {
            let (pts, _) = scaling_points(a)?;
            let serial = flag_f64(a, "serial")?;
            print!("{}", laws::render_scaling(&laws::fit_scaling(&pts)?, serial)?);
        }
        "energy" => {
            let (pts, recs) = scaling_points(a)?;
            let sc = laws::fit_scaling(&pts)?;
            let (mut power, mut price) = (laws::power_from_records(&recs), laws::price_from_records(&recs));
            if let Some(w) = flag_f64(a, "watts-per-worker")? {
                power = Some(laws::PowerModel {
                    watts_per_worker: w,
                    base_watts: 0.0,
                    pue: 1.0,
                    source: "stated on the command line, not measured".into(),
                });
            }
            if let Some(p) = power.as_mut() {
                p.base_watts = flag_f64(a, "base-watts")?.unwrap_or(p.base_watts);
                p.pue = flag_f64(a, "pue")?.filter(|x| *x >= 1.0).unwrap_or(p.pue);
            }
            if let Some(h) = flag_f64(a, "usd-per-worker-hour")? {
                price = Some(laws::PriceModel {
                    per_worker_s: h / 3600.0,
                    fixed_s: 0.0,
                    unit: "USD".into(),
                    source: "stated on the command line".into(),
                });
            }
            if let Some(p) = price.as_mut() {
                p.fixed_s = flag_f64(a, "fixed-usd-per-hour")?.map_or(p.fixed_s, |h| h / 3600.0);
            }
            let extend = a
                .one("extend")
                .map(|v| {
                    v.split(',')
                        .map(|x| x.trim().parse::<u32>().ok().filter(|w| *w >= 1).ok_or(format!("--extend: '{x}' is not a worker count")))
                        .collect::<Res<Vec<_>>>()
                })
                .transpose()?
                .unwrap_or_default();
            let t = laws::tradeoff(&sc, power.as_ref(), price.as_ref(), &extend)?;
            print!("{}", laws::render_tradeoff(&t, power.as_ref(), price.as_ref()));
        }
        "jevons" => {
            let width = match a.one("period").unwrap_or("day") {
                "day" => laws::Width::Day,
                "month" => laws::Width::Month,
                other => return Err(format!("--period: '{other}' is not day or month")),
            };
            let per = a.one("per-metric").map_or(laws::Per::Run, |m| laws::Per::Metric(m.to_string()));
            print!("{}", laws::render_jevons(&laws::ledger(&record::load_records(dir()?)?, width, &per), &per));
        }
        "planning" => {
            let job = a.one("spec").map(load_job).transpose()?;
            print!("{}", laws::render_planning(&record::load_records(dir()?)?, job.as_ref()));
        }
        "path" => {
            let job = load_job(a.pos.get(1).ok_or("a job file is required")?)?;
            let workers = a
                .one("workers")
                .map(|v| v.parse::<u32>().ok().filter(|w| *w >= 1).ok_or(format!("--workers: expected a whole number >= 1, got '{v}'")))
                .transpose()?;
            print!("{}", laws::render_cpm(&laws::cpm(&laws::tasks_of(&job))?, workers)?);
        }
        other => return Err(format!("laws: unknown subcommand '{other}' (scaling, energy, jevons, planning, path)")),
    }
    Ok(0)
}

/// Refuses a run whose held-out file is present here but is not the file the job named. A file that is not on this
/// machine (an arm on a remote host reads it there) cannot be checked here, and the harness says so.
fn check_heldout(job: &Job) -> Res<()> {
    let Some(h) = &job.quality.heldout else { return Ok(()) };
    match std::fs::read(&h.file) {
        Ok(bytes) => {
            let got = hex(&sha256(&bytes));
            if got != h.sha256 {
                return Err(format!("heldout.file {}: sha256 is {got}, the job says {}", h.file, h.sha256));
            }
            if (bytes.len() as u64) < h.bytes_from_end {
                return Err(format!("heldout.file {}: has {} bytes, fewer than bytes_from_end {}", h.file, bytes.len(), h.bytes_from_end));
            }
            Ok(())
        }
        Err(_) => {
            eprintln!("note: heldout.file {} is not readable here; its sha256 is recorded but not checked on this machine", h.file);
            Ok(())
        }
    }
}

fn cmd_export_mlflow(a: &Args) -> Res<i32> {
    let out = Path::new(a.need("out")?);
    let token = match a.one("token-env") {
        Some(var) => {
            Some(std::env::var(var).ok().filter(|v| !v.is_empty()).ok_or(format!("--token-env {var}: the variable is unset or empty"))?)
        }
        None => None,
    };
    let client = mlflow::Client::new(a.need("tracking-uri")?, token)?;
    let exp = a.one("experiment").unwrap_or(mlflow::DEFAULT_EXPERIMENT);
    let sum = mlflow::export_dir(&client, out, exp, |l| println!("{l}"))?;
    println!("{} exported, {} already there", sum.exported.len(), sum.skipped.len());
    Ok(0)
}

/// Exit code 1, not the crate's usual 2, for an unreadable input: under `monitor check` 2 means an alarm fired.
fn cmd_monitor(a: &Args) -> Res<i32> {
    let sub = a.pos.first().map(String::as_str).ok_or("monitor needs one of: check, baseline, export")?;
    let flag = |k: &str| a.one(k).map(str::to_string);
    Ok(monitor::run(sub, &flag, &|k| a.has(k)).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        1
    }))
}

/// Exit code 1 for a refused input, as `monitor`: 2 and 3 are decisions (hold, demote).
fn cmd_promote(a: &Args) -> Res<i32> {
    let sub = a.pos.first().map(String::as_str).ok_or("promote needs one of: check, decide, history")?;
    let flag = |k: &str| a.one(k).map(str::to_string);
    Ok(promote::run(sub, &flag).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        1
    }))
}

/// `datasets show|verify`: the resolved record of a dataset, summarised or re-hashed against local files. Exit codes as `promote`.
fn cmd_datasets(a: &Args) -> Res<i32> {
    let sub = a.pos.first().map(String::as_str).ok_or("datasets needs one of: show, verify")?;
    let flag = |k: &str| a.one(k).map(str::to_string);
    Ok(dataset::run(sub, &a.pos[1..], &flag).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        1
    }))
}

fn cmd_envelope(a: &Args) -> Res<i32> {
    let job = load_job(a.spec()?)?;
    let now = rfc3339_micros(SystemTime::now());
    let saga_id = format!("ptyk-{}", &hex(&sha256(format!("{}{now}", job.name).as_bytes()))[..16]);
    let dest = Destination { name: a.need("destination")?, endpoint: a.need("endpoint")?, credentials_ref: a.need("credentials-ref")? };
    let obligations = match a.one("authz-obligations") {
        Some(_) if a.one("authz-decision-id").is_none() => return Err("--authz-obligations needs --authz-decision-id".into()),
        Some(j) => match webtrain_harness::term::parse_json(j)? {
            t if t.as_arr().is_some_and(|v| v.iter().all(|o| o.as_fields().is_some())) => t.as_arr().unwrap_or_default().to_vec(),
            _ => return Err("--authz-obligations: expected a JSON array of objects".into()),
        },
        None => vec![],
    };
    let who = saga::Identity {
        customer_id: a.one("customer-id"),
        service_plan_id: a.one("service-plan-id"),
        provider_account_id: a.one("provider-account-id"),
        authz: a.one("authz-decision-id").map(|d| saga::Authz { decision_id: d.to_string(), obligations }),
    };
    let wire = saga::to_saga_wire_with(&job, &saga_id, a.need("tenant")?, a.need("deployment-ref")?, &dest, &who)?;
    match std::env::var("PTYK_SAGA_KEY") {
        Ok(k) if !k.is_empty() => println!("{}", canonical(&saga::sign_envelope(k.as_bytes(), wire)?)),
        _ => println!("{}", canonical(&webtrain_harness::term::obj().with("unsigned", webtrain_harness::term::b(true)).with("saga", wire))),
    }
    Ok(0)
}

fn real_main(raw: Vec<String>) -> Res<i32> {
    let (cmd, rest) = raw.split_first().ok_or(
        "usage: webtrain-harness plan|run|report|calibrate|laws|energy|monitor|promote|envelope|export-mlflow JOB.yaml|DIR [flags]; see the doc comment in src/main.rs",
    )?;
    let a = Args::parse(rest, &["yes", "allow-unverified", "explain", "strict"])?;
    match cmd.as_str() {
        "plan" => cmd_plan(&a),
        "run" => cmd_run(&a),
        "report" => cmd_report(&a),
        "calibrate" => cmd_calibrate(&a),
        "laws" => cmd_laws(&a),
        "energy" => cmd_energy(&a),
        "monitor" => cmd_monitor(&a),
        "promote" => cmd_promote(&a),
        "datasets" => cmd_datasets(&a),
        "envelope" => cmd_envelope(&a),
        "export-mlflow" => cmd_export_mlflow(&a),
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

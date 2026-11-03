//! `placement`: plan a task, apply a price refresh, audit the catalog. The library is pure; this binary owns the
//! clock (today's date) and the files.
//!
//! ```text
//! placement plan task.yaml [--minimize cost|time] [--today YYYY-MM-DD] [--allow-unverified] [--json] [--verify]
//!                          [--budget-usd 12.5] [--refresh record.yaml]... [--prices prices.yaml]...
//! placement refresh record.yaml [--today YYYY-MM-DD]
//! placement audit [--today YYYY-MM-DD] [--max-age-days 60]
//! ```

use compute_catalog::load::parse_providers;
use compute_catalog::seed::builtin;
use compute_catalog::Catalog;
use cost_estimate::wire::{parse_yaml_text, TermExt};
use cost_estimate::{parse_decimal_minor, Res};
use placement::candidates::{DeclaredTime, Settings};
use placement::egress::EgressTable;
use placement::optimizer::Objective;
use placement::plan::{plan, Inputs};
use placement::refresh::{apply, audit, Policy, RefreshRecord};
use placement::task::parse_dag;
use std::process::ExitCode;

/// `YYYY-MM-DD` of the system clock (UTC), by days-to-civil.
fn system_today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

#[derive(Default)]
struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: &[String]) -> Res<Args> {
        const VALUED: [&str; 8] = ["--minimize", "--today", "--budget-usd", "--refresh", "--prices", "--max-age-days", "--format", "--out"];
        const BARE: [&str; 3] = ["--allow-unverified", "--json", "--verify"];
        let mut a = Args::default();
        let mut it = raw.iter();
        while let Some(x) = it.next() {
            if VALUED.contains(&x.as_str()) {
                let v = it.next().ok_or(format!("{x} needs a value"))?;
                a.flags.push((x.clone(), Some(v.clone())));
            } else if BARE.contains(&x.as_str()) {
                a.flags.push((x.clone(), None));
            } else if x.starts_with("--") {
                return Err(format!("unknown flag {x}"));
            } else {
                a.positional.push(x.clone());
            }
        }
        Ok(a)
    }

    fn has(&self, k: &str) -> bool {
        self.flags.iter().any(|(f, _)| f == k)
    }

    fn all(&self, k: &str) -> Vec<&str> {
        self.flags.iter().filter(|(f, _)| f == k).filter_map(|(_, v)| v.as_deref()).collect()
    }

    fn one(&self, k: &str) -> Option<&str> {
        self.all(k).last().copied()
    }
}

fn read(path: &str) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// The seed catalog plus any `--refresh` records and `--prices` files, in the order given.
fn load_catalog(a: &Args, today: &str) -> Res<Catalog> {
    let mut cat = builtin();
    for p in a.all("--refresh") {
        let rec = RefreshRecord::from_yaml(&read(p)?).map_err(|e| format!("{p}: {e}"))?;
        let applied = apply(&mut cat, &rec, today, &Policy::default()).map_err(|e| format!("{p}: {e}"))?;
        for (label, why) in &applied.rejected {
            eprintln!("warning: {p}: row {label} not applied: {why}");
        }
    }
    for p in a.all("--prices") {
        let t = parse_yaml_text(&read(p)?)?;
        cat.extend(
            parse_providers(t.get("providers").ok_or(format!("{p}: missing 'providers'"))?, "providers")
                .map_err(|e| format!("{p}: {e}"))?,
        );
    }
    Ok(cat)
}

fn cmd_plan(a: &Args) -> Res<()> {
    let [file] = a.positional.as_slice() else { return Err("usage: placement plan task.yaml [flags]".into()) };
    let today = a.one("--today").map_or_else(system_today, str::to_string);
    let objective = match a.one("--minimize").unwrap_or("cost") {
        "cost" => Objective::Cost,
        "time" => Objective::Time,
        other => return Err(format!("--minimize {other}: expected cost or time")),
    };
    let budget = a.one("--budget-usd").map(|b| parse_decimal_minor(b, 6).map_err(|e| format!("--budget-usd: {e}"))).transpose()?;
    let cat = load_catalog(a, &today)?;
    let dag = parse_dag(&read(file)?).map_err(|e| format!("{file}: {e}"))?;
    let settings = Settings::new(Some(today), a.has("--allow-unverified"));
    let egress = EgressTable::default().with_catalog(&cat);
    let report = plan(
        &dag,
        &Inputs {
            catalog: &cat,
            settings: &settings,
            egress: &egress,
            estimator: &DeclaredTime,
            objective,
            budget,
            verify: a.has("--verify"),
        },
    )?;
    if a.has("--json") {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.render());
    }
    if report.within_budget == Some(false) || report.verified == Some(false) {
        return Err("plan refused: the worst case exceeds the budget, or the exhaustive check disagrees".into());
    }
    Ok(())
}

fn cmd_refresh(a: &Args) -> Res<()> {
    let [file] = a.positional.as_slice() else { return Err("usage: placement refresh record.yaml [--today D]".into()) };
    let today = a.one("--today").map_or_else(system_today, str::to_string);
    let rec = RefreshRecord::from_yaml(&read(file)?).map_err(|e| format!("{file}: {e}"))?;
    let mut cat = builtin();
    let r = apply(&mut cat, &rec, &today, &Policy::default())?;
    println!("refresh {} ({}, as of {}, digest {})", rec.provider, rec.method.name(), rec.as_of, rec.digest()?);
    println!(
        "  inserted {}  replaced {}  unchanged {}  rejected {}",
        r.inserted.len(),
        r.replaced.len(),
        r.unchanged.len(),
        r.rejected.len()
    );
    for d in &r.drift {
        println!(
            "  {} {} -> {} micro-USD/h ({:+.2}%){}",
            d.label,
            d.old.minor(),
            d.new.minor(),
            d.pct,
            if d.alert { "  DRIFT ALERT" } else { "" }
        );
    }
    for (l, w) in &r.rejected {
        println!("  rejected {l}: {w}");
    }
    Ok(())
}

fn cmd_audit(a: &Args) -> Res<()> {
    let today = a.one("--today").map_or_else(system_today, str::to_string);
    let max: i64 =
        a.one("--max-age-days").map_or(Ok(60), |v| v.parse().map_err(|_| "--max-age-days: expected a whole number".to_string()))?;
    let cat = load_catalog(a, &today)?;
    let needs = audit(&cat, &today, max);
    println!("audit as of {today}: {} row(s), {} need attention", cat.len(), needs.len());
    for (label, n) in &needs {
        println!("  {label}: {}", n.describe());
    }
    Ok(())
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let result = match raw.split_first() {
        Some((cmd, rest)) => Args::parse(rest).and_then(|a| match cmd.as_str() {
            "plan" => cmd_plan(&a),
            "refresh" => cmd_refresh(&a),
            "audit" => cmd_audit(&a),
            other => Err(format!("unknown command '{other}'; commands: plan, refresh, audit")),
        }),
        None => Err("usage: placement plan|refresh|audit ...".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("placement: {e}");
            ExitCode::from(2)
        }
    }
}

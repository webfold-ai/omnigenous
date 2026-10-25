//! `energy-bracket [--json] [--poll-ms N] -- cmd args...`
//!
//! Runs `cmd` with inherited stdio, measuring the energy of every device it can read for exactly the child's lifetime,
//! then prints one final line `PTYK_ENERGY {json}` on stdout (next to the arm's own `PTYK_METRICS {...}` line) and exits
//! with the child's exit code. With `--json` only the JSON is printed, without the prefix. Needs no privileges for NVML;
//! RAPL needs root (CVE-2020-8694). With no readable device the record says `method: "none"` and why in `notes`;
//! the child still runs. Successor of the modelfold `energy_bracket` example (docs/research/zeus.md 6.1).

use energy_meter::backend::{amdsmi, nvml, rapl};
use energy_meter::{EnergyReport, Meter, MeterOptions, PowerDevice, SystemClock};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Duration;

fn usage() -> ExitCode {
    eprintln!("usage: energy-bracket [--json] [--poll-ms N] -- command [args...]");
    ExitCode::from(2)
}

fn discover() -> (Vec<Box<dyn PowerDevice>>, Vec<String>) {
    let mut devs: Vec<Box<dyn PowerDevice>> = Vec::new();
    let mut notes = Vec::new();
    match nvml::DlNvml::load() {
        Ok(api) => match nvml::discover(api.into_shared()) {
            Ok((gpus, skipped)) => {
                devs.extend(gpus.into_iter().map(|g| Box::new(g) as Box<dyn PowerDevice>));
                notes.extend(skipped);
            }
            Err(e) => notes.push(format!("nvml: {e}")),
        },
        Err(e) => notes.push(format!("nvml: {e}")),
    }
    match amdsmi::DlAmdSmi::load() {
        Ok(api) => match amdsmi::discover(api.into_shared()) {
            Ok((mut gpus, skipped)) => {
                if let Err(e) = amdsmi::validate_energy_counters_realtime(&mut gpus) {
                    notes.push(format!("amdsmi self-test: {e}"));
                }
                devs.extend(gpus.into_iter().map(|g| Box::new(g) as Box<dyn PowerDevice>));
                notes.extend(skipped);
            }
            Err(e) => notes.push(format!("amdsmi: {e}")),
        },
        Err(e) => notes.push(format!("amdsmi: {e}")),
    }
    let (zones, skipped) = rapl::discover_in(&rapl::default_root());
    devs.extend(zones.into_iter().map(|z| Box::new(z) as Box<dyn PowerDevice>));
    notes.extend(skipped);
    (devs, notes)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1).peekable();
    let (mut json_only, mut poll_ms) = (false, 100u64);
    loop {
        match args.peek().map(String::as_str) {
            Some("--json") => {
                json_only = true;
                args.next();
            }
            Some("--poll-ms") => {
                args.next();
                match args.next().and_then(|v| v.parse().ok()) {
                    Some(v) if v > 0 => poll_ms = v,
                    _ => return usage(),
                }
            }
            Some("--") => {
                args.next();
                break;
            }
            _ => break,
        }
    }
    let Some(cmd) = args.next() else { return usage() };
    let rest: Vec<String> = args.collect();

    let (devs, notes) = discover();
    let mut meter = Meter::new(devs, Arc::new(SystemClock::new()), MeterOptions::default());
    if let Err(e) = meter.begin_window("bracket") {
        eprintln!("energy-bracket: {e}");
        return ExitCode::from(2);
    }
    let mut child = match Command::new(&cmd).args(&rest).spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("energy-bracket: cannot run {cmd}: {e}");
            let _ = meter.cancel_window("bracket");
            return ExitCode::from(127);
        }
    };
    // Poll power (for devices without a counter) and keep counters fresh so a RAPL wrap is not missed.
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Ok(s),
            Ok(None) => {
                meter.poll_power();
                meter.sample_counters();
                std::thread::sleep(Duration::from_millis(poll_ms));
            }
            Err(e) => break Err(e),
        }
    };
    let measurement = match meter.end_window("bracket") {
        Ok(m) => m,
        Err(e) => {
            eprintln!("energy-bracket: {e}");
            return ExitCode::from(2);
        }
    };
    let mut report = EnergyReport::new(measurement);
    report.notes = notes;
    if json_only {
        println!("{}", report.to_json());
    } else {
        println!("{}", report.to_line());
    }
    match status {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(0, 255) as u8),
        Err(e) => {
            eprintln!("energy-bracket: wait failed: {e}");
            ExitCode::from(1)
        }
    }
}

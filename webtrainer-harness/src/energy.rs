//! Measured energy for one arm: a cumulative counter before, the same counter after, the difference (the window
//! technique of modelfold's `examples/energy_bracket.rs`, and the device modules of docs/research/zeus.md section 4:
//! RAPL, NVML, AMD SMI, wraparound-safe cumulative energy). std only.
//!
//! An [`EnergySource`] gives a cumulative counter in microjoules per domain, with the range at which it wraps if it
//! has one. A [`Window`] reads every source when the arm starts and again when it ends, and [`Window::close`] turns the
//! two readings into joules. A counter that went backwards without a plausible wrap, or did not move at all over a
//! long window, is an error, never a number; with no source available there is no reading, never zero. Commands go
//! through a [`CommandRunner`] (local argv, or the existing [`Transport`] on the remote host), and nothing here builds
//! a shell string except the one remote command line [`crate::runner::remote_command`] quotes. What is verified and
//! what is not is in docs/ENERGY.md; the unverified parser says so in its label.

use crate::runner::{remote_command, spawn_and_wait};
use crate::transport::{SshTarget, Transport};
use crate::Res;
use cost_estimate::EnergyRecord;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Where the powercap tree lives on a real Linux host.
pub const POWERCAP_ROOT: &str = "/sys/class/powercap";

/// A mean draw above this over one domain is a counter that wrapped or reset in a way the range cannot explain.
pub const MAX_PLAUSIBLE_WATTS: f64 = 10_000.0;

/// A counter that has not moved over at least this long a window is stuck, not idle (AMD's counter has been seen stuck,
/// ROCm/amdsmi issue 22).
pub const STUCK_AFTER_S: f64 = 1.0;

const COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

/// A counter value is a count of microjoules since some origin; only differences mean anything.
#[derive(Clone, Debug, PartialEq)]
pub struct Counter {
    /// `package-0`, `package-0/dram`, `gpu0`: what the number covers.
    pub domain: String,
    pub uj: u64,
    /// The value at which the counter returns to zero, if it has a range short enough to matter.
    pub wrap_uj: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// The device or kernel accumulates the energy itself.
    Counter,
    /// The harness integrated sampled power; between samples nothing was seen.
    Sampled,
}

pub trait EnergySource: Send + Sync {
    /// The label a record carries as its method: `rapl`, `nvml-counter`, `smi-sampled`, `amd-smi-counter-unverified`.
    fn label(&self) -> &str;
    fn kind(&self) -> Kind;
    /// One reading of every domain. `Err` says why this source does not work here.
    fn read(&self) -> Res<Vec<Counter>>;
    /// Called after the first reading and after the last: a sampled source samples between them.
    fn start(&self) {}
    fn stop(&self) {}
}

// ---- running commands ----

#[derive(Clone, Debug, PartialEq)]
pub struct CmdOutput {
    pub exit_code: i64,
    pub stdout: String,
    pub stderr: String,
}

/// Runs an argv on the machine the arm runs on. No shell string: local is `Command` with arguments, remote is the
/// transport's quoted command line.
pub trait CommandRunner: Send + Sync {
    fn run(&self, argv: &[String]) -> Res<CmdOutput>;
}

pub struct LocalRunner;

impl CommandRunner for LocalRunner {
    fn run(&self, argv: &[String]) -> Res<CmdOutput> {
        let r = spawn_and_wait(argv, 0, Path::new("/"), COMMAND_TIMEOUT);
        Ok(CmdOutput { exit_code: r.exit_code, stdout: r.stdout, stderr: r.stderr })
    }
}

/// The same argv on the remote host, through the transport the arm itself runs over.
pub struct TransportRunner<T: Transport + Send + Sync> {
    pub transport: T,
    pub target: SshTarget,
}

impl<T: Transport + Send + Sync> CommandRunner for TransportRunner<T> {
    fn run(&self, argv: &[String]) -> Res<CmdOutput> {
        let o = self.transport.exec(&self.target, &remote_command(argv), &[], COMMAND_TIMEOUT)?;
        Ok(CmdOutput { exit_code: o.exit_code, stdout: o.stdout, stderr: o.stderr })
    }
}

fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| p.to_string()).collect()
}

/// Stdout of a command that exited 0, or the reason it did not.
fn stdout_of(r: &dyn CommandRunner, args: &[&str]) -> Res<String> {
    let o = r.run(&argv(args))?;
    match o.exit_code {
        0 => Ok(o.stdout),
        127 => Err(format!("{}: not installed", args[0])),
        c => Err(format!("{} exited {c}: {}", args[0], o.stderr.trim())),
    }
}

// ---- RAPL (Intel and AMD, powercap sysfs) ----

/// The files of the powercap tree as `(path, one-line content)`, in any order. Local reads the directory; remote runs
/// one `find ... -exec grep -H` and parses its `path:content` lines.
pub trait PowercapTree: Send + Sync {
    fn dump(&self) -> Res<Vec<(String, String)>>;
}

const RAPL_FILES: [&str; 3] = ["energy_uj", "max_energy_range_uj", "name"];

pub struct LocalPowercap {
    pub root: PathBuf,
}

impl PowercapTree for LocalPowercap {
    fn dump(&self) -> Res<Vec<(String, String)>> {
        let mut out = Vec::new();
        let dirs = std::fs::read_dir(&self.root).map_err(|e| format!("{}: {e}", self.root.display()))?;
        for d in dirs.flatten() {
            for f in RAPL_FILES {
                let p = d.path().join(f);
                match std::fs::read_to_string(&p) {
                    Ok(c) => out.push((p.to_string_lossy().into_owned(), c.trim().to_string())),
                    // a zone without the file (a constraint-only zone) is skipped; a permission refusal is the answer
                    Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                        return Err(format!("{}: permission denied", p.display()))
                    }
                    Err(_) => {}
                }
            }
        }
        Ok(out)
    }
}

pub struct RemotePowercap<'a> {
    pub runner: &'a dyn CommandRunner,
    pub root: String,
}

impl PowercapTree for RemotePowercap<'_> {
    fn dump(&self) -> Res<Vec<(String, String)>> {
        let mut a = argv(&["find", "-L", &self.root, "-maxdepth", "2", "-type", "f", "("]);
        for (i, f) in RAPL_FILES.iter().enumerate() {
            if i > 0 {
                a.push("-o".into());
            }
            a.extend(["-name".to_string(), f.to_string()]);
        }
        a.extend(argv(&[")", "-exec", "grep", "-H", ".", "{}", "+"]));
        let o = self.runner.run(&a)?;
        // grep exits 1 when nothing matched and 2 when a file was unreadable; either way the lines it did print are all we have
        if o.stdout.trim().is_empty() {
            return Err(format!("no powercap files under {}: {}", self.root, o.stderr.trim()));
        }
        Ok(parse_dump(&o.stdout))
    }
}

/// `path:content` lines, split at the last colon (zone directories are named `intel-rapl:0:1`).
pub fn parse_dump(text: &str) -> Vec<(String, String)> {
    text.lines().filter_map(|l| l.rsplit_once(':')).map(|(p, c)| (p.trim().to_string(), c.trim().to_string())).collect()
}

/// RAPL zones in a powercap dump: every `package-N`, and its `dram` sub-zone. `core` and `uncore` are inside the
/// package, and `psys` contains the package, so adding them would count energy twice; they are left out.
pub fn rapl_counters(dump: &[(String, String)]) -> Res<Vec<Counter>> {
    let get = |dir: &str, file: &str| dump.iter().find(|(p, _)| p.rsplit_once('/') == Some((dir, file))).map(|(_, c)| c.as_str());
    let mut dirs: Vec<&str> = dump.iter().filter_map(|(p, _)| p.rsplit_once('/').map(|(d, _)| d)).collect();
    dirs.sort_unstable();
    dirs.dedup();
    let mut out = Vec::new();
    for dir in dirs {
        let base = dir.rsplit('/').next().unwrap_or(dir);
        let Some(id) = base.strip_prefix("intel-rapl:") else { continue };
        let name = get(dir, "name").unwrap_or("");
        let domain = match id.split(':').count() {
            1 if name.starts_with("package") => name.to_string(),
            2 if name == "dram" => {
                let parent = id.split(':').next().unwrap_or("0");
                let pkg = dump
                    .iter()
                    .find(|(p, _)| p.ends_with(&format!("/intel-rapl:{parent}/name")))
                    .map_or(format!("package-{parent}"), |(_, n)| n.clone());
                format!("{pkg}/dram")
            }
            _ => continue,
        };
        let uj = get(dir, "energy_uj").ok_or_else(|| format!("{dir}: no energy_uj"))?;
        let uj: u64 = uj.parse().map_err(|_| format!("{dir}/energy_uj: '{uj}' is not an integer"))?;
        let wrap_uj = get(dir, "max_energy_range_uj").and_then(|m| m.parse::<u64>().ok()).filter(|w| *w > 0);
        out.push(Counter { domain, uj, wrap_uj });
    }
    if out.is_empty() {
        return Err("no RAPL package zone in the powercap tree".into());
    }
    Ok(out)
}

pub struct Rapl {
    tree: Box<dyn PowercapTree>,
}

impl Rapl {
    pub fn new(tree: Box<dyn PowercapTree>) -> Rapl {
        Rapl { tree }
    }

    pub fn local(root: &Path) -> Rapl {
        Rapl::new(Box::new(LocalPowercap { root: root.to_path_buf() }))
    }
}

impl EnergySource for Rapl {
    fn label(&self) -> &str {
        "rapl"
    }
    fn kind(&self) -> Kind {
        Kind::Counter
    }
    fn read(&self) -> Res<Vec<Counter>> {
        rapl_counters(&self.tree.dump()?)
    }
}

// ---- NVIDIA through nvidia-smi ----

pub const NVIDIA_COUNTER_ARGV: [&str; 3] = ["nvidia-smi", "--query-gpu=index,total_energy_consumption", "--format=csv,noheader,nounits"];
pub const NVIDIA_POWER_ARGV: [&str; 3] = ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"];

/// `index, value` rows of the csv, one per GPU. A value that is not a number (`[N/A]`, `[Not Supported]`) is an error:
/// the field is not supported on that board, and the caller falls back to sampling.
pub fn parse_smi_csv(text: &str) -> Res<Vec<(u32, f64)>> {
    let mut out = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let (i, v) = l.split_once(',').ok_or_else(|| format!("nvidia-smi row '{l}' is not 'index, value'"))?;
        let idx = i.trim().parse().map_err(|_| format!("nvidia-smi index '{}' is not an integer", i.trim()))?;
        let val: f64 = v.trim().parse().map_err(|_| format!("nvidia-smi value '{}' for gpu {idx} is not a number", v.trim()))?;
        if !(val.is_finite() && val >= 0.0) {
            return Err(format!("nvidia-smi value '{}' for gpu {idx} is not a non-negative number", v.trim()));
        }
        out.push((idx, val));
    }
    if out.is_empty() {
        return Err("nvidia-smi listed no GPU".into());
    }
    Ok(out)
}

/// The board's own cumulative energy, in millijoules since the driver was loaded.
pub struct NvidiaCounter {
    runner: Arc<dyn CommandRunner>,
}

impl NvidiaCounter {
    pub fn new(runner: Arc<dyn CommandRunner>) -> NvidiaCounter {
        NvidiaCounter { runner }
    }
}

impl EnergySource for NvidiaCounter {
    fn label(&self) -> &str {
        "nvml-counter"
    }
    fn kind(&self) -> Kind {
        Kind::Counter
    }
    fn read(&self) -> Res<Vec<Counter>> {
        let rows = parse_smi_csv(&stdout_of(&*self.runner, &NVIDIA_COUNTER_ARGV)?)?;
        rows.into_iter()
            .map(|(i, mj)| {
                // millijoules to microjoules; a u64 of millijoules does not overflow this in any real driver lifetime
                Ok(Counter {
                    domain: format!("gpu{i}"),
                    uj: (mj.round() as u64).checked_mul(1000).ok_or("gpu energy counter overflows microjoules")?,
                    wrap_uj: None,
                })
            })
            .collect()
    }
}

/// Instantaneous power sampled on an interval and integrated with the trapezoid rule. Not a counter: whatever happens
/// between two samples is interpolated, and `power.draw` is itself an average over the driver's last interval.
pub struct SampledPower {
    runner: Arc<dyn CommandRunner>,
    argv: Vec<String>,
    label: String,
    interval: Duration,
    now_s: Arc<dyn Fn() -> f64 + Send + Sync>,
    acc: Arc<Mutex<Vec<Accum>>>,
    worker: Mutex<Option<(Sender<()>, JoinHandle<()>)>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Accum {
    domain: String,
    uj: f64,
    last: (f64, f64),
}

/// Trapezoid of two power samples `(t seconds, watts)`, in microjoules.
pub fn trapezoid_uj(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.0 - a.0).max(0.0) * (a.1 + b.1) / 2.0 * 1e6
}

impl SampledPower {
    pub fn nvidia(runner: Arc<dyn CommandRunner>, interval: Duration) -> SampledPower {
        let t0 = Instant::now();
        SampledPower::with_clock(runner, argv(&NVIDIA_POWER_ARGV), "smi-sampled", interval, Arc::new(move || t0.elapsed().as_secs_f64()))
    }

    /// The clock is injected so a test drives time by hand.
    pub fn with_clock(
        runner: Arc<dyn CommandRunner>,
        argv: Vec<String>,
        label: &str,
        interval: Duration,
        now_s: Arc<dyn Fn() -> f64 + Send + Sync>,
    ) -> SampledPower {
        SampledPower { runner, argv, label: label.into(), interval, now_s, acc: Arc::new(Mutex::new(Vec::new())), worker: Mutex::new(None) }
    }

    fn sample(&self) -> Res<Vec<Counter>> {
        sample_into(&*self.runner, &self.argv, &*self.now_s, &self.acc)
    }
}

fn sample_into(runner: &dyn CommandRunner, argv: &[String], now_s: &dyn Fn() -> f64, acc: &Mutex<Vec<Accum>>) -> Res<Vec<Counter>> {
    let o = runner.run(argv)?;
    if o.exit_code != 0 {
        return Err(format!("{} exited {}: {}", argv[0], o.exit_code, o.stderr.trim()));
    }
    let rows = parse_smi_csv(&o.stdout)?;
    let t = now_s();
    let mut acc = acc.lock().map_err(|_| "sampler state poisoned".to_string())?;
    for (i, w) in rows {
        let domain = format!("gpu{i}");
        match acc.iter_mut().find(|a| a.domain == domain) {
            Some(a) => {
                a.uj += trapezoid_uj(a.last, (t, w));
                a.last = (t, w);
            }
            None => acc.push(Accum { domain, uj: 0.0, last: (t, w) }),
        }
    }
    Ok(acc.iter().map(|a| Counter { domain: a.domain.clone(), uj: a.uj.round() as u64, wrap_uj: None }).collect())
}

impl EnergySource for SampledPower {
    fn label(&self) -> &str {
        &self.label
    }
    fn kind(&self) -> Kind {
        Kind::Sampled
    }
    fn read(&self) -> Res<Vec<Counter>> {
        self.sample()
    }
    fn start(&self) {
        let (tx, rx) = channel::<()>();
        let (runner, argv, now_s, acc, interval) =
            (self.runner.clone(), self.argv.clone(), self.now_s.clone(), self.acc.clone(), self.interval);
        // A failed sample is skipped: the trapezoid then spans the gap. The closing read in `Window::close` is the one that must work.
        let h = thread::spawn(move || {
            while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                let _ = sample_into(&*runner, &argv, &*now_s, &acc);
            }
        });
        if let Ok(mut w) = self.worker.lock() {
            *w = Some((tx, h));
        }
    }
    fn stop(&self) {
        let taken = self.worker.lock().ok().and_then(|mut w| w.take());
        if let Some((tx, h)) = taken {
            let _ = tx.send(());
            let _ = h.join();
        }
    }
}

// ---- AMD through amd-smi (parser UNVERIFIED against a live card) ----

pub const AMD_ARGV: [&str; 3] = ["amd-smi", "metric", "--energy"];

/// The shape in ROCm/amdsmi issue 22 (an older amd-smi): `GPU: 0` then `ENERGY:` then
/// `TOTAL_ENERGY_CONSUMPTION: 131.426 J`. The current release's wording and any `--json` form were not found in AMD's
/// documentation, so anything else is refused rather than guessed.
pub fn parse_amd_smi_energy(text: &str) -> Res<Vec<Counter>> {
    let (mut gpu, mut out) = (None, Vec::new());
    for l in text.lines().map(str::trim) {
        if let Some(i) = l.strip_prefix("GPU:") {
            gpu = Some(i.trim().parse::<u32>().map_err(|_| format!("amd-smi: GPU index '{}' is not an integer", i.trim()))?);
        } else if let Some(v) = l.strip_prefix("TOTAL_ENERGY_CONSUMPTION:") {
            let g = gpu.ok_or("amd-smi: TOTAL_ENERGY_CONSUMPTION before any 'GPU:' line")?;
            let num = v.trim().strip_suffix('J').ok_or_else(|| format!("amd-smi: energy '{}' is not in joules (J)", v.trim()))?.trim();
            let j: f64 = num.parse().map_err(|_| format!("amd-smi: energy '{num}' is not a plain number of joules (J)"))?;
            if !(j.is_finite() && j >= 0.0) {
                return Err(format!("amd-smi: energy '{num}' is not a non-negative number"));
            }
            out.push(Counter { domain: format!("gpu{g}"), uj: (j * 1e6).round() as u64, wrap_uj: None });
        }
    }
    if out.is_empty() {
        return Err(
            "amd-smi: no TOTAL_ENERGY_CONSUMPTION in the output (the format of this release is not the one the parser knows)".into()
        );
    }
    Ok(out)
}

pub struct AmdSmi {
    runner: Arc<dyn CommandRunner>,
}

impl AmdSmi {
    pub fn new(runner: Arc<dyn CommandRunner>) -> AmdSmi {
        AmdSmi { runner }
    }
}

impl EnergySource for AmdSmi {
    fn label(&self) -> &str {
        "amd-smi-counter-unverified"
    }
    fn kind(&self) -> Kind {
        Kind::Counter
    }
    fn read(&self) -> Res<Vec<Counter>> {
        parse_amd_smi_energy(&stdout_of(&*self.runner, &AMD_ARGV)?)
    }
}

// ---- the window ----

/// Counter growth from `start` to `end` over `wall_s`. A counter that went down is a wrap only when it has a range,
/// both readings are inside it and the draw that implies is physical; otherwise it is a reset or a bad reading.
pub fn delta_uj(start: &Counter, end: &Counter, wall_s: f64) -> Res<u64> {
    let d = &start.domain;
    let delta = if end.uj >= start.uj {
        end.uj - start.uj
    } else {
        match start.wrap_uj.or(end.wrap_uj) {
            Some(w) if start.uj <= w && end.uj <= w => (w - start.uj) + end.uj,
            _ => return Err(format!("{d}: counter went backwards ({} to {} uJ) with no wrap range that explains it", start.uj, end.uj)),
        }
    };
    let watts = delta as f64 / 1e6 / wall_s.max(0.1);
    if watts > MAX_PLAUSIBLE_WATTS {
        return Err(format!("{d}: {watts:.0} W mean over the window is not plausible for one domain (a missed double wrap, or a reset)"));
    }
    Ok(delta)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub joules: f64,
    pub wall_s: f64,
    pub domains: Vec<(String, f64)>,
    /// Source labels joined by `+`, as the record's `method`.
    pub label: String,
    /// `counter`, `sampled`, or `mixed` when both kinds contributed.
    pub kind: &'static str,
}

impl Measurement {
    pub fn to_record(&self) -> Res<EnergyRecord> {
        EnergyRecord::new(&self.label, self.domains.iter().map(|(d, _)| d.clone()).collect(), self.wall_s, self.joules)
    }
}

pub struct Window {
    sources: Vec<(Arc<dyn EnergySource>, Vec<Counter>)>,
    /// Sources that were tried and did not work, with the reason.
    pub skipped: Vec<String>,
    t0: Instant,
}

impl Window {
    /// Opens a window over `groups`: within a group the first source whose reading works is used and the rest are not
    /// tried (a counter before its sampled fallback); every group that has a working source contributes.
    pub fn open(groups: Vec<Vec<Arc<dyn EnergySource>>>) -> Window {
        let (mut sources, mut skipped) = (Vec::new(), Vec::new());
        for g in groups {
            for s in g {
                match s.read() {
                    Ok(c) => {
                        sources.push((s, c));
                        break;
                    }
                    Err(e) => skipped.push(format!("{}: {e}", s.label())),
                }
            }
        }
        for (s, _) in &sources {
            s.start();
        }
        Window { sources, skipped, t0: Instant::now() }
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn close(self) -> Res<Measurement> {
        let wall = self.t0.elapsed().as_secs_f64();
        self.close_after(wall)
    }

    /// [`Window::close`] with the wall time given, so a test is not at the mercy of the clock.
    pub fn close_after(mut self, wall_s: f64) -> Res<Measurement> {
        if self.sources.is_empty() {
            return Err("no energy source available".into());
        }
        let (mut domains, mut labels, mut kinds) = (Vec::new(), Vec::new(), Vec::new());
        let sources = std::mem::take(&mut self.sources);
        let mut result = Ok(());
        for (s, before) in &sources {
            let after = match s.read() {
                Ok(a) => a,
                Err(e) => {
                    result = Err(format!("{}: closing reading failed: {e}", s.label()));
                    break;
                }
            };
            for b in before {
                let step = after
                    .iter()
                    .find(|a| a.domain == b.domain)
                    .ok_or_else(|| format!("{}: domain {} missing from the closing reading", s.label(), b.domain))
                    .and_then(|a| delta_uj(b, a, wall_s));
                match step {
                    Ok(d) => domains.push((b.domain.clone(), d as f64 / 1e6)),
                    Err(e) => result = Err(format!("{}: {e}", s.label())),
                }
            }
            labels.push(s.label().to_string());
            kinds.push(s.kind());
        }
        for (s, _) in &sources {
            s.stop();
        }
        result?;
        let joules: f64 = domains.iter().map(|(_, j)| j).sum();
        if joules <= 0.0 && wall_s >= STUCK_AFTER_S {
            return Err(format!(
                "every counter ({}) read the same at both ends of a {wall_s:.1} s window: stuck, not zero joules",
                labels.join(", ")
            ));
        }
        let kind = match (kinds.contains(&Kind::Counter), kinds.contains(&Kind::Sampled)) {
            (true, true) => "mixed",
            (false, true) => "sampled",
            _ => "counter",
        };
        Ok(Measurement { joules, wall_s, domains, label: labels.join("+"), kind })
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        for (s, _) in &self.sources {
            s.stop();
        }
    }
}

/// Every source this host could offer, grouped so that a fallback never double counts: RAPL; NVIDIA counter then NVIDIA
/// sampled power; AMD. Nothing is read here.
pub fn candidate_groups(
    runner: Arc<dyn CommandRunner>,
    rapl: Box<dyn PowercapTree>,
    sample_every: Duration,
) -> Vec<Vec<Arc<dyn EnergySource>>> {
    vec![
        vec![Arc::new(Rapl::new(rapl))],
        vec![Arc::new(NvidiaCounter::new(runner.clone())), Arc::new(SampledPower::nvidia(runner.clone(), sample_every))],
        vec![Arc::new(AmdSmi::new(runner))],
    ]
}

/// Groups for this host.
pub fn local_groups() -> Vec<Vec<Arc<dyn EnergySource>>> {
    candidate_groups(Arc::new(LocalRunner), Box::new(LocalPowercap { root: POWERCAP_ROOT.into() }), Duration::from_secs(1))
}

/// Groups for the host an ssh arm runs on: the same commands, over the transport. Sampling is every 5 s because each
/// sample is a connection.
pub fn remote_groups<T: Transport + Send + Sync + 'static>(transport: T, target: SshTarget) -> Vec<Vec<Arc<dyn EnergySource>>> {
    struct Tree<T: Transport + Send + Sync> {
        runner: Arc<TransportRunner<T>>,
    }
    impl<T: Transport + Send + Sync> PowercapTree for Tree<T> {
        fn dump(&self) -> Res<Vec<(String, String)>> {
            RemotePowercap { runner: &*self.runner, root: POWERCAP_ROOT.into() }.dump()
        }
    }
    let runner = Arc::new(TransportRunner { transport, target });
    candidate_groups(runner.clone(), Box::new(Tree { runner }), Duration::from_secs(5))
}

/// What happened around one arm: the reading if there is one, how to label it, and why not otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub record: Option<EnergyRecord>,
    /// `counter`, `sampled`, `mixed`; None with no record.
    pub kind: Option<&'static str>,
    /// Sources that did not work, and an error reading's reason; for stderr, not for the record.
    pub notes: Vec<String>,
}

/// Runs `f` between the opening and closing readings of `groups`. With no working source the record is None.
pub fn bracket<R>(groups: Vec<Vec<Arc<dyn EnergySource>>>, f: impl FnOnce() -> R) -> (R, Outcome) {
    let w = Window::open(groups);
    let mut notes = w.skipped.clone();
    let empty = w.is_empty();
    let r = f();
    if empty {
        return (r, Outcome { record: None, kind: None, notes });
    }
    match w.close().and_then(|m| m.to_record().map(|e| (e, m.kind))) {
        Ok((e, k)) => (r, Outcome { record: Some(e), kind: Some(k), notes }),
        Err(e) => {
            notes.push(format!("error reading: {e}"));
            (r, Outcome { record: None, kind: None, notes })
        }
    }
}

// ---- probe ----

/// One line per source tried: which work on this host, with their domains, and which do not and why.
pub fn render_probe(groups: Vec<Vec<Arc<dyn EnergySource>>>) -> String {
    let (mut out, mut any) = (String::new(), false);
    for g in groups {
        for s in g {
            let kind = if s.kind() == Kind::Counter { "counter" } else { "sampled" };
            match s.read() {
                Ok(c) => {
                    any = true;
                    let d: Vec<String> = c
                        .iter()
                        .map(|c| format!("{} ({})", c.domain, c.wrap_uj.map_or("no wrap".to_string(), |w| format!("wraps at {w} uJ"))))
                        .collect();
                    out.push_str(&format!("works        {:<28} {kind:<8} {}\n", s.label(), d.join(", ")));
                    break;
                }
                Err(e) => out.push_str(&format!("unavailable  {:<28} {kind:<8} {e}\n", s.label())),
            }
        }
    }
    if !any {
        out.push_str("none available: no RAPL package zone, no NVIDIA counter or power reading, no amd-smi energy reading on this host; an arm run here gets no energy field\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{ExecOutput, SshAuth};
    use std::collections::VecDeque;

    /// A scripted command runner, named as a fake: it replays what a real tool printed, in order, and records the argv.
    struct FakeRunner {
        replies: Mutex<VecDeque<Result<CmdOutput, String>>>,
        seen: Mutex<Vec<Vec<String>>>,
    }

    fn fake(replies: Vec<Result<CmdOutput, String>>) -> Arc<FakeRunner> {
        Arc::new(FakeRunner { replies: Mutex::new(replies.into()), seen: Mutex::new(vec![]) })
    }

    fn ok(stdout: &str) -> Result<CmdOutput, String> {
        Ok(CmdOutput { exit_code: 0, stdout: stdout.into(), stderr: String::new() })
    }

    fn exit(code: i64, stderr: &str) -> Result<CmdOutput, String> {
        Ok(CmdOutput { exit_code: code, stdout: String::new(), stderr: stderr.into() })
    }

    impl CommandRunner for FakeRunner {
        fn run(&self, argv: &[String]) -> Res<CmdOutput> {
            self.seen.lock().unwrap().push(argv.to_vec());
            self.replies.lock().unwrap().pop_front().unwrap_or_else(|| Err("fake runner: script exhausted".into()))
        }
    }

    fn c(domain: &str, uj: u64, wrap: Option<u64>) -> Counter {
        Counter { domain: domain.into(), uj, wrap_uj: wrap }
    }

    /// A fake sysfs tree under a temp dir: `(directory, name, energy_uj, max_energy_range_uj)`.
    fn fake_powercap(tag: &str, zones: &[(&str, &str, u64, u64)]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("webtrain-energy-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (dir, name, e, m) in zones {
            let d = root.join(dir);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("name"), format!("{name}\n")).unwrap();
            std::fs::write(d.join("energy_uj"), format!("{e}\n")).unwrap();
            std::fs::write(d.join("max_energy_range_uj"), format!("{m}\n")).unwrap();
        }
        root
    }

    const ZONES: [(&str, &str, u64, u64); 4] = [
        ("intel-rapl:0", "package-0", 1_000_000, 262_143_328_850),
        ("intel-rapl:0:0", "core", 400_000, 262_143_328_850),
        ("intel-rapl:0:1", "dram", 50_000, 65_712_999_613),
        ("intel-rapl:1", "psys", 9_000_000, 262_143_328_850),
    ];

    #[test]
    fn rapl_reads_package_and_dram_from_a_fake_sysfs_tree_and_leaves_out_zones_that_would_count_twice() {
        let root = fake_powercap("zones", &ZONES);
        let got = Rapl::local(&root).read().unwrap();
        assert_eq!(got, vec![c("package-0", 1_000_000, Some(262_143_328_850)), c("package-0/dram", 50_000, Some(65_712_999_613))]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rapl_with_no_tree_or_no_package_zone_is_an_error_not_an_empty_reading() {
        assert!(Rapl::local(Path::new("/no/such/powercap")).read().is_err());
        let root = fake_powercap("nopkg", &[("intel-rapl:0:0", "core", 1, 2)]);
        assert!(Rapl::local(&root).read().unwrap_err().contains("no RAPL package"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rapl_over_the_transport_runs_one_quoted_find_and_parses_its_path_colon_content_lines() {
        let text = "/sys/class/powercap/intel-rapl:0/name:package-0\n/sys/class/powercap/intel-rapl:0/energy_uj:2000000\n/sys/class/powercap/intel-rapl:0/max_energy_range_uj:1000000000\n";
        let r = fake(vec![ok(text)]);
        let tree = RemotePowercap { runner: &*r, root: POWERCAP_ROOT.into() };
        assert_eq!(rapl_counters(&tree.dump().unwrap()).unwrap(), vec![c("package-0", 2_000_000, Some(1_000_000_000))]);
        let line = remote_command(&r.seen.lock().unwrap()[0]);
        assert_eq!(line, "find -L /sys/class/powercap -maxdepth 2 -type f '(' -name energy_uj -o -name max_energy_range_uj -o -name name ')' -exec grep -H . '{}' +");
    }

    #[test]
    fn a_wrap_is_added_once_and_a_backwards_counter_without_a_range_is_an_error() {
        // 900 -> 100 with range 1000: 100 + 100 = 200 uJ
        assert_eq!(delta_uj(&c("d", 900, Some(1000)), &c("d", 100, Some(1000)), 1.0).unwrap(), 200);
        assert_eq!(delta_uj(&c("d", 1000, Some(1000)), &c("d", 0, Some(1000)), 1.0).unwrap(), 0);
        assert_eq!(delta_uj(&c("d", 5, Some(1000)), &c("d", 9, Some(1000)), 1.0).unwrap(), 4);
        let e = delta_uj(&c("gpu0", 900, None), &c("gpu0", 100, None), 1.0).unwrap_err();
        assert!(e.contains("went backwards"), "{e}");
        // outside the stated range it is not a wrap either
        assert!(delta_uj(&c("d", 5000, Some(1000)), &c("d", 100, Some(1000)), 1.0).is_err());
    }

    #[test]
    fn a_wrap_that_implies_an_impossible_draw_is_a_reset_not_a_number() {
        let range = 262_143_328_850u64;
        // a reset from near the middle of the range to zero would read as 131 kJ in one second
        let e = delta_uj(&c("package-0", range / 2, Some(range)), &c("package-0", 0, Some(range)), 1.0).unwrap_err();
        assert!(e.contains("not plausible"), "{e}");
        assert!(delta_uj(&c("package-0", range - 1_000_000, Some(range)), &c("package-0", 2_000_000, Some(range)), 1.0).is_ok());
    }

    #[test]
    fn nvidia_counter_rows_become_microjoules_and_the_argv_is_the_documented_query_without_a_shell() {
        let r = fake(vec![ok("0, 1500\n1, 2500\n")]);
        let got = NvidiaCounter::new(r.clone()).read().unwrap();
        assert_eq!(got, vec![c("gpu0", 1_500_000, None), c("gpu1", 2_500_000, None)]);
        assert_eq!(r.seen.lock().unwrap()[0], argv(&NVIDIA_COUNTER_ARGV));
    }

    #[test]
    fn nvidia_unsupported_field_missing_binary_and_non_numeric_values_are_errors_with_the_reason() {
        assert!(NvidiaCounter::new(fake(vec![ok("0, [N/A]\n")])).read().unwrap_err().contains("not a number"));
        assert!(NvidiaCounter::new(fake(vec![exit(127, "cannot start")])).read().unwrap_err().contains("not installed"));
        assert!(NvidiaCounter::new(fake(vec![exit(2, "Field \"total_energy_consumption\" is not a valid field to query.")]))
            .read()
            .unwrap_err()
            .contains("not a valid field"));
        assert!(parse_smi_csv("\n").is_err());
        assert!(parse_smi_csv("0, -3").is_err());
    }

    #[test]
    fn the_trapezoid_rule_integrates_a_ramp_exactly_and_the_sampled_source_is_labelled_sampled() {
        assert_eq!(trapezoid_uj((0.0, 100.0), (2.0, 200.0)), 300.0 * 1e6);
        assert_eq!(trapezoid_uj((2.0, 100.0), (1.0, 100.0)), 0.0);
        // power 100 W then 200 W then 200 W, read at t = 0, 2, 3: 300 + 200 = 500 J
        let r = fake(vec![ok("0, 100\n"), ok("0, 200\n"), ok("0, 200\n")]);
        let t = Arc::new(Mutex::new(VecDeque::from(vec![0.0, 2.0, 3.0])));
        let clock: Arc<dyn Fn() -> f64 + Send + Sync> = Arc::new(move || t.lock().unwrap().pop_front().unwrap());
        let s = SampledPower::with_clock(r, argv(&NVIDIA_POWER_ARGV), "smi-sampled", Duration::from_secs(1), clock);
        let first = s.read().unwrap();
        let _ = s.read().unwrap();
        let last = s.read().unwrap();
        assert_eq!((first[0].uj, last[0].uj), (0, 500_000_000));
        assert_eq!((s.label(), s.kind()), ("smi-sampled", Kind::Sampled));
    }

    #[test]
    fn the_sampling_thread_starts_and_stops_cleanly() {
        let r = fake((0..200).map(|_| ok("0, 50\n")).collect());
        let s = Arc::new(SampledPower::nvidia(r.clone(), Duration::from_millis(5)));
        s.start();
        thread::sleep(Duration::from_millis(60));
        s.stop();
        s.stop();
        let n = r.seen.lock().unwrap().len();
        assert!(n >= 2, "{n}");
        thread::sleep(Duration::from_millis(30));
        assert_eq!(r.seen.lock().unwrap().len(), n, "stopped means stopped");
    }

    #[test]
    fn amd_smi_parses_the_documented_shape_is_labelled_unverified_and_refuses_anything_else() {
        let text = "GPU: 0\n    ENERGY:\n        TOTAL_ENERGY_CONSUMPTION: 131.426 J\n\nGPU: 1\n    ENERGY:\n        TOTAL_ENERGY_CONSUMPTION: 2.000 J\n";
        assert_eq!(parse_amd_smi_energy(text).unwrap(), vec![c("gpu0", 131_426_000, None), c("gpu1", 2_000_000, None)]);
        assert!(parse_amd_smi_energy("GPU: 0\n TOTAL_ENERGY_CONSUMPTION: 3 kJ\n").unwrap_err().contains("joules"));
        assert!(parse_amd_smi_energy("{\"gpu\": 0}").unwrap_err().contains("not the one the parser knows"));
        assert!(parse_amd_smi_energy("TOTAL_ENERGY_CONSUMPTION: 3 J\n").is_err());
        let s = AmdSmi::new(fake(vec![ok(text)]));
        assert!(s.label().ends_with("unverified"));
        assert_eq!(s.read().unwrap().len(), 2);
    }

    /// A source that replays two readings, named as a fake.
    struct FakeSource {
        name: &'static str,
        kind: Kind,
        reads: Mutex<VecDeque<Res<Vec<Counter>>>>,
    }

    fn src(name: &'static str, kind: Kind, reads: Vec<Res<Vec<Counter>>>) -> Arc<dyn EnergySource> {
        Arc::new(FakeSource { name, kind, reads: Mutex::new(reads.into()) })
    }

    impl EnergySource for FakeSource {
        fn label(&self) -> &str {
            self.name
        }
        fn kind(&self) -> Kind {
            self.kind
        }
        fn read(&self) -> Res<Vec<Counter>> {
            self.reads.lock().unwrap().pop_front().unwrap_or_else(|| Err("fake source: exhausted".into()))
        }
    }

    #[test]
    fn a_window_sums_domains_across_sources_handles_the_wrap_and_labels_what_it_used() {
        let cpu = src(
            "rapl",
            Kind::Counter,
            vec![Ok(vec![c("package-0", 900_000_000, Some(1_000_000_000))]), Ok(vec![c("package-0", 100_000_000, Some(1_000_000_000))])],
        );
        let gpu = src("nvml-counter", Kind::Counter, vec![Ok(vec![c("gpu0", 5_000_000, None)]), Ok(vec![c("gpu0", 305_000_000, None)])]);
        let w = Window::open(vec![vec![cpu], vec![gpu]]);
        let m = w.close_after(10.0).unwrap();
        // 200 J (wrapped) + 300 J
        assert_eq!((m.joules, m.label.as_str(), m.kind), (500.0, "rapl+nvml-counter", "counter"));
        assert_eq!(m.domains, vec![("package-0".to_string(), 200.0), ("gpu0".to_string(), 300.0)]);
        let e = m.to_record().unwrap();
        assert_eq!(
            (e.method.as_str(), e.coverage, e.total_joules, e.wall_s),
            ("rapl+nvml-counter", vec!["package-0".to_string(), "gpu0".to_string()], 500.0, 10.0)
        );
    }

    #[test]
    fn a_fallback_is_used_only_when_the_counter_before_it_fails_and_a_mixed_window_says_so() {
        let dead = src("nvml-counter", Kind::Counter, vec![Err("not a valid field".into())]);
        let sampled = src("smi-sampled", Kind::Sampled, vec![Ok(vec![c("gpu0", 0, None)]), Ok(vec![c("gpu0", 40_000_000, None)])]);
        let unused = src("never", Kind::Counter, vec![]);
        let cpu = src("rapl", Kind::Counter, vec![Ok(vec![c("package-0", 0, None)]), Ok(vec![c("package-0", 10_000_000, None)])]);
        let w = Window::open(vec![vec![cpu], vec![dead, sampled, unused]]);
        assert_eq!(w.skipped.len(), 1);
        let m = w.close_after(2.0).unwrap();
        assert_eq!((m.joules, m.label.as_str(), m.kind), (50.0, "rapl+smi-sampled", "mixed"));
    }

    #[test]
    fn a_bad_domain_fails_the_whole_window_and_a_stuck_counter_is_not_zero_joules() {
        let bad = src("nvml-counter", Kind::Counter, vec![Ok(vec![c("gpu0", 500, None)]), Ok(vec![c("gpu0", 100, None)])]);
        let e = Window::open(vec![vec![bad]]).close_after(5.0).unwrap_err();
        assert!(e.contains("went backwards"), "{e}");
        let stuck = src("amd-smi-counter-unverified", Kind::Counter, vec![Ok(vec![c("gpu0", 7, None)]), Ok(vec![c("gpu0", 7, None)])]);
        let e = Window::open(vec![vec![stuck]]).close_after(30.0).unwrap_err();
        assert!(e.contains("stuck"), "{e}");
        // the same flat counter over a very short window is just a short window
        let short = src("rapl", Kind::Counter, vec![Ok(vec![c("p", 7, None)]), Ok(vec![c("p", 7, None)])]);
        assert_eq!(Window::open(vec![vec![short]]).close_after(0.2).unwrap().joules, 0.0);
        let gone = src("rapl", Kind::Counter, vec![Ok(vec![c("p", 7, None)]), Ok(vec![c("q", 9, None)])]);
        assert!(Window::open(vec![vec![gone]]).close_after(1.0).unwrap_err().contains("missing"));
    }

    #[test]
    fn with_no_source_there_is_no_reading_and_bracket_still_runs_the_closure() {
        let dead = src("rapl", Kind::Counter, vec![Err("no tree".into())]);
        let (r, o) = bracket(vec![vec![dead]], || 7);
        assert_eq!((r, o.record, o.kind), (7, None, None));
        assert_eq!(o.notes, vec!["rapl: no tree".to_string()]);
        let one = src("rapl", Kind::Counter, vec![Ok(vec![c("package-0", 0, None)]), Ok(vec![c("package-0", 3_000_000, None)])]);
        let (r, o) = bracket(vec![vec![one]], || "ran");
        let e = o.record.unwrap();
        assert_eq!((r, e.method.as_str(), e.total_joules, o.kind), ("ran", "rapl", 3.0, Some("counter")));
        // a closing failure leaves the field None and says why
        let one = src("rapl", Kind::Counter, vec![Ok(vec![c("package-0", 9, None)]), Err("gone".into())]);
        let (_, o) = bracket(vec![vec![one]], || ());
        assert!(o.record.is_none() && o.notes[0].contains("closing reading failed"), "{:?}", o.notes);
    }

    struct FakeTransport {
        reply: String,
    }

    impl Transport for FakeTransport {
        fn exec(&self, _: &SshTarget, command: &str, _: &[(String, String)], _: Duration) -> Result<ExecOutput, String> {
            let out = if command.starts_with("nvidia-smi --query-gpu=index,total_energy_consumption") {
                self.reply.clone()
            } else {
                String::new()
            };
            let code = if out.is_empty() { 127 } else { 0 };
            Ok(ExecOutput { exit_code: code, stdout: out, stderr: String::new(), seconds: 0.0 })
        }
    }

    #[test]
    fn over_ssh_the_same_commands_run_through_the_transport() {
        let t =
            SshTarget { host: "h".into(), port: 22, user: "u".into(), auth: SshAuth::Agent, host_key_sha256: None, warpgate_target: None };
        let runner = TransportRunner { transport: FakeTransport { reply: "0, 1000\n".into() }, target: t };
        let got = NvidiaCounter::new(Arc::new(runner)).read().unwrap();
        assert_eq!(got, vec![c("gpu0", 1_000_000, None)]);
    }

    #[test]
    fn the_probe_names_what_works_and_says_none_available_when_nothing_does() {
        let dead = fake(vec![exit(127, ""), exit(127, ""), exit(127, "")]);
        let none = candidate_groups(dead, Box::new(LocalPowercap { root: "/no/such/powercap".into() }), Duration::from_secs(1));
        let text = render_probe(none);
        assert!(text.contains("unavailable") && text.contains("none available"), "{text}");
        let root = fake_powercap("probe", &ZONES);
        let ok = candidate_groups(
            fake(vec![exit(127, ""), exit(127, ""), exit(127, "")]),
            Box::new(LocalPowercap { root: root.clone() }),
            Duration::from_secs(1),
        );
        let text = render_probe(ok);
        assert!(text.contains("works") && text.contains("package-0/dram") && !text.contains("none available"), "{text}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

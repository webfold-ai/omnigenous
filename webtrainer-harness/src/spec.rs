//! Job spec: YAML in, strict validation. Unknown keys are rejected at load, so a typo never silently changes
//! what runs. The shape follows webtrainer's `state.toml` (a `training` block of `total_steps` and
//! `sec_per_step` prices a run from its step count) and Higgsfield's rule that a run is identified by the git
//! commit it came from (see [`crate::record`]).
//!
//! ```yaml
//! name: adapter-vs-lora
//! budget_usd: 15
//! quality: {metric: bits_per_byte, direction: lower, tolerance: 0.0}
//! arms:
//!   - name: lora-r16
//!     kind: gradient
//!     provider: ssh
//!     host: root@203.0.113.7
//!     cloud: runpod
//!     hardware: {profile: cuda, gpu: H100, count: 1}
//!     est_seconds: 300
//!     seeds: [0, 1, 2]
//!     command: [./gradient-arm, --seed, "{seed}"]
//! ```

use crate::term::{only, parse_yaml_text, TermExt, T};
use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Cpu,
    Vulkan,
    Cuda,
    Rocm,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Cpu => "cpu",
            Profile::Vulkan => "vulkan",
            Profile::Cuda => "cuda",
            Profile::Rocm => "rocm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fold,
    Gradient,
    Reference,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Fold => "fold",
            Kind::Gradient => "gradient",
            Kind::Reference => "reference",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Local,
    /// Any machine reachable over ssh: a RunPod pod, a DigitalOcean droplet, a Verda instance, a Slurm login node.
    Ssh,
    /// Named so a spec can say it, but there is no runner: Modal has no Rust SDK (docs: README).
    Modal,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Provider::Local => "local",
            Provider::Ssh => "ssh",
            Provider::Modal => "modal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Lower,
    Higher,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hardware {
    pub profile: Profile,
    pub gpu: Option<String>,
    pub count: u32,
    pub vcpus: Option<u32>,
    pub spot: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Training {
    pub total_steps: u64,
    pub sec_per_step: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arm {
    pub name: String,
    pub kind: Kind,
    pub provider: Provider,
    pub host: Option<String>,
    /// Who bills the run: the key into the price book ("local", "modal", "verda", "runpod", ...).
    pub cloud: String,
    pub hardware: Hardware,
    pub command: Vec<String>,
    pub seeds: Vec<i64>,
    pub est_seconds: Option<f64>,
    pub training: Option<Training>,
    pub timeout_s: u64,
    pub startup_s: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub metric: String,
    pub direction: Direction,
    pub tolerance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub name: String,
    pub description: String,
    pub budget_usd: f64,
    pub quality: Quality,
    pub arms: Vec<Arm>,
}

fn need<'a>(t: &'a T, key: &str, where_: &str) -> Res<&'a T> {
    t.get(key).ok_or_else(|| format!("{where_}: missing required key '{key}'"))
}

fn num(t: &T, where_: &str) -> Res<f64> {
    t.as_f64().ok_or_else(|| format!("{where_}: expected a number"))
}

fn pos(t: &T, where_: &str) -> Res<f64> {
    let v = num(t, where_)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{where_}: must be > 0"))
    }
}

fn nonneg(t: &T, where_: &str) -> Res<f64> {
    let v = num(t, where_)?;
    if v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("{where_}: must be >= 0"))
    }
}

fn text(t: &T, where_: &str) -> Res<String> {
    t.as_str().map(str::to_string).ok_or_else(|| format!("{where_}: expected a string"))
}

fn hardware(t: &T, where_: &str) -> Res<Hardware> {
    only(t, &["profile", "gpu", "count", "vcpus", "spot"], where_)?;
    let profile = match need(t, "profile", where_)?.as_str() {
        Some("cpu") => Profile::Cpu,
        Some("vulkan") => Profile::Vulkan,
        Some("cuda") => Profile::Cuda,
        Some("rocm") => Profile::Rocm,
        other => return Err(format!("{where_}.profile: {other:?} is not one of cpu, vulkan, cuda, rocm")),
    };
    let gpu = t.get("gpu").map(|g| text(g, &format!("{where_}.gpu"))).transpose()?;
    match (profile, &gpu) {
        (Profile::Cpu, Some(_)) => return Err(format!("{where_}: a cpu profile cannot name a gpu")),
        (p, None) if p != Profile::Cpu => return Err(format!("{where_}: profile '{}' needs a 'gpu' name", p.name())),
        _ => {}
    }
    let count = match t.get("count") {
        Some(c) => pos(c, &format!("{where_}.count"))? as u32,
        None => 1,
    };
    let vcpus = t.get("vcpus").map(|v| pos(v, &format!("{where_}.vcpus")).map(|x| x as u32)).transpose()?;
    let spot = match t.get("spot") {
        Some(s) => s.as_bool().ok_or_else(|| format!("{where_}.spot: expected true or false"))?,
        None => false,
    };
    Ok(Hardware { profile, gpu, count, vcpus, spot })
}

fn arm(t: &T, where_: &str) -> Res<Arm> {
    only(
        t,
        &["name", "kind", "provider", "host", "cloud", "hardware", "command", "seeds", "est_seconds", "training",
          "timeout_s", "startup_s"],
        where_,
    )?;
    let name = text(need(t, "name", where_)?, &format!("{where_}.name"))?;
    let kind = match need(t, "kind", where_)?.as_str() {
        Some("fold") => Kind::Fold,
        Some("gradient") => Kind::Gradient,
        Some("reference") => Kind::Reference,
        other => return Err(format!("{where_}.kind: {other:?} is not one of fold, gradient, reference")),
    };
    let provider = match t.get("provider").map(|p| p.as_str()) {
        None | Some(Some("local")) => Provider::Local,
        Some(Some("ssh")) => Provider::Ssh,
        Some(Some("modal")) => Provider::Modal,
        Some(other) => return Err(format!("{where_}.provider: {other:?} is not one of local, ssh, modal")),
    };
    let host = t.get("host").map(|h| text(h, &format!("{where_}.host"))).transpose()?;
    if provider == Provider::Ssh && host.is_none() {
        return Err(format!("{where_}: provider ssh needs a 'host'"));
    }
    if provider != Provider::Ssh && host.is_some() {
        return Err(format!("{where_}: 'host' only applies to provider ssh"));
    }
    let cloud = match t.get("cloud") {
        Some(c) => text(c, &format!("{where_}.cloud"))?,
        None => match provider {
            Provider::Local => "local".to_string(),
            Provider::Modal => "modal".to_string(),
            Provider::Ssh => return Err(format!("{where_}: provider ssh needs a 'cloud' (who bills it: runpod, verda, ...)")),
        },
    };
    let command: Vec<String> = need(t, "command", where_)?
        .as_arr()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{where_}.command: expected a non-empty list (an argv, never a shell string)"))?
        .iter()
        .map(|c| match c {
            T::B(_) => c_to_string(c).ok_or_else(|| format!("{where_}.command: items must be scalars")),
            _ => Err(format!("{where_}.command: items must be scalars")),
        })
        .collect::<Res<_>>()?;
    let seeds: Vec<i64> = match t.get("seeds") {
        None => vec![0],
        Some(s) => s
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| format!("{where_}.seeds: expected a non-empty list of integers"))?
            .iter()
            .map(|x| x.as_i64().ok_or_else(|| format!("{where_}.seeds: expected integers")))
            .collect::<Res<_>>()?,
    };
    let training = match t.get("training") {
        None => None,
        Some(tr) => {
            let w = format!("{where_}.training");
            only(tr, &["total_steps", "sec_per_step"], &w)?;
            Some(Training {
                total_steps: pos(need(tr, "total_steps", &w)?, &format!("{w}.total_steps"))? as u64,
                sec_per_step: pos(need(tr, "sec_per_step", &w)?, &format!("{w}.sec_per_step"))?,
            })
        }
    };
    let est_seconds = t.get("est_seconds").map(|e| pos(e, &format!("{where_}.est_seconds"))).transpose()?;
    if est_seconds.is_none() && training.is_none() {
        return Err(format!("{where_}: give 'est_seconds' or a 'training' block so the run can be priced first"));
    }
    let timeout_s = match t.get("timeout_s") {
        Some(x) => pos(x, &format!("{where_}.timeout_s"))? as u64,
        None => 3600,
    };
    let startup_s = t.get("startup_s").map(|x| nonneg(x, &format!("{where_}.startup_s"))).transpose()?;
    Ok(Arm {
        name,
        kind,
        provider,
        host,
        cloud,
        hardware: hardware(need(t, "hardware", where_)?, &format!("{where_}.hardware"))?,
        command,
        seeds,
        est_seconds,
        training,
        timeout_s,
        startup_s,
    })
}

/// A command item as the string it will be passed as. Numbers and booleans in YAML (`--rank, 16`) are
/// accepted and passed as their source text.
fn c_to_string(t: &T) -> Option<String> {
    use hashtrinity::codec::syntax::Atom;
    match t {
        T::B(Atom::Str(x)) | T::B(Atom::Num(x)) => Some(x.clone()),
        T::B(Atom::Bool(x)) => Some(x.to_string()),
        _ => None,
    }
}

pub fn parse_job(src: &str) -> Res<Job> {
    let t = parse_yaml_text(src)?;
    only(&t, &["name", "description", "budget_usd", "quality", "arms"], "job")?;
    let q = need(&t, "quality", "job")?;
    only(q, &["metric", "direction", "tolerance"], "quality")?;
    let direction = match need(q, "direction", "quality")?.as_str() {
        Some("lower") => Direction::Lower,
        Some("higher") => Direction::Higher,
        other => return Err(format!("quality.direction: {other:?} is not one of lower, higher")),
    };
    let quality = Quality {
        metric: text(need(q, "metric", "quality")?, "quality.metric")?,
        direction,
        tolerance: match q.get("tolerance") {
            Some(x) => nonneg(x, "quality.tolerance")?,
            None => 0.0,
        },
    };
    let arms_t = need(&t, "arms", "job")?
        .as_arr()
        .filter(|a| !a.is_empty())
        .ok_or("arms: expected a non-empty list")?;
    let arms: Vec<Arm> = arms_t.iter().enumerate().map(|(n, a)| arm(a, &format!("arms[{n}]"))).collect::<Res<_>>()?;
    for (n, a) in arms.iter().enumerate() {
        if arms[..n].iter().any(|p| p.name == a.name) {
            return Err(format!("arms: duplicate name '{}'", a.name));
        }
    }
    Ok(Job {
        name: text(need(&t, "name", "job")?, "name")?,
        description: t.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string(),
        budget_usd: pos(need(&t, "budget_usd", "job")?, "budget_usd")?,
        quality,
        arms,
    })
}

pub fn load_job(path: &str) -> Res<Job> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse_job(&src).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: &str = "\
name: t
budget_usd: 15
quality: {metric: bpb, direction: lower, tolerance: 0.01}
arms:
  - name: g
    kind: gradient
    provider: ssh
    host: root@h
    cloud: runpod
    hardware: {profile: cuda, gpu: H100, count: 2}
    est_seconds: 300
    seeds: [0, 1]
    command: [./g, --seed, \"{seed}\", --rank, 16]
  - name: f
    kind: fold
    hardware: {profile: cpu, vcpus: 8}
    training: {total_steps: 100, sec_per_step: 0.5}
    command: [./f]
";

    #[test]
    fn parses_a_valid_job() {
        let j = parse_job(OK).unwrap();
        assert_eq!(j.name, "t");
        assert_eq!(j.arms.len(), 2);
        assert_eq!(j.arms[0].provider, Provider::Ssh);
        assert_eq!(j.arms[0].cloud, "runpod");
        assert_eq!(j.arms[0].hardware.count, 2);
        assert_eq!(j.arms[0].command, vec!["./g", "--seed", "{seed}", "--rank", "16"]);
        assert_eq!(j.arms[1].provider, Provider::Local);
        assert_eq!(j.arms[1].cloud, "local");
        assert_eq!(j.arms[1].training, Some(Training { total_steps: 100, sec_per_step: 0.5 }));
        assert_eq!(j.quality.direction, Direction::Lower);
    }

    fn err(src: &str) -> String {
        parse_job(src).unwrap_err()
    }

    #[test]
    fn rejects_unknown_keys_anywhere() {
        assert!(err(&format!("{OK}extra: 1\n")).contains("unknown key 'extra'"));
        assert!(err(&OK.replace("est_seconds: 300", "est_seconds: 300\n    typo: 1")).contains("unknown key 'typo'"));
        assert!(err(&OK.replace("count: 2", "count: 2, bogus: 1")).contains("unknown key 'bogus'"));
    }

    #[test]
    fn rejects_unpriceable_and_inconsistent_arms() {
        assert!(err(&OK.replace("    est_seconds: 300\n", "")).contains("est_seconds"));
        assert!(err(&OK.replace("    host: root@h\n", "")).contains("needs a 'host'"));
        assert!(err(&OK.replace("    cloud: runpod\n", "")).contains("needs a 'cloud'"));
        assert!(err(&OK.replace("profile: cuda, gpu: H100, ", "profile: cuda, ")).contains("needs a 'gpu'"));
        assert!(err(&OK.replace("profile: cpu, vcpus: 8", "profile: cpu, gpu: L4")).contains("cannot name a gpu"));
        assert!(err(&OK.replace("name: f\n", "name: g\n")).contains("duplicate name"));
        assert!(err(&OK.replace("budget_usd: 15", "budget_usd: 0")).contains("must be > 0"));
        assert!(err(&OK.replace("kind: fold", "kind: magic")).contains("kind"));
    }
}

//! The submission surface: a run spec derived from the dev environment, handed to roadrunner.
//!
//! This is the velda idea taken as an idea: a job is submitted from the environment the developer
//! already has (the lockfile, the toolchain, the composed config -- see [`crate::devenv`]) with no
//! Dockerfile, no image build and no hand-written manifest. The image a step names is still the
//! image the executor runs; what is derived is the *identity* of the job and the job document.
//!
//! [`JobRequest`] is the subset of roadrunner's `JobSpec` a pipeline step supplies. The job id is
//! not in it: roadrunner's queue client assigns it (`JobId::new()` in `runner-protocol`), and a
//! pipeline has no business minting one. When this repository depends on `runner-protocol`
//! directly, that type replaces this DTO -- the field names are its wire names.

use crate::devenv::DevEnvironment;
use crate::pipeline::{Pipeline, Resources, Step};
use crate::record::{step_key, StepKey};
use iotadb::experiment::Fingerprint;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Where a job's source comes from: a repository pinned to a commit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    /// An `https://` remote.
    pub repo_url: String,
    /// 40 lowercase hex characters.
    pub commit: String,
    /// Directory inside the repository the workdir is rooted at (empty for the root).
    #[serde(default)]
    pub subdir: String,
}

impl Source {
    /// A source at the repository root.
    #[must_use]
    pub fn new(repo_url: impl Into<String>, commit: impl Into<String>) -> Self {
        Source { repo_url: repo_url.into(), commit: commit.into(), subdir: String::new() }
    }
}

/// Whether a job's inputs are reviewed or come from an untrusted party.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustClass {
    /// Reviewed.
    Trusted,
    /// Unreviewed (a fork PR, a pipeline change under review).
    Untrusted,
}

/// Egress policy. `None` is the only default; anything else is an explicit opt-in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum NetworkPolicy {
    /// No network at all.
    None,
    /// Egress only to these `host[:port]` destinations.
    Allowlist {
        /// The destinations.
        hosts: Vec<String>,
    },
    /// No restriction. Requires [`TrustClass::Trusted`].
    Unrestricted,
}

/// Resource limits, in the executor's units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// Bytes.
    pub memory_limit_bytes: Option<u64>,
    /// Fraction of CPU cores.
    pub cpu_limit: Option<f32>,
    /// Inclusive CPU index range.
    pub cpuset_cpus: Option<(usize, usize)>,
}

/// The job document a step submits: roadrunner's `JobSpec` without the id the queue assigns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRequest {
    /// The executor kind the runner must offer (`"oci"`).
    pub executor: String,
    /// The OCI image reference.
    pub image: String,
    /// The command inside the image.
    pub command: Vec<String>,
    /// Environment, sorted.
    pub env: Vec<(String, String)>,
    /// Relative to the mounted source directory.
    pub workdir: Option<String>,
    /// Trust class.
    pub trust_class: TrustClass,
    /// Egress policy.
    pub network: NetworkPolicy,
    /// Resource limits.
    pub resources: ResourceLimits,
    /// Seconds.
    pub timeout_secs: Option<u64>,
    /// The pinned source.
    pub source: Option<Source>,
}

impl JobRequest {
    /// The safety checks roadrunner's own `JobSpec::validate` performs.
    ///
    /// # Errors
    /// An empty image or command, a workdir with `..`, or an untrusted job asking for unrestricted
    /// network.
    pub fn validate(&self) -> Result<(), String> {
        if self.image.trim().is_empty() {
            return Err("job: image must not be empty".into());
        }
        if self.command.is_empty() {
            return Err("job: command must not be empty".into());
        }
        if self.executor.trim().is_empty() {
            return Err("job: executor must not be empty".into());
        }
        if let Some(w) = &self.workdir {
            if w.starts_with('/') || w.split('/').any(|seg| seg == "..") {
                return Err(format!("job: workdir must be relative with no `..`, got {w:?}"));
            }
        }
        if self.trust_class == TrustClass::Untrusted && self.network == NetworkPolicy::Unrestricted {
            return Err("job: an untrusted job cannot request unrestricted network".into());
        }
        if let Some(s) = &self.source {
            if s.commit.len() != 40 || !s.commit.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                return Err(format!("job: source commit must be 40 lowercase hex, got {:?}", s.commit));
            }
            if !s.repo_url.starts_with("https://") {
                return Err(format!("job: source repo_url must be https://, got {:?}", s.repo_url));
            }
        }
        Ok(())
    }

    /// The document as one JSON value.
    ///
    /// # Errors
    /// A serialization failure (impossible for this shape, kept in the signature for callers).
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }
}

/// One step, ready to submit.
#[derive(Clone, Debug, PartialEq)]
pub struct RunSpec {
    /// The pipeline's name.
    pub pipeline: String,
    /// The pipeline's digest.
    pub pipeline_digest: String,
    /// The step's name.
    pub step: String,
    /// The record key this job will write.
    pub fingerprint: Fingerprint,
    /// The dev environment the job was derived from.
    pub environment_digest: String,
    /// The job document.
    pub job: JobRequest,
}

impl RunSpec {
    /// Derive a step's job from the pipeline, the dev environment and the already-computed
    /// upstream fingerprints.
    #[must_use]
    pub fn derive(
        pipeline: &Pipeline,
        step: &Step,
        env: &DevEnvironment,
        fingerprints: &BTreeMap<String, Fingerprint>,
        source: Option<Source>,
        trust: TrustClass,
    ) -> RunSpec {
        let key: StepKey = step_key(pipeline, step, fingerprints, env);
        RunSpec {
            pipeline: pipeline.name.clone(),
            pipeline_digest: pipeline.digest().to_string(),
            step: step.name.clone(),
            fingerprint: key.fingerprint(),
            environment_digest: env.digest.clone(),
            job: JobRequest {
                executor: "oci".into(),
                image: step.image.clone(),
                command: step.command.clone(),
                env: step.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                workdir: None,
                trust_class: trust,
                network: NetworkPolicy::None,
                resources: resource_limits(step.resources),
                timeout_secs: step.timeout_secs,
                source,
            },
        }
    }
}

/// Translate a pipeline's resource request into the executor's limits. A CPU fraction is not a
/// cpuset, so `cpuset_cpus` stays unset; MiB becomes bytes.
#[must_use]
pub fn resource_limits(resources: Resources) -> ResourceLimits {
    ResourceLimits {
        memory_limit_bytes: resources.memory_mb.map(|m| m.saturating_mul(1024 * 1024)),
        cpu_limit: resources.cpu,
        cpuset_cpus: None,
    }
}

/// Where a submission went.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Submission {
    /// The queue's job id (assigned by the client, echoed back).
    pub job_id: String,
}

/// The boundary a submitter implements: hand one job document over, get its id back.
pub trait Submitter {
    /// Submit `job`.
    ///
    /// # Errors
    /// A refusal or a transport failure, as text.
    fn submit(&self, job: &JobRequest) -> Result<Submission, String>;
}

/// A submitter that keeps what it was given, for tests and dry runs.
#[derive(Default)]
pub struct RecordingSubmitter {
    jobs: std::cell::RefCell<Vec<JobRequest>>,
}

impl RecordingSubmitter {
    /// What was submitted, in order.
    #[must_use]
    pub fn jobs(&self) -> Vec<JobRequest> {
        self.jobs.borrow().clone()
    }
}

impl Submitter for RecordingSubmitter {
    fn submit(&self, job: &JobRequest) -> Result<Submission, String> {
        job.validate()?;
        self.jobs.borrow_mut().push(job.clone());
        Ok(Submission { job_id: format!("recorded-{}", self.jobs.borrow().len()) })
    }
}

/// A submitter that runs a program, writes the job JSON to its stdin, and reads the job id from
/// its stdout. This is the boundary to a roadrunner client binary (`roadrunner-submit` is the
/// expected name; the queue client in `lease-client-iotadb` is what such a binary wraps).
pub struct CommandSubmitter {
    /// The program to run.
    pub program: String,
    /// Its arguments.
    pub args: Vec<String>,
}

impl CommandSubmitter {
    /// The default: `roadrunner-submit`, from `PATH`.
    #[must_use]
    pub fn roadrunner() -> Self {
        CommandSubmitter { program: "roadrunner-submit".into(), args: Vec::new() }
    }
}

impl Submitter for CommandSubmitter {
    fn submit(&self, job: &JobRequest) -> Result<Submission, String> {
        job.validate()?;
        let json = job.to_json()?;
        let mut child = std::process::Command::new(&self.program)
            .args(&self.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("submit: {}: {e}", self.program))?;
        {
            use std::io::Write;
            let stdin = child.stdin.as_mut().ok_or("submit: no stdin")?;
            stdin.write_all(json.as_bytes()).map_err(|e| format!("submit: {e}"))?;
        }
        let out = child.wait_with_output().map_err(|e| format!("submit: {e}"))?;
        if !out.status.success() {
            return Err(format!("submit: {} exited {}: {}", self.program, out.status, String::from_utf8_lossy(&out.stderr).trim()));
        }
        let job_id = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if job_id.is_empty() {
            return Err("submit: the client printed no job id".into());
        }
        Ok(Submission { job_id })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::fingerprints;

    const P: &str = r#"
name: t
steps:
  - name: a
    image: img-a
    command: [run, a]
    inputs: [{name: raw, kind: dataset, digest: sha256:aaaa}]
    outputs: [{name: out, kind: artifact}]
    resources: {cpu: 2.0, memory_mb: 128}
    timeout_secs: 60
"#;

    fn env(tmp: &std::path::Path) -> DevEnvironment {
        std::fs::write(tmp.join("Cargo.lock"), "lock").unwrap();
        DevEnvironment::discover_at(tmp, Some("0123456789abcdef0123456789abcdef01234567".into())).unwrap()
    }

    #[test]
    fn the_dev_environment_is_the_job_identity() {
        let dir = tempfile::tempdir().unwrap();
        let env = env(dir.path());
        let p = Pipeline::parse(P).unwrap();
        let fps = fingerprints(&p, &env);
        let source = Source::new("https://github.com/webfold-ai/omnigenous", "0123456789abcdef0123456789abcdef01234567");
        let spec = RunSpec::derive(&p, p.step("a").unwrap(), &env, &fps, Some(source), TrustClass::Untrusted);
        assert_eq!(spec.environment_digest, env.digest);
        assert_eq!(spec.job.image, "img-a");
        assert_eq!(spec.job.executor, "oci");
        assert_eq!(spec.job.resources.memory_limit_bytes, Some(128 * 1024 * 1024));
        assert_eq!(spec.job.resources.cpu_limit, Some(2.0));
        assert_eq!(spec.job.network, NetworkPolicy::None);
        spec.job.validate().unwrap();
        let json = spec.job.to_json().unwrap();
        assert!(json.contains("\"trust_class\": \"untrusted\""));
        assert!(json.contains("\"kind\": \"none\""));
        assert!(!json.contains("job_id"));
    }

    #[test]
    fn an_untrusted_job_cannot_ask_for_the_open_network() {
        let job = JobRequest {
            executor: "oci".into(),
            image: "i".into(),
            command: vec!["x".into()],
            env: vec![],
            workdir: None,
            trust_class: TrustClass::Untrusted,
            network: NetworkPolicy::Unrestricted,
            resources: ResourceLimits::default(),
            timeout_secs: None,
            source: None,
        };
        assert!(job.validate().unwrap_err().contains("unrestricted network"));
    }

    #[test]
    fn a_submitter_receives_the_document() {
        let dir = tempfile::tempdir().unwrap();
        let env = env(dir.path());
        let p = Pipeline::parse(P).unwrap();
        let fps = fingerprints(&p, &env);
        let spec = RunSpec::derive(&p, p.step("a").unwrap(), &env, &fps, None, TrustClass::Trusted);
        let sub = RecordingSubmitter::default();
        let done = sub.submit(&spec.job).unwrap();
        assert_eq!(done.job_id, "recorded-1");
        assert_eq!(sub.jobs().len(), 1);
    }
}

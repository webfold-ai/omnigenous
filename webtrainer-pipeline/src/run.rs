//! Executing a pipeline: one step at a time, in the derived order, with the record as the cache.
//!
//! The loop is the same for every step: compute the step's fingerprint from the pipeline, the
//! resolved inputs, the code revision and the command; ask the record whether that fingerprint
//! already ran; if it did, skip the step and say which run materialized it; if it did not, submit
//! the derived job, execute it, record it, and retry on failure while the step's `retries` allow.
//!
//! Skipping is safe because the fingerprint folds the producer's own fingerprint transitively:
//! a change anywhere upstream changes every downstream key. A failed run is never a cache hit --
//! [`crate::record::IotadbSink`] only returns completed runs.

use crate::devenv::DevEnvironment;
use crate::pipeline::{Pipeline, Step};
use crate::record::{pipeline_records, step_key, step_records, PipelineRecords, RecordSink, StepOutcome, StepRecords};
use crate::submit::{RunSpec, Source, TrustClass};
use iotadb::experiment::Fingerprint;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

/// Runs one step's job. The pipeline does not care how: a container through roadrunner, a local
/// process, or a recorded outcome in a test.
pub trait Executor {
    /// Execute `step` as described by `spec`.
    ///
    /// # Errors
    /// When the step could not be started or its result could not be read.
    fn run(&self, step: &Step, spec: &RunSpec) -> Result<StepOutcome, String>;
}

/// A local process executor: runs the step's command in `cwd`, with its env, and reads a small
/// line protocol from its output for the outputs and metrics the record needs:
///
/// ```text
/// ::metric <name> <value>
/// ::output <dataset|artifact> <name> <digest> <bytes>
/// ```
///
/// Everything else is the log. Bytes read/written are not measured by this executor and are
/// recorded as 0 rather than estimated; utilisation is absent for the same reason.
pub struct ProcessExecutor {
    /// The working directory.
    pub cwd: PathBuf,
}

impl Executor for ProcessExecutor {
    fn run(&self, step: &Step, _spec: &RunSpec) -> Result<StepOutcome, String> {
        let (program, args) = step.command.split_first().ok_or_else(|| format!("step '{}': empty command", step.name))?;
        let started = Instant::now();
        let out = std::process::Command::new(program)
            .args(args)
            .envs(&step.env)
            .current_dir(&self.cwd)
            .output()
            .map_err(|e| format!("step '{}': {program}: {e}", step.name))?;
        let wall_ms = started.elapsed().as_millis() as u64;
        let mut log = out.stdout.clone();
        log.extend_from_slice(&out.stderr);
        let text = String::from_utf8_lossy(&log);
        let mut metrics = Vec::new();
        let mut outputs = Vec::new();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("::metric") => {
                    if let (Some(name), Some(value)) = (parts.next(), parts.next()) {
                        if let Ok(value) = value.parse::<f64>() {
                            metrics.push((name.to_string(), value));
                        }
                    }
                }
                Some("::output") => {
                    if let (Some(kind), Some(name), Some(digest), Some(bytes)) = (parts.next(), parts.next(), parts.next(), parts.next()) {
                        let kind = match kind {
                            "dataset" => crate::pipeline::AssetKind::Dataset,
                            "artifact" => crate::pipeline::AssetKind::Artifact,
                            other => return Err(format!("step '{}': unknown output kind {other:?}", step.name)),
                        };
                        outputs.push(crate::record::OutputArtifact {
                            name: name.to_string(),
                            kind,
                            digest: digest.to_string(),
                            bytes: bytes.parse().unwrap_or(0),
                        });
                    }
                }
                _ => {}
            }
        }
        Ok(StepOutcome {
            exit_code: out.status.code().unwrap_or(-1),
            wall_ms,
            bytes_read: 0,
            bytes_written: log.len() as u64,
            utilisation: None,
            metrics,
            outputs,
            log,
        })
    }
}

/// A recorded executor for tests: canned outcomes per step, consumed in call order (the last
/// repeats), with the call log kept.
#[derive(Default)]
pub struct RecordingExecutor {
    outcomes: BTreeMap<String, Vec<StepOutcome>>,
    calls: std::cell::RefCell<Vec<String>>,
}

impl RecordingExecutor {
    /// Nothing recorded.
    #[must_use]
    pub fn new() -> Self {
        RecordingExecutor::default()
    }

    /// Queue outcomes for `step`, tried in order.
    #[must_use]
    pub fn with(mut self, step: &str, outcomes: Vec<StepOutcome>) -> Self {
        self.outcomes.insert(step.to_string(), outcomes);
        self
    }

    /// The steps executed, in order (retries included).
    #[must_use]
    pub fn calls(&self) -> Vec<String> {
        self.calls.borrow().clone()
    }
}

impl Executor for RecordingExecutor {
    fn run(&self, step: &Step, _spec: &RunSpec) -> Result<StepOutcome, String> {
        let n = {
            let mut calls = self.calls.borrow_mut();
            calls.push(step.name.clone());
            calls.iter().filter(|s| **s == step.name).count() - 1
        };
        let list = self.outcomes.get(&step.name).ok_or_else(|| format!("no outcome recorded for '{}'", step.name))?;
        let outcome = list.get(n).or_else(|| list.last()).ok_or_else(|| format!("no outcome recorded for '{}'", step.name))?;
        Ok(outcome.clone())
    }
}

/// What happened to one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepStatus {
    /// It ran, after this many attempts (1 = first time).
    Executed {
        /// Attempts made.
        attempts: u32,
    },
    /// It did not run: the record already holds a completed run for this key.
    Cached {
        /// The run that materialized it.
        run_id: String,
    },
}

/// One step's line in the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepReport {
    /// The step name.
    pub step: String,
    /// The fingerprint key (hex).
    pub fingerprint: String,
    /// Executed or cached.
    pub status: StepStatus,
}

/// The whole run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunReport {
    /// The pipeline's name.
    pub pipeline: String,
    /// The pipeline's digest.
    pub digest: String,
    /// Steps that ran.
    pub executed: usize,
    /// Steps skipped because the record already had them.
    pub skipped: usize,
    /// Per step, in execution order.
    pub steps: Vec<StepReport>,
}

/// Why a pipeline run stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunError {
    /// The step that failed.
    pub step: String,
    /// What failed.
    pub message: String,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pipeline step '{}': {}", self.step, self.message)
    }
}

impl std::error::Error for RunError {}

/// Run every step of `pipeline` in order, skipping the ones the record already holds.
///
/// # Errors
/// [`RunError`] when a step exhausts its retries, when an executor fails, or when the record
/// refuses a write.
pub fn run_pipeline(
    pipeline: &Pipeline,
    env: &DevEnvironment,
    source: Option<Source>,
    executor: &dyn Executor,
    sink: &mut dyn RecordSink,
) -> Result<RunReport, RunError> {
    let fingerprints = crate::record::fingerprints(pipeline, env);
    let pipeline_run_id = pipeline_records(pipeline, env, &[]).run.run_id;
    let mut collected: Vec<StepRecords> = Vec::new();
    let mut steps: Vec<StepReport> = Vec::new();
    let mut executed = 0usize;
    let mut skipped = 0usize;

    for &index in &pipeline.order {
        let step = &pipeline.steps[index];
        let key = step_key(pipeline, step, &fingerprints, env);
        let fp: Fingerprint = key.fingerprint();
        let prior = sink.prior_runs(&fp).map_err(|message| RunError { step: step.name.clone(), message })?;
        if let Some(first) = prior.first() {
            skipped += 1;
            steps.push(StepReport {
                step: step.name.clone(),
                fingerprint: fp.key(),
                status: StepStatus::Cached { run_id: first.run_id.clone() },
            });
            continue;
        }

        let spec = RunSpec::derive(pipeline, step, env, &fingerprints, source.clone(), TrustClass::Trusted);
        let mut attempt = 0u32;
        loop {
            let outcome = executor.run(step, &spec).map_err(|message| RunError { step: step.name.clone(), message })?;
            let records = step_records(pipeline, step, &fingerprints, env, attempt, &outcome, &pipeline_run_id, index as u32)
                .map_err(|message| RunError { step: step.name.clone(), message })?;
            let failed = outcome.exit_code != 0;
            sink.record_step(&records).map_err(|message| RunError { step: step.name.clone(), message })?;
            collected.push(records);
            if !failed || attempt >= step.retries {
                if failed {
                    return Err(RunError {
                        step: step.name.clone(),
                        message: format!("exited {} after {} attempt(s)", outcome.exit_code, attempt + 1),
                    });
                }
                break;
            }
            attempt += 1;
        }
        executed += 1;
        steps.push(StepReport { step: step.name.clone(), fingerprint: fp.key(), status: StepStatus::Executed { attempts: attempt + 1 } });
    }

    if executed > 0 {
        let records: PipelineRecords = pipeline_records(pipeline, env, &collected);
        sink.record_pipeline(&records).map_err(|message| RunError { step: "<pipeline>".into(), message })?;
    }

    Ok(RunReport { pipeline: pipeline.name.clone(), digest: pipeline.digest().to_string(), executed, skipped, steps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{AssetKind, Pipeline};
    use crate::record::OutputArtifact;
    use iotadb::experiment::PriorRun;
    use std::cell::RefCell;

    const P: &str = r#"
name: t
steps:
  - {name: a, image: img-a, command: [run, a], inputs: [{name: raw, kind: dataset, digest: sha256:aaaa}], outputs: [{name: out, kind: artifact}]}
  - {name: b, image: img-b, command: [run, b], inputs: [{name: out, kind: artifact}], outputs: [{name: final, kind: artifact}]}
"#;

    fn env() -> DevEnvironment {
        DevEnvironment { root: ".".into(), code_rev: Some("0123456789abcdef".into()), files: vec![], digest: "sha256:env".into() }
    }

    fn outcome_for(step: &str) -> StepOutcome {
        let name = if step == "a" { "out" } else { "final" };
        StepOutcome {
            outputs: vec![OutputArtifact { name: name.into(), kind: AssetKind::Artifact, digest: "sha256:feed".into(), bytes: 1 }],
            ..StepOutcome::ok(5)
        }
    }

    #[derive(Default)]
    struct MemorySink {
        runs: RefCell<BTreeMap<String, Vec<PriorRun>>>,
        written: RefCell<Vec<String>>,
    }

    impl RecordSink for MemorySink {
        fn prior_runs(&self, fingerprint: &Fingerprint) -> Result<Vec<PriorRun>, String> {
            Ok(self.runs.borrow().get(&fingerprint.key()).cloned().unwrap_or_default())
        }

        fn record_step(&mut self, records: &StepRecords) -> Result<(), String> {
            let mut runs = self.runs.borrow_mut();
            let entry = runs.entry(records.fingerprint.key()).or_default();
            entry.push(PriorRun {
                run_id: records.run.run_id.clone(),
                source_format: "test".into(),
                source_ref: "test".into(),
                started_at: None,
                score: None,
                rev: entry.len() as u64,
                ts_ms: 0,
            });
            self.written.borrow_mut().push(records.run.run_id.clone());
            Ok(())
        }
    }

    #[test]
    fn a_second_run_skips_every_unchanged_step() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let exec = RecordingExecutor::new().with("a", vec![outcome_for("a")]).with("b", vec![outcome_for("b")]);
        let mut sink = MemorySink::default();

        let first = run_pipeline(&p, &env, None, &exec, &mut sink).unwrap();
        assert_eq!((first.executed, first.skipped), (2, 0));
        assert_eq!(exec.calls(), vec!["a", "b"]);

        let second = run_pipeline(&p, &env, None, &exec, &mut sink).unwrap();
        assert_eq!((second.executed, second.skipped), (0, 2));
        assert_eq!(exec.calls(), vec!["a", "b"], "the executor must not be called again");
        assert!(matches!(second.steps[0].status, StepStatus::Cached { .. }));
    }

    #[test]
    fn a_changed_command_is_a_new_key_and_runs_again() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let exec = RecordingExecutor::new().with("a", vec![outcome_for("a")]).with("b", vec![outcome_for("b")]);
        let mut sink = MemorySink::default();
        run_pipeline(&p, &env, None, &exec, &mut sink).unwrap();

        let mut changed = p.clone();
        changed.steps[0].command.push("--flag".into());
        let again = run_pipeline(&changed, &env, None, &exec, &mut sink).unwrap();
        assert_eq!(again.executed, 2, "a new command changes a's key, and b's through a");
    }

    #[test]
    fn a_failed_step_retries_then_succeeds() {
        let p = Pipeline::parse(P).unwrap();
        let mut p = p;
        p.steps[0].retries = 1;
        let env = env();
        let failed = StepOutcome { exit_code: 1, ..outcome_for("a") };
        let exec = RecordingExecutor::new().with("a", vec![failed, outcome_for("a")]).with("b", vec![outcome_for("b")]);
        let mut sink = MemorySink::default();
        let report = run_pipeline(&p, &env, None, &exec, &mut sink).unwrap();
        assert_eq!(report.steps[0].status, StepStatus::Executed { attempts: 2 });
        assert_eq!(exec.calls(), vec!["a", "a", "b"]);
        // The failed attempt and the successful one are both in the record.
        assert_eq!(sink.written.borrow().len(), 3);
    }

    #[test]
    fn a_step_that_exhausts_its_retries_stops_the_pipeline() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let failed = StepOutcome { exit_code: 7, ..outcome_for("a") };
        let exec = RecordingExecutor::new().with("a", vec![failed]).with("b", vec![outcome_for("b")]);
        let mut sink = MemorySink::default();
        let err = run_pipeline(&p, &env, None, &exec, &mut sink).unwrap_err();
        assert_eq!(err.step, "a");
        assert!(err.message.contains("exited 7"));
        assert_eq!(exec.calls(), vec!["a"], "b must not run after a failed a");
    }
}

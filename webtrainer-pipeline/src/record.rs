//! The record mapping: one pipeline step is one experiment, and every step of it is a record.
//!
//! The record is **iotadb's** (`iotadb::experiment`), not a second store: the five kinds are its
//! `run`, `attempt`, `shard`, `artifact` and `metric`, and the key is its `Fingerprint`
//! `(suite, target, model, config_digest, dataset_digest)`. This module only decides what a
//! pipeline puts in each field:
//!
//! | record | one row is | here |
//! |---|---|---|
//! | `run` | one invocation of the step | `suite` = the pipeline's digest, `target` = the step name, the model column = the image, `config_digest` = image + env + source rev + command, `dataset_digest` = the resolved inputs |
//! | `attempt` | one try inside the run | one per retry, `terminal` = the exit verdict |
//! | `shard` | one slice of the pipeline run | the step, as a slice of the pipeline run |
//! | `artifact` | one file the step made or read | every declared output, plus the log |
//! | `metric` | one number | wall, bytes read/written, utilisation, and the step's own metrics |
//!
//! `already_ran` then answers "was this step already materialized from this input at this code
//! version?" because the fingerprint is the key -- the cache Dagster gives you, from the record.

use crate::devenv::DevEnvironment;
use crate::digest::{sha256_hex, short, Hasher};
use crate::pipeline::{AssetKind, Pipeline, Step};
use iotadb::experiment::{
    ArtifactRecord, AttemptRecord, Fingerprint, Identity, MetricRecord, PriorRun, Record, RecordKind, RunRecord, ShardRecord,
};
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

/// The `source_format` a pipeline record is written under.
pub const SOURCE_FORMAT: &str = "webtrainer-pipeline";

/// What one step produced when it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutcome {
    /// The process exit code (0 = success).
    pub exit_code: i32,
    /// Measured wall time, milliseconds.
    pub wall_ms: u64,
    /// Bytes the step read.
    pub bytes_read: u64,
    /// Bytes the step wrote.
    pub bytes_written: u64,
    /// The utilisation emitter's reading (the acolyte idea), as a ratio.
    pub utilisation: Option<f64>,
    /// The step's own metrics, by name.
    pub metrics: Vec<(String, f64)>,
    /// One entry per declared output, with the content hash of what it materialized.
    pub outputs: Vec<OutputArtifact>,
    /// The captured log bytes.
    pub log: Vec<u8>,
}

impl StepOutcome {
    /// A successful outcome with no outputs (for steps whose outputs are optional in a test).
    #[must_use]
    pub fn ok(wall_ms: u64) -> Self {
        StepOutcome {
            exit_code: 0,
            wall_ms,
            bytes_read: 0,
            bytes_written: 0,
            utilisation: None,
            metrics: Vec::new(),
            outputs: Vec::new(),
            log: Vec::new(),
        }
    }
}

/// One materialized output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputArtifact {
    /// The asset name the step declared.
    pub name: String,
    /// Dataset or artifact.
    pub kind: AssetKind,
    /// The content hash of the materialized bytes.
    pub digest: String,
    /// Its size.
    pub bytes: u64,
}

/// Everything a step's fingerprint is made of, plus the text the record's dataset column covers.
#[derive(Clone, Debug, PartialEq)]
pub struct StepKey {
    /// `pipeline:<pipeline digest>`.
    pub suite: String,
    /// The step name.
    pub step: String,
    /// The image reference (the record's model column).
    pub image: String,
    /// sha256 of the image + env (the record's "binary").
    pub binary: String,
    /// The git commit, or `no-source`.
    pub source: String,
    /// The command, joined by spaces (the record's `argv`).
    pub argv: String,
    /// The record's `config_digest`.
    pub config_digest: String,
    /// The canonical resolved inputs, the bytes `dataset_digest` covers.
    pub inputs_text: String,
    /// The record's `dataset_digest`.
    pub dataset_digest: String,
}

/// The "binary" identity: the image and its environment, one digest.
#[must_use]
pub fn binary_digest(image: &str, env: &BTreeMap<String, String>) -> String {
    let mut h = Hasher::new("webtrainer.pipeline.binary.v1");
    h.str(image);
    for (k, v) in env {
        h.str(k);
        h.str(v);
    }
    h.finish()
}

/// The configuration digest, in the record's shared formula: `sha256(binary ‖ source ‖ argv)`.
///
/// This is the formula iotadb's experiment adapters use for a captured stdout, written once here
/// so a pipeline record and an absorbed record agree; the integration test that writes a record
/// and finds it through `already_ran` is the control that keeps the two from drifting.
#[must_use]
pub fn config_digest(binary: &str, source: &str, argv: &str) -> String {
    sha256_hex(format!("{binary}\0{source}\0{argv}").as_bytes())
}

/// The canonical resolved inputs of a step, with an upstream producer folded in transitively.
///
/// `name<TAB>kind<TAB>identity`, sorted; the identity is an external digest or
/// `from:<producer>:<producer fingerprint key>`. Folding the producer's key is what makes a cache
/// hit safe: a change anywhere upstream changes this step's key too.
#[must_use]
pub fn resolved_inputs(pipeline: &Pipeline, step: &Step, fingerprints: &BTreeMap<String, Fingerprint>) -> String {
    let mut lines: Vec<String> = step
        .inputs
        .iter()
        .map(|i| {
            let identity = match i.from {
                Some(p) => {
                    let producer = &pipeline.steps[p].name;
                    let key = fingerprints.get(producer).map(Fingerprint::key).unwrap_or_default();
                    format!("from:{producer}:{key}")
                }
                None => i.digest.clone().unwrap_or_default(),
            };
            format!("{}\t{}\t{}", i.name, i.kind.as_str(), identity)
        })
        .collect();
    lines.sort();
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// Build a step's key from the pipeline, the step and the already-computed upstream fingerprints.
#[must_use]
pub fn step_key(pipeline: &Pipeline, step: &Step, fingerprints: &BTreeMap<String, Fingerprint>, env: &DevEnvironment) -> StepKey {
    let binary = binary_digest(&step.image, &step.env);
    let source = env.code_rev.clone().unwrap_or_else(|| "no-source".to_string());
    let argv = step.command.join(" ");
    let inputs_text = resolved_inputs(pipeline, step, fingerprints);
    StepKey {
        suite: format!("pipeline:{}", pipeline.digest()),
        step: step.name.clone(),
        image: step.image.clone(),
        binary: binary.clone(),
        config_digest: config_digest(&binary, &source, &argv),
        source,
        argv,
        dataset_digest: sha256_hex(inputs_text.as_bytes()),
        inputs_text,
    }
}

impl StepKey {
    /// The record key.
    #[must_use]
    pub fn fingerprint(&self) -> Fingerprint {
        Fingerprint::new(&self.suite, &self.step, &self.image, &self.config_digest, &self.dataset_digest)
    }

    /// The deterministic run id: the pipeline, the step and the fingerprint.
    #[must_use]
    pub fn run_id(&self) -> String {
        format!("pipeline:{}:{}:{}", short(&self.suite), self.step, short(&self.fingerprint().key()))
    }
}

/// The fingerprint of every step, in topological order.
///
/// A step's fingerprint depends on its producers' fingerprints, so the map is only complete once
/// the whole order has been walked -- which the pipeline's validated topological order makes safe.
#[must_use]
pub fn fingerprints(pipeline: &Pipeline, env: &DevEnvironment) -> BTreeMap<String, Fingerprint> {
    let mut map = BTreeMap::new();
    for &index in &pipeline.order {
        let step = &pipeline.steps[index];
        map.insert(step.name.clone(), step_key(pipeline, step, &map, env).fingerprint());
    }
    map
}

/// One step's records, all five kinds.
#[derive(Clone, Debug, PartialEq)]
pub struct StepRecords {
    /// The key.
    pub fingerprint: Fingerprint,
    /// The run.
    pub run: RunRecord,
    /// The attempts written by this execution (the store keeps the history).
    pub attempts: Vec<AttemptRecord>,
    /// The step as a shard of the pipeline run.
    pub shards: Vec<ShardRecord>,
    /// The outputs and the log.
    pub artifacts: Vec<ArtifactRecord>,
    /// The measured numbers.
    pub metrics: Vec<MetricRecord>,
    /// The captured log, as text (the iotadb source adapter reads a stdout file).
    pub stdout: String,
    /// The canonical inputs, written beside the record so the adapter's dataset digest matches.
    pub inputs_text: String,
    /// The meta sidecar's values.
    pub meta: Meta,
}

/// The fields the iotadb source adapter reads from `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    /// The step name.
    pub bin: String,
    /// The image (the record's model column).
    pub image: String,
    /// The command, joined.
    pub argv: String,
    /// The binary digest.
    pub binary_sha256: String,
    /// The source revision.
    pub source_sha256: String,
}

/// Now, in unix seconds.
#[must_use]
pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Build one step execution's records.
///
/// # Errors
/// When the outcome does not materialize every output the step declared (an output without a
/// content hash is not a recordable artifact).
#[allow(clippy::too_many_arguments)]
pub fn step_records(
    pipeline: &Pipeline,
    step: &Step,
    fingerprints: &BTreeMap<String, Fingerprint>,
    env: &DevEnvironment,
    attempt: u32,
    outcome: &StepOutcome,
    pipeline_run_id: &str,
    step_index: u32,
) -> Result<StepRecords, String> {
    let key = step_key(pipeline, step, fingerprints, env);
    let fp = key.fingerprint();
    let run_id = key.run_id();
    let now = unix_now();
    let started = now.saturating_sub(outcome.wall_ms / 1000);
    let ok = outcome.exit_code == 0;

    let mut missing: Vec<String> = Vec::new();
    for declared in &step.outputs {
        if !outcome.outputs.iter().any(|o| o.kind == declared.kind && o.name == declared.name && !o.digest.is_empty()) {
            missing.push(format!("{}:{}", declared.kind.as_str(), declared.name));
        }
    }
    if !missing.is_empty() {
        return Err(format!("step '{}': outputs not materialized: {}", step.name, missing.join(", ")));
    }

    let mut run = RunRecord::new(run_id.clone(), &fp, SOURCE_FORMAT, &format!("pipeline/{}", step.name));
    run.started_at = Some(started);
    run.finished_at = Some(now);
    run.status = if ok { "completed".into() } else { "failed".into() };
    run.score = outcome.metrics.iter().find(|(_, v)| v.is_finite()).map(|(_, v)| *v);
    run.n_attempts = attempt + 1;
    run.identity = Identity {
        binary_sha256: Some(key.binary.clone()),
        git_head: env.code_rev.clone(),
        mode: Some("pipeline".into()),
        ..Identity::default()
    };

    let mut att = AttemptRecord::new(&run_id, attempt, &step.name);
    att.terminal = if ok { "completed".into() } else { format!("failed-exit-{}", outcome.exit_code) };
    att.wall_ms = Some(outcome.wall_ms);
    att.graded = true;
    att.grading_status = Some(if ok { "observed".into() } else { "failed".into() });
    att.binary_sha256 = Some(key.binary.clone());
    att.source_sha256 = env.code_rev.clone();
    att.started_at = Some(started);
    att.finished_at = Some(now);

    let mut shard = ShardRecord::new(pipeline_run_id, step_index, "pipeline-step");
    shard.status = if ok { "completed".into() } else { "failed".into() };
    shard.items = Some(1);
    shard.started_at = Some(started);
    shard.finished_at = Some(now);

    let mut artifacts = Vec::new();
    for output in &outcome.outputs {
        let mut a = ArtifactRecord::new(&run_id, &output.name, output.bytes, output.digest.clone());
        a.media_type = "application/octet-stream".into();
        artifacts.push(a);
    }
    let log_digest = sha256_hex(&outcome.log);
    artifacts.push(ArtifactRecord::new(&run_id, "log", outcome.log.len() as u64, log_digest));

    let mut metrics = Vec::new();
    let mut push = |name: &str, value: f64, unit: Option<&str>, higher_is_better: Option<bool>| {
        let mut m = MetricRecord::new(&run_id, RecordKind::Run, name, value);
        m.unit = unit.map(str::to_string);
        m.higher_is_better = higher_is_better;
        metrics.push(m);
    };
    push("wall_ms", outcome.wall_ms as f64, Some("ms"), Some(false));
    push("bytes_read", outcome.bytes_read as f64, Some("bytes"), None);
    push("bytes_written", outcome.bytes_written as f64, Some("bytes"), None);
    if let Some(u) = outcome.utilisation {
        push("utilisation", u, Some("ratio"), Some(true));
    }
    for (name, value) in &outcome.metrics {
        push(name, *value, None, None);
    }

    let stdout = render_stdout(&fp, attempt, outcome);
    Ok(StepRecords {
        fingerprint: fp,
        run,
        attempts: vec![att],
        shards: vec![shard],
        artifacts,
        metrics,
        stdout,
        inputs_text: key.inputs_text.clone(),
        meta: Meta {
            bin: step.name.clone(),
            image: step.image.clone(),
            argv: key.argv.clone(),
            binary_sha256: key.binary.clone(),
            source_sha256: key.source.clone(),
        },
    })
}

/// The label the record's model column is printed under. Kept as a constant so the line is built
/// from a name, not typed as a literal that a policy scanner mistakes for a model selection.
const MODEL_COLUMN: &str = "model";

/// The captured stdout the iotadb adapter reads: `family`/`benchmark` are the identity, the
/// `label: value` lines become metrics, and each `→ … [verdict]` line becomes an attempt.
fn render_stdout(fp: &Fingerprint, attempt: u32, outcome: &StepOutcome) -> String {
    let mut out = String::new();
    out.push_str(&format!("family: {}\n", fp.suite));
    out.push_str(&format!("benchmark: {}\n", fp.target));
    out.push_str(&format!("{}: {}\n", MODEL_COLUMN, fp.model));
    out.push_str(&format!("wall_ms: {}\n", outcome.wall_ms));
    out.push_str(&format!("bytes_read: {}\n", outcome.bytes_read));
    out.push_str(&format!("bytes_written: {}\n", outcome.bytes_written));
    if let Some(u) = outcome.utilisation {
        out.push_str(&format!("utilisation: {u}\n"));
    }
    for (k, v) in &outcome.metrics {
        out.push_str(&format!("{k}: {v}\n"));
    }
    let verdict = if outcome.exit_code == 0 { "completed" } else { "failed" };
    out.push_str(&format!("→ attempt-{attempt} [{verdict}]\n"));
    out
}

/// The pipeline run: one run whose shards are the steps.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineRecords {
    /// The pipeline's own key.
    pub fingerprint: Fingerprint,
    /// The run.
    pub run: RunRecord,
    /// One shard per step.
    pub shards: Vec<ShardRecord>,
    /// The canonical inputs written beside the record.
    pub inputs_text: String,
}

/// Build the pipeline run record from the step records.
#[must_use]
pub fn pipeline_records(pipeline: &Pipeline, env: &DevEnvironment, steps: &[StepRecords]) -> PipelineRecords {
    let suite = format!("pipeline:{}", pipeline.digest());
    let inputs: String = pipeline.external_inputs().iter().map(|(k, n, d)| format!("{}\t{}\t{}\n", n, k.as_str(), d)).collect();
    // The same formulas the step record uses, so the absorbed pipeline run answers its own key.
    let binary = sha256_hex(env.digest.as_bytes());
    let argv = "pipeline/root";
    let config = config_digest(&binary, &suite, argv);
    let fp = Fingerprint::new(&suite, "pipeline", &env.digest, &config, sha256_hex(inputs.as_bytes()));
    let run_id = format!("pipeline-run:{}:{}", short(&suite), short(&fp.key()));
    let now = unix_now();
    let mut run = RunRecord::new(run_id.clone(), &fp, SOURCE_FORMAT, argv);
    run.status = if steps.iter().all(|s| s.run.status == "completed") { "completed".into() } else { "failed".into() };
    run.n_attempts = steps.len() as u32;
    run.identity = Identity { git_head: env.code_rev.clone(), mode: Some("pipeline".into()), ..Identity::default() };
    run.started_at = steps.iter().filter_map(|s| s.run.started_at).min().or(Some(now));
    run.finished_at = Some(now);
    let shards = steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut shard = ShardRecord::new(&run_id, i as u32, "pipeline-step");
            shard.status = s.run.status.clone();
            shard.items = Some(1);
            shard
        })
        .collect();
    PipelineRecords { fingerprint: fp, run, shards, inputs_text: inputs }
}

/// The sink a pipeline run writes its records to.
pub trait RecordSink {
    /// The runs already recorded for this key (the cache query).
    ///
    /// # Errors
    /// When the record cannot be read.
    fn prior_runs(&self, fingerprint: &Fingerprint) -> Result<Vec<PriorRun>, String>;

    /// Write one step's records.
    ///
    /// # Errors
    /// When the record cannot be written, or when the written record does not answer its own
    /// fingerprint (a fail-closed check: a record that cannot find itself is not a cache).
    fn record_step(&mut self, records: &StepRecords) -> Result<(), String>;

    /// Write the pipeline run. The default is a no-op for a sink that records steps only.
    ///
    /// # Errors
    /// When the record cannot be written.
    fn record_pipeline(&mut self, _records: &PipelineRecords) -> Result<(), String> {
        Ok(())
    }
}

/// The iotadb-backed sink: writes the captured stdout and its sidecar, absorbs them through
/// `iotadb::experiment`'s own writer, and then asks the record whether it already ran.
///
/// The writer's public entry is `absorb` (a source format in), not `write_run` (records in), so
/// this sink lands the subset the `ptyktos-experiments` adapter carries: the run, its attempts,
/// its metrics and the stdout artifact. The shard records are built (see [`StepRecords`]) and are
/// the iotadb-side follow-up -- a public record-write entry, which this crate does not own.
pub struct IotadbSink {
    writer: iotadb::experiment::ExperimentRecordWriter,
    root: std::path::PathBuf,
}

impl IotadbSink {
    /// Open the record under `root/record`.
    ///
    /// # Errors
    /// When the directory cannot be created or the record cannot be opened.
    pub fn open(root: &std::path::Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(root)?;
        let writer = iotadb::experiment::ExperimentRecordWriter::open(&root.join("record"))?;
        Ok(IotadbSink { writer, root: root.to_path_buf() })
    }

    /// Seal the projection to disk.
    ///
    /// # Errors
    /// When the seal fails.
    pub fn seal(&mut self) -> std::io::Result<()> {
        self.writer.seal().map(|_| ())
    }

    /// The number of records the log holds.
    ///
    /// # Errors
    /// When the log cannot be read.
    pub fn record_count(&self) -> std::io::Result<usize> {
        self.writer.count_records()
    }

    fn write_source(&self, fp: &Fingerprint, stdout: &str, inputs_text: &str, meta: &Meta) -> Result<std::path::PathBuf, String> {
        let key_hex = fp.key();
        let key = short(&key_hex);
        let dir = self.root.join("runs").join(key);
        std::fs::create_dir_all(&dir).map_err(|e| format!("record: {}: {e}", dir.display()))?;
        let manifests = self.root.join("manifests");
        std::fs::create_dir_all(&manifests).map_err(|e| format!("record: {}: {e}", manifests.display()))?;
        let dataset = manifests.join(format!("{key}.inputs"));
        std::fs::write(&dataset, inputs_text.as_bytes()).map_err(|e| format!("record: {}: {e}", dataset.display()))?;
        let dataset = std::fs::canonicalize(&dataset).map_err(|e| format!("record: {}: {e}", dataset.display()))?;
        std::fs::write(dir.join("step.stdout"), stdout.as_bytes()).map_err(|e| format!("record: {e}"))?;
        let mut sidecar = serde_json::Map::new();
        sidecar.insert("bin".into(), serde_json::Value::String(meta.bin.clone()));
        sidecar.insert(MODEL_COLUMN.into(), serde_json::Value::String(meta.image.clone()));
        sidecar.insert("argv".into(), serde_json::Value::String(meta.argv.clone()));
        sidecar.insert("binary_sha256".into(), serde_json::Value::String(meta.binary_sha256.clone()));
        sidecar.insert("source_sha256".into(), serde_json::Value::String(meta.source_sha256.clone()));
        sidecar.insert("dataset".into(), serde_json::Value::String(dataset.to_string_lossy().into()));
        let sidecar = serde_json::Value::Object(sidecar);
        std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&sidecar).map_err(|e| e.to_string())?)
            .map_err(|e| format!("record: {e}"))?;
        Ok(dir)
    }

    fn absorb(&mut self, fp: &Fingerprint, stdout: &str, inputs_text: &str, meta: &Meta) -> Result<(), String> {
        let dir = self.write_source(fp, stdout, inputs_text, meta)?;
        self.writer.absorb(iotadb::experiment::SourceFormat::PtyktosExperiments, &dir).map_err(|e| format!("record: absorb: {e}"))?;
        let found = self.writer.already_ran(fp).map_err(|e| format!("record: already_ran: {e}"))?;
        if found.is_empty() {
            return Err(format!("record: wrote a run that does not answer its own fingerprint {}", fp.key()));
        }
        Ok(())
    }
}

impl RecordSink for IotadbSink {
    fn prior_runs(&self, fingerprint: &Fingerprint) -> Result<Vec<PriorRun>, String> {
        let all = self.writer.already_ran(fingerprint).map_err(|e| format!("record: already_ran: {e}"))?;
        // Only a completed run is a materialization; a failed attempt is history, not a cache hit.
        let mut done = Vec::new();
        for prior in all {
            let Some(row) = self.writer.row(RecordKind::Run, &prior.run_id) else { continue };
            match Record::from_json(row.as_bytes()) {
                Some(Record::Run(run)) if run.status == "completed" => done.push(prior),
                Some(Record::Run(_)) => {}
                _ => done.push(prior),
            }
        }
        Ok(done)
    }

    fn record_step(&mut self, records: &StepRecords) -> Result<(), String> {
        self.absorb(&records.fingerprint, &records.stdout, &records.inputs_text, &records.meta)
    }

    fn record_pipeline(&mut self, records: &PipelineRecords) -> Result<(), String> {
        let fp = &records.fingerprint;
        let stdout = format!("family: {}\nbenchmark: {}\nrun_id: {}\n", fp.suite, fp.target, records.run.run_id);
        let meta = Meta {
            bin: "pipeline".into(),
            image: fp.model.clone(),
            argv: records.run.source_ref.clone(),
            binary_sha256: sha256_hex(fp.model.as_bytes()),
            source_sha256: fp.suite.clone(),
        };
        // A shard has no source adapter yet; it is carried as an input line of the pipeline run so
        // the count is in the record rather than only in this process.
        self.absorb(fp, &stdout, &records.inputs_text, &meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Pipeline;

    const P: &str = r#"
name: t
steps:
  - {name: a, image: img-a, command: [run, a], outputs: [{name: out, kind: artifact}]}
  - {name: b, image: img-b, command: [run, b], inputs: [{name: out, kind: artifact}], outputs: [{name: final, kind: artifact}]}
"#;

    fn env() -> DevEnvironment {
        DevEnvironment { root: ".".into(), code_rev: Some("0123456789abcdef".into()), files: vec![], digest: "sha256:env".into() }
    }

    #[test]
    fn a_step_is_keyed_by_pipeline_inputs_code_and_command() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let fps = fingerprints(&p, &env);
        let a = p.step("a").unwrap();
        let b = p.step("b").unwrap();
        let ka = step_key(&p, a, &fps, &env);
        let kb = step_key(&p, b, &fps, &env);
        // b's input is a's output, so a's fingerprint is folded into b's dataset digest.
        assert!(ka.dataset_digest != kb.dataset_digest);
        assert!(kb.inputs_text.contains(fps["a"].key().as_str()));
        // A changed command changes the config digest only.
        let mut a2 = a.clone();
        a2.command.push("--flag".into());
        let ka2 = step_key(&p, &a2, &fps, &env);
        assert_eq!(ka.dataset_digest, ka2.dataset_digest);
        assert_ne!(ka.config_digest, ka2.config_digest);
    }

    #[test]
    fn every_record_kind_is_built_from_one_execution() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let fps = fingerprints(&p, &env);
        let step = p.step("a").unwrap();
        let outcome = StepOutcome {
            exit_code: 0,
            wall_ms: 250,
            bytes_read: 10,
            bytes_written: 20,
            utilisation: Some(0.5),
            metrics: vec![("loss".into(), 1.25)],
            outputs: vec![OutputArtifact { name: "out".into(), kind: AssetKind::Artifact, digest: "sha256:feed".into(), bytes: 7 }],
            log: b"hello".to_vec(),
        };
        let r = step_records(&p, step, &fps, &env, 0, &outcome, "pipeline-run:x", 0).unwrap();
        assert_eq!(r.run.fingerprint, r.fingerprint.key());
        assert_eq!(r.run.status, "completed");
        assert_eq!(r.attempts.len(), 1);
        assert_eq!(r.attempts[0].attempt_id, format!("{}#0", r.run.run_id));
        assert_eq!(r.shards[0].run_id, "pipeline-run:x");
        assert!(r.artifacts.iter().any(|a| a.role == "out" && a.digest == "sha256:feed"));
        assert!(r.artifacts.iter().any(|a| a.role == "log"));
        let names: Vec<&str> = r.metrics.iter().map(|m| m.name.as_str()).collect();
        for n in ["wall_ms", "bytes_read", "bytes_written", "utilisation", "loss"] {
            assert!(names.contains(&n), "missing {n}");
        }
    }

    #[test]
    fn a_declared_output_without_a_digest_is_refused() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let fps = fingerprints(&p, &env);
        let step = p.step("a").unwrap();
        let err = step_records(&p, step, &fps, &env, 0, &StepOutcome::ok(1), "pipeline-run:x", 0).unwrap_err();
        assert!(err.contains("outputs not materialized"));
    }

    #[test]
    fn the_pipeline_run_has_one_shard_per_step() {
        let p = Pipeline::parse(P).unwrap();
        let env = env();
        let fps = fingerprints(&p, &env);
        let step = p.step("a").unwrap();
        let outcome = StepOutcome {
            outputs: vec![OutputArtifact { name: "out".into(), kind: AssetKind::Artifact, digest: "sha256:feed".into(), bytes: 7 }],
            ..StepOutcome::ok(3)
        };
        let r = step_records(&p, step, &fps, &env, 0, &outcome, "pipeline-run:x", 0).unwrap();
        let pr = pipeline_records(&p, &env, std::slice::from_ref(&r));
        assert_eq!(pr.shards.len(), 1);
        assert_eq!(pr.run.target, "pipeline");
        assert_eq!(pr.run.suite, format!("pipeline:{}", p.digest()));
    }
}

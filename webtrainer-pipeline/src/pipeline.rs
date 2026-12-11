//! The `Pipeline` document: typed steps, a graph **derived from asset names**, a content-addressed
//! version.
//!
//! The shape is Dagster's software-defined-asset rule, taken as a document rather than as a
//! scheduler: a step declares the assets it `inputs` and the assets it `outputs`, by name and kind.
//! The dependency edge is not written down -- it is *derived*: if step `train` inputs dataset
//! `curated` and step `curate` outputs it, then `curate -> train`. Two producers of one asset is an
//! error, an input with no producer and no digest is an error, and a cycle is a **validation**
//! error, found when the document is loaded rather than when a job is half-way through.
//!
//! The document's digest is its identity: steps are folded in name order, so two documents that
//! differ only in the order the steps were typed are one pipeline version.

use crate::digest::{sha256_hex, Hasher};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

/// What an asset is. A dataset version is named by a manifest digest, an artifact by its content
/// hash; the kind is part of the asset's identity, so a dataset and an artifact may share a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    /// A versioned dataset: a manifest digest names the version.
    Dataset,
    /// A file or blob: its content hash names it.
    Artifact,
}

impl AssetKind {
    /// The stable name used on the wire and in digests.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            AssetKind::Dataset => "dataset",
            AssetKind::Artifact => "artifact",
        }
    }
}

/// The resources a step's container asks for. Translated by the roadrunner client into the
/// executor's own limits; `None` means "not stated", never "unlimited by our choice".
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    /// Fraction of CPU cores (Docker's `--cpus`: `2.0` is two cores).
    #[serde(default)]
    pub cpu: Option<f32>,
    /// Memory limit in MiB.
    #[serde(default)]
    pub memory_mb: Option<u64>,
}

/// One step after validation: its inputs resolved to a producer or a pinned digest.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Unique in the pipeline.
    pub name: String,
    /// The OCI image roadrunner runs the job in.
    pub image: String,
    /// The command inside the image.
    pub command: Vec<String>,
    /// Environment, sorted.
    pub env: BTreeMap<String, String>,
    /// Declared inputs, sorted by `(kind, name)`.
    pub inputs: Vec<Input>,
    /// Declared outputs, sorted by `(kind, name)`.
    pub outputs: Vec<Output>,
    /// How many times to retry a failed attempt (0 = one attempt).
    pub retries: u32,
    /// Seconds the job may run; `None` leaves it to the executor's ceiling.
    pub timeout_secs: Option<u64>,
    /// The container's resource request.
    pub resources: Resources,
    /// Which operator verb this step performs, when it declares one. The taxonomy is
    /// [`crate::operator::Verb`]: generate, evaluate, filter, refine.
    pub verb: Option<crate::operator::Verb>,
}

/// One input, resolved: either produced by an upstream step, or an external asset pinned by digest.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    /// The asset name.
    pub name: String,
    /// Dataset or artifact.
    pub kind: AssetKind,
    /// The external asset's digest (manifest digest or content hash), when it is not produced here.
    pub digest: Option<String>,
    /// The index of the step that produces it, when it is produced here.
    pub from: Option<usize>,
}

impl Input {
    /// The producer's step name, when there is one.
    #[must_use]
    pub fn producer<'a>(&self, pipeline: &'a Pipeline) -> Option<&'a str> {
        self.from.map(|i| pipeline.steps[i].name.as_str())
    }
}

/// One declared output.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    /// The asset name.
    pub name: String,
    /// Dataset or artifact.
    pub kind: AssetKind,
}

/// A validated pipeline document.
#[derive(Clone, Debug, PartialEq)]
pub struct Pipeline {
    /// The pipeline's name.
    pub name: String,
    /// An optional author-facing version number (not the identity -- the digest is).
    pub version: Option<u32>,
    /// Optional prose.
    pub description: Option<String>,
    /// The steps, in declaration order.
    pub steps: Vec<Step>,
    /// A topological order of step indices (deterministic: ready steps are taken in declaration order).
    pub order: Vec<usize>,
    /// The document's identity.
    pub digest: String,
}

/// Why a pipeline document was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineError {
    /// The YAML did not parse into the document shape.
    Yaml(String),
    /// A required field is empty.
    Empty(String),
    /// Two steps share a name.
    DuplicateStep(String),
    /// Two steps produce the same asset.
    DuplicateOutput {
        /// The asset, `kind:name`.
        asset: String,
        /// The first producer.
        first: String,
        /// The second.
        second: String,
    },
    /// An input names no producer and pins no digest.
    MissingDigest {
        /// The consuming step.
        step: String,
        /// The asset, `kind:name`.
        asset: String,
    },
    /// The graph has a cycle (the path, first name repeated at the end).
    Cycle(Vec<String>),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PipelineError::Yaml(m) => write!(f, "pipeline: yaml: {m}"),
            PipelineError::Empty(what) => write!(f, "pipeline: {what} must not be empty"),
            PipelineError::DuplicateStep(s) => write!(f, "pipeline: step '{s}' is declared twice"),
            PipelineError::DuplicateOutput { asset, first, second } => {
                write!(f, "pipeline: asset '{asset}' is output by both '{first}' and '{second}'")
            }
            PipelineError::MissingDigest { step, asset } => {
                write!(f, "pipeline: step '{step}' inputs '{asset}' with no producer and no digest")
            }
            PipelineError::Cycle(path) => write!(f, "pipeline: cycle {}", path.join(" -> ")),
        }
    }
}

impl std::error::Error for PipelineError {}

// ---- the document as parsed --------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PipelineDoc {
    name: String,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default)]
    description: Option<String>,
    steps: Vec<StepDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StepDoc {
    name: String,
    image: String,
    command: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    inputs: Vec<AssetDoc>,
    #[serde(default)]
    outputs: Vec<AssetDoc>,
    #[serde(default)]
    retries: u32,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    resources: Resources,
    #[serde(default)]
    verb: Option<crate::operator::Verb>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetDoc {
    name: String,
    kind: AssetKind,
    #[serde(default)]
    digest: Option<String>,
}

impl Pipeline {
    /// Parse and validate a pipeline document.
    ///
    /// # Errors
    /// [`PipelineError`] names the step or the asset that made the document invalid.
    pub fn parse(text: &str) -> Result<Pipeline, PipelineError> {
        let doc: PipelineDoc = serde_yaml_ng::from_str(text).map_err(|e| PipelineError::Yaml(e.to_string()))?;
        Pipeline::from_doc(doc)
    }

    /// Read and validate a pipeline document from a path.
    ///
    /// # Errors
    /// The read error, or [`PipelineError`].
    pub fn from_path(path: &Path) -> Result<Pipeline, PipelineError> {
        let text = std::fs::read_to_string(path).map_err(|e| PipelineError::Yaml(format!("{}: {e}", path.display())))?;
        Pipeline::parse(&text)
    }

    fn from_doc(doc: PipelineDoc) -> Result<Pipeline, PipelineError> {
        if doc.name.trim().is_empty() {
            return Err(PipelineError::Empty("name".into()));
        }
        if doc.steps.is_empty() {
            return Err(PipelineError::Empty("steps".into()));
        }

        // 1. the steps themselves, and the producer of every asset.
        let mut seen_steps: BTreeSet<String> = BTreeSet::new();
        let mut producers: BTreeMap<(AssetKind, String), usize> = BTreeMap::new();
        let mut steps: Vec<Step> = Vec::with_capacity(doc.steps.len());
        for (index, s) in doc.steps.into_iter().enumerate() {
            if s.name.trim().is_empty() {
                return Err(PipelineError::Empty("a step's name".into()));
            }
            if !seen_steps.insert(s.name.clone()) {
                return Err(PipelineError::DuplicateStep(s.name));
            }
            if s.image.trim().is_empty() {
                return Err(PipelineError::Empty(format!("step '{}' image", s.name)));
            }
            if s.command.is_empty() {
                return Err(PipelineError::Empty(format!("step '{}' command", s.name)));
            }
            let mut outputs: Vec<Output> = s.outputs.into_iter().map(|o| Output { name: o.name, kind: o.kind }).collect();
            outputs.sort_by(|a, b| (a.kind, &a.name).cmp(&(b.kind, &b.name)));
            for o in &outputs {
                let key = (o.kind, o.name.clone());
                if let Some(first) = producers.insert(key, index) {
                    return Err(PipelineError::DuplicateOutput {
                        asset: format!("{}:{}", o.kind.as_str(), o.name),
                        first: steps[first].name.clone(),
                        second: s.name,
                    });
                }
            }
            let mut inputs: Vec<Input> =
                s.inputs.into_iter().map(|i| Input { name: i.name, kind: i.kind, digest: i.digest, from: None }).collect();
            inputs.sort_by(|a, b| (a.kind, &a.name).cmp(&(b.kind, &b.name)));
            steps.push(Step {
                name: s.name,
                image: s.image,
                command: s.command,
                env: s.env,
                inputs,
                outputs,
                retries: s.retries,
                timeout_secs: s.timeout_secs,
                resources: s.resources,
                verb: s.verb,
            });
        }

        // 2. resolve every input: a producer, or a pinned external digest.
        for step in &mut steps {
            for input in &mut step.inputs {
                input.from = producers.get(&(input.kind, input.name.clone())).copied();
                if input.from.is_none() && input.digest.as_deref().unwrap_or("").trim().is_empty() {
                    return Err(PipelineError::MissingDigest {
                        step: step.name.clone(),
                        asset: format!("{}:{}", input.kind.as_str(), input.name),
                    });
                }
            }
        }

        // 3. the graph, derived from the names.
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); steps.len()];
        for (index, step) in steps.iter().enumerate() {
            for input in &step.inputs {
                if let Some(from) = input.from {
                    adj[from].insert(index);
                }
            }
        }

        // 4. a cycle is a validation error, with the path.
        if let Some(cycle) = find_cycle(&adj) {
            let names = cycle.iter().map(|&i| steps[i].name.clone()).collect();
            return Err(PipelineError::Cycle(names));
        }

        // 5. the topological order (Kahn, ready set in declaration order).
        let order = topological_order(&adj);

        let mut pipeline =
            Pipeline { name: doc.name, version: doc.version, description: doc.description, steps, order, digest: String::new() };
        pipeline.digest = pipeline.compute_digest();
        Ok(pipeline)
    }

    /// The step with this name.
    #[must_use]
    pub fn step(&self, name: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.name == name)
    }

    /// The pipeline's digest, computed once at load.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// The identity of the document: normalized, order-independent, domain-separated.
    fn compute_digest(&self) -> String {
        let mut h = Hasher::new("webtrainer.pipeline.document.v1");
        h.str(&self.name);
        h.opt_str(self.version.map(|v| v.to_string()).as_deref());
        h.opt_str(self.description.as_deref());
        let mut steps: Vec<&Step> = self.steps.iter().collect();
        steps.sort_by(|a, b| a.name.cmp(&b.name));
        for s in steps {
            h.str("step");
            h.str(&s.name);
            h.str(&s.image);
            for arg in &s.command {
                h.str("arg");
                h.str(arg);
            }
            for (k, v) in &s.env {
                h.str("env");
                h.str(k);
                h.str(v);
            }
            for i in &s.inputs {
                h.str("input");
                h.str(i.kind.as_str());
                h.str(&i.name);
                h.str(i.from.map(|x| self.steps[x].name.as_str()).unwrap_or("external"));
                h.opt_str(i.digest.as_deref());
            }
            for o in &s.outputs {
                h.str("output");
                h.str(o.kind.as_str());
                h.str(&o.name);
            }
            h.str(&s.retries.to_string());
            h.opt_str(s.timeout_secs.map(|t| t.to_string()).as_deref());
            h.opt_str(s.resources.cpu.map(|c| c.to_string()).as_deref());
            h.opt_str(s.resources.memory_mb.map(|m| m.to_string()).as_deref());
            if let Some(verb) = s.verb {
                h.str("verb");
                h.str(verb.as_str());
            }
        }
        h.finish()
    }

    /// The assets that enter from outside: `(kind, name, digest)` for every input with no producer.
    #[must_use]
    pub fn external_inputs(&self) -> Vec<(AssetKind, String, String)> {
        let mut out = Vec::new();
        for s in &self.steps {
            for i in &s.inputs {
                if i.from.is_none() {
                    out.push((i.kind, i.name.clone(), i.digest.clone().unwrap_or_default()));
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }
}

/// Depth-first cycle search; returns the path with the repeated node at both ends.
fn find_cycle(adj: &[BTreeSet<usize>]) -> Option<Vec<usize>> {
    fn visit(u: usize, adj: &[BTreeSet<usize>], state: &mut [u8], stack: &mut Vec<usize>) -> Option<Vec<usize>> {
        state[u] = 1;
        stack.push(u);
        for &v in &adj[u] {
            match state[v] {
                0 => {
                    if let Some(c) = visit(v, adj, state, stack) {
                        return Some(c);
                    }
                }
                1 => {
                    let at = stack.iter().position(|&x| x == v).unwrap_or(0);
                    let mut cycle: Vec<usize> = stack[at..].to_vec();
                    cycle.push(v);
                    return Some(cycle);
                }
                _ => {}
            }
        }
        stack.pop();
        state[u] = 2;
        None
    }
    let mut state = vec![0u8; adj.len()];
    let mut stack = Vec::new();
    for u in 0..adj.len() {
        if state[u] == 0 {
            if let Some(c) = visit(u, adj, &mut state, &mut stack) {
                return Some(c);
            }
        }
    }
    None
}

/// Kahn's order over `adj` (producer -> consumers), ready set in index order.
fn topological_order(adj: &[BTreeSet<usize>]) -> Vec<usize> {
    let n = adj.len();
    let mut indegree = vec![0usize; n];
    for consumers in adj {
        for &v in consumers {
            indegree[v] += 1;
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        order.push(u);
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                ready.insert(v);
            }
        }
    }
    order
}

/// The canonical text of a step's inputs, the bytes the record's `dataset_digest` covers.
///
/// One line per input, sorted: `name<TAB>kind<TAB>identity`, where the identity is either the
/// external digest or `from:<producer>` (the producer's own fingerprint is folded in by the
/// record layer, so a re-run of the producer changes the consumer's key transitively).
#[must_use]
pub fn canonical_inputs(pipeline: &Pipeline, step: &Step) -> String {
    let mut lines: Vec<String> = step
        .inputs
        .iter()
        .map(|i| {
            let identity = match i.from {
                Some(p) => format!("from:{}", pipeline.steps[p].name),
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

/// The digest of [`canonical_inputs`] -- bare hex, the form the experiment record stores.
#[must_use]
pub fn inputs_digest(pipeline: &Pipeline, step: &Step) -> String {
    sha256_hex(canonical_inputs(pipeline, step).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASIC: &str = r#"
name: qwen4-eval
version: 1
steps:
  - name: curate
    image: ghcr.io/webfold-ai/curate@sha256:1111
    command: [curate, --config, config/curate.yaml]
    inputs:
      - {name: raw, kind: dataset, digest: sha256:aaaa}
    outputs:
      - {name: curated, kind: dataset}
      - {name: curate-log, kind: artifact}
  - name: train
    image: ghcr.io/webfold-ai/train@sha256:2222
    command: [train]
    inputs:
      - {name: curated, kind: dataset}
      - {name: curate-log, kind: artifact}
    outputs:
      - {name: model, kind: artifact}
"#;

    #[test]
    fn the_graph_is_derived_from_asset_names() {
        let p = Pipeline::parse(BASIC).unwrap();
        let train = p.step("train").unwrap();
        assert_eq!(train.inputs.iter().find(|i| i.name == "curated").unwrap().from, Some(0));
        assert_eq!(p.order, vec![0, 1]);
        assert_eq!(p.external_inputs(), vec![(AssetKind::Dataset, "raw".into(), "sha256:aaaa".into())]);
    }

    #[test]
    fn a_cycle_is_a_validation_error_with_the_path() {
        let text = r#"
name: c
steps:
  - {name: a, image: i, command: [x], inputs: [{name: y, kind: artifact}], outputs: [{name: x, kind: artifact}]}
  - {name: b, image: i, command: [x], inputs: [{name: x, kind: artifact}], outputs: [{name: y, kind: artifact}]}
"#;
        let err = Pipeline::parse(text).unwrap_err();
        match err {
            PipelineError::Cycle(path) => {
                assert_eq!(path.first(), path.last());
                assert!(path.len() >= 3);
            }
            other => panic!("expected a cycle, got {other}"),
        }
    }

    #[test]
    fn an_unproduced_input_needs_a_digest() {
        let text = r#"
name: m
steps:
  - {name: a, image: i, command: [x], inputs: [{name: raw, kind: dataset}], outputs: [{name: out, kind: artifact}]}
"#;
        assert!(matches!(Pipeline::parse(text).unwrap_err(), PipelineError::MissingDigest { .. }));
    }

    #[test]
    fn one_asset_has_one_producer() {
        let text = r#"
name: d
steps:
  - {name: a, image: i, command: [x], outputs: [{name: out, kind: artifact}]}
  - {name: b, image: i, command: [x], outputs: [{name: out, kind: artifact}]}
"#;
        assert!(matches!(Pipeline::parse(text).unwrap_err(), PipelineError::DuplicateOutput { .. }));
    }

    #[test]
    fn a_typo_is_refused_not_ignored() {
        let text = "name: t\nsteps:\n  - {name: a, image: i, command: [x], outputz: [{name: o, kind: artifact}]}\n";
        assert!(matches!(Pipeline::parse(text).unwrap_err(), PipelineError::Yaml(_)));
    }

    #[test]
    fn a_step_names_its_operator_verb() {
        let text = r#"
name: verbs
steps:
  - {name: make, image: i, command: [x], verb: generate, outputs: [{name: rows, kind: dataset}]}
  - {name: score, image: i, command: [x], verb: evaluate, inputs: [{name: rows, kind: dataset}], outputs: [{name: scored, kind: dataset}]}
  - {name: keep, image: i, command: [x], verb: filter, inputs: [{name: scored, kind: dataset}], outputs: [{name: kept, kind: dataset}]}
  - {name: merge, image: i, command: [x], verb: refine, inputs: [{name: kept, kind: dataset}], outputs: [{name: final, kind: dataset}]}
"#;
        let p = Pipeline::parse(text).unwrap();
        let verbs: Vec<&str> = p.steps.iter().filter_map(|s| s.verb).map(crate::operator::Verb::as_str).collect();
        assert_eq!(verbs, vec!["generate", "evaluate", "filter", "refine"]);
        // The verb is part of the document's identity only when it is declared: an unchanged
        // document without one keeps its digest.
        let plain = Pipeline::parse(BASIC).unwrap();
        let with_verb = Pipeline::parse(&BASIC.replace(
            "    command: [curate, --config, config/curate.yaml]",
            "    command: [curate, --config, config/curate.yaml]\n    verb: filter",
        ))
        .unwrap();
        assert_ne!(plain.digest, with_verb.digest);
        // An unknown verb is a validation error, not a silently ignored string.
        let bad = text.replace("verb: generate", "verb: transform");
        assert!(matches!(Pipeline::parse(&bad).unwrap_err(), PipelineError::Yaml(_)));
    }

    #[test]
    fn the_digest_is_order_independent_but_content_sensitive() {
        let a = Pipeline::parse(BASIC).unwrap();
        let reordered = r#"
name: qwen4-eval
version: 1
steps:
  - name: train
    image: ghcr.io/webfold-ai/train@sha256:2222
    command: [train]
    inputs:
      - {name: curate-log, kind: artifact}
      - {name: curated, kind: dataset}
    outputs:
      - {name: model, kind: artifact}
  - name: curate
    image: ghcr.io/webfold-ai/curate@sha256:1111
    command: [curate, --config, config/curate.yaml]
    inputs:
      - {name: raw, kind: dataset, digest: sha256:aaaa}
    outputs:
      - {name: curate-log, kind: artifact}
      - {name: curated, kind: dataset}
"#;
        let b = Pipeline::parse(reordered).unwrap();
        assert_eq!(a.digest, b.digest);
        let changed = BASIC.replace("sha256:aaaa", "sha256:bbbb");
        let c = Pipeline::parse(&changed).unwrap();
        assert_ne!(a.digest, c.digest);
    }
}

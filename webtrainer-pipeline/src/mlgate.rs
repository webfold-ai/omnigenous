//! `webfold-ml.yaml`: CI for models and datasets, as data.
//!
//! The shape is CML's idea -- a repo declares what to evaluate, a PR runs it, and the result is a
//! metrics table in a PR comment with plots -- with the running and the commenting owned by
//! caretaker (the CI gate) and the evaluation owned by a pipeline over roadrunner. This module is
//! the declaration and the comparison only:
//!
//! * [`MlGate::parse`] reads the YAML, strictly (an unknown key is an error, so a typo never
//!   silently changes what runs);
//! * [`compare`] puts the base run's metrics beside the head run's and decides, per eval, whether
//!   the head is a regression beyond the declared tolerance;
//! * [`render_comment`] is the PR comment caretaker posts -- the same comment body every time,
//!   with the base/head fingerprint pair in it, so a re-run updates one comment instead of
//!   appending another;
//! * [`Comparison::exit_code`] is the gate's verdict: 1 when a gated eval regressed.
//!
//! A regression is a finding on the changed lines, like any other caretaker finding: the metric,
//! the two values, the tolerance it broke and the two records it came from.

use serde::Deserialize;
use std::collections::BTreeMap;

/// Which way a metric gets better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    /// Bigger is better (accuracy).
    Higher,
    /// Smaller is better (perplexity, loss, wall time).
    Lower,
}

/// One eval the repository declares.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eval {
    /// The eval's name (unique in the file).
    pub name: String,
    /// The pipeline step that produces the metric, when the file names one.
    #[serde(default)]
    pub step: Option<String>,
    /// The metric name in the run's metric records.
    pub metric: String,
    /// Which way it gets better.
    pub direction: Direction,
    /// Relative tolerance (0.02 = 2 %). A change within it is noise, not a regression.
    #[serde(default)]
    pub tolerance: f64,
    /// Whether a regression blocks the PR (`true`) or is only reported.
    #[serde(default = "yes")]
    pub gate: bool,
}

fn yes() -> bool {
    true
}

/// What a PR must touch to wake the gate.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Triggers {
    /// Glob-ish path prefixes: a changed path starting with one wakes the gate.
    #[serde(default)]
    pub paths: Vec<String>,
}

/// The whole file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlGate {
    /// The gate's name.
    pub name: String,
    /// The pipeline that runs the evals, when named.
    #[serde(default)]
    pub pipeline: Option<String>,
    /// What wakes it.
    #[serde(default)]
    pub triggers: Triggers,
    /// The evals.
    pub evals: Vec<Eval>,
}

impl MlGate {
    /// Parse and validate.
    ///
    /// # Errors
    /// YAML shape errors, an empty file, a duplicate eval name, a negative tolerance.
    pub fn parse(text: &str) -> Result<MlGate, String> {
        let gate: MlGate = serde_yaml_ng::from_str(text).map_err(|e| format!("webfold-ml: yaml: {e}"))?;
        gate.validate()?;
        Ok(gate)
    }

    /// Read and validate a file.
    ///
    /// # Errors
    /// The read error, or a validation error.
    pub fn from_path(path: &std::path::Path) -> Result<MlGate, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("webfold-ml: {}: {e}", path.display()))?;
        MlGate::parse(&text)
    }

    fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("webfold-ml: name must not be empty".into());
        }
        if self.evals.is_empty() {
            return Err("webfold-ml: evals must not be empty".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for e in &self.evals {
            if !seen.insert(e.name.clone()) {
                return Err(format!("webfold-ml: eval '{}' is declared twice", e.name));
            }
            if e.metric.trim().is_empty() {
                return Err(format!("webfold-ml: eval '{}': metric must not be empty", e.name));
            }
            if !(0.0..1.0).contains(&e.tolerance) {
                return Err(format!("webfold-ml: eval '{}': tolerance must be in [0, 1), got {}", e.name, e.tolerance));
            }
        }
        Ok(())
    }

    /// Whether a changed path wakes the gate. No trigger paths means every change does.
    #[must_use]
    pub fn matches(&self, changed_path: &str) -> bool {
        self.triggers.paths.is_empty() || self.triggers.paths.iter().any(|p| changed_path.starts_with(p.as_str()))
    }
}

/// One run's metrics: what a record read back gives you, plus the fingerprint it came from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetricSet {
    /// The numbers, by name.
    pub values: BTreeMap<String, f64>,
    /// The Fingerprint key of the run, when known.
    pub fingerprint: Option<String>,
}

impl MetricSet {
    /// A set from pairs.
    #[must_use]
    pub fn new(values: impl IntoIterator<Item = (String, f64)>) -> Self {
        MetricSet { values: values.into_iter().collect(), fingerprint: None }
    }

    /// A set with its fingerprint.
    #[must_use]
    pub fn at(mut self, fingerprint: impl Into<String>) -> Self {
        self.fingerprint = Some(fingerprint.into());
        self
    }
}

/// The verdict for one eval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Within tolerance.
    Pass,
    /// Better than base beyond tolerance.
    Improved,
    /// Worse than base beyond tolerance.
    Regression,
    /// The base run has no such metric.
    MissingBase,
    /// The head run has no such metric.
    MissingHead,
}

impl Verdict {
    /// The word in the comment.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Pass => "pass",
            Verdict::Improved => "improved",
            Verdict::Regression => "REGRESSION",
            Verdict::MissingBase => "no base",
            Verdict::MissingHead => "no head",
        }
    }
}

/// One row of the comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The eval.
    pub eval: String,
    /// The metric.
    pub metric: String,
    /// Base value.
    pub base: Option<f64>,
    /// Head value.
    pub head: Option<f64>,
    /// Relative change, when both exist.
    pub delta: Option<f64>,
    /// The direction.
    pub direction: Direction,
    /// The tolerance.
    pub tolerance: f64,
    /// Whether a regression blocks.
    pub gate: bool,
    /// The verdict.
    pub verdict: Verdict,
}

/// A finding: a regression, on the changed lines, in caretaker's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    /// Whether it blocks the PR.
    pub gate: bool,
    /// The eval it came from.
    pub eval: String,
    /// The metric.
    pub metric: String,
    /// The one-line message.
    pub message: String,
}

/// The comparison of two runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// One row per eval, in declaration order.
    pub rows: Vec<Row>,
    /// One finding per regression.
    pub findings: Vec<Finding>,
}

impl Comparison {
    /// Whether a gated eval regressed.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.findings.iter().any(|f| f.gate)
    }

    /// The CI exit code: 1 when a gated eval regressed, else 0.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        i32::from(self.failed())
    }
}

/// Compare the base run's metrics with the head run's.
#[must_use]
pub fn compare(gate: &MlGate, base: &MetricSet, head: &MetricSet) -> Comparison {
    let mut rows = Vec::new();
    let mut findings = Vec::new();
    for eval in &gate.evals {
        let b = base.values.get(&eval.metric).copied();
        let h = head.values.get(&eval.metric).copied();
        let (delta, verdict) = match (b, h) {
            (None, _) => (None, Verdict::MissingBase),
            (_, None) => (None, Verdict::MissingHead),
            (Some(b), Some(h)) => {
                let delta = if b == 0.0 { h - b } else { (h - b) / b.abs() };
                let worse = match eval.direction {
                    Direction::Lower => delta > eval.tolerance,
                    Direction::Higher => delta < -eval.tolerance,
                };
                let better = match eval.direction {
                    Direction::Lower => delta < -eval.tolerance,
                    Direction::Higher => delta > eval.tolerance,
                };
                let verdict = if worse {
                    Verdict::Regression
                } else if better {
                    Verdict::Improved
                } else {
                    Verdict::Pass
                };
                (Some(delta), verdict)
            }
        };
        if verdict == Verdict::Regression {
            findings.push(Finding {
                gate: eval.gate,
                eval: eval.name.clone(),
                metric: eval.metric.clone(),
                message: format!(
                    "{}: {} regressed {} -> {} ({:+.2}%) beyond the {:+.2}% tolerance",
                    eval.name,
                    eval.metric,
                    b.map(|v| format!("{v:.6}")).unwrap_or_else(|| "-".into()),
                    h.map(|v| format!("{v:.6}")).unwrap_or_else(|| "-".into()),
                    delta.unwrap_or(0.0) * 100.0,
                    eval.tolerance * 100.0
                ),
            });
        }
        rows.push(Row {
            eval: eval.name.clone(),
            metric: eval.metric.clone(),
            base: b,
            head: h,
            delta,
            direction: eval.direction,
            tolerance: eval.tolerance,
            gate: eval.gate,
            verdict,
        });
    }
    Comparison { rows, findings }
}

/// The PR comment caretaker posts: CML's metrics table, in caretaker's finding format.
///
/// The first line is a hidden marker so a re-run updates this comment rather than adding one.
#[must_use]
pub fn render_comment(gate: &MlGate, base: &MetricSet, head: &MetricSet, comparison: &Comparison) -> String {
    let mut out = String::new();
    out.push_str("<!-- webfold-ml -->\n");
    out.push_str(&format!("## webfold-ml: {}\n\n", gate.name));
    out.push_str(&format!(
        "base `{}` · head `{}`\n\n",
        base.fingerprint.as_deref().unwrap_or("unknown"),
        head.fingerprint.as_deref().unwrap_or("unknown")
    ));
    out.push_str("| eval | metric | base | head | delta | tolerance | verdict |\n");
    out.push_str("|---|---|---:|---:|---:|---:|---|\n");
    for r in &comparison.rows {
        let fmt = |v: Option<f64>| v.map(|v| format!("{v:.6}")).unwrap_or_else(|| "-".into());
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.2}% | {} |\n",
            r.eval,
            r.metric,
            fmt(r.base),
            fmt(r.head),
            r.delta.map(|d| format!("{:+.2}%", d * 100.0)).unwrap_or_else(|| "-".into()),
            r.tolerance * 100.0,
            r.verdict.as_str()
        ));
    }
    if comparison.findings.is_empty() {
        out.push_str("\nNo regression.\n");
    } else {
        out.push_str("\n### Findings\n\n");
        for f in &comparison.findings {
            out.push_str(&format!("- {} {}: {}\n", if f.gate { "**gate**" } else { "warning" }, f.eval, f.message));
        }
        if comparison.failed() {
            out.push_str("\nThe gate failed: a blocking eval regressed.\n");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATE: &str = r#"
name: serving-quality
pipeline: pipelines/serving-eval.yaml
triggers:
  paths: [serving/, datasets/, pipelines/]
evals:
  - {name: perplexity, metric: perplexity, direction: lower, tolerance: 0.02}
  - {name: mmlu, metric: accuracy, direction: higher, tolerance: 0.005, gate: false}
"#;

    fn sets() -> (MetricSet, MetricSet) {
        let base = MetricSet::new([("perplexity".into(), 10.0), ("accuracy".into(), 0.500)]).at("base-fp");
        let head = MetricSet::new([("perplexity".into(), 10.5), ("accuracy".into(), 0.520)]).at("head-fp");
        (base, head)
    }

    #[test]
    fn a_regression_past_tolerance_is_a_finding() {
        let gate = MlGate::parse(GATE).unwrap();
        let (base, head) = sets();
        let c = compare(&gate, &base, &head);
        assert_eq!(c.rows[0].verdict, Verdict::Regression);
        assert_eq!(c.rows[1].verdict, Verdict::Improved);
        assert_eq!(c.findings.len(), 1);
        assert!(c.failed());
        assert_eq!(c.exit_code(), 1);
    }

    #[test]
    fn a_change_inside_tolerance_is_noise() {
        let gate = MlGate::parse(GATE).unwrap();
        let base = MetricSet::new([("perplexity".into(), 10.0), ("accuracy".into(), 0.5)]);
        let head = MetricSet::new([("perplexity".into(), 10.1), ("accuracy".into(), 0.499)]);
        let c = compare(&gate, &base, &head);
        assert_eq!(c.rows[0].verdict, Verdict::Pass);
        assert!(!c.failed());
    }

    #[test]
    fn a_non_gated_regression_is_reported_not_blocking() {
        let gate = MlGate::parse(GATE).unwrap();
        let base = MetricSet::new([("perplexity".into(), 10.0), ("accuracy".into(), 0.5)]);
        let head = MetricSet::new([("perplexity".into(), 10.0), ("accuracy".into(), 0.4)]);
        let c = compare(&gate, &base, &head);
        assert_eq!(c.findings.len(), 1);
        assert!(!c.findings[0].gate);
        assert!(!c.failed());
    }

    #[test]
    fn a_missing_metric_is_not_a_pass() {
        let gate = MlGate::parse(GATE).unwrap();
        let base = MetricSet::new([("perplexity".into(), 10.0)]);
        let head = MetricSet::new([("accuracy".into(), 0.5)]);
        let c = compare(&gate, &base, &head);
        assert_eq!(c.rows[0].verdict, Verdict::MissingHead);
        assert_eq!(c.rows[1].verdict, Verdict::MissingBase);
    }

    #[test]
    fn the_comment_carries_both_fingerprints_and_the_table() {
        let gate = MlGate::parse(GATE).unwrap();
        let (base, head) = sets();
        let c = compare(&gate, &base, &head);
        let comment = render_comment(&gate, &base, &head, &c);
        assert!(comment.starts_with("<!-- webfold-ml -->"));
        assert!(comment.contains("base-fp") && comment.contains("head-fp"));
        assert!(comment.contains("| perplexity | perplexity |"));
        assert!(comment.contains("REGRESSION"));
        assert!(comment.contains("The gate failed"));
    }

    #[test]
    fn a_typo_is_refused() {
        assert!(MlGate::parse("name: x\nevals: []\n").is_err());
        assert!(MlGate::parse("name: x\nevalz: []\n").is_err());
    }

    #[test]
    fn trigger_paths_decide_whether_a_change_wakes_it() {
        let gate = MlGate::parse(GATE).unwrap();
        assert!(gate.matches("serving/peregrine/src/lib.rs"));
        assert!(gate.matches("pipelines/x.yaml"));
        assert!(!gate.matches("docs/README.md"));
    }
}

//! The cache proof, against the real record: a pipeline run twice, the second run skipped
//! because `iotadb::experiment::already_ran` finds the first one's Fingerprint.
//!
//! This is the integration the unit tests cannot fake: the records go through iotadb's own
//! writer, and the fingerprint this crate computes has to equal the one iotadb's adapter computes
//! from the written source. If the two formulas drift, `record_step` fails closed and this test
//! fails.

use std::path::Path;
use webtrainer_pipeline::devenv::DevEnvironment;
use webtrainer_pipeline::pipeline::{AssetKind, Pipeline};
use webtrainer_pipeline::record::{fingerprints, IotadbSink, OutputArtifact, RecordSink, StepOutcome};
use webtrainer_pipeline::run::{run_pipeline, RecordingExecutor, StepStatus};

const PIPELINE: &str = r#"
name: cache-proof
steps:
  - name: curate
    image: ghcr.io/webfold-ai/curate@sha256:1111
    command: [curate, --config, config/curate.yaml]
    inputs: [{name: raw, kind: dataset, digest: sha256:aaaa}]
    outputs: [{name: curated, kind: dataset}, {name: report, kind: artifact}]
  - name: train
    image: ghcr.io/webfold-ai/train@sha256:2222
    command: [train, --steps, "10"]
    inputs: [{name: curated, kind: dataset}]
    outputs: [{name: weights, kind: artifact}]
"#;

fn env(rev: &str) -> DevEnvironment {
    DevEnvironment { root: ".".into(), code_rev: Some(rev.into()), files: vec![], digest: "sha256:env".into() }
}

fn executor() -> RecordingExecutor {
    RecordingExecutor::new()
        .with(
            "curate",
            vec![StepOutcome {
                outputs: vec![
                    OutputArtifact { name: "curated".into(), kind: AssetKind::Dataset, digest: "sha256:cccc".into(), bytes: 10 },
                    OutputArtifact { name: "report".into(), kind: AssetKind::Artifact, digest: "sha256:dddd".into(), bytes: 4 },
                ],
                metrics: vec![("rows_kept".into(), 42.0)],
                ..StepOutcome::ok(7)
            }],
        )
        .with(
            "train",
            vec![StepOutcome {
                outputs: vec![OutputArtifact { name: "weights".into(), kind: AssetKind::Artifact, digest: "sha256:eeee".into(), bytes: 8 }],
                ..StepOutcome::ok(9)
            }],
        )
}

#[test]
fn a_pipeline_run_twice_skips_the_unchanged_steps_in_the_iotadb_record() {
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(tmp).unwrap();
    let dir = tempfile::tempdir_in(tmp).unwrap();
    let p = Pipeline::parse(PIPELINE).unwrap();
    let env0 = env("0123456789abcdef0123456789abcdef01234567");
    let exec = executor();
    let mut sink = IotadbSink::open(dir.path()).unwrap();

    // 1. the first run: everything executes and is recorded.
    let first = run_pipeline(&p, &env0, None, &exec, &mut sink).unwrap();
    assert_eq!((first.executed, first.skipped), (2, 0));
    assert_eq!(exec.calls(), vec!["curate", "train"]);
    let after_first = sink.record_count().unwrap();
    assert!(after_first > 0, "the record must hold the run");

    // 2. the second run: the record answers every step's fingerprint, so nothing executes.
    let second = run_pipeline(&p, &env0, None, &exec, &mut sink).unwrap();
    assert_eq!((second.executed, second.skipped), (0, 2));
    assert_eq!(exec.calls(), vec!["curate", "train"], "the executor must not be called again");
    for step in &second.steps {
        assert!(matches!(step.status, StepStatus::Cached { .. }), "{} was not cached", step.step);
    }
    assert_eq!(sink.record_count().unwrap(), after_first, "a cache hit writes no new record");

    // 3. a different code revision is a different environment and a different fingerprint: it runs.
    let moved = env("89abcdef0123456789abcdef0123456789abcdef");
    let fps_before = fingerprints(&p, &env0);
    let fps_after = fingerprints(&p, &moved);
    for (name, fp) in &fps_before {
        assert_ne!(fp.key(), fps_after[name].key(), "{name} must change with the code revision");
    }
    let third = run_pipeline(&p, &moved, None, &exec, &mut sink).unwrap();
    assert_eq!((third.executed, third.skipped), (2, 0));
    assert_eq!(exec.calls().len(), 4);

    // 4. every step's fingerprint is findable in the record (the query, not the log).
    for fp in fps_before.values().chain(fps_after.values()) {
        assert!(!sink.prior_runs(fp).unwrap().is_empty(), "fingerprint {} is not in the record", fp.key());
    }
    sink.seal().unwrap();
}

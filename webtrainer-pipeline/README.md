# webtrainer-pipeline

A pipeline is data, every step is an experiment record, and the model/dataset gate is declared.

This crate is the omnigenous side of the "data processing + CI/CD for ML" item: it owns the
**Pipeline document**, the **run contract** it derives for roadrunner, and the **record mapping**
into `iotadb::experiment`. It is written natively in Rust; the incumbents it learns from are named
in [`UPSTREAM.md`](UPSTREAM.md), and no upstream code is copied.

## 1. The Pipeline document

A pipeline is a YAML file of typed steps. A step declares the assets it takes (`inputs`) and the
assets it makes (`outputs`) **by name and kind**, the image and command roadrunner runs, and its
retry/timeout/resource request. The dependency graph is **derived from the names** (Dagster's
software-defined-asset rule): if `train` inputs dataset `curated` and `curate` outputs it, then
`curate -> train` exists because of the names, not because an edge was typed.

```yaml
name: serving-eval
steps:
  - name: curate
    image: ghcr.io/webfold-ai/curate@sha256:1111
    command: [curate, --config, config/curate.yaml]
    inputs:
      - {name: raw, kind: dataset, digest: sha256:aaaa}
    outputs:
      - {name: curated, kind: dataset}
  - name: train
    image: ghcr.io/webfold-ai/train@sha256:2222
    command: [train, --steps, "10"]
    inputs:
      - {name: curated, kind: dataset}
    outputs:
      - {name: weights, kind: artifact}
```

Validation is at load, not at run: a duplicate step name, one asset with two producers, an input
with no producer and no pinned digest, an unknown key, and **a cycle** (reported with its path) are
all `PipelineError`s. The document's identity is a digest over its normalized form (steps folded
in name order), so two documents that differ only in typing order are one pipeline version.

## 2. The submission surface (the velda idea)

`DevEnvironment::discover(root)` reads the environment a developer already has -- `Cargo.toml`,
`Cargo.lock`, the toolchain files, `.cargo/config.toml`, `flake.*`, and every file under `config/`
-- and folds them, with the git revision, into one digest. `RunSpec::derive` puts that digest and
the step's fingerprint into a `JobRequest`: the subset of roadrunner's `JobSpec` a pipeline step
supplies (the queue client assigns the job id). No Dockerfile, no image build, no hand-written
manifest; the image a step names is still the image the executor runs.

`Submitter` is the boundary: `RecordingSubmitter` for tests and dry runs, `CommandSubmitter` for a
roadrunner client binary (it writes the job JSON to stdin and reads the job id from stdout).

## 3. The record mapping (the cache)

The record is iotadb's, not a second store. One step is one experiment:

| record | one row is | the field mapping |
|---|---|---|
| `run` | one invocation of the step | `suite` = `pipeline:<digest>`, `target` = step name, model column = image, `config_digest` = sha256(binary ‖ source rev ‖ argv), `dataset_digest` = sha256(resolved inputs) |
| `attempt` | one try inside the run | one per retry, `terminal` = the exit verdict, `wall_ms` |
| `shard` | one slice of the pipeline run | the step, as a shard of the pipeline run |
| `artifact` | one file made or read | every declared output (its content hash) plus the log |
| `metric` | one number | wall, bytes read/written, utilisation, and the step's own metrics |

A step's `dataset_digest` folds the **producer's fingerprint** for an upstream input, so a change
anywhere upstream changes every downstream key transitively. `already_ran(fingerprint)` is then
the cache: "was this step already materialized from this input at this code version?"

`IotadbSink` writes the captured stdout and its sidecar, absorbs them through iotadb's own writer,
and **fails closed** if the written record does not answer its own fingerprint. The integration
test `tests/cache.rs` runs a two-step pipeline twice against the real record: the second run
executes nothing, and the executor is not called again.

## 4. The gate (`webfold-ml.yaml`)

CML's idea, in caretaker's hands: a repo declares its evals, a PR run produces base and head
metrics, and the comparison is a PR comment with a table and findings. `MlGate::parse` reads the
declaration strictly; `compare` decides per eval whether the head regressed beyond the declared
tolerance; `render_comment` is the comment; `Comparison::exit_code` is the verdict (1 when a
blocking eval regressed). A regression is a finding on the changed lines, like any other
caretaker finding.

## 5. The ModelKit contract

KitOps' shape: one OCI artefact per model version, a layer per ingredient (weights, dataset
manifest, code commit, config), named by the experiment **Fingerprint**. `OciLayout` is the OCI
image-layout on disk (`oci-layout`, `index.json`, `blobs/sha256/<hex>`), so `push` and
`pull_by_fingerprint` are the real registry contract exercised without a registry. freighter is
the registry that stores it.

## 6. CLI

```text
webtrainer-pipeline validate <pipeline.yaml>
webtrainer-pipeline spec <pipeline.yaml> --step <name> [--root DIR] [--commit SHA] [--repo-url URL]
webtrainer-pipeline run <pipeline.yaml> --record DIR [--root DIR] [--commit SHA]
webtrainer-pipeline gate <webfold-ml.yaml> <base.json> <head.json>
```

`base.json` / `head.json` are `{"fingerprint": "...", "metrics": {"name": 1.0}}`.

## 7. The operator contract

A step may declare a `verb` -- `generate`, `evaluate`, `filter` or `refine` -- and a Rust
operator declares the same through `Operator::verb`. The taxonomy is DataFlow's (see
`UPSTREAM.md`), and it is a closed enum in the type: `Verb::ALL` is exactly the four names, so a
new verb is a change to the type, not a string.

`Operator` is the in-process half of a step: `input_key` names the storage key it reads,
`output_key` the key it writes, and `apply` is handed `&mut SharedStorage` -- one store for the
whole `OperatorPipeline`, never a store per operator. An operator holds no rows of its own, so
the store's read counter (`SharedStorage::reads`) is a proof rather than a convention: a stage
that works from a private copy writes its output with zero reads of its input key, and
`tests/dataflow.rs` runs exactly that negative control beside a pipeline of one operator per
verb.

The same test wires the pipeline's final key to corpusforge's adapt stage: the four operators
produce Auto trace JSONL, the interchange corpusforge's `adapt` consumes, and with
`CORPUSFORGE_BIN` set the test runs the real binary over it. The interchange bytes are pinned by
digest on this side; corpusforge pins the same digest from its own side when the adapt exec
lands (item 348 unblocks the run).

## 8. Gate

This crate is a standalone workspace (like `webtrainer-harness`), so its gate does not build the
root workspace:

```sh
cargo test --locked          # 43 tests: 39 unit + 1 record integration + 3 dataflow integration
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

The iotadb dependency is the same pinned revision the root workspace uses.

One environment note on `--locked`: this crate lives under the repository root, whose
`.cargo/config.toml` carries `[patch]` entries for the legacy `memoryfold`/`sangdb` sources. They
are **unused** by this graph, but cargo writes them into the lock as `[[patch.unused]]` entries in a
hash order that changes between invocations, so `cargo test --locked` can report "cannot update the
lock file" while the lock file's bytes are unchanged (observed: the same sha256, alternating exit 0
and 101 across five identical `cargo metadata --locked` runs). It is not a dependency change;
`cargo test` without `--locked` is deterministic and is what the numbers above were measured with.

## Licence

Apache-2.0.

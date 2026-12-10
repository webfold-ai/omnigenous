# Data processing and CI/CD for ML, in Rust

**What this is.** The design of the pipeline layer and the model/dataset gate, and where each part
lands. The implementation of the omnigenous side is `webtrainer-pipeline/` (see its README); this
page is the map across the repositories, bottom-up.

**The rule.** The record is iotadb's, the executor is roadrunner's, the gate is caretaker's, and
the registry is freighter's. omnigenous owns the **Pipeline document** and the **run contract**
that ties them together. A second implementation of any of those is a defect with a name.

```
omnigenous  Pipeline document ──RunSpec──▶ roadrunner (executes, emits a run)
    │                                          │
    │                                          ▼
    └──────────── Fingerprint ◀────── iotadb::experiment (run/attempt/shard/artifact/metric)
                                               │
                caretaker (webfold-ml.yaml) ───┘  base vs head comment + finding
                                               │
                     freighter (ModelKit, pulled by Fingerprint)
```

## 1. A pipeline is data

A `Pipeline` is a YAML document of typed steps (see `webtrainer-pipeline/README.md` for the
schema). A step declares `inputs` and `outputs` by name and kind, the OCI image and command
roadrunner runs, and `retries`, `timeout_secs`, `resources`. The dependency graph is **derived
from the asset names**; a cycle is a load-time error with its path. The document is
content-addressed: its digest is its identity, so a pipeline version is pinned like every other
manifest.

**Not taken:** a scheduler. roadrunner already queues jobs and runs them in rootless containers;
Dagster's value here is its asset rule, not its daemon. Airflow's and Azkaban's DAG engines are
therefore read and left.

## 2. Every step is an experiment record

roadrunner, on picking up a step's job, produces one execution; the record is
`iotadb::experiment`'s five kinds:

| record | one row is | the mapping |
|---|---|---|
| `run` | one invocation of the step | `suite` = `pipeline:<digest>`, `target` = step, model column = image, `config_digest` = sha256(binary ‖ source rev ‖ argv), `dataset_digest` = sha256(resolved inputs) |
| `attempt` | one retry | `terminal` = exit verdict, `wall_ms` |
| `shard` | one slice of the pipeline run | the step as a shard of the pipeline run |
| `artifact` | one output or log | the output's content hash |
| `metric` | one number | wall, bytes, utilisation, the step's metrics |

The key is the `Fingerprint`. An upstream input folds the **producer's fingerprint**, so the key
is transitive over the graph, and `already_ran` answers "was this step materialized from this
input at this code version?" -- the cache Dagster gives you, from the record, not from a second
database.

The omnigenous side (`IotadbSink`) writes through iotadb's public `absorb` entry today, because
the five-kind writer's `write_run` is not public. The shard/artifact write is the iotadb-side
follow-up: one public record-write entry, owned by iotadb.

## 3. CI for models and datasets (`webfold-ml.yaml`)

CML's pattern, run by caretaker:

1. A PR changes a model, a dataset version or a pipeline.
2. caretaker reads `webfold-ml.yaml` at the repository root, runs the named eval through the
   pipeline on roadrunner (base revision and head revision), and each run lands as a record.
3. It reads the two records back, compares base vs head with `webtrainer_pipeline::mlgate`, and
   posts the table as one PR comment (the hidden `<!-- webfold-ml -->` marker updates the same
   comment instead of appending).
4. A regression beyond the declared tolerance is a **finding on the changed lines**, exactly like
   any other caretaker finding; `gate: true` blocks, `gate: false` warns.
5. A dataset change also triggers the validation suite (the data-validation item) as its gate.

The declaration is data, so a typo is a parse error, and a missing metric is `no base`/`no head`
-- never a pass.

The GitHub-native piece is a workflow that calls caretaker. Workflow files land by the SSH route.
Hosted Actions are billing-gated on this account; the self-hosted runner is the durable route, so
the workflow is landed when the runner exists rather than shipped dead.

## 4. The ModelKit contract

A model version is an OCI artefact: a manifest whose layers are the weights (content hash), the
dataset manifest digest, the code commit and the composed config, with the **Fingerprint** as an
annotation. freighter stores the blobs; a pull by Fingerprint reproduces the run's inputs exactly.
The registry names versions by the Fingerprint, never by a semver someone chose -- the same
discipline `caretaker-bump` applies to the tool's number.

`webtrainer-pipeline` builds and reads the OCI layout locally (`OciLayout::push`,
`pull_by_fingerprint`), which is the same bytes a registry serves, so the contract is proved
without a registry in the test.

## 5. What was not taken, and why

| incumbent | what it is | decision |
|---|---|---|
| Dagster | asset-graph orchestrator | take the **asset rule**; leave the scheduler/daemon |
| Airflow, Azkaban | DAG schedulers | leave: roadrunner is the executor |
| velda | dev-environment job submission (Go) | take the **idea**; leave the Go code and daemon |
| CML | CI-for-ML, metrics comment | take the **pattern**; caretaker owns the gate |
| KitOps | ModelKit OCI artefact | take the **artefact shape**; freighter is the registry |
| Spark, Hadoop | distributed dataframes | already ours at this scale in iotadb's columnar faces; take nothing |
| OpenRefine | interactive data cleaning | GUI is a customer-asked keep-the-GUI; its cluster/facet operations are a follow-up |
| DataFlow | data-processing framework | **unverified**: read at head, no decision until read |

# Upstream provenance

This crate takes **ideas and shapes**, not source. No upstream file is copied, so no upstream
licence text ships with it and there is no fork to merge from; the table records what was read,
where, at which commit, under which licence, and what was deliberately left behind. Every
upstream named here is Apache-2.0 except OpenRefine (BSD-3-Clause), which is not used.

| Here | Upstream | Upstream path | Upstream commit (read 2026-12-11) | Licence | Taken | Not taken |
|---|---|---|---|---|---|---|
| `src/pipeline.rs` | [dagster-io/dagster](https://github.com/dagster-io/dagster) | the software-defined-assets definitions (`python_modules/dagster/dagster/_core/definitions/assets`) | `47821858845143b2c8ee8d87d0fd78a1f425ad25` | Apache-2.0 | the **asset-graph rule**: a step declares inputs/outputs by name, and the graph is derived from the names; a materialization is a recorded event | the scheduler, the daemon, the Python runtime |
| `src/devenv.rs`, `src/submit.rs` | [velda-io/velda](https://github.com/velda-io/velda) | the run-submission surface (Go) | `ef23f35d2d475636e500923877279e6791a5cc71` | Apache-2.0 | the **idea**: a job derived from the dev environment (lockfile, toolchain, config), submitted without a hand-written manifest or image build | the Go code, the daemon, the snapshot machinery |
| `src/mlgate.rs` | [iterative/cml](https://github.com/iterative/cml) | `cml.yaml` and the metrics-comment action | `a3a66c74b218b08710f42bf599b066e37cb4cba7` | Apache-2.0 | the **pattern**: a repo-declared evaluation, a base-vs-head metrics table as a PR comment | the JavaScript action, the runner provisioning |
| `src/modelkit.rs` | [jozu-ai/kitops](https://github.com/jozu-ai/kitops) | the ModelKit manifest (pack/unpack) | `15bb606eda7f7ff8b2a9bf28de37bbfa6547f97f` | Apache-2.0 | the **artefact contract**: model + dataset + code + config packed as one OCI manifest with a layer per ingredient | the Go CLI, the registry implementation (freighter is ours) |
| -- | [apache/airflow](https://github.com/apache/airflow), [azkaban/azkaban](https://github.com/azkaban/azkaban) | -- | -- | Apache-2.0 | nothing | the scheduler engine: roadrunner already runs jobs in rootless containers |
| -- | [apache/spark](https://github.com/apache/spark), [apache/hadoop](https://github.com/apache/hadoop) | -- | -- | Apache-2.0 | nothing (already ours for this scale in iotadb's columnar faces) | the distributed dataframe runtime |
| -- | [OpenRefine/OpenRefine](https://github.com/OpenRefine/OpenRefine) | -- | -- | BSD-3-Clause | nothing here | the GUI (a customer-asked keep-the-GUI); its cluster/facet operations are a follow-up |
| `src/operator.rs` | [OpenDCAI/DataFlow](https://github.com/OpenDCAI/DataFlow) | the operator contract and the four-verb taxonomy (README sections 5-7 and the operator docs) | `3025ae6a7928ce08203ad93860d07de69e3ed061` | Apache-2.0 | the **shape**: an operator declares the key it reads and the `output_key` it appends to in a store shared by the pipeline, and operators are classified as generation, evaluation, filtering or refinement | the Python runtime, the 100+ concrete operators, the agent that assembles pipelines |

## Changes from upstream

Not applicable: nothing is copied. Where an upstream concept is implemented here, the
implementation is ours and is named in the table's "Taken" column; the differences are the
whole of the "Not taken" column.

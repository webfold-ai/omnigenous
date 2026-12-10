# Incumbent benchmarks and evals

Every performance claim about `peregrine` (serving) and `ai-gateway` (routing) is made **against a
named incumbent, on the same workload, on the same host, with the same client settings**. This page
is the process and the list. A number produced by a hand-rolled timer is not a result; the
measurement tools are the ones below, and we drive them rather than reimplement them.

The gateway already does this for TTFT: `ai-gateway/benches/ttft.rs` delegates to **GuideLLM**
(primary) and **AIPerf** (cross-check) instead of timing a loop, and says why in its own header.
This page generalises that rule to every incumbent and to the serving stack.

## 1. The process

1. **Name the workload.** One of: `ttft` (time to first token), `itl` (inter-token latency),
   `throughput` (requests or tokens per second at a fixed concurrency), `cache-hit` (prefix reuse),
   `fault` (behaviour under a slow, reset or partitioned dependency), `quality` (nDCG/accuracy on a
   labelled set). The workload picks the tool; the tool does not pick the workload.
2. **Fix the target.** A real endpoint with a pinned revision, a pinned model, a pinned
   quantisation and a pinned host. Record all four. An endpoint whose revision is not recorded is
   not a target.
3. **Run the incumbent.** The tool's own CLI, the tool's own scenario settings, its own JSON output
   captured verbatim into `bench/results/incumbents/<tool>/<date>-<rev>/`.
4. **Run ours.** The same scenario, the same request rate or concurrency, the same prompt and output
   lengths, the same host, the same client (the incumbent's own client where it has one, so the
   client is not a variable).
5. **Report three columns**: quality, speed, and the incumbent on the same split. Add the
   *reservoir floor* when a model is involved, and the shuffled control when a representation is
   claimed to carry signal.
6. **Write the evidence row.** Tool, tool revision, model, host, command, raw output path, and the
   three numbers. A row without a raw output path is deleted, not softened.

Interleave the runs (A/B/A/B), warm up before measuring, and repeat at least three times; report the
spread, not a single number. A p95 is a quantile of *that sample*, with `n`, never a claim about the
world.

## 2. The incumbents

Licences and activity were read from the GitHub API on 2026-11-24. The pin column is what a run must
record; nothing here is vendored into this repository.

| Incumbent | Repository | Licence | What it measures | Status |
|---|---|---|---|---|
| **GuideLLM** | [vllm-project/guidellm](https://github.com/vllm-project/guidellm) | Apache-2.0 | Real-world inference needs: TTFT, ITL, throughput at a target rate, under load profiles | **Primary.** The gateway's `benches/ttft.rs` already delegates to it |
| **AlgoPerf** | [mlcommons/algorithmic-efficiency](https://github.com/mlcommons/algorithmic-efficiency) | Apache-2.0 | The training-algorithm benchmark: performance profiles over fixed workloads, external-tuning ruleset with its own scorer | **Used**: one arm ran on `mnist` at the build box scale; the ruleset's nine workloads need 4xA100-class hardware |
| **AIPerf** | [ai-dynamo/aiperf](https://github.com/ai-dynamo/aiperf) | Apache-2.0 | Serving performance: latency and throughput across concurrency and request shapes | **Cross-check** against GuideLLM; a disagreement is investigated, not averaged |
| **inference-perf** | [kubernetes-sigs/inference-perf](https://github.com/kubernetes-sigs/inference-perf) | Apache-2.0 | GenAI inference performance for Kubernetes deployments: load generation, latency, throughput | **Adopted** for the cluster-shaped runs |
| **vLLM benchmarks** | [vllm-project/vllm `benchmarks/`](https://github.com/vllm-project/vllm/tree/main/benchmarks) | Apache-2.0 | The reference server's own suite: `vllm bench serve`, latency, throughput, prefix caching | **Adopted** where the scenario is comparable, since it is the shape most users compare against |
| **LLMPerf** | [ray-project/LLMPerf](https://github.com/ray-project/LLMPerf) | Apache-2.0 | Load-testing harness for LLM APIs: TTFT, output token throughput, per-request latency | **Adopted** for API-shaped runs. The URL given in the brief (`Emerging-AI/LLMPerf`, MIT, 1 star, last push 2024-09-19) is an older fork; the canonical repository is `ray-project/LLMPerf` (1,127 stars, last push 2024-12-09) |
| **sgl-eval** | [sgl-project/sgl-eval](https://github.com/sgl-project/sgl-eval) | Apache-2.0 | Accuracy evaluation for served models | **Adopted** for the quality column; no description upstream, so its scope is read from the source |
| **vLLM CI infrastructure** | [vllm-project/ci-infra](https://github.com/vllm-project/ci-infra) | Apache-2.0 | Not a runner: the infrastructure that runs vLLM's CI and performance benchmarks | **Reference only.** We copy the *shape* of its gates; we do not run it |
| **perf-eval** | [vllm-project/perf-eval](https://github.com/vllm-project/perf-eval) | **none declared** | Performance and accuracy evaluation for vLLM | **Reference only.** No licence means no redistribution and no vendoring; read it, cite it, do not ship it or wire it into CI |
| **Dynamo** | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) | **Apache-2.0** (read from the `LICENSE` file; GitHub reports NOASSERTION only because the file appends a DeepSeek test-data NOTICE) | Datacenter-scale distributed inference serving; owns `lib/{tokens,kv-hashing,router,mocker}` | **Adopted** — four of its crates are already here as `pgn-tokens`, `pgn-kv-hashing`, `pgn-kv-score`, `pgn-mocker` (see §4) |
| **CloudAI** | [NVIDIA/cloudai](https://github.com/NVIDIA/cloudai) | Apache-2.0 | NVIDIA's CloudAI Benchmark Framework: runs MLPerf-shaped suites across Slurm and Kubernetes systems, with its own test scenarios and reports | **Adopted** for system-scale runs; the suite that puts the other tools on a cluster |
| **Launch Kit** | [NVIDIA/k8s-launch-kit](https://github.com/NVIDIA/k8s-launch-kit) | Apache-2.0 | `l8k`: discovers NIC and GPU topology, generates Network Operator resources, deploys them in dependency order and validates their state and data-plane connectivity (SR-IOV, RDMA shared/host-device, InfiniBand, Spectrum-X) | **Adopted as a precondition for the network axis**: a distributed run over an unvalidated fabric measures the fabric. The validation report belongs in the evidence row |
| **AICR** | [NVIDIA/aicr](https://github.com/NVIDIA/aicr) | Apache-2.0 | AI Cluster Runtime: version-locked *recipes* of drivers, operators, kernels and system configuration for a GPU-accelerated Kubernetes cluster | **Adopted as a precondition**: a run records the recipe it ran on, so two numbers cannot be compared across unrecorded stacks |
| **GPU Operator** | [NVIDIA/gpu-operator](https://github.com/NVIDIA/gpu-operator) | Apache-2.0 | Creates and manages the GPU stack on Kubernetes: driver, container toolkit, device plugin, DCGM | **Adopted as provenance**: the driver/toolkit/DCGM versions are part of every evidence row |
| **NVSentinel** | [NVIDIA/NVSentinel](https://github.com/NVIDIA/NVSentinel) | Apache-2.0 | Detects and remediates GPU faults on Kubernetes nodes (XID errors, health events) | **Adopted for the fault workload**: a latency number measured over a sick node is a number about the node |
| **Knavigator** | [NVIDIA/knavigator](https://github.com/NVIDIA/knavigator) | Apache-2.0 | Testing, chaos and comparison of AI/ML **scheduling** systems on Kubernetes: manipulates objects, evaluates PromQL, runs scenarios | **Adopted for the scheduling axis**: the queueing/scheduling side that a single-endpoint load tool cannot see |
| **CCluster** | [NVIDIA/ccluster](https://github.com/NVIDIA/ccluster) | Apache-2.0 | Kubernetes-native platform for managing the end-to-end AI lifecycle with an efficiency focus | **Reference only**: a platform, not a measurement; we read it for the cluster shape |
| **NVFlare** | [NVIDIA/NVFlare](https://github.com/NVIDIA/NVFlare) | Apache-2.0 | Federated learning runtime: training across sites without moving data | **Adopted for the federated axis**, where a training claim spans sites rather than a single host |

## 2a. The environment and fault side

Six of the entries above are **not latency tools**, and listing them beside GuideLLM without saying
what they are for would be the mistake this section exists to prevent. They answer three questions a
benchmark cannot answer about itself:

| question | tool | what it gives the run |
|---|---|---|
| **What stack did this number run on?** | `aicr` (recipe), `gpu-operator` (driver, toolkit, DCGM versions) | provenance: the recipe and the versions go in the evidence row. Two numbers from different recipes are not comparable, and without the recipe we cannot tell |
| **Was the hardware healthy while it ran?** | `NVSentinel` | fault context: XID errors and node health during the window. A latency number measured over a failing GPU is a number about the GPU |
| **What did the scheduler do to it?** | `knavigator` (and `ccluster` as reference) | the scheduling axis: queueing, preemption and object-level behaviour that a single-endpoint load generator cannot observe |
| **Is the fabric underneath it validated?** | `k8s-launch-kit` (`l8k`) | the network axis: SR-IOV/RDMA/InfiniBand topology discovered, deployed and its data-plane connectivity validated. A distributed run over an unvalidated fabric measures the fabric |

`bench/incumbents/` therefore has two kinds of runner: the **measurement** runners (§3) and the
**environment** runners, which record state rather than latency:

```sh
bench/incumbents/aicr.sh          # the recipe / validation report for the target cluster
bench/incumbents/gpu-operator.sh  # driver, toolkit, DCGM and operator versions -> provenance row
bench/incumbents/nvsentinel.sh    # GPU health events in the measurement window
bench/incumbents/knavigator.sh    # a scheduling scenario (chaos / comparison)
bench/incumbents/k8s-launch-kit.sh # NIC/GPU topology discovery + data-plane validation report
```

Each refuses without a cluster context (`KUBECONFIG`) and writes what it read, not a score.


## 2b. The model-CI and pipeline incumbents

These are not latency tools: they are the shapes the pipeline and gate layer learns from. Nothing
is vendored, so no licence text ships with us; the per-repo take-in table (with the upstream
commit read) is `webtrainer-pipeline/UPSTREAM.md`.

| Incumbent | Repository | Licence | What it is | Decision |
|---|---|---|---|---|
| **Dagster** | [dagster-io/dagster](https://github.com/dagster-io/dagster) | Apache-2.0 | asset-graph orchestrator | **Take the asset rule** (the graph derived from named inputs/outputs, every materialization recorded); leave the scheduler |
| **Airflow** | [apache/airflow](https://github.com/apache/airflow) | Apache-2.0 | DAG scheduler | **Reference only**: roadrunner is the executor |
| **Azkaban** | [azkaban/azkaban](https://github.com/azkaban/azkaban) | Apache-2.0 | DAG scheduler | **Reference only** |
| **velda** | [velda-io/velda](https://github.com/velda-io/velda) | Apache-2.0 | run GPU/batch jobs from the dev environment (Go) | **Take the idea** (a run spec from the lockfile/toolchain/config, no manifest); never the code |
| **CML** | [iterative/cml](https://github.com/iterative/cml) | Apache-2.0 | CI for ML: a declared eval and a metrics comment | **Take the pattern**; caretaker runs the gate |
| **KitOps** | [jozu-ai/kitops](https://github.com/jozu-ai/kitops) | Apache-2.0 | ModelKit: model+dataset+code+config as one OCI artefact | **Take the artefact shape**; freighter is the registry |
| **OpenRefine** | [OpenRefine/OpenRefine](https://github.com/OpenRefine/OpenRefine) | BSD-3-Clause | interactive data cleaning | **Keep-the-GUI** if a customer asks; cluster/facet operations are a follow-up |
| **DataFlow** | [OpenDCAI/DataFlow](https://github.com/OpenDCAI/DataFlow) | read at head | data-processing framework | **Unverified** until read |

## 3. Running them

`bench/incumbents/` holds one script per tool. Each script:

- refuses with a clear message when the tool or the target is absent (it never prints a number it did
  not measure),
- runs the tool's own CLI against `TARGET`, with the scenario named on the command line,
- writes the tool's raw output under `bench/results/incumbents/<tool>/<date>-<rev>/`.

```sh
export TARGET=http://127.0.0.1:8080          # the endpoint under test
export MODEL=peregrine-countlm               # the model id the endpoint serves
export WORKLOAD=ttft                        # ttft | itl | throughput | cache-hit | quality
bench/incumbents/guidellm.sh                # primary
bench/incumbents/aiperf.sh                  # cross-check
bench/incumbents/inference-perf.sh
bench/incumbents/llmperf.sh
bench/incumbents/vllm-bench.sh
bench/incumbents/sgl-eval.sh
```

Tools are installed in a throwaway virtual environment, the way the gateway's bench README does it:

```sh
uv venv .venv && uv pip install --python .venv/bin/python guidellm aiperf
```

`bench/incumbents/perf-eval.sh` and `bench/incumbents/dynamo.sh` exist only to say *why* they do not
run (licence, and no code in this tree). They exit non-zero with that reason.

## 4. What we have taken from Dynamo

Four crates, and they are Apache-2.0 like the rest of Dynamo:

| here | Dynamo upstream (`lib/`) | what it does |
|---|---|---|
| `pgn-tokens` | `tokens` | the token wire types |
| `pgn-kv-hashing` | `kv-hashing` | KV-cache identity hashing |
| `pgn-kv-score` | `router` (scheduling selector and overlap) | the KV-aware routing score |
| `pgn-mocker` | `mocker` | the simulated engine used to drive the router without GPUs |

`serving/peregrine/crates/UPSTREAM.md` records each fork with its commit (`c3b7504…`), the renamed
symbols, and the fact that no logic changed. The fork path is `ai-il/il`, which is Dynamo's `lib/`
under another name — so "we have already taken parts of Dynamo" is accurate, and this page says it
in the place a reader will look.

**Licence obligation that follows:** Dynamo's `LICENSE` carries a NOTICE about test data derived from
DeepSeek-V3.2 under `lib/llm/tests/data/`. Our forks are code only and ship none of that data, so the
obligation is to *not* copy those files in; if a future import needs them, the NOTICE text travels
with them.

**What is still missing from Dynamo:** its `bench/` crate. That is the piece worth taking next for
the harness side, and it is why CloudAI and Dynamo both appear in §2 rather than only as vendored code.

## 4a. The statistics, and which crate owns them

A latency claim is a quantile, a mean and an interval, and those are **not** re-derived by hand here.
`apeiron` is the fixed-point and linear-algebra substrate — it has `numeric::{fixed_exp, fixed_ln,
fixed_sqrt, fixed_trig}` and the Q32.32 cells, and no quantile or confidence-interval primitive.
`statfold` owns the statistics in this house: `sketch::DdSketch::quantile` (exact merge, so runs can
be combined) and `infer::bootstrap_ci` (seeded, with `n` and the method on every result).

So the summariser folds the per-run values through **apeiron** where the quantity is Q32.32, and
takes the quantiles and intervals from **statfold** rather than inventing them. A summary that
computes its own percentile is the "hand-rolled timer" failure in another costume.

## 5. Where the results live

```
bench/results/incumbents/<tool>/<YYYY-MM-DD>-<target-rev>/
  command.txt          the exact command line
  stdout.log           the tool's own output, unedited
  *.json               the tool's own result files
  row.md               the three columns and the host/model/revision it was measured on
```

A result directory without `command.txt` and the raw output is not evidence, and a claim citing it
is withdrawn rather than defended.

## 6. What the official runs have actually produced (2026-11-24)

No valid MLPerf number exists yet. The three legs, from the runs themselves:

| leg | harness | what happened | result |
|---|---|---|---|
| **AlgoPerf** | `mlcommons/algorithmic-efficiency` @ `5849117`, its own `submission_runner.py` and `scoring/score_submissions.py` | `mnist` (a registered workload, **not one of the ruleset's nine**), real TFDS corpus 50k/10k/10k, external tuning, 5 trials, our closed-form fold against the shipped references | five reference arms ran (`adamw`, `momentum`, `nadamw`, `nesterov`, `sam`); `adafactor`/`lamb` raise `AttributeError: 'Hyperparameters' object has no attribute 'warmup_steps'` upstream, `shampoo` is JAX-only. Hardware is the build box (8 cores, one RTX 3060), not the ruleset's 4xA100 |
| **MLPerf Training** | `mlcommons/training`, the BERT reference at `retired_benchmarks/bert/` | the real WikiText-103 archive (MD5 `9ddaacaf…`), segmented by the reference's own code; the fold replaces the SGD update **of the read**, not of the encoder | **no number.** The reference is TF1 `tf.estimator`, removed in TF 2.16; the 2.15 wheel will not import against TF 2.19, and TF 2.15 needs Python ≤ 3.11 while the box has 3.12. Corpus, fold, solve and patch delivered; the measurement is skipped with that reason |
| **MLPerf Inference** | `mlcommons/inference` + LoadGen | our SUT carries the fold, not the reference model (GPT-J 6B does not fit 12 GB) | **`INVALID` on LoadGen's own validity criteria** (calibrated to the reference model's speed). No number printed |

The pattern in all three is the same and it is the right one: the harness, the corpus and the scorer
are the official ones; the arm is ours; and where the run cannot be valid, the row says why instead
of producing a number. What it would take to turn each into a number is listed in the MLPerf report
(`webtrainer` PR #18) - chiefly 4xA100-class hardware, MLCommons R2 access for the BERT corpus, and a
Muon submission upstream for the column we cannot get today.


## uzu (trymirai/uzu) — item 194

| incumbent | version | licence | what we took | what we refused | evidence |
|---|---|---|---|---|---|
| trymirai/uzu | `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074` | MIT, Copyright (c) 2025 Mirai Tech Inc. | `crates/uzu-engine-macros` → `pgn-uzu-macros` (the kernel variant DSL), the `encodable_block`/config-algebra STRUCTURE (read on the build box) | the GPU backends and shader toolchain (Metal/Slang/WebGPU/naga, clang-ast), `crates/legacy`, the apps, the dependency chain, uzu-engine's MoE/weaver code (ours is authoritative) | `serving/peregrine/crates/UPSTREAM.md`, `LICENSE.uzu`, `docs/OVERLAP-INDEX.md` |

## MSA torus task (arXiv:2603.28764) — item 358

Cayco-Gajic and Pellegrino, "Geometry-aware similarity metrics for neural representations on
Riemannian and statistical manifolds", arXiv:2603.28764v2, 7 Nov 2026 (NeurIPS 2026 Oral). The
paper's code is "released upon publication" (App. A2.1); nothing is vendored here, and no run was
made. The reading is `webfold-research` `docs/RESEARCH-MSA-2603.28764.md`.

| Incumbent | Repository | Licence | What it measures | Status |
|---|---|---|---|---|
| **MSA torus working-memory task** | [arXiv:2603.28764](https://arxiv.org/abs/2603.28764) (no code repository yet) | The paper is under arXiv's non-exclusive distribution licence; no code licence exists to take until the package is released | Intrinsic-geometry similarity of a linear-recurrence model's hidden state on `T² = S¹ × S¹`: the spectral-ratio distance between pullback metrics `G = JᵀJ` over the input-time manifold, against RSA (geometry) and DSA (dynamics) as controls (§3.2 of the paper) | **Design-only.** No run. The forward state map exists (`deltanet_chunk`, `serving/peregrine/src/serve/model/deltanet.rs:358`); the Jacobian w.r.t. the input angles and the generalised eigensolve do not (`docs/OVERLAP-INDEX.md`, the MSA section) |

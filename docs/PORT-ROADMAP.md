# Port roadmap: the incumbent tooling, in Rust

What it would take to own the capabilities of the benchmarks and evals in
[`EVAL-INCUMBENTS.md`](EVAL-INCUMBENTS.md) in our own Rust. Written after reading the trees.

## 0. The correction this roadmap needed

The first version treated `hosting-runtime`, Galvanize and saga as external or unknown. They are our
own code, and most of the GPU-side work already has a home:

| our tree | what it is | crates |
|---|---|---|
| **Galvanize** (`~/orca/workspaces/advfix2/Galvanize`) | the **deploy / provision / inventory engine** | `galvanize-cli`, `-conn-ssh`, `-helm`, `-http1`, `-inventory`, `-k8s`, `-modules-core`, `-modules-vyos`, `-playbook`, `-tofu`, `-vault` (11) |
| **hosting-runtime** (in the **saga** repo, `saga-main/hosting-runtime`) | the **fleet / lease** side | `r1-runnerd-fleet-lease` |
| **webtrainer / peregrine** (this repo) | the **measurement, serving and evidence** side | the workspace |

Capability hits measured in Galvanize: `inventory` **22** files, `fault` **57**, `kube` **9**,
`deploy` 6; `dcgm` 0, `xid` 0, `sriov` 0, `rdma` 0, `infiniband` 0, `promql` 0, `slurm` 0, `gpu` 0,
`nvidia` 0, `topology` 0.

So the division is: **Galvanize deploys and inventories, saga leases, peregrine measures.** The GPU
work is therefore not a port of four NVIDIA tools into a vacuum - it is four *modules* added to two
crates we already own, plus the measurement client in this repo.

## 1. The capability matrix

| capability | incumbent | our Rust today | where it goes | verdict |
|---|---|---|---|---|
| recipe / version-locked stack | AICR | Galvanize `-playbook` + `-tofu` + `-helm` exist; **no recipe artefact** | `galvanize-playbook` gains a recipe kind; the recipe id goes in the evidence row | **Small, and it is ours to do** |
| deploy the GPU stack | GPU Operator | Galvanize `-helm` deploys charts; **no GPU module** | new `galvanize-modules-gpu` (helm values for the operator, version-pinned) | **Small**: we already own the deployer |
| GPU **inventory** (model, count, driver, DCGM) | GPU Operator / AICR | Galvanize `-inventory` (22 files) has no GPU facts | `galvanize-modules-gpu` inventory facts | **Do first** - every other GPU step records against it |
| GPU **fault / health** (XID) | NVSentinel | Galvanize has `fault` (57 files) - error handling, not GPU health | `galvanize-modules-gpu` health probe, into the evidence row | **Port the read half only.** Remediation is not ours |
| network **validation** (SR-IOV, RDMA, IB) | k8s-launch-kit | Galvanize `-modules-vyos` (network config) exists; **no data-plane probe** | `galvanize-modules-vyos` + a connectivity probe over `transport` | **Port the check**, not the Network Operator generator |
| **scheduling / allocation** of the nodes a run uses | knavigator, ccluster | **saga `r1-runnerd-fleet-lease`** already leases fleet capacity | hosting-runtime: GPU-aware lease | **Extend what we have**; no knavigator port |
| TTFT / ITL / throughput **client** | GuideLLM, AIPerf, LLMPerf, vLLM bench | nothing (the gateway shells out to GuideLLM) | `peregrine-bench` in this repo | **Port** - last, because it is the only one with no home yet |
| latency **statistics** | inside each tool | `statfold` (DdSketch quantile, bootstrap CI), `biota_metrics` histograms, `apeiron` Q32.32 | already owned | **Compose, do not port** |
| distributed serving **router** | Dynamo | **already forked**: `pgn-tokens`, `pgn-kv-hashing`, `pgn-kv-score`, `pgn-mocker` | `serving/peregrine/crates/` | **Done**; Dynamo's `bench/` is next |
| federated training | NVFlare | nothing | peregrine's training half | **Only on demand** |

## 2. The GPU work, in order

The order is dictated by one rule: a measurement is only comparable if the stack, the hardware and the
fabric are recorded, so those come before the measurement client.

| # | what | crate | why this order | size |
|---|---|---|---|---|
| **G0** | **GPU inventory**: model, count, driver version, DCGM version, MIG state, as Galvanize inventory facts | `galvanize-modules-gpu` (new) | everything else records *against* this; without it a latency row names no hardware | small |
| **G1** | **recipe**: a version-locked stack artefact (driver + operator + toolkit + DCGM) that a run names | `galvanize-playbook` | AICR's actual value is the recipe id, not its CLI; we already own the playbook engine | small |
| **G2** | **deploy the GPU stack** from that recipe | `galvanize-modules-gpu` + `galvanize-helm` | we own the deployer; the operator chart is a values file, not a program | small |
| **G3** | **health probe**: XID and node-health events into the evidence row, and a rule that marks a run's window dirty | `galvanize-modules-gpu` (read half of NVSentinel) | a latency number over a failing GPU is a number about the GPU | small |
| **G4** | **fabric check**: data-plane connectivity for SR-IOV / RDMA / IB before a distributed run | `galvanize-modules-vyos` + `transport` probe | a distributed run over an unvalidated fabric measures the fabric | medium |
| **G5** | **GPU-aware leases**: a benchmark run reserves the nodes it measures, so another job cannot land on them mid-run | hosting-runtime (`r1-runnerd-fleet-lease`) | this is the scheduling axis, and it is ours already | medium |
| **G6** | **the measurement client**: ttft/itl/throughput over `transport` + `servelet`, emitting the incumbents' JSON | `peregrine-bench` (this repo) | last, because everything above makes its numbers mean something | medium |
| **G7** | **the summariser**: `apeiron` fold + `statfold` quantiles and CI, refusing when `n` is too small | `peregrine-bench` | small, and it turns the incumbents' output into claims too | small |

G7 can land before G6 without blocking anything, and should: it is the piece that makes every other
row usable, including the incumbents' own output.

## 3. What we do not port, and why

- **GuideLLM, AIPerf, LLMPerf, vLLM bench as products.** We port the *client* shape we need (P0) and
  keep consuming them for cross-checks. Re-implementing four load generators is four maintenance
  burdens for one capability.
- **CloudAI's scenario engine, AICR's recipes, NVSentinel's remediation, k8s-launch-kit's deployer,
  knavigator's scheduling suite, ccluster's lifecycle.** These are ecosystem platforms whose value is
  the ecosystem. We read their reports and record them; we do not become them.
- **A Kubernetes client.** If P2 needs one, it uses `kube` (Apache-2.0) rather than a hand-written
  client; writing one would be the `bedrock` mistake with a new name.

## 4. The dependency decision P2 forces

Everything in P2 talks to a cluster. Today we have **no Kubernetes client in Rust** (measured: 0 files
in `hosting-runtime`, 0 in `tasmanian-cloud`'s own code beyond 9 mentions). The options are:

1. `kube` + `k8s-openapi` (Apache-2.0, the ecosystem default) - adopt it in `hosting-runtime`;
2. shell out to `kubectl` and parse, the way the incumbent runners here do - cheap, fragile, and it
   makes the probe untestable without a cluster;
3. no client at all: the probes read files that the operator already wrote.

**Recommendation: (1) for the probes, (3) where it is enough.** (2) is what `bench/incumbents/*.sh`
does today, and it is acceptable for a shell runner and not for a claim.

## 5. What this roadmap does not know

- Galvanize's `fault` matches (57 files) were counted by name, not read: the GPU health probe may
  overlap an existing module rather than need a new one. Read `galvanize-modules-core` before writing
  G3.
- `r1-runnerd-fleet-lease` was read by name only; whether it already carries hardware shape (GPU
  model, count per node) decides whether G5 is an extension or a rewrite.
- Nothing here was compiled.

## 6. The apeiron control — the drift this roadmap found (2026-11-24)

The MLPerf arms are **Python, and apeiron is not in them.** Measured in the tree that ran them:
`mlperf/` is **8 `.py` files and 0 `.rs`**, and `algoperf/closed_form_fold/fold.py` says in its own
docstring that it is *"a faithful port of `webtrainer_core::GramShard`"*.

That is two rungs of drift, not one:

| rung | what it is | evidence |
|---|---|---|
| **apeiron** | the core: `learn::gram::gram_fold_i8`, `learn::solve::eig::top_eigh` + `cone_fraction`, `learn::solve::chol::chol_solve` | the imports exist here: 11 `apeiron::learn::solve`, 5 `apeiron::learn::gram` |
| **`webtrainer-core`** | re-implemented the fold and the solve instead of calling apeiron: `pub fn solve_ridge` (`webtrainer-core/src/lib.rs:447`), `GramShard` with its own merge test (`:734`) | the drift, in Rust |
| **`fold.py`** | a Python port of the re-implementation | the arm that produced the AlgoPerf numbers |

So the AlgoPerf row's numbers - `~0.80` versus the incumbent's `~0.93`, the `+1.3`-point lift, the
15 % int-grid gap - are statements about a **Python port of a hand-rolled shard**, two rungs below the
core. Per VERF-9 they license nothing about apeiron's fold until they are re-measured on it.

**The control, as a build-time rule, not a review-time hope:**

1. `apeiron` is the only implementation of the Gram, the spectrum and the solve in this workspace.
2. `webtrainer-core::solve_ridge` and `GramShard` become thin calls into
   `apeiron::{learn::gram, learn::solve}` - or are deleted.
3. A control test asserts the workspace's Gram/eig/solve agree with apeiron's faces; drift fails the
   build, not the review.
4. The AlgoPerf arm is then a **Rust binary** driven by the harness as a subprocess (the harness's API
   is Python; the boundary is a process and an `npz` exchange, never a Python fold).
5. Every number in the old row is relabelled as the Python port until step 4 re-measures it.


## uzu (item 194)

- [x] `crates/uzu-engine-macros` forked as `serving/peregrine/crates/pgn-uzu-macros` (standalone
      manifest, empty `[workspace]`, `LICENSE.uzu` unchanged beside it, SPDX headers on every
      copied file, upstream commit `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074`).
- [x] The per-variant expansion made conditional so the DSL does not depend on uzu's Slang/Metal
      build script; upstream's behaviour is kept whenever a generator is present.
- [ ] The consumer-side generator that writes the per-variant files — OURS, emitting apeiron's
      SPIR-V builder calls for the GPU variant and the CPU reference for the other. This is the
      fusion seam `apeiron::src/gpu/decode/model.rs` needs.
- [ ] uzu's MoE/weaver STRUCTURE re-expressed on our own primitives only if it is strictly better
      than `apeiron::src/gpu/nn/moe.rs` + `serving/peregrine/src/serve/model/moe.rs`; the three
      readings are in `docs/OVERLAP-INDEX.md`.

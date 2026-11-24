# Port roadmap: the incumbent tooling, in Rust

What it would take to own the capabilities of the benchmarks and evals listed in
[`EVAL-INCUMBENTS.md`](EVAL-INCUMBENTS.md) in our own Rust, and what we already have. Written after
reading the trees, not from memory; every "we have" and "we do not have" below was measured.

## 0. What the trees actually contain (measured 2026-11-24)

| tree | shape | capability hits |
|---|---|---|
| `hosting-runtime` (`~/orca/workspaces/hosting-runtime`) | `Galvanize/`, `servelet/` - no `crates/` directory | dcgm 0, xid 0, sriov 0, promql 0, kube 0, slurm 0, histogram 0, load 0, federated 0 (files matching, `.rs`) |
| `tasmanian-cloud` (`~/projects/tasmanian-cloud`) | `runtime/`, `servelet/` | kube **9** files, metric 1; dcgm 0, xid 0, sriov 0, promql 0, slurm 0, histogram 0, ttft 0 |
| `webtrainer` (this repo) | the serving + training workspace | ttft **4**, histogram **5**, recipe **7**, slurm 2; dcgm 0, xid 0, sriov 0, promql 0, kube 0, loadgen 0, federated 0 |

**The honest headline: none of the environment capabilities exist in our Rust today.** No DCGM, no XID
handling, no SR-IOV/RDMA topology, no PromQL, no Kubernetes client, no Slurm integration, no load
generator. What we do have is the substrate the port would be built on: `servelet` (HTTP), `transport`
(TCP/TLS/gossip), `apeiron` (fixed-point, tables, Gram/solve), `statfold` (quantiles with exact merge,
bootstrap CI), `iotadb` (durable tables, Lorelake), `biota_metrics` (histograms), and this repo's
serving and training stack.

That is not a small port. It is also not one port: it is five, with different owners and different
urgency.

## 1. The capability matrix

| capability | incumbent | our Rust today | port target | verdict |
|---|---|---|---|---|
| TTFT / ITL / throughput **client** | GuideLLM, AIPerf, LLMPerf, vLLM bench | **nothing**; the gateway shells out to GuideLLM (`ai-gateway/benches/ttft.rs`) | `peregrine-bench` (new crate) over `transport` + `servelet` | **Port.** This is the one that unblocks every latency claim we cannot currently make ourselves |
| latency **statistics** (p50/p95/CI, exact merge) | inside each tool | `statfold::sketch::DdSketch::quantile`, `statfold::infer::bootstrap_ci`; `biota_metrics` histograms | already there | **Do not port** - compose. `apeiron` folds Q32.32 quantities, `statfold` owns quantiles |
| scenario/workload **definitions** | CloudAI test scenarios, inference-perf configs | nothing | `peregrine-bench` scenario file (TOML) | **Port narrowly**: our scenarios only, not a scenario engine |
| cluster **conformance / recipe** | AICR, CloudAI | nothing | `hosting-runtime` (it owns deployment) | **Port later**, and only the *report* shape: we consume AICR recipes, we do not re-implement them |
| GPU **provenance** (driver, toolkit, DCGM) | GPU Operator | nothing | `hosting-runtime` probe + the evidence row | **Port small**: read versions, write them into the row. No operator logic |
| GPU **fault detection** (XID, health) | NVSentinel | nothing | `hosting-runtime` fault axis, feeding `caretaker-chaos` style scenarios | **Port small**: read events, mark the window dirty. Remediation is not ours |
| **scheduling** testing / chaos | knavigator, ccluster | nothing | not ours - `caretaker-chaos` + `caretaker-harness` already own chaos scenarios | **Do not port.** Point the existing harness at a cluster |
| **network** validation (SR-IOV, RDMA, IB) | k8s-launch-kit | nothing | `transport`'s own connectivity checks + `hosting-runtime` | **Port the check, not the deployer**: a data-plane probe, no Network Operator generation |
| **federated** training/eval | NVFlare | nothing (webtrain is single-site distributed) | `peregrine-train` (this repo's training half) | **Port later**, and only if a federated claim is ever made |
| distributed serving **router** | Dynamo | **already forked**: `pgn-tokens`, `pgn-kv-hashing`, `pgn-kv-score`, `pgn-mocker` | `serving/peregrine/crates/` | **Already done** for four crates; Dynamo's `bench/` is the next piece worth taking |

## 2. The phases

**P0 - the measurement client (highest value, smallest surface).**
A Rust load generator that speaks the OpenAI-shaped surface through `servelet` + `transport`, and
emits raw per-request timings. Not a suite: one binary, three workloads (`ttft`, `itl`, `throughput`),
a scenario file, and a JSON output whose schema is the incumbents' (so the same summariser reads
ours and theirs). *Why first:* every latency claim in this repo is currently delegated, which means we
cannot measure our own stack on a machine the incumbent tools are not installed on - and the AI gateway
already proves the delegation pattern works, so this replaces the delegation only where we need to.

**P1 - the summariser (tiny, and it makes P0 usable).**
`peregrine-bench summarise <dir>`: read the tools' JSON, fold Q32.32 values through `apeiron`, take
`statfold::DdSketch::quantile` and `infer::bootstrap_ci`, write the three-column row. Refuses when `n`
is too small to state a quantile. *Why second:* it is the piece that turns any of the tools' output
into a claim, including the incumbents' - so it pays for itself before P0 lands.

**P2 - the environment probes (small, and they stop us making uncomparable claims).**
Three read-only probes, in `hosting-runtime`: the recipe (AICR report), the GPU stack versions (GPU
Operator's ClusterPolicy + node info), and the fault window (NVSentinel events). Each writes one
`row.md` fragment; none remediates, deploys or schedules. *Why third:* a latency number without them
is uncomparable to the next one, which is the defect the eval process exists to prevent.

**P3 - the network probe.**
A data-plane connectivity check (SR-IOV / RDMA / IB path) that answers "is this fabric usable for a
distributed run", built on `transport`, not on Network Operator generation.

**P4 - federated (only on demand).**
`peregrine-train` gains a site-to-site mode, or NVFlare is consumed as-is. No work until a claim needs
it.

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

- `hosting-runtime` as checked out in this workspace has **no `crates/` directory** and zero matches
  for every capability keyword. Either the crate layout differs from what I looked at, or the checkout
  is incomplete. The P2 targets are therefore named as "`hosting-runtime`" and the *exact crate* is
  unverified.
- Nothing here was compiled. This is a reading of the trees plus the incumbents' own documentation.

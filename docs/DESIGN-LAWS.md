# Design basis: scaling and planning laws for webtrain and modelfold

Status: design. Part 1 (this file) fixes what each law means for our system, what it obliges the harness to enforce, and
what we do not claim. Part 2 (a lifecycle monitor over the meters we already have) is specified at the end and built as `webtrain-harness monitor` (`webtrainer-harness/docs/MONITOR.md`). `webtrainer-harness`
`docs/LAWS.md` documents the measurement tool (`laws` subcommand); it fits curves and it is not this design.

Sources of fact used here, and their grade:

* **Proved** (core Lean 4, no Mathlib, in `ptyktos/modelfold` `proof/` and `proof/Quorum.lean` here). Statements about a
  model defined in the file, never about the Rust.
* **Measured** on one shared 4-vCPU box, small n. Cited with its document.
* **Standard** (textbook property of the named law, not re-derived here). Labelled as such.
* **Assumed**: anything else. Labelled.

## 0. The one structural fact everything hangs on

Fold training is a left fold into a commutative monoid, and the same state can be merged in any shape of tree.

Proved: `merge_comm`, `merge_assoc`, `unfold_merge`, `merge_unfold` (count tables, `FoldExact.lean`); `gram_merge`,
`gram_perm`, `cross_merge`, `gram_unfold`, `stats_remove_row` (Gram and cross statistics, `GramExact.lean`);
`accCost_add`, `sharded_total` (accumulate work is additive over any row split), `mergeCost_per_shard` and
`merge_shard_eq_row` (merging one shard costs `d² + d·out` and does not contain `N`), `breakeven_iff`
(`WorkModel.lean`, counted multiply-adds under stated assumptions F and S).

Consequences used below: (a) shards need no communication while they accumulate; (b) there is exactly one reduction, of
`m` summaries, whose cost is independent of how many rows each shard saw; (c) any removal is an exact subtraction, so
a model can be shrunk without a retrain; (d) the count model's `windows_append` law means independent shards lose exactly
the at most `n-1` windows that cross a boundary, so the shard seams are a known quantity.

What this does NOT give: any statement about quality. Cost per unit of quality is empirical (`WorkModel.lean` says so in its
header, and `modelfold/docs/GRADIENT-BASELINE.md` is the first measurement: CountLM beats an under-trained 0.48M-parameter
byte transformer at 1M and 8M training bytes, but the transformer never reached CountLM's quality, so no matched-quality
ratio exists yet).

## 1. Amdahl, Gustafson, Gunther (the Universal Scalability Law)

Standard: Amdahl bounds speedup by `1/s` for serial fraction `s` at fixed size; Gustafson scales the problem with the
workers; the USL adds a pairwise coherency term `b·N(N-1)` that can make throughput fall.

What our structure says:

* Gram-style fold (`foldtrain`, `foldjepa`, `foldlm` ridge): serial work is the one solve `d³ + d²·out` plus the reduction
  `m(d² + d·out)`. Both are independent of `N` (proved above). So the *modelled* serial fraction is
  `s(N) = (solve + merge) / (N·rowCost + solve + merge)`, which falls as `N` grows. That is Gustafson's regime, and it is why
  fold is told to scale the data with the cores instead of holding it fixed. This is a statement about the cost model, not about
  seconds: memory traffic and the Cholesky's own parallelism are not in it.
* The coherency term: shards share nothing while accumulating, and the merge is a tree of associative adds, so the
  pairwise `b·N(N-1)` term has no source in the accumulate phase. Data-parallel gradient training synchronizes every step
  (standard: an all-reduce of the gradients per optimizer step, `K·N/B` of them); we do not model or measure that here, it is an
  assumption about the comparison, not a result.
* Measured (docs/LAWS.md, `scal/threads.log`): the streaming count-model fold on a 16 MB prefix reached about 2.0x on 4
  cores, Amdahl `s` between 0.3 and 0.5 on a noisy shared box. That serial part is NOT the Gram solve (a count model has no
  solve). A phase breakdown has since been measured (`ptyktos/modelfold` PR 6, `docs/SERIAL-PART.md`, n=3, same shared box,
  core 0 probably contended on the 1-core rows): at 4 cores `train+freeze` is 5.04 s, speedup 2.8x, Amdahl `s` about 0.15.
  Per phase: partition 2.5x, accumulate 4.2x, link 4.2x, and freeze 1.05x. The freeze (`into_reader`, one thread) is about
  87% of the serial excess; partition imbalance is most of the rest, and reading the file is 0.14% of the total with a warm cache.
  The two runs disagree on `s` (0.15 against 0.3 to 0.5) and neither is a clean idle-box measurement, so the figure is not pinned
  down. Only the phase breakdown attributes the serial part, and it says: the freeze, not the Gram solve and not the reader.
  Making the parallel phases faster cannot help;
  parallelising the freeze (not done: it needs an argument that `Lane::build` is order-insensitive) is the next lever.

Obligations on the harness:

1. Every fold arm reports phase seconds (read/partition, accumulate, merge, freeze, score), not only `train_seconds`.
   `fold_scale` already reports train and freeze; the rest is added when the serial part is attributed.
2. A scaling claim names its regime: fixed size (Amdahl) or scaled size (Gustafson), and the worker counts measured. No
   statement past the largest measured worker count (the harness `laws scaling` already refuses; this makes it a rule of
   the report, not only of one command).

## 2. Critical path method, Brooks, Hofstadter

Standard: a job's wall time is at least its critical path `L` and at least `W/p`; Graham's bound gives `W/p + L(1-1/p)` for a
greedy schedule; Brooks: adding workers to a late job adds communication paths (`n(n-1)/2`) and ramp-up; Hofstadter: it takes
longer than you expect, even when you account for Hofstadter's law.

* The lifecycle is a DAG: ingest, dedup (`corpusforge`), tokenize, fold shards, merge, freeze, evaluate, serve, and the
  later `unfold` and refold edges. The harness `laws path` computes `L`, slack and the Graham bounds from `needs:` edges. The
  serial fraction of the DAG is `L/W`, which is Amdahl's `s` for the whole pipeline, so a stage on the critical path is
  where speedup effort pays, and any other stage has slack and is not worth optimizing first (the law of triviality in
  reverse: measure and optimize by share of the critical path, not by how easy a stage is to discuss).
* Brooks: merges are associative, so the reduction is a tree whose shape does not change the result (`merge_assoc`). The
  coordination cost of adding a shard is bounded by one merge (`merge_shard_eq_row`), not by a growing number of pairwise
  exchanges. That is the structural reason we expect adding shards to a late fold job not to slow it; the expectation is
  unmeasured beyond 4 cores.
* Hofstadter: `jobs/scaling_*.yaml` carry straight-line `est_seconds` extrapolations and say so. The rule is that a
  plan built from an extrapolation shows the calibration ledger's bias and interval next to it
  (`calibrate.rs`, tcofold's `refit_decision`), and a plan with no calibrated cell for its (substrate, hardware) says
  "uncalibrated". Our own memory estimate (about 710M bytes fit in 15 GB at order 6, `SCALING-LIMITS.md`) is an
  extrapolation of three measured points and is labelled as one.

## 3. Jevons paradox, induced demand (Lewis-Mogridge)

Standard: when a resource gets cheaper to use, total consumption can rise.

A fold is cheap and can be undone exactly. The expected behaviour is more training runs, more refolds after each
unlearn request, and more providers reachable through the aggregator, so total spend and total energy can rise while the unit
cost falls. Therefore:

1. The ledger's primary quantities are totals per period (dollars, joules, runs) and the unit costs together; a unit cost is
   never reported alone.
2. Budget guards (`budget_usd`, the always-terminate rule of the provider adapters) act on totals per job and per period,
   not on unit cost.
3. A Jevons signature (unit cost falling while a period total rises) is reported as an observation over the listed
   periods. It is not a verdict and is not called a law (`laws jevons` does this).
4. Energy is only ever a measured reading. A modelled energy figure is labelled modelled, never summed with readings.

## 4. Parkinson, the law of triviality, and Zawinski, Peter, Dilbert for swarms, routers and MoE

Parkinson and triviality first, since they bind the harness itself:

* Parkinson (work expands to fill the time or budget): the harness reports the distribution of `actual / budget` over
  finished runs; a run's budget is a hard cap with an always-terminate guard, so the cap binds. A default `timeout_s` that
  nobody chose is indistinguishable from a chosen one, and the report says so.
* Law of triviality: effort is allocated by share of measured cost. Phase seconds (item 1 of section 1) and the critical
  path decide what is worth discussing; details that are a small share of the path are not.

Zawinski, Peter and Dilbert apply when the "organization" is a swarm of agents, a router over workers, or a mixture of
experts. These are heuristics about selection and scope, labelled Standard; the obligations below are ours.

* **Peter principle (promotion to the level of incompetence).** In a swarm or router, a worker that succeeds is given more and
  harder work until it fails. The failure mode is load and difficulty concentrating on whatever won recently. (MoE has the
  same shape: a router that favours the currently best expert starves the rest, standard "expert collapse"; we have not
  measured it.) Structural defences already in our code, each proved about a model defined in its file, not about the Rust:
  - `memoryfold` `proof/ClaimPromotion.lean`: promotion moves one step at a time (`step_le_one`), an agent's own
    conclusion never moves a claim (`agent_noop`), and `established` needs an unbroken chain of evidence
    (`established_needs_chain`); a contradiction demotes. An agent cannot promote itself, and a promotion is earned at
    the next level, not inherited from the previous one.
  - `peregrine-ng` `pgn-kv-score` `proof/Scoring.lean`: the router's cost is monotone in a worker's load
    (`cost_mono_load`) and in overlap (`cost_mono_overlap`), so a worker that attracts work pays for it. Whether this prevents
    concentration under real traffic is not shown.
  Obligations: (a) promoting an arm, worker or expert to harder work requires held-out evidence at the harder level,
  stratified by difficulty, never the average over the easy cases it was promoted on; (b) every router or promotion rule has a
  demotion rule with its trigger written down; (c) per-worker load share is a lifecycle meter (a Gini or max-share over the
  period), because concentration is the early symptom.
* **Dilbert principle (promoting the least competent to management).** The coordinator, router or planner is the part
  of a swarm that is not doing the work, so it is where weak components accumulate unnoticed. Two measurable consequences:
  the coordinator is the serial fraction of the swarm, since its decisions are on the critical path (the Amdahl term of
  section 1 applied to agents: coordinator seconds, tokens and joules as a share of the total), and its competence is the
  quality of its routing, which is measurable as regret against the best fixed assignment on a held-out task set.
  Obligations: (a) the coordinator's overhead share (time, tokens, joules, dollars) is a first-class meter, reported next to
  the workers' share; (b) the router is evaluated as a model of its own, with regret and its confusion between workers, on a
  held-out set, before it is trusted with the workers' output; (c) where a router can be replaced by an exact rule it is (the KV
  router's score is a total order over candidates, `select_total`, `select_eq_of_same_members`, so equal inputs choose the same
  worker whatever order they are listed in).
* **Zawinski's law (software expands until it can read mail).** In an agent system this is capability and tool creep: each
  added tool, MCP surface or agent role is free to add and charged to everyone afterwards (context tokens for its description,
  another meter, another way to fail). Obligations: (a) a new capability enters through a manifest entry that names its
  budget line, its meter and the eval that guards it; none is added without all three; (b) the manifest size and the
  context cost of the tool descriptions are metered, and growth in them over a period is reported next to the Jevons
  observation (section 3); (c) the harness core stays small, with providers as adapters behind one trait (`provider.rs`).

What this adds to the monitor (section 6): alarm 7 (load concentration across workers or experts), alarm 8 (coordinator
overhead share above its stated band), alarm 9 (a promotion without held-out evidence at the new level), and alarm 10
(capability manifest growth without a matching eval).
## 5. Lifecycle accounting: what is metered at each stage, and where it already lives

The meters are mostly not new. What we forked and built already carries them; the work is wiring them into one record and
one alarm path. Grade: **[R]** read in the checkout, **[U]** not run here (no GPU, no cluster, no credentials on this box).

| Stage / quantity | Existing source | State |
|---|---|---|
| per-worker load: active requests, active prefill tokens, active decode blocks, blocks a request would add | `pgn-kv-score` `types.rs` (the Dynamo-derived router's worker snapshot) [R] | exists in the router; not yet exported as a period series |
| router decision quality, offline | `pgn-mocker` `cluster.rs` (`Cluster`, `SimReport`, `Summary`): replay a request trace through N engines under a policy [R] | exists; the regret-against-best-assignment comparison is a use of it, not yet written |
| training run telemetry: connection latency, run events, coordinator and client state | webtrainer `shared/metrics` (OpenTelemetry instruments, iroh metric groups), `shared/event-sourcing`, `shared/coordinator`, and the `telemetry/` stack (OTLP collector, Prometheus, Loki, Grafana dashboards) [R] | exists for the Psyche runs; harness records are not yet pushed into it |
| measured GPU energy | modelfold `src/gpu/vulkan.rs` `nvml` (`nvmlDeviceGetTotalEnergyConsumption`) and `examples/energy_bracket.rs` (the window technique); `docs/research/zeus.md` recommends adopting `zeusd` for AMD SMI and RAPL as well [R] | `webtrainer-harness/src/energy.rs` (std only): RAPL powercap, `nvidia-smi` total-energy counter with a sampled `power.draw` fallback labelled `smi-sampled`, `amd-smi` (parser unverified), bracketing local and ssh arms into `RunRecord.energy`; `webtrain-harness energy probe`; see `docs/ENERGY.md` [R for the code against fakes, U on every real device] |
| energy and carbon model (a model, never summed with readings) | `hosting-runtime` `cost-esg`, `cost-estimate/src/energy.rs`, `RunRecord.energy` and `energy_pue` [R] | exists |
| prices, substrates, ranking | `compute-catalog` (`catalog`, `rank`, `substrate`, `gate`), `cost-estimate` (`band`, `estimator`, `usage`) [R] | exists |
| place a job on Modal, RunPod, Prime Intellect, Slurm, Kubernetes (incl. Run:ai/KAI), plain ssh, local | harness `providers/{slurm,primeintellect,k8s}.rs`, `provider.rs` (`ProcessRunner`, russh over Warpgate), `docker/` entrypoints; Modal has no Rust SDK, see `docs/PROVIDERS.md` [R] | one trait, `ProviderRunner`; none run against a live account [U] |
| idle autostop, TTL, quotas, audit | `tas-devenv-gateway` `lifecycle.rs` (`reconcile_once`) in hosting-runtime (`docs/research/fleet-and-planes.md`) [R, earlier research] | exists for dev environments, not wired to harness runs |
| a long, cost-bearing job's phases, compensation, idempotency key | saga executor (`docs/research/orchestration-layer.md`) [R, earlier research]; harness `saga.rs` envelope | partial: that research lists two concrete envelope defects |
| fold seconds, peak RSS, table bytes, bits per byte, exactness | `fold_scale` `PTYK_METRICS`; `heldout` key in schema 3 | exists; phase seconds beyond train and freeze are missing |
| unlearn and refold: rows removed, exactness | `fold_scale --check-merge`; proved `unfold_merge` | exists |
| data prep: CPU-seconds, bytes | `corpusforge` CLI | not yet in records |
| serve: requests, tokens, joules per token | `peregrine-ng` `countlm_serve` | no meter yet |

## 6. Part 2: lifecycle monitor (all ten alarms built)

Goal: per-run and per-period tracking of performance, energy and cost for webtrain + modelfold across Modal, RunPod, Kubernetes,
docker and the rest, with the laws used only as alarm definitions. It is a thin layer over the sources in section 5: harness
records and `PTYK_METRICS` in, the existing OTLP/Prometheus/Grafana stack and the usage-event path (`usage.rs`) out. It adds no
second metrics system.

All ten are implemented in `webtrainer-harness/src/monitor.rs` as pure functions returning Fired{evidence, noise_judged_against}, Quiet or InsufficientEvidence{need}, run by `monitor check` (exit 0 quiet, 2 fired, 3 insufficient under `--strict`). Tested on synthetic fixtures of known answers only; none has run on real data. Input formats are in `MONITOR.md`: baseline JSON (alarms 1, 2, 6, 10), the router-trace NDJSON (7, 8), the promotions NDJSON (9), the capability manifest YAML (10); alarms 3, 4, 5 read records (and `--spec` for 3 and 4). Export: `monitor export` writes Prometheus textfile, OTLP JSON and usage-event text; nothing is sent.

Alarms, each with the minimum evidence it needs before it may fire:

1. **Scaling regression**: a measured Amdahl `s` (or speedup at a worker count) outside the baseline interval for the same
   job and hardware. Needs at least 4 worker counts in the baseline, and prints the noise it was judged against.
2. **Calibration drift**: tcofold's `refit_decision` on the ledger (Hofstadter): bias beyond its half-width over at least
   the minimum sample.
3. **Budget pressure**: `actual/budget` for the period (Parkinson), and spend growth with falling unit cost (Jevons), listed
   with the periods.
4. **Critical-path slip**: a stage on the critical path whose measured seconds exceed its estimate band, with the slack of the
   others shown.
5. **Exactness**: any fold or merge arm whose `merge_exact` is false when it was requested, or whose bits per byte differs
   from the reference path beyond f64 rounding (the scaling-limits change was accepted on bit-identical results).
6. **Quality**: held-out bits per byte versus the previous record of the same arm on the same `heldout` contract; refuse
   to compare across contracts (already enforced by `compare`).
7. **Load concentration** (Peter): max-share or Gini of work across workers, arms or experts over the period above its stated
   band. Input: the router's per-worker snapshot (`pgn-kv-score` types), sampled per period.
8. **Coordinator overhead** (Dilbert): the coordinator's share of time, tokens, joules and dollars above its stated band. Input:
   the same traces, with `pgn-mocker` replaying them to price the router against the best fixed assignment.
9. **Unearned promotion** (Peter): a promotion of an arm, worker or claim without held-out evidence at the new level. The claim
   case is already structural (`ClaimPromotion.lean`); arms and workers need the same rule.
10. **Capability creep** (Zawinski): growth of the capability manifest or of the tool-description context cost without a
    matching eval and budget line.

Inputs with no producer yet: the router trace (no exporter turns `pgn-kv-score` snapshots and router decisions into the NDJSON; the decision-side worker time, tokens, joules and dollars have no source), the promotions log (nothing writes one), the capability manifest (none exists), the `merge_exact` result in records (`fold_scale` prints it as a JSON boolean that `record::parse_metrics` drops), measured energy for the Jevons energy series and alarm 8 joules (no GPU host run), and the stated bands for alarms 7 and 8 (a policy nobody has chosen). The `pgn-mocker` replay against the best fixed assignment, and the "speedup at a worker count" form of alarm 1, are not built.

Open items before any of this is a result rather than a design (the monitor code exists; the data does not): run the energy window (now written into `RunRecord.energy`, see `docs/ENERGY.md`) on
a GPU host (none here), phase-level seconds in the fold metrics, push harness records into the existing OTLP path, a
matched-quality gradient arm, a replicated idle-box scaling measurement with at least 5 replicates per worker count, real (not
synthetic) records for the Jevons, Hofstadter and Parkinson reports, and one live run of each provider adapter.

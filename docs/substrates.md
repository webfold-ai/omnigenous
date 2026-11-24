# Substrates: pricing a training run anywhere, and predicting it

Status 2026-10-24. Phase 1 of the cost and compute platform in `docs/research/`. Everything here is pure, offline Rust in three
small crates; nothing in it spends money, posts to a ledger, emits a meter or calls a provider.

**Verified here** means a test in this repository passes. **Sourced** means a figure was read from a page on the date given.
**Assumed** means a named placeholder, and the estimate that uses it says `SYNTHETIC`. **Not verified** means exactly that.

## 1. What exists

| Crate | What it holds | Dependencies |
|---|---|---|
| `cost-estimate` | One `Estimate` type (time, memory, energy, feasibility, cost, cost lines, provenance), `Band`, integer minor-unit money (`Minor`, `Asset`, `CostBand`), a deterministic canonical encoding and digest, the `Estimator` trait with `Declared` and a test double, and the `UsageRecord`/`UsageEvent` output shape | std, hashtrinity |
| `compute-catalog` | Price rows keyed `(substrate, provider, sku)`, the five substrate cost models, the staleness and confidence gate, the ranker with exclusion reasons, the strict YAML provider entry, a provider enum with subprocessor status | cost-estimate, tcofold |
| `webtrainer-harness` | The CLI: `plan`, `run`, `report`, `calibrate`, `envelope`; spec; price book; frozen predictions; schema-2 records; the `ProviderRunner` boundary | cost-estimate, compute-catalog, tcofold, hashtrinity |

No serde, no clap, no async runtime. The three crates are standalone (each has its own empty `[workspace]`), as `webtrainer-harness`
always was, so none of them needs the Peregrine workspace's lock, solana or libtorch. `scripts/lean-check.sh` runs format, clippy and
tests across all three.

## 2. The five substrates

A substrate is how the hardware is paid for, not whose logo is on it. Another provider is a price-book entry (section 4), never code.
`D` is the productive time of one run in seconds, as a band (lo, p50, hi). The model evaluates the same formula at the three ends, so a
monotone formula gives an ordered band. Money is computed in floats inside the formula and rounded once per end, half to even, into
integer minor units of the row's asset. Rates are stored as integer minor units: per hour everywhere (a per-second quote is stored x3600
so it stays exact at any scale).

`bill(w) = max(min_billed, ceil(w / increment) * increment)`; an increment of 0 means continuous.

| Substrate | Models | Wall time `w` | Cost |
|---|---|---|---|
| `serverless` | Modal-like containers, billed per second, no idle machine | `cold_start + D + idle_tail` | `bill(w) / 3600 * per_h * q` |
| `rental` on-demand | RunPod, Verda, Lambda-like hourly rental | `startup + D + idle` | `bill(w) / 3600 * per_h * q` |
| `rental` spot | the same, at the spot price, with preemption | `startup + D + K*C + idle` | `bill(w) / 3600 * spot_per_h * q` |
| `vm` | DigitalOcean, BinaryLane-like droplets, GPU or CPU | `provision + D` | `max(min_charge, bill(w) / 3600 * per_h) + max(0, egress_GiB - free_GiB) * per_GiB` |
| `owned` | a Proxmox node you own | `D` (+ startup if given) | one of three bases below |
| `cpu` | a plain CPU, local or over ssh | `D` (+ startup if given) | `w / 3600 * q * per_h` (+ the node's TCO share, optional) |

`q` is the quantity the rate multiplies: GPUs for a per-GPU row, 1 for a per-instance row, vCPUs for a per-vCPU row. A row priced per
GPU asked for zero GPUs, or per vCPU asked for none, is unknown, not free.

**Spot.** With a preemption rate `l` per second and a cost per preemption `C = restart + lost_work` seconds, the expected number of
preemptions is `K = l*D / (1 - l*C)` (each preemption adds `C` seconds of billed work, and preemptions arrive at rate `l` on billed
time). If `l*C >= 1` the run does not finish in expectation and the estimate is infeasible, not a large number. The band runs from
`K = 0` (lo) through `K` (p50) to `K + 3*sqrt(K) + 1` (hi). The three numbers (`per_hour`, `restart_s`, `lost_work_s`) are
**assumed**: nothing in this repository measures a provider's interruption rate. Without an `arm.preemption` block the labelled default
is 0.1 per hour, 120 s, 300 s, and the estimate says so. A property test simulates the preemption process and checks that the simulated
mean lies inside the band and within 5% of p50; that validates the algebra, not the assumption.

**Owned hardware** has three bases, one per row:

* `tco`: **tcofold's closed form**, section 9. `per busy hour = (purchase - R_future + maintenance*H + C_energy) / (H * 8760 * u)` with
  `R_future = max(salvage_floor, purchase * (1-d)^H)`, `C_energy` from `tcofold::EnergyModel` at the node's idle and load watts times PUE,
  and `u` the fraction of all hours the node is busy (idle burn is carried by the busy hours, as in tcofold). A job pays its share of the
  node: GPUs over the node's GPUs, else vCPUs over the node's vCPUs, else the whole node (labelled SYNTHETIC). The reported energy is the
  modelled load, `load_w * PUE * hours * share`; a meter reading (`EnergyRecord`) replaces it and replaces the modelled energy term in the cost
  (idle burn between runs is then not attributed, and the estimate says so). Carbon is kWh times the grid factor.
* `chargeback`: cost-esg's rates imported as data: `cpu% * hours * cores * cpu_per_core_h + mem% * hours * gb * mem_per_gb_h`, with
  utilisation assumed 100% (labelled). The rates are cost-esg's amortised capex plus power, so no electricity is added. kWh and CO2e of a VM
  are cost-esg's to compute; they are not modelled here.
* `flat`: an all-in hourly figure per accelerator that the operator states (the older `local_usd_per_hour`). Electricity is not added.

An owned row with no basis is unknown. A `tco` row with no electricity tariff is unknown, not free.

**Properties tested by hand (deterministic generators, no proptest):** cost is monotone in duration and bands stay ordered, for all five
models; owned `flat` cost equals the rental cost when the rates are equal (to the minor unit); a tcofold node that recovers nothing and
burns nothing equals straight amortisation; the spot band contains the simulated preemption expectation; serverless minimums and
increments are applied; unknown inputs never produce a cost, for each model; canonical encoding is stable.

## 3. Assumptions, all of them

| Assumption | Where | Effect |
|---|---|---|
| Spot preemption rate, restart, lost work | `arm.preemption` or the labelled default | SYNTHETIC; spot cost |
| Modal cold start 30 s and idle tail 2 s | seed and fetched rows | SYNTHETIC; Modal's page says application load time and 60 s idle are billed, not how long |
| Verda startup 0 s, RunPod startup | rows | SYNTHETIC |
| Billing increment 1 s when the source does not state one | rental rows with no `increment_s` | SYNTHETIC; optimistic if the provider bills by the minute or hour |
| Provisioning 0 s for DigitalOcean droplets | fetched rows | SYNTHETIC |
| DigitalOcean egress priced at the overage rate with no free allowance | VM rows | the team's pooled allowance is not modelled, so egress is an upper figure |
| Egress not included when the arm gives no `egress_gb` | VM rows | said in the estimate's assumptions; the cost is a floor on that term |
| 100% CPU and memory utilisation for the cost-esg chargeback | owned `chargeback` | SYNTHETIC |
| Nominal node watts (idle, load) | owned `tco` | SYNTHETIC (tcofold's `EnergyModel` is tainted by design) |
| The whole node when no GPU or vCPU counts say otherwise | owned `tco` | SYNTHETIC |
| A declared duration has no spread | `Declared` estimator | `Fidelity::Uncalibrated`; the guard adds its 1.5x |
| A candidate's duration is the arm's unless it gives its own | `candidates:` | NOT rescaled for different hardware; said in the section |

## 4. The price book

A row is keyed `(substrate, provider, sku)` and carries:

* integer minor-unit rates in an explicit asset (`USD/6` for the provider quotes; `AUD/6` for the owned-hardware seed). `None` is unknown;
* `rate_id` (versioned: `modal/2026-10-24/H100`), `source` (a URL or a named document), `as_of` (`YYYY-MM-DD`), `confidence`
  (`high`, `medium`, `low`, `unverified`, the entitlement-derive meaning, `unverified` added for a figure with no source at all);
* `region` and `subprocessor` status (`self-operated`, `approved`, `not-yet-approved`, `unknown`).

**The gate** (`--allow-unverified`, `--max-price-age-days N`, default 60): a rate whose confidence is `low` or `unverified` is refused
unless `--allow-unverified` is given; a rate older than the limit is refused whatever the flag says; a rate dated in the future is refused.
The refusal names the rate id and the source. The older price-file sections (`local_usd_per_hour`, `cpu_usd_per_vcpu_hour`,
`gpu_usd_per_hour`) still work, but carry no date, so they are stamped with the day the file is read and treated as `medium`: the person who
supplies a rate vouches for it. Use `providers:` to say otherwise.

**Seed rows** (`compute-catalog/src/seed.rs`), only from data already in this repository or the owner's other workspaces:

| Rows | Source | Confidence |
|---|---|---|
| Modal, 8 GPUs, serverless | modal.com/pricing read 2026-10-10 via ptyktos-gpumode `docs/COSTS.md` | `medium` |
| Verda, 5 GPUs, rental on-demand and spot | verda.com/pricing read 2026-10-10 via the same note | `medium`, and **stale** (below) |
| `proxmox-tas`, owned, AUD/6 | cost-esg `regions/launceston_tas.rs` (`launceston_aurora`: 0.0160 AUD per core-hour, 0.0044 per GiB-hour, 0.2389 AUD/kWh from an Aurora Energy bill, 0.10 kg CO2e/kWh) and the unit-economics fixture `rates-ue-2026-05-06` (`proxmox_primary_vcpu`, `proxmox_primary_gib_ram`) | `low`: the fixture marks both rates low ("Assumption A4-A6"), so the guard refuses to spend on this row without `--allow-unverified` |

**Fetched rows** (`webtrainer-harness/prices/fetched-2026-10-24.yaml`; each row has its URL and the date, and Modal's figures were
re-read and are unchanged):

| Provider | Rows | Page | Confidence |
|---|---|---|---|
| Modal | 11 GPUs, per second | https://modal.com/pricing | `high`: agrees with the independent 2026-10-10 reading |
| Verda | 12 GPUs, on-demand and spot | https://verda.com/pricing | `medium`: one reading; billing granularity not stated |
| RunPod | 19 GPUs, Secure (`runpod`) and Community (`runpod-community`) | https://www.runpod.io/pricing | `medium`: the Secure/Community split came from structured data via the summarising fetch; no spot price is on the page |
| DigitalOcean | 11 GPU droplets (1x and 8x), 6 CPU droplets, per second, 60 s or $0.01 minimum, $0.01/GiB overage | https://docs.digitalocean.com/products/droplets/details/pricing/ , https://docs.digitalocean.com/products/billing/bandwidth/ , https://www.digitalocean.com/pricing/droplets | `medium` |

The pages reached this repository through a fetch tool that summarises them, not through a raw download. Treat every `medium` row as
"read once, verify before a large spend". **Drift found:** the built-in Verda rows are stale. The page on 2026-10-24 lists H100 SXM5 at
4.515 on-demand and 2.258 spot where the built-in rows say 3.93 and 1.96 (and A100 80GB at 2.128 and 1.064, built-in 1.89 and 0.9445).
`prices/fetched-2026-10-24.yaml` replaces them. The built-in rows were left unchanged so that old plans reproduce.

**Not priced because not fetched or not stated:** Lambda and BinaryLane prices; Modal CPU and memory (Modal bills a CPU core per second and
memory per GiB per second; the harness has no per-core serverless row); RunPod spot; any per-region price; GPU instance startup times.
`jobs/prices.example.yaml` shows how to add each, with placeholder figures marked `unverified` that the guard refuses.

**Residency.** The platform's residency rule is deny-by-default with an `au-*` region allow-list, and no GPU-cloud provider is registered
as a subprocessor. Modal, RunPod, Verda and Lambda are therefore `not-yet-approved` here, DigitalOcean and BinaryLane `unknown`, and only
your own hardware is `self-operated`. A ranking request can carry a `Residency` filter (`region_prefixes: ["au-"]`); with it, a row is
excluded unless its subprocessor may hold data and its region is stated and allowed. The filter is an input, not a decision: this crate does not
decide residency, and the ranker runs after the platform's placement and destination selection and can only narrow what they allowed. The CLI
does not set a residency filter today.

## 5. The Estimate

`cost_estimate::Estimate` has `step_s`, `total_s`, `tokens_per_s` (bands), `mfu`, `phases`, `mem` (by tier), `feasibility`
(`Feasible`, `Infeasible(reason)`, `Unknown`), `cost` (a `CostBand` in minor units of one asset), `lines` (what the central cost is made of,
each naming the `rate_id` that priced it), `energy` (kWh band, optional kgCO2e, basis `Measured` or `Modelled`) and `provenance`:
estimator, method, **fidelity**, inputs digest, calibration id, the `RateRef`s that priced it, the assumptions, and the SYNTHETIC list.

* Unknown is `None`. A cost that cannot be computed is `None` plus an assumption starting `COST UNKNOWN:` that says why; the ranker prints
  that reason and the guard refuses the arm.
* **`Fidelity`**, not `Confidence`: `Uncalibrated`, `Calibrated {n, mape, bias}`, `Measured`. `confidence` already means high/medium/low on a
  rate in the payments workspace, so the estimate's trust level has another name. `Uncalibrated` means the band is an assumption.
* **SYNTHETIC** follows tcofold's `tainted` convention: while the SYNTHETIC list is non-empty the estimate is tainted and `plan` prints
  the word. The list is part of the frozen bytes.
* **Canonical encoding.** Keys sorted bytewise, no whitespace, numbers as Rust prints them (shortest text that reads back to the same
  float), money and byte counts as digit strings, as on the payments wire. Decoding rejects unknown keys and other schema numbers.
  `decode(encode(e)) == e` and re-encoding the decoded value gives the same bytes (tested); a pinned golden fixes the bytes of an empty
  estimate, so any change that would alter every frozen digest fails a test.
* **The `Estimator` trait** is the hook for later phases: `fn estimate(&self, &Query) -> Result<Estimate, String>`. `Declared` is the
  hand-typed time (`est_seconds` or `total_steps x sec_per_step`); `FixedEstimator` is the test double. The performance model, the
  estimator and the energy meter implement the same trait. They are not built.

## 6. The guard

`check_budget_with` refuses to start a job when any of these holds:

1. an arm has no price (no row, unknown rate, asset different from the budget's, infeasible): `cannot price arm(s) [...]: <reason>`;
2. a rate fails the gate (section 4);
3. the **worst-case bound** of all arms and seeds exceeds the budget left after what the output directory already records.

The bound of one run is the estimate's own upper end when that end is earned (`Calibrated` or `Measured`); for an uncalibrated estimate,
which includes everything declared by hand, it is the larger of the upper end and the central cost times 1.5, rounded up. That is the old
safety factor, now the fallback instead of the rule. The bound is also what a caller hands to the funding check (section 10). It is advisory:
the platform's authority for spend is the crediting service per payer (ADR-0008); the harness guard is a pre-flight and a mid-run stop.

Mutation checks were run by hand on the guard and on the unknown handling: the table is in section 12.

## 7. Frozen predictions and schema-2 records

Before each arm starts, `run` computes the priced estimate, writes it to `ARM.seedN.DIGEST12.pred` (canonical JSON with its sha256), and only
then starts the process. The finished record (schema 2) embeds the same estimate and its digest inside the sealed body, so editing the
prediction after the fact changes the record's id and `report` refuses the file. Also in the body: the `operation_id`, the substrate, the
rate ids, the metered cost as integer minor units with its asset, and an optional `EnergyRecord`.

* A prediction's **ordering** is by timestamps the harness itself wrote (`frozen_at` before `started_at`); `report` prints "FROZEN AFTER THE RUN
  STARTED" if that is ever false and says whether a matching `.pred` file exists. That is tamper evidence after sealing, not proof of time. For
  proof, post the digest to an append-only log before running (the platform has the audit chain); not built.
* **Schema 1 still loads.** A v1 record's id is the hash of exactly the v1 body, so it verifies unchanged and re-encodes to the same bytes
  (tested against bytes the previous build wrote). Its dollar float is converted to minor units once, half to even, when read.
* **`operation_id`** is `sha256(job, arm, seed, harness commit)`. A retry of the same operation has the same id.
* Metered cost is the same substrate model priced at the measured in-container seconds (a spot arm at the spot rate with no extra expected
  preemptions, since the measured time already contains them). Startup and idle in the figure are the model's assumptions, not measurements.

## 8. Calibration

`webtrain-harness calibrate DIR [--min-n N]` groups records that carry a frozen prediction and a successful run into cells keyed
`(substrate, hardware)` and reports, per metric (time, cost, energy where both a prediction and a reading exist): `n`, MAPE, bias, and
coverage of the stated band.

The rule is **tcofold's**, not a second one (section 9): `error = predicted - actual` (positive means the prediction was too high); each cell is
a `tcofold::calibration::FamilyCalibration`; nothing is said below `MIN_SAMPLE` (8); a re-fit is suggested only when `|bias|` exceeds the
confidence half-width `1.96 * mae / sqrt(n)`. Below the minimum the output is `insufficient evidence (n=..)` and no number appears. `--min-n`
may be raised (the owner's first draft asked for 20 per cell; `--min-n 20` gives that) and may not be lowered below 8, which would be a
one-sale re-fit. Wall time is compared on the basis the prediction uses, so the startup and idle the record carries cancel and the error is the
run time's. **A caveat no number removes:** the seeds of one arm differ only in the seed, so they are not independent samples; the report prints
the number of distinct arms beside `n`, and a cell of one arm is a weak cell however large `n` is.

`report` prints, per run, the frozen prediction with its digest, whether it was frozen before the run, the SYNTHETIC inputs, and for time,
cost and energy the predicted band, the measurement, the signed error and whether the measurement fell inside the band.

## 9. Relationship to tcofold

tcofold (`Ptyktos/ai-gateway`, `tcofold/`, zero dependencies, closed form, values measured or named SYNTHETIC with a `tainted` flag, no ML)
already owns server TCO, energy, rent-versus-own and the calibration ledger. This work depends on it (git, the same pinned revision
`9c4c5cc13a72d11025198173f93279d21be8842f` that webfold uses) and does not re-implement it. If tcofold's API changes, the adapters in
`compute-catalog/src/substrate.rs` (`tco_hour`) and `webtrain-harness/src/calibrate.rs` are the only places that call it.

**Reused as is:** `tcofold::NodeConfig` and `tcofold::EnergyModel::compute` (the energy integral over the horizon); `tcofold::calibration::{MIN_SAMPLE,
FamilyCalibration, Refit, refit_decision}` (the sample floor and the confidence-band rule, including its `sigma = mae` estimator); the sign convention
`E = predicted - actual`; the `tainted`/SYNTHETIC labelling convention (as the `synthetic` list on an estimate).

**Not re-implemented, deliberately:** rent-versus-own over a horizon (`rent.rs`), the real-bill power derivation (`bills.rs`: the tariff and the
implied watts are inputs here; derive them with `PowerBill`), fleet fit, resale and part-out.

**Added in this work, in the same style (closed form, named parameters, SYNTHETIC labelled):** the serverless, hourly-rental (with spot), VM and
CPU cost models, with a provider enum of our own (`compute_catalog::Provider`, `label()`) instead of editing `rent::Provider`, which is about renting the
platform's own services; and the `Estimate`/`Band` types for time, cost and energy. tcofold's `Outcome` has price, resale and power fields only; the
comparable ledger over time, cost and energy lives in `calibrate.rs` and feeds tcofold's own `FamilyCalibration` and `refit_decision`.

**What would have to change in tcofold to remove the remaining duplicate lines** (requests, not edits made):

1. `R_future = purchase * (1-d)^H` is inline in `tco::resale_estimate` and `TcoModel::run`, both tied to a server listing. A public
   `tco::depreciated_value(purchase, d, years, floor)` would let `tco_hour` call it. Today the equation is evaluated locally with the same `NodeConfig` fields.
2. `refit_decision` reads `mae_price` and `bias_price` and hardcodes `MIN_SAMPLE`; a metric-neutral name (or a `min_sample` argument) would let a time, cost or energy
   ledger use it without borrowing price-named fields.
3. `NodeConfig` has no PUE. The adapter multiplies idle and load watts by the row's PUE before calling it.
4. `EnergyModel::compute` sums over `horizon_years`; a per-run entry point would remove the busy-hour division.
5. Field names say AUD. The adapter passes units of the row's asset through unchanged; there is no FX, and the CLI refuses to mix assets.

## 10. Money stack integration

The platform's money is not here. The ledger of record is Formance CE through the `payments` workspace (`payments-amount::Cents`, `payments-ledger`,
`payments-governance`, `entitlement-derive`); usage metering is OpenMeter; the PSP is hyperswitch. This work defines the pure values those would
consume and writes none of the code that moves money.

| This work | Platform | Mapping |
|---|---|---|
| `cost_estimate::Minor` | `payments_amount::Cents` | one-to-one: `Cents::new(minor.minor())`. Signed `i128` minor units; integer text only (`parse_minor_units` refuses a decimal point, an exponent, whitespace); `round_half_even_div` is `Cents`'s. There is no float constructor except `Minor::from_f64_half_even`, which prices an estimate and is named for what it does. |
| `cost_estimate::Asset` | `payments_amount::Asset::new(code, scale)` | `USD/6` and `AUD/6` are assets; `USD/2` and `USD/6` differ, as there. No chain and no mint. |
| `PriceRow` rate fields | `entitlement-derive` rate-table row | `rate_id` (versioned), `source`, `confidence` (`high`/`medium`/`low`, plus `unverified`), integer minor units. `as_of` and `region` are added. `Low` may not price a spend, as `Confidence::may_price_a_customer`. |
| `UsageEvent` | an OpenMeter CloudEvent | `subject` = tenant or payer id; `meter` = `compute.gpu_seconds`, `compute.cpu_seconds`, `energy.kwh_milli`, `carbon.g_co2e` or `network.egress_bytes`; `quantity` an integer (half to even); `billable_key` below. |
| `UsageRecord.worst_case_cost` | the input of the payer's funding check (ADR-0008, payments-governance) | the guard's bound for the run, in minor units with its asset. `None` when the cost is unknown: an unknown cost is never offered as zero. The harness does not make the check. |

**Billable key (ADR-0004).** `sha256("ptyk-webtrain-usage:v1" 0x00 operation_id 0x00 arm 0x00 meter)`. The operation id is
`sha256(job, arm, seed, harness commit)`: stable across retries of the same operation, and containing no timestamp. A record's `id`, which
changes with every attempt, is deliberately not used. Tested: two attempts with different timings and record ids give the same key; another seed,
arm, meter or operation gives another.

**Rules honoured.** Meters are physical units only: no currency amount is ever a meter (RFC 0012; the platform has a test that forbids it), and
the usage test here checks every meter name. A reading that is unknown produces no event, never a zero. `gpu` is the RFC 0004 quota key; the GPU
count a run asked for is the `compute.gpu_seconds` multiplier and is not defined as a quota here. Energy is modelled or measured and tagged as such:
a caller that already posts `energy_kwh` from cost-esg for a VM must not also post this run's modelled kWh under the same meter code (the platform's
note is to use a distinct code or suppress one); this crate emits nothing, so that choice is the caller's.

**What is deliberately not here:** any Formance, Numscript, OpenMeter or hyperswitch client; any balance, wallet or lease code; any posting. Spend
authority is the crediting service's. The platform's own FX rule (conversion carries a rate and a time) is why the estimate refuses to add or compare
two assets: a USD job cannot use the AUD owned-hardware row, and says so.

## 11. Where this sits in the platform

* **Placement first.** The ranker is a cost-ordering step that runs after placement (`hosting-core` placement, which is "no scheduler" and whose
  refusals are never overridden) and destination selection have filtered. `allowed_substrates`, `allowed_providers` and `Residency` are how their output
  is passed in; the ranker cannot add a destination they refused.
* **RFC 0030** (universal compute fabric) names three substrates (Proxmox VE, BinaryLane, DigitalOcean) and the friend sites, and scales Kubernetes
  worker nodes by capacity. A training job's placement is cost-driven and job-level. The owned, VM and (BinaryLane, DigitalOcean) rows here are that RFC's
  substrates seen as a cost facet; serverless GPU (Modal) is not in its table, does not fit "create and destroy nodes through a profile", and would be
  an amendment (a new row), not a silent extension. Machine-class vocabulary should converge on `DeploymentProfile` (plus an accelerator and an
  `interruptible` flag); this crate uses its own small row shape until that type is on the main branch. Provider names follow `ProviderKind`'s kebab labels
  where one exists (`proxmox-ve`, `binarylane`, `digitalocean`); the GPU clouds have none and would be `Other(String)`.
* **No fetchers.** Outbound HTTP in the platform goes through `safe-fetch` from a hosting-runtime job, with each source in the subprocessor register
  first. This crate is pure. The fetched price file is a person-run read, dated and sourced; a scheduled refresh is a later hosting-runtime job.
* **Spend authority** is the crediting service. The harness guard is advisory and, when the platform wires it, becomes a client that requests a lease
  for `worst_case_cost`.

## 12. Verified

Test counts at the time of writing: `cost-estimate` 32, `compute-catalog` 38, `webtrain-harness` 73 unit + 4 CLI + 3 job-file; `cargo fmt --check` and
`cargo clippy --all-targets -- -D warnings` are clean for all three.

Mutation checks, run by hand (each mutation applied to the source, the crate's tests run, the mutation reverted). "Killed" means a test failed.

| Area | Mutation | A test that covers it (not necessarily the first to fail) |
|---|---|---|
| Guard | bound taken from the central cost instead of the worst-case bound | `mutation_guard_uses_the_bound_not_the_central_value`, others |
| Guard | a job exactly one minor unit over budget is allowed | same test, edge pinned to one micro-dollar |
| Guard | the confidence and staleness gate skipped | `the_guard_refuses_weak_rates...`, `...stale_rates...`, two CLI tests |
| Guard | money already spent ignored | `mutation_guard_uses_the_bound...` (the spent edge) |
| Guard | the 1.5x fallback dropped for an uncalibrated estimate | `worst_case_bound_rules`, ranker golden bounds |
| Gate | `low` and `unverified` accepted | gate tests, guard tests, CLI test |
| Gate | a rate never ages | gate and CLI staleness tests |
| Unknown | serverless rate `None` priced as zero | `property_unknown_inputs_never_produce_a_cost`, others |
| Unknown | rental price `None` priced as zero | same |
| Unknown | a missing duration priced as zero | `unknown_rates_and_missing_durations_never_become_zero` |
| Unknown | an owned row with no basis priced as free | `owned_flat_and_chargeback_bases`, property test |
| Unknown | the ranker ranks an unknown cost at zero | `unknown_cost_is_excluded_never_ranked_first_at_zero` |
| Unknown | the loader reads an omitted rate as zero | `omitted_or_null_rates_are_unknown_never_zero` |
| Unknown | a job total computed over only its priced arms | `mutation_unpriced_arms_never_count_as_free` |
| Record | a prediction whose stored digest does not match is accepted | `the_frozen_prediction_is_inside_the_sealed_body` |
| Calibration | numbers printed below the minimum sample | `below_the_minimum_no_accuracy_claim_is_printed` |
| Spot | the upper end ignores the pessimistic preemption count | `spot_prices_expected_preemptions...`, the simulation property |
| Serverless | the minimum billed time not applied | `serverless_applies_cold_start_idle_increment_and_minimum`, `bill_helper...` |

All 18 were killed by a real test failure (a mutation that failed to compile did not count; none did). The script that applied them was a throwaway and is not committed; each row names the edit so it can be repeated by hand.

**Not verified:** the `ssh` runner against a real host; any real arm; every cost figure against an invoice (they are estimates until a paid run is
metered and reconciled); Modal, RunPod, DigitalOcean and Proxmox clients (none exist); the claim that preemption follows the assumed process; tcofold's
`EnergyModel` against a meter.

## 13. Provider clients: what each would call

None is written: there are no credentials in this repository, and the platform's outbound HTTP rule applies. These are the facts a client needs,
from the providers' public documentation, fetched on 2026-10-24 through a summarising tool. "Not read" marks a path inferred from a page URL or a
page that was not fetched.

| Provider | Authentication | Calls | Status |
|---|---|---|---|
| **Modal** | a Modal token (not verified from a page) | No documented public REST API was found. Modal has Python, JavaScript/TypeScript and Go SDKs; the JS/TS and Go SDKs can call deployed Functions, run Sandboxes and manage Volumes, Secrets and Queues, and "defining Modal Functions will likely remain exclusive to Python" (https://modal.com/docs/guide/sdk-javascript-go , https://modal.com/docs/guide , https://modal.com/docs/reference). No Rust SDK is mentioned. | A client is a non-Rust shim (Go or JS) behind the `ProviderRunner` trait, or a deployed Function called from it. This is why `provider: modal` is accepted and refused. Whether the SDKs wrap a documented REST API: **not verified**. |
| **RunPod** | HTTP bearer `ApiKey` (https://docs.runpod.io/api-reference/pods/POST/pods ; the exact header is the standard `Authorization: Bearer`, not shown on the page) | Base `https://rest.runpod.io/v1`. `POST /pods` creates a pod: `gpuTypeIds`, `gpuCount`, `cloudType` (`SECURE` default or `COMMUNITY`), `interruptible` (spot), `computeType` (`GPU`/`CPU`), `imageName`, `containerDiskInGb`, `volumeInGb`, `ports`, `dataCenterIds`, `env`, `networkVolumeId`, `templateId`. `GET /pods/{podId}` returns `desiredStatus` (`RUNNING`, `EXITED`, `TERMINATED`) and `costPerHr` in RunPod credits. Stop, start, delete and list exist as pages in the docs index (https://docs.runpod.io/llms.txt: "Stop a Pod", "Start or resume a Pod", "Delete a Pod", "List Pods"); the paths `POST /pods/{podId}/stop`, `POST /pods/{podId}/start`, `DELETE /pods/{podId}`, `GET /pods` are read off those page URLs and were **not read** on the pages. GPU type names in the enum contain double spaces; check them against the account. | `launch` = create, `poll` = get, `stop` = stop then delete, `collect` = the pod's logs or an output channel (not read). |
| **DigitalOcean** | OAuth bearer token (`Authorization: Bearer $DIGITALOCEAN_TOKEN`), scope `droplet:create` to create | Base `https://api.digitalocean.com`. `POST /v2/droplets` (create), `GET /v2/droplets/{droplet_id}` (retrieve), `DELETE /v2/droplets/{droplet_id}` (delete) (https://docs.digitalocean.com/reference/api/reference/droplets/). Power-off is a droplet action; that page was **not read**. Listing sizes and billing balance or invoices: **not read**. Billing is per second with a 60 s or $0.01 minimum (the page, effective 2026-01-01). | `launch` = create then ssh, `poll` = retrieve, `stop` = delete (billing runs until destroy), `collect` over ssh as `ssh` does today. Already usable today through `provider: ssh` once a droplet exists. |
| **Proxmox VE** | API token header `Authorization: PVEAPIToken=USER@REALM!TOKENID=UUID`; a token needs no CSRF value; ticket authentication needs a `CSRFPreventionToken` on writes (https://pve.proxmox.com/wiki/Proxmox_VE_API) | Base `https://host:8006/api2/json/`. The `/nodes/{node}/qemu` create, start, stop and status paths: **not read** (the API viewer page returned only its title). The platform already has `proxmox-client` in hosting-runtime for this. | Owned hardware: use the platform's client, not a new one. |
| **Verda, Lambda** | not fetched | not fetched | **Unverified.** |

Every client needs: a vault reference for the credential (never an environment variable in a job file), an entry in the subprocessor register before it
touches data, the transport behind `safe-fetch`, and a preemption story (the `Preempted` status and the relaunch decision are the caller's; `drive`
reports a preemption and never retries).

## 14. Phase 2

1. The performance model and estimator behind the `Estimator` trait (`llm-perf-model`, `webtrainer-estimator`), so the declared time becomes a
   calibrated band and `Fidelity::Calibrated` becomes reachable. Until then every estimate is `Uncalibrated` and the guard uses its 1.5x.
2. `energy-meter` producing `EnergyRecord`, so the owned-hardware estimate and the report can compare measured with modelled energy.
3. A first set of real paid runs, and the `calibrate` output over them; `docs/SCALING.md` says the first metered run decides.
4. The hosting-runtime fetcher job (through `safe-fetch`, with subprocessor-register entries) that produces the signed price file, and the residency
   filter wired to the platform's `RegionAllowList`.
5. The compute-job runner kind and the lease request to the crediting service; a live client for whichever provider the owner funds first.
6. An RFC 0030 follow-on for cost-aware job placement and the serverless-GPU row, rather than a webtrainer-local design.

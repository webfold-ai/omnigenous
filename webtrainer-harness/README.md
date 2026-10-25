# webtrain-harness

Prices a training run before it starts, on any substrate; freezes that prediction; meters the run; and compares a fold arm with a
gradient arm at matched quality. A few small Rust crates, no Python, no serde, no clap, no async runtime.

It exists to measure one claim: fold training costs far less than gradient training for the same quality. The repo's own records have
wall-clock ratios and no dollar figures, so this harness records dollars, and now also records how wrong its prediction was.

The design, every formula with units, every assumption, the sources of every price and what is verified are in
[`../docs/substrates.md`](../docs/substrates.md). This file is the manual.

## Use

    webtrain-harness plan      JOB.yaml [--prices FILE]... [--out DIR] [--allow-unverified] [--max-price-age-days N] [--explain]
    webtrain-harness run       JOB.yaml --out DIR [--prices FILE]... [--arm NAME]... [--yes] [--allow-unverified] [--max-price-age-days N]
    webtrain-harness report    JOB.yaml --out DIR
    webtrain-harness calibrate DIR [--min-n N]
    webtrain-harness envelope  JOB.yaml --tenant T --deployment-ref R --destination NAME --endpoint URL --credentials-ref REF

* `plan` prints, per arm, the estimate with its band, the worst-case bound, its fidelity and whether it is SYNTHETIC; then a comparison for the
  same job on every substrate in the price book (serverless, rental on-demand and spot, VM, owned, CPU) and on each of the arm's `candidates`,
  ranked by expected cost with bounds. `--explain` lists every excluded row and why. Then it says whether the job is startable.
* `run` refuses to start when the worst case could exceed the budget left, when any arm is unpriced, or when a rate is weak or stale. An arm on a
  paid cloud needs `--yes`. For each run it writes the prediction to a `.pred` file first, then runs, then writes the record. It stops mid-run if the
  recorded spend reaches the budget.
* `report` prints dollars, seconds and quality per arm (a ratio only at matched quality), then each run's frozen prediction against what was
  measured, with the signed error, for time, cost and energy where both exist.
* `calibrate` summarises prediction error per (substrate, hardware) cell with tcofold's rule. Below the minimum it prints
  `insufficient evidence (n=..)` and no number.
* `envelope` renders the job as a signed saga envelope (set `PTYK_SAGA_KEY` to sign).

`jobs/smoke.yaml` runs end to end with no GPU, credits or network. `jobs/substrates.yaml` is the multi-substrate comparison:

    webtrain-harness plan jobs/substrates.yaml --prices prices/fetched-2026-10-24.yaml --prices jobs/prices.example.yaml --allow-unverified --explain

The three `jobs/*_vs_gradient.yaml` and `jobs/forecast.yaml` files are the measurements planned in the ecosystem plan (section 4j).

## Job file

YAML, parsed by hashtrinity's YAML surface, strict: unknown and duplicate keys are rejected. See the module doc in `src/spec.rs`. An arm is an
argv (never a shell string) plus where it runs and what it costs:

| key | meaning |
|---|---|
| `kind` | `fold`, `gradient` or `reference` (a baseline that is neither, such as a naive forecast) |
| `provider` | `local`, or `ssh` with a `host`. `modal` is accepted and refused (below). This is how the arm is launched, not who bills it |
| `cloud` | who bills it: the price-book provider (`local`, `modal`, `verda`, `runpod`, `digitalocean`, anything in your price file) |
| `substrate` | which cost model prices it: `serverless`, `rental`, `vm`, `owned`, `cpu`. Optional: taken from the price book |
| `hardware` | `profile` is `cpu`, `vulkan`, `cuda` or `rocm`; `gpu`, `count`, `vcpus`, `mem_gb`, `spot` |
| `est_seconds` or `training` | `est_seconds`, webtrainer-style `total_steps` and `sec_per_step`, or `training: {tokens, perf: {...}}` (below), so the run can be priced first |
| `egress_gb` | data leaving the provider per run; without it, egress is left out and the estimate says so |
| `preemption` | the spot assumption: `per_hour`, `restart_s`, `lost_work_s`. Without it a labelled default is used |
| `candidates` | other places the same job could run: `name`, `substrate`, `cloud`, `hardware`, `est_seconds` or `training`. Priced in `plan`, never run |
| `command` | argv. `{seed}` is replaced by the seed. `${VAR}` is expanded from the harness machine's environment |

The budget is `budget_usd: 15` or `budget: {amount: 15, asset: AUD/6}`, read as exact decimal text into integer minor units. An arm priced in
another asset than the budget is unpriced (no FX).

### `training.perf`: a duration from the performance models

    training:
      tokens: 1.6e9
      perf: {model: models/m.json, system: h100_sxm, strategy: auto, global_batch: 32, dtype: bfloat16,
             dte: {arch: llemma-7b, pp: 1, mp: 1, dp: 8, micro_batch: 1, micro_batches: 4, gpu: h100-sxm, fabric: nvlink-ib}}

Instead of typing `sec_per_step`, give the tokens and a model. At `plan` time (never in `run`'s hot path) `llm-perf-model` (the Calculon port)
searches the best strategy for `hardware.count` GPUs at `global_batch` (`strategy: explicit` + `strategy_file` uses one execution file instead),
`total_steps = ceil(tokens / (global_batch * seq))` and `sec_per_step = step_s.p50`. With a `dte` sub-block `webtrainer-estimator` (the ICICLE
port) prices the same step and the two are reconciled by that crate's rule: `max/min > 1.5` on `step_s.p50` warns and the larger `hi` survives.
The reconciled band reaches the cost band, and the guard bounds the arm by its `usd.hi` (an uncalibrated analytic band is `lo = p50`, `hi = 2 x p50`, a
stated assumption of `llm-perf-model`; `SAFETY_FACTOR` x p50 is still the floor for an uncalibrated bound and the whole bound for a typed duration).
Optional `calibration: file.json` attaches a fitted `llm-perf-model` calibration, which makes the estimate Calibrated. Paths are relative to the
job file; `system: NAME` reads `systems/NAME.json` beside it. `total_steps`/`sec_per_step` cannot be typed beside `perf`. A perf block that cannot answer
(missing file, no feasible strategy, estimators pricing different steps) leaves the arm unpriced and the guard refuses it with the reason.
`examples/perf/` is a runnable plan: `webtrain-harness plan examples/perf/job.yaml --prices examples/perf/prices.yaml --max-price-age-days 400`.
The system file's name is not checked against the arm's `gpu`, and the example model is a shape, not a checkpoint.

`plan` and `report` print the confidence of every estimate: Uncalibrated, Calibrated (n, held-out MAPE and bias) or Measured, and `report` prints the
residual (metered minus estimate, and relative to the estimate) beside the signed error.

### Energy

An arm, or `energy-bracket` wrapped around it, may print `PTYK_ENERGY {json}` after `PTYK_METRICS`. `run` parses the last such line into the record's
`energy` (`cost_estimate::EnergyRecord`), exactly as printed: method and coverage are never upgraded. Unknown method names, an empty coverage on a
measured method, negative joules and non-JSON are refused (the run is still recorded, without energy); `model` and `none` are kept but never count
as measured, so no price, usage event or calibration treats them as a reading. A shared-device attribution is printed as a caveat. The measured
energy goes into the metered estimate (the substrate model) and `report`; the PUE is derived from the model, 1.0 where none applies.

An arm prints exactly one final line, `PTYK_METRICS {"bits_per_byte": 2.2, ...}`. The metric named in the job's `quality` block must be a key
in it. The harness times the process itself.

## Substrates and prices

Five cost models (docs/substrates.md, section 2): serverless per-second, hourly rental on-demand and spot, VM or droplet, owned hardware (a thin
adapter over tcofold), and plain CPU. A provider the code has never heard of is an entry in a price file:

    providers:
      - name: matildha
        substrate: rental
        sku: H100
        gpu: H100
        rate_id: matildha/2026-10-24/H100
        source: https://example.test/pricing
        as_of: 2026-10-24
        confidence: medium          # high | medium | low | unverified; required, no default
        per_hour: 2.50

Rows are keyed (substrate, provider, sku) and hold integer minor units, `rate_id`, `source`, `as_of` and `confidence`. A rate left out is unknown
and stays unknown. The guard refuses `low` and `unverified` rates unless `--allow-unverified`, and any rate older than `--max-price-age-days`
(default 60). The older sections `local_usd_per_hour`, `cpu_usd_per_vcpu_hour` and `gpu_usd_per_hour: {cloud/gpu: usd}` (and `cloud/gpu:spot`)
still work and count as `medium`.

Built in: Modal and Verda from the repo's own notes (read 2026-10-10; the Verda rows are now stale), and one owned-hardware row imported from
cost-esg that is `low` confidence. `prices/fetched-2026-10-24.yaml` holds Modal, Verda, RunPod and DigitalOcean prices read from their pages on that
date, each with its URL. `jobs/prices.example.yaml` holds placeholders marked `unverified`.

## Providers

`ssh` covers every cloud that gives you a shell: RunPod pods (including the AMD ones), DigitalOcean droplets, Verda instances, a Slurm login node.
`local` runs on this machine. Both work as before.

The execution boundary is the `ProviderRunner` trait in `src/provider.rs` (launch, poll, stop, collect), with `ProcessRunner` for local and ssh,
a deterministic in-memory `FakeProvider` for tests (scripted timeline, preemption, timeout), and `drive`, the poll loop. **No live client for Modal,
RunPod or DigitalOcean exists**: there are no credentials here and the platform's outbound HTTP goes through `safe-fetch`. What each would call is
in docs/substrates.md, section 13. **Modal has no runner:** `provider: modal` is accepted and refused with the reason (Modal documents Python,
JavaScript and Go SDKs and no public REST API was found).

## Records

One file per run in the output directory: `ARM.seedN.ID.json` and a `.log`, plus the `ARM.seedN.DIGEST.pred` written before the run. A schema-2
record holds the git commit of the harness, hardware, command, seconds, the metered cost as integer minor units with its asset, the rate ids and
substrate, the operation id, the metrics, the frozen prediction (the estimate's canonical form and its sha256), an optional energy reading, and a
content id. The id is the sha256 of the canonical JSON of the body, and loading refuses a record whose id no longer matches its content. Schema-1
records written by the previous build still load and verify.

Metered cost is the same substrate model priced at the measured seconds. The provider's usage page is the authoritative bill: after the first paid
run, compare the two and set `startup_s` on the arm.

`src/usage.rs` builds, from a record, the usage-event shape (`compute.gpu_seconds`, `compute.cpu_seconds`, `energy.kwh_milli`, `carbon.g_co2e`,
`network.egress_bytes`, integer quantities, a billable key that survives a retry, and the worst-case cost in minor units). It sends nothing. The
mapping to OpenMeter and to the payer's spend check is in docs/substrates.md, section 10.

## Saga

`envelope` maps the job onto the saga wire contract (Tasmanian-Cloud/saga, `crates/saga-envelope`): the job is the recipe's rendered template,
`plan` is estimate and budget guard, `apply` is run, `verify` is compare. The signature (HMAC-SHA256 over the domain separator and the canonical
JSON) is checked in a test against an envelope produced by an independent TypeScript implementation, the vector saga keeps for itself. **A saga
worker will reject these envelopes today**: `ProviderKind` has no compute-job variant, and `PROVIDER_KIND` here is a placeholder. The template now
also carries each arm's `substrate` and the budget as minor units with its asset.

## Building

Three standalone crates side by side, each with its own empty `[workspace]`: `../cost-estimate`, `../compute-catalog` and this one. Dependencies:
hashtrinity (`Table`, the YAML and JSON surfaces, sha256, hmac) and `tcofold` (the platform's closed-form TCO crate, git, the same pinned revision
webfold uses). hashtrinity's manifest pulls `apeiron` from `github.com/Ptyktos/apeiron`, which is now served from the `apeiron` branch of
`Ptyktos/hashtrinity`. Resolve it the way memoryfold's `flake.nix` does (pin the commit as a flake input and patch the source), or, outside nix,
point the `apeiron` dependency in a local copy of hashtrinity's manifest at a checkout of that branch. In the build used for this work both git
dependencies resolved directly over the network, with no stub. `../scripts/lean-check.sh` runs format, clippy and tests for all three;
`rustfmt.toml` here (and in the siblings) sets `max_width = 140, use_small_heuristics = "Max"`.

## Licences

This crate is `MIT OR Apache-2.0`. It path-depends on `llm-perf-model`, which is **Apache-2.0 only** (a modified Rust port of calculon-ai/calculon,
with its NOTICE), and `webtrainer-estimator` (`MIT OR Apache-2.0`, ported logic MIT, with its NOTICE). Depending on an Apache-2.0-only crate is
compatible with this crate's dual licence, but a built `webtrain-harness` contains Apache-2.0-only code: ship it under Apache-2.0 terms with both
NOTICE files. `energy-meter` (Apache-2.0 only, a port of zeusd) is a dev-dependency only, used by tests as the real producer of `PTYK_ENERGY`;
nothing from it is linked into the library or the binary.

## Status

* Verified here (tests pass): 32 tests in cost-estimate, 38 in compute-catalog, and 80 in this crate (73 unit, 4 CLI, 3 job-file), covering spec
  strictness, the five substrate models and their properties, the price book and its gate, the budget guard (with hand-run mutation checks), the
  ranker, the canonical encoding, record sealing and tamper detection, schema-1 compatibility, the frozen prediction, the calibration rule, the usage
  shape, the provider boundary with its fake, the saga signature vector, and the CLI end to end on `jobs/smoke.yaml`, a gated price file and a stale one.
* Not verified: the `ssh` runner against a real host, any real fold or gradient arm, Modal, and every cost figure (they are estimates until a paid
  run is metered and reconciled with an invoice). Every estimate is `uncalibrated` until there are metered runs to calibrate against.
* Added with `training.perf` and `PTYK_ENERGY` (tests in `tests/perf.rs`, `tests/energy.rs`, a golden `plan` in `tests/fixtures/perf-plan.golden`):
  every estimate beyond a typed duration is `Uncalibrated` here, because no metered run on paid hardware exists to calibrate against. The golden
  holds floats printed to six places and was blessed on one machine; a different CPU or libm could change the last digit.
* Not done: a harness subcommand that fits the performance models' calibrations from records (the crates have the fitting, the CLI does not yet),
  wrapping an arm in `energy-bracket` from the spec, a power-cap sweep, live provider clients, the
  fetcher job, nix integration (a flake check and a devShell entry), and the modelfold arm binaries that print `PTYK_METRICS`.

## hashtrinity findings made while building this

* The JSON surface writes control characters other than `\n \r \t \b \f` raw, which is invalid JSON and differs from the serde_json form the saga
  contract signs. The harness writes its own canonical JSON for that reason (`cost_estimate::wire`); the fix belongs in hashtrinity's
  `push_escaped_json`.
* `Table::insert_with` calls `f(new, old)`. A closure written `|old, new|` silently keeps the old value.
* The YAML surface does not read a flow mapping as a list item (`- {a: 1}`); write list items in block form.

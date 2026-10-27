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
    webtrain-harness export-mlflow --out DIR --tracking-uri URL [--experiment NAME] [--token-env VAR]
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
* `export-mlflow` sends the records to an MLflow tracking server (section "MLflow").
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
| `provider` | `local` (default), `ssh`, `slurm` or `k8s` (each with a `host`), `primeintellect` (its own block, no `host`), or `modal`, which is accepted and refused (below). This is how the arm is launched, not who bills it |
| `cloud` | who bills it: the price-book provider (`local`, `modal`, `verda`, `runpod`, `digitalocean`, anything in your price file) |
| `substrate` | which cost model prices it: `serverless`, `rental`, `vm`, `owned`, `cpu`. Optional: taken from the price book |
| `hardware` | `profile` is `cpu`, `vulkan`, `cuda` or `rocm`; `gpu`, `count`, `vcpus`, `mem_gb`, `spot` |
| `est_seconds` or `training` | `est_seconds`, or webtrainer-style `total_steps` and `sec_per_step`, so the run can be priced first |
| `egress_gb` | data leaving the provider per run; without it, egress is left out and the estimate says so |
| `preemption` | the spot assumption: `per_hour`, `restart_s`, `lost_work_s`. Without it a labelled default is used |
| `candidates` | other places the same job could run: `name`, `substrate`, `cloud`, `hardware`, `est_seconds` or `training`. Priced in `plan`, never run |
| `command` | argv. `{seed}` is replaced by the seed. `${VAR}` is expanded from the harness machine's environment |

The budget is `budget_usd: 15` or `budget: {amount: 15, asset: AUD/6}`, read as exact decimal text into integer minor units. An arm priced in
another asset than the budget is unpriced (no FX).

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

Six values of `provider`: `local` runs on this machine. `ssh` covers every cloud that gives you a shell: RunPod pods (including the AMD ones), DigitalOcean droplets, Verda instances, a Slurm login node. `slurm` submits to that login node with sbatch; `k8s` applies a Job with kubectl on a host that has it
(DOKS, a bare cluster, a KAI-Scheduler cluster); `primeintellect` creates a pod over the Prime Intellect REST API, runs the arm on it over ssh and always terminates it (docs/PROVIDERS.md has the spec, flow and what is verified). `modal` has no runner (below).
**Status: none of the five runners has run against a live account or cluster.** `ssh` and `local` run real processes in tests (an in-process russh server, local argv); `slurm`, `k8s` and `primeintellect` are tested against scripted fakes only, and only an unauthenticated probe of the Prime Intellect HTTPS API was made live.

**How ssh runs.** The `ssh` provider does not spawn the `ssh` binary. `src/transport.rs` defines the `Transport` trait (`exec(target, command, env, timeout)`)
and `RusshTransport`, an in-process client on [russh](https://crates.io/crates/russh) (pure Rust, driven by a current-thread tokio runtime). Each run is one
connection and one command; stdout and stderr are captured separately; a timeout stops the remote command and reports exit code 124; a connect, host key or
authentication failure reports 255. `PTYK_SEED` is exported remotely before the command, whose arguments are quoted for the remote shell. The arm keys:

```yaml
provider: ssh
host: root@203.0.113.7          # [user@]host; or give `user:` separately (not both)
port: 22                        # default 22
auth: agent                     # default: every identity of $SSH_AUTH_SOCK; or {key_file: ~/.ssh/id_ed25519, passphrase_env: KEY_PASS}
                                # or {password_env: SSH_PASSWORD}: secrets are read from the named environment variable, never from the spec
host_key_sha256: "SHA256:..."   # the server's key fingerprint, see below
warpgate_target: gpu-box        # optional, see below
```

**Host keys are pinned, never trusted blindly.** Set `host_key_sha256` to the fingerprint `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` prints on the
server (or `ssh-keyscan -t ed25519 HOST | ssh-keygen -lf -`, checked against what the provider's console shows). A server presenting any other key is refused
before authentication, and the error names both fingerprints. With no pin the run is refused, and the error prints the fingerprint the server presented so you
can pin it. The only way around it is an explicit `insecure_accept_any_host_key: true`, which cannot be combined with a pin; the run's stderr (and so its
log) then begins with `WARNING: ssh host key NOT verified` and the fingerprint that was presented. Pricing a job (`plan`) needs neither.

**Through a Warpgate bastion.** [Warpgate](https://github.com/warp-tech/warpgate) is an SSH bastion that picks the target from the username, `user:target`
(`ssh user:target@bastion -p PORT`). Point `host`/`port` at the bastion, set `warpgate_target` to the target's name in Warpgate, and the username sent is
`user:target`; no other client code is involved. `user` is then your Warpgate user, `auth` is how you log in to Warpgate (key or password), and
`host_key_sha256` is the bastion's own host key. Warpgate's targets behind it are checked by Warpgate, not by this harness. Tested here against an in-process
russh server that records the username it receives; not against a live Warpgate.

The execution boundary is the `ProviderRunner` trait in `src/provider.rs` (launch, poll, stop, collect), with `ProcessRunner` for local and ssh (`slurm`, `k8s` and `primeintellect` are run functions in `src/providers/`, outside the trait),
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

### Schema 3 (the second-generation record)

New runs are written as schema 3 (full field list, the v1/v2 loading rules and the wire form in `docs/RECORD-V2.md`). On top of schema 2 a record
can carry: `items`, the sha256 and row count of a per-item table kept in `ARM.seedN.ID12.items.jsonl` beside it (per-item rows live in their own
file, keyed by the record id in the file name, and loading refuses a record whose table is missing, edited or the wrong length); `labels`, an
ordered list of name/value strings for grades, verdicts and signal classes; `git`, a list of `{repo, sha, dirty}`; `env`, a map of strings (cpu
model, cores, RAM, kernel, `rustc --version`, harness version, and `input.sha256:<arg>` for every argv argument that is an existing file of at most
256 MiB, hashed before the run; larger files read `skipped:N bytes`); and a nullable `seed`. Schema 1 and 2 records still load and verify against
their own old ids. The content id covers the whole body, so a schema-3 id differs from any earlier one.

The `quality` block can name the held-out contract: `heldout: {file, bytes_from_end, sha256}` (sha256 of the whole file). `run` refuses to start
when the file is readable here and its sha256 differs; the three values are written into every record's `env` as `heldout.file`,
`heldout.bytes_from_end` and `heldout.sha256`. `report` refuses a ratio between two arms whose recorded contracts differ (or where only one
recorded one) and prints why: `REFUSED, arms scored different held-out text ...; no ratio reported`.

## MLflow

    webtrain-harness export-mlflow --out DIR --tracking-uri http://HOST:PORT [--experiment NAME] [--token-env VAR]

Sends every record in DIR to an MLflow tracking server over its REST API (no MLflow client, no Python, no extra dependency). `http://` goes over a
plain TCP socket; `https://` goes through the `curl` binary (the body in a temp file, the token in curl's stdin config, never on the command line).
`--token-env` names an environment variable holding a bearer token. The experiment defaults to `webtrain-harness` and is created if missing.

Per record: `runs/create` (start time in ms), `runs/log-batch` in chunks within MLflow's limits (1000 metrics, 100 params, 100 tags, 1000 in
all), `runs/update` (FINISHED, or FAILED for a non-zero exit, with the end time). Metrics are `usd_metered`, `in_container_s`,
`client_elapsed_s`, `idle_s`, `startup_s`, `usd_per_s` when present, and every `PTYK_METRICS` key. Params are `arm`, `kind`, `seed`, `provider`,
`cloud`, `profile`, `gpu`, `gpu_count`, `rate_source`, `command` (cut to MLflow's 6000-character limit; the full command is then in the
`command_full` tag, itself cut to 8000) and `label.NAME` for each label. Tags are `git_sha`, `git_dirty`, `record_id` (the content id),
`log_sha256`, `job`, `schema`, `mlflow.runName`, `items_sha256`, `env.KEY` for each env entry, and `webtrain_export`. Keys MLflow would refuse
are rewritten with `_`. The per-item table is not uploaded (artifact upload is a separate API); its digest is a tag.

Re-running does not duplicate: before each record `runs/search` looks for `tags.record_id = '<id>' and tags.webtrain_export = 'complete'` and skips
a hit. A run is created with `webtrain_export = partial` and flipped to `complete` after the last batch, so a run that failed half-way (it is
marked FAILED) is exported again. An HTTP 4xx/5xx or a refused connection stops the export with the status, MLflow's `error_code` and message.
Tested against an in-process mock server, not against a real MLflow server; the field names and limits were read from MLflow's source
(`mlflow/protos/service.proto`, `server/handlers.py`, `utils/validation.py`).

## Saga

`envelope` maps the job onto the saga wire contract (Tasmanian-Cloud/saga, `crates/saga-envelope`): the job is the recipe's rendered template,
`plan` is estimate and budget guard, `apply` is run, `verify` is compare. The signature (HMAC-SHA256 over the domain separator and the canonical
JSON) is checked in a test against an envelope produced by an independent TypeScript implementation, the vector saga keeps for itself. **A saga
worker will reject these envelopes today**: `ProviderKind` has no compute-job variant. Its `Other(String)` variant is what an unnamed kind is on the wire, the object `{"other":"compute-job"}` (not the bare string, which does not deserialise), and that is what `provider_kind_wire` emits; the worker's `parse_provider_kind` cannot map `Other(_)` to a runner binary, so it still answers `UnmappedProviderKind` until saga adds a `ComputeJob` variant. The optional `customer_id`, `service_plan_id`, `provider_account_id` and `authz` fields are carried when the caller supplies them (`--customer-id`, `--service-plan-id`, `--provider-account-id`, `--authz-decision-id`, `--authz-obligations`; UUIDs in lowercase hyphenated form) and left out otherwise, as the contract does; `authz` is the decision deploy-api's gate wrote and the worker rechecks, so the harness never makes one up. Checked against the platform sources, not against a running worker. The template now
also carries each arm's `substrate` and the budget as minor units with its asset.

## Building

Three standalone crates side by side, each with its own empty `[workspace]`: `../cost-estimate`, `../compute-catalog` and this one. Dependencies:
hashtrinity (`Table`, the YAML and JSON surfaces, sha256, hmac) and `tcofold` (the platform's closed-form TCO crate, git, the same pinned revision
webfold uses). hashtrinity's manifest pulls `apeiron` from `github.com/Ptyktos/apeiron`, which is now served from the `apeiron` branch of
`Ptyktos/hashtrinity`. Resolve it the way memoryfold's `flake.nix` does (pin the commit as a flake input and patch the source), or, outside nix,
point the `apeiron` dependency in a local copy of hashtrinity's manifest at a checkout of that branch. In the build used for this work both git
dependencies resolved directly over the network, with no stub. `../scripts/lean-check.sh` runs format, clippy and tests for all three;
`rustfmt.toml` here (and in the siblings) sets `max_width = 140, use_small_heuristics = "Max"`.

## Status

* Verified here (tests pass): 32 tests in cost-estimate, 38 in compute-catalog, and 80 in this crate (73 unit, 4 CLI, 3 job-file), covering spec
  strictness, the five substrate models and their properties, the price book and its gate, the budget guard (with hand-run mutation checks), the
  ranker, the canonical encoding, record sealing and tamper detection, schema-1 compatibility, the frozen prediction, the calibration rule, the usage
  shape, the provider boundary with its fake, the saga signature vector, and the CLI end to end on `jobs/smoke.yaml`, a gated price file and a stale one.
* Not verified: the `ssh`, `slurm`, `k8s` and `primeintellect` runners against a real host, cluster or account, any real fold or gradient arm, Modal (no runner), and every cost figure (they are estimates until a paid
  run is metered and reconciled with an invoice). Every estimate is `uncalibrated` until there are metered runs to calibrate against.
* Not done: the performance model, the estimator and the energy meter (phase 2; the `Estimator` trait is the hook), live provider clients, the
  fetcher job, nix integration (a flake check and a devShell entry), and the modelfold arm binaries that print `PTYK_METRICS`.

## hashtrinity findings made while building this

* The JSON surface writes control characters other than `\n \r \t \b \f` raw, which is invalid JSON and differs from the serde_json form the saga
  contract signs. The harness writes its own canonical JSON for that reason (`cost_estimate::wire`); the fix belongs in hashtrinity's
  `push_escaped_json`.
* `Table::insert_with` calls `f(new, old)`. A closure written `|old, new|` silently keeps the old value.
* The YAML surface does not read a flow mapping as a list item (`- {a: 1}`); write list items in block form.

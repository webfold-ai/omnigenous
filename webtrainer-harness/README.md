# webtrain-harness

Prices a training run before it starts, meters it after, and compares a fold arm with a gradient arm at matched
quality. One std-plus-hashtrinity Rust crate, no Python, no serde, no clap.

It exists to measure one claim: fold training costs far less than gradient training for the same quality. The
repo's own records have wall-clock ratios and no dollar figures, so this harness records dollars.

## Use

    webtrain-harness plan     JOB.yaml [--prices FILE] [--out DIR]
    webtrain-harness run      JOB.yaml --out DIR [--prices FILE] [--arm NAME]... [--yes]
    webtrain-harness report   JOB.yaml --out DIR
    webtrain-harness envelope JOB.yaml --tenant T --deployment-ref R --destination NAME --endpoint URL --credentials-ref REF

* `plan` prints the estimate per arm with its assumptions, then says whether the job is startable.
* `run` refuses to start when the estimate times 1.5 could exceed the budget left, or when any arm is unpriced. An arm
  on a paid cloud needs `--yes`. It stops mid-run if the recorded spend reaches the budget.
* `report` prints dollars, seconds and quality per arm. A ratio is printed only when the fold arm's mean quality is
  within `quality.tolerance` of the best baseline's. A cheaper run at worse quality is not the same product.
* `envelope` renders the job as a signed saga envelope (set `PTYK_SAGA_KEY` to sign).

`jobs/smoke.yaml` runs end to end with no GPU, credits or network. The three `jobs/*_vs_gradient.yaml` and
`jobs/forecast.yaml` files are the measurements planned in the ecosystem plan (section 4j): they fit inside $15.

## Job file

YAML, parsed by hashtrinity's YAML surface, strict: unknown and duplicate keys are rejected. See the module doc in
`src/spec.rs` for the full shape. An arm is an argv (never a shell string) plus where it runs and what it costs:

| key | meaning |
|---|---|
| `kind` | `fold`, `gradient` or `reference` (a baseline that is neither, such as a naive forecast) |
| `provider` | `local`, or `ssh` with a `host`. `modal` is accepted and refused (below) |
| `cloud` | who bills it: the price-book key (`local`, `modal`, `verda`, `runpod`, ...) |
| `hardware` | `profile` is `cpu`, `vulkan`, `cuda` or `rocm`; `gpu`, `count`, `vcpus`, `spot` |
| `est_seconds` or `training` | `est_seconds`, or webtrainer-style `total_steps` and `sec_per_step`, so the run can be priced first |
| `command` | argv. `{seed}` is replaced by the seed. `${VAR}` is expanded from the harness machine's environment |

An arm prints exactly one final line, `PTYK_METRICS {"bits_per_byte": 2.2, ...}`. The metric named in the job's
`quality` block must be a key in it. The harness times the process itself.

## Providers

`ssh` covers every cloud that gives you a shell: RunPod pods (including the AMD ones), DigitalOcean droplets, Verda
instances, a Slurm login node. There is no provider SDK in the crate. `local` runs on this machine.

**Modal has no runner.** Modal ships Python, JavaScript and Go SDKs and no Rust one, so the spec accepts
`provider: modal` and the runner refuses it with that reason. Ways to use Modal credit later: a Rust client for
Modal's API, or a small non-Python shim that the `ssh`-style runner calls. Neither is built.

## Cost model

`cost = (run seconds + startup + idle) x rate`. Rates live in `src/pricing.rs` with their source and read date
(Modal and Verda, read 2026-10-10, taken from ptyktos-gpumode `docs/COSTS.md`). A rate that is not known stays
unknown and blocks the run. Override or add rates with `--prices FILE` (`jobs/prices.example.yaml`).

Metered cost is measured process seconds times the rate, plus the price book's startup and idle assumptions. The
provider's usage page is the authoritative bill: after the first paid run, compare the two and set `startup_s` on
the arm. `local_usd_per_hour` amortizes owned hardware; state the figure you used when quoting a ratio.

`costmodel::roofline_ceiling_seconds` reuses the nominal GPU table and the max(memory, compute) form from the
gpumode hardware model, as a sanity check on an `est_seconds`. It gives a ceiling, not a prediction.

## Records

One file per run in the output directory: `ARM.seedN.ID.json` and a `.log`. The record holds the git commit of the
harness (a run is identified by its commit), hardware, command, seconds, dollars with the rate and its source, the
metrics, and a content id. The id is the sha256 of the canonical JSON of the body, and `report` refuses a record whose
id no longer matches its content.

## Saga

`envelope` maps the job onto the saga wire contract (Tasmanian-Cloud/saga, `crates/saga-envelope`): the job is the
recipe's rendered template, `plan` is estimate and budget guard, `apply` is run, `verify` is compare. The signature
(HMAC-SHA256 over the domain separator and the canonical JSON) is checked in a test against an envelope produced by an
independent TypeScript implementation, the vector saga keeps for itself. **A saga worker will reject these envelopes
today**: `ProviderKind` has no compute-job variant, and `PROVIDER_KIND` here is a placeholder until one is added.

## Building

The crate has one dependency, hashtrinity (`Table` for every map, the YAML and JSON surfaces, sha256 and hmac). Its
manifest pulls `apeiron` from `github.com/Ptyktos/apeiron`, which is now served from the `apeiron` branch of
`Ptyktos/hashtrinity`. Resolve it the way memoryfold's `flake.nix` does (pin the commit as a flake input and patch the
source), or, outside nix, point the `apeiron` dependency in a local copy of hashtrinity's manifest at a checkout of that
branch. `cargo test` then runs the 39 tests.

## Status

* Verified here: 39 tests pass (38 unit, 1 job-file check) (spec strictness, pricing, budget guard, comparison at matched quality, record
  tamper detection, the runner's timeout and quoting, sha256 and hmac vectors, the saga signature vector), and the
  CLI was run end to end on `jobs/smoke.yaml`, plus the paid-arm and over-budget refusals.
* Not verified: the `ssh` runner against a real host, any real fold or gradient arm, Modal, and every cost figure
  (they are estimates until a paid run is metered).
* Not done: nix integration (a flake check and a devShell entry, which need hashtrinity and apeiron as flake inputs as
  in memoryfold), and the modelfold arm binaries that print `PTYK_METRICS`.

## hashtrinity findings made while building this

* The JSON surface writes control characters other than `\n \r \t \b \f` raw, which is invalid JSON and differs from
  the serde_json form the saga contract signs. The harness writes its own canonical JSON for that reason
  (`src/term.rs`); the fix belongs in hashtrinity's `push_escaped_json`.
* `Table::insert_with` calls `f(new, old)`. A closure written `|old, new|` silently keeps the old value.

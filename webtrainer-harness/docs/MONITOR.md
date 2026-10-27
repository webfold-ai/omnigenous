# The lifecycle monitor (`webtrain-harness monitor`)

Code: `src/monitor.rs`. Spec: `docs/DESIGN-LAWS.md` sections 4 to 6. The monitor reads what the harness already writes (sealed `RunRecord`s) plus
three small input files, runs the ten alarms as pure functions, and writes text the existing telemetry stack ingests. It reads files and sends nothing;
no network code, no new dependency. The fits and statistics are `laws`' and `calibrate`'s (`fit_scaling`, `ledger`, `signature`, `cpm`, tcofold's
`refit_decision` and `MIN_SAMPLE` = 8); nothing is re-implemented.

```
webtrain-harness monitor check    --records DIR [--baseline FILE] [--router-trace FILE] [--spec JOB.yaml] [--manifest FILE]
                                  [--promotions FILE] [--max-share X] [--max-gini X] [--coordinator-share X]
                                  [--metric NAME] [--period day|month] [--out DIR] [--strict]
webtrain-harness monitor baseline --records DIR --out FILE [--manifest FILE] [--spec JOB.yaml] [--metric NAME] [bands]
webtrain-harness monitor export   --records DIR --format prometheus|otlp-json|usage [--tenant T] [--vcpus N] [--kg-co2e-per-kwh X]
```

## Outcomes and exit codes

Every alarm returns one of: `Fired{evidence, noise_judged_against}`, `Quiet{noise_judged_against}`, `InsufficientEvidence{need}`. Below an alarm's
minimum evidence the answer is insufficient, never quiet. When an alarm judges several subjects (job/hardware pairs, cells, arms) and some cannot be
judged, those are listed under "could not evaluate" and kept in the alarm's `notes`.

| Exit | Meaning |
|---|---|
| 0 | no alarm fired (insufficient evidence is printed, and does not change the code) |
| 2 | at least one alarm fired |
| 3 | `--strict` only: nothing fired, but an alarm had insufficient evidence or left a subject unjudged |
| 1 | an input could not be read (bad directory, malformed file, band outside (0, 1]). Not 2: here 2 means an alarm fired |

The report prints the seed-independence caveat for alarms 1 to 6 (they read runs of one arm, which differ only in seed or timing, so they are not
independent samples and intervals understate the truth about other jobs, machines or days), and a "could not evaluate" section with the reason.
`--out DIR` also writes `monitor-report.txt`, `monitor-alarms.json` and `monitor-alarms.prom` (`webtrain_monitor_alarm_fired`, and
`webtrain_monitor_alarm_evaluated`, which is 0 for insufficient evidence so silence is not read as health).

## The ten alarms

| # | Alarm | Fires when | Minimum evidence (else insufficient) |
|---|---|---|---|
| 1 | scaling regression | Amdahl `s` fitted to current runs of a (job, hardware) is above the baseline's 95% interval. Below it is an improvement and does not fire | baseline fit has >= 4 worker counts and so do the current runs (incl. 1 worker); prints both intervals, replicate counts, and warns under 5 replicates. The "speedup at a worker count" form of the spec is not built |
| 2 | calibration drift | tcofold `refit_decision` says refit for a (substrate, hardware, metric) cell | >= 8 usable observations per cell and metric; says whether the baseline cell already drifted |
| 3 | budget pressure | spend / job budget > 0.9; or `laws::signature` (unit cost falling while the total rises, >= 4 periods) for money or measured energy | spend: `--spec`, and every run metered (else the total is a lower bound: can fire, cannot be quiet); Jevons: 4 periods with every run metered |
| 4 | critical-path slip | a stage on the critical path of the spec's `needs` graph measured above the upper end of its frozen estimate band (summed over seeds); slack of the other stages shown | `--spec`; a successful run with a frozen time band for every seed of the stage |
| 5 | exactness | a run that asked `--check-merge N>1` reports `merge_exact` false; or a run labelled `reference_arm=X` differs in bits per byte from X (same seed, same contract) by more than 1e-12 relative | at least one such run with a value. `fold_scale` prints `merge_exact` as a JSON boolean and `record::parse_metrics` keeps only numbers, so today's records lack it: those runs are insufficient until the arm reports it as a number or the harness labels it |
| 6 | quality | latest run of an arm on a held-out contract is worse than the baseline (else earlier runs) for the same (job, arm, contract) by more than the noise | a reference on the same contract (never across contracts), and noise: the spec's `quality.tolerance` > 0, else the spread of >= 8 reference runs |
| 7 | load concentration | max share or Gini of work across workers above the stated band, per measure (decisions routed, mean of each snapshot field) | >= 2 workers, >= 8 observations, a stated band (`--max-share`, `--max-gini`, or `bands` in the baseline; no default) above 1/N |
| 8 | coordinator overhead | coordinator share of time, tokens, joules or dollars above `--coordinator-share` | >= 8 decisions carrying both sides of that quantity; a stated band |
| 9 | unearned promotion | a promotion with no held-out evidence at the new level (absent, `false`, empty list, or evidence from another level) | the promotions file. A rule per record, no noise; ids and `true` are taken as stated, not resolved |
| 10 | capability creep | a capability new since the baseline, or with larger `context_tokens`, whose entry lacks `budget_line`, `meter` or `eval` | the manifest and a baseline frozen with `--manifest`. The eval is checked to be named, not to exist or pass |

Bands are policy, not measurement, so none is assumed. Not built: the `pgn-mocker` replay that prices the router against the best fixed assignment
(alarm 8's second input); the demotion rules of DESIGN-LAWS section 4 obligation (b).

## Formats

**Baseline** (`monitor baseline`, JSON, never overwritten): `{"format":"webtrain-monitor-baseline/1","created","records","scaling":[{job,hardware,counts,min_replicates,s,lo,hi,method}],
"quality":[{job,arm,contract,metric,n,mean,sd}],"calibration":[{substrate,hardware,metric,n,bias,mape,refit}],"capabilities":[{capability,context_tokens}]|null,"bands":{max_share,max_gini,coordinator_share}}`.
A scaling fit with fewer than 4 worker counts and a calibration cell under 8 observations are not frozen, and the command says so. `contract` is the three
`heldout.*` env values joined by `|`; a run without them is not frozen.

**Router trace** (`--router-trace`, NDJSON, strict: unknown kind or key, missing field, negative number refuse the file with the line). Two kinds:

```
{"kind":"snapshot","ts":12.5,"worker":"w0","active_requests":3,"active_prefill_tokens":1200,"active_decode_blocks":40}
{"kind":"decision","ts":12.6,"request":"r17","worker":"w0","router_us":120,"worker_us":9500,"coordinator_tokens":300,"worker_tokens":4000}
```

Snapshot fields mirror `pgn-kv-score`'s worker snapshot (`types.rs`). Decision: `worker` is the chosen worker; `router_us` is the coordinator's cost; optional
`worker_us`, `coordinator_tokens`, `worker_tokens`, `coordinator_joules`, `worker_joules`, `coordinator_usd`, `worker_usd`. Max-share, Gini and the
coordinator share are computed from these. A worker that is only ever in snapshots counts as load zero in the decision measure.

**Promotions** (`--promotions`, NDJSON): `{"subject":"arm:fold-a","from_level":"easy","to_level":"hard","evidence_level_heldout":["item-1","item-2"],"evidence_level":"hard","ts":"..."}`.
`evidence_level_heldout` is a bool, a list of ids, or absent; `evidence_level` and `ts` are optional; levels are strings or numbers.

**Capability manifest** (`--manifest`, YAML):

```yaml
capabilities:
  - capability: search
    budget_line: tools/search
    meter: tokens.tool_description
    eval: evals/search-recall.yaml
    context_tokens: 480        # optional: what its description adds to every context
```

## Export (`monitor export`)

All three print text to stdout; the operator moves the file.

* `prometheus`: text exposition 0.0.4 for node_exporter's textfile collector (`--collector.textfile.directory`, file name ending `.prom`). Families:
  `webtrain_run_{in_container,startup,idle}_seconds`, `webtrain_run_exit_code`, `webtrain_run_started_timestamp_seconds`, `webtrain_run_cost_minor_units`
  (asset label), `webtrain_run_energy_joules` (measured only), `webtrain_run_metric{metric=...}`, and the counter `webtrain_runs_total`. One sample per
  record, labelled job, arm, seed, cloud, hardware; a reading a record lacks makes no sample. Label values are escaped; each family has one HELP and TYPE.
* `otlp-json`: an OTLP/HTTP JSON `ExportMetricsServiceRequest`, the body of `POST /v1/metrics` on the collector of `telemetry/otel-collector-config.yaml`
  (port 4318, which forwards metrics to Prometheus' OTLP receiver). Same families; gauges and a monotonic cumulative sum; times are the records' `started_at`.
  To ingest: `curl -H 'Content-Type: application/json' --data @file http://localhost:4318/v1/metrics` (documented here, not run: no collector on this box).
* `usage`: one `usage::usage_for` record per run as NDJSON (what OpenMeter would ingest: physical meters, billable keys from the operation id, worst-case
  cost). `--tenant` is the payer. A CPU run has a seconds event only with `--vcpus`; carbon only with `--kg-co2e-per-kwh`; a schema-1 record cannot be keyed
  and is named on stderr.

`check --out DIR` writes the alarm gauges beside; point the textfile collector at that directory. Writes go through a temporary file and a rename.

## Limits

Everything is exercised on synthetic fixtures of known answers (`monitor::tests`, `tests/monitor_cli.rs`). No real router trace, promotion log or manifest
exists yet, no OTLP request was posted to a collector, and no textfile was read by a live node_exporter.

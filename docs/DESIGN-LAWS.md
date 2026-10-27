# Design basis: scaling and planning laws for webtrain and modelfold

Status: design. Part 1 (this file) fixes what each law means for our system, what it obliges the harness to enforce, and
what we do not claim. Part 2 (a lifecycle monitor) is specified at the end and is not built. `webtrainer-harness`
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
* Measured (docs/LAWS.md, `scal/threads.log`): the streaming count-model fold on a 16 MB prefix reaches about 2.0x on 4
  cores, Amdahl `s` between 0.3 and 0.5 on a noisy shared box. That serial part is NOT the Gram solve (a count model has no
  solve). The proof gives no account of it; the candidates are the single reader that cuts the stream into chunks, the
  freeze, and the table merge. Until a phase breakdown is measured it is unattributed. Amdahl says that making the
  parallel part faster cannot help; attack the measured serial phase first.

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

## 4. Parkinson, Zawinski, the Peter and Dilbert principles, the law of triviality

* Parkinson (work expands to fill the time or budget): the harness reports the distribution of `actual / budget` over
  finished runs; a run's budget is a hard cap with an always-terminate guard, so the cap binds. A default `timeout_s` that
  nobody chose is indistinguishable from a chosen one, and the report says so.
* Law of triviality: effort is allocated by share of measured cost. Phase seconds (item 1 of section 1) and the critical
  path decide what is worth discussing; hash-function and format details that are a small share of the path are not.
* Zawinski (programs expand until they can read mail), Peter principle, Dilbert principle: these are statements about
  organizations and software scope, not about scaling or energy. We do not derive an obligation from them. The only
  design consequence we draw is the narrow one: the harness core stays small (providers are adapters behind one trait,
  `provider.rs`), and anything provider-specific is an adapter.

## 5. Lifecycle accounting: what is metered at each stage

| Stage | Meter (physical units, measured only) | Source today |
|---|---|---|
| data prep (dedup, quality, tokenize) | CPU-seconds, bytes read and written | `corpusforge` CLI, not yet in records |
| fold (accumulate) | seconds by phase, peak RSS, bytes per input byte | `fold_scale` PTYK_METRICS (train, freeze, peak RSS) |
| merge / freeze | seconds, table bytes | same |
| evaluate | bits per byte on the stated held-out contract, scored bytes | `heldout` record key, schema 3 |
| serve | requests, tokens, joules per token | `peregrine-ng` CountLM serving, no meter yet |
| unlearn / refold | rows removed, seconds, exactness flag (`merge_exact`) | `fold_scale --check-merge` |
| every stage | dollars (metered), joules (measured readings), kg CO2e if a grid factor is stated | `usage.rs` (never zero when unknown) |

## 6. Part 2: lifecycle monitor (specified, not built)

Goal: per-run and per-period tracking of performance, energy and cost for webtrain + modelfold, with the laws used only as
alarm definitions. Inputs: harness records, `PTYK_METRICS` lines, serving counters. Output: a time series store (the
platform's, via the usage-event path in `usage.rs`; this repo only builds the events) and alarms.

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
6. **Quality**: held-out bits per byte versus the previous record of the same arm on the same `heldout` contract; refuse to
   compare across contracts (already enforced by `compare`).

Open items before any of this is a result rather than a design: a measured energy reading source on a host (none exists
here), phase-level seconds in the fold metrics, a matched-quality gradient arm, a replicated idle-box scaling measurement
with at least 5 replicates per worker count, and real (not synthetic) records for the Jevons, Hofstadter and Parkinson
reports.

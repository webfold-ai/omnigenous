# Scaling and planning laws over a run's records

`webtrain-harness laws` reads what the harness already writes (the sealed `RunRecord`s, the frozen predictions, a job file) and
puts the classic laws next to the measurements. Code: `src/laws.rs`. The statistics of the planning laws are tcofold's and
`calibrate`'s (`MIN_SAMPLE` = 8, the `1.96 * mae / sqrt(n)` half-width, `refit_decision`, `Obs`, `calibrate::stats`); nothing is
re-implemented.

Three rules hold everywhere.

* **Measured or stated, never invented.** Seconds come from `in_container_s`, joules from a measured `EnergyRecord` (modelled
  energy is not a reading), money from `metered`. A watt figure or a price that the records cannot give has to be stated on the
  command line and is printed as "stated". With neither, the column and its minimum are absent, not zero.
* **No number below its minimum.** Below the minimum the command refuses or prints "insufficient evidence" and no estimate.
* **Seeds of one arm are not independent samples.** Runs of one arm differ only in seed or timing. `n` counts runs, intervals
  describe that job on that machine, and every report prints this.

| Command | Reads | Needs at least |
|---|---|---|
| `laws scaling` / `laws energy` | `--points W:S,...`, `--log FILE`, or `--records DIR [--job NAME]` | 4 distinct worker counts including 1 |
| `laws jevons DIR` | records, time ordered | 4 periods per series |
| `laws planning DIR [--spec JOB.yaml]` | frozen predictions in the records | 8 usable runs (16 for persistence) |
| `laws path JOB.yaml [--workers P]` | the arms' `est_seconds` and `needs` | a valid DAG |

A record's worker count is its `workers` label if present, otherwise `gpu_count` of a GPU arm. `--log` reads the lines
`### workers=K rep=R` each followed by a `PTYK_METRICS {json}` line and takes `train_seconds` (`--seconds-key` changes it).

## 1. Amdahl, Gustafson and the USL (`laws scaling`)

From the mean seconds `T(n)` per worker count, the speedup is `S(n) = T(1)/T(n)`. Both fits are least squares on the speedups,
solved by deterministic grid refinement on the bounded box, so the constraints hold by construction.

* **Amdahl**: `S(n) = 1 / (s + (1 - s)/n)`, `0 <= s <= 1`. Reported: `s`, a 95% bootstrap interval (2000 resamples, fixed seed,
  so it is reproducible; replicates are resampled within each count when every count has two or more, otherwise the residuals
  are), the asymptotic speedup `1/s` with the interval mapped through, and "no finite upper bound" when the interval reaches 0.
* **Gustafson**: `S(n) = n - s (n - 1)`, printed only for a serial fraction you state with `--serial S`, next to Amdahl's
  fixed-size speedup for the same `s`. The two `s` are different quantities (Gustafson's is measured on `n` workers, Amdahl's on
  one), so the Amdahl fit is never fed into Gustafson silently.
* **Universal Scalability Law**: `C(N) = N / (1 + a (N-1) + b N (N-1))`, `a, b >= 0`, peak `N* = sqrt((1-a)/b)` for `b > 0` and
  `a < 1`. The USL with `b = 0` is Amdahl with `s = a`, so it can never fit worse. That is why a better residual alone proves
  nothing.
* **Retrograde flag**: printed when the measured mean seconds rise from one count to the next.

Refusals: fewer than 4 distinct counts, no 1-worker measurement, or a non-positive worker count or seconds value: no fit. With
4 or 5 counts the USL has 1 or 2 residual degrees of freedom: it is fitted and printed, but `N*` is withheld below 5 counts. The
two models are ranked only from 6 counts, and then by the residual against the noise the replicates show (both within twice
the noise: "cannot tell apart"), or, without replicates, only when the USL residual is at least 2x smaller. Below that the report
says the data cannot tell them apart, and `laws energy --extend` refuses to extrapolate.

Tests (`laws::tests`) use synthetic points of known parameters: Amdahl `s = 0.1` is recovered to 1e-9 with asymptote 10; the
USL `a = 0.05, b = 0.001` to 1e-6 and `N* = 30.8`; a perfectly parallel job has no ceiling; super-linear data pins both
parameters at 0; 3 points are refused; 4 points are "indistinguishable" with the peak withheld; exact USL data with a retrograde
tail is ranked USL and exact Amdahl data is not ranked.

### Measured example (the only measured data in this document)

Source: `scal/threads.log` from the lead, `fold_scale --bytes 16000000 --order 6 --path stream`, `train_seconds`, `taskset` pinned
to K cores, **a shared 4-core box with other timing jobs, n = 3 reps per worker count**. Workers means cores available to the
process. Not a cloud measurement, no energy and no price were recorded.

| workers | train_seconds per rep | mean | speedup | E = S/n |
|---:|---|---:|---:|---:|
| 1 | 14.259, 7.733, 7.741 | 9.911 | 1.00 | 1.00 |
| 2 | 5.489, 5.688, 5.348 | 5.509 | 1.80 | 0.90 |
| 3 | 5.420, 5.088, 5.177 | 5.228 | 1.90 | 0.63 |
| 4 | 5.103, 4.579, 4.880 | 4.854 | 2.04 | 0.51 |

`webtrain-harness laws scaling --log threads.log` gives: Amdahl `s = 0.292`, 95% interval [0.087, 0.515], asymptote 3.4
(interval 1.9 to 11.5); USL `a = 0.006, b = 0.082`, peak withheld; "the data cannot tell Amdahl and the USL apart: 4 distinct
worker counts leave the USL 1 residual degree of freedom"; no retrograde in range.

Read it with care. The first 1-worker rep (14.26 s) is 1.8x the other two (7.73, 7.74); the log cannot say why (cold cache,
contention from the other jobs on the box, or noise). With it dropped the same command on the other points gives `s = 0.497`, an interval of [0.47, 0.52]
and asymptote 2.0: the point estimate moves by more than the first interval's width, and the second interval is far too narrow
because two near-equal replicates hide variation the bootstrap cannot invent. Both runs print "the interval is optimistic" for
that reason. The honest reading is: speedup on 4 cores is between about 1.6 and 2.0, serial fraction roughly 0.3 to 0.5, with no
claim about 8 or more workers.

## 2. Seconds, joules and money against workers (`laws energy`)

Same inputs as `scaling`, plus a power model and a price model.

* **Power**: `--records DIR` derives watts per worker as total measured joules over total worker-seconds across the successful
  runs that carry a measured `EnergyRecord` (PUE from `energy_pue`, default 1). Or state `--watts-per-worker W`, `--base-watts W`
  (draw that does not scale with workers) and `--pue X`. `joules(n) = (base + n W) T(n) PUE`.
* **Price**: `--records DIR` derives money per worker-second as metered money over (in-container + startup + idle) worker-seconds,
  in the first run's asset. Or state `--usd-per-worker-hour D` and `--fixed-usd-per-hour D` (cost that runs by the wall clock
  whatever the worker count: a coordinator, a node you own, a person waiting). `money(n) = (f + n w) T(n)`.
* **When speedup pays**: with `w` per worker-second and `f` per wall-second, `n` workers cost less than one exactly when
  `E(n) = S(n)/n > (f + n w) / (n (f + w))`. The right side is the printed break-even. With `f = 0` it is 1, so adding workers
  never saves money unless scaling is super-linear. A fixed cost is what makes parallelism pay, and the minimum then sits at an
  interior count.
* It prints the worker count minimising seconds, money and joules separately, and says when they differ. Rows are measured
  seconds at measured counts. `--extend 8,16` adds model rows labelled `MODEL (extrapolated)` and is refused when the data cannot
  choose a model.

Tests: hand-checked rows (`T(4) = 32.5 s`, money `260`, joules `6500` for the stated rates), the break-even rule against the
direct comparison for every count, the minima differing, no column and no minimum without a model, refusal of `--extend` at 4 points.

No measured energy or price exists in the repository's records today, so nothing in this document reports joules or dollars
for the thread-scaling run. Run `laws energy --log threads.log --watts-per-worker W --usd-per-worker-hour D` only with W and D
you can defend; the output marks them "stated".

## 3. Jevons / induced demand (`laws jevons DIR`)

Successful runs are grouped by UTC day (or `--period month`) of `started_at`. Per period: runs, total money, total facility
joules, and unit cost per run or per unit of work (`--per-metric NAME`: the sum of a numeric metric such as tokens; a score like
bits per byte is not a quantity of work). A period with an unmetered run has no total, and one with a run lacking a measured
energy reading has no joules, instead of a smaller number. Runs in another asset are left out and counted.

For money and for energy separately, with at least 4 usable periods, the signature is: unit cost falls (least-squares slope
negative, last below first) while the total rises (slope positive, last above first). The report lists the periods, the percent
changes and how many consecutive steps went that way, and always calls it **an observation over n periods, not a law**: no demand
response is fitted, and task mix, quality and price changes are not controlled. Below 4 periods it prints nothing about trend.

## 4. Hofstadter and Parkinson (`laws planning DIR [--spec JOB.yaml]`)

* **Hofstadter**: actual over estimated seconds across successful runs with a frozen prediction. Geometric mean ratio with a
  95% interval (normal approximation on the log ratios), and how many runs exceeded the estimate. Below `MIN_SAMPLE` = 8 usable
  runs: "insufficient evidence", no ratio. **Persistence after the refit rule** (16 or more runs): the rule is tcofold's
  `refit_decision` fitted on the earlier half, its suggested shift is applied to the later half, and `calibrate::stats` judges
  that half again. If the shifted second half still has a bias beyond the half-width with the first half's sign, the report says
  the bias persists: it took longer even when accounted for. If the first half shows no bias there is nothing to persist.
* **Parkinson**: actual over budget, as a histogram with exact counts in `(0, .25], (.25, .5], (.5, .75], (.75, .9], (.9, 1.0]`
  and "over". Two budgets: money against the worst-case bound the harness reserved for that run (from the frozen prediction, so
  always available), and, with `--spec`, in-container seconds against the arm's `timeout_s`. The share finishing in the 0.9 to
  1.0 bin is stated only from 8 runs, and as an observation. Caveat: `timeout_s` defaults to 3600 when the job omits it and the
  spec does not record whether it did; the reserved bound is `max(hi, 1.5 x p50)` unless the band is earned, so it is partly
  derived from the estimate Hofstadter judges.

## 5. Critical path method (`laws path JOB.yaml [--workers P]`)

`needs: [arm names]` is an optional key on an arm. Validation is strict like the rest of the spec: a non-empty list of strings,
no repeats, every name an arm, no arm needing itself, no cycle (`laws::topo_order`, which names the arms stuck in the cycle), and
an arm may only need arms listed before it, because `run` executes arms in listed order and a spec that disagreed with its own
order would be a silent trap. `run` does not yet schedule by `needs`; the key feeds the planning output.

A task's seconds are the arm's `est_seconds` (or steps times seconds per step) times its seeds, since `run` goes through an arm's
seeds one after another. These are estimates, not measurements, and the output says so. Output: earliest and latest start and
finish, slack, the critical path, `L` (critical path length) and `W` (total work).

Relation to Amdahl: the DAG's serial fraction is `s = L / W`, and `W / L` is its average parallelism and Amdahl's ceiling
`1/s`. With `p` workers no schedule beats `max(L, W/p)`, and any greedy list schedule finishes within
`W/p + (1 - 1/p) L` (Graham 1966). That upper bound equals `W (s + (1 - s)/p)`, which is Amdahl's time for this `s`: Amdahl's law
is the guarantee of a greedy scheduler on the DAG. A test checks the identity for several `p`. Worked example in the tests:
tasks a(3) -> b(2), a -> c(4), b and c -> d(1) give path a, c, d, `L = 8`, `W = 10`, `s = 0.8`, slack 2 on b, and with 2
workers a wall time between 8 and 9 s.

## Honest limits

* Everything above is as good as the records. The repository holds no metered cloud run with energy, so the energy, Jevons,
  Hofstadter and Parkinson parts are exercised only on synthetic data of known parameters in the tests, and no claim from them
  about a real ledger exists yet.
* The one measured dataset (section 1) is a 4-core shared box with 3 reps. It supports a speedup claim up to 4 cores and nothing
  past that.
* The USL is fitted to speedups, not to throughput with a load variable; Gunther's usual input is throughput against load, so
  read `a` and `b` as descriptive of this curve, not as measured contention and coherency costs.
* Bootstrap intervals from 2 or 3 replicates are optimistic. They are printed with a warning, not suppressed.
* The Jevons check sees a pattern in one ledger. It cannot say that cheaper runs caused more runs.

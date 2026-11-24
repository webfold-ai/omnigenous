# What does our closed-form training do on the MLCommons reference workloads and harnesses?

**The question.** What does our closed-form training do on the MLCommons reference workloads and
harnesses, measured on the real corpora, against the official reference implementations?

**The shape.** A comparison over the benchmark's own rules: the benchmark's metrics, the benchmark's
data, the benchmark's harness.

**The instrument.** The official harness. For the training algorithm that is MLCommons AlgoPerf's
own runner and scorer; for the training corpus that is MLPerf Training's own BERT reference. Our
arm is the closed-form fold; the incumbent arms are the reference implementations the official
repository ships.

**What this is not.** We are not in an MLCommons working group. Nothing here is an official
submission, nothing here may be presented as one, and nothing here has been through a working
group's scoring. Where a row is an *adapted suite under the official harness* — the workload and
the data are the official ones, the training algorithm is ours — it says so in the row.

**The arms, the paths and the exact calls** are in [`README.md`](README.md).

---

## 1. The AlgoPerf row — the official harness, the official data, the official scorer

### 1.1 What was run

| | |
|---|---|
| harness | MLCommons AlgoPerf, `github.com/mlcommons/algorithmic-efficiency` at `5849117` (the repository is named `algorithmic-efficiency`; `github.com/mlcommons/AlgoPerf` does not exist) |
| harness entry point | `submission_runner.py` — the harness's own; the arms are named on the command line |
| harness scorer | `scoring/score_submissions.py` — the harness's own; the performance profile and the scores are its output |
| workload | `mnist` (`algoperf/workloads/mnist/`) — a registered AlgoPerf workload, **not one of the ruleset's nine** |
| corpus | MNIST, fetched by the harness's own `dataset/dataset_setup.py` (TFDS `mnist`), **the real corpus**, split by the workload's own code into 50,000 train / 10,000 validation / 10,000 test |
| model | the workload's own `net` (784 → 128 → Sigmoid → 10), fixed by the harness |
| metric | the workload's own `validation/accuracy`; the target is **0.97** |
| ruleset | external tuning, **5 tuning trials per workload** (the ruleset's own number: "For every workload, 5 tuning trials are run") |
| hardware | the build box: 8 cores, 71 GB RAM, one RTX 3060 (12 GB), ~15 GB free disk — **not** the ruleset's 4× A100 (40 GB) / 240 GB / 2 TB |
| arm under test | `mlperf/algoperf/closed_form_fold/` — the closed-form fold |
| reference arms | every PyTorch submission the official repository ships: `adafactor`, `adamw`, `lamb`, `momentum`, `nadamw`, `nesterov`, `sam` — of which **five ran** (`adamw`, `momentum`, `nadamw`, `nesterov`, `sam`); `adafactor` and `lamb` raise `AttributeError: 'Hyperparameters' object has no attribute 'warmup_steps'` inside their own `init_optimizer_state` under the external tuning ruleset, and `shampoo` ships **JAX-only** (its `pytorch/` directory has no `submission.py`), so it is a boundary rather than a row |

The three columns come out of the harness's own files (`scoring_results/<arm>_summary.csv` and each
trial's `eval_measurements.csv`), read by `mlperf/algoperf/tools/summarise.py`. Nothing in the table
below was computed by us.

| arm | quality: best validation accuracy (target 0.97) | speed: time to the target (s) | speed: time to its own best (s) |
|---|---|---|---|
| ours (the arm) — `closed_form_fold` | 0.8012 | never | 30.08 |
| ours — the solved lift — `closed_form_fold_lift_spectral` | 0.7918 | never | 50.31 |
| ours — REG-4 reservoir floor — `closed_form_fold_lift_random` | 0.7784 | never | 59.96 |
| ours — no lift (control) — `closed_form_fold_lift_none` | 0.7740 | never | 50.15 |
| incumbent (the harness's own) — `adamw` | 0.9314 | never | 19.4 |
| incumbent (the harness's own) — `momentum` | 0.2356 | never | 9.752 |
| incumbent (the harness's own) — `nesterov` | 0.1932 | never | 9.761 |
| incumbent (the harness's own) — `nadamw` | 0.9335 | never | 48.43 |
| incumbent (the harness's own) — `sam` | 0.8995 | never | 29.16 |

The harness's own time-to-target table (`scoring_results/time_to_targets.csv`):

```
submission,mnist
momentum,inf
nesterov,inf
closed_form_fold_lift_random,inf
closed_form_fold,inf
sam,inf
adamw,inf
closed_form_fold_lift_none,inf
closed_form_fold_lift_spectral,inf
nadamw,inf
```

The harness's own performance-profile step (`scores.csv`) could not be produced: `scoring/performance_profile.py` indexes the nine *base* workloads, and MNIST is not one of them (`KeyError: "None of [Index([...criteo1tb...wmt])] are in the [columns]"`). The per-arm summaries above are the harness's own output and do not depend on that step.

### 1.2 What the row says

**No arm reached the target, including the harness's own.** The MNIST workload's validation target
is 0.97 and its budget is 60 seconds of submission time; on this hardware (one RTX 3060, not the
ruleset's 4× A100) no arm got there, so the ruleset's own time-to-target is `inf` for every
submission — the harness's own `time_to_targets.csv` says so. The informative speed number is
therefore *the time at which each arm reached its own best*, which the harness also records.

**Our arm is third, and it loses to the incumbent by 13 points.**

* the closed-form fold's best validation accuracy is **0.8012**;
* AdamW reaches **0.9314** and NAdamW **0.9335** on the same workload, the same data, the same
  ruleset and the same 5-trial budget;
* our arm is ahead of the SGD family the harness ships (`momentum` 0.2356, `nesterov` 0.1932 —
  the search left those at a bad learning rate).

**Against its own floor, the arm is real but small.** The lift ablation (each one a separate
harness run, same budget):

| lift | best validation accuracy |
|---|---|
| the solved lift (the top-`r` generalized eigenvectors of `(XᵀX, XᵀY)`) | **0.7918** (integer grid) / **0.8012** (continuous Gram) |
| the `REG-4` reservoir floor (a random projection of the same rank) | 0.7784 |
| no lift (the harness's own initialization) | 0.7740 |

So the closed-form *lift* is worth about **1.3 points** over a random projection and **1.8 points**
over no lift at all, and the integer grid costs about **1 point** against the continuous Gram
(measured, not assumed: the grid's prediction gap against the continuous read is 15 % on the
fixture).

**The located boundary is the encoder.** The AlgoPerf ruleset fixes the model and lets the
submission choose only the training algorithm. The MNIST model is `784 → 128 → Sigmoid → 10`, and a
closed-form training algorithm can only *solve the read*: it can set the model's own first linear
layer to a closed-form projection of the data (which is what the lift is) and it can solve the
output head in one Cholesky. What it cannot do is learn the **nonlinear** 128-unit representation
that a gradient gives the model — and that nonlinearity is exactly the difference between ~0.80 and
~0.93 on this workload. The closed-form fold's ceiling here is the *linear*-classifier ceiling; the
incumbent's is not.

**So the claim this benchmark would have licensed is not licensed.** "Closed-form training is
superior in general" is not supported by this measurement: on the one workload whose real corpus we
could fetch, the closed-form fold is 13 points behind the incumbent, and it beats only its own
reservoir floor. What the measurement does support is narrower and now has a number: *a solved lift
beats a random lift by ~1.3 points at the same rank, and the fold's read costs one Cholesky instead
of a thousand steps.* The boundary is located, not guessed: the fold needs a lift it can solve, and
the workloads whose encoders are learnable-by-gradient are exactly the workloads the fold cannot
reach the target on.

**A bug the laws caught, and what it cost.** The first run of the integer-grid arm measured
**0.0988** — chance level. The law that compares the centered read against the continuous read
(`mlperf/algoperf/tests/test_fold_equivalence.py::test_the_centered_read_predicts_like_the_continuous_read`)
found the cause: the grid's bias was scaled by `1/s²` instead of `s` (63× on the default grid), which
collapses the read onto a constant prediction. After the fix the same arm measures **0.7918**. The
first measurement is in the record rather than deleted: it is what a closed-form read looks like
when its bias is in the wrong units, and the law that catches it is committed with it.


### 1.3 The boundaries of this row

* **The corpus.** The ruleset's nine workloads are Criteo 1TB, fastMRI, ImageNet (ResNet-50, ViT),
  LibriSpeech (Conformer, DeepSpeech), OGBG, WMT, FineWeb-edu. Of these, only **OGBG** (37 MB) and
  **WMT** (3 GB) are fetchable inside the box's disk. **Criteo 1TB — the workload our fold fits
  best, the DLRM — is ~342 GB of download against a ~1 TB corpus** (`dataset/dataset_setup.py`'s
  own header) and cannot be fetched here at all. fastMRI needs a signed form; ImageNet needs
  registration; FineWeb-edu is 10 B tokens. The workload that ran is MNIST, which the repository
  registers but the ruleset's table does not list. **This row is therefore not the ruleset's
  headline workload, and it is not a Criteo row.**
* **The arms.** The official repository ships Shampoo **for JAX only**
  (`algorithms/archived_paper_baselines/shampoo/pytorch/` has an `__init__.py` and no
  `submission.py`), so a Shampoo arm cannot share this framework and this hardware with the arm
  under test — it is a boundary, not a row. There is **no SGD submission and no Muon submission**
  in the official repository at all; `momentum` is the SGD family the harness does ship and it is
  the row labelled as such. Nothing here is presented as "Shampoo" or "Muon".
* **The hardware.** Every number is from one RTX 3060, not from 4× A100. Wall-clock times are not
  comparable with the published leaderboard, and are not compared with it.
* **The submission.** Not an official submission. No working group has seen this, and the leaderboard
  does not have these rows.

---

## 2. The MLPerf Training row — the official reference, the real corpus, no number

### 2.1 What was done

| | |
|---|---|
| harness | MLPerf Training, `github.com/mlcommons/training` — the BERT reference at `retired_benchmarks/bert/` |
| corpus | **WikiText-103**, the real archive from `https://wikitext.smerity.com/wikitext-103-v1.zip`, MD5 `9ddaacaf6af0710eda8c456decff7832`, SHA-1 `0aec09a7537b58d4bb65362fee27650eeaba625a`, converted into the reference's input format by the reference's own segmentation. 3,983,481 sentences in 268,440 articles (train) and 8,440 sentences in 540 articles (eval). Manifest: `mlperf/mlperf-training/evidence/wikitext103_manifest.json` |
| the arm | the closed-form masked-LM read: the head's features and the one-hot targets folded into `(G, B, rows)` and the projection solved, replacing the reference's SGD update of `output_weights`. The encoder keeps the reference's own AdamW. |
| the arm's own tests | `mlperf/mlperf-training/closed_form_read.py` — the fold's laws and the solve against an independent Gaussian elimination |

### 2.2 Why there is no number

The reference is TensorFlow 1 and its training harness is `tf.estimator.Estimator`. `tf.estimator`
was removed from TensorFlow in 2.16; the standalone `tensorflow-estimator` 2.15 wheel does not
import against TensorFlow 2.19 (`cannot import name 'estimator_training' from
'tensorflow.python.distribute'`); and the last TensorFlow with `tf.estimator` (2.15) supports
Python ≤ 3.11 while the build box has Python 3.12 only. **The reference cannot be executed on this
machine**, so this row carries no number at all — it is skipped with this reason, which is the
harness's own discipline. The corpus, the fold, the solve and the patch are all delivered and
checked; the measurement is missing, and it is missing for a stated reason rather than for a
convenient one.

### 2.3 The boundaries of this row

* **The corpus is not the benchmark's corpus.** The MLPerf Training BERT benchmark's corpus is
  `mlcommons_c4`; the v1.0 reference's own corpus is the preprocessed `enwiki-20200101` (~365 GB of
  TFRecords from the MLCommons R2 bucket). WikiText-103 is a real, public, differently shaped
  corpus, and the harness names it. A row on it would be an **adapted suite under the official
  harness** — the model, the data pipeline, the metric and the evaluation are the reference's; the
  corpus is a labelled substitute; the training algorithm is ours — and never an official
  submission.
* **The reference's own command does not exist.** `tests/run_mlperf_training.sh` runs
  `./train.py --experiment=bert_pretraining --config=bert.config`. There is no `train.py`, no
  `bert.config` and no `bert_pretraining` experiment in `mlcommons/training` at any recent
  revision; the BERT reference is `retired_benchmarks/bert/run_pretraining.py` with `absl` flags.
  The real invocation is in [`README.md` §2.2](README.md).
* **The scope of the arm.** The arm replaces the SGD update **of the read**, not of the encoder.
  That is deliberate: it is the claim under test (the predictor does not bind, the encoder does),
  and it is stated as such rather than dressed up as "closed-form BERT pretraining".

---

## 3. The MLPerf Inference row — not mine

The LoadGen measurement is the harness side's (`webfold-ai/monoid-train-benchmarks`, PR #18:
`tests/run_mlperf_inference.sh` builds the official LoadGen and runs the official `benchmark`
binary against the Rust system under test). The training arm has nothing to add to it; if the
system under test needs a path from this repository, it is named in
[`README.md` §3](README.md).

---

## 4. What is committed with this report

* `mlperf/algoperf/closed_form_fold/` — the arm: the submission, the fold, the search spaces.
* `mlperf/algoperf/tests/test_fold_equivalence.py` + `mlperf/algoperf/tests/fixtures/fold_fixture.txt`
  — the proof that the Python arm's fold **is** the Rust `GramShard` (identical integers, identical
  solved weights).
* `webtrainer-core/tests/fold_laws.rs` — the fold's four laws as properties (proptest).
* `webtrainer-core/examples/fold_fixture.rs` — the fixture generator.
* `mlperf/mlperf-training/` — the corpus preparation, the closed-form read, the patcher, and the
  corpus manifest.
* `mlperf/algoperf/evidence/` — the AlgoPerf harness's own result files for every arm (its
  per-trial `eval_measurements.csv`, its `hparams.json`, its per-arm `_summary.csv`, its
  `time_to_targets.csv`), the harness's revision, the suite's console log, and
  `three_columns.md` / `three_columns.json` — the table above, read out of those files by
  `mlperf/algoperf/tools/summarise.py`.
* `mlperf/evidence/` — the Rust law tests' output and the Python equivalence test's output *as run
  on the box where the arm runs*.
* `mlperf/README.md` — the contract: the exact paths, the exact calls, the six harness-side defects
  with their fixes, and the boundaries.
* `Cargo.toml` and `serving/peregrine/Cargo.toml` — three pre-existing defects that stopped
  **every** `cargo` command in this repository from running at all (the missing `psyche-*` aliases,
  the second workspace root, and the sibling `Ptyktos/fold` revision that still carries
  `hashtrinity-crypto`). With them fixed, the fold's laws run **in the workspace itself**
  (`mlperf/evidence/rust_fold_laws_test.log`). The harness's `repos/webtrainer` examples are
  affected by the same three defects.

## 4a. The gate that is still red, and why

`cargo test --quiet` at the repository root (the harness's blocking gate) does not complete on
this machine. The arm's own crate passes in place — `cargo test -p webtrainer-core --offline`:
14 unit tests and 4 proptest laws, green (`mlperf/evidence/rust_fold_laws_test.log`) — and this
branch *fixes* three of the four defects that stopped cargo from loading the workspace at all
(the missing `psyche-*` aliases, the second workspace root, and the sibling `Ptyktos/fold` revision
that still carries `hashtrinity-crypto`). What is left is pre-existing and outside the arm:
`Ptyktos/bedrock` pulls `tch-rs`, whose build script needs **libtorch**, which is not installed
here ("Use a system wide install in /usr/lib/libtorch.so"), and `Ptyktos/memoryfold` — the
repository `bedrock` depends on — no longer exists at all (404 over ssh as well), so the
resolution has to come from the local cargo cache (`--offline`).

## 5. What would move the number

* **The corpus.** The Criteo 1TB workload — the one our fold fits — needs ~342 GB of download and
  ~1 TB of disk. A box with the ruleset's 2 TB of storage would let the DLRM's embedding table be
  folded in closed form, which is the case where the fold has a chance of competing with SGD on the
  *quality* column, not only on the read.
* **The hardware.** The ruleset's 4× A100 makes the 60-second MNIST budget enough for the
  reference arms to reach 0.97; on this box nobody did, so the speed column had to fall back to
  "time to each arm's own best".
* **The workload set.** OGBG (37 MB) and WMT (3 GB) are fetchable and are two of the ruleset's nine.
  Both are models whose encoder a closed-form fold cannot train, which is the finding; running them
  would turn one located boundary into three.
* **The MLPerf Training row.** A Python ≤ 3.11 environment with TensorFlow 2.15 (or a patch of the
  reference's `tf.estimator` harness onto a `tf.compat.v1.Session` loop) would let the reference
  run and give the adapted suite its own number.

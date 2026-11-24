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
| reference arms | every PyTorch submission the official repository ships: `adafactor`, `adamw`, `lamb`, `momentum`, `nadamw`, `nesterov`, `sam` |

The three columns come out of the harness's own files (`scoring_results/<arm>_summary.csv` and each
trial's `eval_measurements.csv`), read by `mlperf/algoperf/tools/summarise.py`. Nothing in the table
below was computed by us.

<!--RESULTS_TABLE-->

### 1.2 What the row says

<!--FINDING-->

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
* `mlperf/algoperf/evidence/` — the AlgoPerf harness's own result files for every arm, with the
  harness's revision.
* `mlperf/README.md` — the contract: the exact paths, the exact calls, the three harness-side
  defects with their fixes, and the boundaries.
* `Cargo.toml` — the workspace's missing `psyche-*` aliases, without which **no** `cargo` command
  in this repository runs (the harness's `repos/webtrainer` examples are affected too).

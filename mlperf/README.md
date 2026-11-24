# The training arm: what the harness must call, and where it is.

This is the arm side of the official-harness runs. The harness itself lives in
`webfold-ai/monoid-train-benchmarks` (branch `yokoszn/official-harness-runs`, PR #18) and its
scripts are `tests/run_algoperf.sh` and `tests/run_mlperf_training.sh`. This file states, exactly,
what those scripts have to call to run the arm, and what the harness has to change before the runs
can happen at all.

Nothing here reports a number. Every number in the report comes from a harness output file
(the AlgoPerf harness's own `eval_measurements.csv` / `<submission>_summary.csv` / `scores.csv`,
the MLPerf reference's own checkpoint and its own logged metric).

---

## 1. The AlgoPerf arm

### 1.1 What it is

`mlperf/algoperf/closed_form_fold/` is an **AlgoPerf submission** — the directory layout the
harness's own `algorithms/submission_checker.py` checks (`submission.py`, `__init__.py`,
`tuning_search_space.json`). It trains the workload's *fixed* model without a gradient:

1. **the lift** — the model's own first linear layer is set in closed form: either the top-`r`
   generalized eigenvectors of `(XᵀX, XᵀY)` (the solved lift), or a random projection of the same
   rank (the `REG-4` reservoir floor), or left at the harness's initialization (the control);
2. **the fold** — every batch's features and targets are folded into `(G, B, rows)`, the exact
   integer-grid Gram of `webtrainer_core::GramShard` (or the continuous `G = XᵀX`);
3. **the read** — one Cholesky of `(G/rows + λI)` solves the head, and the solution is written into
   the model's output parameters (`is_output_params`).

The Python fold is a port of the Rust one, and that is proved rather than asserted:
`mlperf/algoperf/tests/test_fold_equivalence.py` recomputes the fixture that
`cargo run --release --example fold_fixture` produced and requires the integer Gram, the integer
cross moment and the solved weights to match. The laws the fold states are properties in
`webtrainer-core/tests/fold_laws.rs` (proptest): the fold is the exact Gram of the quantized codes,
the merge is order-free, `unfold` is the exact retraction, and the solve is the ridge minimizer
(checked against an independent Gaussian elimination, not a second Cholesky).

### 1.2 The exact call

`tests/run_algoperf.sh` runs `eval "$ALGOPERF_RUNNER"` with the working directory set to the
AlgoPerf checkout. `ALGOPERF_RUNNER` must be a command that (a) puts the arm where the harness can
import it, and (b) runs the harness's own entry point.

```sh
# --- what the harness's ALGOPERF_RUNNER has to do -------------------------------
cd "$ALGOPERF"                                     # the harness's checkout
mkdir -p algorithms/closed_form_fold
cp -r "$WEBTRAINER/mlperf/algoperf/closed_form_fold/." algorithms/closed_form_fold/
#    ^ WEBTRAINER is the path to this repository (repos/webtrainer in the harness's layout).

python3 submission_runner.py \
  --submission_path=algorithms/closed_form_fold/submission.py \
  --tuning_search_space=algorithms/closed_form_fold/tuning_search_space.json \
  --workload=mnist --framework=pytorch --tuning_ruleset=external \
  --num_tuning_trials=5 \
  --experiment_dir="$ABS_RUNS" --experiment_name=closed_form_fold \
  --data_dir="$ABS_DATA" --overwrite --save_checkpoints=false --torch_compile=false
# --- then the reference arms, same flags, the harness's own search spaces -------
for arm in adamw momentum nadamw nesterov adafactor lamb sam; do
  python3 submission_runner.py \
    --submission_path=algorithms/archived_paper_baselines/$arm/pytorch/submission.py \
    --tuning_search_space=algorithms/archived_paper_baselines/$arm/tuning_search_space.json \
    --workload=mnist --framework=pytorch --tuning_ruleset=external \
    --num_tuning_trials=5 \
    --experiment_dir="$ABS_RUNS" --experiment_name="$arm" \
    --data_dir="$ABS_DATA" --overwrite --save_checkpoints=false --torch_compile=false
done
# --- then the harness's own scorer ---------------------------------------------
# The scorer reads <submission>/<study>/<workload>/<trial>/eval_measurements.csv and the runner
# writes <submission>/<workload>_<framework>/<trial>/...: one level short. Insert the study level.
for arm in closed_form_fold adamw momentum nesterov nadamw sam; do
  mkdir -p "$ABS_RUNS/$arm/study_0"
  mv "$ABS_RUNS/$arm/mnist_pytorch" "$ABS_RUNS/$arm/study_0/mnist_pytorch"
done
cd scoring && python3 score_submissions.py --submission_directory="$ABS_RUNS" \
  --output_dir="$ABS_SCORING" --compute_performance_profiles \
  --exclude_submissions=adafactor,lamb,shampoo --strict=False
```

`--exclude_submissions=adafactor,lamb,shampoo` is not a convenience: `adafactor` and `lamb` raise
`AttributeError: 'Hyperparameters' object has no attribute 'warmup_steps'` inside their own
`init_optimizer_state` under the external tuning ruleset, and `shampoo` has no PyTorch submission in
the official repository, so all three produce an empty submission directory that the scorer cannot
read. `--strict=False` is the scorer's own default for a non-official scoring pass; with
`--strict=True` the scorer enforces the held-out-workload and trial-count criteria that only the
working group's scoring applies.

Four details in that command are load-bearing and are not guesses:

* **`--num_tuning_trials=5` is the ruleset's own number**: "For every workload, 5 tuning trials are
  run" (`docs/DOCUMENTATION.md`, *Tuning trials*). Every arm gets the same budget, so the
  comparison is on the algorithm and not on the search.
* **`--tuning_ruleset=external` is the ruleset the shipped reference arms are written for** (they
  carry a `tuning_search_space.json`); the self-tuning ruleset has exactly one shipped baseline
  (`nadamw_full_budget`).
* **`--torch_compile=false` for every arm**: the arm reads the head's input through a forward
  hook, and a compiled graph is not a place to hang one. The flag is turned off for the reference
  arms too, so the speed column compares like with like.
* **`--data_dir` must be the directory the harness's own `dataset/dataset_setup.py` wrote**:
  `python3 dataset/dataset_setup.py --mnist --data_dir="$ABS_DATA"` puts MNIST in `$ABS_DATA/MNIST`,
  which is where the workload's TFDS pipeline looks for it.

**The environment the harness's own `setup.sh` does not build.** The AlgoPerf package pins
`tensorflow==2.19.0`, `tensorflow-datasets==4.9.9` and `torch==2.9.0`, and the *download* script
imports more than the workload does (`torchvision`, `tensorflow-text`, `sentencepiece`, `pydub`,
`h5py`, `scikit-image`, `datasets`, `transformers`). On a machine with network, a working
environment is:

```sh
python3 -m venv "$VENV"
"$VENV/bin/pip" install "tensorflow-cpu==2.19.0" "tensorflow-datasets==4.9.9" \
  "tensorflow-probability==0.20.0" "torch==2.9.0" "torchvision==0.24.0" \
  "tensorflow-text==2.19.0" "sentencepiece==0.2.0" "pydub==0.25.1" "h5py==3.12.0" \
  "scikit-image==0.24.0" "jraph==0.0.6.dev0" "scikit-learn==1.5.2" "absl-py==2.1.0" \
  "networkx==3.2.1" "pandas>=2.0.1" "numpy>=2.0.2" "wandb==0.21.0" "clu==0.0.12" \
  "tabulate==0.9.0" "importlib_resources" "gputil==1.4.0" "psutil==6.1.0" "docker==7.1.0" \
  "matplotlib>=3.9.2" "nltk" "requests" "tqdm" "datasets" "transformers"
# two version pins that the download script's import chain needs and that pip does not resolve
# on its own: tfds' generated protos are newer than the protobuf TF 2.19 pins.
"$VENV/bin/pip" install "tensorflow-metadata==1.16.1"
"$VENV/bin/pip" install -e "$ALGOPERF"
```

(`tensorflow-cpu` rather than `tensorflow`: the GPU build pulls ~2.5 GB of CUDA wheels that this
workload does not use. `transformers`/`datasets` are installed unpinned because the ruleset's own
pin — `transformers==4.26` — cannot build on Python 3.12; the LM workload they serve needs the
FineWeb-edu corpus, which is out of reach here anyway.)

The arm's own search space is `mlperf/algoperf/closed_form_fold/tuning_search_space.json`; the
three single-point variants (`tuning_search_space_{spectral,random,none}.json`) are the lift
ablation, each one a separate harness run.

### 1.3 What the harness has to change (six defects, each with its fix)

1. **`setup.sh` clones a repository that does not exist.**
   `https://github.com/mlcommons/AlgoPerf.git` answers *404 Repository not found*. The MLCommons
   AlgoPerf repository is **`https://github.com/mlcommons/algorithmic-efficiency.git`** (the
   README's own title is "MLCommons™ AlgoPerf: Training Algorithms Benchmark"). Until that URL is
   fixed, `repos/algoperf` does not exist and `tests/run_algoperf.sh` fails on its first line.
2. **`tests/run_algoperf.sh` globs for files the AlgoPerf harness does not write.**
   It looks for `*result*.json` and `*summary*.json`. The harness's own outputs are
   `<submission>_summary.csv`, `scores.csv` and `time_to_targets.csv` (in `scoring_results/`), and
   `metrics.jsonl` / `eval_measurements.csv` per experiment. The glob has to become
   `'*_summary.csv' 'scores.csv' 'time_to_targets.csv' '*eval_measurements.csv'`, or the script
   reports "the harness produced no result files" after a run that produced plenty.
3. **`ALGOPERF_RUNNER` is never set.** `tests/run_algoperf.sh` requires it in the environment and
   `tests/run_suite.sh` does not export it, so the check fails before the harness is even reached.
   The command in §1.2 is what has to be exported (or written into the script).
4. **The harness's runner and the harness's scorer do not compose as they stand.**
   `submission_runner.py` writes `<experiment>/<workload>_<framework>/<trial>/eval_measurements.csv`;
   `score_submissions.py` reads `<submission>/<study>/<workload>/<trial>/eval_measurements.csv` —
   one level short. The scorer fails with `KeyError: 'workload'`. The harness's own study
   orchestrator (`scoring/utils/run_workloads.py`, which produces the layout the scorer wants) is
   docker-based, so on a machine that cannot pull the official image the study level has to be
   inserted: `mkdir <experiment>/study_0 && mv <experiment>/mnist_pytorch <experiment>/study_0/`.
5. **The performance-profile step only accepts the nine base workloads.**
   `scoring/performance_profile.py` does `df[BASE_WORKLOADS]`, so a run on MNIST — a registered but
   non-base workload — produces the per-arm summaries and `time_to_targets.csv` but raises
   `KeyError: "None of [Index(['criteo1tb', ..., 'wmt'])] are in the [columns]"` on the leaderboard
   score. That is the harness's own rule, and it is why this report's speed column is the
   per-arm time-to-target and not a benchmark score.
6. **Two of the official PyTorch reference arms cannot run under the external tuning ruleset.**
   `adafactor` and `lamb` raise `AttributeError: 'Hyperparameters' object has no attribute
   'warmup_steps'` in their own `init_optimizer_state` — their search spaces define
   `warmup_factor`, not `warmup_steps`. They are excluded from the scoring with the harness's own
   `--exclude_submissions` flag, and their failure is in the run log.

### 1.4 A bug the laws caught, in our own arm

The first run of the integer-grid arm measured **0.0988** — chance level — where the continuous
Gram measured 0.79. The law
`mlperf/algoperf/tests/test_fold_equivalence.py::test_the_centered_read_predicts_like_the_continuous_read`
located it: the grid's bias was scaled by `1/s²` instead of `s` (63× on the default grid), which
collapses the read onto a constant prediction. The fix is in
`mlperf/algoperf/closed_form_fold/fold.py::IntGridFold::solve_ridge_centered`, the law is committed
with it, and the same arm now measures **0.7918**. The first measurement is in the record, not
deleted.

### 1.5 The boundaries of the AlgoPerf row

* **The corpus.** The ruleset's nine workloads are Criteo 1TB, fastMRI, ImageNet (ResNet-50 and
  ViT), LibriSpeech (Conformer and DeepSpeech), OGBG, WMT and FineWeb-edu. Of those, only **OGBG**
  (37 MB download) and **WMT** (3 GB) are fetchable inside the build box's disk; **Criteo 1TB is
  ~342 GB of download against a ~1 TB corpus** (`dataset/dataset_setup.py`'s own header) and cannot
  be fetched here at all — so the workload our fold fits best (the DLRM on Criteo) is out of reach,
  and that is stated rather than worked around. fastMRI needs a signed form, ImageNet needs
  registration, FineWeb-edu is 10 B tokens. The run that exists is on **MNIST**, which is a
  registered AlgoPerf workload (`algoperf/workloads/mnist/`, with the harness's own
  `algorithms/target_setting_algorithms/mnist/`) but is **not one of the ruleset's nine**, and
  says so in the report.
* **The hardware.** The ruleset's benchmarking hardware is 4× A100 (40 GB), 240 GB RAM, 2 TB
  storage. The build box is 8 cores, 71 GB RAM, one RTX 3060 (12 GB) and ~15 GB of free disk.
  Every number here is a number from *this* hardware, and the report says so.
* **The arms.** The ruleset's repository ships PyTorch submissions for `adafactor`, `adamw`,
  `lamb`, `momentum`, `nadamw`, `nesterov` and `sam`. It ships **Shampoo for JAX only**
  (`algorithms/archived_paper_baselines/shampoo/pytorch/` contains an `__init__.py` and no
  `submission.py`), so a Shampoo arm cannot share this framework's hardware with the arm under
  test — it is a boundary, not a row. There is **no SGD submission and no Muon submission** in the
  official repository at all; `momentum` is the SGD family the harness does ship, and it is the
  row labelled as such.
* **Submission eligibility.** We are not in an MLCommons working group. Nothing here is an official
  submission and no number here may be presented as one.

---

## 2. The MLPerf Training arm

### 2.1 What it is

`mlperf/mlperf-training/` holds the training side of the official BERT reference with our
closed-form fold in place of the SGD loop:

* `prepare_wikitext103.py` — fetches the **real** WikiText-103 archive, checks it against the
  published structure of that release (the line counts), and converts it into the input the
  reference's own `create_pretraining_data.py` consumes (one sentence per line, articles separated
  by a blank line), using the reference's own segmentation (`nltk`'s `sent_tokenize`, the call
  `cleanup_scripts/do_sentence_segmentation.py` makes). It writes a `MANIFEST.json` with the
  archive's MD5 and SHA-1 and the produced files' SHA-1s.
* `closed_form_read.py` — the closed-form masked-LM read: the fold of the head's features against
  the one-hot targets and the ridge solve that replaces the SGD update of `output_weights`. It runs
  its own self-test (the fold's laws and the solve against an independent elimination).
* `apply_closed_form_read.py` — installs the arm into the reference's own `run_pretraining.py`.

### 2.2 The exact call

```sh
# 1. the real corpus, in the reference's input format
python3 mlperf/mlperf-training/prepare_wikitext103.py --out_dir "$WIKITEXT103_DIR"

# 2. the reference's own TFRecord pipeline, on that corpus
python3 "$MLTRAIN/retired_benchmarks/bert/cleanup_scripts/create_pretraining_data.py" \
  --input_file="$WIKITEXT103_DIR/train.txt" --output_file="$TFRECORDS/part-00000" \
  --vocab_file="$BERT_VOCAB" --do_lower_case=True --max_seq_length=128 \
  --max_predictions_per_seq=20 --masked_lm_prob=0.15 --random_seed=12345 --dupe_factor=1

# 3. the reference, with the arm installed (and, for the incumbent row, without it)
python3 mlperf/mlperf-training/apply_closed_form_read.py \
  --reference_dir="$MLTRAIN/retired_benchmarks/bert" --ridge=1e-3 --solve_period=100
cd "$MLTRAIN/retired_benchmarks/bert" && python3 run_pretraining.py \
  --bert_config_file=bert_config.json --input_file="$TFRECORDS/part-*" --output_dir="$CKPT" \
  --do_train --do_eval --optimizer=adamw --learning_rate=5e-5 --num_train_steps=1000 \
  --train_batch_size=32 --max_seq_length=128 --max_predictions_per_seq=20
```

### 2.3 What the harness has to change, and what blocks the run

1. **The command in `tests/run_mlperf_training.sh` does not exist.** It runs
   `./train.py --experiment=bert_pretraining --config=bert.config`. No `train.py`, no
   `bert.config` and no `bert_pretraining` experiment exist anywhere in `mlcommons/training` at any
   recent revision; the BERT reference lives at `retired_benchmarks/bert/` (and
   `retired_benchmarks/transformer/tensorflow/bert/`), and its entry point is `run_pretraining.py`
   with `absl` flags (`--bert_config_file`, `--input_file`, `--output_dir`, `--do_train`,
   `--do_eval`, `--optimizer`, `--learning_rate`, `--num_train_steps`, `--max_seq_length`,
   `--max_predictions_per_seq`). §2.2 is the invocation of the reference that actually exists.
2. **The reference's checkpoint name.** The script checks for `$RESULT_DIR/checkpoint/model.ckpt`;
   the reference writes `model.ckpt-<step>.index` / `.data` / `.meta` inside `--output_dir`.
3. **The reference needs `tf.estimator`, and no available TensorFlow has it.** The reference is
   TensorFlow 1 (`import tensorflow.compat.v1 as tf`) and its training harness is
   `tf.estimator.Estimator`. `tf.estimator` was removed from TensorFlow in 2.16, and the
   standalone `tensorflow-estimator` 2.15 wheel does not import against TensorFlow 2.19
   (`cannot import name 'estimator_training' from 'tensorflow.python.distribute'`). The build box
   has **Python 3.12 only**, and TensorFlow 2.15 — the last release with `tf.estimator` — supports
   Python ≤ 3.11. So the reference **cannot be executed on this machine**, and the MLPerf Training
   row therefore has **no number**: it is skipped with this reason, per the harness's own
   discipline. What unblocks it is a Python ≤ 3.11 environment with TensorFlow 2.15 (or a patch of
   the reference's estimator harness onto a `tf.compat.v1.Session` loop).
4. **The corpus is not the benchmark's corpus, and the row says so.** The MLPerf Training BERT
   benchmark's corpus is `mlcommons_c4`; the v1.0 reference's own corpus is the preprocessed
   `enwiki-20200101` (~365 GB of TFRecords, downloaded from the MLCommons R2 bucket). The harness
   names `WIKITEXT103_DIR`, so the run uses the real WikiText-103 — a real, public, differently
   shaped corpus. A row measured on it is an **adapted suite under the official harness**: the model,
   the data pipeline, the metric and the evaluation are the reference's; the corpus is a labelled
   substitute; and the training algorithm is ours. It is never an official submission.

---

## 3. The repository the harness clones also has to build

`tests/run_suite.sh` runs `cargo run --release --example …` inside `repos/webtrainer`. Three
pre-existing defects in `webfold-ai/webtrainer` (main) stop that, and all three are fixed in this
branch:

* **The workspace did not load at all.** The root `Cargo.toml` carried the `webtrain-*` aliases
  but not the `psyche-*` ones that the members inherit (`psyche-core.workspace = true` and
  fifteen others), so *every* `cargo` command failed with
  `dependency.psyche-core was not found in workspace.dependencies`. The aliases are added here,
  pointing at the same paths as the `webtrain-*` ones.
* **Two workspace roots in one tree.** `serving/peregrine` is listed in the root's `members` *and*
  carried its own `[workspace]` table, which cargo refuses ("multiple workspace roots found in the
  same workspace"). The `[workspace]` table is removed from `serving/peregrine/Cargo.toml`; the
  `crates/pgn-*` crates below it each have their own `[workspace]` already, so they are neither
  members of the root's workspace nor in need of an exclusion.
* **`shared/core` inherits a package that has to be fetched.** `shared/core/Cargo.toml` has
  `hashtrinity-crypto = { path = "../../../fold/hashtrinity-crypto" }` — a sibling checkout of
  `Ptyktos/fold`. The crate exists there only **before** commit `53cac51` ("merge 4 crates into one
  hashtrinity"), so the sibling checkout has to be pinned to a revision that still carries it —
  `b874f12` does, and that is the revision to use. In the harness's layout the sibling is
  `repos/fold` (`repos/webtrainer/shared/core/../../../fold/hashtrinity-crypto` → `repos/fold/…`),
  and `setup.sh` does not clone it.

Two more environment facts the harness's own `cargo` commands depend on, both of which
`box-run` already handles and a plain shell does not: the private git dependencies
(`Ptyktos/bedrock` → `Ptyktos/memoryfold`, `Ptyktos/hashtrinity`) need the ssh agent, i.e.
`GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf
GIT_CONFIG_VALUE_0=https://github.com/ CARGO_NET_GIT_FETCH_WITH_CLI=true`, or the fetch fails with
"Repository not found"; and `Ptyktos/memoryfold` — the repository `Ptyktos/bedrock` depends on —
**no longer exists** (it answers "Repository not found" over ssh as well), so the resolution has to
come from the local cargo cache: `cargo test --offline`. With the three fixes above and the
sibling `fold` checkout pinned to `b874f12`, the root workspace loads and
`cargo test -p webtrainer-core --offline` runs the fold's laws **in the workspace itself** (14 unit
tests and the 4 proptest laws, all green: `mlperf/evidence/rust_fold_laws_test.log`).

The whole-workspace `cargo test --quiet` (the harness's own blocking gate, V3) is a different
matter, and it does **not** complete on this machine — for two more pre-existing reasons that have
nothing to do with the arm:

* `Ptyktos/bedrock` pulls `tch-rs`, whose build script needs **libtorch** ("Use a system wide
  install in /usr/lib/libtorch.so … set LIBTORCH_USE_PYTORCH=1"). There is no libtorch on this
  machine, so the build stops there with `failed to run custom build command for torch-sys`.
* the whole-workspace build needs ~5 GB of disk, and this machine had 9 GB free at the time.

What is reported is what was run, and where: the arm's own crate passes in place
(`cargo test -p webtrainer-core --offline` → 14 unit tests + 4 proptest laws, green), and the
workspace-wide gate is red for the reasons above. Neither is caused by this branch — the branch
*fixes* three of the four defects that stopped cargo from loading the workspace at all.

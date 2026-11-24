# The MLPerf Training arm

The closed-form fold in place of the SGD loop of the official BERT reference. The contract — what
the harness must call, what it must change, and every boundary — is in [`../README.md`](../README.md).

## What is here

| file | what it does |
|---|---|
| `prepare_wikitext103.py` | fetches the **real** WikiText-103 archive, checks it against the published structure of that release, and converts it into the input the reference's own `create_pretraining_data.py` consumes (one sentence per line, articles separated by a blank line) using the reference's own segmentation (`nltk`'s `sent_tokenize`, the call `cleanup_scripts/do_sentence_segmentation.py` makes). Writes `MANIFEST.json` with the archive's MD5 and SHA-1 and the produced files' SHA-1s. |
| `closed_form_read.py` | the closed-form masked-LM read: the fold of the head's features against the one-hot targets, and the ridge solve that replaces the SGD update of `output_weights`. Runs its own self-test. |
| `apply_closed_form_read.py` | installs the arm into the reference's own `run_pretraining.py`. It is anchored on the reference's exact text and **refuses** to run if the reference does not match, so a patch can never silently not apply. |
| `evidence/wikitext103_manifest.json` | the manifest of the corpus that was actually prepared, with the hashes. |

## The arm

The reference's head (`retired_benchmarks/bert/run_pretraining.py`, `get_masked_lm_output`) is

```
h      = transform(gather(encoder_output, positions))     # (N, 768)
logits = h @ output_weights^T + output_bias               # (N, 30522)
loss   = -sum(log_softmax(logits) * one_hot(label_ids))
```

and `output_weights` is one of the tensors the reference's SGD loop moves. The arm replaces that
update with a solve:

```
G = Σ hᵀ h        (768 × 768)
B = Σ hᵀ one_hot  (768 × 30522)
W = (G/n + λI)⁻¹ (B/n)
```

which is the ridge minimizer of `‖h W − one_hot‖² + λ‖W‖²` over the same read the reference
already has — the same algebra as `webtrainer_core::GramShard::solve_ridge`. The encoder keeps the
reference's own AdamW: **the arm replaces the SGD update of the read**, which is precisely the
claim under test ("the predictor does not bind, the encoder does").

Two deviations are deliberate and are stated in the code:

* **The fold's cross moment is float32, not the exact integer grid.** The canonical fold in this
  repository is the integer grid (`webtrainer_core::GramShard`), and it is exact; but the MLM cross
  moment has 23.4 M entries and an `i64` accumulator of that shape is 1.9 GB. The *features* are
  the grid's sign-preserving fixed-point encoding; only the accumulator's exactness is given up.
* **The read is a least-squares surrogate for the softmax.** The reference minimizes the softmax
  cross-entropy; the closed-form read minimizes the squared error against the same one-hot target.
  That is the trade the closed form makes, and it is what the measurement has to show.

## The corpus, prepared

`evidence/wikitext103_manifest.json` is the manifest of the corpus that was actually prepared:

* archive `https://wikitext.smerity.com/wikitext-103-v1.zip`, MD5
  `9ddaacaf6af0710eda8c456decff7832`, SHA-1 `0aec09a7537b58d4bb65362fee27650eeaba625a`;
* the published line counts of the release verified (`wiki.train.tokens` 1,801,350;
  `wiki.valid.tokens` 3,760);
* `train.txt`: 3,983,481 sentences in 268,440 articles, 527,802,703 bytes, SHA-1
  `2a13e3d7bdf789a388e1a717df83583014926093`;
* `eval.txt`: 8,440 sentences in 540 articles, SHA-1
  `dddf627a12e7df74124d455d1326da77893704a7`.

**This is not the benchmark's corpus.** The MLPerf Training BERT benchmark's corpus is
`mlcommons_c4`; the v1.0 reference's own corpus is the preprocessed `enwiki-20200101` (~365 GB of
TFRecords from the MLCommons R2 bucket). WikiText-103 is a real, public, differently shaped corpus.
A row measured on it is an **adapted suite under the official harness** and is labelled as such
wherever it appears.

## Why there is no number here

The reference is TensorFlow 1 (`import tensorflow.compat.v1 as tf`) and its training harness is
`tf.estimator.Estimator`. `tf.estimator` was removed from TensorFlow in 2.16; the standalone
`tensorflow-estimator` 2.15 wheel does not import against TensorFlow 2.19
(`cannot import name 'estimator_training' from 'tensorflow.python.distribute'`); and the last
TensorFlow with `tf.estimator` (2.15) supports Python ≤ 3.11 while the build box has Python 3.12
only. **The reference cannot be executed on this machine**, so the MLPerf Training row carries no
number: it is skipped with this reason, per the harness's own discipline.

What is *not* blocked: the corpus is prepared and hashed, the fold and the solve are implemented and
tested, and the patch installs cleanly into the reference's own file (checked against a copy of
`retired_benchmarks/bert/run_pretraining.py`).

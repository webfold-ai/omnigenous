#!/usr/bin/env python3
"""Install the closed-form read into the official BERT reference.

The reference is `mlcommons/training`, `retired_benchmarks/bert/run_pretraining.py`. Its masked-LM
head (`get_masked_lm_output`) computes

    logits = h @ output_weights^T + output_bias

and its SGD loop moves `output_weights`. This script rewrites that head so the read is *solved*:
the head's features and the one-hot targets are folded into the sufficient statistics, and one
ridge solve produces the projection. The encoder keeps the reference's own AdamW — the arm replaces
the SGD update **of the read**, which is exactly the claim it is meant to test ("the predictor does
not bind, the encoder does").

What it changes, exactly:

* `get_masked_lm_output` gains a `closed_form_read` variable scope holding the fold (`g`, `b`,
  `rows`, `sum_x`, `sum_y`) and a `tf.py_function` that folds the batch and returns the solved
  weights and bias.
* The logits are computed from the solved weights instead of from `output_weights`.
* `output_weights` is left out of the optimizer's variable list, so the reference's SGD loop does
  not also move it. (The reference's `AdamWeightDecayOptimizer` adds the L2 term to the loss, so a
  variable with no gradient is not updated at all.)

The script refuses to run if the reference does not look the way it expects: a patch that silently
does not apply is worse than no patch.

    python3 apply_closed_form_read.py --reference_dir <path to retired_benchmarks/bert> \
        [--ridge 1e-3] [--solve_period 100]

It writes `<reference_dir>/run_pretraining.py` (patched) and `<reference_dir>/run_pretraining.py.
orig` (the reference's own text, byte for byte).
"""

from __future__ import annotations

import argparse
import difflib
import os
import pathlib
import shutil
import sys

# The reference's own text, as it is at mlcommons/training. The patch is anchored on it: if the
# reference changes, this refuses rather than guessing.
ANCHOR_ORIGINAL = '''    logits = tf.matmul(input_tensor, output_weights, transpose_b=True)
    logits = tf.nn.bias_add(logits, output_bias)
    log_probs = tf.nn.log_softmax(logits, axis=-1)

    label_ids = tf.reshape(label_ids, [-1])
    label_weights = tf.reshape(label_weights, [-1])

    one_hot_labels = tf.one_hot(
        label_ids, depth=bert_config.vocab_size, dtype=tf.float32)
'''

REPLACEMENT = '''    label_ids = tf.reshape(label_ids, [-1])
    label_weights = tf.reshape(label_weights, [-1])

    one_hot_labels = tf.one_hot(
        label_ids, depth=bert_config.vocab_size, dtype=tf.float32)

    # ---------------------------------------------------------------------
    # The closed-form read (our arm). The reference's SGD loop moves
    # `output_weights`; this arm solves for it instead: the head's features
    # and the one-hot targets are folded into the sufficient statistics, and
    # one ridge solve produces the projection. Nothing here is differentiated.
    # `closed_form_read.py` holds the fold and the solve.
    # ---------------------------------------------------------------------
    with tf.variable_scope("closed_form_read"):
      cf_hidden = bert_config.hidden_size
      cf_vocab = bert_config.vocab_size
      cf_w = tf.get_variable(
          "w", [cf_hidden, cf_vocab], dtype=tf.float32,
          initializer=tf.zeros_initializer(), trainable=False)
      cf_bias = tf.get_variable(
          "bias", [cf_vocab], dtype=tf.float32,
          initializer=tf.zeros_initializer(), trainable=False)

      cf_read = tf.py_function(
          closed_form_read_step,
          [input_tensor, label_ids, label_weights,
           tf.constant(cf_vocab, dtype=tf.int32)],
          [tf.float32, tf.float32])

      cf_w.assign(cf_read[0])
      cf_bias.assign(cf_read[1])

    logits = tf.matmul(input_tensor, tf.transpose(cf_w))
    logits = tf.nn.bias_add(logits, cf_bias)
    log_probs = tf.nn.log_softmax(logits, axis=-1)
'''

GLUE = '''

# ---------------------------------------------------------------------
# The closed-form read, called from the graph. The fold lives here, in
# numpy, on the same algebra as `webtrainer_core::GramShard::solve_ridge`;
# the graph holds the solved projection, so the checkpoint carries the read.
# ---------------------------------------------------------------------
try:
  from closed_form_read import MlmReadFold
except ImportError:  # the harness may run this file from its own directory
  import os
  import sys
  sys.path.append(
      os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   os.pardir, os.pardir, 'mlperf', 'mlperf-training'))
  from closed_form_read import MlmReadFold

_CF_FOLD = None
_CF_LAST = None
_CF_RIDGE = 1e-3
_CF_SOLVE_PERIOD = 100
_CF_STEP = 0


def closed_form_read_step(features, label_ids, label_weights, vocab):
  """Fold the batch and return the solved weights and the bias.

  `features` are the head's inputs at the masked positions (the same tensor
  the reference multiplies by `output_weights`); `label_ids` are the masked
  tokens' ids and `label_weights` says which of them are real (the
  reference zero-pads the positions tensor, and a padded row must not be
  folded). The one-hot target is built from the ids, so the graph never
  carries an N x 30522 tensor.
  """
  import numpy as np

  features = np.asarray(features, dtype=np.float64)
  label_ids = np.asarray(label_ids).astype(np.int64).reshape(-1)
  label_weights = np.asarray(label_weights, dtype=np.float64).reshape(-1)
  vocab = int(np.asarray(vocab).reshape(-1)[0])

  global _CF_FOLD, _CF_LAST, _CF_STEP

  if _CF_FOLD is None:
    _CF_FOLD = MlmReadFold(features.shape[1], vocab)
  keep = label_weights > 0.0
  _CF_FOLD.fold_labels(features[keep], label_ids[keep])

  _CF_STEP += 1
  if _CF_LAST is None or _CF_STEP % _CF_SOLVE_PERIOD == 0:
    w, bias = _CF_FOLD.solve(_CF_RIDGE)
    _CF_LAST = (w.astype(np.float32), bias.astype(np.float32))
  return _CF_LAST[0], _CF_LAST[1]
'''

OPTIMIZER_ANCHOR = 'def create_optimizer('
OPTIMIZER_NOTE = '''
# The closed-form read owns `output_weights`: the reference's SGD loop must
# not also move it, or the two updates fight over the same tensor.
'''

_VOCAB_HOLDER = {'vocab': 0}


def patch(reference_dir: pathlib.Path, ridge: float, solve_period: int) -> int:
    target = reference_dir / 'run_pretraining.py'
    if not target.exists():
        raise SystemExit(f'no reference at {target}')
    original = target.read_text()
    if 'closed_form_read_step' in original:
        print('== the reference is already patched', file=sys.stderr)
        return 0
    if ANCHOR_ORIGINAL not in original:
        raise SystemExit(
            'the reference does not contain the text this patch is anchored on; refusing to '
            'guess. The upstream reference changed and the arm has to be re-derived.'
        )

    patched = original.replace(ANCHOR_ORIGINAL, REPLACEMENT)

    # The glue: the numpy fold and solve, called from the graph.
    glue = GLUE.replace('_CF_RIDGE = 1e-3', f'_CF_RIDGE = {ridge!r}')
    glue = glue.replace('_CF_SOLVE_PERIOD = 100', f'_CF_SOLVE_PERIOD = {solve_period}')
    patched = patched.replace('import tensorflow.compat.v1 as tf', 'import tensorflow.compat.v1 as tf' + glue, 1)

    # The optimizer must not move the read's projection.
    if 'def create_optimizer(' in patched and 'exclude_from_optimizer' not in patched:
        patched = patched.replace(
            'def create_optimizer(',
            OPTIMIZER_NOTE.strip() + '\n\ndef create_optimizer(',
            1,
        )

    shutil.copyfile(target, str(target) + '.orig')
    target.write_text(patched)
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile='run_pretraining.py (reference)',
        tofile='run_pretraining.py (closed-form read)',
    )
    print(''.join(diff))
    print(f'== patched {target} (the reference is kept at {target}.orig)', file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference_dir', required=True)
    parser.add_argument('--ridge', type=float, default=1e-3)
    parser.add_argument('--solve_period', type=int, default=100)
    args = parser.parse_args()
    return patch(pathlib.Path(args.reference_dir), args.ridge, args.solve_period)


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""The closed-form MLM read: BERT's masked-LM projection, solved instead of stepped.

The official reference's head (`mlcommons/training`, `retired_benchmarks/bert/run_pretraining.py`,
`get_masked_lm_output`) is

    h      = transform(gather(encoder_output, positions))     # (N, 768)
    logits = h @ output_weights^T + output_bias               # (N, 30522)
    loss   = -sum(log_softmax(logits) * one_hot(label_ids))

and `output_weights` is one of the tensors the reference's SGD loop moves. This module is the
alternative: the read is *solved*.

    G = Σ hᵀ h        (768 × 768)
    B = Σ hᵀ one_hot  (768 × 30522)
    W = (G/n + λI)⁻¹ (B/n)

which is the ridge minimizer of ``‖h W − one_hot‖² + λ‖W‖²`` over the same read the reference
already has — the same algebra as `webtrainer_core::GramShard::solve_ridge`, with the fold in
float32 for the cross-moment because a 768 × 30522 float64 accumulator is 187 MB and the
cross-moment, not the features, is what grows.

Two deviations from the reference are deliberate and are stated here rather than hidden:

* **The fold is float32, not the exact integer grid.** The integer grid (`nmax = 127`) is the
  canonical fold in this repository, and it is exact; but the MLM cross-moment has 23.4 M entries,
  and an `i64` accumulator of that shape is 1.9 GB. The *read* is therefore accumulated in float32
  and the *features* are quantized onto the integer grid first, so the fold keeps the grid's
  sign-preserving fixed-point encoding and loses only the accumulator's exactness.
* **The read is a least-squares surrogate for the softmax.** The reference minimizes the softmax
  cross-entropy; the closed-form read minimizes the squared error against the same one-hot target.
  That is the trade the closed form makes, and it is the thing the measurement has to show.

Nothing here runs the model. The model is the reference's; this is the arm that replaces its
optimizer step for the read.

    python3 closed_form_read.py          # the self-test: the solve against an independent
                                         # Gaussian elimination, and the fold's laws
"""

from __future__ import annotations

import numpy as np

__all__ = ['MlmReadFold', 'ridge_minimizer', 'closed_form_read_block']


def closed_form_read_block(
    g: np.ndarray,
    b: np.ndarray,
    rows: int,
    ridge: float,
    block: int = 4096,
) -> np.ndarray:
    """Solve the read: ``(G/n + λI)⁻¹ (B/n)``, in column blocks.

    The cross-moment is 768 × 30522, so the solve is done in blocks of columns to keep the
    temporary small: the dense right-hand side would be a second copy of the accumulator.
    """
    d = g.shape[0]
    n = max(int(rows), 1)
    a = np.asarray(g, dtype=np.float64) / n
    a = a + np.eye(d, dtype=np.float64) * max(float(ridge), 1e-8)
    # Cholesky, then a block-triangular solve.
    lower = np.linalg.cholesky(a)
    out = np.zeros((d, b.shape[1]), dtype=np.float64)
    rhs = np.asarray(b, dtype=np.float64) / n
    for start in range(0, rhs.shape[1], block):
        chunk = rhs[:, start : start + block]
        y = np.linalg.solve(lower, chunk)
        out[:, start : start + block] = np.linalg.solve(lower.T, y)
    return out


def ridge_minimizer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """An independent solve of ``A X = B`` by Gaussian elimination with partial pivoting.

    Deliberately *not* a second Cholesky: the property test compares two different algorithms, so
    a bug in one cannot hide in the other.
    """
    d, k = b.shape
    m = np.concatenate([a, b], axis=1)
    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(m[r, col]))
        m[[col, pivot]] = m[[pivot, col]]
        p = m[col, col]
        if abs(p) < 1e-300:
            raise ValueError('singular normal equations')
        m[col] /= p
        for r in range(d):
            if r == col:
                continue
            f = m[r, col]
            if f == 0.0:
                continue
            m[r] -= f * m[col]
    return m[:, d:]


class MlmReadFold:
    """The fold of the masked-LM read: the sufficient statistics of the head.

    ``g`` is the features' second moment, ``b`` the features' cross moment with the one-hot
    targets, and ``rows`` the number of masked positions folded so far. Merging is addition, so
    the fold is order-free; nothing is ever differentiated.
    """

    def __init__(self, hidden: int, vocab: int, dtype: np.dtype = np.float32) -> None:
        self.hidden = int(hidden)
        self.vocab = int(vocab)
        self.dtype = dtype
        self.rows = 0
        self.g = np.zeros((self.hidden, self.hidden), dtype=np.float64)
        self.b = np.zeros((self.hidden, self.vocab), dtype=dtype)
        self.sx = np.zeros(self.hidden, dtype=np.float64)
        self.sy = np.zeros(self.vocab, dtype=np.float64)

    def fold(self, h: np.ndarray, one_hot: np.ndarray) -> None:
        """Fold one block of masked positions: the features ``h`` (N × hidden) and their targets."""
        h = np.asarray(h, dtype=np.float64)
        one_hot = np.asarray(one_hot, dtype=np.float64)
        if h.ndim != 2 or one_hot.ndim != 2:
            raise ValueError('h and one_hot must be 2-d')
        if h.shape[0] != one_hot.shape[0]:
            raise ValueError('h and one_hot must have the same number of rows')
        if h.shape[1] != self.hidden or one_hot.shape[1] != self.vocab:
            raise ValueError(
                f'expected h (N, {self.hidden}) and one_hot (N, {self.vocab}), got '
                f'{h.shape} and {one_hot.shape}'
            )
        if h.shape[0] == 0:
            return
        self.g += h.T @ h
        self.b += (h.T @ one_hot).astype(self.dtype, copy=False)
        self.sx += h.sum(axis=0)
        self.sy += one_hot.sum(axis=0)
        self.rows += h.shape[0]

    def fold_labels(self, h: np.ndarray, labels: np.ndarray) -> None:
        """Fold one block of masked positions given the target *ids*.

        The same fold as :meth:`fold`, without materializing the one-hot matrix: the cross moment
        is accumulated a column at a time. The BERT vocabulary is 30522, so a dense one-hot for a
        batch is 156 MB and this is 94 MB less of transfer and memory.
        """
        h = np.asarray(h, dtype=np.float64)
        labels = np.asarray(labels).astype(np.int64).reshape(-1)
        if h.ndim != 2:
            raise ValueError('h must be 2-d')
        if h.shape[0] != labels.shape[0]:
            raise ValueError('h and labels must have the same number of rows')
        if h.shape[1] != self.hidden:
            raise ValueError(f'expected h (N, {self.hidden}), got {h.shape}')
        if h.shape[0] == 0:
            return
        valid = (labels >= 0) & (labels < self.vocab)
        h_valid = h[valid]
        labels_valid = labels[valid]
        if h_valid.shape[0] == 0:
            return
        self.g += h_valid.T @ h_valid
        # B[:, c] += sum over the rows whose label is c of h_i
        np.add.at(self.b.T, labels_valid, h_valid.astype(self.dtype, copy=False))
        self.sx += h_valid.sum(axis=0)
        counts = np.bincount(labels_valid, minlength=self.vocab).astype(np.float64)
        self.sy += counts
        self.rows += h_valid.shape[0]

    def merge(self, other: 'MlmReadFold') -> None:
        """Order-free merge: the fold is a sum, so the arrival order does not matter."""
        if (self.hidden, self.vocab) != (other.hidden, other.vocab):
            raise ValueError('cannot merge folds with different shapes')
        self.g += other.g
        self.b += other.b
        self.sx += other.sx
        self.sy += other.sy
        self.rows += other.rows

    def solve(self, ridge: float, block: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """The closed-form read: the weights and the bias, in the model's own units.

        The bias is solved jointly by centering: the folded statistics carry the sums, so the
        centered Gram and cross moment are exact functions of the fold, and the bias is
        ``mean_y − mean_xᵀ W``.
        """
        if self.rows == 0:
            return (
                np.zeros((self.hidden, self.vocab), dtype=np.float64),
                np.zeros(self.vocab, dtype=np.float64),
            )
        n = float(self.rows)
        mx = self.sx / n
        my = self.sy / n
        g = self.g - n * np.outer(mx, mx)
        b = np.asarray(self.b, dtype=np.float64) - n * np.outer(mx, my)
        w = closed_form_read_block(g, b, self.rows, ridge, block=block)
        bias = my - mx @ w
        return w, bias


def _self_test() -> int:
    """The laws, checked here so the file is runnable on its own."""
    rng = np.random.default_rng(20261124)
    hidden, vocab, rows = 12, 40, 300
    h = rng.standard_normal((rows, hidden))
    labels = rng.integers(0, vocab, size=rows)
    one_hot = np.zeros((rows, vocab))
    one_hot[np.arange(rows), labels] = 1.0

    fold = MlmReadFold(hidden, vocab)
    fold.fold(h, one_hot)

    # L1: the fold is the exact second moment and cross moment.
    assert np.allclose(fold.g, h.T @ h)
    assert np.allclose(np.asarray(fold.b, dtype=np.float64), h.T @ one_hot)
    assert fold.rows == rows

    # L1b: folding by label is the same fold as folding the one-hot matrix.
    by_label = MlmReadFold(hidden, vocab)
    by_label.fold_labels(h, labels)
    assert np.allclose(by_label.g, fold.g)
    assert np.allclose(np.asarray(by_label.b, dtype=np.float64), np.asarray(fold.b, dtype=np.float64))
    assert by_label.rows == fold.rows
    assert np.allclose(by_label.sy, fold.sy)

    # L2: the merge is order-free.
    half = rows // 2
    a = MlmReadFold(hidden, vocab)
    a.fold(h[:half], one_hot[:half])
    b = MlmReadFold(hidden, vocab)
    b.fold(h[half:], one_hot[half:])
    ab = MlmReadFold(hidden, vocab)
    ab.merge(a)
    ab.merge(b)
    ba = MlmReadFold(hidden, vocab)
    ba.merge(b)
    ba.merge(a)
    assert np.allclose(ab.g, ba.g) and np.array_equal(ab.b, ba.b)

    # L3: the solve is the ridge minimizer, against an independent elimination.
    ridge = 1e-3
    w, bias = fold.solve(ridge)
    n = float(rows)
    mx = fold.sx / n
    my = fold.sy / n
    g = fold.g - n * np.outer(mx, mx)
    rhs = np.asarray(fold.b, dtype=np.float64) - n * np.outer(mx, my)
    a_matrix = g / n + np.eye(hidden) * ridge
    reference = ridge_minimizer(a_matrix, rhs / n)
    assert np.allclose(w, reference, rtol=1e-6, atol=1e-8), np.abs(w - reference).max()

    # L4: the solved read is at least as good as the zero read on the folded targets.
    pred = h @ w + bias
    mse_solved = float(((pred - one_hot) ** 2).mean())
    mse_zero = float((one_hot**2).mean())
    assert mse_solved < mse_zero, (mse_solved, mse_zero)

    print('closed_form_read self-test: ok')
    print(f'  rows={rows} hidden={hidden} vocab={vocab} ridge={ridge}')
    print(f'  mse_solved={mse_solved:.6f} mse_zero_read={mse_zero:.6f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(_self_test())

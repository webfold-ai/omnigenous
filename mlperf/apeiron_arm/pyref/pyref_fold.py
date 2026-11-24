"""The closed-form fold, in the language the official AlgoPerf harness speaks.

The AlgoPerf submission API is Python, so the arm under test is Python — but it must be *the same
fold* as the Rust one in this repository, not a lookalike. This module is a faithful port of
``webtrainer_core::GramShard`` (``webtrainer-core/src/lib.rs``):

| here                          | there                                        |
|-------------------------------|----------------------------------------------|
| :func:`q_code`                | ``webtrainer_core::q_code``                  |
| :class:`IntGridFold`          | ``webtrainer_core::GramShard``               |
| :meth:`IntGridFold.fold_rows` | ``GramShard::from_direct_int_grid``          |
| :meth:`IntGridFold.merge`     | ``GramShard::merge`` (order-free monoid)     |
| :meth:`IntGridFold.unfold`    | ``GramShard::unfold` (exact retraction)      |
| :meth:`IntGridFold.solve_ridge` | ``GramShard::solve_ridge`` (Cholesky)      |
| :class:`FloatGramFold`        | the continuous Gram (``G = XᵀX``) of the same algebra |

The equivalence is not asserted by comment: ``mlperf/algoperf/tests/test_fold_equivalence.py``
recomputes one fixture produced by ``cargo run --example fold_fixture`` and requires the integers
and the solved weights to match exactly.

Two folds are provided, and the difference is the *read*:

* :class:`IntGridFold` — the canonical one. The features and the targets are quantized onto the
  fixed integer grid, and the Gram is accumulated in exact ``i64``. It is the monoid: shards merge
  in any order, bit-identically, and a shard can be retracted in ``O(d²)``.
* :class:`FloatGramFold` — the continuous control. ``G = XᵀX`` in ``float64`` with no lossy
  bottleneck on the way in. It exists so the integer grid's cost is a *measurement* rather than an
  assumption.

The *lift* (how the model's own first layer is set) is a separate, continuous solve:
:func:`spectral_directions` returns the top-``r`` generalized eigenvectors of the pair
``(XᵀX, XᵀY)`` — the closed-form, gradient-free solution of the reduced-rank regression. That is
the "solved lift" face of the atlas pattern: the representation is fitted to the data's own
geometry in one pass, and no gradient is ever taken.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    'IntGridFold',
    'FloatGramFold',
    'q_code',
    'spectral_directions',
    'cholesky_solve',
]


def q_code(v: float, inv_scale: float, nmax: int) -> int:
    """Quantize one value to the signed integer grid — a port of ``webtrainer_core::q_code``.

    Magnitude is round-clamped to ``[0, nmax]``, the sign is carried separately. Rust's
    ``f64::round`` rounds halves away from zero; Python's builtin ``round`` rounds halves to even,
    so the rounding is spelled out here rather than delegated.
    """
    m = v * inv_scale
    m = abs(m)
    r = int(m + 0.5)  # half away from zero, for m >= 0
    if r <= 0:
        r = 0
    elif r > nmax:
        r = nmax
    return r if v >= 0.0 else -r


def cholesky_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``A X = B`` for a symmetric positive definite ``A`` by Cholesky.

    ``a`` is ``(d, d)``, ``b`` is ``(d, k)``; the result is ``(d, k)``. Mirrors the Cholesky in
    ``GramShard::solve_ridge`` (no pivoting, no regularization of its own).
    """
    d = a.shape[0]
    lower = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            s = a[i, j]
            for p in range(j):
                s -= lower[i, p] * lower[j, p]
            if i == j:
                lower[i, j] = np.sqrt(max(s, 1e-12))
            else:
                lower[i, j] = s / lower[j, j]
    # Forward then back substitution, column by column.
    x = np.zeros_like(b)
    for col in range(b.shape[1]):
        y = np.zeros(d, dtype=np.float64)
        for i in range(d):
            s = b[i, col]
            for p in range(i):
                s -= lower[i, p] * y[p]
            y[i] = s / lower[i, i]
        for i in range(d - 1, -1, -1):
            s = y[i]
            for p in range(i + 1, d):
                s -= lower[p, i] * x[p, col]
            x[i, col] = s / lower[i, i]
    return x


class IntGridFold:
    """The exact integer-grid Gram fold — ``webtrainer_core::GramShard`` in Python.

    ``g`` is ``X_qᵀ X_q`` and ``b`` is ``X_qᵀ Y_q``, accumulated in exact ``i64`` on the fixed grid
    ``[-nmax, nmax]``. ``merge`` is the order-free monoid; ``unfold`` is its exact group inverse.
    """

    def __init__(self, d: int, out_dim: int, nmax: int = 127) -> None:
        self.d = int(d)
        self.out_dim = int(out_dim)
        self.nmax = int(nmax)
        self.rows = 0
        self.g = np.zeros((self.d, self.d), dtype=np.int64)
        self.b = np.zeros((self.d, self.out_dim), dtype=np.int64)
        # Sums of the quantized codes. `GramShard` does not carry them (its solve is uncentered);
        # the arm needs them to center the read, so they live here, in the same exact integers.
        self.sx = np.zeros(self.d, dtype=np.int64)
        self.sy = np.zeros(self.out_dim, dtype=np.int64)

    @property
    def scale(self) -> float:
        """The grid's step: ``x ≈ x_q · (16 / nmax)``."""
        return 16.0 / float(self.nmax)

    def fold_rows(self, x: np.ndarray, y: np.ndarray) -> None:
        """Fold a block of rows ``x`` (``rows × d``) and ``y`` (``rows × out_dim``)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError('x and y must be 2-d')
        rows = x.shape[0]
        if x.shape[1] != self.d or y.shape[1] != self.out_dim:
            raise ValueError(
                f'expected x ({rows}, {self.d}) and y ({rows}, {self.out_dim})'
            )
        if rows == 0:
            return
        inv_scale = float(self.nmax) / 16.0
        xq = np.floor(np.abs(x) * inv_scale + 0.5).astype(np.int64)
        np.clip(xq, 0, self.nmax, out=xq)
        xq = np.where(x >= 0.0, xq, -xq)
        yq = np.floor(np.abs(y) * inv_scale + 0.5).astype(np.int64)
        np.clip(yq, 0, self.nmax, out=yq)
        yq = np.where(y >= 0.0, yq, -yq)
        self.g += xq.T @ xq
        self.b += xq.T @ yq
        self.sx += xq.sum(axis=0)
        self.sy += yq.sum(axis=0)
        self.rows += rows

    def merge(self, other: 'IntGridFold') -> None:
        """Order-free monoid merge — exact ``i64`` addition, bit-identical in any order."""
        if (self.d, self.out_dim, self.nmax) != (other.d, other.out_dim, other.nmax):
            raise ValueError('cannot merge folds with different shapes')
        self.g += other.g
        self.b += other.b
        self.sx += other.sx
        self.sy += other.sy
        self.rows += other.rows

    def unfold(self, other: 'IntGridFold') -> None:
        """The group inverse of :meth:`merge` — retract a shard in ``O(d²)``."""
        if (self.d, self.out_dim, self.nmax) != (other.d, other.out_dim, other.nmax):
            raise ValueError('cannot unfold a fold with a different shape')
        self.g -= other.g
        self.b -= other.b
        self.sx -= other.sx
        self.sy -= other.sy
        self.rows -= other.rows

    def _normal_equations(self, lam: float, centered: bool):
        """Build ``(A, B)`` of the ridge normal equations, in the grid's own units."""
        n = max(self.rows, 1)
        scale = float(n) * float(self.nmax) ** 2
        if centered and self.rows > 0:
            mx = self.sx.astype(np.float64) / n
            my = self.sy.astype(np.float64) / n
            g = self.g.astype(np.float64) - n * np.outer(mx, mx)
            b = self.b.astype(np.float64) - n * np.outer(mx, my)
        else:
            g = self.g.astype(np.float64)
            b = self.b.astype(np.float64)
        a = g / scale
        a = a + np.eye(self.d) * max(lam, 1e-8)
        return a, b / scale, (mx, my) if centered and self.rows > 0 else (None, None)

    def solve_ridge(self, lam: float) -> np.ndarray:
        """``(G/rows + λI)⁻¹ (B/rows)`` — the uncentered solve, identical to the Rust one."""
        a, b, _ = self._normal_equations(lam, centered=False)
        return cholesky_solve(a, b)

    def solve_ridge_centered(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        """The centered solve: ``(W, bias)`` with the bias in the *model's* units.

        The weights are invariant to the grid's scale — the features and the targets carry the same
        factor and it cancels in the ratio — but the bias is not, and the direction of the
        correction matters:

            x_q = x / s,  y_q = y / s,  s = 16 / nmax
            y_q = x_qᵀ W + b_q   =>   y = xᵀ W + s · b_q

        so the model's bias is ``s · b_q``, **not** ``b_q / s``. Getting that backwards scales the
        bias by ``1/s²`` (63x on the default grid) and collapses the read onto a constant
        prediction — which is exactly what the arm measured before the law below caught it.
        """
        a, b, (mx, my) = self._normal_equations(lam, centered=True)
        w = cholesky_solve(a, b)
        if mx is None:
            return w, np.zeros(self.out_dim, dtype=np.float64)
        bias_q = my - mx @ w
        return w, bias_q * self.scale


class FloatGramFold:
    """The continuous control: ``G = XᵀX`` and ``B = XᵀY`` in ``float64``.

    No quantization on the way in — the point of the control is to make the integer grid's cost a
    measurement rather than an assumption.
    """

    def __init__(self, d: int, out_dim: int) -> None:
        self.d = int(d)
        self.out_dim = int(out_dim)
        self.rows = 0
        self.g = np.zeros((self.d, self.d), dtype=np.float64)
        self.b = np.zeros((self.d, self.out_dim), dtype=np.float64)
        self.sx = np.zeros(self.d, dtype=np.float64)
        self.sy = np.zeros(self.out_dim, dtype=np.float64)

    def fold_rows(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rows = x.shape[0]
        if rows == 0:
            return
        self.g += x.T @ x
        self.b += x.T @ y
        self.sx += x.sum(axis=0)
        self.sy += y.sum(axis=0)
        self.rows += rows

    def merge(self, other: 'FloatGramFold') -> None:
        self.g += other.g
        self.b += other.b
        self.sx += other.sx
        self.sy += other.sy
        self.rows += other.rows

    def unfold(self, other: 'FloatGramFold') -> None:
        self.g -= other.g
        self.b -= other.b
        self.sx -= other.sx
        self.sy -= other.sy
        self.rows -= other.rows

    def solve_ridge(self, lam: float) -> np.ndarray:
        n = max(self.rows, 1)
        a = self.g / n + np.eye(self.d) * max(lam, 1e-8)
        return cholesky_solve(a, self.b / n)

    def solve_ridge_centered(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        n = max(self.rows, 1)
        if self.rows == 0:
            return self.solve_ridge(lam), np.zeros(self.out_dim, dtype=np.float64)
        mx = self.sx / n
        my = self.sy / n
        g = self.g - n * np.outer(mx, mx)
        b = self.b - n * np.outer(mx, my)
        a = g / n + np.eye(self.d) * max(lam, 1e-8)
        w = cholesky_solve(a, b / n)
        return w, my - mx @ w


def spectral_directions(
    m: np.ndarray,
    c: np.ndarray,
    r: int,
    ridge: float = 1e-6,
) -> np.ndarray:
    """The closed-form lift: the top-``r`` generalized eigenvectors of ``(XᵀX, XᵀY)``.

    ``m`` is the input's second moment (``d_in × d_in``), ``c`` the input's cross moment with the
    targets (``d_in × k``). The returned directions (``d_in × r``) maximize the cross-moment
    captured by an ``r``-dimensional *linear* projection of the input — the reduced-rank
    regression solution, in closed form, with no gradient and no iteration over a learning rate.

    This is the "solved" face of the atlas pattern: the representation is fitted to the data's own
    geometry in one pass. A random projection of the same rank is the reservoir floor
    (``REG-4``), and the two are measured against each other, not assumed.
    """
    m = np.asarray(m, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    d_in = m.shape[0]
    r = int(min(r, d_in))
    if r <= 0:
        return np.zeros((d_in, 0), dtype=np.float64)
    n = max(int(round(1.0)), 1)
    a = m + np.eye(d_in) * (ridge * max(np.trace(m) / max(d_in, 1), 1e-12) + ridge)
    # A = L Lᵀ; then solve the symmetric problem L⁻¹ (C Cᵀ) L⁻ᵀ u = λ u and map back with v = L⁻ᵀ u.
    try:
        lower = np.linalg.cholesky(a)
    except np.linalg.LinAlgError:
        a = a + np.eye(d_in) * (1e-3 * max(np.trace(a) / max(d_in, 1), 1.0))
        lower = np.linalg.cholesky(a)
    linv_c = np.linalg.solve(lower, c)
    s = linv_c @ linv_c.T
    s = 0.5 * (s + s.T)
    eigvals, eigvecs = np.linalg.eigh(s)
    order = np.argsort(eigvals)[::-1][:r]
    u = eigvecs[:, order]
    # v = L⁻ᵀ u
    v = np.linalg.solve(lower.T, u)
    norms = np.linalg.norm(v, axis=0, keepdims=True)
    norms[norms == 0.0] = 1.0
    return v / norms

#!/usr/bin/env python3
"""The Python arm and the Rust fold are the same fold.

The AlgoPerf submission API is Python, so the arm under test is Python — but it has to be *the
same* fold as `webtrainer_core::GramShard`, not a lookalike. This test is the proof: it reads the
fixture that `cargo run --release --example fold_fixture` produced, folds the same rows with the
Python implementation, and requires

* the integer Gram ``G`` to be **identical** (not close — identical),
* the integer cross-moment ``B`` to be identical,
* the row count to be identical,
* the solved ridge weights to agree to 1e-12 relative.

Run it directly (``python3 mlperf/algoperf/tests/test_fold_equivalence.py``) or under pytest.
"""

from __future__ import annotations

import os
import sys
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from closed_form_fold.fold import FloatGramFold, IntGridFold  # noqa: E402

FIXTURE = HERE / 'fixtures' / 'fold_fixture.txt'


def parse_fixture(path: pathlib.Path) -> dict:
    """Read the line-oriented fixture the Rust example writes.

    Each section header declares how many *values* it holds; the `row` lines that follow are its
    rows. Reading by value count (not by line count) is what makes the reader independent of how
    the rows happen to be wrapped.
    """
    out: dict = {}
    sections: dict[str, list[float]] = {}
    current: str | None = None
    remaining = 0
    # The header names that open a block of `row` lines; the others are scalars.
    block_names = {'x', 'y', 'g', 'b', 'w'}
    with open(path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            head, _, rest = line.partition(' ')
            if head == 'row':
                if current is None:
                    raise ValueError('a row line outside any section')
                values = [float(v) for v in rest.split()]
                sections[current].extend(values)
                remaining -= len(values)
                if remaining == 0:
                    current = None
                continue
            if head in block_names:
                current = head
                remaining = int(rest)
                sections[head] = []
            else:
                out[head] = float(rest) if ('.' in rest or 'e' in rest.lower()) else int(rest)
    out['x'] = np.array(sections['x'], dtype=np.float64).reshape(int(out['rows']), int(out['d']))
    out['y'] = np.array(sections['y'], dtype=np.float64).reshape(
        int(out['rows']), int(out['out_dim'])
    )
    out['g'] = np.array(sections['g'], dtype=np.int64).reshape(int(out['d']), int(out['d']))
    out['b'] = np.array(sections['b'], dtype=np.int64).reshape(
        int(out['d']), int(out['out_dim'])
    )
    out['w'] = np.array(sections['w'], dtype=np.float64).reshape(
        int(out['d']), int(out['out_dim'])
    )
    return out


def test_the_python_fold_is_the_rust_fold() -> None:
    fixture = parse_fixture(FIXTURE)
    d = int(fixture['d'])
    out_dim = int(fixture['out_dim'])
    nmax = int(fixture['nmax'])
    lam = float(fixture['lambda'])

    fold = IntGridFold(d, out_dim, nmax=nmax)
    fold.fold_rows(fixture['x'], fixture['y'])

    assert fold.rows == int(fixture['rows']), 'the row count differs'
    assert np.array_equal(fold.g, fixture['g']), 'the integer Gram G differs'
    assert np.array_equal(fold.b, fixture['b']), 'the integer cross-moment B differs'

    w = fold.solve_ridge(lam)
    assert w.shape == fixture['w'].shape
    denom = np.maximum(np.abs(fixture['w']), 1.0)
    assert np.allclose(w, fixture['w'], rtol=1e-12, atol=1e-12), (
        'the ridge solve differs from the Rust one:\n'
        f'python: {w}\nrust:   {fixture["w"]}'
    )


def test_the_integer_fold_is_the_continuous_fold_on_the_grid() -> None:
    """The integer fold is the continuous fold applied to the quantized codes.

    That is the law the grid buys: the fold is the *same* estimator on a fixed integer grid, so
    the exact arithmetic is a property of the fold and not of the data. The grid's step is
    ``s = 16/nmax``, so ``x_q = x/s`` and the integer Gram is ``X_qᵀX_q``; the integer solve's
    normal equations are the continuous ones scaled by ``1/nmax²``, which means the two agree
    exactly when the continuous fold is given the ridge ``λ·nmax²``.
    """
    fixture = parse_fixture(FIXTURE)
    d = int(fixture['d'])
    out_dim = int(fixture['out_dim'])
    nmax = int(fixture['nmax'])
    lam = float(fixture['lambda'])

    inv_scale = float(nmax) / 16.0
    quantize = lambda v: (
        (lambda m: m if v >= 0.0 else -m)(
            min(max(int(abs(v) * inv_scale + 0.5), 0), nmax)
        )
    )
    xq = np.array([[quantize(v) for v in row] for row in fixture['x']], dtype=np.float64)
    yq = np.array([[quantize(v) for v in row] for row in fixture['y']], dtype=np.float64)

    int_fold = IntGridFold(d, out_dim, nmax=nmax)
    int_fold.fold_rows(fixture['x'], fixture['y'])
    grid_fold = FloatGramFold(d, out_dim)
    grid_fold.fold_rows(xq, yq)

    w_int = int_fold.solve_ridge(lam)
    w_grid = grid_fold.solve_ridge(lam * float(nmax) ** 2)
    denom = np.maximum(np.abs(w_grid), 1.0)
    assert np.allclose(w_int, w_grid, rtol=1e-9, atol=1e-9), (
        'the integer fold is not the continuous fold on the grid:\n'
        f'int:  {w_int}\ngrid: {w_grid}'
    )


def test_the_grid_costs_something_and_the_number_is_measured() -> None:
    """What the grid costs against the continuous read, measured rather than assumed.

    On the *raw* data the two reads differ by the quantization error; the effective ridge is the
    same (the grid's ``1/256`` factor cancels between the two sides of the normal equations).
    The number below is a measurement of that cost on the fixture, printed so the evidence row
    carries it.
    """
    fixture = parse_fixture(FIXTURE)
    d = int(fixture['d'])
    out_dim = int(fixture['out_dim'])
    nmax = int(fixture['nmax'])
    lam = float(fixture['lambda'])

    int_fold = IntGridFold(d, out_dim, nmax=nmax)
    int_fold.fold_rows(fixture['x'], fixture['y'])
    float_fold = FloatGramFold(d, out_dim)
    float_fold.fold_rows(fixture['x'], fixture['y'])

    w_int = int_fold.solve_ridge(lam)
    w_float = float_fold.solve_ridge(lam * 256.0)
    pred_int = fixture['x'] @ w_int
    pred_float = fixture['x'] @ w_float
    scale = max(float(np.abs(pred_float).max()), 1e-12)
    relative = float(np.abs(pred_int - pred_float).max()) / scale
    print(f'grid cost (max relative prediction gap vs the continuous read): {relative:.6f}')
    assert relative < 1.0, (
        'the integer-grid read is off by more than the signal it reads; the grid is broken, '
        'not merely lossy'
    )


def test_the_centered_read_predicts_like_the_continuous_read() -> None:
    """The centered read's *bias* must be in the model's units, not the grid's.

    The weights are scale-invariant, so a mis-scaled bias is invisible in the weights and shows
    up only in the predictions: with the default grid the bias was 63x too large, and the read
    collapsed onto a constant prediction (chance accuracy on the AlgoPerf arm). This is the law
    that catches it.
    """
    fixture = parse_fixture(FIXTURE)
    d = int(fixture['d'])
    out_dim = int(fixture['out_dim'])
    nmax = int(fixture['nmax'])
    lam = float(fixture['lambda'])

    int_fold = IntGridFold(d, out_dim, nmax=nmax)
    int_fold.fold_rows(fixture['x'], fixture['y'])
    float_fold = FloatGramFold(d, out_dim)
    float_fold.fold_rows(fixture['x'], fixture['y'])

    w_int, bias_int = int_fold.solve_ridge_centered(lam)
    w_float, bias_float = float_fold.solve_ridge_centered(lam * 256.0)

    pred_int = fixture['x'] @ w_int + bias_int
    pred_float = fixture['x'] @ w_float + bias_float
    scale = max(float(np.abs(pred_float).max()), 1e-12)
    relative = float(np.abs(pred_int - pred_float).max()) / scale
    print(f'centered read: max relative prediction gap vs the continuous read: {relative:.6f}')
    assert relative < 0.5, (
        'the integer-grid centered read disagrees with the continuous read by more than 50% of '
        'the signal; the bias is in the wrong units'
    )


def test_merge_is_order_free_and_unfold_is_exact() -> None:
    """The two laws the fold states, checked on the Python side too."""
    fixture = parse_fixture(FIXTURE)
    d = int(fixture['d'])
    out_dim = int(fixture['out_dim'])
    nmax = int(fixture['nmax'])
    x, y = fixture['x'], fixture['y']
    half = x.shape[0] // 2

    a = IntGridFold(d, out_dim, nmax=nmax)
    a.fold_rows(x[:half], y[:half])
    b = IntGridFold(d, out_dim, nmax=nmax)
    b.fold_rows(x[half:], y[half:])

    ab = IntGridFold(d, out_dim, nmax=nmax)
    ab.merge(a)
    ab.merge(b)
    ba = IntGridFold(d, out_dim, nmax=nmax)
    ba.merge(b)
    ba.merge(a)
    assert np.array_equal(ab.g, ba.g) and np.array_equal(ab.b, ba.b) and ab.rows == ba.rows

    retracted = IntGridFold(d, out_dim, nmax=nmax)
    retracted.merge(a)
    retracted.merge(b)
    retracted.unfold(b)
    kept = IntGridFold(d, out_dim, nmax=nmax)
    kept.merge(a)
    assert np.array_equal(retracted.g, kept.g) and np.array_equal(retracted.b, kept.b)


if __name__ == '__main__':
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
            except AssertionError as exc:
                failures += 1
                print(f'FAIL {name}: {exc}')
            else:
                print(f'ok   {name}')
    sys.exit(1 if failures else 0)

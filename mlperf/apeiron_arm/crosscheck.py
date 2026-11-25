#!/usr/bin/env python3
"""The equivalence that makes the re-measurement meaningful.

The harness's arm (a Python fold, the one that produced the earlier numbers) and `apeiron-arm`
(a Rust fold on apeiron) must answer the SAME question with the SAME numbers on the SAME batch.
If they do not, the new number is a different measurement and the old row cannot carry over.

The Python side here is the ORACLE, not the implementation under test: it is the harness's own
arm, kept verbatim, and it is used only to check the Rust arm.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algoperf"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pyref"))

from apeiron_submission import ARM, encode, solve_read  # noqa: E402
from pyref_fold import IntGridFold  # noqa: E402


def main():
    random.seed(11)
    rows, d, k, nmax = 128, 6, 3, 127
    ridge_ratio = float(os.environ.get("RIDGE_RATIO", "1e-3"))
    # CORRELATED data: the read must recover a known map. With independent X and Y the answer is
    # zero and every mistake is invisible - a bad oracle.
    x = [random.gauss(0.0, 1.0) for _ in range(rows * d)]
    w_true = [[random.gauss(0.0, 0.5) for _ in range(k)] for _ in range(d)]
    y = []
    for r in range(rows):
        xr = x[r * d:(r + 1) * d]
        for j in range(k):
            y.append(sum(xr[i] * w_true[i][j] for i in range(d)) + random.gauss(0.0, 0.05))

    # the harness's arm: its own fold, its own centered solve
    fold = IntGridFold(d, k, nmax=nmax)
    fold.fold_rows(
        [x[i * d:(i + 1) * d] for i in range(rows)],
        [y[i * k:(i + 1) * k] for i in range(rows)],
    )
    # The reference takes an ABSOLUTE ridge; the arm takes a ratio of the matrix's own scale,
    # exactly as apeiron's fit does (`ridge * mean(diag(H))`). Convert for the oracle only.
    import numpy as np
    n = max(fold.rows, 1)
    mx = fold.sx.astype(np.float64) / n
    g = fold.g.astype(np.float64) - n * np.outer(mx, mx)
    # the reference's own scale: its `a` is g / (n * nmax^2) (fold.py's `scale`), so the ratio
    # must be measured on THAT matrix
    a_ref = (g / n) / (nmax * nmax)
    mean_diag = float(np.mean(np.diag(a_ref)))
    lam_ref = ridge_ratio * mean_diag
    w_ref, bias_ref = fold.solve_ridge_centered(lam_ref)

    # the arm under test: the Rust binary on apeiron
    xq = encode(x, nmax)
    yq = encode(y, nmax)
    w, bias, cone, lams, resid, mean_diag = solve_read(x, y, rows, d, k, 4, ridge_ratio, nmax)

    def flat(m):
        return [float(v) for row in m for v in row]

    wr = flat(w_ref)
    dw = max(abs(a - b) for a, b in zip(wr, w))
    db = max(abs(a - b) for a, b in zip(bias_ref, bias))
    scale = max(abs(v) for v in wr) or 1.0
    print(f"cone={cone:.6f} resid={resid} mean_diag={mean_diag:.6e} max|dw|={dw:.3e} max|dbias|={db:.3e} |w|max={scale:.3e}")
    print(f"relative weight difference: {dw / scale:.3e}")
    print("py :", [f"{v:.6e}" for v in wr[:6]])
    print("rust:", [f"{v:.6e}" for v in w[:6]])
    print("diff:", [f"{a - b:.6e}" for a, b in zip(wr[:6], w[:6])])
    print("mx  :", [f"{v:.6e}" for v in (sum(x[i*d:(i+1)*d])/rows for i in range(min(3, d)))])
    if dw / scale > 1e-6:
        print(f"DIFFER at ridge_ratio={ridge_ratio}: relative {dw / scale:.3e}")
        return 1
    print(f"OK at ridge_ratio={ridge_ratio}: the Rust arm on apeiron reproduces the harness's arm")
    return 0


if __name__ == "__main__":
    sys.exit(main())

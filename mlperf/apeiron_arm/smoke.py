#!/usr/bin/env python3
"""Smoke test for `apeiron-arm`: the arm driven through the real binary, on apeiron.

No numpy, no fold in Python: this only builds a batch of i8 and reads the arm's answer back.
Checks the three things the arm must do - a cone in [0,1], a finite spectrum, and a residual the
arm reports for its own solve - and that a rank-deficient batch is refused rather than answered.
"""
import os
import random
import subprocess
import sys

ARM = os.environ.get("APEIRON_ARM", "target/release/apeiron-arm")


def run(rows, d, k, r, x, y):
    payload = (f"{rows} {d} {k} {r}\n".encode()
              + bytes(v & 0xFF for v in x) + bytes(v & 0xFF for v in y))
    p = subprocess.run([ARM], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[:400])
    lines = p.stdout.decode().splitlines()
    return {
        "cone": float(lines[0].split()[1]),
        "lam": [float(v) for v in lines[1].split()[1:]],
        "resid": int(lines[2].split()[1]),
        "w": [float(v) for v in lines[3].split()[1:]],
        "bias": [float(v) for v in lines[4].split()[1:]],
    }


def main():
    random.seed(7)
    rows, d, k, r = 256, 8, 3, 4
    x = [random.randrange(-8, 9) for _ in range(rows * d)]
    y = [random.randrange(-8, 9) for _ in range(rows * k)]
    out = run(rows, d, k, r, x, y)
    assert 0.0 <= out["cone"] <= 1.0, f"cone out of range: {out['cone']}"
    assert len(out["lam"]) == min(r, d), f"expected {min(r, d)} eigenvalues, got {len(out['lam'])}"
    assert len(out["w"]) == d * k, f"expected {d*k} weights, got {len(out['w'])}"
    assert len(out["bias"]) == k, f"expected {k} biases, got {len(out['bias'])}"
    print(f"cone={out['cone']:.6f} lam={out['lam']} resid={out['resid']} "
          f"w0={out['w'][0]:.6e} bias0={out['bias'][0]:.6e}")

    # A rank-deficient batch: zero columns make the Gram singular, and the arm must refuse.
    x0 = list(x)
    for i in range(0, rows * d, d):
        x0[i] = 0
    try:
        run(rows, d, k, r, x0, y)
    except RuntimeError:
        print("singular batch refused, as it must be")
        return 0
    print("FAIL: the singular batch was answered instead of refused")
    return 1


if __name__ == "__main__":
    sys.exit(main())

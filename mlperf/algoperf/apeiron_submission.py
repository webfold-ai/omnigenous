"""The AlgoPerf submission boundary: Python speaks to the harness, apeiron does the fold.

The harness's API is Python, so something must be Python - but it may not be the fold. This module
holds no arithmetic beyond the grid's encoding: it quantises the batch onto the same `[-nmax,
nmax]` grid the harness's arm uses, spawns ``apeiron-arm``, and reads the solved weights and bias
back. If the binary is missing the submission fails loudly; it does not fall back to a Python
re-implementation, which is how the previous arm ended up measuring a port of a port.
"""

import os
import subprocess

ARM = os.environ.get("APEIRON_ARM", "target/release/apeiron-arm")


def encode(values, nmax):
    """The grid's encoding: `q = sign(v) * clip(round(|v| * nmax / 16), 0, nmax)`.

    This is the harness's input format, not the fold. The step is `16 / nmax`.
    """
    out = []
    inv = float(nmax) / 16.0
    for v in values:
        q = int(abs(v) * inv + 0.5)
        if q > nmax:
            q = nmax
        out.append(q if v >= 0 else -q)
    return out


def solve_read(x_values, y_values, rows, d, k, r, lam, nmax):
    """Fold and solve through the apeiron binary.

    Returns (weights, bias, cone_fraction, eigenvalues, residual_max). `weights` is `d x k`
    row-major in the model's units; `bias` is `k` biases in the model's units.
    """
    xq = encode(x_values, nmax)
    yq = encode(y_values, nmax)
    header = f"{rows} {d} {k} {r} {lam!r} {nmax}\n".encode()
    payload = header + bytes(v & 0xFF for v in xq) + bytes(v & 0xFF for v in yq)
    proc = subprocess.run(
        [ARM],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"apeiron-arm failed: {proc.stderr.decode()[:400]}")
    lines = proc.stdout.decode().splitlines()
    cone = float(lines[0].split()[1])
    lams = [float(v) for v in lines[1].split()[1:]]
    resid = int(lines[2].split()[1])
    w = [float(v) for v in lines[3].split()[1:]]
    bias = [float(v) for v in lines[4].split()[1:]]
    if len(w) != d * k:
        raise RuntimeError(f"expected {d * k} weights, got {len(w)}")
    if len(bias) != k:
        raise RuntimeError(f"expected {k} biases, got {len(bias)}")
    return w, bias, cone, lams, resid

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


def solve_read(x_values, y_values, rows, d, k, r, ridge_ratio, nmax):
    """Fold and solve through the apeiron binary.

    Returns (weights, bias, cone_fraction, eigenvalues, residual_max). `weights` is `d x k`
    row-major in the model's units; `bias` is `k` biases in the model's units.
    """
    xq = encode(x_values, nmax)
    yq = encode(y_values, nmax)
    header = f"{rows} {d} {k} {r} {ridge_ratio!r} {nmax}\n".encode()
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
    mean_diag = float(lines[3].split()[1])
    w = [float(v) for v in lines[4].split()[1:]]
    bias = [float(v) for v in lines[5].split()[1:]]
    if len(w) != d * k:
        raise RuntimeError(f"expected {d * k} weights, got {len(w)}")
    if len(bias) != k:
        raise RuntimeError(f"expected {k} biases, got {len(bias)}")
    return w, bias, cone, lams, resid, mean_diag


def solve_read_bytes(x_bytes, y_bytes, rows, d, k, r, ridge_ratio, nmax, path=None):
    """Fold and solve through the apeiron binary, from encoded bytes.

    `path` names a file to read instead of stdin; the bytes are still the same protocol.
    """
    header = f"{rows} {d} {k} {r} {ridge_ratio!r} {nmax}\n".encode()
    payload = header + bytes(x_bytes) + bytes(y_bytes)
    argv = [ARM]
    if path is not None:
        with open(path, "wb") as f:
            f.write(payload)
        argv.append(path)
    proc = subprocess.run(
        argv,
        input=None if path is not None else payload,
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
    mean_diag = float(lines[3].split()[1])
    w = [float(v) for v in lines[4].split()[1:]]
    bias = [float(v) for v in lines[5].split()[1:]]
    if len(w) != d * k:
        raise RuntimeError(f"expected {d * k} weights, got {len(w)}")
    if len(bias) != k:
        raise RuntimeError(f"expected {k} biases, got {len(bias)}")
    return w, bias, cone, lams, resid, mean_diag


def solve_read_file(x_path, y_path, rows, d, k, r, ridge_ratio, nmax):
    """Solve from two accumulated code files (X block, Y block)."""
    with open(x_path, "rb") as f:
        x_bytes = f.read()
    with open(y_path, "rb") as f:
        y_bytes = f.read()
    merged = f"{x_path}.merged"
    return solve_read_bytes(x_bytes, y_bytes, rows, d, k, r, ridge_ratio, nmax, path=merged)

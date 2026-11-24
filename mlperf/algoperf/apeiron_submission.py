"""The AlgoPerf submission boundary: Python speaks to the harness, apeiron does the fold.

The harness's API is Python, so something must be Python - but it may not be the fold. This module
holds no arithmetic. It serialises the batch, spawns ``apeiron-arm``, and reads the solved weights
back. If the binary is missing the submission fails loudly; it does not fall back to a Python
re-implementation, which is how the previous arm ended up measuring a port of a port.
"""

import os
import subprocess

ARM = os.environ.get("APEIRON_ARM", "target/release/apeiron-arm")


def solve_read(x_bytes, y_bytes, rows, d, k, r):
    """Fold and solve through the apeiron binary.

    Returns (weights_q32_32, cone_fraction, eigenvalues, residual_max). The weights are apeiron's
    Q32.32, row-major `d x k`; the caller scales them, this module never rescales a number itself.
    """
    header = f"{rows} {d} {k} {r}\n".encode()
    proc = subprocess.run(
        [ARM],
        input=header + bytes(x_bytes) + bytes(y_bytes),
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
    weights = [int(v) for v in lines[3:]]
    if len(weights) != k * d:
        raise RuntimeError(f"expected {k * d} weights, got {len(weights)}")
    return weights, cone, lams, resid

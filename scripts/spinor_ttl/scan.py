"""The spinor scan: the one operation.

A diagonal first-order linear recurrence

    S_t = a_t * S_{t-1} + b_t

where a_t = decay_t * exp(i*theta_t) is a decayed rotor (|a_t| = decay_t <= 1)
and b_t is the per-step injection. This is the closed form of the affine loop
(SpinorLoop: x = B/(1-A) = B/U): the loop primitive IS a spinor under affine
recurrence. Complex a,b carry the U(1)/SO(2) rotor; the quaternion (Dirac) tier
is the same combine over a 4D division algebra.

The monoid element for step t is the pair (a_t, b_t) meaning "S <- a*S + b".
Consecutive steps compose as
    combine((a1,b1),(a2,b2)) = (a2*a1, a2*b1 + b2)
which is associative, so the recurrence is a prefix scan.
"""

import torch


def spinor_scan_sequential(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference O(T) sequential scan. Shapes (..., T, D). Truth for tests."""
    T = a.shape[-2]
    S = torch.zeros_like(b[..., 0, :])
    out = []
    for t in range(T):
        S = a[..., t, :] * S + b[..., t, :]
        out.append(S)
    return torch.stack(out, dim=-2)


def _shift_time(x: torch.Tensor, d: int, fill: float) -> torch.Tensor:
    """Shift along dim=-2 by d, filling the first d slots with `fill`."""
    pad = torch.full_like(x[..., :d, :], fill)
    return torch.cat([pad, x[..., :-d, :]], dim=-2)


def spinor_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Parallel inclusive scan of the affine recurrence, Hillis-Steele.

    O(log T) span, no division (numerically stable for any |a|). Elementwise in
    the feature dim D; a,b broadcast-compatible, complex or real. Returns S with
    S[...,t,:] = the state after absorbing step t.
    """
    a_s, b_s = a, b
    T = a.shape[-2]
    d = 1
    while d < T:
        a_prev = _shift_time(a_s, d, 1.0)   # identity rotor for t < d
        b_prev = _shift_time(b_s, d, 0.0)   # zero injection for t < d
        # right element is (a_s, b_s); left (earlier) is (a_prev, b_prev)
        b_s = a_s * b_prev + b_s
        a_s = a_s * a_prev
        d *= 2
    return b_s

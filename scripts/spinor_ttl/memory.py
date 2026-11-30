"""SpinorMemory: a forward-only, test-time-learning, unbounded-context layer.

Drop-in for a self-attention block. Instead of an O(T^2) attention over a
growing KV cache, it carries an O(1) recurrent spinor state that is updated once
per token by the affine rotor recurrence. Three properties fall out:

  * unbounded context   - the state is fixed size; T does not appear in memory.
  * test-time learning  - the state IS a fast-weight memory; it keeps adapting to
                          the stream at inference with the weights frozen.
  * forward-only        - with forward_only=True the state is detached, so the
                          weights train from the local readout error, never from
                          a time-unrolled adjoint (no BPTT).

The read is a Born measurement: h_t = Re(conj(q_t) * S_t).
"""

import math
import torch
import torch.nn as nn

from .scan import spinor_scan, spinor_scan_sequential


class SpinorMemory(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_head: int | None = None,
                 forward_only: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head or (d_model // n_heads)
        self.forward_only = forward_only
        H, D = n_heads, self.d_head

        self.norm = nn.LayerNorm(d_model)
        # per (head, channel): rotor angle theta, forget gate, value (r,i), query (r,i)
        self.theta = nn.Linear(d_model, H * D)
        self.gate = nn.Linear(d_model, H * D)
        self.v = nn.Linear(d_model, H * D * 2)
        self.q = nn.Linear(d_model, H * D * 2)
        self.out = nn.Linear(H * D, d_model, bias=False)

        with torch.no_grad():
            # start near identity: small angles, decay ~ 1 (long memory), tiny out
            self.theta.weight.mul_(0.02)
            self.gate.bias.fill_(4.0)          # sigmoid(4) ~ 0.98 forget->keep
            self.out.weight.mul_(0.0)

    def _project(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head
        z = self.norm(x)
        theta = self.theta(z).view(B, T, H, D).transpose(1, 2)          # B,H,T,D
        decay = torch.sigmoid(self.gate(z)).view(B, T, H, D).transpose(1, 2)
        a = torch.polar(decay, theta)                                   # decay*e^{i theta}
        v = self.v(z).view(B, T, H, D, 2).permute(0, 2, 1, 3, 4)
        b = torch.view_as_complex(v.contiguous())                       # B,H,T,D
        q = self.q(z).view(B, T, H, D, 2).permute(0, 2, 1, 3, 4)
        qc = torch.view_as_complex(q.contiguous())
        return a, b, qc

    def forward(self, x, state=None):
        """x: (B,T,d_model). Returns (x + out, new_state).

        state: optional carried complex state (B,H,D) for streaming chunks -> the
        context spans every chunk ever seen (unbounded context).
        """
        B, T, _ = x.shape
        H, D = self.n_heads, self.d_head
        a, b, qc = self._project(x)

        if state is not None:
            # fold the carried state into step 0 as an extra prefix: S_{-1}=state
            b = b.clone()
            b[..., 0, :] = a[..., 0, :] * state + b[..., 0, :]

        S = spinor_scan(a, b)                                           # B,H,T,D complex
        new_state = S[..., -1, :].detach()
        if self.forward_only:
            S = S.detach()                                             # no BPTT through time

        h = (qc.conj() * S).real                                        # Born read, B,H,T,D
        h = h.transpose(1, 2).reshape(B, T, H * D)
        return x + self.out(h), new_state

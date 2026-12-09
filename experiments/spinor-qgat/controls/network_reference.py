"""Independent whole-model PennyLane/PyG oracle; synthetic fixtures ONLY.

No candidate ingestion, training, bootstrap or model implementation imports. The
quantum control uses PennyLane; the classical control uses actual GATv2Conv.
"""
import json
import math
import pathlib
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import scatter, softmax

from spinor_reference import qml, readout


class QuantumLayer(torch.nn.Module):
    def __init__(self, inputs, channels, heads, concat):
        super().__init__()
        self.channels, self.heads, self.concat = channels, heads, concat
        self.executions = math.ceil(heads / 5)
        self.source = torch.nn.Linear(inputs, heads * channels, bias=True)
        self.encoder = torch.nn.Linear(2 * (heads * channels + inputs), 32 * self.executions, bias=True)
        self.angles = torch.nn.Parameter(torch.zeros(2, 5, 3))
        outputs = heads * channels if concat else channels
        self.output_bias = torch.nn.Parameter(torch.zeros(outputs))
        self.residual = torch.nn.Linear(inputs, outputs, bias=False)
        self.alpha_after = None

    def forward(self, x, edges, attention_mask):
        src, dst = edges
        projected = self.source(x)
        endpoint = torch.cat([projected[dst], projected[src], x[dst], x[src]], dim=-1)
        chunks = self.encoder(endpoint).reshape(len(src), self.executions, 32)
        measured = []
        for execution in range(self.executions):
            raw = chunks[:, execution, :]
            unit = raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
            measured.append(torch.stack(readout(unit, self.angles), dim=-1))
        logits = torch.cat(measured, dim=-1)[:, :self.heads]
        alpha = softmax(logits, dst, num_nodes=x.shape[0], dim=0)
        self.alpha_after = alpha * attention_mask
        messages = projected[src].reshape(-1, self.heads, self.channels) * self.alpha_after[..., None]
        aggregate = scatter(messages, dst, dim=0, dim_size=x.shape[0], reduce="sum")
        merged = aggregate.reshape(x.shape[0], -1) if self.concat else aggregate.mean(dim=1)
        self.aggregate, self.skip = merged + self.output_bias, self.residual(x)
        return self.aggregate + self.skip

    def roles(self):
        return [self.source.weight, self.source.bias, self.encoder.weight, self.encoder.bias,
                self.angles, self.output_bias, self.residual.weight]


class ClassicalLayer(torch.nn.Module):
    def __init__(self, inputs, channels, heads, concat):
        super().__init__()
        self.conv = GATv2Conv(inputs, channels, heads=heads, concat=concat, dropout=0.4,
                              add_self_loops=False, bias=True, share_weights=False)
        self.residual = torch.nn.Linear(inputs, channels * heads if concat else channels, bias=False)
        self.alpha_after = None

    def forward(self, x, edges, attention_mask):
        calls = []
        def fixed_dropout(value, p=0.5, training=True, inplace=False):
            assert p == 0.4 and training and not inplace
            assert value.shape == attention_mask.shape
            calls.append(True)
            return value * attention_mask
        with patch("torch.nn.functional.dropout", side_effect=fixed_dropout):
            result, (returned_edges, alpha) = self.conv(x, edges, return_attention_weights=True)
        assert len(calls) == 1 and torch.equal(returned_edges, edges)
        self.alpha_after = alpha
        self.aggregate, self.skip = result, self.residual(x)
        return self.aggregate + self.skip

    def roles(self):
        c = self.conv
        return [c.lin_l.weight, c.lin_l.bias, c.lin_r.weight, c.lin_r.bias,
                c.att, c.bias, self.residual.weight]


def flat(tensors):
    return torch.cat([value.detach().reshape(-1) for value in tensors]).tolist()


def model_fixture(kind, residual_after_activation):
    inputs, hidden, heads, classes = 3, 3, [6, 4], 2
    constructor = QuantumLayer if kind == "qgat" else ClassicalLayer
    first, second = constructor(inputs, hidden, heads[0], True), constructor(hidden * heads[0], classes, heads[1], False)
    modules = torch.nn.ModuleList([first, second])
    generator = torch.Generator().manual_seed(311 if kind == "qgat" else 313)
    with torch.no_grad():
        for param in modules.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.17)
    roles = first.roles() + second.roles()
    assert len(set(map(id, roles))) == len(list(modules.parameters()))
    features = [[0.41, -0.73, 1.13], [-0.52, 0.37, 0.19], [0.83, 0.11, -0.29], [-0.17, 0.67, 0.53]]
    neighbors = [[0, 2], [0, 1], [1, 2], [1, 2, 3]]
    src = [s for ns in neighbors for s in ns]
    dst = [d for d, ns in enumerate(neighbors) for _ in ns]
    edges = torch.tensor([src, dst], dtype=torch.long)
    x = torch.tensor(features, requires_grad=True)
    labels, loss_nodes = [0, 1, 1, 0], [3]
    fmask = [(torch.rand((4, inputs), generator=generator) >= 0.25).double() / 0.75,
             (torch.rand((4, hidden * heads[0]), generator=generator) >= 0.25).double() / 0.75]
    amask = [(torch.rand((len(src), h), generator=generator) >= 0.4).double() / 0.6 for h in heads]
    before = flat(roles)
    h1 = first(x * fmask[0], edges, amask[0])
    activated = F.elu(first.aggregate) + first.skip if residual_after_activation else F.elu(h1)
    logits = second(activated * fmask[1], edges, amask[1])
    loss = F.cross_entropy(logits[loss_nodes], torch.tensor(labels)[loss_nodes])
    loss.backward()
    gradients = flat([p.grad for p in roles])
    optimizer = torch.optim.AdamW(roles, lr=0.00237, betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=0.01, foreach=False, fused=False)
    for parameter in roles:
        optimizer.state[parameter] = {"step": torch.tensor(4.0),
            "exp_avg": torch.randn(parameter.shape, generator=generator) * 0.017,
            "exp_avg_sq": 0.005 + torch.rand(parameter.shape, generator=generator) * 0.003}
    m0 = flat([optimizer.state[p]["exp_avg"] for p in roles])
    v0 = flat([optimizer.state[p]["exp_avg_sq"] for p in roles])
    optimizer.step()
    return {
        "kind": kind, "architecture": {"hidden_per_head": hidden, "heads": heads,
            "merges": ["concat", "mean"], "bias": True, "residual": True,
            "residual_after_activation": residual_after_activation},
        "features": features, "neighbors": neighbors, "labels": labels, "classes": classes,
        "loss_nodes": loss_nodes, "parameters": before,
        "masks": {"features": [v.flatten().tolist() for v in fmask], "attention": [v.flatten().tolist() for v in amask]},
        "first_layer_output": h1.detach().flatten().tolist(),
        "attention_after_dropout": [layer.alpha_after.detach().flatten().tolist() for layer in (first, second)],
        "logits": logits.detach().flatten().tolist(), "loss": loss.item(),
        "gradient": gradients, "input_gradient": x.grad.flatten().tolist(),
        "optimizer": {"learning_rate": 0.00237, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01,
            "count_before": 4, "count_after": 5, "first_before": m0, "second_before": v0,
            "parameters_after": flat(roles), "first_after": flat([optimizer.state[p]["exp_avg"] for p in roles]),
            "second_after": flat([optimizer.state[p]["exp_avg_sq"] for p in roles])},
    }


def scheduler_fixture():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([parameter], lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=9, eta_min=0.0003)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(9):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    return {"base": 0.003, "minimum": 0.0003, "updates": 9, "rates": rates}


path = pathlib.Path(sys.argv[1])
fixtures = [model_fixture(kind, after) for after in (False, True) for kind in ("qgat", "gatv2")]
zero = torch.tensor(0.0, requires_grad=True)
F.leaky_relu(zero, negative_slope=0.2).backward()
output = {"schema": "item120-two-layer-independent-control-v1",
          "versions": {"pennylane": qml.__version__, "torch": torch.__version__, "torch_geometric": torch_geometric.__version__},
          "dtype": "float64/complex128, CPU, one thread, no AMP, analytic shots=None",
          "multi_execution": "independent P chunks; shared layer angles; execution-major named-wire readouts, truncated",
          "fixtures": fixtures, "cosine": scheduler_fixture(), "leaky_relu_zero_derivative": zero.grad.item()}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
print("Independent full-model fixtures:", [(f["kind"], f["architecture"]["residual_after_activation"], len(f["parameters"]), f["loss"], f["input_gradient"][:3]) for f in fixtures])

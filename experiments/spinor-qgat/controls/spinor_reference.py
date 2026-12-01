"""Independent PennyLane control, not candidate data preparation/training.

PennyLane's [0,1,2,3,4] basis is MSB-first. Native storage is LSB-first;
fixtures retain named wires and the paper's (mu1,mu2,mu3) indexing.
"""
import json
import math
import pathlib
import sys

import pennylane as qml
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
WIRES = list(range(5))
DEVICE = qml.device("default.qubit", wires=WIRES, shots=None)


def ansatz(theta):
    # qml.Rot(phi,theta,omega) applies phi first, unlike the written product
    # Rz(mu1) Ry(mu2) Rz(mu3); reverse the last parameter axis explicitly.
    qml.StronglyEntanglingLayers(theta.flip(-1), wires=WIRES, ranges=[1, 2], imprimitive=qml.CNOT)


@qml.qnode(DEVICE, interface="torch", diff_method="backprop")
def readout(unit, theta):
    qml.StatePrep(unit, wires=WIRES, normalize=False)
    ansatz(theta)
    return tuple(qml.expval(qml.PauliZ(wire)) for wire in WIRES)


@qml.qnode(DEVICE, interface="torch", diff_method="backprop")
def state(unit, theta):
    qml.StatePrep(unit, wires=WIRES, normalize=False)
    ansatz(theta)
    return qml.state()


def encode_complex(value):
    return [[float(z.real), float(z.imag)] for z in value.detach().tolist()]


def case(name, real, imag, angles):
    real = torch.tensor(real, requires_grad=True)
    imag = torch.tensor(imag, requires_grad=True)
    theta = torch.tensor(angles, requires_grad=True).reshape(2, 5, 3)
    theta.retain_grad()
    raw = torch.complex(real, imag)
    unit = raw / torch.linalg.vector_norm(raw)
    z = torch.stack(readout(unit, theta))
    cotangent = torch.tensor([0.31, -0.27, 0.73, 0.19, -0.43])
    (z * cotangent).sum().backward()
    evolved = state(unit.detach(), theta.detach())
    return {
        "name": name,
        "raw": [[r, i] for r, i in zip(real.detach().tolist(), imag.detach().tolist())],
        "angles": theta.detach().flatten().tolist(),
        "cotangent": cotangent.tolist(),
        "z": z.detach().tolist(),
        "state_msb": encode_complex(evolved),
        "angle_gradient": theta.grad.flatten().tolist(),
        "raw_gradient_msb": [[r, i] for r, i in zip(real.grad.tolist(), imag.grad.tolist())],
    }


def generate(path):
    angles = [0.83 * math.sin(0.41 * (i + 1)) - 0.17 * math.cos(0.23 * i) for i in range(30)]
    cases = [case("asymmetric_complex", [math.sin(0.31 * i + 0.2) for i in range(32)],
                  [0.7 * math.cos(0.17 * i + 0.9) for i in range(32)], angles)]
    for index, name in [(16, "named_wire_0"), (1, "named_wire_4"), (19, "basis_10011")]:
        basis = [float(i == index) for i in range(32)]
        cases.append(case(name, basis, [0.0] * 32, [0.0] * 30))
    output = {
        "schema": "item120-pennylane-spinor-control-v1",
        "versions": {"pennylane": qml.__version__, "torch": torch.__version__},
        "wires": WIRES,
        "basis": "first named wire is MSB",
        "angles": "native mu1,mu2,mu3 -> PennyLane Rot(mu3,mu2,mu1)",
        "ranges": [1, 2],
        "cases": cases,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("PennyLane reference:", len(cases), "cases; named_wire_0 zero-angle output basis index",
          max(range(32), key=lambda i: sum(v * v for v in cases[1]["state_msb"][i])))


if __name__ == "__main__":
    generate(pathlib.Path(sys.argv[1]))

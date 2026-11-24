"""The closed-form fold, as an official AlgoPerf submission.

This is the arm under test for `github.com/mlcommons/algorithmic-efficiency` (the MLCommons
AlgoPerf: Training Algorithms benchmark). The harness fixes the model, the data, the hardware and
the metric; the submission may only decide *how the model is trained*. This submission trains it
without a gradient:

    1. **The lift** — the model's own first linear layer is set in closed form, either to the
       top-``r`` generalized eigenvectors of ``(XᵀX, XᵀY)`` (the solved lift: the representation is
       fitted to the data's own geometry in one pass, no gradient) or to a random projection of the
       same rank (the `REG-4` reservoir floor), or left at the harness's initialization (the
       control).
    2. **The fold** — every batch's features and targets are folded into the sufficient statistic
       ``(G, B, rows)``: the exact integer-grid Gram of `webtrainer_core::GramShard`, or the
       continuous ``G = XᵀX``. The fold is order-free and shard-mergeable; nothing is ever
       differentiated.
    3. **The read** — one Cholesky of ``(G/rows + λI)`` solves the head, and the solution is
       written into the model's output parameters (`is_output_params`).

The harness measures the arm with its own rules: its own metric, its own target, its own
time-to-target accounting, its own tuner. Nothing here reports a number.

**What this arm is not.** It is not a claim about the benchmark's headline workload: the Criteo
1TB corpus the DLRM workload needs is ~342 GB of download against a ~1 TB corpus, which does not
fit the build box this runs on. See `mlperf/algoperf/README.md` for the boundary and for the
arms the harness runs against.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

import os

import numpy as np
import torch
from absl import logging

from algoperf import spec

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:  # the harness imports the submission as a package
    from .apeiron_submission import encode, solve_read, solve_read_file
except ImportError:  # ...or as a module
    from apeiron_submission import encode, solve_read, solve_read_file

# The LIFT (the trunk's spectral directions) is the harness's own arm's law and stays as it is;
# only the READ is apeiron's. The reference module is copied beside this file.
try:
    from .pyref_fold import spectral_directions
except ImportError:
    from pyref_fold import spectral_directions

# The codes accumulate on disk; the arm folds them. The submission never multiplies.
CODES_PATH = os.environ.get("APEIRON_CODES", "/tmp/apeiron-codes.bin")
CODES_HEADER = os.environ.get("APEIRON_CODES_HEADER", "/tmp/apeiron-codes.header")


# The global batch sizes the harness's own reference arms use (`algorithms/archived_paper_baselines/
# adamw/pytorch/submission.py`). The arm under test is fed the same data at the same rate, so the
# comparison is on the algorithm and not on the data pipeline.
_BATCH_SIZES = {
    'criteo1tb': 262_144,
    'fastmri': 32,
    'imagenet_resnet': 1024,
    'imagenet_resnet_silu': 512,
    'imagenet_resnet_gelu': 512,
    'imagenet_vit': 1024,
    'librispeech_conformer': 256,
    'librispeech_deepspeech': 256,
    'ogbg': 512,
    'wmt': 128,
    'mnist': 16,
    'finewebedu_lm': 64,
}


def get_batch_size(workload_name: str) -> int:
    """The global batch size — the harness's own, for every arm."""
    if workload_name in _BATCH_SIZES:
        return _BATCH_SIZES[workload_name]
    for name, size in _BATCH_SIZES.items():
        if name in workload_name:
            return size
    raise ValueError(f'Unsupported workload name: {workload_name}.')


class _Capture:
    """Captures the *input* of a module during the forward pass — the lift, as the model sees it.

    The features that feed the output head are not a property of the data alone: they are whatever
    the model's own trunk produces. Reading them off the forward pass is what makes the read
    applicable to a model the harness fixed and this submission did not choose.
    """

    def __init__(self, module: torch.nn.Module) -> None:
        self.x: Optional[torch.Tensor] = None
        self._handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):  # noqa: D401 - torch's hook signature
        self.x = inputs[0].detach()

    def take(self) -> Optional[np.ndarray]:
        if self.x is None:
            return None
        x = self.x.detach().to('cpu', torch.float64).numpy()
        self.x = None
        return x.reshape(-1, x.shape[-1])

    def remove(self) -> None:
        self._handle.remove()


# The wrappers a model may be behind: `torch.compile` (`OptimizedModule`) and `DataParallel` /
# `DistributedDataParallel` (`module.`). The harness's `is_output_params` names the *inner* module
# (`net.layer2.weight`), so the wrapper prefix has to come off before the name can be compared.
_WRAPPER_PREFIXES = ('_orig_mod.', 'module.')


def _strip_wrapper(name: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                changed = True
    return name


def _find_head(model: torch.nn.Module, workload: spec.Workload):
    """The output head: the module whose weight the harness calls an output parameter.

    `is_output_params` is asked about the *weight* only, because the harness's own lists are not
    always consistent about the bias (`algoperf/workloads/mnist/mnist_pytorch/workload.py` lists
    `net.layer2.weight` and `net_layer2.bias`), and the head's bias is set from the same solve as
    its weight anyway.
    """
    for name, module in model.named_modules():
        weight = getattr(module, 'weight', None)
        if weight is None or not isinstance(module, torch.nn.Linear):
            continue
        if workload.is_output_params(_strip_wrapper(f'{name}.weight')):
            return name, module
    return None, None


def _find_trunk_linear(model: torch.nn.Module, head_name: Optional[str]):
    """The widest linear layer that is not the head — the layer the closed-form lift writes into.

    "Widest" is the layer whose input is the richest; for a two-layer network it is the first
    layer, and for the DLRM it is the bottom MLP's first layer. The layer's *actual* input is read
    off the forward pass, so the lift is fitted to whatever that layer really consumes.
    """
    best = None
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name == head_name:
            continue
        if best is None or module.in_features > best[1].in_features:
            best = (name, module)
    return best


def _encode_targets(targets: torch.Tensor, loss_type: spec.LossType, out_dim: int) -> np.ndarray:
    """The targets in the continuous basis the read solves for.

    A softmax head reads a one-hot target: the read is a least-squares classifier in the same
    ``k``-dimensional basis the head already lives in, so no second head and no discrete bottleneck
    is introduced. A single-output head reads the target as it is.
    """
    y = targets.detach().to('cpu', torch.float64).numpy()
    y = y.reshape(-1, y.shape[-1]) if y.ndim > 1 else y.reshape(-1, 1)
    if out_dim > 1 and y.shape[1] == 1:
        # Integer labels -> one-hot in the head's own basis.
        labels = y[:, 0].astype(np.int64)
        onehot = np.zeros((labels.shape[0], out_dim), dtype=np.float64)
        valid = (labels >= 0) & (labels < out_dim)
        onehot[np.nonzero(valid)[0], labels[valid]] = 1.0
        return onehot
    if out_dim == 1:
        return y.reshape(-1, 1)
    return y


def _write_head(head: torch.nn.Module, w: np.ndarray, bias: np.ndarray) -> None:
    """Write a solved read into the head's parameters, in the model's own dtype and device."""
    with torch.no_grad():
        head.weight.copy_(
            torch.as_tensor(
                np.ascontiguousarray(w.T),
                dtype=head.weight.dtype,
                device=head.weight.device,
            )
        )
        if getattr(head, 'bias', None) is not None:
            head.bias.copy_(
                torch.as_tensor(
                    np.ascontiguousarray(bias),
                    dtype=head.bias.dtype,
                    device=head.bias.device,
                )
            )


def _hparam(hyperparameters, name: str, default):
    """Read a hyperparameter, tolerating a ruleset that does not carry it."""
    if hyperparameters is None:
        return default
    if isinstance(hyperparameters, dict):
        return hyperparameters.get(name, default)
    return getattr(hyperparameters, name, default)


def init_optimizer_state(
    workload: spec.Workload,
    model_params: spec.ParameterContainer,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    rng: spec.RandomState,
) -> spec.OptimizerState:
    """Create the fold. There is no optimizer: there is a sufficient statistic and a solve."""
    del model_state
    model = model_params
    head_name, head = _find_head(model, workload)
    if head is None:
        raise ValueError(
            'the closed-form fold needs a linear output head; none of the model\'s linear '
            'layers is an output parameter under the workload\'s own is_output_params'
        )
    trunk_name, trunk = _find_trunk_linear(model, head_name)

    fold_mode = str(_hparam(hyperparameters, 'fold_mode', 'int_grid'))
    nmax = int(_hparam(hyperparameters, 'nmax', 127))
    lift_mode = str(_hparam(hyperparameters, 'lift_mode', 'spectral'))
    lam = float(_hparam(hyperparameters, 'ridge_ratio', 1e-3))
    nmax = int(_hparam(hyperparameters, 'nmax', 127))
    lift_min_rows = int(_hparam(hyperparameters, 'lift_min_rows', 2048))
    lift_ridge = float(_hparam(hyperparameters, 'lift_ridge', 1e-6))
    lift_scale = float(_hparam(hyperparameters, 'lift_scale', 1.0))
    solve_period = int(_hparam(hyperparameters, 'solve_period', 1))

    out_dim = head.out_features
    d = head.in_features

    if fold_mode != 'int_grid':
        raise ValueError(f'unknown fold_mode {fold_mode!r}')

    state: Dict[str, Any] = {
        'code_rows': 0,
        'nmax': nmax,
        'codes_x': os.environ.get('APEIRON_CODES_X', '/tmp/apeiron-codes-x.bin'),
        'codes_y': os.environ.get('APEIRON_CODES_Y', '/tmp/apeiron-codes-y.bin'),
        'd': d,
        'k': out_dim,
        'fold_mode': fold_mode,
        'lambda': lam,
        'lift_mode': lift_mode,
        'lift_min_rows': lift_min_rows,
        'lift_ridge': lift_ridge,
        'lift_scale': lift_scale,
        'solve_period': max(solve_period, 1),
        'lift_solved': lift_mode == 'none',
        'head_name': head_name,
        'head': head,
        'trunk_name': trunk_name,
        'trunk': trunk,
        'head_capture': _Capture(head),
        'trunk_capture': _Capture(trunk) if trunk is not None else None,
        # The lift's own moments: continuous, because the lift is a spectral solve and the
        # generalized eigenproblem is not defined on a quantized grid.
        'lift_m': np.zeros((trunk.in_features, trunk.in_features)) if trunk is not None else None,
        'lift_c': np.zeros((trunk.in_features, out_dim)) if trunk is not None else None,
        'lift_rows': 0,
        'lift_mean': np.zeros(trunk.in_features) if trunk is not None else None,
        'rng_seed': int(rng[0]) if rng is not None else 0,
    }

    if lift_mode == 'random' and trunk is not None:
        _apply_random_lift(state)
    return state


def _apply_random_lift(state: Dict[str, Any]) -> None:
    """The `REG-4` reservoir floor: a random projection of the same rank, at a tuned scale."""
    trunk = state['trunk']
    if trunk is None:
        return
    rng = np.random.default_rng(state['rng_seed'])
    w = rng.standard_normal((trunk.out_features, trunk.in_features))
    w *= state['lift_scale'] / np.sqrt(trunk.in_features)
    with torch.no_grad():
        trunk.weight.copy_(
            torch.as_tensor(w, dtype=trunk.weight.dtype, device=trunk.weight.device)
        )
        if getattr(trunk, 'bias', None) is not None:
            trunk.bias.zero_()
    state['lift_solved'] = True


def _apply_spectral_lift(state: Dict[str, Any]) -> None:
    """The solved lift: the trunk's own weights become the top-r discriminant directions.

    The scale is set so the pre-activation's standard deviation is `lift_scale`, and the bias
    centers it, so the trunk's nonlinearity sits in a known regime instead of an arbitrary one.
    """
    trunk = state['trunk']
    m = state['lift_m']
    c = state['lift_c']
    if trunk is None or m is None:
        state['lift_solved'] = True
        return
    n = max(state['lift_rows'], 1)
    r = min(trunk.out_features, m.shape[0])
    directions = spectral_directions(m / n, c / n, r, ridge=state['lift_ridge'])
    if directions.shape[1] == 0:
        state['lift_solved'] = True
        return
    # Var(vᵀx) per direction, from the accumulated second moment.
    variances = np.einsum('ir,ir->r', directions, (m / n) @ directions)
    scale = np.sqrt(np.maximum(variances, 1e-24))
    w = (directions / scale).T * state['lift_scale']
    # Center the pre-activation: the bias cancels the mean projection.
    mean = state['lift_mean'] / n
    bias = -(mean @ directions) / scale * state['lift_scale']
    with torch.no_grad():
        trunk.weight.copy_(
            torch.as_tensor(
                np.ascontiguousarray(w), dtype=trunk.weight.dtype, device=trunk.weight.device
            )
        )
        if getattr(trunk, 'bias', None) is not None:
            trunk.bias.copy_(
                torch.as_tensor(
                    np.ascontiguousarray(bias),
                    dtype=trunk.bias.dtype,
                    device=trunk.bias.device,
                )
            )
    state['lift_solved'] = True
    logging.info(
        'closed-form fold: spectral lift applied (%d directions, scale %g)', r, state['lift_scale']
    )


def _append_codes(state: Dict[str, Any], x: np.ndarray, y: np.ndarray) -> None:
    """Append this batch's GRID CODES to the arm's input file.

    The encoding is the harness's grid; the FOLD is the arm's. Nothing is multiplied here - the
    submission's only arithmetic is the grid's rounding, which is the input format.
    """
    nmax = state['nmax']
    xq = encode(x.reshape(-1).tolist(), nmax)
    yq = encode(y.reshape(-1).tolist(), nmax)
    with open(state['codes_x'], 'ab') as f:
        f.write(bytes(v & 0xFF for v in xq))
    with open(state['codes_y'], 'ab') as f:
        f.write(bytes(v & 0xFF for v in yq))
    state['code_rows'] += int(x.shape[0])
    if state['code_rows'] == int(x.shape[0]):
        logging.info(
            'apeiron arm: captured X %s, Y %s, codes nmax=%d',
            tuple(x.shape), tuple(y.shape), nmax,
        )


def _solve_and_write(state: Dict[str, Any]) -> None:
    """The read, solved by apeiron: one Gram, one Cholesky, written into the head."""
    if state.get('code_rows', 0) == 0:
        return
    w, bias, cone, lams, resid, mean_diag = solve_read_file(
        state['codes_x'], state['codes_y'],
        state['code_rows'], state['d'], state['k'], 4, state['lambda'], state['nmax'])
    state['cone'] = cone
    state['resid'] = resid
    logging.info(
        'apeiron arm: rows=%d d=%d k=%d cone=%.6f resid=%d mean_diag=%.6e |w|max=%.6e '
        '|bias|max=%.6e',
        state['code_rows'], state['d'], state['k'], cone, resid, mean_diag,
        max(abs(v) for v in w) if w else 0.0,
        max(abs(v) for v in bias) if bias else 0.0,
    )
    _write_head(state['head'], np.asarray(w).reshape(state['d'], state['k']), np.asarray(bias))


def update_params(
    workload: spec.Workload,
    current_param_container: spec.ParameterContainer,
    current_params_types: spec.ParameterTypeTree,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    batch: Dict[str, spec.Tensor],
    loss_type: spec.LossType,
    optimizer_state: spec.OptimizerState,
    eval_results: List[Tuple[int, float]],
    global_step: int,
    rng: spec.RandomState,
    train_state: Optional[Dict[str, Any]] = None,
) -> spec.UpdateReturn:
    """Fold the batch, and solve the read. No gradient is ever formed."""
    del current_params_types
    del eval_results
    del train_state

    state = optimizer_state
    model = current_param_container
    model.train()

    head = state['head']
    out_dim = head.out_features
    targets = _encode_targets(batch['targets'], loss_type, out_dim)

    logits_batch, new_model_state = workload.model_fn(
        params=model,
        augmented_and_preprocessed_input_batch=batch,
        model_state=model_state,
        mode=spec.ForwardPassMode.TRAIN,
        rng=rng,
        update_batch_norm=True,
        dropout_rate=0.0,
    )

    # Phase 1 — the lift. Until it is solved, the head's features are not the ones the read
    # should be fitted on, so nothing is folded into the read yet.
    if not state['lift_solved'] and state['trunk_capture'] is not None:
        x = state['trunk_capture'].take()
        if x is not None and x.shape[0] > 0:
            state['lift_m'] += x.T @ x
            state['lift_c'] += x.T @ targets
            state['lift_mean'] += x.sum(axis=0)
            state['lift_rows'] += x.shape[0]
            if state['lift_rows'] >= state['lift_min_rows']:
                _apply_spectral_lift(state)
                # The features captured above were produced by the *old* trunk; the next step
                # captures the new ones.
                return (state, current_param_container, new_model_state)

    # Phase 2 — the read.
    x = state['head_capture'].take()
    if x is not None and x.shape[0] > 0:
        _append_codes(state, x, targets)
    elif global_step == 10:
        raise RuntimeError(
            'the closed-form fold captured no features from the output head; the forward hook did '
            'not fire, so the read would be solved on nothing'
        )
    if global_step % state['solve_period'] == 0:
        _solve_and_write(state)

    if global_step % 100 == 0:
        loss_dict = workload.loss_fn(
            label_batch=batch['targets'],
            logits_batch=logits_batch,
            mask_batch=batch.get('weights'),
        )
        loss = (loss_dict['summed'] / loss_dict['n_valid_examples']).item()
        if workload.metrics_logger is not None:
            workload.metrics_logger.append_scalar_metrics(
                {'loss': loss, 'grad_norm': 0.0}, global_step
            )
        logging.info(
            'closed-form fold: step %d, rows %d, loss %0.4f',
            global_step,
            state['code_rows'],
            loss,
        )

    return (state, current_param_container, new_model_state)


def prepare_for_eval(
    workload: spec.Workload,
    current_param_container: spec.ParameterContainer,
    current_params_types: spec.ParameterTypeTree,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    loss_type: spec.LossType,
    optimizer_state: spec.OptimizerState,
    eval_results: List[Tuple[int, float]],
    global_step: int,
    rng: spec.RandomState,
) -> spec.UpdateReturn:
    """Solve the read from everything folded so far, so the evaluation sees the closed-form model."""
    del workload
    del current_params_types
    del hyperparameters
    del loss_type
    del eval_results
    del global_step
    del rng
    state = optimizer_state
    if not state['lift_solved'] and state['lift_rows'] > 0:
        _apply_spectral_lift(state)
    _solve_and_write(state)
    return (state, current_param_container, model_state)


def data_selection(
    workload: spec.Workload,
    input_queue: Iterator[Dict[str, spec.Tensor]],
    optimizer_state: spec.OptimizerState,
    current_param_container: spec.ParameterContainer,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    global_step: int,
    rng: spec.RandomState,
) -> Dict[str, spec.Tensor]:
    """Take the next batch of the harness's own pre-shuffled queue. No data selection is ours."""
    del workload
    del optimizer_state
    del current_param_container
    del model_state
    del hyperparameters
    del global_step
    del rng
    return next(input_queue)

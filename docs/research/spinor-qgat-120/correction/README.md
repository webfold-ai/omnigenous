# Corrective native two-layer reconstruction — item 120

Operately `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`.
This is separate from the [historical one-layer pilot](../README.md). Its measurements,
checkpoints, split, timing repeats and retrospective registry packet remain unchanged.
Neither [Webtrainer #27](https://github.com/webfold-ai/webtrainer/pull/27) nor
[Apeiron #43](https://github.com/webfold-ai/apeiron/pull/43) is to be merged by this worker.

The Rust experiment's `train` and `resume` commands use the two-layer network. The historical
pilot is available through `pilot-train` and `pilot-resume`. The study is paused. The last
published PubMed scores belong to the historical pilot.

## Training command

```text
spinor-qgat-experiment train pubmed.npz ind.pubmed.test.index OUT CONFIG.json
spinor-qgat-experiment resume pubmed.npz ind.pubmed.test.index OUT
```

Supply the pinned numeric archive and the original [Planetoid public test indices](https://github.com/kimiyoung/planetoid/blob/af6abf468a772cc055bec88c52e4d6f51b7c37e3/data/ind.pubmed.test.index).
The loader verifies the ordered features, labels, prepared graph and public split. Training
uses the public training labels. Each completed step saves both layers, AdamW moments, the
cosine clock and dropout settings in `OUT/last.checkpoint.json`. Resume continues from the
next update. The driver saves the final requested update and does no held-out scoring.

The configuration below illustrates the file format. Choose the model (`gatv2` or `qgat`),
architecture and training settings explicitly. These example values carry no benchmark claim.

```json
{
  "kind": "gatv2",
  "architecture": {
    "hidden_per_head": 2, "heads": [2, 2], "merges": ["concat", "mean"],
    "bias": true, "residual": true, "residual_after_activation": true
  },
  "seed": 43,
  "schedule": {"base": 0.002, "minimum": 0.0001, "updates": 2},
  "adamw": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
  "feature_dropout": 0.1, "attention_dropout": 0.1
}
```

## First corrected code slice

- [`layers.rs`](../../../../experiments/spinor-qgat/src/layers.rs) evaluates **every graph
  destination and incoming edge**, not just labeled centers. Hidden per-head channels are
  independent of class count. Both native QGAT and GATv2 have analytic parameter/input VJPs.
- [`network.rs`](../../../../experiments/spinor-qgat/src/network.rs) composes two actual
  message-passing layers: hidden concatenation, ELU, feature dropout, final class-channel
  head mean and cross-entropy. The second layer's complete input VJP flows through the first
  layer. Loss masks do not prune propagation. Output-residual placement is an explicit field;
  the post-activation policy follows Algorithm 1's ordering, while the pre-activation policy
  is a separately tested control. Hidden activated-mean merge is explicitly refused rather
  than silently changing the position of the nonlinearity.
- QGAT executes the actual Apeiron **joint five-wire / 32-complex-amplitude register** per
  edge, not a factorized state, closed-form attention surrogate or imported tensor engine.
  Each layer has its own 30 stored circuit angles. Endpoint projection is
  `P([W*x_dst || W*x_src || x_dst || x_src])`, factored into per-node linear caches only.
  Learned affine biases and projected output skips are declared reconstruction choices.
- Wire 0 remains Apeiron's LSB. P rows are now explicitly interpreted in named-wire/MSB
  order and bit-permuted at the register boundary; the transpose permutation is applied in
  reverse mode. Native `(mu1,mu2,mu3)` maps to PennyLane `Rot(mu3,mu2,mu1)`. Ranges `[1,2]`
  and chronological controls `0..4` are unchanged. A coordinate convention alone is not a
  demonstrated cause of the historical accuracy difference.
- Heads above five use distinct 32-row projection chunks, **shared angles within a layer**,
  and execution-major named-wire readouts truncated to H. `[6,4]` is executable and independently
  tested, but this chunk/parameter convention is **not attributed to the authors**. In fact,
  the paper says repeated executions use the same input; distinct P chunks are a declared
  extension used by this synthetic control, not a literal implementation of that sentence.
  The angle/head-distinctness convention is unidentified. A bounded evaluation will use
  `[4,4]`, where no such multi-execution extension occurs.
- [`optimization.rs`](../../../../experiments/spinor-qgat/src/optimization.rs) supplies common
  f64 AdamW, decoupled decay of all stored parameters and a post-update cosine clock. A whole
  proposed update is checked before mutating parameters/moments. No gradient clipping or
  hidden bias/angle decay exemption is introduced.
- The historical `Model` also no longer applies a quantum head cap to GATv2 or indexes a
  five-entry cotangent buffer for six classical heads.

## Independent controls actually executed

Python is used **only for independent controls** under `experiments/spinor-qgat/controls/`.
Candidate ingestion, graph operators, differentiation and optimization are Rust. The controls
use installed PennyLane 0.42.3, PyTorch 2.7.1+cpu and PyG 2.6.1, float64/complex128, one CPU
thread, analytic statevector (`shots=None`) and no AMP. This is a declared precision control,
not reproduction of the paper's H100 mixed-precision training.

`controls/network_reference.py` uses actual `GATv2Conv`, not a copied native operator, for
its classical arm; its quantum arm uses PennyLane `StatePrep` and
`StronglyEntanglingLayers`. Four synthetic whole-model fixtures cover both arms and both
residual placements, heads `[6,4]`, hidden per-head width 3 (merged width 18), class width 2,
nonuniform directed neighborhoods, fixed feature/attention dropout, whole logits, CE,
**every parameter gradient**, raw-input gradients, and one AdamW update from nonzero moments
and update count 4. Actual PyTorch `CosineAnnealingLR` is a separate schedule control.
Attention dropout occurs after segment softmax, without renormalization. The classical
LeakyReLU derivative at exactly zero follows PyTorch's negative slope, 0.2.

[`native-reference-02.log`](receipts/native-reference-02.log): **raw exit 0, six tests passed,
one separate finite-difference test intentionally ignored**; enclosing native compile/test
stage 2.11 s, peak RSS 225,008 KiB. These are stage resources, not fit timing or a speed claim.
Maximum absolute errors across the two residual policies:

| Quantity | Native QGAT, 4,842 fixture parameters | Native GATv2, 584 fixture parameters |
|---|---:|---:|
| Whole logits | 2.220446049250313e-16 | 1.1102230246251565e-16 |
| Cross-entropy | 4.440892098500626e-16 | 0 |
| All parameter gradients | 4.440892098500626e-16 | 1.6653345369377348e-16 |
| Raw-input gradients | 2.220446049250313e-16 | 1.3877787807814457e-16 |
| One AdamW parameter update | 1.3877787807814457e-17 | 2.7755575615628914e-17 |

Each arm visits **9 edges/layer forward and 9 edges/layer backward**, projecting all four
nodes. With rematerialized gate tapes, QGAT's layer-0 `[6]` head group has 36 forward
executions including VJP rematerialization and 18 reverse executions; layer 1 has 18 and 9.
These are counted circuit calls, not an assertion of equal FLOPs with the classical arm.
The same test also compares the per-layer attention after dropout and hidden preactivations.

Four asymmetric complex/named-wire fixtures additionally compare whole joint state, Z readouts,
all 30 angle derivatives and all 64 real/imaginary raw-input derivatives. Max state error is
`2.1510571102112408e-16`, angle error `1.700029006457271e-16`, complex-input error
`9.020562075079397e-17`. Deliberately omitting the bit permutation changes Z by
`0.19429396189508508`, so the control can detect an inconsistent boundary convention.
Fixture generation (not a fit) is recorded in
[`independent-oracle-01.log`](receipts/independent-oracle-01.log).

## Complete native QA after the first comparison

[`native-qa-03.log`](receipts/native-qa-03.log) is the next successful scoped gate:
fmt and all-target Clippy `-D warnings`, seven legacy parser/model/replay tests, the six
correction/reference tests, and the separately invoked complete two-layer finite differences:
**14 distinct Rust tests passed, raw exit 0**. The enclosing compile/lint/test stage used
17.28 s and 224,032 KiB peak RSS, not PubMed training resources. Two-layer central differences
used epsilon `1e-6` and checked every stored parameter and all 12 raw-input coordinates/arm:

| Arm | Parameters checked | Parameter max absolute error | Input max absolute error |
|---|---:|---:|---:|
| QGAT | 4,842 | 5.191183878160838e-10 | 1.5428047728249794e-10 |
| GATv2 | 584 | 2.0067359579600819e-10 | 1.711199515419537e-10 |

`native-qa-01.log` records five legacy indexed-loop Clippy errors; those were repaired with
bounded iterators, not changes to the two-layer mathematical operator. `native-qa-02.log`
yielded the busy Cargo lock (75) without running tests; `native-qa-03.log` is the approved
handoff/retry. The separately ignored pinned-data test was not included in this 14-test count.

## Executable regressions and scope

- [`historical-red-fixture.rs.txt`](receipts/historical-red-fixture.rs.txt) preserves the fresh
  failing fixture source used by [`model-red-02.log`](receipts/model-red-02.log). The original
  guard rejected six classical heads. Removing the guard alone then exposed a five-entry
  gradient-buffer panic in [`classical-buffer-red.log`](receipts/classical-buffer-red.log).
- The directed `0→1→2` chain with self-loops must yield final target logits `[0.25,-0.25]`.
  The one-layer model instead returns `[0,0]` and is insensitive to node 0. The two-layer
  regression now passes and checks the nonzero node-0/input and first-layer-weight derivative
  `-0.5/(1+exp(0.5))`, all-node projection and both layers' forward/backward edge counts.
- A node permutation passes only with corresponding feature, edge, label, feature-dropout,
  attention-dropout and loss-mask permutations. Retaining the old loss indices is a
  detectable counterexample. This does **not** prove real PubMed row identity by itself.
- Apeiron normalization revision
  [`6b02161d5bd71503858da2ef8d43e7a618717a64`](https://github.com/webfold-ai/apeiron/commit/6b02161d5bd71503858da2ef8d43e7a618717a64)
  replaces the confirmed tiny-norm floor/overflow behavior with factored maximum-component
  scaling and a fallible, scaled VJP. Nine native tests passed there, including smallest
  subnormal/large finite inputs and extreme cotangents. Red/green receipts are retained
  in this directory and the Apeiron PR. This does not establish a causal accuracy effect.
- `model-red.log` is an earlier **setup failure**, not numerical red evidence.
  `native-reference-01.log` is a lock yield (75), not a model failure; the requested retry
  is the successful `native-reference-02.log`. Scoped lint and larger native numerical
  gates are recorded separately, not retroactively counted in that six-test result.

## Source and evaluation boundary

The audited source is **arXiv:2508.17630v3**, Figure 1, equations 9–15 and Appendix A.2.
Appendix A.2 identifies two PubMed graph layers; it reports a grid, not an identifiable winning
configuration: LR `{0.01,0.002,0.001,0.0001}`, hidden `{8,16,32}`, dropout
`{0.3,0.4,0.5,0.6}`, strong-entanglement depth `{2,3,4}`, heads including `[6,4]`,
`[4,1]`, `[4,4]`; AdamW, cosine scheduling, H100 and AMP. These fields do not identify
which run produced 79.2, the public masks/row order, seed list, epochs, scheduler horizon/minimum,
weight decay, activation/bias/dropout/skip details or the above-five-head parameter convention.
No attributable author implementation was established by the inspected paper/source links and
saved public identifier/title/author searches; no author was contacted. Figure 1's two-block
CNOT template is the implemented variant; §3.2's controlled-phase/additional-Ry description
is not silently combined with it. The original winning experiment remains unidentifiable.

The experiment accepts a caller-specified reconstruction. Its public masks are tied to digests
of the original feature rows, labels, prepared edges and test indices. The cohort runs proposed
in December remain paused. The existing Lean circuit laws apply to exact real/complex arithmetic.

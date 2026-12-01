# Native, trainable five-wire graph attention — item 120

Operately: `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`.
This independent Cargo package stays inside Webtrainer but does **not** resolve/build the large
serving workspace. It consumes the immutable `apeiron-spinor` git package in `Cargo.toml`/`Cargo.lock`.
Candidate paths contain no path override, Python bootstrap, foreign ML runtime, tensor/autograd
engine or converted dataset. Python under `controls/` is an isolated **independent reference**, not
a candidate ingestion, training, conversion or initialization dependency.

## Corrective two-layer implementation (v3; evaluation pending)

`src/layers.rs` and `src/network.rs` now provide full-graph two-layer native QGAT/GATv2,
class-independent hidden channels, concatenation/ELU/explicit residual placement, feature and
after-softmax attention dropout, final head mean, and complete analytic second-hop VJPs.
`src/optimization.rs` adds matched AdamW/cosine. The pinned Apeiron revision `6b02161` includes
stable factored normalization and fallible VJPs. Named-wire projection order is explicit;
`[6,4]` is tested under a declared chunk/shared-angle reconstruction convention, not claimed
author code. Both whole models match independent PennyLane/PyG logits, all parameter/input
gradients and one optimizer update; see the [correction receipts and limitations](../../docs/research/spinor-qgat-120/correction/README.md).

**The corrected PubMed study is paused.** The experiment's `train` and `resume` commands
run the two-layer network using a caller-supplied training configuration and verified public
indices. See the [command and configuration](../../docs/research/spinor-qgat-120/correction/README.md#training-command).
The old checkpoint replay requires its immutable executing source, not the newly pinned binary.

## Historical candidate and baseline

Based on [arXiv:2508.17630v1](https://arxiv.org/html/2508.17630v1), Fig.1 and §3.2:

1. Sparse L1-normalized node features `x`; learned multi-head value projection `v = W x`.
2. For destination `i` and source `j`, exactly `P([v_i || v_j || x_i || x_j])`, with learned
   separate destination/source column slices, to 32 real amplitudes. The implementation factors
   this linear map into per-node endpoint caches; it does not factor the quantum state.
3. L2 normalization to a **joint 32-complex-amplitude register** (five wires). Zero/nonfinite norms
   are errors, not silently replaced inputs. Local rotations create and retain complex phase.
4. Two Z-Y-Z + CNOT blocks from Apeiron's actual elliptic `Cell`/register source. Wire 0 is the low
   bit. Each wire executes mu3 (Z), mu2 (Y), mu1 (Z), naming matrix order `Rz(mu1) Ry(mu2) Rz(mu3)`.
   After all local actions in a block, CNOT controls execute chronologically `0..4`, target
   `(control + range) % 5`, ranges `[1,2]`. Thirty global, trainable angles, not new angles per edge.
5. Per-wire Z expectations are logits; use the first H wires, `1 <= H <= 5`, one circuit execution.
   No extra logit activation or adjustable logit temperature. Segment softmax over each destination's
   complete source neighborhood; learned per-head values, mean merge, learned class bias.
6. All circuit angles, W, P and bias train end-to-end using native analytic reverse mode and Adam.

The native GATv2 arm uses `a_h^T LeakyReLU(W_left,h x_i + W_right,h x_j)` (slope 0.2), with
`W_right` also the learned value map, the same mean merge/class bias and head/output widths.
Both arms use the same full graph, split, preprocessing, optimizer/rate, seed, update count and
validation-only checkpoint selection. Parameter counts differ and are reported, not hidden.

**Scope:** one final graph-attention layer, four heads, three value channels/head on PubMed;
no dropout, residual, weight decay, early stopping or hyperparameter search in either arm.
This is a narrow trainable experiment, **not** the paper's tuned two-layer benchmark reproduction.
We choose Fig.1's CNOT ansatz explicitly; §3.2 Eq.8 also mentions controlled-phase/additional-Ry
variants, which are not silently combined with it. State simulation is classical CPU work;
there is no quantum-hardware or quantum-advantage claim. Item 119's frozen check and Webtrainer's
sequence-memory “spinor” code are not used as candidate evidence.

## Data and split provenance

PubMed's numeric CSR archive is pinned to graph2gauss revision
`240248289d38c22ba28ea8e56b7d6873e291499b`, file `data/pubmed.npz`:

```
https://raw.githubusercontent.com/abojchevski/graph2gauss/240248289d38c22ba28ea8e56b7d6873e291499b/data/pubmed.npz
sha256 7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f
```

The native Rust reader accepts its stored ZIP/little-endian numeric NPY arrays, never pickle;
checks the archive digest, schema and CSR bounds; preserves all 19,717 nodes, 500 input features,
three labels and 988,031 nonzero features. Row-L1 normalization, symmetric deduplication and exactly
one self-loop produce 108,365 directed attention edges. Retrieval uses verified TLS. The original
LINQS endpoint failed certificate verification and the DGL endpoint failed TLS; neither was bypassed.
An initial schema mismatch (integer adjacency weights) was rejected, then fixed in the native reader.

Split: SplitMix64/Fisher–Yates, split seed 120; 20 training nodes/class (60 total), 500 validation,
1,000 held-out test, all disjoint. This is a declared experimental split, **not** the paper's or
Planetoid's public split. Full source neighborhoods are retained, not an induced 60-node subgraph.
The serialized split and digest accompany the receipts. Label-stratified partitions are fixed
before either fit. Held-out test scores are computed only after selecting minimum validation
cross-entropy (epoch 0 included; strict improvement/earliest tie), never to choose weights.

## Reproduce (on an approved build/fit host)

```sh
cd experiments/spinor-qgat
cargo test --locked -j1 -p spinor-qgat-experiment --lib --test native -- --nocapture
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin spinor-qgat-experiment
BIN=${CARGO_TARGET_DIR:-target}/release/spinor-qgat-experiment
"$BIN" fetch pubmed.npz
cargo test --locked -j1 -p spinor-qgat-experiment --test native pinned_pubmed_native_ingestion -- --ignored --nocapture
"$BIN" inspect pubmed.npz
"$BIN" bench pubmed.npz qgat 8
"$BIN" bench pubmed.npz gatv2 8
"$BIN" pilot-train pubmed.npz qgat qgat-result 100 120
"$BIN" pilot-train pubmed.npz gatv2 gatv2-result 100 120
"$BIN" pilot-resume pubmed.npz qgat-result/last.checkpoint.json resumed-result
```

Set `CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1 CARGO_INCREMENTAL=0`.
Do not run desktop builds/fits when the local guard refuses. The actual remote stages use
`scripts/spinor_qgat/{remote-gate,probe-stage,pilot-stage}.sh`, both nonblocking heavy locks, one
CPU, owned Cargo cache/target, process-group-only RSS/disk guards and finite wall limits. The
installed box wrapper's original protections remain intact.

`last.checkpoint.json` contains current parameters, Adam moments/update count, initial/best
parameters, configuration, split, dataset digest and history in an integrity-hashed envelope.
JSON float-roundtrip parsing is enabled. Best parameters are for evaluation, not a resumable best
optimizer snapshot. Training has no post-initialization randomness. Resume validates identity,
shapes, partitions, budget and finite parameters. This is integrity checking, not cryptographic authentication.

## Evidence and boundaries

Apeiron's independent dense-matrix oracle checks phase/state/Z parity, entanglement, all 30 angle
and 64 complex-input derivatives, plus normalization. Webtrainer checks all 560 toy QGAT parameters
(including every projection slice and angle) by central differences, every toy GATv2 parameter,
raw-path preservation, logits/segment weights/value aggregation, genuine learning/angle updates,
exact checkpoint replay, corrupt-checkpoint refusal and native pinned-data ingestion.

Receipts and raw exits live in `docs/research/spinor-qgat-120/`. Throughput counts logical supervised
edge passes divided by forward + analytic backward + Adam wall time, including full-graph projection
preparation but excluding validation/test/checkpoint IO. Memory is per-process Linux VmHWM and
independent `/usr/bin/time -v`, including ingestion/evaluation, not falsely labeled training-only memory.
The fit is single seed and update-matched, not time- or parameter-matched. Exact Z logits lie in
[-1,1], limiting any pairwise attention-weight ratio in a segment to exp(2); this is a real restriction.
The five last-block mu1 Z rotations are measurement-redundant through the CNOT permutation;
25/30 angle updates exceed 1e-8 in the measured fit, not all 30 independent observable directions.

The Lean native-law map has explicit real/complex versus f64/extraction/AD exclusions. Do not infer
floating-point training correctness from the older i64 register refinement or from a norm-only check.

`src/bin/registry_export.rs` is a separate native metadata tool: it exports already-retained
receipts/captures to iotaDB's existing `ptyktos-experiments` adapter, explicitly retrospectively.
It does not fit/evaluate or write the shared registry. See the evidence directory's registry package
for source contracts, original timestamp provenance and the required separate ingest/readback.

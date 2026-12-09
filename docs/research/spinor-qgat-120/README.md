# Native trainable QGAT — historical one-layer PubMed pilot

**SUPERSEDED as a paper accuracy/throughput comparison.** The immutable pilot below is a
methods/limitations control. [Corrective two-layer code and independent controls](correction/README.md)
are tracked separately; they are not new PubMed fit results or a shared-registry declaration.

## Interpretation for the paper

The pilot verified the joint five-wire circuit and the derivatives of a one-layer model. It omitted the hidden graph-attention layer. Each update visited 245 inbound edges at 60 labeled destinations, so a feature two hops away could never change a target logit. Both arms also tied head width to the number of classes, capped heads at five, and used a custom split and fixed-rate Adam. The held-out counts and timings below describe that implementation. We withdraw their use as a comparison with Table 1 of the original study.

**Methods/limitations case:** the register and toy gradients passed numerical tests, yet training evaluated only 245 incoming edges per update at 60 labeled centers and contained no hidden message-passing layer. Layer depth, split, head width, dropout and optimizer differed together; this pilot cannot assign a causal accuracy penalty to any one of them. Preserve and cite its [executed source](https://github.com/webfold-ai/webtrainer/commit/bb64620c35b6bc6724eda38d1ac601ba8cbc860d), [split](receipts/pubmed/trial-1/qgat/split.json), [timing receipts](receipts/pubmed/timing-summary.json) and [checkpoints](#checkpoint--replay-links) as a historical engineering control, not a paper accuracy/throughput comparison.

The authors report five-run PubMed accuracy of 79.2 ± 0.62% for QGAT and 78.5 ± 0.38% for GATv2. Their protocol uses two graph-attention layers, AdamW and a cosine schedule. A corrected result requires a separately identified run on the matched graph workload. [Table 1 and Appendix A.2, v3](https://arxiv.org/pdf/2508.17630v3)

Operately `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`.
[Webtrainer PR #27](https://github.com/webfold-ai/webtrainer/pull/27) ·
[Apeiron PR #43](https://github.com/webfold-ai/apeiron/pull/43). Neither is to be merged by this worker.

## Pinned executing sources

- Webtrainer candidate/baseline/training/data source:
  [`bb64620c35b6bc6724eda38d1ac601ba8cbc860d`](https://github.com/webfold-ai/webtrainer/commit/bb64620c35b6bc6724eda38d1ac601ba8cbc860d).
- Immutable git dependency actually resolved/executed:
  [`apeiron-spinor@51ea4af041a5d3e4f7485219df3dd1bcc828bcc8`](https://github.com/webfold-ai/apeiron/commit/51ea4af041a5d3e4f7485219df3dd1bcc828bcc8).
- Checked law-map source:
  [`d0b98a75daac25bbd3bd821bf4955d2ea4f0dfe6`](https://github.com/webfold-ai/apeiron/commit/d0b98a75daac25bbd3bd821bf4955d2ea4f0dfe6).
  Historical proof/lint evidence through `d178274` did not change the executed arithmetic.
  The later [normalization correction](correction/README.md) at `6b02161` is separate and did
  **not** execute these fits. No path-only dependency is substituted for either immutable git pin.
- `receipts/pubmed/trial-*/{source,input-binary}.sha256` pin exact Rust/Cargo/test and binary/data
  bytes. The timing-repeat stage rebuilds first and refuses to fit unless binary/input hashes
  reproduce the original. All six arm/repetition final parameter digests match their arm's original.

## Architecture / scope

See [`experiments/spinor-qgat/README.md`](../../../experiments/spinor-qgat/README.md) for equations,
parameter layout, all commands and checkpoint semantics. This is a real joint 32-complex-amplitude,
five-wire state using Apeiron elliptic-cell arithmetic, not five independent Bloch states.
Raw and learned endpoint paths, L2 encoding, two trainable Z-Y-Z/CNOT blocks (ranges 1,2;
chronological controls 0..4), per-wire Z logits, destination-segment softmax and learned values.
All projection/value/angle gradients and Adam updates are native Rust, not a quantum-library or
Python training wrapper. Four heads share one circuit execution per edge; heads never exceed wires.

Both arms use one final attention layer, four heads, three value channels/head, mean merge and
class bias; f64, no dropout/residual/weight decay/search; 100 full-batch Adam updates, rate 0.02,
initialization seed 120. GATv2 uses learned left/right projections and slope-0.2 LeakyReLU attention.
Budgets are update-matched, not parameter- or time-matched.

This is **not** the paper's tuned two-layer benchmark or public Planetoid split, and makes no
quantum-hardware or advantage claim. We explicitly choose Fig.1's CNOT variant, not §3.2 Eq.8's
alternative controlled-phase/additional-Ry construction. Item 119's frozen fixture is not evidence
for this candidate. Exact Z logits are bounded in [-1,1], limiting pairwise segment attention ratios
by exp(2). Five final mu1 Z rotations are measurement-redundant through the CNOT permutation:
30 stored angle parameters, **25 updates above 1e-8**, the other five at most **2.526e-11** in this
fit; see `receipts/pubmed/angle-update-audit.json`. No claim that all 30 observable directions learn.

## Real PubMed provenance / selection

Pinned source and retrieval negatives: [`sources/manifest.json`](sources/manifest.json).
Archive SHA256 `7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f`.
Native numeric NPZ/CSR ingestion (never pickle): **19,717 nodes, 500 features, three classes,
988,031 feature nonzeros, 108,365 directed edges including self-loops**. Sparse row-L1 normalization;
symmetrized, sorted, deduplicated full neighborhoods and exactly one self-loop/node.

SplitMix64/Fisher–Yates, split seed **120**: 20 train/class (**60 train**), **500 validation**,
**1,000 held-out test**, disjoint; 18,157 other nodes still provide transductive source features.
Full neighborhoods, not an induced training-node subgraph. Full split IDs are committed in
`receipts/pubmed/trial-1/{qgat,gatv2}/split.json`.

**Split SHA256: `ccff459230f24d5e64c4ccfaa9810a084f72bc302eebc4f56b3de5ba757d83f8`.**

Label-stratified partitions are fixed before either fit. **Minimum validation cross-entropy only**
selects weights, epoch 0 included, strict improvement/earliest tie. Both arms select epoch **100**.
Held-out test scores are computed after selection and do not influence it. Histories, selected/final
parameter digests and example real-edge logits/weights are committed alongside the split.

## Measured result — one seed, three timing repetitions

Approved remote host `ctown-admin@10.0.63.10`, AMD Ryzen 7 5700X, one CPU (affinity CPU 0),
Rust 1.96.0/LLVM 22.1.2; see `receipts/runtime.txt`. Both nonblocking heavy locks, original disk
floor and wrapper protections retained. These are three identical-seed timing repetitions, **not
three accuracy seeds**. Source/binary/parameter identities were checked, with no tuning between runs.

| Metric | Native QGAT | Native GATv2 |
|---|---:|---:|
| Parameters | 38,801 (30 angles) | 12,015 |
| Initial → selected training CE | 1.09884024 → 0.34599316 | 1.09885471 → 0.34902477 |
| Selected validation CE / accuracy | 0.81331445 / 67.4% | 0.78840873 / 69.4% |
| Held-out test CE / accuracy | 0.79680575 / **70.4% (704/1000)** | 0.77922837 / **70.2% (702/1000)** |
| Training seconds, individual trials | 4.729376, 4.526701, 5.105752 | 1.533560, 1.513506, 1.541560 |
| Training seconds, mean [min,max] | **4.787276 [4.526701,5.105752]** | **1.529542 [1.513506,1.541560]** |
| Edges/s, mean [min,max] | **5,130.41 [4,798.51,5,412.33]** | **16,018.82 [15,893.00,16,187.58]** |
| Validation seconds, mean | 4.816803 | 1.486336 |
| Full process wall seconds, individual | 11.01, 10.57, 11.76 | 3.56, 3.52, 3.57 |
| Full process wall seconds, mean [min,max] | 11.1133 [10.57,11.76] | 3.5500 [3.52,3.57] |
| Process peak RSS KiB, range | 59,008–59,136 | 59,136–59,136 |

Each fit executes exactly 100 updates and **24,500 logical supervised edge passes** (245/update).
Training timing is forward + analytic backward + Adam, including full-graph projection preparation;
it excludes validation/test/checkpoint IO. Per-process VmHWM and independent `time -v` include
loading, fit, selection and evaluation: **not** isolated training-tensor memory. The archive loader
can dominate that peak. `receipts/pubmed/timing-summary.json` aggregates the unrounded native
receipts; per-trial raw `process-time.txt` is beside each receipt.

**Negative finding:** QGAT takes approximately **3.13× mean training time** and 3.23× parameters,
with worse validation/test CE. The two-node test-accuracy difference at one seed is not evidence
of an advantage. No accuracy significance or public-benchmark reproduction is claimed.

Probe: 8 destinations / 45 real edges; QGAT backward 0.051739752 s, GATv2 0.016699210 s including
full-graph caches. Initial paired pilot stage: 14.59 s, raw exit 0, +6 MiB disk. Two timing repeats
including rebuild: 33.11 s, exit 0, +10 MiB disk. Both fit stages used one CPU, 4 GiB group RSS cap,
1 GiB incremental disk cap and 900 s limit; no truncation or desktop fitting.

## Native and Lean evidence

- `receipts/webtrainer-gate-01.log`: **7 native tests (5 model/replay + 2 parser/split)**, max absolute central-difference error
  `1.4378e-10` over **all 560** toy QGAT parameters; `9.1459e-11` over **all 38** toy GATv2
  parameters. Literal raw+projected concatenation/logits/segment weights/value aggregation,
  angle/projection updates, synthetic loss **0.71738063 → 0.08568327**, exact interrupted
  checkpoint parameter/moment/selected-weight replay and corruption refusal.
- `receipts/webtrainer-probe-02.log`: both parser unit tests plus pinned real-data ingestion,
  graph symmetry/deduplication/self-loops and feature normalization; release build and actual backward probes.
- `receipts/apeiron-native-final.log`: scoped fmt + Clippy with `-D warnings`, **5 parity/gradient
  tests**, raw exit 0 at `985a4e9aeb077db76864b7390579c610cbba8ffd`.
- `receipts/mutation-{red,restored-green}.log` / `mutation-provenance.txt`: executing Rz sign
  flipped only in an owned throwaway copy; parity fails (exit 101; 0.0959772478 vs 0.1111728909),
  exact original source restored/hash matched and the same test passes (exit 0). Not just a fixture-only negative check.
- `receipts/lean-gate-10.log`: **17 audited statements**, actual final module exit 0, standard
  axiom cone only. Native real elliptic-cell/complex map, Ry/Rz half-angle signs, Z-Y-Z order/norm,
  joint 32-state dimension and Hilbert Z readout, literal ranges and ordered reversible CNOT laws.
  Canonical imports are checked once and reused unchanged with source/object hashes.
  Lean 4.31.0, Mathlib `fabf563a7c95a166b8d7b6efca11c8b4dc9d911f`, final bridge SHA256
  `d4b8f4f34da61d05c2d8b1c9f73db1eeaf419d2aa5fe82fe915cdd2c6e75d036`,
  `-j1 -M5500 -DwarningAsError=true -DautoImplicit=false`; final gate 4.27 s / 3,600,176 KiB,
  approved 6 GiB aggregate cap, same locks and finite windows. Earlier resource/proof/linter
  failures remain in logs. **Not** f64 extraction/refinement, normalization/AD/optimizer,
  Rust loops, allocation, compiler, ABI/driver/GPU correctness; i64 register refinement does not transfer.

## Checkpoint / replay links

`receipts/pubmed/trial-1/{qgat,gatv2}/last.checkpoint.json.gz` are committed native checkpoint
bytes with deterministic gzip transport; digests in `receipts/pubmed/CHECKPOINT-SHA256SUMS`.
They contain model/Adam/current/best/initial state, budget, full split and history. Completed
100-update checkpoints replay selection/evaluation without adding updates. The native test named
`checkpoint_resume_is_bitwise_replay_and_digest_corruption_refuses` exercises actual interruption
and remaining optimizer updates, not just final-state reload.

From the repository root, on an approved host:

```sh
# Run from this evidence checkout; set a SEPARATE approved historical source checkout.
ROOT=$PWD
sha256sum -c docs/research/spinor-qgat-120/receipts/pubmed/CHECKPOINT-SHA256SUMS
: "${HISTORICAL_SOURCE_ROOT:?Set the approved checkout of the historical executing source}"
test "$(git -C "$HISTORICAL_SOURCE_ROOT" rev-parse HEAD)" = bb64620c35b6bc6724eda38d1ac601ba8cbc860d
cd "$HISTORICAL_SOURCE_ROOT/experiments/spinor-qgat"
cargo test --locked -j1 -p spinor-qgat-experiment --lib --test native -- --nocapture
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin spinor-qgat-experiment
BIN=${CARGO_TARGET_DIR:-target}/release/spinor-qgat-experiment
"$BIN" fetch pubmed.npz
cargo test --locked -j1 -p spinor-qgat-experiment --test native pinned_pubmed_native_ingestion -- --ignored
"$BIN" train pubmed.npz qgat qgat-result 100 120
"$BIN" train pubmed.npz gatv2 gatv2-result 100 120
gzip -dc "$ROOT/docs/research/spinor-qgat-120/receipts/pubmed/trial-1/qgat/last.checkpoint.json.gz" > qgat-last.json
"$BIN" resume pubmed.npz qgat-last.json qgat-replayed
```

Set build/Rayon/test threads to 1. Actual bounded remote invocations use `box-run` and
`scripts/spinor_qgat/{remote-gate,native-test-stage,probe-stage,pilot-stage,repeat-stage}.sh`.
No desktop build/fit when its guard refuses. Native fetch uses verified TLS; no Python conversion.

## PR checks and registry status

Initial PR checks were inspected, not declared green: Webtrainer's existing core-pins/dep-sourcing
jobs cannot resolve the checkout action SHA; validator cannot find `python/uv.lock`. Apeiron's
whole-tree format check lists untouched files, whole-crate tests hit 19 GPU Kb/() type errors,
and proof bootstrap rejects the translator identity before Lean. The scoped package's inherited
private-embedding expectation and two test style lints were corrected and checked green above.
No workflow, unrelated GPU code, bootstrap identity or policy guard was changed.

The original pilot was **not declared in a shared experiments registry**. Retrospective recording
was requested later. Operately/PRs/this evidence directory are not that registry. iotaDB
`experiment_record` ingest is the authoritative writer; Nexus is a read-only view and staging has
no configured shared directory. The shared destination/custody is pending coordinator verification;
no record has been written and there is no registry-assigned run ID or preregistration claim.
The prepared [native retrospective ingest package](registry/README.md) pins the existing adapter,
retains all six raw captures/hashes and exact readback tuples, and passes three exporter tests.
Its expected IDs are not actual registrations; publication is independent of destination readiness.
Original UTC start was not recorded. Any original artifact mtime or enclosing stage time is
identified by that actual provenance, not presented as a measured original start time.

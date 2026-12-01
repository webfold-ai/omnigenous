## Item 120 — runnable native candidate and measured comparison
Operately: `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`. **Do not merge.**

Independent Cargo package `experiments/spinor-qgat` consumes immutable [`apeiron-spinor@51ea4af041a5d3e4f7485219df3dd1bcc828bcc8`](https://github.com/webfold-ai/apeiron/commit/51ea4af041a5d3e4f7485219df3dd1bcc828bcc8), companion [Apeiron PR #43](https://github.com/webfold-ai/apeiron/pull/43). Joint 32-complex-amplitude/five-wire register, two explicit Z-Y-Z/CNOT blocks/ranges/order, raw+projected endpoint path, normalized amplitude encoding, Z logits, segment softmax and trainable values. Native analytic backward/Adam, GATv2, numeric NPZ ingestion and exact interrupted-checkpoint replay. No Python/foreign ML runtime, independent-Bloch surrogate or Item-119 frozen candidate evidence.

**[Committed result, full receipts and replay commands](https://github.com/webfold-ai/webtrainer/blob/yokoszn/spinor-qgat-120/docs/research/spinor-qgat-120/README.md)** · [Implementation/CLI guide](https://github.com/webfold-ai/webtrainer/blob/yokoszn/spinor-qgat-120/experiments/spinor-qgat/README.md).
Tested fit source is [`bb64620c35b6bc6724eda38d1ac601ba8cbc860d`](https://github.com/webfold-ai/webtrainer/commit/bb64620c35b6bc6724eda38d1ac601ba8cbc860d); subsequent changes attach evidence, commands and a separate retrospective metadata exporter, not another fit/model change.

## Evidence
- **7 native tests (5 model/replay + 2 parser/split)**; central differences over all 560 toy QGAT parameters (max abs `1.4378e-10`) and all 38 toy GATv2 parameters (`9.1459e-11`). Literal raw+projected equation, logits/segment weights/value aggregation, real angle updates and synthetic learning `0.71738063 → 0.08568327`.
- In addition, pinned native PubMed ingestion passed; both parser/split tests passed again at the schema-correction gate. Apeiron's five tests cover independent dense-matrix complex phase/state/Z, entanglement, all 30 angle and 64 complex-input derivatives; executing-source mutation red101 / exact restoration green0.
- Companion **17 checked Lean statements**, standard-axiom audit, exact real/complex signs/order/norm, joint Z/readout and CNOT laws. **Not** f64 extraction/AD/optimizer/compiler/GPU correctness.
- Native retrospective exporter: **3 tests**, six verified report/sidecar packages; no registry write or model evaluation in export.

## Paired PubMed result — ONE accuracy seed, THREE timing repetitions
All 19,717 nodes, 500 features, 108,365 directed/self-loop edges; 60 train (20/class), 500 validation, 1,000 held-out test. Complete source neighborhoods. Split seed120; SHA256 **`ccff459230f24d5e64c4ccfaa9810a084f72bc302eebc4f56b3de5ba757d83f8`**. Pinned archive SHA256 `7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f`.

Both arms: one layer, four heads, f64, seed120, 100 Adam updates/rate0.02, no dropout/residual/weight decay/search. **Minimum validation CE only**, epoch0 included/strict improvement/earliest tie; both select100. Test scores computed after selection. Checkpoints, all split IDs, histories, edge examples and source/binary/parameter digests are committed.

| | QGAT | GATv2 |
|---|---:|---:|
| Parameters | 38,801 | 12,015 |
| Train CE initial → selected | 1.09884024 → 0.34599316 | 1.09885471 → 0.34902477 |
| Validation CE / accuracy | 0.81331445 / 67.4% | 0.78840873 / 69.4% |
| Test CE / accuracy | 0.79680575 / 70.4% (704/1000) | 0.77922837 / 70.2% (702/1000) |
| Train seconds mean [min,max] | 4.787276 [4.526701,5.105752] | 1.529542 [1.513506,1.541560] |
| Mean logical edges/s | 5,130.41 | 16,018.82 |
| Process wall seconds mean [min,max] | 11.1133 [10.57,11.76] | 3.5500 [3.52,3.57] |
| Process peak RSS KiB range | 59,008–59,136 | 59,136–59,136 |

Training timing includes forward/backward/Adam and all-node projection preparation, excludes validation/test/checkpoint IO; 24,500 supervised edge passes/fit. Process RSS independently checked by time-v includes ingestion/evaluation. One CPU, shared locks, finite RAM/disk/time guards. Rebuilt binary/input hashes and final parameter hashes match across all repetitions.

**Negative:** about3.13× mean training time, 3.23× parameters, worse validation/test CE. Two more correct test nodes at one seed are not evidence of an advantage. Not a tuned two-layer/paper/public-split reproduction. Exact Z logits bound relative segment weights by exp(2); five final Z angles are measurement-redundant (25/30 updates >1e-8). No quantum hardware/advantage claim.

## Registry and PR checks
[Retrospective ingest package/contract/readback selectors](https://github.com/webfold-ai/webtrainer/blob/yokoszn/spinor-qgat-120/docs/research/spinor-qgat-120/registry/README.md) is published independently of routing readiness. Original runs were **not** declared; original UTC start is unknown and artifact mtimes are labeled. Shared iotaDB destination/custody is pending; expected IDs are **not** actual registrations. No Nexus config change or demo registry is substituted.

Repository-wide checks were monitored, not asserted green: existing checkout action SHA cannot resolve in core-pins/dep-sourcing; validator lacks `python/uv.lock`. No workflow edits. Scoped Rust tests/commands and raw failures are committed. Companion whole-tree GPU/format/bootstrap failures are documented separately.

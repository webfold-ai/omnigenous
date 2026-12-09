## Native joint register + normalization correction (item 120)

**Do not merge.** Current correction revision `6b02161d5bd71503858da2ef8d43e7a618717a64`
fixes the confirmed finite-normalization floor/overflow defect with maximum-component scaling,
a factored normalization token and fallible scaled VJP. **Nine scoped native tests**, fmt and
Clippy passed (1.44 s / 145,064 KiB); red/green boundary fixtures include smallest subnormals,
huge finite vectors and explicitly unrepresentable derivatives. No causal accuracy effect is claimed.
[Correction evidence](https://github.com/webfold-ai/apeiron/blob/yokoszn/spinor-qgat-120/docs/spinor-qgat-120/correction.md).

Downstream [Webtrainer #27](https://github.com/webfold-ai/webtrainer/pull/27) now pins this revision
and has independently matched actual native two-layer QGAT/GATv2 to PennyLane/PyG in f64,
including named wires, complex states, every parameter/input derivative and an AdamW update.
Its historical one-layer PubMed comparison is **withdrawn as a paper comparison** and retained
as methods/limitations evidence. No corrected PubMed fit is claimed yet; current circuit Lean
laws still do not establish f64/AD/optimizer/compiler refinement.

## Archived historical implementation and evidence

The old revision/timings below identify what ran historically, not the new normalization source.

Operately: `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`. **Do not merge.**

`numeric::register::spinor` uses the actual parent `Cell<Rounded>::mul(Sigma::Elliptic, ...)` for complex phases and both Ry quadratures: 32 joint amplitudes, five wires, two explicit Z-Y-Z/CNOT blocks, ranges/order, Z readout, normalization and analytic angle/input VJP. Not independent Bloch states or a frozen arithmetic fixture.

The narrow `apeiron-spinor` package source-shares parent cell/scalar/register files via `#[path]`, private cell/scalar modules and one shared test source. No copied arithmetic, engine/GPU dependency, default-feature or workflow change. [Webtrainer PR #27](https://github.com/webfold-ai/webtrainer/pull/27) historically resolved and executed immutable native revision `51ea4af041a5d3e4f7485219df3dd1bcc828bcc8`; historical law-map/lint/test-style/evidence commits through `d178274` left that arithmetic unchanged. The normalization correction above is separate.

## Checked evidence
- **5 native parity/gradient tests pass**, independent dense 32x32 tensor-product control: complex phase/state/Z, entanglement from separable input, chronological CNOTs, all 30 angle/64 complex-input finite differences and normalization. Executing-source Rz-sign mutation fails101; exact source hash restored, same test passes0.
- Latest scoped **fmt + Clippy `-D warnings` + 5 tests**, exit0, 1.21s /143,700KiB, at `985a4e9aeb077db76864b7390579c610cbba8ffd`. Fixed the source-shared parent's public-API lint expectation only at the private embedding, plus two test-style lints.
- **17 actual Lean statements checked**, final module exit0, `-j1 -M5500 -DwarningAsError=true -DautoImplicit=false`; fail-closed axiom cone `{propext,Classical.choice,Quot.sound}`. Exact elliptic cell/complex map, native Ry/Rz half-angle conventions, Z-Y-Z order/norm, five-bit/32-state dimension, joint Hilbert Z readout, literal ranges and ordered reversible CNOTs. Canonical AnyRing/Qubit imported unchanged, not simplified/copied.
- Final Lean source SHA256 `d4b8f4f34da61d05c2d8b1c9f73db1eeaf419d2aa5fe82fe915cdd2c6e75d036`; final enclosing gate4.27s /3,600,176KiB, approved6GiB group cap. Exact project-resolved executable/import/object hashes, separate resource logs, flags and raw exits committed.

**[Evidence, boundaries and replay](https://github.com/webfold-ai/apeiron/blob/yokoszn/spinor-qgat-120/docs/spinor-qgat-120/README.md)**.
`cargo test --locked -j1 -p apeiron-spinor --test spinor` or `sh tools/spinor-native-stage.sh` on an approved finite-gated host. With built dependencies: `cd proof/corpus && lake build Numeric.Quantum.SpinorCircuit`; the actual prebuilt-cache/direct-Lean gate is documented. No desktop build or cold whole-Mathlib build.

## Scope / negatives
The Lean check is an **exact real/complex law map**, not f64 extraction/refinement, normalization/AD/optimizer, native indexing loops, allocation, rustc/LLVM, ABI/driver/GPU or hardware correctness. Old i64 refinement is not transferred to f64.

Parent worker and PR whole-crate gates hit 19 GPU Kb/() errors before candidate tests. The worker result was not an independently reproduced clean-base test. Whole-tree format diffs are in untouched files; proof bootstrap rejects translator identity before Lean. Those failures are retained, not repaired here. Earlier scoped Lean resource/source/linter failures were corrected before the final successful law-map check.

Downstream native Webtrainer tests check all projection/value/angle parameters on a toy graph, genuine learning and exact interrupted-checkpoint replay. **One accuracy seed**,100 updates/arm on pinned real PubMed: QGAT704/1000 correct vsGATv2702/1000, but worse validation/test CE,38,801 vs12,015 parameters. Three same-seed timing repeats give mean training4.787276s [4.526701,5.105752] vs1.529542s [1.513506,1.541560], each process at most59,136KiB. This is no advantage or tuned-paper reproduction claim. [Committed comparison/checkpoints/commands](https://github.com/webfold-ai/webtrainer/blob/yokoszn/spinor-qgat-120/docs/research/spinor-qgat-120/README.md).

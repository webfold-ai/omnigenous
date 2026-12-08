# Receipts: the algebra lane test — apeiron's book checked, hyperbolic lane pairing measured

Our runs. No llama.cpp. Code: `serving/peregrine/examples/algebra_lane_test.rs` on the lane branch
`hubert/algebra-readme-lane-test` (from `origin/main` at `b689499d`). The raw log is
[`algebra_lane_results.txt`](algebra_lane_results.txt); the exact gate sequence is
[`box-run.sh`](box-run.sh).

## What the lane tests

1. **The algebra book, against the code this repository consumes.** apeiron is pinned at
   `c4632984` in `serving/peregrine/Cargo.toml`; the unit tests re-derive the worked example of
   apeiron's `book/src/theory/algebra.md` (`z = (3, 2)`, `w = (1, 5)`, product `(13, 17)`,
   `N(z) = 5`, `N(w) = −24`, `N(zw) = −120`, upper/lower of the product `(30, −4)`), the three
   faces of `σ` (channels 0/1/2, order-free folding), the CRT idempotents (`e₊e₊ = e₊`,
   `e₊e₋ = 0`, `e₊ + e₋ = 1`, reconstruction of a cell from its halves), the `Z/2^64` kernel point
   `(2^63, 2^63) ↦ (0, 0)`, shared lane parity, and the Newton modular inverse of `N(3, 2) = 5`.
2. **The lane question, on real weights.** For each expert matrix, columns are paired and folded
   into the hyperbolic channels `upper = a + s·b`, `lower = a − s·b` (`s ∈ {+1, −1}`). Three
   pairings: natural (adjacent columns), greedy by cosine similarity, and signed greedy (the sign
   folded into `s`). Reported: `E_lower = ‖L‖²/(‖U‖²+‖L‖²)`, the per-block (B_w = 32 and 256)
   distribution of `ρ_b = ‖L_b‖/√(‖U_b‖²+‖L_b‖²)`, and an exact per-block Cauchy–Schwarz
   activation-slack bound against sampled unit-norm activation draws.

## Machine, inputs, gates

- Machine: `nervous-system-twn`, AMD Ryzen 7 5700X (8 cores), Linux 6.8.0-136, rustc/cargo 1.96.0.
- Inputs: `/opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, 22,134,528,992 bytes,
  sha256 `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` (arch `qwen35moe`,
  40 layers, 256 experts/kind, hidden 2048, MoE d_ff 512; gate/up Q4_K, down Q5_K with the last
  three layers Q6_K); `/home/ctown-admin/models/nemotron-30b-a3b-q4.nht`, 20,280,695,560 bytes,
  sha256 `6c72be7fd3622a52f9f821374f817dd7ce67aa29c0cc3b38121f67594482ddde` (52 layers, 23 MoE,
  128 routed experts, hidden 2688).
- Gates, all in the log: `rustfmt --check` exit 0; `cargo clippy -p peregrine --example
  algebra_lane_test -- -D warnings` exit 0; unit tests **5 passed, 0 failed** (the `--locked`
  attempt exits 101 because the workspace `Cargo.lock` is stale at `main`, which
  [`docs/STATE.md`](../../../docs/STATE.md) already records; the fallback ran unlocked); release
  build exit 0.

## What was measured

Qwen3.6-35B-A3B: three representative layers in full (blk.0/19/39, all 256 experts × gate/up/down,
768 matrices), a strided sweep of 32 experts/layer × 40 layers × 3 kinds (3,840 matrices), the
full natural sweep (30,720 matrices), 64 matched Gaussian draws per shape (512×2048 and 2048×512),
and 1,024 activation samples per series for the slack bound. Nemotron-30B-A3B: layers 1/27/51 × 32
experts × up/down (96 matrices) plus matched Gaussian controls. Elapsed: GGUF suite 309.6 s, NHT
suite 71.9 s.

## Headline numbers

- **The book holds on the code we consume.** 5/5 unit tests pass, including the worked example
  and the CRT/kernel/parity identities above.
- **Natural pairing splits the lanes ~50/50, like Gaussian.** Full natural sweep over all 30,720
  expert matrices: `‖L‖/‖U‖ = 0.99978`, `E_lower = 0.49989 ± 0.0009` (range 0.4944..0.5065);
  matched Gaussian: 0.50003 (512×2048) and 0.49985 (2048×512). Adjacent-column pairing of real
  expert weights carries no detectable lane structure: mean cos 0.00063.
- **Greedy pairing concentrates the upper lane, and real matrices land close to Gaussian under
  it.** Pooled over the 3,840-matrix strided sweep: natural `E_lower` 0.49989, greedy cosine
  0.42723, signed greedy 0.42197 (signed greedy pairs ~50.01 % of columns with `s = −1`). By kind:
  gate 0.40923 and up 0.41711 signed; down 0.44041. The signed Gaussian controls read 0.42411
  (512×2048) and 0.46631 (2048×512) — the down shape is the one where real weights concentrate
  visibly less than Gaussian (0.44651 greedy vs 0.46874).
- **Per-block.** Median live 32-wide block: `ρ_b = 0.7070` natural — the `1/√2` of an even split —
  on real weights and Gaussian alike. Blocks with ≤ 20 % of their energy in the lower lane are
  0.00 % of live blocks across the strided sweep under natural pairing; down, greedy pairing
  moves 0.81–0.82 % of live 32-blocks under the 1 % line, and blk.0's down projection is the
  outlier with 37.04 % — see the zero blocks below.
- **Zero blocks are real, and layer 0 is where they are.** blk.0's gate/up experts carry 41.39 %
  exactly-zero 32-wide weight blocks; across the full natural sweep, 1.13 % of gate/up blocks and
  0.00 % of down blocks are exactly zero.
- **The certified bound holds with an order of magnitude to spare.** Across all 1,024-sample
  series on real matrices, the B_w = 32 Cauchy–Schwarz bound sits 12.64×–31.21× above the actual
  ratio (B_w = 256: 14.36×–32.11×); Gaussian shapes 15.54×–32.05×. It never binds in these
  samples; the loosest point is blk.0's down projection under greedy pairing, where the near-zero
  blocks live.
- **Not Qwen-specific.** Nemotron-30B-A3B cross-check: natural `‖L‖/‖U‖` 0.99881–1.00044,
  `E_lower` 0.49940–0.50022 over its 96 matrices; signed greedy 0.4402–0.4421. Same shape of
  result.

## Qwen4-35B-A3B (the distinct model) — run pending

Qwen4-35B-A3B is a **distinct model** from Qwen3.6-35B-A3B and is never substituted by it
(owner correction, 2026-12-09). Everything above measured Qwen3.6; it does not stand for Qwen4.
This is the second receipt, and it carries no numbers until the run below is done.

- Weights: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M, 23.66 GB, plus the 11.52 GB PLE/Engram table
  (35.18 GB together), held at `/mnt/rammodel` — a 40 GiB tmpfs on the build box `10.0.63.10`,
  with zero root-disk impact. The run records every split's size and sha256.
- Architecture the loader reads (`qwen4exp`): 40 trunk layers = 30 gated DeltaNet + 10
  sparse/full attention with the QSA indexer, 4 hyper-connection streams, hidden 2048, MoE
  d_ff 512, 256 experts. The file also carries an MTP draft block, so the test measures
  `block_count - nextn_predict_layers` — the same trunk the model loader keeps.
- Same gates and the same measurement flags as the Qwen3.6 run: [`box-run-qwen4.sh`](box-run-qwen4.sh).

Status: **not run in this branch yet.** The dispatch that wrote this had no access to the build
box, and cargo is never run on the workstation. The exact job is:

```sh
BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-algebra-lane-test \
  MODEL_DIR=/mnt/rammodel \
  sh bench/results/algebra-lane/box-run-qwen4.sh
```

The run replaces [`algebra_lane_results_qwen4.txt`](algebra_lane_results_qwen4.txt) with the raw
log. Expected lines, to be filled from that log and never invented:

- `MODEL_MAIN=<the Qwen4 main split under /mnt/rammodel>` and the `df` line for the tmpfs.
- `rustfmt --check` exit 0; `cargo clippy -p peregrine --example algebra_lane_test -- -D warnings`
  exit 0; 5 unit tests passed; release build exit 0.
- `stat` and `sha256sum` for every split; `MEASURED_ARCH=qwen4exp`.
- `GGUF opened: path=..., arch=qwen4exp, layers=40, experts=256, hidden=2048, moe_dff=512` and
  `MTP blocks skipped: block_count=..., nextn_predict_layers=..., measured trunk=40`.
- The same tables as above: matrix concentration, per-block `ρ_b`, certified slack, the 40-layer
  strided sweep, the full natural sweep and the Gaussian controls.

If the example cannot read the Qwen4 layout it exits with `GGUF suite failed` and the exact
tensor error (`missing tensor blk.<N>.<kind>.weight` or a dims mismatch). That error is the
receipt then: it is reported, never replaced by a Qwen3.6 fallback.

## Reproduce

```sh
cargo test -p peregrine --example algebra_lane_test
cargo run --release -p peregrine --example algebra_lane_test -- \
  --gguf /opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --rep-layers 0,19,39 --sweep-experts 32 --full-natural --gaussian-draws 64
```

`box-run.sh` is the gate sequence as it ran on the build box, with the target dir on the factory
pool (`CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/omnigenous-algebra-297`) and both model
hashes verified before the run. `box-run-qwen4.sh` is the same sequence for Qwen4-35B-A3B, with a
hard refusal of any Qwen3.x path or digest and a `MEASURED_ARCH=qwen4exp` check after the run.

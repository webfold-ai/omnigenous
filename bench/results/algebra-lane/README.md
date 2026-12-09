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

## Qwen4-35B-A3B (the distinct model) — MEASURED 2026-12-08

Qwen4-35B-A3B is a **distinct model** from Qwen3.6-35B-A3B and is never substituted by it
(owner correction, 2026-12-09). Everything above measured Qwen3.6; this section measures Qwen4
on its own weights, with the same gates and the same measurement flags.

**Input verification (sha256 of every split).** `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
23,664,328,800 bytes, sha256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`;
`-00002-of-00002.gguf` (the PLE/Engram table) 11,520,258,240 bytes, sha256
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. Loader arch read:
`qwen4exp`; the test measures the trunk only (`block_count - nextn_predict_layers`). Weights held
at `/mnt/rammodel`, a 40 GiB tmpfs on the build box `10.0.63.10`, zero root-disk impact.

**Gates.** rustfmt and `clippy -D warnings` exit 0, release build exit 0,
`cargo test -p peregrine --example algebra_lane_test` = 5 passed / 0 failed / 0 ignored.
Total GGUF suite 167.5 s. Raw log: [`algebra_lane_results_qwen4.txt`](algebra_lane_results_qwen4.txt).

**Result (Qwen4-35B-A3B, expert matrices, 256 matrices per series).** Natural pairing
`‖L‖/‖U‖` 0.99996–1.00010 and `E_lower` 0.49998–0.50005 (mean 0.5000, std 0.0007–0.0009) across
blk.0 and blk.19 gate/up/down experts — **indistinguishable from the Gaussian control**
(0.50003 / 0.49985) and from the Qwen3.6 result (0.49989 ± 0.0009). Signed greedy pairing drops
`E_lower` to 0.4144–0.4158 (Qwen3.6: 0.42197) — the correlated-column permutation carries the
energy, not the weights' own ordering. Certified activation slack 15.5x (down) to 32.0x (gate/up)
headroom, the same bands as Qwen3.6.

**Reading.** The hyperbolic lane-energy split holds on Qwen4 exactly as on Qwen3.6 and on the
Nemotron control: the natural lower-lane norm is half the upper by construction, and no trained
Qwen4 expert matrix departs from it. A Qwen4-specific lane-energy effect is **not** present at
this resolution. Script: [`box-run-qwen4.sh`](box-run-qwen4.sh).

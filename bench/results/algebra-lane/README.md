# Receipts: the algebra lane test — apeiron's book checked, hyperbolic lane pairing measured

Our runs. No llama.cpp. Code: `serving/peregrine/examples/algebra_lane_test.rs` on the lane branch
`hubert/algebra-readme-lane-test` (from `origin/main` at `b689499d`). The raw log is
[`algebra_lane_results.txt`](algebra_lane_results.txt); the exact gate sequence is
[`box-run.sh`](box-run.sh).

## What the lane tests

1. **The algebra book, against the code this repository consumes.** apeiron was pinned at
   `c4632984` in `serving/peregrine/Cargo.toml` when this lane ran; `main` now pins `23b133b5`,
   which contains `c4632984` as an ancestor; `git diff --name-only c4632984 23b133b5` in apeiron
   lists eight files, `src/engine/chart/fastrows.rs`, `kcols_q5.rs`, `mod.rs`, `tests.rs` and
   `x86.rs`, `src/engine/chart_native.rs`, `proof/boundary-axioms.txt` and `proof/regen.sh`
   (none of `cell.rs`, `scalar.rs`, `keystore.rs`, `coord.rs`, `attn_cut.rs`). The unit
   tests re-derive the worked example of
   apeiron's `book/src/theory/algebra.md` (`z = (3, 2)`, `w = (1, 5)`, product `(13, 17)`,
   `N(z) = 5`, `N(w) = −24`, `N(zw) = −120`, upper/lower of the product `(30, −4)`), the three
   faces of `σ` (channels 0/1/2, order-free folding), the CRT idempotents (`e₊e₊ = e₊`,
   `e₊e₋ = 0`, `e₊ + e₋ = 1`, reconstruction of a cell from its halves), the `Z/2^64` kernel
   `{(0, 0), (2^63, 2^63)}` (with `(2^63, 2^63) ↦ (0, 0)`), shared lane parity, and the Newton
   modular inverse of `N(3, 2) = 5`.
2. **The lane question, on real weights.** For each expert matrix, columns are paired and folded
   into the hyperbolic channels `upper = a + s·b`, `lower = a − s·b` (`s ∈ {+1, −1}`). Three
   pairings: natural (adjacent columns), greedy by cosine similarity, and signed greedy (the sign
   folded into `s`). Reported: `E_lower = ‖L‖²/(‖U‖²+‖L‖²)`, the per-block (B_w = 32 and 256)
   distribution of `ρ_b = ‖L_b‖/√(‖U_b‖²+‖L_b‖²)`, and an exact per-block Cauchy–Schwarz
   activation-slack bound against sampled Gaussian activation draws (the draws are not
   normalised; the bound's tightness ratios are scale-invariant).

## Positioning

A baseline search of the arXiv API on 2026-12-09 (nine queries, run from the build box) returned
**zero** results for "lane energy" and for "hyperbolic lane": as of that date the term is
unoccupied, and this is a record of the search, not a novelty claim against a literature that was
not searched. The present measurement is an energy split after the `(a, b) ↦ (a+b, a−b)` map on
MoE expert weights. It is not the erase/write decoupling of Gated DeltaNet-2
([arXiv:2605.22791](https://arxiv.org/abs/2605.22791)), which separates channel-wise erase and
write gates inside a linear-attention recurrent state rather than measuring the lane energy of a
static expert weight matrix. It is not the spectral reparameterisation of SpectralShift
([arXiv:2609.14320](https://arxiv.org/abs/2609.14320)), which reshapes Gated DeltaNet's decay
spectrum for long-context extension. The closest MoE neighbour, Routing Manifold Alignment
([arXiv:2511.07419](https://arxiv.org/abs/2511.07419)), aligns router weights with task
embeddings during post-training, whereas this test pairs columns of each expert matrix and
measures their upper/lower lane energy with no router and no training. None of these papers is
claimed to be wrong or contradicted here; each abstract was fetched by id and the
characterisations above are theirs.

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
- **Greedy pairing concentrates the upper lane; real matrices go beyond Gaussian, most clearly
  on down.** Pooled over the 3,840-matrix strided sweep: natural `E_lower` 0.49989, greedy cosine
  0.42723, signed greedy 0.42197 (signed greedy pairs ~50.01 % of columns with `s = −1`). By kind:
  gate 0.40923 and up 0.41711 signed; down 0.44041. Lower `E_lower` means more energy in the
  upper lane. The signed Gaussian controls read 0.42411 (512×2048) and 0.46631 (2048×512); on the
  down shape the real weights sit below Gaussian under both pairings (greedy 0.44651 vs 0.46874;
  signed 0.44041 vs 0.46631) — the weights' own ordering adds concentration beyond the
  permutation, rather than concentrating less.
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

**Result (Qwen4-35B-A3B, expert matrices, 256 matrices per series).** All nine series were
measured in full: blk.0, blk.19 and blk.39 × gate/up/down. Natural pairing gives `‖L‖/‖U‖`
0.99994–1.00024 and `E_lower` 0.49997–0.50012 (per-series mean 0.5000, std 0.0007–0.0010) —
**indistinguishable from the Gaussian control** (0.50003 / 0.49985) and from the Qwen3.6 result
(0.49989 ± 0.0009). Signed greedy spans 0.40580–0.45544 over the nine series; the 40-layer
strided sweep pools to natural 0.49996, greedy 0.42949 and signed greedy 0.42408. The Qwen3.6
figure this replaces (0.42197) is also a pooled sweep value, so the like-for-like comparison is
0.42408 vs 0.42197. The permutation carries most of the energy, but the weights' own ordering
adds concentration beyond it: matched-shape Gaussian signed greedy is 0.42411 (512×2048) and
0.46631 (2048×512), against Qwen4 gate 0.41329, up 0.41817 and down 0.44104 (down greedy 0.44751
vs Gaussian 0.46874). Certified activation slack 15.5x (down) to 32.0x (gate/up) headroom, the
same bands as Qwen3.6.

**Reading and detection floor.** The hyperbolic lane-energy split holds on Qwen4 as on Qwen3.6
and on the Nemotron control: `E_lower = 0.5` means `‖L‖ = ‖U‖` — half the energy in each lane,
which is what an even split gives by construction. Individual matrices do spread around that
value (the nine natural series span `E_lower` 0.49997–0.50012), but the per-series means all sit
at 0.5000–0.5001: within ~1σ of the Gaussian per-matrix spread and at most 3e-4 from the control
means (0.50003 / 0.49985). The
floor, from the reported per-matrix stds: for a 256-matrix series (std 0.0007–0.0010) the
standard error of the mean is 0.00004–0.00006, so a mean `E_lower` shift of ~2 SE =
0.9–1.3e-4 would be visible; one 32-expert layer resolves 2.5e-4–3.5e-4; the Qwen4-vs-Gaussian
difference resolves ~2e-4. A naive pooled standard error (~1e-5) is optimistic because the
matrices are not independent. So effects above ~1e-4 per series would have been seen, while
layer-localised effects below ~3.5e-4 could not: a Qwen4-specific lane-energy effect is **not
present above that floor**, not absent at every scale. Script:
[`box-run-qwen4.sh`](box-run-qwen4.sh).

## Extended Qwen4-35B-A3B measurements — MEASURED 2026-12-09

Three further measurements on the same distinct Qwen4 file, from
`serving/peregrine/examples/algebra_extended_qwen4.rs` on the branch
`hubert/algebra-readme-root-extended` (from `origin/main` at `0cde7dd`; the run below is at commit
`60f161c7`, where the example is byte-identical to the branch head). The gate is
[`box-run-qwen4-extended.sh`](box-run-qwen4-extended.sh): the guards of [`box-run-qwen4.sh`](box-run-qwen4.sh)
unchanged (refuse a Qwen3 path, exit 64; refuse the Qwen3.6 digest, exit 65; assert
`MEASURED_ARCH=qwen4exp`, exit 66; `stat` and `sha256sum` of both splits), a dedicated target dir
(`/home/ctown-admin/factory/.target/omnigenous-algebra-297-ext`), and a root-disk gate (exit 67
under 6000 MB). Raw log: [`algebra_extended_results_qwen4.txt`](algebra_extended_results_qwen4.txt).
Both splits re-hashed to the PR #56 digests (`d37d1909…`, `419b9385…`). Weights only: no token is
run, so every number is a weight energy against a matched Gaussian control, with the floor the
series resolves.

**Gates, as the log shows them.** `rustfmt --check` and `clippy -D warnings` exit 0; the example's
unit tests **8 passed, 0 failed**; release build exit 0; total suite 1014.6 s (expert pairs
936.5 s, block-circulant 70.2 s, band audit 7.9 s) on the build box (AMD Ryzen 7 5700X, 8 cores,
rustc 1.96.0). The log's `LOCKED_TEST=PASS` line is not a gate. Re-run afterwards on the same tree
with an unchanged `Cargo.lock`, `cargo test --locked -p peregrine --example algebra_extended_qwen4`
exited 101 on 5 of 6 consecutive runs in one lock state and on 2 of 6 in the other, while the tests
passed 8/8 whenever cargo ran them. The two `[patch]` packages from one source (`iotadb`,
`memoryfold`) come out in either order from different cargo invocations (the unlocked `clippy`
run wrote both orders on two attempts), so what `--locked` compares against is not stable from run
to run. This is the flap PR #56's receipt records as "not reproducible at the head". The script's unlocked fallback is what guarantees the tests run; read the count from
the `test result:` line.

### 1. Block-circulant energy check

Every one of the 30,720 expert matrices (40 layers × 256 experts × gate/up/down) is tiled into
`k × k` blocks for `k ∈ {32, 64, 128, 256}` and each tile is projected onto the nearest circulant
matrix by diagonal averaging, which is the orthogonal projection because the cyclic shifts are
orthogonal; residual energy over total energy, one item per matrix. The two-level block-circulant
projection (BCCB: invariant under the block-cyclic and the in-block cyclic shift applied jointly,
the matrices the 2-D DFT diagonalises) is applied to the leading 256 × 256 block at `(2, 128)` and
`(4, 64)`. White noise keeps `1/k` of its energy in a circulant tile and `1/(n₁n₂)` in a BCCB block,
so the floors are `1 − 1/k` and `1 − 1/(n₁n₂)`. The keys each width equals in this file are printed
in the log: `k = 32` is `ssm.time_step_rank` and the Q8_0 block; `64` is `rope.dimension_count`;
`128` is `ssm.state_size` and `attention.indexer.key_length`; `256` is `attention.key_length`
(the head width) and `attention.value_length`.

| series | items | pooled residual / total | white-noise floor | excess | 2·SEM |
|---|---:|---:|---:|---:|---:|
| ALL_EXPS, k = 32 | 30,720 | 0.968748 | 0.968750 | −2.0e-6 | 2.8e-6 |
| ALL_EXPS, k = 64 | 30,720 | 0.984373 | 0.984375 | −2.3e-6 | 2.0e-6 |
| ALL_EXPS, k = 128 | 30,720 | 0.992187 | 0.9921875 | −6.7e-7 | 1.4e-6 |
| ALL_EXPS, k = 256 | 30,720 | 0.996093 | 0.9960938 | −6.1e-7 | 9.9e-7 |
| ALL_EXPS, BCCB 2×128 | 30,720 | 0.9960925 | 0.9960938 | −1.2e-6 | 3.9e-6 |
| ALL_EXPS, BCCB 4×64 | 30,720 | 0.9960930 | 0.9960938 | −7.1e-7 | 3.9e-6 |
| Gaussian 512×2048 (64 draws), k = 32 … 256 | 64 | 0.968774 … 0.996099 | 0.968750 … 0.9960938 | −1.0e-5 … +2.4e-5 | 1.9e-5 … 6.5e-5 |
| Gaussian 2048×512 (64 draws), k = 32 … 256 | 64 | 0.968737 … 0.996099 | 0.968750 … 0.9960938 | −1.3e-5 … +1.2e-5 | 2.4e-5 … 6.2e-5 |
| Gaussian 512×2048 (64 draws), BCCB 2×128 / 4×64 on 256 | 64 | 0.9960675 … 0.9961082 | 0.9960938 | −2.6e-5 … +1.4e-5 | 8.6e-5 … 8.9e-5 |
| Gaussian 2048×512 (64 draws), BCCB 2×128 / 4×64 on 256 | 64 | 0.9961160 … 0.9961470 | 0.9960938 | +2.2e-5 … +5.3e-5 | 7.9e-5 … 8.2e-5 |

Per kind (10,240 matrices each) every excess lies between −6.3e-6 and +1.8e-6 with 2·SEM
1.7e-6–6.9e-6; per layer and kind the k = 128 ratio spans 0.9921587–0.9922091 against a floor of
0.9921875, and the BCCB 2×128 ratio 0.9960377–0.9961456 against 0.9960938. The Gaussian controls
sit further from their floor only because they have 64 items against 30,720.

**Reading.** The expert matrices carry no circulant or block-circulant structure above about 1e-5
of their energy at any of these block sizes: a structure that kept even 0.001 % more energy than
white noise in these projections would have been seen. That is a statement about these projections
at these block sizes, not about every linear structure the weights might have.

### 2. Expert-pair difference-lane energy

Two whole experts of one layer and kind are the slots of a hyperbolic cell, `U = W_i + s·W_j`,
`L = W_i − s·W_j`, `E_lower = ‖L‖²/(‖U‖² + ‖L‖²)` (0.5 for uncorrelated experts). Per layer and
kind, all 256 experts: the 256 × 256 cosine Gram, then natural adjacent pairs `(2k, 2k+1)`, greedy
cosine pairs (the best remaining edge of the Gram first) and signed greedy pairs (`|cos|`, the sign
folded into `s`); 128 pairs per series, 5,120 per kind over the trunk. Gaussian control: two
replicates of 256 white experts per shape (256 pairs). "Routed" pairs in the router's sense are not
measured: the test reads weights, not activations.

| series | \|L\|/\|U\| | E_lower pooled | per-pair mean ± std | E_lower min..max | mean cos | `s = −1` | 2·SEM |
|---|---:|---:|---|---|---:|---:|---:|
| gate, natural | 0.99745 | 0.49872 | 0.4987 ± 0.0011 | 0.4899..0.5033 | 0.00254 | 0 % | 3.0e-5 |
| up, natural | 1.00000 | 0.50000 | 0.5000 ± 0.0005 | 0.4982..0.5020 | −0.00000 | 0 % | 1.4e-5 |
| down, natural | 1.00002 | 0.50001 | 0.5000 ± 0.0005 | 0.4979..0.5017 | −0.00002 | 0 % | 1.5e-5 |
| gate, greedy cosine | 0.99351 | 0.49674 | 0.4968 ± 0.0018 | 0.4828..0.5009 | 0.00650 | 0 % | 5.0e-5 |
| up, greedy cosine | 0.99736 | 0.49868 | 0.4987 ± 0.0004 | 0.4957..0.5012 | 0.00265 | 0 % | 9.8e-6 |
| down, greedy cosine | 0.99731 | 0.49865 | 0.4987 ± 0.0004 | 0.4973..0.5010 | 0.00270 | 0 % | 1.0e-5 |
| gate, signed greedy | 0.99350 | 0.49674 | 0.4967 ± 0.0018 | 0.4828..0.5000 | 0.00651 | 0.66 % | 5.0e-5 |
| up, signed greedy | 0.99711 | 0.49856 | 0.4986 ± 0.0003 | 0.4957..0.5000 | 0.00290 | 50.6 % | 8.9e-6 |
| down, signed greedy | 0.99706 | 0.49853 | 0.4985 ± 0.0003 | 0.4973..0.5000 | 0.00295 | 49.5 % | 9.2e-6 |
| Gaussian 512×2048, natural | 0.99990 | 0.49995 | 0.5000 ± 0.0005 | 0.4982..0.5012 | 0.00010 | 0 % | 6.3e-5 |
| Gaussian 512×2048, greedy cosine | 0.99747 | 0.49873 | 0.4987 ± 0.0003 | 0.4979..0.5004 | 0.00253 | 0 % | 4.3e-5 |
| Gaussian 512×2048, signed greedy | 0.99720 | 0.49860 | 0.4986 ± 0.0003 | 0.4977..0.4996 | 0.00281 | 48.1 % | 3.8e-5 |
| Gaussian 2048×512, natural | 1.00003 | 0.50001 | 0.5000 ± 0.0005 | 0.4987..0.5012 | −0.00003 | 0 % | 6.1e-5 |
| Gaussian 2048×512, greedy cosine | 0.99744 | 0.49872 | 0.4987 ± 0.0003 | 0.4978..0.5005 | 0.00256 | 0 % | 4.2e-5 |
| Gaussian 2048×512, signed greedy | 0.99724 | 0.49862 | 0.4986 ± 0.0003 | 0.4978..0.4999 | 0.00276 | 46.1 % | 3.8e-5 |

**Reading.** Whole experts are nearly uncorrelated (mean |cos| 0.0008–0.0065), so the expert-level
lanes split evenly on up and down exactly as white experts do, under every pairing (greedy
0.49868 / 0.49865 against 0.49873 / 0.49872). The one departure above its floor is the gate
tensor's natural pairs: adjacent gate experts `(2k, 2k+1)` have a mean cosine of +0.0025 (Gaussian
0.0001), `E_lower` 0.49872 against a control of 0.49995, below 0.5 in every one of the 40 layers
(0.49761–0.49962), at a floor of 3.0e-5. The same tensor's greedy pairs reach a mean cosine of
0.0065 against the control's 0.0025 and are 99.3 % positive, so the gate's correlation tail is on
the positive side only; up and down take either sign half the time. Why adjacent gate experts are
slightly aligned is not measured here.

### 3. Non-DeltaNet attention geometry and RoPE frequency bands

The file's own statement (every `qwen4exp.*` key is printed in the log): hidden 2048,
`attention.head_count` 16, `attention.head_count_kv` 2, `attention.key_length` 256,
`attention.value_length` 256, `rope.dimension_count` 64 of the 256-wide head,
`rope.freq_base` 10,000,000, `rope.dimension_sections` [11, 11, 10, 0], `attention.recurrent_layers`
true on three layers in four (`full_attention_interval` 4), so the ten attention layers are 3, 7, 11,
15, 19, 23, 27, 31, 35, 39; indexer `attention.indexer.head_count` 4, `key_length` 128, `top_k`
2048, `attention.compress_ratios` 4 on the attention layers; delta-net `ssm.state_size` 128,
`ssm.group_count` 16, `ssm.time_step_rank` 32, `ssm.inner_size` 4096, `ssm.conv_kernel` 4;
`hyper_connection.count` 4, `low_rank` 256. A delta-net layer (blk.0) holds `attn_qkv_gate.weight`
[2048, 12288] Q8_0, `ssm_beta_alpha.weight` [2048, 64], `ssm_out.weight` [4096, 2048],
`ssm_conv1d.weight` [4, 8192], `ssm_dt.bias` [32], `ssm_a` [32], `ssm_norm.weight` [128] and the
hyper-connection tensors, and no attention or indexer tensor. Each attention layer holds
`attn_q.weight` [2048, 8192] Q8_0 (`[q | gate]` interleaved per head), `attn_k.weight` [2048, 512]
Q8_0, `attn_v.weight` [2048, 512] Q8_0, `attn_output.weight` [4096, 2048] Q8_0,
`attn_q_norm.weight` and `attn_k_norm.weight` [256] F32 (one gain vector per layer, shared by every
head), and the sparse indexer `indexer.q_proj.weight` [2048, 512] BF16,
`indexer.k_proj.weight` [2048, 128] BF16, `indexer.q_norm.weight` and `indexer.k_norm.weight`
[128] F32 (dims as stored, fastest first).

The audit: per rotary pair `j` (dims `j` and `j + 32`, frequency `θ^(−2j/64)`, `j = 0` the fastest
rotation) the summed squared norm of the projection's two rows, as a share of the head's rotary
energy; `hi_half` is the share of the 16 fastest pairs, `hi_quarter` of the 8 fastest,
`lo_quarter` of the 8 slowest; `nope/rope` the per-dimension energy of the 192 unrotated dims over
that of the 64 rotary ones. The norm gains enter squared (the gain multiplies the head after its
RMS norm).

| series | heads | hi_half (mean ± std; pooled) | hi_quarter | lo_quarter | nope/rope | 2·SEM |
|---|---:|---|---|---|---|---:|
| attn_q query rows, 10 layers | 160 | 0.534 ± 0.092; 0.548 | 0.383 ± 0.110 | 0.276 ± 0.077 | 1.02 ± 0.30 | 0.015 |
| attn_k key rows, 10 layers | 20 | 0.351 ± 0.048; 0.355 | 0.202 ± 0.039 | 0.423 ± 0.049 | 1.93 ± 0.32 | 0.021 |
| attn_q_norm gains² (shared vector) | 10 | 0.455 ± 0.020 | 0.198 ± 0.019 | 0.264 ± 0.015 | 1.06 ± 0.06 | 0.013 |
| attn_k_norm gains² (shared vector) | 10 | 0.452 ± 0.026 | 0.201 ± 0.027 | 0.266 ± 0.016 | 1.07 ± 0.07 | 0.016 |
| indexer.q_proj | 40 | 0.628 ± 0.130; 0.589 | 0.274 ± 0.135 | 0.165 ± 0.066 | 0.63 ± 0.27 | 0.041 |
| indexer.k_proj | 10 | 0.449 ± 0.084 | 0.295 ± 0.089 | 0.347 ± 0.052 | 1.42 ± 0.20 | 0.053 |
| Gaussian control (attn_q shape, 64 draws) | 1024 | 0.500 ± 0.002 | 0.250 ± 0.002 | 0.250 ± 0.002 | 1.00 ± 0.005 | 1.2e-4 |
| Gaussian control (attn_k shape) | 128 | 0.500 ± 0.002 | 0.250 ± 0.002 | 0.250 ± 0.002 | 1.00 ± 0.004 | 3.8e-4 |

Per-pair profile, the mean over heads of each pair's share of the head's rotary energy × 32
(1.000 = flat), from the fastest (`j = 0`) to the slowest pair; `|` separates the fast and slow
halves. **Query:** 2.87, 3.12, 1.82, 1.33, 1.39, 0.59, 0.58, 0.57, 0.58, 0.57, 0.59, 0.59, 0.63,
0.61, 0.62, 0.65 | 0.63, 0.64, 0.70, 0.69, 0.80, 0.83, 0.84, 0.96, 1.16, 1.00, 1.02, 1.44, 1.07,
1.06, 1.03, 1.04. **Key:** 1.40, 1.21, 0.97, 0.76, 0.62, 0.50, 0.51, 0.51, 0.53, 0.54, 0.55,
0.58, 0.62, 0.63, 0.63, 0.69 | 0.69, 0.71, 0.77, 0.78, 0.87, 0.95, 1.20, 1.25, 1.38, 1.49, 1.64,
1.70, 1.82, 1.85, 1.83, 1.84. The shared q/k norm gains are damped in the two fastest pairs, to
0.51/0.50 (q) and 0.50/0.50 (k), recover through a shoulder on pairs 2–4 (q 0.72/0.79/0.84,
k 0.89/0.78/0.88), and are near flat only from pair 5 on. Per layer the query `hi_half` spans 0.404
(blk.3) to 0.602 (blk.35) and the key 0.266 (blk.39) to 0.427 (blk.19).

**Reading and floor.** The rotary dimensions of this file are not equal citizens. Query weight
energy is concentrated in the two fastest-rotating pairs (2.9× and 3.1× a flat share) and depressed
through pairs 5–14 (0.565–0.634×; pair 15 reaches 0.647×), with the slowest pairs at or above
flat; key energy runs from 0.5× at the fast end to 1.8× at the slow end, so 42 % of a key head's
rotary energy sits in its slowest quarter and only 35 % in its fastest half. White weights give
0.500 ± 0.002; the per-head spread of the real weights (0.0921 query, 0.0479 key) is 46.0× and
21.8× the control's own (0.0020 and 0.0022), so this is structure in the weights, not noise. The
floor of each pooled figure is its 2·SEM (0.015 query, 0.021 key) and the departures from 0.500
are 2.3× and 7× that. These are energies of dequantised Q8_0 rows before the QK norm; multiplied
by the squared gains, the two fastest query pairs' shares come to about 1.5 flat units
(2.87 × 0.51, 3.12 × 0.50) against 0.565–0.634 for pairs 5–14. What the bands then do to attention
scores is not measured here.

**What the extended run did not find.** No circulant or block-circulant structure in the expert
weights above 1e-5 of their energy; no lane asymmetry between whole experts beyond the gate
tensor's +0.0025 adjacent cosine; no change to PR #56's column-level result. **What it did
find:** the query and key projections of the ten attention layers distribute their rotary energy
very differently across the 32 RoPE pairs, in opposite directions, far above the white-noise
control.

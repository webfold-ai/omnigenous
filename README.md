# omnigenous

![omnigenous: training and inference in Rust (research preview)](assets/social-card.png)

A Rust codebase with two halves: building blocks for training transformer models across many
machines, with cost and energy accounting, and a serving stack, peregrine, that runs large
mixture-of-experts models on one machine with VRAM, RAM and SSD used as one pool. The kernels
come from [apeiron](https://github.com/webfold-ai/apeiron), where their word-level arithmetic is
extracted to Lean 4 and proved. The repository was named `webtrainer` until December 2026; some
crate names and documents still carry that name.

## Status (9 December 2026)

Research preview, public repository, not published on crates.io (`publish = false`). The
workspace version is `0.2.0`. `main` is at `543f4a76`. What each part does, what was run and
what was not is in [docs/STATE.md](docs/STATE.md); every number below links to its receipt there.

| part | on `main` | in open pull requests |
|---|---|---|
| `webtrainer-core`: exact-integer gradients and curvature, mergeable `GramShard` | checks from a clean clone; no end-to-end training run is claimed | |
| cost and energy accounting (`cost-estimate`, `energy-meter`, `energy-sched`, `placement`, `llm-perf-model`) | separate workspaces, not checked for this README; its figures are model outputs unless a document names the machine it measured | |
| inference node and gateway (`architectures/inference-only/`) | not checked from a clean clone | |
| `serving/peregrine`: one machine, models larger than its RAM | checks from a clean clone, with and without the `gpu` feature (lib tests 228 passed, 1 failed, 3 ignored at `543f4a76`, [receipt](bench/results/clean-clone-main-543f4a76.log)); at this head, 231 passed, 1 failed, 3 ignored with the flags of [#60](https://github.com/webfold-ai/omnigenous/pull/60)'s evidence; Qwen4-35B-A3B (36 GB of weights) served from the file's own bytes, with the tiered expert residency (the load releasing its page-cache copies), the GPU hot-expert pool and device chain (with the native Q6_K device face and the device-only-face release), the route trace, the layer-ahead prefetch and the native rows through apeiron's bounded-error family; the 9-11 December serving line (the seam prefetch, the joint placement, the cut binding, prefill-head-last, the pool-after-release release fix, the segment-accuracy example) lands through the landing pull request — [docs/STATE.md](docs/STATE.md) §3 holds the one-sentence-per-slice table, the landing's conflict resolutions and its gate — with the finding that the per-layer embeddings chain one prompt row to the row before it, so no batched prefill is exact | [#56](https://github.com/webfold-ai/omnigenous/pull/56) adds the algebra-lane receipt on Qwen4; [#58](https://github.com/webfold-ai/omnigenous/pull/58) is a dependabot bump; [#60](https://github.com/webfold-ai/omnigenous/pull/60) is this head |
| kernels and their proofs | consumed from apeiron, pinned at `23b133b` (apeiron [#58](https://github.com/webfold-ai/apeiron/pull/58), the bounded-error AVX2 row family beside the exact plan); the pin is not on apeiron's `main` | apeiron's own state: [its docs/STATE.md](https://github.com/webfold-ai/apeiron/blob/main/docs/STATE.md) |
| two-layer QGAT/GATv2 correction models (item 120, `experiments/spinor-qgat`) | a separate Cargo workspace on `main`; evaluation pending: no corrected PubMed fit executed | [#27](https://github.com/webfold-ai/omnigenous/pull/27) |

**Build, from a clean clone at `543f4a76` on the build box** (rustc 1.96.0, offline; receipt:
[`clean-clone-main-543f4a76.log`](bench/results/clean-clone-main-543f4a76.log), 9 December 2026):

- `cargo check -p peregrine`, `-p peregrine --features gpu`, `-p webtrainer-core`, `-p webtrainer-curate`: exit 0.
- `cargo test -p peregrine --lib`: 228 passed, 1 failed, 3 ignored. The failure is
  `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, on the
  modelfold side; it failed at `88a1484e` too.
- `cargo check --workspace --locked`: exit 101, the committed `Cargo.lock` is out of date with the manifests.
- `cargo check --workspace`: exit 101; the recorded failure is `torch-sys`'s custom build command,
  which needs a libtorch install the box does not have.

At this head (`bea91553`, [#60](https://github.com/webfold-ai/omnigenous/pull/60)), with its
evidence's flags (`RUSTFLAGS=-C target-cpu=x86-64-v3`, offline): `cargo fmt --all -- --check` and
`cargo clippy -p peregrine --all-targets -D warnings` exit 0 with and without the `gpu` feature;
`cargo test -p peregrine --lib` gives 231 passed, 1 failed, 3 ignored — 232 passed, 1 failed,
6 ignored with `--features gpu`, run serially; the failure is the same countlm test (evidence:
[#60](https://github.com/webfold-ai/omnigenous/pull/60)'s description).

## What Qwen4-35B-A3B does on our stack (our runs, no llama.cpp)

The serving path for the model is on `main` as of 9 December 2026. The model is the 36 GB
UD-Q4_K_XL pair. Every number is from a receipt under
[`bench/results/qwen4-35b-a3b/`](bench/results/qwen4-35b-a3b/), taken on 7-8 December builds of
the branches that merged into `main`; no model was run at `543f4a76` itself, and the desktop that
produced the NVMe rows has been unreachable since about 00:00 +1100 on 9 December.

| machine | where the experts are | generation | resident | receipt |
|---|---|---:|---:|---|
| build box: 8 cores, 71 GB RAM, CPU only | all in RAM, from their own Q4_K bytes | 5.7 to 6.4 tok/s over four prompts | 23.17 GiB | [`box-fourprompts-native.log`](bench/results/qwen4-35b-a3b/box-fourprompts-native.log) |
| build box, same | all in RAM, dequantised to f16 | 1.1 to 1.6 tok/s | 37.08 GiB | [`box-fourprompts-dequant.log`](bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| desktop: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe | on NVMe, 2 GiB cached in RAM; GPU pool off | 2.6 to 2.9 tok/s, 256 tokens, four prompts; about 800 expert reads a second from NVMe | 5.2 GiB | [`desktop/SUMMARY.md`](bench/results/qwen4-35b-a3b/desktop/SUMMARY.md) |
| desktop, GPU hot-expert pool on, 7 to 8 GiB of device memory | on NVMe, 2 GiB cached in RAM; 37 % of routed uses served from the pool | 1.5 to 1.6 tok/s | | same receipt |

- The four prompts: "What is the capital of France?" answers Paris; "def add(a, b):" answers
  `return a + b` and goes on to `subtract` and `multiply`; "Johann Sebastian Bach was born in"
  answers 1685 in Eisenach; the bare "The capital of France is" continues " Paris." and then a
  non-sequitur about Lyon. The receipts carry the full text.
- The per-layer embedding table (11.5 GB, the second file) stays file-backed and is never
  resident.
- With the experts on NVMe, decode is bound by the drive: about 290 of the 320 experts each token
  needs are not cached, about 540 MB a token. Eight parallel reads hold about 1.6 GB/s and took
  this machine from 1.9 to 2.4 tok/s to 2.6 to 2.9.
- The route trace says what a cache buys (desktop, 8 December,
  [#42](https://github.com/webfold-ai/omnigenous/pull/42)): at 26 experts a layer a per-layer LRU
  misses 243 MB a token against a drive that reads at 1.6 GB/s; the layer-ahead predictor takes
  demand misses to within a few percent of Belady's optimum, and in the decode path
  ([#43](https://github.com/webfold-ai/omnigenous/pull/43)) it cut demand misses by a third on the
  same desktop while decode moved 3.2 to 3.3 tok/s.
- The device chain on the build box is measured on a 4-trunk-layer fixture at the real shapes,
  not the model ([its receipt](serving/peregrine/bench/results/qwen4-35b-a3b/box-gpu-profile/README.md)):
  the shared expert rides the pool's batches
  ([#57](https://github.com/webfold-ai/omnigenous/pull/57)) and a token goes from 121 submits to
  81 on the 40-layer path; the native Q6_K device face is on this head
  ([#60](https://github.com/webfold-ai/omnigenous/pull/60)); #57's 35.0 tok/s is a projection from
  that fixture, not a measurement of the model.
- The GPU pool on the desktop lost as it stood there on 8 December: 1.5 to 1.6 tok/s with it on.
  About 63 % of the experts it tried to place were refused for the device — those rows were
  measured without the native Q6_K device face, which this head holds through
  [#60](https://github.com/webfold-ai/omnigenous/pull/60) — and each hit paid a longer chain than
  a warm read from NVMe. The grid, the reasons and what a profiled placement could reach are in
  `docs/STATE.md`.
- Against llama.cpp on the same machine there is no receipt yet. llama.cpp is the baseline this
  stack is measured against, never its inference path.

## What it does

The distributed-training design comes from nousnet: a coordinator drives a fleet of training
clients. This fork keeps that design and adds five things.

- `webtrainer-core`: exact integer accumulation of gradients and curvature, quantisation, and mergeable shards of a syrk accumulator (type `GramShard`). They merge by integer addition in any order. It also has a client for an iotaDB ledger. This is a set of building blocks, not a full trainer.
- Cost and energy accounting: `cost-estimate`, `energy-meter`, `energy-sched` and `compute-catalog` estimate what a run costs in money and energy. `llm-perf-model` is an analytical training-speed model adapted from Calculon.
- A Rust inference node and gateway in `architectures/inference-only/inference-node`, next to the coordinating server in `architectures/centralized/server`.
- `serving/peregrine`: GGUF loading, the forward pass, a tiered home for mixture-of-experts weights (resident rows, a fetch cache, the file for the rest, an optional GPU pool for hot experts), chunked prefill, and an OpenAI-shaped HTTP server example. Its row kernels are apeiron's; none is copied here.
- Proofs and substrate notes in `proof/` and [docs/substrates.md](docs/substrates.md).

Layout and design notes: [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md), [docs/COST-STACK.md](docs/COST-STACK.md), [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md), [docs/STATE.md](docs/STATE.md).

## The algebra: one cell, three faces, and where they show up here

The kernels come from apeiron, and apeiron's arithmetic is one construction: a cell `(a, b)`, an
ordered pair over a commutative ring `R`, read as `a + b·x` in `R[x]/(x² − σ)`. This is the
walkthrough, with every claim tied to the code this repository consumes (apeiron at the pin
`23b133b5` of `serving/peregrine/Cargo.toml`; the PR #56 receipt was taken at the earlier pin
`c4632984`, an ancestor of it). The receipts themselves are in
[bench/results/algebra-lane/README.md](bench/results/algebra-lane/README.md).

### The cell and its three faces

- **Multiplication.** `(a₁, b₁)·(a₂, b₂) = (a₁a₂ + σ·b₁b₂, a₁b₂ + b₁a₂)`: `Cell::mul` in apeiron's
  `src/cell.rs`, which takes the dial `σ` as an argument. The product is commutative and
  associative for every `σ`, which is what licenses `cell::fold` in any order
  (`fold_is_order_free` is `true` on all three faces).
- **Norm.** `N(a, b) = a² − σ·b²` (`Cell::norm_form`), multiplicative: `N(zw) = N(z)·N(w)`. It is
  worked by hand in apeiron's `book/src/theory/algebra.md` and re-derived by the unit tests of
  `serving/peregrine/examples/algebra_lane_test.rs`: `z = (3, 2)`, `w = (1, 5)` give `(13, 17)`
  at `σ = 1`, with `N(z) = 5`, `N(w) = −24`, `N(zw) = −120`.
- **Three faces, by the sign of σ** (`Sigma` in `src/cell.rs`): `σ < 0` elliptic, the complex
  numbers, no channel and nothing discardable; `σ = 0` parabolic, the dual numbers, one channel
  (the first slot) and a nilpotent second slot; `σ > 0` hyperbolic, the split-complex numbers, two
  channels and the only face on which a projection can keep one thing and destroy another
  (`Sigma::channels` is 0, 1, 2; `Sigma::discards` is true only above zero).
- **Hyperbolic lanes.** At `σ = 1` a cell has the lanes `upper = a + b` and `lower = a − b`
  (`Cell::upper`, `Cell::lower`; both return `None` off the hyperbolic face), and each multiplies
  on its own: `upper(zw) = upper(z)·upper(w)`. The idempotents `e₊ = (1/2, 1/2)` and
  `e₋ = (1/2, −1/2)` (`Cell::idem_plus`, `Cell::idem_minus`) project onto one lane and send the
  other to zero, and `e₊ + e₋ = 1`: the CRT split `R[x]/(x² − 1) ≅ R[x]/(x − 1) × R[x]/(x + 1)`.
  `Cell::of_halves` is the way back, `a = (u + l)/2`, `b = (u − l)/2`.
- **`Halve`.** The idempotents and the return from the lanes need a half, so they sit behind the
  `Halve` trait (`src/scalar.rs`): `i64` implements `Ring` and not `Halve`, so `idem_plus` does not
  compile over a word; `Dyadic` (`m / 2^e`, exact) implements both. The split is the type system
  enforcing a theorem's scope instead of a comment describing it.
- **`i64` is not the real trichotomy.** The three-face classification is a theorem over a field
  (`Apeiron.Trichotomy.classification`), and apeiron records that it does not survive the base
  change to `Z/2^64` (`src/map/coord.rs`): no nontrivial idempotent exists at any dial, `2^32` is
  nilpotent at every dial, and the lane map has a kernel: `(2^63, 2^63)` is not the zero cell, yet
  `upper` and `lower` both read `0`. `algebra_lane_test`'s
  `algebra_crt_idempotents_and_zmod64_kernel` pins this together with the lanes' shared parity,
  `(a + b) − (a − b) = 2b`. Over the word ring the two channels are a two-to-one map, not an
  isomorphism, which is why `after_storing` on `i64` is a one-shot scale-2 map
  `(a, b) ↦ (a + b, a + b)` and only `after_storing_exact` over `Dyadic` is the idempotent
  (`src/map/keystore.rs`).
- **Two CRT splits, one in the code.** The idempotent split is a CRT over the polynomial ring.
  The coefficient-ring CRT, `Z/(m₁m₂) ≅ Z/m₁ × Z/m₂` for coprime moduli, is the exact
  recombination behind multi-prime integer convolution; it is mathematics this repository uses
  nowhere. There is no multi-prime CRT recombination in the pinned apeiron (its only `ntt` is the
  module-lattice NTT of `src/map/hashtrinity/crypto.rs`, a Kyber-style scheme, not a convolution
  engine) and none in peregrine.

### One cell across the layers

- **The length-2 convolution.** Multiplying two cells at `σ = 1` is the cyclic convolution of the
  pairs `(a₁, b₁)` and `(a₂, b₂)`. The change of basis `(a, b) ↦ (a + b, a − b)` is the
  unnormalised two-point DFT, which is also the two-point Walsh–Hadamard butterfly
  `H₂ = [[1, 1], [1, −1]]`; the DFT diagonalises every cyclic convolution, which is why the two
  lanes multiply componentwise. The lane-energy receipt of PR #56 measures exactly this transform
  on real weights: columns paired into `(a, b)`, and `E_lower` the share of a pair's energy in the
  `a − b` frequency. apeiron's 128-point Walsh–Hadamard transform
  (`engine::fwht_fixed`, `learn::fold::fit::steps::fwht_words`) is `H₂` tensorised with itself
  six more times, and it writes its 128 outputs in the Sylvester (natural) order of
  `H₁₂₈ = H₂^{⊗7}`, `out[i] = Σⱼ (−1)^popcount(i & j)·x[j]` (`src/engine/ops/hadamard.rs` in
  apeiron): a bit-index permutation of the sequency-ordered Walsh basis functions, so the output
  index is not a sequency. `learn::solve::syrk::hadamard_into` is not a transform at all but the
  elementwise Q32.32 Hadamard product `a[k] = round(a[k]·h[k] / 2³²)`.
- **NTT and WFTA: not here.** A number-theoretic transform over `Z/p` convolves exactly by
  evaluating at roots of unity, and several primes with CRT recombination keep the integer result
  exact; a Winograd transform trades additions for multiplications. Neither is implemented in this
  repository or in the pinned apeiron, and neither is claimed. One structural fact is worth
  keeping for when one is: an NTT orders its "frequencies" by the exponent of a generator, an
  arithmetic order with no smoothness meaning, so dropping its high frequencies truncates nothing
  coherent, while the Walsh functions, ordered by sequency, and lifting wavelets, ordered by
  scale, compact energy for smooth or piecewise-smooth inputs and an NTT does not. The compaction
  is a property of the Walsh basis by sequency; apeiron's `fwht_fixed` emits those same
  coefficients under its Sylvester index, which carries no sequency meaning. That is a statement
  about transforms, not a measurement on this repository's data.
- **CRT and complex GEMM.** On the elliptic face over `R` there is no channel to split along, so a
  complex product costs three real products (Gauss) and no trick of the cell makes it two.
  [arXiv:2512.08321](https://arxiv.org/abs/2512.08321) (Uchino, Ma, Imamura, Ozaki and Gutsche,
  ISC High Performance 2026: "Emulation of Complex Matrix Multiplication based on the Chinese
  Remainder Theorem") emulates single- and double-precision complex matrix multiplication on
  INT8 matrix engines through the Ozaki-II scheme, based on the Chinese remainder theorem; that
  is its title and abstract, which is as far as it was read. It is a neighbour in method, exact
  integer word products recombined exactly, not something this repository runs. The
  complex-adjacent arithmetic peregrine does run is the RoPE rotation below.
- **Elliptic RoPE, and what is stored unrotated.** A rotary pair `(x_j, x_{j+dims/2})` is a cell
  on the elliptic face: RoPE multiplies it by the unit complex cell `(cos θ_j·pos, sin θ_j·pos)`,
  whose norm `N = a² + b²` is 1, so the rotation preserves the pair's energy. peregrine applies it
  in `rope_partial` (`serving/peregrine/src/serve/model/hybrid.rs`): NeoX pairing, frequency
  `θ^(−2j/dims)`, the first `rope_dims` of each head rotated and the tail carried unrotated. That
  tail is the position-free part of the key; the MLA loaders name the same split `qk_nope`
  (`serving/peregrine/src/serve/model/fastweight.rs`, `glm.rs`). apeiron's integer engine does the
  rotation in fixed point (`engine::rope_rotate_fixed`; the turn `θ^(−2j/head_dim)` is held in
  `Z/2^64` and mapped by `numeric::fixed_trig::turn_to_radians` into `fixed_sin_cos`). Keys are
  stored rotated in peregrine (`kv_write` after `cpu_rope_cached`), so there is no position-free
  key storage here; what is position-free is that unrotated tail.
- **DeltaNet: affine maps, state-sized boundaries.** The gated delta-net recurrence
  `S ← α·S + k·(β(v − (αS)ᵀk))ᵀ` is an affine map of the state, and apeiron's composed kernel
  `engine::delta_head_chunk` folds up to `CHUNK_MAX = 64` steps of it into one affine map with its
  own error bound `B(C)` (its refusals are named `affine chunk length` and `affine head
  geometry`). Affine maps compose associatively, and the only thing that crosses a chunk boundary
  is the state, `dk × dv` words and the deferred decay `c` per head, which is what makes a
  sequence exactly shardable: `deltanet_chunk` (`serving/peregrine/src/serve/model/deltanet.rs`)
  hands each head's chunk to that kernel and writes the exit state back for the next. The
  readouts of a later chunk depend on its entry state, so shards compose in order; what is exact is
  the boundary, not a parallel readout.
- **Sparse attention and `Part`.** apeiron's `attn_cut` (`src/attn_cut.rs`) carries a softmax read
  as partial sums with their own error budgets: `Part::exact`, `Part::dropped`, `Part::merge`
  (order-independent, `Part::empty` its identity: a monoid, tested in apeiron's
  `tests/attn_cut.rs`) and `certified_read`, which returns `N/Z` with the bound
  `(εN + V·εZ)/Z'`. No planner in this repository calls it. peregrine's own sparse read
  (`attn_head_into`, `serving/peregrine/src/serve/model/attn.rs`) thresholds by top-`A`, by a
  mass `δ`, or by the derived `PR`/`PPL` budget, none of them a certified `Part` cut, and Qwen4's
  sparsity is the file's own pooled indexer (`qsa_select`,
  `serving/peregrine/src/serve/model/qwen4.rs`), which selects whole pools before attention runs.
- **The layer pattern, read off the file.** Qwen4 alternates a delta-net on three layers in four
  with full attention on the fourth (`attention.recurrent_layers` in the GGUF,
  `full_attention_interval = 4`; layers 3, 7, …, 39 are the attention layers). The pattern is
  read from the file, not striped by this repository: there is no coprime striping of layers in
  peregrine. The two "coprime"s in the tree's code are the uzu mocker's cluster test choosing 7
  prefix groups against 4 engines (`serving/peregrine/crates/pgn-mocker/tests/cluster.rs`), a
  routing test, and the vendored modelfold's comment on a sampling stride
  (`vendor/modelfold/src/cast/direct.rs`); neither is a striping of layers.

### Measured on Qwen4-35B-A3B weights (our runs, weights only)

Qwen4-35B-A3B (arch `qwen4exp`, 40 trunk layers, 256 routed experts a layer, hidden 2048, expert
width 512) is the model these receipts read. Qwen3.6 is never substituted for it: the scripts
refuse a path naming Qwen3 and the Qwen3.6 digest, and assert the arch the run opened. No token is
run. Every number is a weight energy against a matched Gaussian control, with the floor the series
resolves; raw logs, digests and gates are under
[`bench/results/algebra-lane/`](bench/results/algebra-lane/).

- **Hyperbolic lane pairing (PR #56, `algebra_lane_test`;
  [`algebra_lane_results_qwen4.txt`](bench/results/algebra-lane/algebra_lane_results_qwen4.txt)).**
  Pairing adjacent columns of every expert matrix and folding into the lanes splits them evenly:
  `E_lower = ‖L‖²/(‖U‖²+‖L‖²)` is 0.49997–0.50012 over the nine series blk.0/19/39 × gate/up/down,
  against a Gaussian control of 0.50003 / 0.49985, and 0.49994 over all 30,720 matrices. Picking
  the most correlated pairs first concentrates the upper lane (pooled over the trunk, greedy 0.42949
  and signed greedy 0.42408) but that is what the permutation does to any matrix: on the down
  shape the Gaussian control sits at 0.46874 / 0.46631, above the real 0.44751 / 0.44104. Floor: a
  256-matrix series resolves a mean shift of 0.9–1.3e-4 (two standard errors of a per-matrix std of
  0.0007–0.0010), a 32-expert layer 2.5e-4–3.5e-4. A Qwen4-specific lane-energy effect is not
  present above that floor; that is not a claim that none exists below it. Correction recorded in
  the receipt: the `--locked` unit-test line in the merged log does not reproduce at the merged
  head, where the review's re-run exits 101 (see the gates bullet below).
- **Block-circulant structure (extended;
  [`algebra_extended_results_qwen4.txt`](bench/results/algebra-lane/algebra_extended_results_qwen4.txt)).**
  Every one of the 30,720 expert matrices is tiled at `k` = 32, 64, 128, 256 (the Q8_0 block,
  `rope.dimension_count`, `ssm.state_size`, `attention.key_length`) and each tile is
  diagonal-averaged onto the nearest circulant matrix; a two-level block-circulant projection is
  applied to the leading 256×256 block. Residual energy over total sits on the white-noise floor
  `1 − 1/k` at every width, 0.968748 / 0.984373 / 0.992187 / 0.996093 against 0.968750 / 0.984375 /
  0.9921875 / 0.9960938, every excess within 2.3e-6 of the floor (2·SEM 1.0–3.9e-6; the 64-draw
  Gaussian controls within 6e-5). There is no circulant or block-circulant structure above about
  1e-5 of the energy at these block sizes.
- **Expert pairs as cells (extended, same log).** Whole experts are the two slots of a cell,
  `U = W_i + s·W_j`, `L = W_i − s·W_j`, over all 40 layers, 128 pairs per layer and kind: up and
  down split evenly (0.50000, 0.50001; Gaussian 0.49995 / 0.50001). Gate does not quite: adjacent
  gate experts `(2k, 2k+1)` have a mean cosine of +0.0025 (Gaussian 0.0001) and
  `E_lower` 0.49872, below 0.5 in every one of the 40 layers, at a floor of 3.0e-5; greedy pairs
  from each layer's 256×256 expert Gram reach a mean cosine of 0.0065 on gate (Gaussian 0.0025),
  99.3 % of them positive, and 0.0027 on up and down, where they sit at the control (0.49868 /
  0.49865 against 0.49873 / 0.49872). Floors 5e-5 (gate) and 1e-5 (up, down).
- **RoPE frequency bands (extended, same log).** The file's ten attention layers (3, 7, …, 39;
  `attention.recurrent_layers`) each hold `attn_q.weight` [2048, 8192] Q8_0
  (`[q | gate]` per head, 16 heads of 256), `attn_k.weight` [2048, 512] (2 KV heads),
  `attn_v.weight` [2048, 512], `attn_output.weight` [4096, 2048], one shared `attn_q_norm` /
  `attn_k_norm` gain vector [256], and the sparse indexer `indexer.q_proj.weight` [2048, 512] BF16
  and `indexer.k_proj.weight` [2048, 128] with their [128] norms; `rope.dimension_count` is 64 of
  the 256-wide head (`rope.freq_base` 10,000,000), the indexer 4 heads of 128, `top_k` 2048 over
  pools of 4. Weight-row energy per rotary pair, 32 pairs from the fastest to the slowest rotation:
  white weights give 0.500 ± 0.002 of a head's rotary energy in the fast half; the real query rows
  give 0.534 ± 0.092 (pooled 0.548; per layer 0.404–0.602), with 2.9× and 3.1× a flat share in the
  two fastest pairs and 0.565–0.634× through pairs 5–14; the key rows give 0.351 ± 0.048 (pooled
  0.355; per layer 0.266–0.427), at 0.5× through most of the fast half (after 1.4× and 1.2× in
  the two fastest pairs) and rising to 1.8× at the slow end, with 42 % of the rotary energy in the
  slowest quarter; the unrotated tail carries 1.02× (query) and 1.93×
  (key) the per-dimension rotary energy; the shared norm gains are damped in the two fastest
  pairs, to 0.51 and 0.50, with a shoulder on pairs 2–4 (query 0.72/0.79/0.84, key
  0.89/0.78/0.88) before flattening. Floors: 2·SEM 0.015 (query) and 0.021 (key); the departures
  from 0.500 are 2.3× and 7× that, and the per-head spread is 46.0× and 21.8× the control's
  (0.0921 / 0.0020 for query heads, 0.0479 / 0.0022 for key heads). These are
  energies of dequantised Q8_0 rows before the QK norm; what the bands then do to attention scores
  is not measured here.
- **Gates of the extended run.** `rustfmt --check` and `clippy -D warnings` exit 0, the example's
  unit tests 8 passed / 0 failed, both splits re-hashed to the PR #56 digests. The log's
  `LOCKED_TEST=PASS` line is not a gate: re-run with an unchanged `Cargo.lock`,
  `cargo test --locked -p peregrine --example …` exits 101 on most attempts (5 of 6, then 2 of 6),
  the flap PR #56's receipt also records; the script's unlocked fallback is what runs the tests.

## Quick start

```sh
git clone https://github.com/webfold-ai/omnigenous.git
cd omnigenous
cargo check -p peregrine
cargo test -p peregrine --lib
```

Those commands ran in that order from a clean clone on the build box, on a machine without libtorch and without fontconfig's pkg-config; the rest of the workspace does not check there, as the build lines under Status say.

The cost-stack crates have their own workspaces; build steps are in [docs/COST-STACK.md](docs/COST-STACK.md). Nix configuration is in `flake.nix`. Container images are described under `docker/`. The GPU pool of `peregrine` is behind its `gpu` feature and needs a Vulkan driver.

## Scope and non-goals

- Not a hosted training service. Nothing here rents compute.
- llama.cpp is the baseline, never the inference path. No model is served through it here.
- Does not replace the nousnet design. This fork changes the training path, the accounting and the serving side.
- Performance claims are measured against named tools on the same workload and host, and carry their receipt. The process is in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md). The numbers in this README are our runs only.

## Licence

Apache-2.0. See [LICENSE](LICENSE).

## Attribution



### Serving crates (`serving/peregrine/crates/`)

Hard forks of two upstream serving engines. Each keeps its upstream licence file unchanged beside it, every copied source file keeps its upstream SPDX header, and each `Cargo.toml` was rewritten to stand alone. Provenance table: [`serving/peregrine/crates/UPSTREAM.md`](serving/peregrine/crates/UPSTREAM.md).

- **NVIDIA Dynamo** - <https://github.com/ai-dynamo/dynamo>, Apache-2.0, Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, upstream commit `c3b7504607b1e138807bbdf71cb47e52c868471e`, licence kept as `LICENSE.dynamo`. `pgn-tokens` (fork of `dynamo-tokens`), `pgn-kv-hashing` (fork of `dynamo-kv-hashing`), `pgn-kv-score` (fork of `dynamo-kv-router`'s scheduling selector, overlap scores and protocols), `pgn-mocker` (fork of `dynamo-mocker`'s core, whose engine is the separately published `aisimulate-core`).
- **uzu** - <https://github.com/trymirai/uzu>, MIT, Copyright (c) 2025 Mirai Tech Inc., upstream commit `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074`, licence kept as `LICENSE.uzu`. `pgn-uzu-macros` (fork of `uzu-engine-macros`: the kernel variant DSL and the config and test macros).
- **nousenet** [PsycheFoundation/nousnet](https://github.com/PsycheFoundation/nousnet) (Apache-2.0). It is not a GitHub fork, so GitHub does not show the link. The upstream licence is kept in `LICENSE`. Adapted cost-stack crates carry their own `NOTICE` files. The integer primitives, the accounting and the Rust inference node are Webfold work.

### Cost, energy and placement crates

Rust ports and reimplementations of published work. Each crate carries its own `NOTICE` naming the upstream files it ports, the commit or paper it was read at, and what was taken.

- **Zeus / zeusd** - <https://github.com/ml-energy/zeus>, Apache-2.0, Copyright the Zeus authors (ml-energy). `energy-meter` (the zeusd device layer: NVML `dlopen`, AMD SMI, RAPL, wrap-safe counters, windows, lease-scoped tenant reads, the energy-bracket binary) and `zeus-opt` (the NSDI'23 cost metric, the JIT power-limit optimiser, the batch-size Thompson-sampling bandit). Paper: You, Chung, Chowdhury, "Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training", USENIX NSDI 2023. See `energy-meter/NOTICE` and `zeus-opt/NOTICE`.
- **SkyPilot** - <https://github.com/skypilot-org/skypilot>, Apache-2.0, read at commit `f73b735cb1c062f2d95531d9327803362a5ca084`. `placement`: the chain DP recurrence and the cost/time model of the ILP, the egress edges and the 1 hour default runtime from `sky/optimizer.py`, plus the AWS and GCP egress tier constants - reimplemented in Rust, no Python source copied. See `placement/NOTICE`.
- **ICICLE distributed-training estimator** - <https://github.com/ICICLE-ai/distributed_training_estimator_of_LLM>, Apache-2.0, commit `712a46fe8b1071b0a56b3e655379a3ad80f6aa5a`. `webtrainer-estimator`: the regression and heuristic estimator, with the operator, NCCL and per-operator fixtures copied unmodified from upstream `Estimator/regressors/Perlmutter/*` and `Estimator/results/`. It also follows the method of Zhang et al., "Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM" (arXiv:2509.22832, CC BY 4.0). See `webtrainer-estimator/NOTICE`.
- **Calculon** - `llm-perf-model` is an analytical training-speed model adapted from Calculon.

Their integration into our training, inference and serving path is Webfold work and is described in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md), [docs/OVERLAP-INDEX.md](docs/OVERLAP-INDEX.md) and [docs/COST-STACK.md](docs/COST-STACK.md).

## Security contact

There is no `SECURITY.md`. Report vulnerabilities privately through GitHub private vulnerability reporting on this repository. Do not open a public issue.

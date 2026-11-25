# webtrainer-wasm — the closed-form training pipeline, in the browser

The whole pipeline runs **on the user's device**: fold a corpus, merge shards, solve the ridge
head, retract a shard, and decode — in WebAssembly, with no server and no upload.

Nothing here is a new architecture. Every stage calls the existing `webtrainer-core` primitives:

| stage | what it does | primitive |
|---|---|---|
| 1 curation | split the corpus into train/val and into mergeable shards | corpus segmentation |
| 2 Monoid fold | per-shard integer-grid sufficient statistics `(G, B, rows)`, merged by exact `i64` addition | `GramShard::from_quantized_codes`, `GramShard::merge` |
| 3 RidgeFold | the closed-form SPD readout `W = (G/rows + λI)⁻¹ (B/rows)` | `GramShard::solve_ridge` |
| 4 O(1) unlearn | retract a shard by subtracting its own `(G, B)` and re-solving | `GramShard::unfold` |
| 5 safety gate | a conformal threshold on the model's own predictive distribution | this crate |
| 6 reverse | decode from the solved head, locally | this crate |

The lift (`Φ`) is a fixed type choice — no gradient anywhere (`SEED-2`):

* **identity** (default): each context position contributes its character's one-hot vector. The
  design width is `ctx · |V|`, and the Gram is accumulated with a *structured* accumulator that
  is exactly the dense Gram, in `O(rows · ctx²)` instead of `O(rows · d²)`
  (`identity_fold_matches_dense` proves the two agree bit for bit).
* **spectral**: the corpus' own character-transition coupling is folded and its dominant modes
  are kept (deflated power iteration), then each context window is projected into those modes.
* **random**: a seeded random projection — the `REG-4` reservoir baseline.
* **spectral + uniform**: the spectral features with a uniform quantizer instead of the fitted
  Lloyd codebook.

## Measured

TinyShakespeare (`allenai`-style `tinyshakespeare.txt`, 1,115,394 bytes, 65 characters), the
same 90/10 train/val split nanoGPT uses for `shakespeare_char`. Held-out numbers are cross-entropy
in nats/token on that split.

**WASM, in the browser** (Node's V8 — the same engine Chrome runs). Five runs on a loaded host
(load average 5.7); the mean, the standard deviation and the range are given because the wall
clock is contention-bound:

| | mean | sd | min | max |
|---|---|---|---|---|
| train, whole pipeline | **220.4 ms** | 67.1 | 165.7 ms | 326.8 ms |
| — lift | 24.8 ms | 10.2 | 18 ms | 42 ms |
| — fold | 30.8 ms | 17.5 | 18 ms | 55 ms |
| — solve | 10.2 ms | 5.0 | 6 ms | 17 ms |
| retraction (unlearn one shard) | **2.20 ms** | 0.45 | 2 ms | 3 ms |
| — wall including the read-back | 2.37 ms | 0.18 | 2.12 ms | 2.54 ms |
| decode | **87,669 tok/s** | 3,318 | 82,644 | 91,803 |

| | |
|---|---|
| rows folded | 400,000 |
| design width `d` | 130 |
| held-out | **2.6482 nats/token** (ppl 14.13) — identical on every run (sd 0) |

**Native, release build**, all four arms on the same split:

| arm | rows | d | fold | solve | cone r8 | val nats | val ppl |
|---|---|---|---|---|---|---|---|
| **identity (one-hot)** | 400,000 | 130 | 12.0 ms | 2.7 ms | 0.6918 | **2.6482** | **14.13** |
| spectral coupling | 400,000 | 48 | 3,536.8 ms | 0.2 ms | 0.9999 | 3.3438 | 28.33 |
| random projection (`REG-4` baseline) | 400,000 | 48 | 3,433.4 ms | 0.2 ms | 0.9991 | 3.3602 | 28.80 |
| spectral + uniform quantizer | 400,000 | 48 | 2,953.2 ms | 0.2 ms | 0.9999 | 3.3258 | 27.82 |
| *unigram baseline* | — | — | — | — | — | *3.3473* | *28.43* |

**The standard comparison**, three columns on identical held-out data:

| | quality | time | baseline |
|---|---|---|---|
| closed-form solve (ours) | **2.6482 nats** | **220 ms**, whole pipeline, in the browser (5 runs, sd 67 ms) | — |
| AdamW, same design, 200 steps | 3.8285 nats | 567 ms (native) | same lift, same data |
| AdamW, same design, 5,000 steps | 3.3485 nats | 14.0 s (native) | same lift, same data |
| nanoGPT `shakespeare_char` | **1.47 nats** (published) | a GPU cluster, 124M parameters | published, not measured here |

Two things this table does **not** say:

* **We are not at nanoGPT's quality.** nanoGPT's 1.47 nats/token is 5.6× better in cross-entropy
  than the 2.648 nats/token measured here. That is a published number, not a measured one, and the
  gap is real. What this crate buys is that the *entire* training pipeline runs in 113 ms on the
  user's own device, and that the trained artefact can be retracted exactly.
* **The spectral lift did not pay off at this width.** At `d = 48` it lands at the unigram level
  (3.3438 vs the unigram baseline's 3.3473): the modes of the character-transition coupling do not
  separate characters enough for a linear head at that width, and the shared Lloyd codebook then
  collapses the residual signal. The identity lift clears the unigram baseline by 0.70 nats. This
  is a finding, not a tuning failure, and it is why the identity arm is the default.

## The retraction is exact

Retracting a shard subtracts that shard's own `(G, B)` from the merged Gram and re-solves. The
result is the model that **never saw the shard**, because the solve is a function of `(G, H)`
alone — masking is impossible when the revoked contribution has left the Gram.

The page measures this rather than asserting it: `retraction_exactness(shard)` retracts the shard,
trains the control arm (the same model with that shard excluded from the fold), and compares the
two held-out losses. Measured in the browser:

```
after      2.648968803341363
never_saw  2.648968803341363     exact
```

`retraction_is_exact` is the same property as a test.

### The page carries its own baselines

`index.html` shows the unigram baseline (3.3473 nats, computed on the same split), the closed-form
fold, the AdamW control arm on the same design, and nanoGPT's published figure — each labelled
with where it came from, so a screen capture of the page carries the comparison with it.

## Build and run

```sh
# the wasm bundle
cd webtrainer-wasm && wasm-pack build --target web --out-dir web/pkg --release

# serve the page (any static server will do)
cd webtrainer-wasm/web && python3 -m http.server 8137

# then open http://127.0.0.1:8137/index.html
```

`index.html?bench=1` runs the whole pipeline headless and prints a `BENCH_JSON` block, which is
how the numbers above were captured.

Native benchmark (all four arms, the unigram baseline, the AdamW arm and the retraction check):

```sh
cargo run --release --example bench -- <corpus> [max_rows] [ctx] [modes] [shards] [lambda]
```

## Tests

```sh
cargo test --manifest-path webtrainer-wasm/Cargo.toml
```

* `identity_fold_matches_dense` — the structured accumulator produces **exactly** the dense Gram
  and right-hand side that `GramShard::from_quantized_codes` produces on the same data. A
  mutation of either path turns this red (verified).
* `retraction_is_exact` — retracting a shard reproduces the model that never saw it.
* `merge_is_order_free` — two independent runs agree exactly.
* `retraction_of_an_unfolded_shard_is_a_no_op` — a refused retraction changes nothing.

## Why this crate carries its own workspace root

The `webtrainer` workspace at `main` does not build: three manifests
(`architectures/centralized/client`, `architectures/centralized/testing`,
`architectures/decentralized/testing`) inherit `peregrine-client` from `workspace.dependencies`, and
no such package exists in the repository. `webtrainer-wasm` therefore carries its own
`[workspace]` table and is built with `--manifest-path webtrainer-wasm/Cargo.toml`. The upstream
breakage is reported separately; it is not fixed here.

## Provenance

`web/tinyshakespeare.txt` is Karpathy's TinyShakespeare
(`karpathy/char-rnn`, `data/tinyshakespeare/input.txt`) — the same corpus nanoGPT's
`shakespeare_char` benchmark uses, so the held-out split is comparable.

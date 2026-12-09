# peregrine-ng

peregrine-ng is a Rust library crate (`src/lib.rs`, exposing `countlm` and `serve`). 
## What is here

- `src/serve`: generation and an OpenAI-compatible HTTP server. `src/serve/server.rs` serves
  `GET /health`, `GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`.
- Model loaders: safetensors (`src/serve/model/loaders.rs`, `src/serve/model/shards.rs`) and
  GGUF (`src/serve/gguf.rs`).
- `src/countlm.rs`: the byte-level count model.
- Vulkan/SPIR-V GPU decode path (`src/serve/gpu.rs`), behind the `gpu` Cargo feature. The feature
  forwards to modelfold's `gpu` feature. It is off by default.
- `src/bin/fold_profile.rs`: the `fold-profile` CLI for one-pass MoE profile capture, corpus
  mixing/unfolding, saliency-weighted tier + ridge-head planning (`<model>.wfprof`), held-out
  evaluation, and fail-closed serving verification.

## Serving a fold-trained count model

A `CountLM` (the byte-level Kneser-Ney count model, `src/countlm.rs`) is served by its own backend,
`serve::CountLmModel`, not by `Engine`. A model directory holds `countlm.seed` (what `CountLM::save`
writes; modelfold-written seeds load unchanged) and an optional `config.json` (`{"name": "...", "order": N}`;
`order` must match the seed). The tokenizer is the 256 bytes, so there is no `tokenizer.json`.
`Backend::open(dir, ...)` picks the count model when `countlm.seed` is present and `Engine::load`
otherwise; `Engine::load` itself refuses a count-model directory by name.

```sh
cargo run --release --example countlm_serve -- train corpus.txt ./tiny 8
cargo run --release --example countlm_serve -- serve ./tiny 127.0.0.1:8080

curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/completions -d '{"prompt":"the quick ","max_tokens":64,"temperature":0.8,"top_p":0.95,"seed":7}'
curl -sN localhost:8080/v1/completions -d '{"prompt":"the quick ","max_tokens":64,"stream":true,"seed":7}'
curl -s localhost:8080/v1/countlm/score -d '{"text":"held-out text to score"}'   # bits per byte
curl -s localhost:8080/v1/chat/completions -d '{}'                                # 400: no chat template
```

`max_tokens` and `usage` count bytes; the same `seed` replays the same bytes (sampling is
`temperature`, then `top_p`, then a SplitMix64 draw; `temperature: 0` is greedy). `/v1/countlm/score`
returns exactly `Reader::bits_per_byte` of the text (the first byte has no context and is not scored).
`n != 1`, `stop`, `echo` and `logprobs` are rejected with a 400 rather than ignored. The count server is
a separate listener (`serve_countlm`); it does not share a port with the neural `serve`.

## One-Pass MoE Fold Profiling (`fold-profile`)

For a `qwen4exp` checkpoint (Qwen4-35B-A3B; the CLI refuses a `*Qwen3*` path with exit 64 and any
other `general.architecture` with exit 66), ONE teacher-forced prefill pass per corpus captures a
per-corpus **fold shard** (`<corpus>.wfshard`, keyed by `weights_sha256 + quant_tag + corpus_id`).
Unsloth-simple in its collection — each expert's uses are counted on the same rows — and exact in
its arithmetic: every additive fold lives in a group over `ℤ`, so shards mix in any order and
subtract bit-for-bit.

The folds (`src/serve/model/fold_profile.rs`):

| # | fold | law | used by |
|---|---|---|---|
| 1 | `T1` | per-(layer, expert) routed counts | the naive usage-count arm; law T |
| 2 | `REAP` | `σ_e = Σ_t round_shift_32(ŵ_t · isqrt(Σ_i ŷ_{t,i}²))` on the Q32.32 grid (`i128`), with `Σ ŵ`, `n_e`, `Σ‖y‖`, `Σ‖y‖²` | the real saliency arm; tier traffic |
| 3 | `act2` | activation second moments, per layer and per expert in 64-channel blocks | Lloyd codebook fit → `choose_format` |
| 4 | `Gram` | per layer-pair router-logit sufficient statistics (`XᵀX`, `XᵀY`) | the closed-form ridge `SERVEFOLD_ROUTE_HEADS` |
| 5 | `CountLM` | per-layer routing-stream n-gram counts | token-ahead prefetch |
| 6 | `census` | inter- and intra-layer expert co-activation counts | co-activation neighbours |
| 7 | `vmax` | per-layer maxima of the MoE input, the logits and the expert outputs (a **join-semilattice**: merge is the pointwise max, exact and order-free; after `unfold` an upper bound — stated, not hidden) | the activation-absmax audit |
| 8 | `gate` | the renormalised top-k gate's worst `|Σ w − scale|` in f64 ulps (a max) and the event / violation counts | the within-`k`-ulp audit |
| 9 | `QSA` | per attention layer: pools visible / kept, top-k churn against the previous step, block-64 / block-256 skip counts, the longest context | the KV-indexer audit and the i8 block-summary byte accounting |

The REAP law is the value path's: `ŵ = q32_word(w)` and each `ŷ_i = q32_word(y_i)` (round to
nearest, ties up — `round_shift_32`'s convention read on a real value), `isqrt` of the exact
`Σ ŷ²` (floored, `fixed_rsqrt`'s root policy), ONE `i128` product and ONE `round_shift_32`. apeiron
keeps `round_shift_32` and `isqrt` crate-private, so both are local copies, tested against their
published behaviour; apeiron's exact fixed-point router (`engine::ops::moe::gate_weights`) hands its
Q32.32 gate words to the same accumulator unchanged (`from_fixed_gate`).

```sh
# 1. One-pass capture per corpus -> <corpus>.wfshard + .json manifest; prints the audits.
#    --tiered --tier-cap N: N experts resident per layer, the rest fetched on demand through the
#    per-layer LRU (a fetched expert is the resident one bitwise: the shard is the untiered
#    capture's exactly, pinned by test; the tier bill — resident hit rate, fetch events, cold
#    bytes/token — prints with the audits). An untiered load owns every expert in heap RAM.
fold-profile capture --model <gguf> --corpus c1_cal.jsonl --corpus-id c1_onpolicy --out c1.wfshard

# 2. Corpus as a dial: integer mix, exact unfold, and the group identity check
fold-profile mix     --out mix.wfshard --corpus-id mix 1:c1.wfshard 1:c2.wfshard
fold-profile unfold  --from mix.wfshard --subtract c2.wfshard --out c1_again.wfshard
fold-profile verify-equal c1_again.wfshard c1.wfshard   # exit 0 identical, 2 Abelian-identical, 1 broken

# 3. Plan: the .wfprof sidecar (exact byte size printed), the ridge heads, and the 25/50/75 table
fold-profile plan --shard mix.wfshard --out qwen4.wfprof --prune-json prune.json --export-heads heads.sfhead

# 4. Held-out whole-trajectory evaluation (--tiered: both passes on a tiered engine, the measured
#    pass reads the TIER_* counters), serving verification
fold-profile eval --model <gguf> --heldout c1_heldout.jsonl --profile qwen4.wfprof --shard c1.wfshard --tiered --tier-cap 64
fold-profile verify-serve --model <gguf> --profile qwen4.wfprof --prompt-file prompt.txt
```

**The pruned expert format and the ε-bisection** (`src/serve/model/fold_prune.rs`). Law C
(`apeiron::engine::choose_format`) over a five-row table `[f16, q8, q4, q2, pruned]`: the pruned
row carries the expert's **pruning error** — its share of the layer's signal in ppm,
`p_e = floor(S_e·10⁶/ΣS)`, where `S_e` is either the exact REAP saliency or the routed count — and
`0` bytes, so C2 admits it whenever `p_e ≤ ε`. The budget `ε` for a target fraction is the smallest
integer with `pruned(ε) ≥ target`, found by bisection on `[0, 10⁶]` in 20 steps (law B); law P then
places the RETAINED experts (a zero-byte expert would take tier 0 under law P's `+∞` density, so
pruned experts take no tier). `plan` prints the 25/50/75% table for both arms — `ε`, the count
reached, the saliency and the count kept, the overlap between the arms' pruned sets — per layer and
as totals over exact integer sums, and `eval` measures on held-out trajectories what each arm
drops: the routing events that touch a pruned expert, and the gate mass and saliency lost.

Serving dials:
- `SERVEFOLD_PROFILE=<path.wfprof>`: loads the sidecar, verifies `weights_sha256` and the model
  shape **fail-closed** before reading tensor payloads, feeds tier placement via
  `apeiron::engine::plan_tiers`, and wires the fitted ridge heads into `TierTable::heads`.
- `SERVEFOLD_TIER_WEIGHT=saliency|count|hybrid:<pct>`: REAP saliency vs raw `T1` traffic.
- `SERVEFOLD_REPLAN=1` (`SERVEFOLD_REPLAN_ALPHA=0.5`): after prompt prefill, the
  `O(L·(E² + E·T))` re-plan over the per-request routing tally re-ranks the decode cache and the
  layer-ahead prefetch priority; greedy decode stays bit-identical (pinned by test).

The build-box run and its receipts live in `bench/results/fold-profile/`.

## Features

Declared in `Cargo.toml`:

```toml
[features]
default = []
gpu = ["modelfold/gpu"]
```

Enable the GPU path with `cargo build --release --features gpu`.

## The decision models are held to the atlas pattern

`src/serve/decider.rs` (the `FoldDecider` and its HTTP surfaces) is a workload
like any other, so it is solved the way the atlas solves every workload. The
canonical statement, extracted from the code that implements it, with
`file:line` for every claim, is
**[`apeiron/docs/ATLAS-PATTERN.md`](https://github.com/webfold-ai/apeiron/blob/main/docs/ATLAS-PATTERN.md)**
(webfold-ai/apeiron, PR #24). In four moves:

1. **collapse the operator into a stationary sufficient statistic** — exact
   `i64` `G = XᵀX` (`apeiron::learn::gram::gram_fold_i8`);
2. **measure the spectrum before the solve**, on that same `G`
   (`cone_fraction = Σλ²/‖G‖_F²`, printed with the number);
3. **solve directly in the continuous target basis** — one Q32.32 Cholesky
   (`apeiron::learn::solve::chol::chol_solve`), no fitted second head;
4. **three columns against a named baseline on the same split**, with the
   reservoir baseline (REG-4) as the floor.

Three consequences for this crate, stated because they have been got wrong:

- **A read that does not beat the majority-class baseline on real traffic is a
  lift/spectrum finding, not a third attempt.** The measured boundary is
  already in the tree (PR #11, `examples/systemone_measure.rs`, 3,396 real
  harness requests): tier 0.5557 vs majority **0.5989**; model 0.1228 vs
  majority **0.4452**; the same head reads a Rust request at **0.042** and a
  trivia lookup at **0.420**. The fix is in the lift or in the criterion — not
  in another architecture, and not a third solve of the same number.
- **No fitted support head over the criteria.** The criteria the question names
  **are** the head: a typed question is a one-shot anchored shard
  `G_q = G + φqφqᵀ`, read with the model's own ridge read
  `κ_i = φ̂qᵀ(Ḡ_q+λI)⁻¹φ̂c_i`, with the softmax temperature 1 *by
  construction* — and `noul = 1 − cone_fraction` restricted to the criteria
  (related 0.2054, unrelated 0.5130) as the honest answer when the fold does
  not span them.
- **The model returns the continuous read; the cut belongs to the policy**
  (telos-policy Cedar/ZEN), not inside the model.

## Dependencies

The dependencies are git dependencies on GitHub, pinned to a full revision. From `Cargo.toml`:

```toml
apeiron   = { git = "https://github.com/webfold-ai/apeiron",   rev = "85b404b8dc89903c5c588a2cd1d10bfa5b9e64bc" }
wirefold  = { git = "https://github.com/webfold-ai/wirefold",  rev = "28d875794d4541eb952d23984be411348dc3f1c0" }
modelfold = { git = "https://github.com/webfold-ai/modelfold", rev = "bd6c5b108b2de91fd2face4e875fb526e46cd13a" }
```

A build needs network access to that host.

## The decision surface reads an image when it was fitted with one

`/decide`, `/search` and `/v1/systemone` read text, and they read an image **only when the
decider was fitted on images**: the image coordinates are part of the same Gram as the text, so
the read can use both. The health surface says which: `"input_modalities": ["text","image"]` and
`"max_images": 1` for an image-aware decider, `["text"]` and `0` for a text-only one.

An image the decider cannot read is **refused** with `422` and a named reason
(`image_input_unsupported`) rather than answered from the text alone — an ignored image field is
an answer computed from missing evidence. So are the shapes the surface does not read: a list of
images, and an image URL (nothing is fetched).

The wire is one object: `{"image": {"width": W, "height": H, "channels": 3, "data_base64": "..."}}`
— raw RGB, no URL, no decoder. The pixels are lifted by the fold-native image lift in
`modelfold` (a Lloyd codebook over patches plus the leading coupling modes, fitted in one pass on
the corpus' own images), and the coordinates join the text coordinates in the same basis.

The full path — what the stack has, what is still missing, and what must not be claimed — is
[`docs/IMAGE-DECISION-PATH.md`](docs/IMAGE-DECISION-PATH.md). The boundary tests and their
reproducible gate are `src/serve/decider_image_tests.rs` and `scripts/verify_image_boundary.sh`.

## Vendored crates (Dynamo fork)

`crates/pgn-tokens` and `crates/pgn-kv-hashing` are hard forks of NVIDIA Dynamo's `dynamo-tokens`
and `dynamo-kv-hashing`, under Apache-2.0 (`crates/LICENSE.dynamo`). Provenance and the list of
changes are in `crates/UPSTREAM.md`. Planned work and what is proved are in `crates/ROADMAP.md`.
They are excluded from the workspace:

```toml
[workspace]
exclude = ["crates/pgn-tokens", "crates/pgn-kv-hashing"]
```

## License

Apache-2.0. See [LICENSE](LICENSE). The vendored Dynamo forks under `crates/` carry their
upstream NVIDIA Apache-2.0 notices (`crates/LICENSE.dynamo`), which are retained.

<!-- webfold-release:start -->
## What this is

**Peregrine-ng** is the routing plane: the pure-Rust `FoldDecider` answers routing questions in sub-millisecond time from folded statistics, with no Python model in the request path.

## Quick start

```bash
cargo run --release --example decider  # live routing benchmark
```

## Status

Merged on `main`: the FoldDecider routing benchmark and its integration.

## Reproducing the published numbers

The MLCommons atlas, the fleet benchmark, and the pre-print's tables are reproduced by the
`webfold-ai/peregrine` package (private during the release window): one setup script, one test runner,
and a setup guide that names the dataset, the hardware tiers, and the expected values per tier.
Numbers quoted here are measured outputs of merged `main` commits, not projections.

## Authors and attribution

- **Lucas 'Paperboy' Rose-Winters** — creator of `apeiron` and the machine-proof framework the fold-based decision rule is derived from; his work inspired and underpins this crate.
- **Clay Townsend** and **Liam Lloyd** — core of the pre-print and of the benchmark narrative.
- **Webfold AI** (Launceston, Tasmania, Australia) — platform integration, production services,
  release engineering, and the business framing.

## License

See `LICENSE` in this repository. Third-party datasets and models keep their own terms; the
reproduction guide names each one and where its licence applies.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
## Where the rest of the stack lives

This repository is one part of the Webfold stack. The parts you need are **not** here:

| what | where |
|---|---|
| **the evals** — one binary, 101 benchmarks, closed-form scoring, zero model calls in the judging path | [`webfold-ai/agent-evals`](https://github.com/webfold-ai/agent-evals) |
| **the gates** — the caretakers that refuse work (policy, provenance, scope) | [`webfold-ai/caretaker`](https://github.com/webfold-ai/caretaker) |
| **the store** — the substrate; new storage code belongs here | [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| **the training** — the distributed fleet and the Gram/RidgeFold shards | [`webfold-ai/webtrainer`](https://github.com/webfold-ai/webtrainer) |
| **the models** — the model crates and the checkpoint format | [`webfold-ai/modelfold`](https://github.com/webfold-ai/modelfold), [`webfold-ai/seed-format`](https://github.com/webfold-ai/seed-format) |
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine-ng`](https://github.com/webfold-ai/peregrine-ng), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
| **the statistics** — the monoid, the Gram, the significance tests | [`webfold-ai/statfold`](https://github.com/webfold-ai/statfold) |
| **the product** — the engine | [`webfold-ai/webfold`](https://github.com/webfold-ai/webfold) |
| **the agent** — the coding agent the harness adapters are written for | [`webfold-ai/webfold-coding-agent`](https://github.com/webfold-ai/webfold-coding-agent) |

**The evals are the gate.** A change is measured by `agent-evals` (or by the benchmark
harness in this repository), never by a private script:

```sh
git clone https://github.com/webfold-ai/agent-evals && cd agent-evals
cargo build --release
./target/release/agent_evals list                    # every benchmark it knows
./target/release/agent_evals run <bench> --dataset=<file>.jsonl
```

If a benchmark you need does not exist there, add it there — not in a scratch
directory next to the code.

<!-- webfold-release:end -->

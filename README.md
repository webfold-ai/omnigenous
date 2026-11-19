# peregrine-ng

peregrine-ng is a Rust library crate (`src/lib.rs`, exposing `countlm` and `serve`). It is the
inference/serving engine extracted from bedrock. It is not published (`publish = false`).

## What is here

- `src/serve`: generation and an OpenAI-compatible HTTP server. `src/serve/server.rs` serves
  `GET /health`, `GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`.
- Model loaders: safetensors (`src/serve/model/loaders.rs`, `src/serve/model/shards.rs`) and
  GGUF (`src/serve/gguf.rs`).
- `src/countlm.rs`: the byte-level count model.
- Vulkan/SPIR-V GPU decode path (`src/serve/gpu.rs`), behind the `gpu` Cargo feature. The feature
  forwards to modelfold's `gpu` feature. It is off by default.
- There is no `src/bin`. The crate builds only as a library.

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

## Features

Declared in `Cargo.toml`:

```toml
[features]
default = []
gpu = ["modelfold/gpu"]
```

Enable the GPU path with `cargo build --release --features gpu`.

## Dependencies

Dependencies are git dependencies on a GitLab host, not crates.io. From `Cargo.toml`:

```toml
hashtrinity = { git = "https://gitlab.tas.twn.network/twn/ptyktos/hashtrinity.git", branch = "main", ... }
modelfold = { git = "https://gitlab.tas.twn.network/twn/ptyktos/modelfold.git", branch = "main" }
```

A build needs network access to that host. I have not built the crate off-network, so this
README makes no claim about the exact failure.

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
| **the gates** — the caretakers that refuse work (policy, provenance, scope) | [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) |
| **the store** — the substrate; new storage code belongs here | [`Ptyktos/sangdb`](https://github.com/Ptyktos/sangdb), [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| **the training** — the distributed fleet and the Gram/RidgeFold shards | [`webfold-ai/webtrainer`](https://github.com/webfold-ai/webtrainer) |
| **the models** — the model crates and the checkpoint format | [`webfold-ai/modelfold`](https://github.com/webfold-ai/modelfold), [`Ptyktos/seed-format`](https://github.com/Ptyktos/seed-format) |
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine-ng`](https://github.com/webfold-ai/peregrine-ng), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
| **the statistics** — the monoid, the Gram, the significance tests | [`Ptyktos/statfold`](https://github.com/Ptyktos/statfold) |
| **the product** — the engine, the API and the console | [`webfold-ai/webfold`](https://github.com/webfold-ai/webfold), [`webfold-ai/webfold-saas-api`](https://github.com/webfold-ai/webfold-saas-api), [`Ptyktos/ptyktos-webgui`](https://github.com/Ptyktos/ptyktos-webgui) |
| **the agent** — the coding agent the harness adapters are written for | [`Ptyktos/ptyktos-coding-agent`](https://github.com/Ptyktos/ptyktos-coding-agent) |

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

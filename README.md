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

No license file or `license` field is present in this repository. The vendored crates carry
their upstream Apache-2.0 notice.

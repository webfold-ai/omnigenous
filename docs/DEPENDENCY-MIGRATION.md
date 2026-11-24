# Dependency migration — off `bedrock`, and why the workspace could not build

**Date:** 2026-11-23 · **Scope:** this repository's dependency surface.

## 1. The finding that started it

`bedrock` was used in this workspace for exactly **four** things, and none of them is
bedrock-specific:

| used for | sites | real home |
|---|---:|---|
| `bedrock::cli::Args` — the flag parser | 49 | **`peregrine_core::cli`**, a module of the core crate (§3) |
| `bedrock::model::Seed` — the `.seed` checkpoint | 1 | [`webfold-ai/seed-format`](https://github.com/webfold-ai/seed-format) |
| `bedrock::model::Tokenizer` — the B/U n-gram counter | 2 | [`webfold-ai/tokenizer`](https://github.com/webfold-ai/tokenizer) (§4) |
| `bedrock::lorelake::Lorelake` — the versioned runtime | 4 | [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| `bedrock::transport::*` — the transport surface | 11 | **still `bedrock`** — see §6 |

**And `bedrock` is unbuildable as it stands.** Its current `main` declares
`memoryfold = { git = "https://github.com/Ptyktos/memoryfold" }` — **a repository that does not
exist** (the crate lives inside `webfold-ai/iotadb` as a workspace member, and the old GitLab
mirror is `twn/ptyktos/memoryfold`). So `bedrock`'s own dependency graph cannot resolve, on any
machine, from its current `main`. This change pins `bedrock` to `54aaf1e` — the last rev that names
the GitLab URL, which does resolve.

## 2. The manifest repairs — the reason nothing here compiled

`cargo` rejected the **whole workspace** before it looked at a single crate:

```
error: failed to load manifest for workspace member `architectures/centralized/client`
Caused by: error inheriting `psyche-client` from workspace root manifest's `workspace.dependencies.psyche-client`
Caused by: `dependency.psyche-client` was not found in `workspace.dependencies`
```

Two separate defects, both from the **half-done `sangdb` → `iotadb` / `psyche-*` → `webtrain-*`
rename**:

1. **Nineteen broken aliases.** Every `webtrain-*` path alias in the root manifest named a package
   whose real name is `psyche-*`:

   ```
   webtrain-core = { path = "./shared/core" }        # the package is `psyche-core`
   peregrine_core::client = { path = "./shared/client" }    # the package is `psyche-client`
   … sixteen more
   ```

   Cargo requires the dependency key to match the package name unless `package = "…"` is given, so
   **every one of these was rejected**. The code — 156 uses of `psyche_coordinator::`, 148 of
   `psyche_coordinator::`, 115 of `psyche_core::`, and so on — uses the `psyche_*` names throughout.
   The aliases are renamed to their real package names.

2. **Sixteen aliases that did not exist at all.** Members inherit `psyche-coordinator`,
   `psyche-core`, `psyche-data-provider`, `psyche-eval`, `psyche-event-sourcing`,
   `psyche-inference`, `psyche-metrics`, `psyche-modeling`, `psyche-network`, `psyche-tui`,
   `psyche-watcher`, `psyche-python-extension-impl`, `psyche-solana-authorizer`,
   `psyche-solana-coordinator`, `psyche-solana-rpc`, `psyche-solana-treasurer` — and the root
   defined none of them.

**This is the single most valuable thing in the change.** Before it, no crate in this workspace
could be compiled, so every defect below was invisible behind it.

## 3. `peregrine_core::cli` — the flag parser, recovered verbatim

`bedrock::cli::Args` does not exist in bedrock any more: `Ptyktos/bedrock` has no `cli` module on
any of its four branches, and `git log -S "struct Args"` finds it only at `8af3c62`, the commit
that extracted bedrock's source out of the fold monorepo.

The parser was recovered **byte-for-byte** from that commit's `src/platform.rs` (the `pub mod cli`
block, lines 9–148) and moved to `shared/cli/`. It was **not rewritten**: the behaviour that
decides whether a `--flag` consumes the next token is load-bearing for every binary here, and it
was already specified and tested at the source. The six recovered tests come with it.

The parser was **not** rewritten, and the difference matters. A schema-free parser has to guess
whether `--overwrite` is a switch or `--run-id abc` is a value; bedrock's rule is *"consume the next
token only if it does not itself look like a flag"*, which is not the same as a list of known
boolean flags. A rewrite would have silently changed how every binary in the workspace parses its
command line.

`shared/cli` has **zero dependencies**, no derive macro, no unsafe.

## 4. `webfold-ai/tokenizer` — the orphan

bedrock's `ecd714f` (2026-09-21) extracted `model/{seed.rs,tokenizer.rs}` to two standalone
repos — *"verified building standalone before push"* — and **never pushed them**. The `Seed` half
survived as `webfold-ai/seed-format`; the `Tokenizer` half did not, and every workspace that
referenced it was left pointing at a crate that could not resolve.

`webfold-ai/tokenizer` is created here with the recovered source (`src/model/tokenizer.rs` at
`ecd714f^`), 213 lines, its four tests, and exactly one change: the table's home.
`crate::sangdb::Store` — the store face as it was named in September — is now
`apeiron::map::hashtrinity::Table`, the in-tree port the rest of the stack moved to. Same API
(`new` / `get` / `put` / `insert_with` / `iter`), so the body is unchanged.

## 5. The path dependency that left the repository

`shared/core/Cargo.toml` carried:

```toml
hashtrinity-crypto = { path = "../../../fold/hashtrinity-crypto" }
```

A path dependency **outside** this repository breaks every clone that is not laid out in exactly
one way — cargo cannot resolve it at all for a reviewer. The crypto is already in the stack:
`apeiron`'s `src/map/hashtrinity/crypto.rs`, public and released. It is now a rev-pinned git
dependency on `webfold-ai/apeiron`.

## 6. What is left, and why

`shared/network` still depends on `bedrock`, for the transport surface — and that is the **one
remaining item**, which is not a dependency rename:

**The network layer's extraction was incomplete.** Four psyche-network types were defined
*inline* in bedrock's `src/bindings/psyche_network/mod.rs` and were not carried into the
extracted `shared/network`:

- `DiscoveryMode` (`Local`, `N0`) and `RelayKind` (`Disabled`, `N0`) — small, portable, and
  trivially ported;
- `NetworkConnection<BroadcastMessage, Download>` and `NetworkEvent<BM, D>` — the **iroh-era**
  types, with `init_with_custom_protocol`, `poll_next`, `DownloadManager`, `GossipSender`,
  `ClientMetrics`.

Neither the standalone `webfold-ai/transport` nor the modern `Ptyktos/transport` provides them:
`transport` has `NativeConnection` and `DiscoverySource`, not `NetworkConnection` and
`DiscoveryMode`. The inference-node's bins import all four from `psyche_network`, so they must
exist at that crate's root.

**`shared/network` also carries 22 module files that are not declared as modules** (`tui.rs`,
`p2p_model_sharing.rs`, `test.rs`, `router.rs`, `allowlist.rs`, …) — they were taken from bedrock
as files, while the inline definitions in bedrock's `mod.rs` were left behind. And `legacy.rs` —
the file gated on `feature = "legacy-iroh"` — re-exports the **native** transport, so the gating
and the content are inverted.

**Removing `bedrock` from `shared/network` is therefore a port of the network layer, not a
dependency swap.** It is the remaining work, and it is now precisely specified.

### 6.1 The graph conflicts that surfaced once the manifests loaded

With the manifests fixed, the resolver could finally see the graph, and two **pre-existing**
conflicts appeared — both downstream of `bedrock`:

| conflict | detail | status |
|---|---|---|
| `iroh 1.0.2` pins `ed25519-dalek =3.0.0-rc.0` — a **release candidate** — which blocks the `rayon 1.12` that `modelfold` requires | `iroh 1.0.2 -> ed25519-dalek =3.0.0-rc.0`; modelfold has required `rayon = "1.12"` since 2026-10-26 | **fixed here**: `iroh` bumped to 1.0.3 |
| `jsonwebtoken v12` requires `ed25519-dalek ^3` | reached via `bedrock -> memoryfold -> aim-core -> jsonwebtoken` | **open**, and it is downstream of the network layer's `bedrock` dependency |

### 6.2 The legacy tch path

`architectures/{centralized,decentralized}/testing`, `tools/rust-tools/{expand-distro,psyche-sidecar}`
and `python/extension-impl` require `tch` **by default**, and the pinned `tch` expects **PyTorch
2.9.1** while this machine has 2.6.0 (`LIBTORCH_BYPASS_VERSION_CHECK` skips the check, but the
generated C++ bindings do not compile against the older ABI). Those five members are excluded from
the local gate; the rest of the workspace does not need libtorch.

## 7. What was verified, and what was not

| claim | status |
|---|---|
| `peregrine_core::cli`'s tests pass | **measured** — 6 passed, 0 failed |
| `webfold-ai/tokenizer`'s four recovered tests and its doctest pass | **measured** — 4 passed + 1 doctest, 0 failed |
| the workspace's **manifests load** | **measured** — `cargo` now resolves the workspace instead of failing on `architectures/centralized/client` |
| the whole workspace compiles | **not claimed** — blocked by §6.1's open conflict and §6's network port |
| `cargo test --workspace` | **not run** — the graph does not resolve yet |
| no published number moved | the twelve `CLAIMS.yaml` rows do not depend on webtrainer's build, and nothing in this change touches a measurement |

## 8. The scoped `.cargo/config.toml`

The `[patch]` for memoryfold's path dependencies used to live in the **machine-global**
`~/.cargo/config.toml`, where it was wrong twice over: a global `[patch]` makes cargo record
`[[patch.unused]]` in the lock file of *every* crate on the machine, so `cargo build --locked`
failed everywhere; and the local checkouts it pointed at were stale copies whose manifests still
named the archived `hashtrinity`.

It now lives in **this repository**, where it applies only here, and it is correct:

```toml
[patch."https://gitlab.tas.twn.network/twn/ptyktos/memoryfold.git"]
memoryfold = { git = "https://github.com/webfold-ai/iotadb", rev = "9ecdbfc", package = "memoryfold" }

[patch."https://gitlab.tas.twn.network/twn/ptyktos/sangdb.git"]
sangdb = { git = "https://github.com/webfold-ai/iotadb", rev = "9ecdbfc", package = "iotadb" }

[patch."https://github.com/webfold-ai/iotadb"]
guardfold = { path = "/home/ctown/projects/guardfold" }
modelfold = { path = "/home/ctown/projects/modelfold" }
```

Both renames land on **one** source: `memoryfold` is now a workspace member inside
`webfold-ai/iotadb`, and `sangdb` is the same crate under its old name.

# Home admission receipt · Orca item 80 · source only

**Disposition on 2026-11-30.** The runnable source and prospective analysis are frozen. The first native A replay, compile, fixture, CPU pilot and quality measurements are pending. No resource grant has been relayed. Hubert owns the single request to Home `d6c15d96-b6c1-4e0a-a37c-97faf67aee4f`, epoch `HOME-41-72-20261129-1`. @yokoszn owns the source and draft. [Execution task](https://projects.tas.twn.network/twn-0bev/spaces/benchmarking-HQ9NZzegA79l50n3PaFzuH/kanban?taskId=test-a-second-input-pass-HhXxqqrMxFTqyyAQtntqVz) · [Frozen protocol, costs, controls and stop rules](https://github.com/webfold-ai/webtrainer/blob/b0c331ee4baa021628a3e983f7daa72a1fe400a0/docs/research/item80/PROTOCOL.md)

## Source identity

| Input | Immutable identity |
|---|---|
| Webtrainer base → experiment | `29f34df64da5a487eaaa11a08ff98c69c42dee69` → `b0c331ee4baa021628a3e983f7daa72a1fe400a0` |
| Source package | 225,280 bytes, SHA-256 `10f53cd2a7b8d898b6afaafc5be29d26105bcf2a0826c89c31b8c2bf472df02f` |
| Package file manifest | 18 entries, SHA-256 `a9d0fc78eb9c5505e018b67bc4952e965b0d50d548d90b8e61649e1a38c38641` |
| Standalone Cargo.lock | SHA-256 `8c2420173b8c2abaea40a86c3ded0975e04e0c3cd4fb9d9c20b606857388b3c7`, 24 packages / 34 resolved dependency edges |
| Preregistration | SHA-256 `634430a0d8bcc4729ff0e90fc0c1560bd5a8a13995c3076f13e3f949e4f3f615` |
| Direct cell and checkpoint code | Apeiron `af6c7ef9e76844feff5aed1911eeb4df6fe25eaa`, seed-format `bac79ef9a65a1e9e77af88cb9d0138bb8dc8a683`. Seed-format uses wirefold `19f59c44bfe81fa80b6a976813dd0bf54c280bbb` with its own Apeiron `85b404b8dc89903c5c588a2cd1d10bfa5b9e64bc`. Both copies count toward the build. |
| Synthetic pilot input | ASCII `x=1;y=2;?x:1`, no newline, SHA-256 `924b4bc62f0ca0396d9154bb56d5041db4cc9d710156d1b12d071f76c2b4e777`. Seed 41; quality denominator zero. |
| Later data and grader | Split manifest `705192dde39063c34bb96981403de53288d1b57d0516130f5be2475c8b79c3f9` records the SHA-256 of each byte stream, document list, and original compressed source. World generator and all scorer adapters are hashed in SHA256SUMS. Transfer file hashes and revision are frozen in the protocol. |
| Historical reference | `ordinary-s41-fixed.pt` SHA-256 `d0fda76b54cd22c1c7f6d72da0e0ab866c4de0b8efaa3d1d57d731837ff009e3` verified against the upstream checksum list. Weights were never fetched or imported. |

Local source package for Hubert: `/home/ctown/.local/share/orca/item80-receipts/b0c331ee4baa021628a3e983f7daa72a1fe400a0.tar`. To reproduce from a Webtrainer clone:

```sh
git archive --format=tar --prefix=item80/ b0c331ee4baa021628a3e983f7daa72a1fe400a0 \
  LICENSE .cargo/config.toml docs/research/item80 webtrainer-core/Cargo.toml webtrainer-core/src \
  webtrainer-wasm/Cargo.toml webtrainer-wasm/Cargo.lock webtrainer-wasm/src \
  webtrainer-wasm/examples/bench.rs webtrainer-wasm/examples/bench > item80.tar
sha256sum item80.tar
```

The archive contains source and a lockfile. Home supplies the locked dependency cache and toolchain. A static resolution from the extracted archive succeeded with no network access. From the allocation directory *outside the checkout*, run Cargo with an absolute `--manifest-path`; the distributed repository's root Cargo config has two irrelevant same-source patches whose unused-lock ordering produced intermittent `--frozen` refusals in the source checkout. The supplied wrapper uses the extracted-package path.

## Placement and resource request

Preparation host `ctwn-lpt.corp.tas.twn.network`, x86_64 Linux 6.12.113+deb13-amd64. Source toolchain rustc 1.96.1 (`31fca3adb283cc9dfd56b49cdee9a96eb9c96ffd`), cargo 1.96.1 (`356927216`), rustfmt 1.9.0, Python 3.13.7. The source host has no `nix` executable. The actual execution host, CPU and available cache are for Home to assign. The repo's `.envrc` uses its flake. Its lock digest is `95fdcef35121f7a7004f6abae41ccf997c8209855659bed3928b730b162c94fb`; it pins crane `0bda7e7d005ccb5522a76d11ccfbf562b71953ca` and rust-overlay `cf4a68749733d45c0420726596367acd708eb2e8`. The default dev shell also includes Solana, Python and CUDA-related dependencies. Use the **already provisioned** house crane/devenv/Nix environment if supplied, recording its store/toolchain identity, system, kernel, CPU and quota. Cold realization of that broad environment requires a different estimate and falls outside this request. A missing dependency, toolchain or quota on the assigned host ends this attempt; return the specific missing item.

| Single serial allocation | Estimate or enforced upper bound |
|---|---|
| Dependency sources | Measured 156,500 KiB for the 22 external package directories on this host, 29,104 KiB for the three local bare Git databases and 2,055,190 bytes for registry archives. Allow 768 MiB for a cold Cargo source/cache/index envelope. No model weights, corpus or external reader. |
| Target and temp | Allocate 1.5 GiB for a fresh target, 512 MiB temp/linker scratch, 128 MiB remainder. Existing unrelated host Apeiron debug rlibs reach 40,923,952 bytes, wirefold 5,906,824 bytes, and seed-format under 1.3 MiB. Two Apeiron versions, proc-macro libraries, objects and a linker output are included in the allowance. These target/temp budgets are estimates; no cold compile was run. |
| Disk and output | Hard **3 GiB** total allocation including any private copy of the cache. Preserve the house free-space floor. Build log ≤1 MiB, fixture log ≤64 KiB, five .seed files <200 KiB in total, one executable and SHA-256; retain ≤128 MiB. Reject oversize output. |
| Build | One CPU, one Cargo job, no incremental cache or debug symbols, scoped dev opt-level 1, 2 GiB memory max, zero swap, 64 tasks max, 20 min + 5 s kill grace. One package/example. No accelerator, paid service or broad workspace target. |
| Fixture | Same CPU, one process, 512 MiB memory max, zero swap, 32 tasks max, 60 s + 2 s kill grace. Five optimizer steps total plus synthetic assertions. No C4, dev/test worlds, transfer scorer or remote service. |
| Cancellation and cleanup | Home owns the allocation/limits and can stop its cgroup; Hubert relays cancellation. The executing owner stops and verifies the whole unit has exited, records exit/peak RSS/elapsed/bytes, preserves logs and requested receipts, then releases **only** the assigned slot. Shared Cargo caches, Nix store and other workers' targets have separate owners. First failure stops the ladder; no automatic retries. |

The two commands below describe exactly what Hubert can request. Running the fixture needs the build artifact and explicit fixture scope in the relayed decision. Home may apply equivalent or tighter limits with its own launcher. `ITEM80_SLOT` is the new quota-backed scratch directory outside the extracted source, `ITEM80_CPU` the assigned allowed CPU, and `CARGO_HOME` the Home-provisioned locked cache. From the extracted `item80/` directory in the admitted environment:

```sh
sha256sum --check docs/research/item80/SHA256SUMS
rustc -Vv
cargo -V
uname -a
systemd-run --user --scope --unit=item80-native-build \
  -p "AllowedCPUs=$ITEM80_CPU" -p CPUQuota=100% -p MemoryMax=2G \
  -p MemorySwapMax=0 -p TasksMax=64 -- bash docs/research/item80/admitted.sh build
systemd-run --user --scope --unit=item80-native-fixture \
  -p "AllowedCPUs=$ITEM80_CPU" -p CPUQuota=100% -p MemoryMax=512M \
  -p MemorySwapMax=0 -p TasksMax=32 -- bash docs/research/item80/admitted.sh fixture
```

Build dispatches `cargo build --frozen -j1 --manifest-path <source>/webtrainer-wasm/Cargo.toml -p webtrainer-wasm --features recurrent-depth --example bench`. Fixture dispatches `<slot>/target/debug/examples/bench depth fixture <slot>/fixture`. Success requires exit zero, the five lines below, five reloadable files, matching binary receipt and recorded resource use. Expected text only:

```text
fixture A         4296 parameters pass
fixture B         4160 parameters pass
fixture C         4296 parameters pass
fixture D         4496 parameters pass
fixture attention 4352 parameters pass
```

The executable uses tab separators. The hand-computable first logit is 0.5 tanh(0.25) in A and 0.75 tanh(0.25) in C. These are predictions for a synthetic weight layout, not measured results.

## Checks completed in the source phase

Verified source/package SHA-256 and all 18 manifest entries; compared the scorer/cases content hashes without enumerating the sealed generator; matched the split/checkpoint receipts against the pinned research Git objects. Parsed three Python files as ASTs and checked Black formatting, Bash syntax, TOML and rustfmt syntax/format on new Rust modules. `git diff --check` and the repository's `ci/check-dep-sourcing.sh` passed. Frozen, offline Cargo metadata on the extracted archive resolved the host example. Rust type checking, linking, numerical gradients, causal invariance, cache parity, native reload, runtime caps and every quality comparison remain unverified.

The repository-wide `ci/check-core-pins.sh` exited 1. It labelled nine pins divergent using local Git databases and could not reach two remotes. The set of 18 pin strings scanned is identical at the base and frozen revision. For the experiment's Apeiron pin, the upstream compare reports main ahead by 42, behind by zero, contradicting the script's local divergence label. The locked experiment still uses the required revision. This inherited source gate remains red. [Upstream ancestry comparison](https://github.com/webfold-ai/apeiron/compare/af6c7ef9e76844feff5aed1911eeb4df6fe25eaa...1bc4da1)

The draft uses an explicit GitHub Actions skip marker. The repository normally starts a Solana validator build even on an unrelated draft PR. Source-only admission takes precedence; a skipped workflow provides no runtime evidence. Keep the research disposition open until Home relays an execution decision.

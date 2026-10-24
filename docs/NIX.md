# Nix for the lean crates (webtrain-harness, cost-estimate, compute-catalog, quorum)

The repository root already has `flake.nix` (the upstream Psyche flake). It is left alone. The harness flake is a second one in
`nix/harness/`, built on the same `tas-nix` layer memoryfold uses (`Tasmanian-Cloud/hosting-runtime`, `lib.mkRustPipeline`, same pin `b42be0f`).

```sh
git add -N nix/harness                 # only git-tracked files are visible to a flake
nix build ./nix/harness#webtrain-harness
nix build ./nix/harness#checks.x86_64-linux.harness-tests   # cargo test over harness + cost-estimate + compute-catalog
nix build ./nix/harness#checks.x86_64-linux.harness-fmt     # cargo fmt --all --check
nix build ./nix/harness#checks.x86_64-linux.quorum-tests    # cargo test in quorum/
nix flake check ./nix/harness
nix develop ./nix/harness                                   # rust 1.99.0, curl, git, lean4 (see below)
nix/harness/gen-lock.sh [--check]                           # resync nix/harness/Cargo.lock and quorum.Cargo.lock
```

## How dependencies resolve (no network at build time)

* `hashtrinity` (git, rev `21ca871`) is a flake input (`flake = false`) and replaces the Cargo git source through a `[patch]` in the tree's
  `.cargo/config.toml`, as in memoryfold. `Cargo.toml` files stay as they are in the repository except the two `../` sibling paths (see below).
* `apeiron`: hashtrinity's manifest names `github.com/Ptyktos/apeiron`, which no longer exists (404). Its source is the `apeiron` branch of
  `Ptyktos/hashtrinity` (commit `255ca30`), pinned as a second flake input. The flake copies hashtrinity and rewrites its one `apeiron = ...`
  line to a path at that input (`hashtrinityPatched`). apeiron is therefore a path package and has no git entry in the lock.
* `tcofold` (compute-catalog, git `Ptyktos/ai-gateway` rev `9c4c5cc`) is a flake input too. Crane runs `cargo metadata` on the whole checkout, and
  ai-gateway's root is a large service with private git dependencies, so the flake hands Crane only the `tcofold/` directory (same rev, as memoryfold
  does for verdict).
* The three harness crates are assembled into one tree: harness at the root, `cost-estimate/` and `compute-catalog/` beside it, their own empty
  `[workspace]` tables removed and `path = "../cost-estimate"` rewritten to `path = "cost-estimate"`. `nix/harness/Cargo.lock` is the lock of that tree.
  `webtrainer-harness/target` and `docs` are left out of the tree.
* `quorum` has no dependencies; its lock is `nix/harness/quorum.Cargo.lock`.
* Only the `test` and `fmt` gates are exported as checks. clippy, doc, deny and audit are not wired (not asked for, not run).

## Results (2026-10-24, x86_64-linux, Nix 2.34.6, `nice`, `-j2`)

| Command | Result |
|---|---|
| `nix flake lock` (in `nix/harness`) | succeeded, produced `flake.lock` |
| `nix/harness/gen-lock.sh` | succeeded (cargo reached crates.io, hashtrinity and ai-gateway) |
| `nix build ./nix/harness#webtrain-harness` | succeeded; the binary runs and prints its usage line |
| `nix flake check ./nix/harness` | "all checks passed!": harness-tests (138 + 6 + 3 tests passed, 1 ignored in the lib), harness-fmt, quorum-tests (8 + 6 + 10 passed), devShell and package evaluation |

Not done: clippy/doc/deny/audit gates; `nix flake check` on another system; reproducibility check.

## Known limits

* The devShell's `lean4` is whatever the layer's nixpkgs ships: **4.29.1**, not 4.30.0-rc2. There is no nixpkgs route to the rc here; the repository's
  proofs were checked with the elan toolchain 4.30.0-rc2, not with this shell.
* The flake source is the whole repository (the flake lives in a subdirectory and needs the siblings), so every edit anywhere re-copies it to the store.
* Re-lock after a dependency change in any of the three crates: `nix/harness/gen-lock.sh`, then build. A lock that the build has not accepted must not be committed.

# One-pass multi-fold REAP + serving profile — Orca item 298

The `fold-profile` CLI (`serving/peregrine/src/bin/fold_profile.rs`) captures a per-corpus
**fold shard** from ONE teacher-forced prefill pass over a `qwen4exp` checkpoint, composes and
ablates corpora by exact integer `mix` / `unfold`, plans tiers, ridge heads and the pruned-expert
format from it, emits a weights-SHA-256 + quant-keyed `.wfprof` sidecar, and evaluates the plan on
whole held-out trajectories. The laws are in `serving/peregrine/README.md` ("One-Pass MoE Fold
Profiling") and at the top of `serving/peregrine/src/serve/model/fold_profile.rs` and
`fold_prune.rs`. This directory holds the build-box run, its guards, and its receipts.

## Status (2026-12-09, branch `hubert/one-pass-fold-profile-298`, head `09765fe2`)

| item | status | receipt |
|---|---|---|
| `cargo fmt -p peregrine -- --check` on the box | **PASS** (exit 0) | [`box_gates_09765fe.txt`](box_gates_09765fe.txt) |
| `cargo clippy -p peregrine --lib --bin fold-profile -- -D warnings` on the box | **PASS** (exit 0) | same |
| targeted unit tests `cargo test -p peregrine --lib -- fold_profile fold_prune observe_merge_weighted` | **21 passed, 0 failed** (incl. the two tiny-Qwen4 fixture tests, which need the box fixture) | same |
| the CLI end to end on the **tiny qwen4exp fixture** (a real 4 MB `qwen4exp` GGUF) | **RUN** — every subcommand completed | [`fold_profile_results_tiny_qwen4exp.txt`](fold_profile_results_tiny_qwen4exp.txt) |
| the same pipeline on **Qwen4-35B-A3B** (`box-run-qwen4.sh`) | **NOT RUN** — the box's `MemAvailable` was 13–16 GiB for the whole session under load 10–25, and the Q4 load alone measured **23.95 GiB peak RSS** (`bench/results/qwen4-35b-a3b/box-fourprompts-native.log`); `/` also dipped to 5483 MB free, below the lane's 6000 MB floor, for part of the session | exact command below |

**No number below is Qwen4-35B-A3B's.** Everything measured in this directory is the tiny
fixture's (4 trunk layers, 2 experts per layer, hidden 512, one QSA layer with `kpool = 4`), and is
labelled so in the raw log. Nothing was extrapolated from it.

### The exact command for the 35B run (for the coordinator, on the box)

```sh
BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-fold-298/repo \
  MODEL_DIR=/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m \
  ./bench/results/fold-profile/box-run-qwen4.sh
```

It refuses (exit 3) if `df -m /` is below 6000 MB and (exit 4) if `MemAvailable` is below 30 GiB;
it verifies both splits against the pinned receipt with `stat` + `sha256sum` (exit 67 on a
mismatch), refuses a `*Qwen3*` path (64), the Qwen3.6 digest `ac0e2c11…e31a61` (65) and any
non-`qwen4exp` arch (66); the CLI itself re-checks the arch from the GGUF's own
`general.architecture` before every load. The mirror is at
`/home/ctown-admin/factory/omnigenous-fold-298/repo` (branch `hubert/one-pass-fold-profile-298`),
the corpora are prepared at `/home/ctown-admin/factory/omnigenous-fold-298/data`
([`corpus_SOURCES.md`](corpus_SOURCES.md)), and the dedicated target dir
`/home/ctown-admin/factory/.target/omnigenous-fold-298` was deleted when this session ended (a
cold dependency build there took about 6 minutes under the box's load; the lane's own crate
then builds in seconds).

## What the tiny run measured (the fixture's shape, not the 35B's)

From [`fold_profile_results_tiny_qwen4exp.txt`](fold_profile_results_tiny_qwen4exp.txt):

- **Identity**: `arch=qwen4exp block_count=5 nextn_predict_layers=1 trunk_layers=4 expert_count=2`;
  the loaded config agrees (`layers=4`: the trunk is `block_count − nextn_predict_layers`).
- **Capture** (24 + 24 whole trajectories, 5343 + 3106 tokens): 245 and 238 tok/s on the tiny
  model; shards 40704 B and 40258 B. Exact REAP on the Q32.32 grid: `Σσ = 47184968` and `26441069`
  (Q32.32 integers), `Σŵ = 91792041050112` and `53360673685504`, over 42744 and 24848 routed
  observations.
- **`vmax` audit** (per layer, the MoE input `h2`, the router logits, the expert outputs):
  `vmax_h2` 1.55–1.97, `vmax_logit` 10.98–21.11, `vmax_y` 1.9e-7–5.9e-7 — this fixture's expert
  outputs are near zero, which is a property of the 4 MB fixture, not of the law.
- **Top-k gate renormalisation**: `norm_topk_prob=true`, `routed_scale=1`, `k=2`; 21372 + 12424
  routing events, **0 violations** of the `k`-ulp bound, worst deviation **0.5 ulp** at every
  layer — one f64 rounding, as the law predicts for `k = 2`.
- **QSA indexer** (`kpool=4`, `idx_top_k=4`, so one pool kept per step): churn Jaccard distance
  0.455 / 0.430, replaced fraction 0.832 / 0.749; block-64 skip 44.4% / 20.4%, block-256 skip
  3.5% / 0.0% over the longest contexts (412 / 213 cells); attended fraction 4.1% / 7.8% of the
  visible cells. The i8 block-summary byte accounting prints the exact per-block, summary and KV
  bytes for a mean-only, a min/max, and a scaled min/max layout at 64- and 256-cell blocks.
- **The group identity on real shards**: `(C1 + C2) − C2` is **ABELIAN-IDENTICAL** to `C1` on every
  additive fold (exit 2: the `vmax` maxima stay upper bounds, as the semilattice law states — C2's
  layer-3 absmax 1.892 exceeded C1's 1.551, so the unfolded shard keeps 1.892).
- **Sidecar**: `model_mix.wfprof` **476 B**, `model_c1.wfprof` **479 B** (4 layers × 2 experts ×
  `t1/reap_total/reap_mean/carrier/8 neighbours` + 3 ridge pairs of 2×2) — exact sizes, tiny
  because the fixture is.
- **The 25/50/75 pruning table** (law C with the 0-byte pruned row; `ε` by bisection): with 2
  experts per layer, 25% reaches 0 pruned (the target floors to 0), 50% and 75% reach 1; the REAP
  arm keeps 77.3% / 76.7% of the saliency at 50%, the usage-count arm — whose two counts tie at
  500000 ppm — jumps past the target and prunes the whole layer (law B's tie rule, stated). Held-out
  impact (exact integer sums over the held-out trace): the REAP arm at 50% touches 100% of events
  but drops 20.9% / 17.6% of the gate mass and 23.0% / 21.4% of the saliency; the count arm drops
  100%. With 256 experts the table has the resolution the law is meant for.
- **Held-out eval**: untiered prefill 272 tok/s (C1, 2031 tokens) and 273 tok/s (C2, 1279); the
  **measured** tiered pass (`--tiered --tier-cap 64`, every expert resident) 269 / 288 tok/s,
  resident hit rate 100%, cold bytes/token 0.00 — trivially, since 2 experts fit any cap. The
  simulated 5-arm replay prints every arm at 99.9–100% for the same reason.
- **verify-serve**: the fail-closed hash check **PASSED** (a flipped sidecar byte is refused by
  name); the tiered load with the valid sidecar is bit-identical to baseline (pinned by test);
  prefill 215 / 254 tok/s, decode 173 / 243 tok/s; `SERVEFOLD_REPLAN=1` re-planned 4 layers × 2
  experts in 0.005 ms and the greedy decode stayed **bit-identical**.

## What was built (the laws, in one place)

- `fold_profile.rs`: the nine folds and their group / semilattice structure; the exact REAP law
  (`q32_word` encodings, `isqrt`, one `i128` product, one `round_shift_32` — local copies of
  apeiron's crate-private kernels, tested; apeiron's `gate_weights` words fold unchanged);
  canonical `WFSHRD01` v2 serialization with a trailing SHA-256; `verify_equal` (strict) and
  `verify_abelian_equal` (the group identity; canonical bytes encode provenance and maxima, so it
  compares none); `vmax_dominates`.
- `fold_prune.rs`: law Cp (the five-row table with the pruned row at 0 bytes), law B (ε-bisection,
  20 steps on `[0, 10⁶]`), law P over the retained experts only, the comparison table for both
  arms, the held-out measurement as ratios of exact integer sums, and the law-T `tally_routes`
  bridge.
- The CLI: `capture` (with the audits), `mix`, `unfold`, `verify-equal` (exit 0 / 2 / 1), `plan`
  (sidecar + prune table + JSON), `eval` (held-out prune impact, measured untiered and tiered
  passes), `inspect`, `verify-serve`; every load guards the model identity first.
- Tests (`fold_profile_tests.rs`, `fold_prune.rs::tests`): the exact kernels, the fixed-point-router
  bridge, the group identity over every Abelian fold (commutativity, associativity, weighted
  unfold, `X + X − X == X` strictly), the semilattice property, the QSA and gate-audit arithmetic,
  the pruning laws, and the tiny-fixture tests. The fold sinks are process-global statics, so the
  tests serialise on one lock.

## Honesty notes

- One test the `fold_` filter drags in fails on this tree **and identically on `origin/main`
  `0cde7dd0`** (a worktree built in the same target dir): `countlm_serve::tests::
  modelfold_written_artifact_loads_and_scores_identically` — "bad magic (not a HTCLM01 .seed)". It
  is outside this lane (no change to `countlm_serve.rs` or the modelfold pin) and is recorded, not
  fixed.
- The workspace `Cargo.lock` does not resolve the `.cargo/config.toml` `[patch]` entries under
  `--locked` at main (the same fallback `bench/results/algebra-lane/box-run-qwen4.sh` documents);
  the gates ran `--offline` without `--locked`, and the local lock rewrite (`[[patch.unused]]`
  ordering only) is not committed.
- The REAP saliency's `isqrt` is floored and the gate words are rounded to the Q32.32 grid: the
  shard algebra is exact over those integers, and the two encodings are the only rounding on the
  path. A device VRAM pool never produces the expert outputs on the host, so `capture`/`eval`
  refuse to run with `SERVEFOLD_VRAM_POOL=1` rather than record zero norms.
- The second corpus: the prior lane had picked `AJ-Gonzalez/qwen4-max-reasoning-250x`
  (`license: other`); this lane replaced it with `biglam/gutenberg-poetry-corpus` (CC0-1.0, "originally
  published under the CC0 license"), pinned at `fcd42e24…` with its parquet's LFS sha256 verified.

# One-pass multi-fold REAP + serving profile — Orca item 298

The `fold-profile` CLI (`serving/peregrine/src/bin/fold_profile.rs`) captures a per-corpus
**fold shard** from ONE teacher-forced prefill pass over a `qwen4exp` checkpoint, composes and
ablates corpora by exact integer `mix` / `unfold`, plans tiers, ridge heads and the pruned-expert
format from it, emits a weights-SHA-256 + quant-keyed `.wfprof` sidecar, and evaluates the plan on
whole held-out trajectories. The laws are in `serving/peregrine/README.md` ("One-Pass MoE Fold
Profiling") and at the top of `serving/peregrine/src/serve/model/fold_profile.rs` and
`fold_prune.rs`. This directory holds the build-box runs, their guards, and their receipts.

## Status (2026-12-10, branch `hubert/item298-fixes-tiered-35b`, head `ab5f238`)

| item | status | receipt |
|---|---|---|
| `cargo fmt -p peregrine -- --check` on the build box | **PASS** (exit 0) | [`box_gates_ab5f238.txt`](box_gates_ab5f238.txt) |
| `cargo clippy -p peregrine --lib --bin fold-profile -- -D warnings` on the build box | **PASS** (exit 0) | same |
| targeted unit tests `cargo test -p peregrine --lib -- fold_profile fold_prune observe_merge_weighted` | **22 passed, 0 failed** | same |
| the tiers read-split regression test `cargo test -p peregrine --lib -- parallel_fetch_read_slices` | **1 passed, 0 failed** | same |
| the CLI end to end on the **tiny qwen4exp fixture** (a real 4 MB `qwen4exp` GGUF) | **RUN** — every subcommand completed; `TIERED_CAPTURE_VERIFY=IDENTICAL`, `TIERED_CAPTURE_FILE=BYTE_IDENTICAL` | [`fold_profile_results_tiny_qwen4exp.txt`](fold_profile_results_tiny_qwen4exp.txt) |
| the same pipeline on **Qwen4-35B-A3B** (`box-run-qwen4.sh`) | **RUN** — exit 0, 5 h 05 m 53 s of logged model steps (the sum of the receipt's `[step]` walls) plus non-model overhead; no receipt line records the run's start/end clock; `MEASURED_ARCH=qwen4exp` | [`fold_profile_results_qwen4.txt`](fold_profile_results_qwen4.txt) |

Both receipts are measured: the tiny one on the 4 MB `qwen4exp` fixture, the Qwen4 one on the
real `Qwen4-35B-A3B` (UD-Q4_K_M, two splits, `arch: qwen4exp`). Each section below says which.

## The exact commands (on the build box)

The 35B run:

```sh
BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-fold-298/repo \
  MODEL_DIR=/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m \
  CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/item298-35b-run \
  ./bench/results/fold-profile/box-run-qwen4.sh
```

The tiny fixture run: the same `BOXRUN_WORK` / `CARGO_TARGET_DIR`, then
`./bench/results/fold-profile/box-run-tiny.sh`.

The script's guards: it refuses (exit 3) if `df -m /` is below 6000 MB and
(exit 4) if `MemAvailable` is below `MIN_MEM_AVAIL_GB` (8, re-checked before every model step);
it verifies both splits against the pinned receipt with `stat` + `sha256sum` (exit 67 on a
mismatch), refuses a `*Qwen3*` path (64), the Qwen3.6 digest `ac0e2c11…e31a61` (65) and any
non-`qwen4exp` arch (66); the CLI itself re-checks the arch from the GGUF's own
`general.architecture` before every load. The mirror is at
`/home/ctown-admin/factory/omnigenous-fold-298/repo`, the corpora at
`/home/ctown-admin/factory/omnigenous-fold-298/data` ([`corpus_SOURCES.md`](corpus_SOURCES.md)).
Every model load in both scripts is **tiered** (`--tiered --tier-cap N`): the untiered load owns
all 256 × 40 experts in heap RAM (23.95 GiB peak RSS, measured in
`bench/results/qwen4-35b-a3b/box-fourprompts-native.log`) and is never attempted.

## What the Qwen4-35B-A3B run measured (the real model)

The model is `Qwen4-35B-A3B` UD-Q4_K_M: `arch=qwen4exp block_count=41 nextn_predict_layers=1
trunk_layers=40 expert_count=256`, `top_k=8 hidden=2048 moe_dff=512 norm_topk_prob=true
scoring=Softmax nkv=2 hd=256`, split 1 `sha256=d37d1909…b5f433`, split 2 `419b9385…8dc4b4`
(both verified against the pinned receipt before the run). One expert at Q4 is **1,966,080 B**
(6,291,456 f16 / 3,538,944 q8 / 1,179,648 q2 / 0 pruned).

### Tier cap and peak RSS

- **TIER_CAP = 16 experts per layer** = `cpu_budget=31,457,280 B/layer` (16 of 256 experts
  resident; the other 240 stay on file and are fetched through the per-layer LRU bounded by the
  same budget).
- Peak RSS per step, from `/usr/bin/time -v` (`Maximum resident set size`):

| step | peak RSS | wall |
|---|---|---|
| probe capture (300 tokens) | 6.20 GiB | 2:59.54 |
| capture C1 | **7.46 GiB** | 1:03:08 |
| capture C2 | 7.01 GiB | 1:27:44 |
| eval C1 (trace + measured passes) | **8.42 GiB** | 54:22 |
| eval C2 (trace + measured passes) | 8.02 GiB | 1:30:28 |
| verify-serve (tiered load + replan) | 7.52 GiB (whole-step `Maximum resident set size`) | 7:11 |

The untiered load of this model was never attempted. The `[step]` lines record 24–28 GiB
`MemAvailable` after every model step (the box carries other lanes; the receipt logs one
`loadavg` line, `2.61 3.98 4.18` at `fold_profile_results_qwen4.txt:17`, and the `[step]` lines
do not log load).

### Throughput (prefill, teacher-forced, tiered)

- probe: 300 tokens in 95.28 s = **3.15 tok/s**
- capture C1: 13,846 tokens in 3,707.31 s = **3.73 tok/s** (53.73 s/chunk)
- capture C2: 19,391 tokens in 5,186.76 s = **3.74 tok/s** (57.00 s/chunk)
- eval C1 measured pass: 5,362 tokens in 1,452.30 s = **3.69 tok/s** (trace pass 3.60)
- eval C2 measured pass: 8,972 tokens in 2,591.45 s = **3.46 tok/s** (trace pass 3.67)
- verify-serve: prefill **2.20 tok/s**, decode **1.75 tok/s** (16 tokens, single-token loop);
  with `SERVEFOLD_REPLAN=1`: prefill 2.34, decode 2.41, `bit_identical=true`.

This is a CPU run (8-core Ryzen 7 5700X, 72.7 GB RAM): ~3.7 tok/s prefill on the 35B at
`TIER_CAP=16`, wall-clock dominated by the expert matvecs, not by the fetches.

### The tier bill (the .wfprof plan's resident hit rate and cold bytes)

| pass | routed uses | resident hit | fetch_events | cold bytes/token (priced) | disk-miss bytes/token |
|---|---|---|---|---|---|
| capture C1 | 4,430,720 | 6.4525% | 368,413 | 52,313,262.39 | 48,208,576.95 |
| capture C2 | 6,205,120 | 5.7222% | 330,803 | 33,540,568.42 | 30,123,071.00 |
| eval C1 (held out) | 1,715,840 | **35.2905%** | 140,360 | 51,465,682.36 | 47,337,721.03 |
| eval C2 (held out) | 2,871,040 | **49.5078%** | 143,476 | 31,440,625.73 | 28,111,963.76 |

The hit rate is per USE (the pass's own (layer, expert) counts against the tier plan), and
`cold bytes/token = fetch_events × plan_bytes / tokens` prices a whole expert per fetch event:
an upper bound. The disk-miss column is the tighter one.

### The sidecar (`.wfprof`, keyed by weights SHA-256 + quant)

- `model_mix.wfprof` = **11,009,380 B** (10.499 MiB)
- `model_c1.wfprof` = **10,997,815 B** (10.488 MiB)
- both carry `weights_sha256=d37d1909…b5f433 quant=UD-Q4_K_M mode=saliency lambda=10`
  (40 layers × 256 experts + the ridge pairs).

### The group identity on the real shards (exact `merge` / `unfold` output)

```
[mix] corpus_id=mix_c1c2 trajs=48 tokens=33237 bytes=373263179 sha256=080761941120d89e70046e07989cc6718fc6c9b26a301650b1c64a96671e9a98
[unfold] from=…/mix_c1c2.wfshard (sha256=08076194…) minus …/c2_cal.wfshard corpus_id=c1_onpolicy trajs=24 tokens=13846 bytes=243167697 sha256=241da63582d081a2e1c7aa734aa2e013d1c6aa0d892c7037354f690c66373321
UNFOLD_VERIFY=ABELIAN_IDENTICAL_MAXIMA_UPPER_BOUND
```

`verify-equal` exits 2 there: every additive fold is equal, and the `vmax` maxima stay upper
bounds after unfold (the differing maxima are printed and named per layer, e.g.
`layer 34 vmax_y: 55911706624 (unfolded) vs 50355376128 (C1) … as f64 1.301796e1 vs 1.172427e1`).
Subtracting a corpus that is not in the mix is refused (`unfold failed: negative layer_sum_x2 at
layer 0 col 1` → `UNFOLD_WRONG=REFUSED`), and `X + X − X == X` is strictly `IDENTICAL` with the
same canonical sha256 as `X` (`a4f6d6da…`).

### The 25/50/75 pruning table, REAP saliency vs usage count (the mixed profile, totals)

40 layers × 256 experts = 10,240 experts; `eps` is the bisected budget in ppm.

| % | arm | eps_ppm | pruned | kept_sal% | kept_cnt% | overlap | pruned_B | resident_B |
|---|---|---|---|---|---|---|---|---|
| 25 | reap_saliency | 1237 | 2565 | 99.2511 | 98.3076 | 0.836 | 5,093,326,848 | 15,240,658,944 |
| 50 | reap_saliency | 2958 | 5120 | 94.9006 | 90.7159 | 0.866 | 10,166,992,896 | 10,166,992,896 |
| 75 | reap_saliency | 5361 | 7680 | 81.0085 | 72.0042 | 0.916 | 15,250,489,344 | 5,083,496,448 |
| 25 | usage_count | 1485 | 2562 | 99.1081 | 98.5032 | 0.836 | 5,089,001,472 | 15,244,984,320 |
| 50 | usage_count | 2726 | 5122 | 93.9247 | 91.5269 | 0.866 | 10,170,138,624 | 10,163,847,168 |
| 75 | usage_count | 5291 | 7680 | 77.9612 | 73.6588 | 0.916 | 15,250,489,344 | 5,083,496,448 |

The `C1` profile's own table (`model_c1.wfprof`) is in the receipt: at 75% both arms prune the
same 7680 experts (overlap 0.912) while REAP keeps 81.5593% of the saliency against the count
arm's 78.8284% (`fold_profile_results_qwen4.txt:1246`/`:1249`).

**Held-out impact** on the whole trajectories is the `saliency_dropped%` column of the two
`HELD-OUT PRUNING IMPACT` tables (exact integer sums), not the calibration table. At 50%, C1
drops 6.0803% of the saliency with REAP vs 7.0061% with usage count (`:1271`/`:1274`), and C2
drops 0.5935% vs 0.5925% (`:1474`/`:1477`); at 75%, C1 drops 20.6812% vs 23.4012%
(`:1272`/`:1275`) and C2 5.1554% vs 5.4836% (`:1475`/`:1478`).

**The calibration's own view** (`kept_sal%` / `kept_cnt%`, ratios of exact integer sums) is a
separate table, labelled here per corpus and arm. C1 `TOTAL 50`: `reap_saliency` 95.1664 /
91.0281 and `usage_count` 94.3021 / 91.8038 (`:1245`/`:1248`); C1 `TOTAL 75`: `reap_saliency`
81.5593 / 71.7875 and `usage_count` 78.8284 / 73.5684 (`:1246`/`:1249`). C2 `TOTAL 50`:
`reap_saliency` 99.5329 / 98.8923 and `usage_count` 99.4634 / 98.9813 (`:1483`/`:1486`);
C2 `TOTAL 75`: `reap_saliency` 95.2989 / 91.6630 and `usage_count` 94.8043 / 92.1561
(`:1484`/`:1487`).

### verify-serve (fail-closed hash, tiered load, replan bit-identity)

The fail-closed hash check **PASSED**: a flipped sidecar byte is refused by name
(`wfprof weights_sha256 mismatch … sidecar expects 2c7d1909…, file is d37d1909…`). The valid
sidecar loads tiered at the same cap (`tier1_budget=31,457,280 B/layer`, 79.41 s,
**in-process load-time peak** 4.52 GiB, `fold_profile_results_qwen4.txt:1668`/`:1737` —
distinct from the **whole-step `Maximum resident set size`** of 7.52 GiB at `:1739`);
`SERVEFOLD_REPLAN=1` re-planned 40 layers × 256 experts and the greedy 16-token decode stayed
**bit-identical**.

## What the tiny run measured (the fixture's shape, not the 35B's)

From [`fold_profile_results_tiny_qwen4exp.txt`](fold_profile_results_tiny_qwen4exp.txt), on the
4 MB fixture (4 trunk layers, 2 experts per layer, hidden 512, one QSA layer with `kpool = 4`):

- **Identity**: `arch=qwen4exp block_count=5 nextn_predict_layers=1 trunk_layers=4 expert_count=2`;
  the loaded config agrees (`layers=4`: the trunk is `block_count − nextn_predict_layers`).
- **Capture** (24 + 24 whole trajectories, 5343 + 3106 tokens): 535.60 and 554.38 tok/s;
  shards 40704 B and 40258 B. Exact REAP on the Q32.32 grid: `Σσ = 47184968` and `26441069`
  (Q32.32 integers), `Σŵ = 91792041050112` and `53360673685504`, over 42744 and 24848 routed
  observations.
- **`vmax` audit** (per layer, the MoE input `h2`, the router logits, the expert outputs):
  `vmax_h2` 1.51–1.97, `vmax_logit` 10.98–21.11, `vmax_y` 1.9e-7–5.9e-7.
- **Top-k gate renormalisation**: `norm_topk_prob=true`, `routed_scale=1`, `k=2`; 21372 + 12424
  routing events, **0 violations** of the `k`-ulp bound, worst deviation **0.5 ulp** at every
  layer.
- **QSA indexer** (`kpool=4`, `idx_top_k=4`): churn Jaccard distance 0.455 / 0.430, replaced
  fraction 0.832 / 0.749; block-64 skip 44.4% / 20.4%, block-256 skip 3.5% / 0.0% over the
  longest contexts (412 / 213 cells); attended fraction 4.1% / 7.8% of the visible cells.
- **The group identity on real shards**: `(C1 + C2) − C2` is **ABELIAN-IDENTICAL** to `C1`
  (exit 2, the named maxima an upper bound: layer 0 `vmax_y` 5.858019e-7 vs 4.821923e-7, layer 2
  2.433080e-7 vs 2.316665e-7, layer 3 2.372544e-7 vs 2.055895e-7; `vmax_h2` and `vmax_logit`
  kept C1's at every layer).
- **Tiered capture == untiered capture**: `--tiered --tier-cap 1` (one expert of two per layer on
  file) is `IDENTICAL` across all 9 folds and **byte-identical** (`sha256=48c7fb51…`), with its
  tier bill (`resident_hit=50.0000%`, 96 fetch events, 4 disk misses).
- **Sidecar**: `model_mix.wfprof` **476 B**, `model_c1.wfprof` **479 B**.
- **The 25/50/75 pruning table**: with 2 experts per layer, 25% reaches 0 pruned, 50% and 75%
  reach 1; the count arm's two counts tie at 500000 ppm and prune the whole layer (law B's tie
  rule, stated).
- **Held-out eval**: trace pass 560.79 tok/s (C1, 2031 tokens) and 555.25 (C2, 1279); the
  **measured** tiered pass (`--tiered --tier-cap 64`, every expert resident) 560.78 / 560.22,
  resident hit rate 100%, cold bytes/token 0.00.
- **verify-serve**: the fail-closed hash check **PASSED**; prefill 482.61 / 475.06 tok/s, decode
  473.19 / 466.09 tok/s; `SERVEFOLD_REPLAN=1` re-planned 4 layers × 2 experts in 0.004 ms and the
  greedy decode stayed **bit-identical**.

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
- The CLI: `capture` (with the audits, `--tiered --tier-cap N`), `mix`, `unfold`, `verify-equal`
  (exit 0 / 2 / 1), `plan` (sidecar + prune table + JSON), `eval` (held-out prune impact, both
  passes tiered), `inspect`, `verify-serve`; every load guards the model identity first.
- `tiers.rs`: the parallel expert fetch (`fetch_experts_parallel`) preads a layer's misses on a
  bounded pool and packs/commits them in the routed order; `read_slice` is the ordered partition
  of the misses over the pool (both ends clamped — the unclamped start panicked on the first 35B
  capture at 34 misses over 8 threads).
- Tests (`fold_profile_tests.rs`, `fold_prune.rs::tests`, `tiers_tests.rs`): the exact kernels,
  the fixed-point-router bridge, the group identity over every Abelian fold, the semilattice
  property, the QSA and gate-audit arithmetic, the pruning laws, the tiny-fixture tests, and the
  fetch read-split partition. The fold sinks are process-global statics, so the tests serialise
  on one lock.

## Honesty notes

- **Tier cap.** The 35B numbers are at `TIER_CAP=16` of 256 experts per layer: the hit rate and
  the cold-bytes figures are a function of that cap and of the routing, not of the model's
  quality. A larger cap trades RAM (2 × 2.17 MB per layer per extra expert beside the LRU) for a
  higher hit rate; the peak RSS table is the measured cost at 16.
- **Cold bytes are priced.** Each fetch event prices a whole expert (1,966,080 B) even when only
  part of it is used, so `cold bytes/token` is an upper bound; `disk_misses × plan_bytes` is the
  tighter one. The hit rate is per USE, not per fetch event.
- **Throughput.** The box runs other lanes: the receipt logs a single `loadavg` of
  `2.61 3.98 4.18` (`fold_profile_results_qwen4.txt:17`) and the `[step]` lines do not log load,
  so the tok/s figures carry that unmeasured variance (the per-trajectory lines in the receipt span
  2.76–4.17 tok/s). `verify-serve`'s prefill/decode are a 16-token single-token loop and are
  noisier than the capture throughput.
- **The pre-existing stray test.** The broad `fold_` filter also drags in
  `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, which fails
  identically on `origin/main` ("bad magic (not a HTCLM01 .seed)"). It is outside this lane, so
  the receipt's filter is the exact `fold_profile fold_prune observe_merge_weighted`; the stray
  test is recorded here, not fixed.
- **The workspace lock.** `Cargo.lock` does not resolve the `.cargo/config.toml` `[patch]` entries
  under `--locked` at main (the same fallback `bench/results/algebra-lane/box-run-qwen4.sh`
  documents); the box gates ran without `--locked`, and the local lock rewrite
  (`[[patch.unused]]` ordering only) is not committed.
- **Rounding on the path.** The REAP saliency's `isqrt` is floored and the gate words are
  rounded to the Q32.32 grid: the shard algebra is exact over those integers, and the two
  encodings are the only rounding on the path. A device VRAM pool never produces the expert
  outputs on the host, so `capture`/`eval` refuse to run with `SERVEFOLD_VRAM_POOL=1` rather than
  record zero norms.
- **The second corpus.** `biglam/gutenberg-poetry-corpus` (CC0-1.0), pinned at `fcd42e24…` with
  its parquet's LFS sha256 verified; C1 is `akhilaaa3/qwen4-35b-looped-vs-stock-eval` (MIT),
  whole-trajectory split by question.
- **Model identity.** Only `Qwen4-35B-A3B` was run: the `qwen4exp` arch and the pinned split
  digests (`d37d1909…`, `419b9385…`) are checked in the script and re-checked by the CLI before
  every load. `Qwen3.6-35B-A3B` is never a substitute.

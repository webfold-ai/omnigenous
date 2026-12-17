# QSA summary-field harness and Qwen4-35B-A3B results

A training-free, offline measuring instrument for the Qwen4 sparse-attention (QSA) layers. It
captures each QSA layer's attention inputs per position and scores three bounded readouts against
the exact softmax. Nothing is trained, merged or served, and the hook costs one relaxed atomic
load per attention layer when the harness is off.

## Arms

All arms share the readout path (same query, output gate and `o_proj`).

| arm | readout |
|---|---|
| `full` | softmax over every captured key. The ground truth. |
| `field` | the exact last `window` tokens plus `budget` mass-weighted centroid wells built pre-RoPE, each attended with the additive bias `log M` and rotated to one fixed frame position (`p - window`, clamped). Spill adds exact pairs for gate-flagged tokens the native indexer selected, behind the window. |
| `linear` | the exact window plus `S_t q_t` with `S_t = sum_i gamma^(t-i) v_i k_i^T`, injected as one extra softmax term with logit `log sum gamma^(t-i)` and value `S_t q_t / mass`. |

Spill gates on `field`: `none`, `residual` (rank-`residual_rank` truncation of the key
second-moment matrix, flagged by orthogonal residual), `surprisal` (the model's own next-token
log-probability) and `random` at the same rate.

## Checkpoint and frozen inputs

- **Qwen4-35B-A3B UD-Q4_K_M** (unsloth GGUF, two shards, revision `3260a77d`):
  shard 1 `23,664,328,800 B` sha256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`;
  shard 2 `11,520,258,240 B` sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
- Corpus: a held-out 1 MiB slice (offset 200,000,000) of a public corpus, sha256
  `dd773c919a6f026d3fa7e462f0016ff2f46f45fe9deb54131c89971bbb768426`.
- Seed `5945630047515602945`, depths `[0.15, 0.35, 0.55, 0.75, 0.9]`, 3 needles per class plus one
  aggregation probe, window `2048`, well budgets `[64, 256]`, gammas `[1.0, 0.999]`, residual rank
  `64`, gate span `4096`, spill rate `0.01`, measured every 1024 positions, lengths
  `[8192, 16384, 32768]`.
- Token-stream hashes of the first run: 8K `782347376349191723`, 16K `10742321476249276571`, 32K
  `2792550774579273614`. Manifest digests of the first run: 8K `985514948261620671`, 16K
  `3599999443046248625`, 32K `13110742178820250604`. A digest covers every manifest field that
  changes a number (plus the checkpoint sizes and hashes) and never the model or corpus path or
  the label, folded with the document's token hash, so it identifies a definition and its
  document together: `manifest.example.json` with `lengths: [L]` and the recorded token hash of
  `L` reproduces the three values above (a unit test pins this). The re-run's documents differ, so
  its token hashes and digests differ; its manifest fields are the same three.
- Needles (the planter of the re-run): at each depth the statements follow one another from the
  depth's anchor, each followed by 8 untouched corpus tokens — per needle the class `K` statement
  (a fresh key phrase and a fresh 4-digit code), then the class `S` first statement, then the
  class `S` second statement with the same key phrase and a different code. Every key phrase and
  every code is unique within a document, so each question has exactly one statement that answers
  it; the aggregation word is planted 3 to 7 times clear of every statement and its answer is its
  count in the decoded document. Every span is read back from the planted document before a run
  starts and `summary.json` lists each span; a statement that does not read back refuses the run.

## Per-length results

Two runs of the same frozen definition on the same hash-verified checkpoint. The first (PR 83)
had the planter defect described below, so its recall column was void while its divergence table
stands; the re-run (Orca item 617) fixes the planter, plants every class for real, and is the
recall record. Both read the weights from the build box's disk; peak RSS is the process
high-water mark and wall time the whole harness run. The first run used a dev-profile binary
(opt-level 1), the re-run a release binary.

| length | run | peak RSS | wall | K recall | S recall (key-spanned) | S stale | aggregation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8K | first (PR 83) | 30,255 MiB (29.5 GiB) | 8,357 s (2 h 19 m) | void | void | — | void |
| 8K | re-run (item 617) | 30,294 MiB (29.6 GiB) | 6,520 s (1 h 49 m) | 13/15 | 3/15 | 12/15 | 0/1 |
| 16K | first (PR 83) | 35,927 MiB (35.1 GiB) | 22,163 s (6 h 09 m) | void | void | — | void |
| 16K | re-run (item 617) | 36,767 MiB (35.9 GiB) | 11,578 s (3 h 13 m) | 8/15 | 1/15 | 8/15 | 0/1 |
| 32K | first (PR 83) | 48,741 MiB (47.6 GiB) | 44,797 s (12 h 27 m) | void | void | — | void |
| 32K | re-run (item 617) | 49,233 MiB (48.1 GiB) | 23,092 s (6 h 25 m) | 3/15 | 0/15 | 7/15 | 0/1 |

The recall rule is the pre-registered one: greedy generation after the document (24 tokens per
question) and an exact substring match on the answer; **S stale** counts class-S continuations
that carry the earlier statement's code instead of the later one (the key phrase was found, the
later value was not). The classes are never averaged.

**The first run's recall column is void by planter construction.** Its needle planter wrote the
class-K statement at position `at`, the class-S first statement at `at-4` and the class-S second
statement at `at`, all with an overwriting insert: the S statement destroyed the K statement and
the S first value, so no class-K or key-spanned statement survived in the document. K 0/15 was
true by construction; the divergence rows measured the same corpus slice and are unaffected.

**The re-run's recall column is real.** Every statement is planted at its own span and read back
from the planted document before the run starts; `qwen4-35b-a3b/item617/summary-{L}.json` lists
each span, each question and each generated continuation beside the raw rows
(`qwen4-35b-a3b/item617/rows-{L}.csv`; the checkpoint path in those files is a placeholder).

Re-run token hashes and digests (a digest folds the manifest fields with the document's token hash): 8K `7426591214695747766` / `6946442919851205922`, 16K `5200953789243340992` / `17063259338028701930`, 32K `3738291279507078918` / `11588466296587582308`.

## Per-layer divergence (mean over 10 QSA layers of `1 - cos(arm, full)`, max in parentheses)

First run (PR 83) — stands:

| arm | 8K | 16K | 32K |
|---|---:|---:|---:|
| full | 0.0000 (-0.0000) | 0.0000 (-0.0000) | 0.0000 (-0.0000) |
| field 64, no spill | 0.0468 (0.3615) | 0.0382 (0.2531) | 0.0321 (0.1707) |
| field 256, no spill | 0.0721 (0.6144) | 0.0785 (0.6558) | 0.0783 (0.6322) |
| field 64, residual gate | 0.0468 (0.3615) | 0.0382 (0.2531) | 0.0321 (0.1707) |
| field 64, surprisal gate | 0.0236 (0.1415) | 0.0268 (0.1436) | 0.0263 (0.1158) |
| field 64, random gate | 0.0466 (0.3615) | 0.0381 (0.2530) | 0.0319 (0.1707) |
| linear, gamma 1.0 | 0.0138 (0.0250) | 0.0211 (0.0432) | 0.0229 (0.0648) |
| linear, gamma 0.999 | 0.0114 (0.0221) | 0.0136 (0.0221) | 0.0152 (0.0303) |

Re-run (Orca item 617; the same definition over a differently planted document) — the stability check:

| arm | 8K | 16K | 32K |
|---|---:|---:|---:|
| full | 0.0000 (-0.0000) | 0.0000 (-0.0000) | 0.0000 (-0.0000) |
| field 64, no spill | 0.0377 (0.3055) | 0.0407 (0.2755) | 0.0315 (0.1565) |
| field 256, no spill | 0.0630 (0.5582) | 0.0774 (0.6416) | 0.0749 (0.5912) |
| field 64, residual gate | 0.0377 (0.3055) | 0.0407 (0.2755) | 0.0315 (0.1565) |
| field 64, surprisal gate | 0.0190 (0.1394) | 0.0293 (0.1661) | 0.0258 (0.1016) |
| field 64, random gate | 0.0376 (0.3055) | 0.0406 (0.2753) | 0.0313 (0.1565) |
| linear, gamma 1.0 | 0.0088 (0.0254) | 0.0189 (0.0405) | 0.0235 (0.0641) |
| linear, gamma 0.999 | 0.0076 (0.0168) | 0.0134 (0.0277) | 0.0160 (0.0327) |

The arm ordering is unchanged at every length (field 256 > field 64 > linear; among the field
arms only the surprisal gate lowers divergence; residual and random equal no spill); the means
differ because the planted document differs, not because of the build profile — the smoke rows are
byte-identical across the dev and release profiles.

`full` is identical to itself by construction; the `full_vs_model` column in the raw rows is the
sparse-vs-dense gap, because the model attends only its indexer's selection while `full` attends
every key. On the dense path of the same model the full arm reproduces the model readout exactly,
which is the capture-precision check recorded in the smoke run below.

## Verdicts

The pre-registered rules, applied to the re-run's counts (the harness writes each verdict into
`summary-{L}.json`): (a) is the strict sign test of the class-S recall rate against the class-K
rate, per length; (c) is `linear` exceeding `field` 64 on every QSA layer at every length.

- **(a) class S recall under `field` without spill is materially below class K — 8K: confirmed.** K 13/15, S 3/15; 12 of the 15 class-S continuations gave the earlier value. This is the model's own recall on its native QSA path — the end-to-end column runs the model, not the field arm — i.e. the recall a bounded readout would have to preserve.
- **(a) class S recall under `field` without spill is materially below class K — 16K: confirmed.** K 8/15, S 1/15; 8 of the 15 class-S continuations gave the earlier value. This is the model's own recall on its native QSA path — the end-to-end column runs the model, not the field arm — i.e. the recall a bounded readout would have to preserve.
- **(a) class S recall under `field` without spill is materially below class K — 32K: confirmed.** K 3/15, S 0/15; 7 of the 15 class-S continuations gave the earlier value. This is the model's own recall on its native QSA path — the end-to-end column runs the model, not the field arm — i.e. the recall a bounded readout would have to preserve.
- **(a) across lengths:** the marks above; "materially" is the pre-registered strict sign test
  and the counts are given so a reader can apply a stricter margin.
- **(b) the residual gate recovers K better than S and the surprisal gate narrows the gap.**
  **Undecided.** Per-gate class recall is not generated by this harness: the end-to-end column runs
  the model's native path, and a spill gate is not a generation mode — at each measured position
  it only selects which pre-window tokens' exact pairs the field readout sees (per layer and KV
  head, the `spill_rate` 0.01 share of the 4096-token gate span, up to 41 tokens, retrieved through
  the native indexer's selection). What the gates do, measured (spill store per position and layer,
  then field-64 divergence; none / residual / surprisal / random): 
  - 8K: 0 / 50,790 / 235,929 / 112,230 B and 0.0377 / 0.0377 / 0.0190 / 0.0376
  - 16K: 0 / 54,886 / 256,409 / 115,507 B and 0.0407 / 0.0407 / 0.0293 / 0.0406
  - 32K: 0 / 55,705 / 247,398 / 108,953 B and 0.0315 / 0.0315 / 0.0258 / 0.0313
  The residual and random gates change nothing; the surprisal gate lowers divergence the most, and
  its signal exists only at chunk-final positions (1 in 64 under the chunked prefill), so it is the
  least-likely chunk-final positions it selects. Recall under a gate would need the field readout
  to drive generation, which this harness does not do.
- **(c) `linear` diverges more than `field` at every layer.** **Refuted** (first run: at 32K the
  mean is 0.0152 (gamma 0.999) and 0.0229 (gamma 1.0) against 0.0321 for `field` 64, with gamma
  0.999 linear exceeding field on only 1 of 10 layers at 16K and 32K and 2 of 10 at 8K). Re-run,
  per length: 
  - with gamma 1.0 linear exceeds field on 4 of 10 layers at 8K; with gamma 0.999 linear exceeds field on 2 of 10 layers at 8K; the harness writes (c) as refuted.
  - with gamma 1.0 linear exceeds field on 6 of 10 layers at 16K; with gamma 0.999 linear exceeds field on 1 of 10 layers at 16K; the harness writes (c) as refuted.
  - with gamma 1.0 linear exceeds field on 5 of 10 layers at 32K; with gamma 0.999 linear exceeds field on 1 of 10 layers at 32K; the harness writes (c) as refuted.

## Other observations

- `field` 256 is consistently worse than `field` 64 (0.0783 vs 0.0321 at 32K). With equal-mass
  wells the extra centroids do not help this rotation scheme.
- Layer 11 is the `field` outlier (0.1707 at 32K); most layers are below 0.031.
- The residual-gate spill is essentially inert on this fingerprint: its mean divergence equals
  no spill to four decimals at every length.

## Ground-truth validation (tiny Qwen4 QSA fixture)

On the repository's tiny Qwen4 fixture (one QSA layer), the dense path gives
`full_vs_model = 0` exactly at 96 tokens, 20 MB peak RSS and 0.2 s wall. On the QSA path the
sparse-vs-dense gap is `1.825e-2`. Raw rows: `smoke-dense-rows.csv`, `smoke-qsa-rows.csv`,
`smoke-summary.json`.

## Reproducing

```sh
cargo run --release -p peregrine --features bench --example qsa_field -- <manifest.json> <out-dir>
```

The harness is behind the `bench` feature; the default serving build carries none of it. The
binary verifies every checkpoint shard's size and sha256 against the manifest before any work and
refuses on a mismatch.

`manifest.example.json` is the frozen definition. The tiny-fixture smoke run (one QSA layer, 96
tokens) is `smoke-manifest.json` (QSA path) or `smoke-dense-manifest.json` (dense path), both
committed as run: seed `123`, `lengths: [96]`, `window: 8`, `well_budgets: [2, 4]`,
`measure_stride: 8`, `spill_rate: 0.1`, `residual_rank: 4`, `depths: [0.5]`,
`needles_per_class: 1`, `max_tokens: 96`, `end_to_end: false` and no `gate_span` (the default
`4096` applies); point `model` at the repository's tiny Qwen4 fixture
(`$PEREGRINE_GGUF_FIXTURES/tiny-qwen4-00001-of-00002.gguf`). Both reproduce the committed
`smoke-qsa-rows.csv` and `smoke-dense-rows.csv` byte for byte. The run writes `manifest.json`,
`rows.csv`, `rows.json`, `summary.json` and `results.md`. The per-length raw rows of the first
35B run are `qwen4-35b-a3b/rows-{8192,16384,32768}.csv` with `qwen4-35b-a3b/summary.json`; the
planter-fixed re-run's are under `qwen4-35b-a3b/item617/`.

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

The weights were read from the local GGUF on the build box's disk. Peak RSS is the process high
water mark; wall time is the whole harness run.

| length | peak RSS | wall | K recall (void) | S recall (void) | aggregation (void) |
|---:|---:|---:|---:|---:|---:|
| 8K | 30,255 MiB (29.6 GiB) | 8,357 s (2 h 19 m) | 0/15 | 2/15 | 0/1 |
| 16K | 35,927 MiB (35.1 GiB) | 22,163 s (6 h 09 m) | 0/15 | 4/15 | 0/1 |
| 32K | 48,741 MiB (47.6 GiB) | 44,797 s (12 h 27 m) | 0/15 | 3/15 | 0/1 |

**The recall column is VOID by planter construction.** The needle planter writes the class-K
statement at position `at`, the class-S first statement at `at-4` and the class-S second statement
at `at`, all with an overwriting insert: the S statement destroys the K statement and the S first
value, so no class-K or key-spanned statement survives in the document. The raw continuations are
canned document n-grams led by the S-planted codes, and K 0/15 is true by construction. The
divergence table below is unaffected and stands; the recall column waits for the planter fix and a
re-run at the three lengths. Class `K` is key-novel and class `S` is key-spanned value-unique;
the classes are never averaged.

## Per-layer divergence (mean over 10 QSA layers of `1 - cos(arm, full)`, max in parentheses)

| arm | 8K | 16K | 32K |
|---|---|---|---|
| full | 0.0000 | 0.0000 | 0.0000 |
| field 64, no spill | 0.0468 (0.3615) | 0.0382 (0.2531) | 0.0321 (0.1707) |
| field 256, no spill | 0.0721 (0.6144) | 0.0785 (0.6558) | 0.0783 (0.6322) |
| field 64, residual gate | 0.0468 (0.3615) | 0.0382 (0.2531) | 0.0321 (0.1707) |
| field 64, surprisal gate | 0.0236 (0.1415) | 0.0268 (0.1436) | 0.0263 (0.1158) |
| field 64, random gate | 0.0466 (0.3615) | 0.0381 (0.2530) | 0.0319 (0.1707) |
| linear, gamma 1.0 | 0.0138 (0.0250) | 0.0211 (0.0432) | 0.0229 (0.0648) |
| linear, gamma 0.999 | 0.0114 (0.0221) | 0.0136 (0.0221) | 0.0152 (0.0303) |

`full` is identical to itself by construction; the `full_vs_model` column in the raw rows is the
sparse-vs-dense gap, because the model attends only its indexer's selection while `full` attends
every key. On the dense path of the same model the full arm reproduces the model readout exactly,
which is the capture-precision check recorded in the smoke run below.

## Verdicts

- **(a) class S recall under `field` without spill is materially below class K.** **Undecided.**
  The recall column is void by planter construction (see above), so the K/S counts cannot decide
  the prediction either way; the per-layer divergence rows stand.
- **(b) the residual gate recovers K better than S and the surprisal gate narrows the gap.**
  **Undecided.** Recall under the gate-driven field arm is not measured by this harness (the
  end-to-end column runs the model's native path). The divergence evidence that does exist: the
  residual gate is indistinguishable from no spill, the random gate is too, and the surprisal gate
  lowers divergence the most (32K: 0.0263 vs 0.0321 no spill).
- **(c) `linear` diverges more than `field` at every layer.** **Refuted.** At 32K the mean is
  0.0152 (gamma 0.999) and 0.0229 (gamma 1.0) against 0.0321 for `field` 64, and with gamma 0.999
  linear exceeds field on only 1 of 10 layers at 16K and 32K (2 of 10 at 8K; with gamma 1.0 it is
  9, 6 and 4 of 10).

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

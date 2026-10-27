# What has to be shown for "fold training scales"

State of the evidence, read from `Ptyktos/research` drafts and the `fold` and `memoryfold` clones on 2026-10-24. Nothing was
re-run. The short version: **no result in these repos covers more than 90 MB of data, a neural baseline above about 25M
parameters, or any dollar figure on paid hardware.** Scaling is a design claim today, not a measurement.

## What exists

* One data-size curve for CountLM (order 5, BabyLM, 56 KB to 5.7 MB): 2.830, 2.487, 2.374, 2.264, 2.180, 2.101 bits per
  byte, with `countlm/bench/babylm_results.json` behind it. It is monotone and still falling by about 0.08 bpb per
  doubling at the top. It has no baseline attached.
* Wins against 1.7M to 2.2M parameter, two-layer, 1500-step transformers on 0.5 to 6 MB splits. Training time was not matched
  and there is no matched-quality comparison. The 2.469 bpb baseline figure appears for two different models on two splits.
* Enwik8 at 90 MB: 1.837 bpb against a cited 1.19, and no script produces it.
* Pretraining on out-of-domain text made TinyStories worse (1.379 to 1.441), a negative sign for "fold a big corpus".
* Closed-form merge and unfold of integer counts and Gram matrices: the cited Lean theorems (`Train.streaming_law`,
  `ridgeHead_unique`) are not in any local repo, so they cannot be checked here. The local proofs (`fold/hashtrinity/proof`)
  are about table structure. None of them bounds bpb as a function of data, size or compute.
* Corrections the drafts still need: the CastFold headline ("12.7x lower MSE than Kronos") is contradicted by the repo's own
  claims files (persistence beats both; the count fold beats persistence on 28 to 35 percent of windows).

## What would show scaling, and what would falsify it

Same file, same split, same held-out set, 3 seeds, a tuned baseline, dollars on a named cloud, and a naive control, at each rung.

**The held-out contract (one for every job file here).** The file is enwik8 (100,000,000 bytes, sha256
`2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`), the held-out text is its LAST 4,000,000 bytes, and every job declares
it as `heldout: {file: data/enwik8, bytes_from_end: 4000000, sha256: ...}`; the data variable is `${ENWIK8}`. 4,000,000 is what the
measured gradient baseline used (modelfold `docs/GRADIENT-BASELINE.md`; `fold_scale` and `gradient_bytes` both default `--held-bytes` to 4,000,000,
checked in the examples and in the run logs). modelfold `docs/SCALING-LIMITS.md` passed `--held-bytes 5000000` explicitly, so its bits per byte
are on a different (5 MB) suffix and are not comparable digit for digit with the 4 MB numbers. Because the held-out text is the file's tail, enwik8 allows at most 96,000,000 training bytes.
The harness enforces the dollars and the matched-quality rule; the job files are in `jobs/`.

| Rung | Job | Falsified if |
|---|---|---|
| 8M bytes | `bytes_vs_gradient.yaml` | the gradient model reaches the fold's bpb in under 10x the fold's cost |
| 96M bytes (enwik8 minus the held-out tail) | `scaling_100m.yaml` | the gap to the baseline widens with data, or the table grows faster than 1 byte per input byte |
| 1G bytes (blocked: no corpus of that size under this contract) | `scaling_1g.yaml` | sharded merge is not bit-identical, the table no longer fits RAM, or dollars per bpb are worse than the gradient arm |
| 10G bytes | not written | the count model plateaus more than 0.3 bpb above the transformer |

`est_seconds` in the job files, by source (details in each file header):

| Figure | Value | Status |
|---|---|---|
| CountLM 1M bytes, order 6 | 0.40 s train + 0.18 s freeze | measured (GRADIENT-BASELINE.md) |
| CountLM 8M bytes (`bytes_vs_gradient.yaml`) | 2.94 s train + 1.00 s freeze = 3.94 s | measured |
| Byte transformer 2x128, 1M, 300 s budget | 300 s, 2.670 bpb | measured (3 seeds) |
| Byte transformer 2x128, 8M, 600 s budget (`bytes_vs_gradient.yaml`) | 600 s, 2.311 bpb | measured (3 seeds); CPU code, 4 vCPU |
| CountLM 96M (`scaling_100m.yaml`) | 43 s | EXTRAPOLATED from the measured 90M point (40.4 s) |
| CountLM 1G (`scaling_1g.yaml`) | 450 s | EXTRAPOLATED, 11x past the largest measurement |
| Gradient arm at 96M and 1G | 3600 s, 36000 s | chosen wall-clock budgets, not measurements; whether they reach CountLM's bpb is unknown |
| `adapter_vs_gradient.yaml` | 300 s LoRA, 60 s fold adapter | quoted / guessed, unmeasured |

The old straight-line extrapolations of a quoted 1704 s gradient run (21,300 s and 213,000 s) are gone. A separate estimate from 6ND FLOPs at
40 percent utilisation puts a 100M GPU gradient run far cheaper (single-digit dollars). The first metered run decides which is right. The byte-job arms are priced at the owned-box marginal rate (`cloud: local`), so `plan` shows about $0 for them until the box is priced.until the budget is raised.

Missing pieces before any rung runs: the `countlm` and gradient-bytes binaries that print `PTYK_METRICS`, a baseline that is competent rather than 1500 steps (the 2x128 byte transformer of modelfold `docs/GRADIENT-BASELINE.md` is the competent small one; `fold_scale` and `gradient_bytes` now exist and print `PTYK_METRICS`).

## Optimizers: what is measured about closed form versus SGD, Muon and Dion

Read 2026-10-24 from `research` and the `fold` clone; Muon and Dion from their authors' pages and abstracts only, not the full papers.

* **FoldOptimizer is a toy, and its "plateau" was an artifact.** `research/arch-reference/fold_optimizer.py` (139 lines) preconditions a linear layer's gradient with an EMA of the
  activation Gram, `(G + lambda I)^-1 g`, clipped, with no momentum. Its one measurement is a 64x64 linear regression on 200 samples
  (`BENCHMARKS.md:50-72`): ahead of AdamW and Muon only at epochs 1 and 2, behind from epoch 4, and about 4x worse at epoch 9
  (0.132 against 0.027 and 0.030). The paper blamed a rank-deficient Gram and the clip; that reading is REFUTED by modelfold `docs/OPTIMIZER-STUDY.md`: the gap was a fixed step (lr=1, about 70 steps) with the Gram multiplied on the wrong side, and with a swept learning rate the same update reaches 0.0089 against AdamW's best 0.0108 on that task (plain SGD also beats constant-lr AdamW there). The "Muon" arm
  there is an SVD polar factor, not Newton-Schulz, and no learning rates are reported. "Subsumes AdamW and Muon" has no support in
  these numbers.
* **Real Muon is already in modelfold** (`arch.rs`, `fn muon`, 5-step Newton-Schulz, momentum 0.95, AdamW for 1D parameters and the head,
  enabled by `NS_OPT=muon`). No AdamW-versus-Muon loss comparison exists in the repo. The ternary trainer's doc only says it saves memory.
  The repo's own policy line forbidding AdamW and Muon (TRAIN-3) is backed by neither a theorem nor a benchmark.
* **Dion has no code here.** The webtrainer fork has only Dummy, AdamW and DisTrO (SGD plus a DCT-compressed momentum delta).
* **Where closed form replaces SGD exactly:** objectives quadratic in the weights with the features fixed (ridge and least-squares
  heads, count tables). Gram and count statistics add as a commutative monoid, so shards merge in any order and a shard can be
  subtracted. Cross-entropy heads need iteration: on the repo's 2k-vocab slice a 12-pass Newton head reached 7.34 bits per token
  against 6.47 for Adam backprop, and 64 passes were estimated to lose on wall clock. Hidden layers are the nonconvex part and are
  not covered by any cited proof.
* **Muon** (Keller Jordan): momentum, then a 5-step Newton-Schulz orthogonalization of 2D hidden-layer updates, about 0.5 to 0.7 percent
  FLOP overhead; 1.35x faster NanoGPT speedrun. Unknown per the author: 20B+ parameters on 1T+ tokens, and distributing the
  orthogonalization. Moonlight (arXiv 2502.16982) adds weight decay and update-scale matching and reports about 2x compute
  efficiency over AdamW. **Dion** (arXiv 2504.05295) replaces Newton-Schulz with amortized low-rank power iteration, so a sharded
  update needs no full-matrix gather; tested 160M to 3B parameters. Its README now calls it legacy in favour of Dion2.

### Experiments that would settle it (all speculative until run)

1. A: closed-form ridge head plus Muon for hidden layers, against the same network with an AdamW head, at equal tokens and equal wall
   clock. Falsified if the head must be re-solved every few steps and the solves cost more than they save.
2. B: Gram-preconditioned Muon against plain Muon, AdamW and a Shampoo or K-FAC arm on a 124M NanoGPT run. Falsified if it does not beat
   plain Muon by more than run-to-run noise.
3. C: sum Gram and count statistics across DiLoCo or DisTrO shards instead of averaging deltas. Exact only for the closed-form parts;
   falsified if the hidden layers dominate the loss.
4. D: DONE at small scale (modelfold `docs/OPTIMIZER-STUDY.md`: swept learning rates, SGD and AdamW rows, right-sided update; the clip does not bind on isotropic data). It is a 64x64 least-squares and a 0.1M-weight byte MLP only, where AdamW end to end was best at equal wall clock (2.802 bpb). Nothing is shown at 124M or above.

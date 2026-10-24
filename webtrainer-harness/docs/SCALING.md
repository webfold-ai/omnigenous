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
The harness enforces the dollars and the matched-quality rule; the job files are in `jobs/`.

| Rung | Job | Falsified if |
|---|---|---|
| 8M bytes | `bytes_vs_gradient.yaml` | the gradient model reaches the fold's bpb in under 10x the fold's cost |
| 100M bytes | `scaling_100m.yaml` | the gap to the baseline widens with data, or the table grows faster than 1 byte per input byte |
| 1G bytes | `scaling_1g.yaml` | sharded merge is not bit-identical, the table no longer fits RAM, or dollars per bpb are worse than the gradient arm |
| 10G bytes | not written | the count model plateaus more than 0.3 bpb above the transformer |

The `est_seconds` in the 100M and 1G files are straight-line extrapolations of the 8M job and are the least trustworthy numbers
here. A separate estimate from 6ND FLOPs at 40 percent utilisation puts the 100M gradient run far cheaper (single-digit dollars).
The first metered run decides which is right. Rungs above 8M cost more than $15, so `plan` reports them as not startable
until the budget is raised.

Missing pieces before any rung runs: the `countlm` and gradient-bytes binaries that print `PTYK_METRICS`, a held-out split,
and a baseline that is competent rather than 1500 steps.

# The apeiron tier lane's receipts, and where they live now

The SSD-MoE tier lane (`webfold-ai/apeiron`, branch `twn-lloyd/feat-ssd-moe-cold`, PR #49)
measured predictor, REAP and sweep artifacts while the serving line built its own. This page
maps each lane artifact to the serving-side home that owns the function now, so no number is
re-measured and none is lost.

| lane artifact (apeiron branch, `bench/moe-tier/`) | serving-side owner | state |
|---|---|---|
| `real-traces/xtrace-*.txt`, `ridge-refit-*.txt` — the like-for-like predictor matrix (logits vs hidden heads, per split) | `tools/route-sim/predict.py`: the logits rows are `cross_trace`'s own cells; the hidden rows are `--x-traces` (see REAL-TRACE.md) | ported; the artifacts stay on the apeiron branch as the measured record |
| `reap-analysis/reap-gates.txt`, `README.md` — per-expert gate-value analysis | item 298's one-pass multi-fold REAP + serving profile in `serving/peregrine` (the tiered capture, PR #69) | superseded as a function; kept as an input receipt |
| `real-traces/sweep-run.sh`, the staged-budget sweep grid (three arms × four budgets, per-layer miss tables primary) | the tiered-sweep receipts at `TIER_CAP=16` (PR #69) and the experiment-record format (item 376) | the sweep CONTRACT is the lane's contribution and is binding here: count misses per LAYER per budget, drive layers to zero misses, read tok/s as the latency effect; a predictor pays only once nearly all layers sit near zero |
| `real-traces/real-trace-*.txt` — the miss-stream receipts (1520 tier-2 misses, 2.9 GiB NVMe, one cold fill) | `serve/model/tier.rs`'s cold stream + the route trace logger (PR #42) | lane-side measurement; cited by the tier design note |
| `moe_tier_bench.md` (synthetic harness) and the mixed-quant ladder receipts | the kernel-side cold tier (`apeiron:src/engine/tier`, `cold-tier` feature) | kernel-only; no serving-side duplicate |

Rule kept from the lane's own correction set: the executed routing is always `route_topk` on
the true logits — every predictor, fitted or carried, is a cache hint, and a wrong prediction
costs one redundant read, never a wrong answer.

# REAL-TRACE: route locality and predictors on chat.bin

One real chat prompt logged by `SERVEFOLD_ROUTE_TRACE_FILE` from omnigenous peregrine on the
desktop: `chat.bin`, 1405 tokens (1149 prefill + 256 decode), 56,200 records, 449,600 routed
uses, k = 8 picks of 256 experts per layer, 40 layers, one record per routed use in layer
order; one expert is 1,966,080 B (the checkpoint rows); the idle drive serves 1.6 GB/s at
eight parallel reads. The record layout is moe.rs's table (14-byte header, 8 interleaved
(u16 expert, f32 weight) slots from offset 14, 256 f32 logits at 62, 1086 B). The stored
token_index is the logger's own counter (shifted by one after the first record), so both
tools group tokens by the layer-restart rule and divide by the 1405 derived tokens; sim2.py
divides by the 1406 stored ordinals, which moves only the misses-per-token fourth digit, not
the hit rates.

## Commands (run on the box, ~40 s and ~70 s)

```
python3 tools/route-sim/sim.py ~/factory/vrampool-desktop/trace/chat.bin
python3 tools/route-sim/predict.py --trace ~/factory/vrampool-desktop/trace/chat.bin --train 1000
```

Outputs reproduced here were saved as `~/factory/vrampool-desktop/trace/sim-fixed-chat.txt`
and `predict-chat.txt`. sim.py's LRU and Belady hit rates equal sim2.py's (the hand-decode-
checked reference) at every cap: per-layer 61.3 / 83.7 / 94.2 / 98.0 (LRU) and 78.2 / 91.9 /
97.0 / 98.1 (Belady) at 26/64/120/192 a layer; pool LRU 60.4 / 79.3 / 88.1 / 94.9 and Belady
79.4 / 90.1 / 94.2 / 97.3 at 1000/2000/3000/4800.

## The routing's spread (all 1405 tokens)

| signal | value |
|---|---|
| static: best 26 / 64 / 120 experts a layer cover | 53.9% / 81.8% / 95.7% of uses (1.9 / 4.7 / 8.8 GiB placed at the file rows) |
| carried selection (same token, layer L-1 -> L picks) | 3.1% of picks |
| same expert again a token later (same layer) | 37.4% of picks |
| distinct (layer, expert) pairs touched | 8396 of 10240 |

## Per-layer caches, all tokens, cold (miss a token; MB a token at 1.966 MB/expert)

| cap | LRU hit% | LRU miss/tok (MB) | Belady hit% | Belady miss/tok (MB) |
|---|---|---|---|---|
| 26  | 61.3% | 123.8 (243.4) | 78.2% | 69.7 (137.1) |
| 64  | 83.7% | 52.1 (102.4) | 91.9% | 25.9 (51.0) |
| 120 | 94.2% | 18.4 (36.2) | 97.0% | 9.7 (19.2) |

One global pool across layers: LRU 79.3% at 2000 experts (66.2/tok, 130.2 MB) and 94.9% at
4800 (16.3/tok, 32.0 MB); Belady 90.1% and 97.3%. A per-layer cache beats the same bytes in
one pool at every size (26/layer = 51 MB is already at LRU 61.3%, while 1000 pooled, 2.0 GiB,
is 60.4%).

## Predictors (train on the first 1000 tokens, test on the last 405)

Each head is one ridge (linear least squares, L2, lambda 10 picked by a 100-row holdout on
pair 0->1) from 256 standardized router logits to 256 predicted logits, top-8 = the pick
prediction; 65,792 parameters per head; the picks are not inputs (they are the top-8 of the
logits, verified on the trace). Recall = share of the true 8 picks inside the predicted
top-8; separate = one head per pair/layer, pooled = one head over all.

| head | mean recall@8 (test) | recall@16 | recall@32 | vs floor |
|---|---|---|---|---|
| layer-ahead, separate (39 heads, pair L -> L+1, same token) | **59.8%** (range 45.9–72.7) | 77.3% | 87.9% | copying the picks (carried) finds 3.1% |
| layer-ahead, pooled (one head, all pairs) | 20.9% | — | — | separate wins |
| token-ahead, separate (40 heads, token t-1 -> t, same layer) | 35.4% | 49.8% | 63.3% | recency floor (prev picks, no model) 38.4% |
| token-ahead, pooled | 34.9% | — | — | separate wins |

## Demand misses with the predictor on (last 405 tokens, per-layer LRU, cold at window start;
each predicted expert not resident is one prefetch read, issued one step ahead)

| cap | policy | demand hit% | demand miss/tok (MB) | prefetch reads/tok (MB) |
|---|---|---|---|---|
| 26 | plain LRU | 63.1% | 118.1 (232.1) | — |
| 26 | Belady (window) | 79.6% | 65.4 (128.5) | — |
| 26 | LRU + layer-ahead | 78.7% | **68.0 (133.8)** | 109.0 (214.3) |
| 26 | LRU + token-ahead | 66.1% | 108.4 (213.1) | 97.3 (191.3) |
| 26 | LRU + recency | 63.1% | 118.1 (232.1) | 0 (no-op) |
| 64 | plain LRU | 86.1% | 44.6 (87.6) | — |
| 64 | Belady (window) | 92.5% | 24.0 (47.2) | — |
| 64 | LRU + layer-ahead | 90.7% | **29.7 (58.3)** | 34.3 (67.5) |
| 64 | LRU + token-ahead | 87.0% | 41.7 (82.1) | 30.4 (59.8) |
| 64 | LRU + recency | 86.1% | 44.6 (87.6) | 0 (no-op) |

Plain LRU over the full trace for reference: 123.8/tok at 26, 52.1/tok at 64 (the test window
is decode-heavy and starts a bit warmer).

## What this means (cache size, prefetch design)

1. Size the per-layer cache at 64+ experts (5.0 GiB across 40 layers), not 26 (1.0 GiB):
   misses fall 123.8 -> 52.1 per token (243 -> 102 MB) and per-layer caches beat the same
   bytes pooled at every size; 120 a layer (9.4 GiB) buys little beyond (36.2 -> 19.2 MB
   against Belady's floor).
2. Layer-ahead is the prefetch to build: a 65,792-parameter ridge per layer pair on the
   router logits finds 59.8% of the true next-layer picks in its top-8 although the pick
   sets themselves repeat only 3.1% — the logits carry the routing. On demand it cuts
   misses 118.1 -> 68.0 per token at 26 a layer, within 4% of Belady's 65.4 on the window.
3. Its price is bytes: 109 extra reads/token (214 MB) at cap 26, 34/token (67 MB) at 64 —
   issued one layer ahead they overlap the previous layer's compute, so the demand miss is
   what gates, and at 1.6 GB/s the residual 68 misses/token is 84 ms/token still.
4. Token-ahead is weak as a model and a no-op as a recency prefetch: the ridge loses its own
   recency floor at recall@8 (35.4% vs 38.4%), and copying the previous token's picks
   prefetches nothing — those picks are still the MRU set of that layer's cache. Its only
   value is that its non-resident predictions trim demand misses ~8% at cap 26 for 97
   reads/token; take it only if layer-ahead is unavailable.
5. Conditions: predictor tables are the last 405 tokens with cold caches and heads trained
   on the first 1000 tokens only; sim tables are all 1405 tokens, cold; Belady is exact over
   its window (full-trace or window as labeled); the carried/recency figures are shares of
   all picks. chatx.bin/chatx.x (the same prompt re-run with `SERVEFOLD_ROUTE_TRACE_X=1`,
   8 KiB of router hidden per record) exists on the box if a future head wants activations.

## A second document: the long-context trace, out of sample

`longcontext.bin` (`~/factory/vrampool-desktop/trace/` on the box): one long real document
with a question, 4,632 prompt tokens and 1,024 generated tokens, 5,657 tokens, 1,809,920 routed
uses. The heads are fitted on the prompt tokens only and scored on the generated tokens, so
this is out of sample within the document: `python3 tools/route-sim/predict.py --trace
longcontext.bin --train 4632`; the cache tables come from `sim2.py longcontext.bin
--decode-from 4632` (an independent re-decode, same reader rule as `sim.py`).

The routing's spread is wider than on chat: the best 26 experts a layer cover 42.4% of uses
(chat: 53.9%), the best 64 cover 70.3% (81.8%), the best 120 cover 90.4% (95.7%); 9,611 of the
10,240 (layer, expert) pairs are used. The carried selection is 2.8% of picks; 30.1% of a
layer's picks were picked by that layer one token earlier.

Cache on the 1,025 decode tokens, per layer, cold:

| Experts a layer | LRU hit | Belady hit | Missed a token (LRU) |
|---|---|---|---|
| 26 | 59.6% | 77.1% | 254 MB |
| 64 | 82.6% | 91.5% | 110 MB |
| 120 | 94.3% | 96.8% | 36 MB |

Predictors (fit on 4,632 prompt tokens, scored on 1,024 generated tokens):

| Predictor | Recall at top 8 |
|---|---|
| Carried selection | 2.8% |
| Layer-ahead, one head per layer pair | 52.3% |
| Layer-ahead, one pooled head | 10.5% |
| Token-ahead ridge, against its recency floor | 25.7% against 34.8% |

Demand misses a token through a per-layer LRU cache over those 1,024 tokens, with each
predictor's own reads in brackets:

| Experts a layer | Plain LRU | Belady | With layer-ahead prefetch |
|---|---|---|---|
| 26 | 129.3 (254 MB) | 73.2 | 85.3 (168 MB) [121 reads a token] |
| 64 | 55.8 (110 MB) | 27.3 | 39.7 (78 MB) [45 reads a token] |

The layer-ahead head keeps most of its margin on a document it was not fitted on (52.3%
against 59.8% on chat); token-ahead stays under its recency floor. The server's own counts on
this run: prefill 2.6 tok/s over the 4,632 tokens, decode 2.7 tok/s over the 1,024.

## A third document: the code trace, and the head across documents

`code.bin` (two source files of this tree and a question): 11,291 prompt tokens and 1,024
generated, 12,315 tokens, 492,860 records. The server's own run: prefill 2.5 tok/s, decode 2.6.
On its 1,025 decode tokens, per layer, cold: LRU at 26 experts a layer hits 58.4% (262 MB missed
a token), at 64 a layer 82.6% (109 MB), at 120 a layer 94.4% (35 MB); Belady 76.7, 91.5, 96.7.
The routing is the widest of the three documents: the best 26 a layer cover 42.4% of uses, the
best 64 cover 67.7%, the best 120 cover 87.5%; the carried selection is 2.8% of picks, the
same-layer reuse a token later 29.1%.

The cross-trace mode (`predict.py --fit-traces ... --score-trace ... --decode-window-from N`,
on `peewee/layer-ahead-prefetch`): heads fitted on the two chat traces and scored on documents
they never saw.

| Scored on (never seen by the fit) | Recall at top 8 / 16 / 32 | Carried / recency floors | Demand misses a token at 26 a layer: LRU, then with the prefetch | At 64 a layer |
|---|---|---|---|---|
| longcontext.bin | 38.7% / 52.8% / 66.7% | 2.9% / 30.6% | 129.3, 92.3 [129 reads] | 55.8, 42.7 [47 reads] |
| code.bin | 33.4% / 46.1% / 59.5% | 2.9% / 29.5% | 133.1, 95.3 [135 reads] | 55.6, 44.9 [53 reads] |

And the other direction, fitted on the long document and scored on chatx: 55.7% at top 8
(72.3 at 16, 83.8 at 32) against a recency floor of 38.6%; demand misses 114.8 to 65.6 at 26 a
layer (Belady 62.6) and 39.2 to 27.8 at 64 (Belady 20.7).

In domain the head recalls 59.8% of the next layer's picks at top 8 (71.8% when fitted on both
chat traces); across documents 38.7% on prose and 33.4% on code, a few points above what plain
temporal reuse gives there (30.6 and 29.5). The cache effect survives the shift but shrinks: on
code the demand misses fall 28% at 26 a layer and 19% at 64. A head fitted on all three
documents and scored on the one left out is the measurement that says how much of the drop is
the domain and how much the fit.

In the server (`SERVEFOLD_ROUTE_HEADS`, chat prompt, 26 experts a layer): demand misses 91.9 to
59.5 a token with the prefetch on, exactly the replay's bill, and decode 3.2 to 3.3 tok/s: a
third fewer misses leaves most layers still waiting on one read.

## The hidden-input arm (`--x-traces`, ported from the apeiron tier lane)

`predict.py --fit-traces a.bin b.bin --score-trace c.bin --x-traces a.x b.x c.x` runs the
same layer-ahead receipt with the head reading the layer-L **hidden state** (one `.x`
hidden-state export per `.bin`, same order, the score trace's own last) instead of the stored
router logits. The estimator is the apeiron lane's `ridge_fit_refit.rs`, ported unchanged:
lambda = 1e-3·tr(XᵀX)/d (no standardization, no target centering), one Cholesky solve with the
lambda-times-10 restart on a bad pivot, and the fitted head quantized onto the f16 grid before
scoring — the two facts the lane's receipts state. The receipt table is `cross_trace`'s own:
recall@8/16/32 per pair, mean and hits-weighted pool, carried and recency floors beside every
row.

The lane's measured cells (`apeiron:bench/moe-tier/real-traces/`, Qwen4-35B-A3B traces): the
hidden head is 87.5% in-sample and 63.7% held-out on its own trace; across traces it lands at
34.2% on an unseen long document and 28.6% on code, against temporal floors of 30.1% and
29.1% — parity at best on code. The logits head LEADS every measured out-of-sample cell (same
split held-out 66.6% vs 63.7%; code 33.2% vs 28.6%; fit-code→long-context 47.4% is the best
long-context cell anywhere). Consequence for the serving lane: the layer-ahead predictor
stays a logits head (`SERVEFOLD_ROUTE_HEADS`); the hidden arm is the comparison arm, and the
per-pair heads are 1.0 MiB at f16 beside the cache budget.

A deterministic linear ground-truth fixture (rank-16 map through a drifting residual stream)
validates the port end to end: the fitted head's cross-trace recall matches the energy
fraction of the true map inside the fit's row space, and the receipt floors come out exact.

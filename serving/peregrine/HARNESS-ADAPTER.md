# The harness adapter, measured on our own training stack

**Operately:** `harness-adapter-for-our-s-DiJ5MxgU2qdHZ5JVvEWP48`.
**Code:** `examples/harness_adapter.rs` (new), `src/serve/decider.rs`
(`FoldDecider::unlearn_one` — the revocation, new), `scripts/extract_harness_corpus.py`
(new), `scripts/convert_generic_corpus.py` (new), `examples/data/harness_requests.tsv`
(new, 3,396 requests from our own sessions), `examples/data/generic_requests.tsv` (new,
the existing generic corpus, converted).
**Receipts:** `bench-results/harness_adapter_decider.{json,txt}`.
**Host:** 10.0.63.10 (8 cores), CPU only, rustc/cargo 1.96/1.97.

## The question

The upstream idea (`harness-hub/Qwen3.8-27B-pi-adapted`) is a **harness adapter**: a
small trained artefact that makes a general model good at **one** agent harness. Their
adapter is a LoRA fitted by RL on the pi harness's trajectories; the unit of value is the
harness.

Our harness is `webfold-ai/webfold-coding-agent` — a Ptyktos-native rebase of pi with
its own tool surface, its own gate before every bash call, and its own event projection.
An adapter trained on upstream pi's conventions does not transfer, so **we need our own**,
and the question is whether our existing training stack can produce one.

**This is the first slice, and it is the routing head:** peregrine-alpha's decider is
already a fold-native closed-form model (`src/serve/decider.rs`: a gradient-free
non-causal lift → an exact-integer Gram → a Q32.32 Cholesky readout, no gradients, no
Python). A harness adapter for it is the same fit on **our** corpus instead of the
generic one.

## The corpora (both in the repo, with their provenance)

| corpus | rows | groups | labels |
|---|---:|---|---|
| **ours** (`examples/data/harness_requests.tsv`) | **3,396** requests from **676** of our own sessions | the session id | `is_large` = the harness served that request with a paid/large model (the harness's own routing, read from the session's `model_change` events); `needs_search` = the trajectory that answered it fetched an external URL |
| generic (`examples/data/generic_requests.tsv`) | 160 rows / 80 tasks (from `model-plane/eval/decisions_train.tsv`) | one group per task | `is_large` = the source label; `needs_search` = the keyword heuristic the decider example already uses |

Both labels are **objective and read out of the harness's own history** — nobody
hand-labelled them. The split is **by group** (session / task), so a request's neighbours
cannot leak across it: 2,958 train / 438 test for ours, 132 / 28 for the generic one.

## The measured arms

```
arm                 tier     search   both
generic -> generic  0.9286   0.8929   0.8214
generic -> harness  0.1781   0.3082   0.0388
harness -> harness  1.0000   0.7329   0.7329
harness -> generic  0.3571   0.3571   0.0714
```

**1. The harness adapter works, and by a lot.** Fitted on our traffic, the decider's
combined verdict on our held-out traffic is **0.7329** against the generic fit's
**0.0388** — **19× better**, from the same 64 features, the same lift, the same Gram, the
same Cholesky. The only thing that changed is **which corpus the fold saw**.

**2. It is specific.** The harness fit is **+0.694 better** on our traffic and **0.750
worse** on generic traffic (0.0714 vs 0.8214): specificity **+1.4441**. A general
improvement would score the same on both; this one is *only* good at our harness, which
is what a harness adapter is supposed to be.

**3. The revocation works, and it is exact.** One request is revoked from the fitted
state **by integer subtraction** (not a refit):

| check | result |
|---|---|
| the Gram after the subtraction vs a refit of the remaining rows | **bit for bit equal** ✓ |
| the revoked request's own verdict vs a decider fitted without it | **the same** ✓ |
| the other 438 held-out requests' verdicts | **0 moved** ✓ |
| the cost | 676 ms (dominated by the byte models' `unfold` and the reader rebuild, not by the `O(D²)` subtraction or the `O(D³)` re-solve) |

**This is the operation a LoRA cannot do.** The upstream adapter is a trained tensor: you
cannot subtract a training trajectory from it. Ours is a Gram state: the request leaves
by subtraction, the rest does not move, and the state stays exact.

**4. The house gates, honestly.** `REG-3` (cone fraction at r=8): **0.9920** generic,
**0.9975** ours — the spectrum is concentrated. `REG-4` (the reservoir baseline): on the
**tier head the baseline ties the fold at 1.0000** — so on that head **the fold does not
beat the reservoir, and that gate is RED**. The tier head is trivially separable (both
at 1.0000), which means **that head's number is not informative** and the real signal is
in the **search head**: 0.7329 (ours) vs 0.3082 (generic) on our traffic.

## The limits, stated

- **The tier head is degenerate.** 1.0000 from both the fold and the reservoir baseline
  says the label is separable from the text by something trivial (the request's wording
  or length correlates with which model the session ran). It should not be quoted as a
  result; the search head is the one that carries the signal.
- **The labels are proxies.** `is_large` is *the model the harness chose*, not an
  outcome ("the small model failed this request"); `needs_search` is *the trajectory
  fetched a URL*, not a judgement ("this question needs current information"). They are
  the right targets for a routing decider and they are objective, but they are proxies.
- **The decider is a 64-feature model, not a language model.** This measures the
  *mechanism* (a closed-form, revocable, harness-specific fit on our own traffic), not
  the upstream's artefact (a rank-32 LoRA on seven projections, RL-fitted, on a 27B
  model). The model-scale version needs the alpha model, the per-projection activation
  capture, and the same rank-32 projection of the closed-form delta.
- **The corpus is our sessions from one machine and one user.** It is the harness's own
  traffic, which is the point, but it is not a population.

## What this implies for the model-scale adapter

1. The corpus is already there and it is **labelled for free** by the harness's own
   routing — the upstream paid for RL rollouts to get the same thing.
2. The fit is **one pass and one Cholesky** (8.8 s for 2,958 rows at D=64; linear in the
   rows), against an RL loop.
3. The **rank-32 projection of the closed-form delta** is the LoRA analogue, and the
   **revocation** is the part no LoRA has.
4. The round-trip measured in `webfold-ai/apeiron#19` means the adapted checkpoint can be
   served by llama.cpp or vLLM unchanged.

**Next:** the same fit on the seven projections of a real checkpoint, with the
per-projection input activations captured over these trajectories, the delta projected to
rank 32, and the same three controls (specificity, general-text retention, revocation).

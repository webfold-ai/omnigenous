# Are the weights sufficient statistics? The x, y, z conditions, with sources

The question put to us: the other model wrote *"they are not recovered sufficient statistics of the
original transformer's pretraining data"*, and objected that `A_0` is free — infinitely many
`(A_0, B_0 = A_0 W_0)` decode to the same `W_0`. The claim here is that apeiron **forces** the
conditions that remove that ambiguity. Here is what the repo actually says, and where.

## The forced conditions

| # | condition | source |
|---|---|---|
| x | **the design**: the Gram is taken over a *fixed, seeded* calibration set, exactly and order-free | `apeiron/docs/ATLAS-PATTERN.md` §1.1 -> `apeiron::learn::gram::gram_fold_i8` (`src/learn/gram.rs:123`), exact `i64`, order-free, shard-mergeable |
| y | **the targets**: `R = G · W`, i.e. `Y = X W` — the model's own map applied to the design | `apeiron/ROUNDTRIP-MEASURED.md`, "the loop that was run": `lift (G_prior, R_prior = G_prior·W) in Q32.32, Gram from a seeded calibration` |
| z | **the decode**: `W = G⁻¹ R`, and the fold/unlearn is exact integer `+`/`−` on `(G, R)` | same source: `fold + a domain shard, + a revoked shard (integer Gram addition)`, `unlearn − the revoked shard (integer Gram subtraction) → bit-exact`, `solve Q32.32 Cholesky → dense weights` |

With `x`, `y`, `z` fixed that way, the state `(G, R)` **is** the classical sufficient statistic
`(XᵀX, XᵀY)` of the data for the linear read, with `Y = XW` — because `R = Xᵀ(XW) = XᵀY` exactly.
So the sufficient statistic of the corpus is *not* lost: it is the state, and the dense weights are
the compiled view of it.

## The precise form of the answer to the objection

The objection is right **about the weights alone**: `W_0` does not identify `(A_0, B_0)` — that is
free-choice ambiguity. The answer is that **the procedure identifies the state, not the weights**:

- fix the calibration (x) ⇒ `G` is fixed;
- `W` is fixed by the checkpoint;
- `R = G·W` is then fixed (y).

Injectivity holds on the admissible state space `S_Apeiron = {(G, R) : G = ZᵀZ for the seeded Z,
R = G·W}`: `decode(S_1) = decode(S_2) ⇒ S_1 = S_2` ✓ — *given* the calibration is part of the
admissibility condition. Without it, the ambiguity is real and the other model's statement stands.

**The sharp form, stated without hedging.** The recovery is not "the weights remember their
history" - it is **the procedure remembers it**: name the calibration (the corpus at that stage),
fold it exactly, set `R = G·W`, decode `W = G⁻¹R`. Then `(G, R)` is that corpus's sufficient
statistic for the linear read, exactly, and the checkpoint is its compiled view. Lift a checkpoint
at **pre-training, mid-training and post-training** and the three stages differ because the
*corpora* differ - which is the test that separates "recovered statistics" from "an arbitrary
curvature `A_0`": under a free `A_0` the three stages would be indistinguishable in kind, while
under a corpus calibration each stage's state is that stage's statistic.

What has to stay true for that: the calibration is **named and fixed** (that is what makes the map
injective on the admissible state space), the fold is exact and order-free (so the statistic does
not depend on how the data was sharded), and the shard's contribution is retained (so a revocation
is exact - `ROUNDTRIP-MEASURED.md` measures the unlearn as bit-exact).

What the repo's own report qualifies, and which the law does not remove: the *measured* round-trip
used a **seeded calibration** (not a corpus), records an earlier reader-offset bug, an unresolved
embedding solve boundary, and incomplete whole-model coverage; 28 matrices, worst per-tensor
absolute error ≈ `4.017e-6`, 48/48 matching greedy continuation tokens.

## Why this is the same law as the bench we are running

The harness's `ridge_lambda` is precisely the free choice the objection names: a tunable curvature
`A_0` that the *benchmark's search space* sets. Apeiron's answer is the opposite — the curvature is
**the folded Gram of the data**, fixed by the procedure, not chosen. That is why the arm must not
take `ridge_lambda`: the fold's own `G` **is** `A_0`, and the spectrum of that `G` (the cone) is
what says how much the solve can carry. `REG-3`.


## Open pointer

The pre/mid/post-training **OLMo** checkpoint lift is referenced in our work but is not in the
trees I could read: this repository carries OLMo**E** *inference* support
(`serving/peregrine/src/serve/model/forward.rs`), and `apeiron/ROUNDTRIP-MEASURED.md` covers
Qwen2.5-0.5B. The repo/branch/file for the OLMo three-stage round-trip is needed before its numbers
are cited here - they are not restated from memory.

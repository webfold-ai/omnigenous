# Why the MLPerf work measured the wrong thing, and what stops the repeat

## The chain, as it actually happened

| # | step | what was wrong | evidence |
|---|---|---|---|
| 1 | the workspace needed a fold for a Python harness | `webtrainer-core` already had its own `solve_ridge` and `GramShard` | `webtrainer-core/src/lib.rs:447`, `:734` |
| 2 | the arm was written in Python | it ported *that* shard, not apeiron | `fold.py` docstring: "a faithful port of `webtrainer_core::GramShard`" |
| 3 | the numbers were reported | they are statements about a Python port, two rungs below the core | `~0.80` vs `~0.93`, `+1.3` lift, 15 % grid gap |
| 4 | the row was written down as the fold's result | VERF-9: a substituted instrument's result is about the instrument | `docs/EVAL-INCUMBENTS.md` §6 (corrected) |

## The four causes, in order of how much they cost

1. **The core was bypassed where it mattered.** apeiron is imported 16 times in this workspace
   (11 `learn::solve`, 5 `learn::gram`) and still the two functions under test were hand-rolled. A
   dependency that is present is not a dependency that is *used*; nothing failed when the core was
   skipped, because nothing asserted it.
2. **No control test.** There was no assertion that the workspace's Gram/eig/solve agree with
   apeiron's. Drift is invisible until a reviewer reads it, and reviewers are the thing that missed it.
3. **A language boundary was allowed to move the algorithm.** The harness is Python, so Python was
   assumed to own the fold. The correct boundary is a process: Python serialises, the core computes.
4. **The report described the instrument's name, not its provenance.** "The closed-form fold scored
   0.80" reads as the core; it was a port. The fix is mechanical: every arm row names the binary and
   its apeiron rev.

## What now prevents each one

| cause | prevention | where |
|---|---|---|
| core bypassed | the arm has **no alternative implementation**: `apeiron-arm` is the only fold, and it takes no Python fallback | `mlperf/apeiron_arm/src/main.rs`, `mlperf/algoperf/apeiron_submission.py` |
| no control test | TODO - an agreement test asserting `webtrainer_core`'s Gram/solve equal `apeiron::learn::*` to the bit, failing the build | not yet written; this is the next commit |
| boundary moved the algorithm | the Python side holds **no arithmetic** and raises when the binary is absent | `apeiron_submission.py` |
| provenance unstated | the arm row must name binary + apeiron rev + cone | pending re-measurement |

## The honest status

`apeiron-arm` was written against the real signatures (`gram.rs:123`, `eig.rs:840`, `chol.rs:839`) but
**has not compiled yet**: `TopEig`'s field names and `Solved`'s iteration were inferred from the
constructors, not read. The build on the box is the next step, and its errors are the finding - not a
setback to be papered over.

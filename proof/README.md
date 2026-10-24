# proof/

Core Lean 4 models (no Mathlib, no imports). Each file states what it does NOT prove in its header.

* `Quorum.lean`: a model of a torchft-style training-group quorum (minimum-size gate, generation monotonicity,
  determinism of the recorded quorums, the commit gate, and heal-source selection). Written from reading upstream
  torchft's lighthouse, not linked to any implementation.

Check a file with the Lean 4 binary (v4.30.0-rc2) run from this directory:

    lean Quorum.lean

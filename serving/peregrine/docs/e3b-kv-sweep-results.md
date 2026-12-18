# E3b — the pass record (STEP 2, Orca item 579; Operately `e3b-int8-kv-resident-on-Hbjk37Q3qq7POwEvM0AV8u`)

The pre-registration is `e3b-kv-sweep.md` (written before any run and not edited since). This is
the record of the pass: what ran, what the receipts hold, what was found, what is deferred. The
table at the end is `scripts/item579-kv-table.py`'s output over the pass directories, unedited.

## 1. The runs (build box, `~/factory/item579-kv-sweep/e3b-work/run/`)

Weights: Unsloth UD-Q4_K_M both parts, sha256 verified before the first load of this step
(`d37d1909…b5f433`, `419b9385…808dc4b4` — the pre-registration's values). Bench: the release
`qwen4_e3a_bench` built at the branch head with `RUSTFLAGS="-C target-cpu=haswell"` in the lane's
own target dir; the device chain (`--device`), the prefill dial `seq` (main's served default),
greedy, thinking off, one slot, a fresh state per run, `ctx 12288`, `n_gen 128`.

**The 2K rows (the first sweep, 2026-12-18 05:34–10:47Z, one load per arm, three repeats in the
load):** `e3a-20261218T053443Z` (full, with the two-backends capture at 3,39:2047 and the llama.cpp
L1/L3 rows), `e3a-20261218T075917Z` (half — refused by the selection floor, 9 runs),
`e3a-20261218T090418Z` (quarter — refused, 9 runs), `e3a-20261218T093542Z` (floor). The 8K full
arm of that sweep (`e3a-20261218T104719Z`) was stopped by the coordinator at 11:19Z about 32
minutes into its first repeat — the runner held the item lease across the whole pass set (a
6-hour `flock` wait) and starved the v0.4.2 re-pin round and the item 619 lane; that partial pass
is kept for its rendered prompts and nothing else.

**The 8K rows (this step, the lease per pass):** one unit per hold of the item lease — an
arm-repeat (ONE load, ONE repeat of the three prompts: about 87 minutes) or a llama.cpp profile —
the queue's record in `run/queue-<ts>.log`, `run/passes-<ts>` (the landed pass directories),
`run/refusals.log` (every refused hold's reading, none leaves a pass directory),
`run/sweep-<ts>-TABLE.md`. Every load gated at 42,000 MiB of MemAvailable with the reading logged;
the wait on the lock never longer than 900 s; the 900-second hand-off rule honoured once at this
sweep's first free sighting (the marker `run/HANDOFF-DONE-<ts>`).

## 2. What the receipts hold

(filled from the pass: the per-set rows, the refused arms, the pins, the two backends)

## 3. Findings of the pass

(filled from the pass)

## 4. Deferred, with the card time it would take

(filled from the pass)

## 5. The table

(the script's output over the landed pass directories)

# Corpus sources (Orca item 298, one-pass fold profile)

| corpus | dataset | revision | file | sha256 | licence | role |
|---|---|---|---|---|---|---|
| C1 on-policy | `akhilaaa3/qwen4-35b-looped-vs-stock-eval` | `a508dfeb056c0e4ef220e650eeb233dc67c92819` | `data/traces.jsonl` | `ec984d152a609bd96a743fb3261b2be6cb2dd40df34d630dbf9d4be831bc5ab3` | mit (dataset card) | stock_t1 arm: whole trajectories, dealt alternately into calibration / held-out by (suite, question_id) |
| C2 public domain | `biglam/gutenberg-poetry-corpus` | `fcd42e249fed48dbd1d3b9b969528ef9298d3464` | `data/train-00000-of-00001-fa9fb9e1f16eed7e.parquet` | `c7117a3c7e613162679cc1fbca4b0ac4a1f105c7f6d00cebb9ec35d6788d64d2` (pinned LFS oid, verified) | cc0-1.0 — "originally published under the CC0 license" (Allison Parrish) | consecutive passages of ~3000 chars per book; books dealt alternately into calibration / held-out |

C1: rows=950 stock_t1=475 distinct questions=235 cal=118 heldout=117 (reported tokens: cal=1265976 heldout=1249855).

C2: lines=3085117 books=1191 passages=40232 cal=118 heldout=118 (chars: cal=354151 heldout=354171).

Whole-trajectory splits: no held-out trajectory shares a question (C1) or a book (C2) with a calibration one.
Prepared by `bench/results/fold-profile/prepare_corpora.py` (Orca item 298; dispatch task_341093f8ea4a).

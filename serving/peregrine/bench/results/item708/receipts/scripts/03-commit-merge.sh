#!/bin/bash
# item 708 lane: commit the MERGE of main 4de3ce62 into the item's branch with the one conflict
# (gpu_pool.rs's import block) resolved to main's nous paths plus the branch's batch-kernel names,
# and the nous-migration patch dropped (its content is on main). The as-stored expert entries and
# the batch path land as their own commits after this. Idempotent: refuses if the tree is clean.
set -u
W=<lane>
cd "$W/omnigenous" || exit 66
export GIT_CONFIG_GLOBAL=/dev/null
git config user.name "Clay" && git config user.email "clay@twn.systems"
if git diff --name-only --diff-filter=U | grep -q .; then
  # restore the auto-merged file with its markers, then resolve the import block by text
  git checkout --merge -- serving/peregrine/src/serve/gpu_pool.rs
  python3 - <<'PY'
import re
p='serving/peregrine/src/serve/gpu_pool.rs'
s=open(p).read()
m=re.search(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> origin/main\n', s, re.S)
assert m, "no conflict block"
resolved = '''use nous::gpu::nn::{
    quantize_batch_bytes, silu_mul_q_fold_bytes, silu_mul_q_slot_fold_bytes, swiglu_batch_bytes,
    two_level_chart_buffer,
};
use nous::gpu::simt::{gemv_dp4a_batch_bytes, Carrier};
use nous::gpu::*;
'''
s=s[:m.start()]+resolved+s[m.end():]
assert '<<<<<<<' not in s and '>>>>>>>' not in s
open(p,'w').write(s)
print("resolved the import block")
PY
  git add serving/peregrine/src/serve/gpu_pool.rs
fi
git status --short | grep -E "^(UU|AA|DU|UD)" && { echo "unresolved paths remain"; exit 65; }
git commit -q -F - <<'MSG'
Merge main 4de3ce62 (the item 710 v0.5.0 basis) into yokoszn/item708-experts-on-device

The item 708 branch stood on 19990924 (apeiron v0.4.2) with the nous migration
recorded as an uncommitted patch; item 710 (PR 117) landed that migration on main
with the chain on apeiron and nous both by tag v0.5.0. This merge stands the
branch on main: the one conflict (gpu_pool.rs's import block) resolves to main's
nous::gpu paths plus the branch's batch-kernel names, and
docs/item708-nous-migration.patch is dropped - its content is on main.

A literal rebase would need a force push, which the harness refuses; the merge
carries the same resolution a rebase would and pushes without force.

Operately: orca-item-708-the-8GDIsybudilKKFjeSGUYN
Orca item 708.

Signed-off-by: Clay <clay@twn.systems>
MSG
echo "merge commit: $(git rev-parse --short HEAD) $(git log -1 --format=%s | cut -c1-80)"
git log --oneline -4
echo "merge-base with main now: $(git merge-base HEAD origin/main | cut -c1-12) (origin/main $(git rev-parse --short origin/main))"

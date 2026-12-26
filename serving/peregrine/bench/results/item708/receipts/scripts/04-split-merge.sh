#!/bin/bash
# item 708 lane: split the merge commit made by 03 (which carried the as-stored changes inside
# the merge) into the merge alone plus the feature commit on top. Nothing was pushed. Refuses
# when HEAD is not the merge commit or when the tree is dirty.
set -u
W=<lane>
F=serving/peregrine/src/serve/gpu_pool.rs
cd "$W/omnigenous" || exit 66
export GIT_CONFIG_GLOBAL=/dev/null
[ -z "$(git status --short)" ] || { echo "dirty tree"; exit 65; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse yokoszn/item708-experts-on-device)" ] || { echo "not on the branch head"; exit 65; }
[ "$(git log -1 --format=%P | wc -w)" = 2 ] || { echo "HEAD is not the merge"; exit 65; }
mkdir -p "$W/work"
git show "$(git merge-base 6bdde4d4 origin/main):$F" > "$W/work/base.rs"
git show "6bdde4d4:$F" > "$W/work/ours.rs"
git show "origin/main:$F" > "$W/work/theirs.rs"
cp "$W/work/ours.rs" "$W/work/merged.rs"
git merge-file -L ours -L base -L theirs "$W/work/merged.rs" "$W/work/base.rs" "$W/work/theirs.rs"; rc=$?
echo "merge-file rc=$rc (the count of conflicts)"
grep -c '^<<<<<<<' "$W/work/merged.rs" | sed 's/^/conflict blocks: /'
python3 - <<'PY'
import re
p='<lane>/work/merged.rs'
s=open(p).read()
m=re.search(r'<<<<<<< ours\n(.*?)=======\n(.*?)>>>>>>> theirs\n', s, re.S)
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
# the feature version is the file as committed in the merge
cp "$F" "$W/work/feature.rs"
cp "$W/work/merged.rs" "$F"
git add "$F"
git commit -q --amend --no-edit
echo "merge commit now: $(git rev-parse --short HEAD)  (the branch's 708 code on main's nous paths, the import block resolved)"
git diff --stat HEAD~1 HEAD -- "$F" | tail -1
cp "$W/work/feature.rs" "$F"
git add "$F"
git commit -q -F - <<'MSG'
feat(peregrine): the routed experts on device AS STORED through the carriers the basis serves their types with (Orca item 708)

Owner law (item 523): the stored block is the carrier and nothing dequantizes
on the serving path. At the v0.5.0 basis the device entries per type, read
from the tag before this was written, are: Q8_0 through pack_q8_0_raw (the
signed codes re-based by one XOR, the offset exact) at Carrier::Q8; Q5_K
through pack_q5_k_raw at Carrier::Q5K, read by the row DP4A decode kernel
alone (the batch-tiled DP4A GEMM and the cooperative-matrix GEMM refuse it by
name); IQ4_XS and IQ4_NL through pack_iq4_xs_raw / pack_iq4_nl_raw at their
lattice carriers, read by the row kernel's lattice arm and by the coopmat
GEMM's IQ4 specializations (the batch DP4A refuses every lattice carrier); the
seven IQ lattice types through their pack_iq*_raw at the row kernel's lattice
arm; Q6_K through the per-16 chart of gpu_q6 and its own gemv. A type with no
as-stored device entry refuses by name and the expert stays on the host
fastrow. The Q5_K-to-Q8 re-chart of native_gpu_chart and the Q6_K dequant
fallback are no longer an expert path here (the lossy class the item 727 audit
named and the item 710 merge gate measured); native_gpu_chart itself is not
touched (item 831 owns it for the dense faces).

The chunk prefill's batched expert path (vram_routed_batch) takes the entry
per projection: the batch-tiled DP4A GEMM for a plain Q8/Q4/Q2 chart, the
cooperative-matrix GEMM with its fused SwiGLU epilogue for the IQ4 lattice
pair (when the device carries the int8 16x16x32 shape and the shapes fit its
tiles), and the expert's own per-row gemv once per routed row for a chart no
batch kernel reads - Q5_K as stored, the per-16 Q6_K chart, the alternate
faces - with each row's activation or down chart copied from the batch scratch
into the pool's per-row windows behind transfer/compute barriers. Every path
is as stored: the activation is the only thing quantised, from the rows.

Operately: orca-item-708-the-8GDIsybudilKKFjeSGUYN
Orca item 708.

Signed-off-by: Clay <clay@twn.systems>
MSG
echo "feature commit: $(git rev-parse --short HEAD)"
git log --oneline -3 | cut -c1-110
git diff --stat HEAD~1 HEAD | tail -1
